// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Zero-payload cost estimation and file-metadata helpers for [`BitmapIndex`].

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use futures::{StreamExt, stream};
use lance_core::Result;
use lance_core::cache::{CacheCodec, CacheKey, CacheKeySchema, KeyBuilder, WeakLanceCache};
use lance_core::deepsize::DeepSizeOf;
use lance_select::RowSetOps;

use super::{
    BITMAP_LOOKUP_NAME, BitmapIndex, LAZY_NULL_BITMAP_THRESHOLD_BYTES, NullBitmapState,
    in_list_offset,
};
use crate::scalar::btree::OrderableScalarValue;
use crate::scalar::lance_format::{DirectPostingBuffer, LanceIndexStore, OpenedIndexFile};
use crate::scalar::{IndexStore, SargableQuery, SearchOptions};

/// Skip Buffer 1 offset reads for tiny bitmap pages (`<= 64 KiB`): the whole
/// page is already far below `LAZY_NULL_BITMAP_THRESHOLD_BYTES` and
/// `TINY_INDEX_MAX_PAYLOAD_BYTES`, so charging the whole page avoids extra
/// object-store GETs with no loss of admission accuracy.
const SMALL_BITMAP_PAGE_OFFSET_SKIP_BYTES: u64 = 64 * 1024;
/// Bound concurrent lazy Buffer 1 offset-buffer reads across multi-page bitmap files.
const MAX_CONCURRENT_POSTING_OFFSET_READS: usize = 8;

/// Footer-derived coordinates for lazily reading a single bitmap page's
/// FullZip/V2.0 Buffer 1 posting-offset table without reading Buffer 0 payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PostingOffsetMeta {
    pub(super) index_pos: u64,
    pub(super) index_bytes: u64,
    pub(super) index_width: u64,
    pub(super) has_leading_zero: bool,
    pub(super) null_adjustment: u64,
}

#[derive(Clone, Debug)]
pub(super) struct BitmapPageSpan {
    pub(super) start_row: usize,
    pub(super) end_row: usize,
    pub(super) bytes: u64,
    /// Footer coordinates of Buffer 1 when per-row posting offsets can be
    /// lazily loaded on demand for partially touched pages.
    pub(super) offset_meta: Option<PostingOffsetMeta>,
    /// Direct Buffer 0 payload coordinates for plain, uncompressed V2.0 legacy
    /// flat Binary or V2.1/V2.2 FullZip pages, allowing
    /// `BitmapIndex::read_bitmap_at` to reuse cached Buffer 1 offsets and read
    /// Buffer 0 directly without a duplicate Buffer 1 GET.
    pub(super) direct_buffer: Option<DirectPostingBuffer>,
}

impl DeepSizeOf for BitmapPageSpan {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        0
    }
}

/// Separately cached, fixed-weight decoded cumulative per-row posting byte
/// offsets (length `num_rows + 1`) and null-presence flag for one bitmap page,
/// stored in `BitmapIndex::index_cache` so `BitmapIndexLazyState` remains
/// zero-I/O on open and free of post-insertion `DeepSizeOf` growth.
#[derive(Clone, Debug)]
struct BitmapPageOffsets {
    offsets: Option<Arc<[u64]>>,
    has_nulls: bool,
}

impl DeepSizeOf for BitmapPageOffsets {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.offsets
            .as_ref()
            .filter(|offsets| context.mark_seen(Arc::as_ptr(*offsets) as *const () as usize))
            .map_or(0, |offsets| std::mem::size_of_val(offsets.as_ref()))
    }
}

struct BitmapPageOffsetsKey {
    page_idx: u32,
}

impl CacheKey for BitmapPageOffsetsKey {
    type ValueType = BitmapPageOffsets;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("page-offsets-{}", self.page_idx).into()
    }

    fn type_name() -> &'static str {
        "BitmapPageOffsets"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.bitmap-page-offsets-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.page_idx);
    }

    fn codec() -> Option<CacheCodec> {
        None
    }
}

fn posting_size_from_offsets(offsets: &[u64], local_row: usize) -> Option<u64> {
    let start = *offsets.get(local_row)?;
    let end = *offsets.get(local_row + 1)?;
    end.checked_sub(start)
}

#[derive(Clone, Debug)]
pub(super) struct BitmapFileMetadata {
    pub(super) page_spans: Option<Arc<[BitmapPageSpan]>>,
    pub(super) file_size: Option<u64>,
}

impl DeepSizeOf for BitmapFileMetadata {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.page_spans
            .as_ref()
            .filter(|spans| context.mark_seen(Arc::as_ptr(*spans) as *const () as usize))
            .map_or(0, |spans| {
                std::mem::size_of_val(spans.as_ref())
                    + spans
                        .iter()
                        .map(|span| span.deep_size_of_children(context))
                        .sum::<usize>()
            })
    }
}

impl BitmapFileMetadata {
    /// Extract footer-only page/file metadata synchronously with zero object-store I/O.
    /// Per-page Buffer 1 posting sizes are loaded lazily on demand only for
    /// partially touched pages via [`Self::load_page_posting_sizes`].
    pub(super) fn from_opened(store: &dyn IndexStore, opened: &OpenedIndexFile) -> Self {
        let lance_store = store.as_any().downcast_ref::<LanceIndexStore>();
        let file_size = opened
            .file_size_bytes()
            .or_else(|| lance_store.and_then(|s| s.recorded_file_size(BITMAP_LOOKUP_NAME)));
        let Some(pages) = opened.binary_pages("bitmaps") else {
            return Self {
                page_spans: None,
                file_size,
            };
        };

        let mut spans = Vec::with_capacity(pages.len());
        let mut first_row = 0usize;
        for page in pages {
            let num_rows = page.num_rows as usize;
            let start_row = first_row;
            let end_row = first_row.saturating_add(num_rows);
            first_row = end_row;
            let bytes = page
                .buffer_offsets_and_sizes
                .iter()
                .fold(0u64, |acc, &(_, size)| acc.saturating_add(size));
            let offset_meta = (num_rows > 1 && bytes > SMALL_BITMAP_PAGE_OFFSET_SKIP_BYTES)
                .then(|| OpenedIndexFile::posting_offset_buffer(page))
                .flatten()
                .filter(|&(_, index_bytes, _, _, _)| {
                    index_bytes <= LAZY_NULL_BITMAP_THRESHOLD_BYTES
                })
                .map(
                    |(index_pos, index_bytes, index_width, has_leading_zero, null_adjustment)| {
                        PostingOffsetMeta {
                            index_pos,
                            index_bytes,
                            index_width,
                            has_leading_zero,
                            null_adjustment,
                        }
                    },
                );
            let direct_buffer =
                offset_meta.and_then(|_| OpenedIndexFile::direct_posting_buffer(page));
            spans.push(BitmapPageSpan {
                start_row,
                end_row,
                bytes,
                offset_meta,
                direct_buffer,
            });
        }

        Self {
            page_spans: Some(Arc::from(spans)),
            file_size,
        }
    }

    fn decode_posting_offsets(
        raw: &[u8],
        index_width: u64,
        num_rows: usize,
        max_offset: u64,
        has_leading_zero: bool,
        null_adjustment: u64,
    ) -> BitmapPageOffsets {
        let none = BitmapPageOffsets {
            offsets: None,
            has_nulls: false,
        };
        let width = index_width as usize;
        let Some(expected_entries) = (if has_leading_zero {
            num_rows.checked_add(1)
        } else {
            Some(num_rows)
        }) else {
            return none;
        };
        if expected_entries
            .checked_mul(width)
            .is_none_or(|expected| raw.len() != expected)
        {
            return none;
        }
        let mut has_nulls = false;
        let mut read_offset = |idx: usize| -> Option<u64> {
            let slice = &raw[idx * width..(idx + 1) * width];
            let v = match width {
                1 => u64::from(slice[0]),
                2 => u64::from(u16::from_le_bytes(slice.try_into().ok()?)),
                4 => u64::from(u32::from_le_bytes(slice.try_into().ok()?)),
                8 => u64::from_le_bytes(slice.try_into().ok()?),
                _ => return None,
            };
            if null_adjustment > 0 && v >= null_adjustment {
                has_nulls = true;
                Some(v - null_adjustment)
            } else {
                Some(v)
            }
        };
        let Some(cap) = num_rows.checked_add(1) else {
            return none;
        };
        let mut offsets = Vec::with_capacity(cap);
        if has_leading_zero {
            let Some(mut prev) = read_offset(0) else {
                return none;
            };
            if prev > max_offset {
                return none;
            }
            offsets.push(prev);
            for i in 1..=num_rows {
                let Some(next) = read_offset(i) else {
                    return none;
                };
                if next < prev || next > max_offset {
                    return none;
                }
                offsets.push(next);
                prev = next;
            }
        } else {
            let mut prev = 0u64;
            offsets.push(0);
            for i in 0..num_rows {
                let Some(next) = read_offset(i) else {
                    return none;
                };
                if next < prev || next > max_offset {
                    return none;
                }
                offsets.push(next);
                prev = next;
            }
        }
        BitmapPageOffsets {
            offsets: Some(Arc::from(offsets)),
            has_nulls,
        }
    }

    /// Lazily load and cache decoded Buffer 1 cumulative posting offsets
    /// (length `num_rows + 1`) for one page. Cached in `index_cache` under
    /// [`BitmapPageOffsetsKey`] so warm queries and subsequent point lookups on
    /// the same page perform zero extra Buffer 1 GETs.
    /// Transient I/O errors are not cached and gracefully fall back to `None`.
    pub(super) async fn load_page_posting_offsets(
        &self,
        store: &dyn IndexStore,
        index_cache: &WeakLanceCache,
        page_idx: usize,
    ) -> Option<Arc<[u64]>> {
        let span = self.page_spans.as_deref()?.get(page_idx)?;
        let offset_meta = span.offset_meta?;
        let lance_store = store.as_any().downcast_ref::<LanceIndexStore>()?;
        let end_pos = offset_meta.index_pos.checked_add(offset_meta.index_bytes)?;
        let num_rows = span.end_row.saturating_sub(span.start_row);
        let max_offset = span
            .direct_buffer
            .map_or(span.bytes, |buf| buf.data_pos_and_bytes().1);
        let file_size = self.file_size;
        let key = BitmapPageOffsetsKey {
            page_idx: u32::try_from(page_idx).ok()?,
        };
        let load = || async move {
            let raw = lance_store
                .read_file_range(
                    BITMAP_LOOKUP_NAME,
                    offset_meta.index_pos..end_pos,
                    file_size,
                )
                .await?;
            Ok(Self::decode_posting_offsets(
                &raw,
                offset_meta.index_width,
                num_rows,
                max_offset,
                offset_meta.has_leading_zero,
                offset_meta.null_adjustment,
            ))
        };
        if index_cache.is_enabled() {
            index_cache
                .get_or_insert_with_key(key, load)
                .await
                .ok()
                .and_then(|entry| entry.offsets.clone())
        } else {
            load().await.ok().and_then(|entry| entry.offsets)
        }
    }

    /// If `row` lies on a plain, uncompressed binary posting page whose Buffer
    /// 1 offsets are already cached in `index_cache` (e.g., populated by a
    /// preceding [`BitmapIndex::estimate_search_cost`] call), return the exact
    /// Buffer 0 file byte range and framing without issuing any I/O.
    pub(super) async fn cached_direct_posting_range(
        &self,
        index_cache: &WeakLanceCache,
        row: usize,
    ) -> Option<(std::ops::Range<u64>, DirectPostingBuffer)> {
        if !index_cache.is_enabled() {
            return None;
        }
        let page_idx = self.page_index_for_row(row)?;
        let span = self.page_spans.as_deref()?.get(page_idx)?;
        let direct_buffer = span.direct_buffer?;
        let (data_pos, data_bytes) = direct_buffer.data_pos_and_bytes();
        let key = BitmapPageOffsetsKey {
            page_idx: u32::try_from(page_idx).ok()?,
        };
        let entry = index_cache.get_with_key(&key).await?;
        if entry.has_nulls {
            return None;
        }
        let offsets = entry.offsets.as_deref()?;
        let local_row = row.checked_sub(span.start_row)?;
        let rel_start = *offsets.get(local_row)?;
        let rel_end = *offsets.get(local_row + 1)?;
        if rel_end < rel_start || rel_end > data_bytes {
            return None;
        }
        let abs_start = data_pos.checked_add(rel_start)?;
        let abs_end = data_pos.checked_add(rel_end)?;
        Some((abs_start..abs_end, direct_buffer))
    }

    pub(super) fn page_index_for_row(&self, row: usize) -> Option<usize> {
        let spans = self.page_spans.as_deref()?;
        spans
            .binary_search_by(|span| {
                if row < span.start_row {
                    Ordering::Greater
                } else if row >= span.end_row {
                    Ordering::Less
                } else {
                    Ordering::Equal
                }
            })
            .ok()
    }

    /// Return the exact posting byte size for `row` if its page exceeds
    /// `defer_threshold_bytes`, without issuing any I/O when the whole page
    /// already fits within `defer_threshold_bytes`.
    pub(super) async fn load_row_bytes_for_defer_check(
        &self,
        store: &dyn IndexStore,
        index_cache: &WeakLanceCache,
        row: usize,
        defer_threshold_bytes: u64,
    ) -> Option<u64> {
        let spans = self.page_spans.as_deref()?;
        let page_idx = self.page_index_for_row(row)?;
        let span = &spans[page_idx];
        if span.bytes <= defer_threshold_bytes {
            return Some(span.bytes);
        }
        if let Some(offsets) = self
            .load_page_posting_offsets(store, index_cache, page_idx)
            .await
            && let Some(sz) = posting_size_from_offsets(&offsets, row - span.start_row)
        {
            return Some(sz);
        }
        Some(span.bytes)
    }

    async fn load_posting_offsets_for_rows(
        &self,
        store: &dyn IndexStore,
        index_cache: &WeakLanceCache,
        offsets: &[usize],
    ) -> HashMap<usize, Arc<[u64]>> {
        let Some(spans) = self.page_spans.as_deref() else {
            return HashMap::new();
        };
        let mut unique_rows_per_page: HashMap<usize, HashSet<usize>> = HashMap::new();
        for &row in offsets {
            if let Some(page_idx) = self.page_index_for_row(row) {
                unique_rows_per_page
                    .entry(page_idx)
                    .or_default()
                    .insert(row);
            }
        }
        // Only fetch Buffer 1 for partially touched large pages:
        // - Untouched pages are never read;
        // - Fully matched pages (`hits == page_rows`) already know exact sum == `span.bytes`;
        // - Tiny pages (`<= SMALL_BITMAP_PAGE_OFFSET_SKIP_BYTES`) have `offset_meta == None`.
        let mut pages_to_load: Vec<usize> = unique_rows_per_page
            .into_iter()
            .filter_map(|(page_idx, rows)| {
                let span = &spans[page_idx];
                let page_rows = span.end_row.saturating_sub(span.start_row);
                (span.offset_meta.is_some() && rows.len() < page_rows).then_some(page_idx)
            })
            .collect();
        pages_to_load.sort_unstable();

        if pages_to_load.is_empty() {
            return HashMap::new();
        }
        if pages_to_load.len() == 1 {
            let page_idx = pages_to_load[0];
            let mut out = HashMap::with_capacity(1);
            if let Some(page_offsets) = self
                .load_page_posting_offsets(store, index_cache, page_idx)
                .await
            {
                out.insert(page_idx, page_offsets);
            }
            return out;
        }

        stream::iter(pages_to_load)
            .map(|page_idx| async move {
                self.load_page_posting_offsets(store, index_cache, page_idx)
                    .await
                    .map(|page_offsets| (page_idx, page_offsets))
            })
            .buffered(MAX_CONCURRENT_POSTING_OFFSET_READS)
            .filter_map(|entry| async move { entry })
            .collect()
            .await
    }
}

impl BitmapIndex {
    /// Estimate the I/O payload and peak intermediate memory of evaluating
    /// `query` against this Bitmap segment without reading bulk posting payloads.
    pub(in crate::scalar) async fn estimate_search_cost(
        &self,
        query: &SargableQuery,
        options: SearchOptions,
        segment_rows: u64,
    ) -> Result<Option<crate::scalar::InternalScalarIndexCostEstimate>> {
        if matches!(
            query,
            SargableQuery::FullTextSearch(_) | SargableQuery::LikePrefix(_)
        ) {
            return Ok(None);
        }
        if self.index_map.is_empty() && !self.has_null_entries() {
            return Ok(Some(
                crate::scalar::InternalScalarIndexCostEstimate::default(),
            ));
        }

        let track_nulls = options.track_nulls();
        let needs_all_postings = track_nulls
            && match query {
                SargableQuery::Equals(val) => val.is_null(),
                SargableQuery::IsIn(values) => {
                    !values.is_empty() && values.logical_null_count() > 0
                }
                _ => false,
            };
        let needs_null_posting = (matches!(query, SargableQuery::IsNull())
            || (track_nulls && !matches!(query, SargableQuery::IsIn(values) if values.is_empty())))
            && self.has_null_entries();

        let matched_offsets: Vec<usize> = match query {
            SargableQuery::Equals(val) => {
                if val.is_null() {
                    Vec::new()
                } else {
                    self.bitmap_offset(&OrderableScalarValue(val.clone()))
                        .into_iter()
                        .collect()
                }
            }
            SargableQuery::Range(start, end) => self
                .entries_in_range(start.as_ref(), end.as_ref())
                .map(|(_, offset)| offset)
                .collect(),
            SargableQuery::IsIn(values) => {
                let mut offsets = (0..values.len())
                    .filter_map(|row| {
                        in_list_offset(&self.index_map, values.as_ref(), row).transpose()
                    })
                    .collect::<Result<Vec<_>>>()?;
                offsets.sort_unstable();
                offsets.dedup();
                offsets
            }
            SargableQuery::IsNull() => Vec::new(),
            SargableQuery::FullTextSearch(_) | SargableQuery::LikePrefix(_) => unreachable!(),
        };

        // Zero-read fast path: no postings touched at all.
        if !needs_all_postings && matched_offsets.is_empty() && !needs_null_posting {
            return Ok(Some(
                crate::scalar::InternalScalarIndexCostEstimate::default(),
            ));
        }

        // If ONLY an already-loaded in-memory NULL bitmap is needed (e.g.
        // `IsNull()` on a small `Loaded` NULL bitmap), 0 bytes of file I/O occur.
        if !needs_all_postings
            && matched_offsets.is_empty()
            && needs_null_posting
            && let NullBitmapState::Loaded(null_map) = &self.null_state
        {
            let null_rows = null_map.len().unwrap_or(segment_rows);
            let null_rows = if segment_rows > 0 {
                null_rows.min(segment_rows)
            } else {
                null_rows
            };
            let is_null_query = matches!(query, SargableQuery::IsNull());
            let (estimated_true_rows, estimated_unknown_rows) = if is_null_query {
                (null_rows, 0)
            } else {
                (0, null_rows)
            };
            let selectivity = if segment_rows > 0 {
                (estimated_true_rows as f64 / segment_rows as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return Ok(Some(crate::scalar::InternalScalarIndexCostEstimate {
                read_pages: 0,
                total_pages: 1,
                postings_to_merge: 1,
                index_payload_bytes: 0,
                search_peak_bytes: null_map.serialized_size() as u64,
                estimated_true_rows,
                estimated_unknown_rows,
                selectivity,
            }));
        }

        let metadata = self.file_metadata().await?;
        let Some(spans) = metadata.page_spans.as_deref() else {
            // Legacy V1 reader without `PageInfo`: charge FULL `file_size`
            // (or fail-closed `u64::MAX / 4` when unavailable) — zero
            // proportional division.
            let full_bytes = metadata.file_size.unwrap_or(u64::MAX / 4);
            let is_null_query = matches!(query, SargableQuery::IsNull());
            let postings_to_merge = if needs_all_postings {
                self.index_map.len() + usize::from(self.has_null_entries())
            } else {
                matched_offsets.len() + usize::from(needs_null_posting)
            };
            let estimated_true_rows = if is_null_query || !matched_offsets.is_empty() {
                segment_rows
            } else {
                0
            };
            let estimated_unknown_rows =
                if needs_all_postings || (!is_null_query && needs_null_posting) {
                    segment_rows
                } else {
                    0
                };
            return Ok(Some(crate::scalar::InternalScalarIndexCostEstimate {
                read_pages: 1,
                total_pages: 1,
                postings_to_merge,
                index_payload_bytes: full_bytes,
                search_peak_bytes: full_bytes.saturating_mul(2),
                estimated_true_rows,
                estimated_unknown_rows,
                selectivity: if estimated_true_rows > 0 { 1.0 } else { 0.0 },
            }));
        };

        let total_pages = spans.len().max(1);
        let total_bitmap_bytes: u64 = spans
            .iter()
            .fold(0u64, |acc, span| acc.saturating_add(span.bytes));

        let rows_from_bytes = |bytes: u64| -> u64 {
            if bytes == 0 || segment_rows == 0 {
                return 0;
            }
            if total_bitmap_bytes == 0 {
                return segment_rows;
            }
            let ratio = (bytes as f64 / total_bitmap_bytes as f64).clamp(0.0, 1.0);
            ((ratio * segment_rows as f64).ceil() as u64)
                .max(1)
                .min(segment_rows)
        };

        // Pre-compute the combined set of offsets touched by this query so we
        // lazily load Buffer 1 posting sizes ONLY for partially touched large
        // pages (and reuse cached `BitmapPageSizesKey` entries on warm cache).
        let lazy_null_location = if !needs_all_postings
            && needs_null_posting
            && let NullBitmapState::Lazy { null_location, .. } = &self.null_state
        {
            Some(*null_location)
        } else {
            None
        };
        let mut combined_offsets = matched_offsets.clone();
        if let Some(null_loc) = lazy_null_location {
            combined_offsets.push(null_loc);
        }
        let loaded_offsets = metadata
            .load_posting_offsets_for_rows(
                self.store.as_ref(),
                &self.index_cache,
                &combined_offsets,
            )
            .await;

        // Helper: sum exact FullZip/V2.0 posting bytes or deduplicated full page
        // bytes for I/O & working-set safety, while also computing a per-row
        // selectivity byte share for MiniBlock pages (and fully matched pages).
        let sum_offsets_bytes = |offsets: &[usize]| -> (u64, u64, HashSet<usize>) {
            let mut touched_pages = HashSet::new();
            let mut charged_whole_pages = HashSet::new();
            let mut per_page_miniblock_hits: HashMap<usize, usize> = HashMap::new();
            let mut io_bytes = 0u64;
            let mut selectivity_bytes = 0u64;
            for &row in offsets {
                if let Some(page_idx) = metadata.page_index_for_row(row) {
                    touched_pages.insert(page_idx);
                    let span = &spans[page_idx];
                    if let Some(page_offsets) = loaded_offsets.get(&page_idx) {
                        if let Some(sz) =
                            posting_size_from_offsets(page_offsets, row - span.start_row)
                        {
                            io_bytes = io_bytes.saturating_add(sz);
                            selectivity_bytes = selectivity_bytes.saturating_add(sz);
                        } else if charged_whole_pages.insert(page_idx) {
                            io_bytes = io_bytes.saturating_add(span.bytes);
                            selectivity_bytes = selectivity_bytes.saturating_add(span.bytes);
                        }
                    } else {
                        if charged_whole_pages.insert(page_idx) {
                            io_bytes = io_bytes.saturating_add(span.bytes);
                        }
                        *per_page_miniblock_hits.entry(page_idx).or_insert(0) += 1;
                    }
                }
            }
            for (page_idx, hits) in per_page_miniblock_hits {
                let span = &spans[page_idx];
                let page_rows = span.end_row.saturating_sub(span.start_row).max(1) as u64;
                let share = ((span.bytes as u128 * (hits as u128).min(page_rows as u128))
                    / page_rows as u128) as u64;
                selectivity_bytes = selectivity_bytes.saturating_add(share.max(1));
            }
            (io_bytes, selectivity_bytes, touched_pages)
        };

        if needs_all_postings {
            let (_, matched_sel_bytes, _) = sum_offsets_bytes(&matched_offsets);
            let estimated_true_rows = rows_from_bytes(matched_sel_bytes);
            let estimated_unknown_rows = segment_rows;
            let postings_to_merge = self.index_map.len() + usize::from(self.has_null_entries());
            let selectivity = if segment_rows > 0 {
                (estimated_true_rows as f64 / segment_rows as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return Ok(Some(crate::scalar::InternalScalarIndexCostEstimate {
                read_pages: total_pages,
                total_pages,
                postings_to_merge,
                index_payload_bytes: total_bitmap_bytes,
                search_peak_bytes: total_bitmap_bytes.saturating_mul(2),
                estimated_true_rows,
                estimated_unknown_rows,
                selectivity,
            }));
        }

        let (_, matched_sel_bytes, mut touched_pages) = sum_offsets_bytes(&matched_offsets);
        let mut null_mem_bytes = 0u64;
        let mut null_rows_est = 0u64;

        if needs_null_posting {
            match &self.null_state {
                NullBitmapState::Loaded(null_map) => {
                    null_mem_bytes = null_map.serialized_size() as u64;
                    let len = null_map.len().unwrap_or(segment_rows);
                    null_rows_est = if segment_rows > 0 {
                        len.min(segment_rows)
                    } else {
                        len
                    };
                }
                NullBitmapState::Lazy {
                    null_location,
                    null_page_bytes,
                } => {
                    let (_, nb_sel, null_pages) = sum_offsets_bytes(&[*null_location]);
                    let null_sel_bytes = if nb_sel > 0 {
                        nb_sel
                    } else {
                        null_page_bytes.unwrap_or(total_bitmap_bytes)
                    };
                    touched_pages.extend(null_pages);
                    null_rows_est = rows_from_bytes(null_sel_bytes);
                }
            }
        }

        // Deduplicate full-page charges across `matched_offsets` + `null_location`.
        let (index_payload_bytes, _, _) = sum_offsets_bytes(&combined_offsets);
        let is_null_query = matches!(query, SargableQuery::IsNull());
        let (estimated_true_rows, estimated_unknown_rows) = if is_null_query {
            (null_rows_est, 0)
        } else {
            (rows_from_bytes(matched_sel_bytes), null_rows_est)
        };
        let selectivity = if segment_rows > 0 {
            (estimated_true_rows as f64 / segment_rows as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let search_peak_bytes = index_payload_bytes
            .saturating_mul(2)
            .saturating_add(null_mem_bytes);
        let postings_to_merge = matched_offsets.len() + usize::from(needs_null_posting);

        Ok(Some(crate::scalar::InternalScalarIndexCostEstimate {
            read_pages: touched_pages.len(),
            total_pages,
            postings_to_merge,
            index_payload_bytes,
            search_peak_bytes,
            estimated_true_rows,
            estimated_unknown_rows,
            selectivity,
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Int32Array, RecordBatch, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion_common::ScalarValue;
    use futures::stream;
    use lance_core::ROW_ADDR;
    use lance_core::cache::LanceCache;
    use lance_select::{RowAddrTreeMap, RowSetOps};

    use super::super::{
        BitmapIndex, BitmapIndexPlugin, NullBitmapState, VALUE_COLUMN_NAME, test_util,
    };
    use crate::Index;
    use crate::metrics::NoOpMetricsCollector;
    use crate::scalar::{SargableQuery, ScalarIndex, SearchOptions, SearchResult};

    #[tokio::test]
    async fn test_bitmap_estimate_prefilter_cost_zero_payload_reads_and_null_semantics() {
        // 100_000 rows striped across 256 fragments with non-contiguous offsets so the
        // `bitmaps` column writes as a FullZip page (> 200 KiB) and Buffer 1 gives exact
        // per-key posting sizes without reading Buffer 0 payload bytes:
        // 80_000 rows have key=1 (80%, broad), 1_000 rows have key=2 (1%, selective),
        // 9_000 rows have key=3 (9%), 10_000 rows are NULL (10%).
        let total_rows = 100_000u64;
        let mut pairs: Vec<(Option<i32>, u64)> = Vec::with_capacity(total_rows as usize);
        for i in 0..total_rows {
            let bucket = i % 100;
            let v = if bucket < 80 {
                Some(1)
            } else if bucket == 80 {
                Some(2)
            } else if bucket < 90 {
                Some(3)
            } else {
                None
            };
            let frag = i % 256;
            let off = (i / 256) * 5;
            pairs.push((v, (frag << 32) | off));
        }
        pairs.sort_by_key(|(v, _)| *v);
        let (vals, addrs): (Vec<Option<i32>>, Vec<u64>) = pairs.into_iter().unzip();
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int32, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vals)),
                Arc::new(UInt64Array::from(addrs)),
            ],
        )
        .unwrap();
        let (_tmp, store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::iter(vec![Ok(batch)]),
            )),
            store.as_ref(),
        )
        .await
        .unwrap();

        let index = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Selective key=2 (1%): small posting bytes & selective estimate (Buffer 1 exact size).
        let est_sel = index
            .estimate_search_cost(
                &SargableQuery::Equals(ScalarValue::Int32(Some(2))),
                SearchOptions::default(),
                total_rows,
            )
            .await
            .unwrap()
            .expect("bitmap cost estimate should be available");
        assert!(
            est_sel.estimated_true_rows > 0 && est_sel.estimated_true_rows < 10_000,
            "selective estimate too high: {est_sel:?}"
        );
        assert!(est_sel.index_payload_bytes > 0);
        assert!(est_sel.search_peak_bytes > 0);

        // Broad key=1 (80%): much larger posting bytes & row estimate than key=2.
        let est_broad = index
            .estimate_search_cost(
                &SargableQuery::Equals(ScalarValue::Int32(Some(1))),
                SearchOptions::default(),
                total_rows,
            )
            .await
            .unwrap()
            .expect("broad estimate");
        assert!(est_broad.estimated_true_rows > est_sel.estimated_true_rows * 4);
        assert!(est_broad.index_payload_bytes > est_sel.index_payload_bytes * 4);

        // Missing key=999 with 2VL (`track_nulls=false`): 0 rows, 0 I/O bytes.
        let est_miss = index
            .estimate_search_cost(
                &SargableQuery::Equals(ScalarValue::Int32(Some(999))),
                SearchOptions::default().with_track_nulls(false),
                total_rows,
            )
            .await
            .unwrap()
            .expect("missing estimate");
        assert_eq!(est_miss.estimated_true_rows, 0);
        assert_eq!(est_miss.index_payload_bytes, 0);

        // IS NULL estimates ~10_000 rows.
        let est_is_null = index
            .estimate_search_cost(
                &SargableQuery::IsNull(),
                SearchOptions::default(),
                total_rows,
            )
            .await
            .unwrap()
            .expect("is_null estimate");
        assert!(
            est_is_null.estimated_true_rows > 0 && est_is_null.estimated_true_rows <= 25_000,
            "unexpected IS NULL estimate: {est_is_null:?}"
        );

        // Under SQL 3VL (`track_nulls = true`), `Equals(NULL)` and `IsIn([2, NULL])`
        // must charge all postings (`needs_all_postings = true`, `estimated_unknown_rows = segment_rows`).
        let track_nulls = SearchOptions::default().with_track_nulls(true);
        let est_eq_null = index
            .estimate_search_cost(
                &SargableQuery::Equals(ScalarValue::Int32(None)),
                track_nulls,
                total_rows,
            )
            .await
            .unwrap()
            .expect("equals null 3VL estimate");
        assert_eq!(est_eq_null.estimated_true_rows, 0);
        assert_eq!(est_eq_null.estimated_unknown_rows, total_rows);
        assert!(est_eq_null.index_payload_bytes >= est_broad.index_payload_bytes);

        let est_in = index
            .estimate_search_cost(
                &SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(2), None]))),
                track_nulls,
                total_rows,
            )
            .await
            .unwrap()
            .expect("is_in with null 3VL estimate");
        assert_eq!(est_in.estimated_unknown_rows, total_rows);
        assert!(est_in.estimated_true_rows >= est_sel.estimated_true_rows);
    }

    #[tokio::test]
    async fn test_bitmap_lazy_null_map_evicts_and_reloads_under_tiny_cache() {
        // Construct a sparse NULL posting list whose serialized roaring bitmap
        // exceeds `LAZY_NULL_BITMAP_THRESHOLD_BYTES` (1 MiB) so it stays `Lazy`.
        // Putting 1 sparse row per fragment across 60_000 fragments gives ~24 bytes/frag
        // (~1.44 MiB serialized roaring bitmap) with only 60_000 rows!
        let total = 65_000u64;
        let mut pairs: Vec<(Option<i32>, u64)> = Vec::with_capacity(total as usize);
        let mut expected_nulls = Vec::new();
        for i in 0..total {
            if i < 60_000 {
                let addr = (i << 32) | (i % 7);
                pairs.push((None, addr));
                expected_nulls.push(addr);
            } else {
                let addr = ((i - 60_000) << 32) | 100;
                pairs.push((Some((i % 5) as i32), addr));
            }
        }
        pairs.sort_by_key(|(v, _)| *v);
        let (vals, addrs): (Vec<Option<i32>>, Vec<u64>) = pairs.into_iter().unzip();
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int32, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vals)),
                Arc::new(UInt64Array::from(addrs)),
            ],
        )
        .unwrap();
        let (_tmp, store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::iter(vec![Ok(batch)]),
            )),
            store.as_ref(),
        )
        .await
        .unwrap();

        // Tiny 4 KiB cache ensures lazy NULL bitmap cannot sit permanently resident.
        let tiny_cache = LanceCache::with_capacity(4 * 1024);
        let index = BitmapIndex::load(store, None, &tiny_cache, true)
            .await
            .unwrap();
        assert!(
            matches!(index.null_state, NullBitmapState::Lazy { .. }),
            "large NULL bitmap must stay lazy instead of pinning resident memory"
        );

        let metrics = NoOpMetricsCollector;
        let null_res = index
            .search(&SargableQuery::IsNull(), &metrics)
            .await
            .unwrap();
        assert_eq!(
            null_res,
            SearchResult::exact(RowAddrTreeMap::from_iter(expected_nulls.iter().copied()))
        );

        // Reloading after cache pressure / statistics still returns exact NULLs and total rows.
        let stats = index.statistics().unwrap();
        assert_eq!(stats["num_bitmaps"].as_u64(), Some(6));
        let all_rows = index.load_all_rows(&metrics).await.unwrap();
        assert_eq!(all_rows.len(), Some(total));
    }

    #[tokio::test]
    async fn test_bitmap_cost_estimate_loads_only_touched_page_offsets_and_caches_warm() {
        // 100_000 sparse rows across 256 fragments with no NULLs so the bitmaps
        // column writes a > 64 KiB FullZip page with Buffer 1 offsets.
        let total_rows = 100_000u64;
        let mut pairs: Vec<(i32, u64)> = Vec::with_capacity(total_rows as usize);
        for i in 0..total_rows {
            let bucket = i % 100;
            let v = if bucket < 80 {
                1
            } else if bucket == 80 {
                2
            } else {
                3
            };
            let frag = i % 256;
            let off = (i / 256) * 5;
            pairs.push((v, (frag << 32) | off));
        }
        pairs.sort_by_key(|(v, _)| *v);
        let (vals, addrs): (Vec<i32>, Vec<u64>) = pairs.into_iter().unzip();
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int32, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vals)),
                Arc::new(UInt64Array::from(addrs)),
            ],
        )
        .unwrap();
        let (_tmp, store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::iter(vec![Ok(batch)]),
            )),
            store.as_ref(),
        )
        .await
        .unwrap();

        let cache = LanceCache::with_capacity(8 * 1024 * 1024);
        let index = BitmapIndex::load(store.clone(), None, &cache, true)
            .await
            .unwrap();

        let lance_store = store
            .as_any()
            .downcast_ref::<super::LanceIndexStore>()
            .expect("LanceIndexStore");
        // 1. Opening a non-NULL bitmap index must NOT eagerly read Buffer 1 offsets.
        assert!(
            cache
                .get_with_key(&super::BitmapPageOffsetsKey { page_idx: 0 })
                .await
                .is_none(),
            "BitmapIndex::load must not eagerly fetch Buffer 1 posting offsets"
        );
        let iops_after_load = lance_store.scheduler_stats().iops;

        // 2. First selective cost estimate lazily loads page 0's Buffer 1 once and caches it.
        let est_sel = index
            .estimate_search_cost(
                &SargableQuery::Equals(ScalarValue::Int32(Some(2))),
                SearchOptions::default(),
                total_rows,
            )
            .await
            .unwrap()
            .expect("estimate available");
        assert!(est_sel.estimated_true_rows < 10_000);
        assert!(
            cache
                .get_with_key(&super::BitmapPageOffsetsKey { page_idx: 0 })
                .await
                .is_some(),
            "touched page Buffer 1 offsets must be cached under BitmapPageOffsetsKey"
        );
        let iops_after_first_est = lance_store.scheduler_stats().iops;
        assert_eq!(
            iops_after_first_est,
            iops_after_load + 1,
            "cold estimate on 1 touched page must issue exactly 1 Buffer 1 read"
        );

        // 3. Subsequent cost estimate for a DIFFERENT key on the same page hits warm cache (0 I/O).
        let est_broad = index
            .estimate_search_cost(
                &SargableQuery::Equals(ScalarValue::Int32(Some(1))),
                SearchOptions::default(),
                total_rows,
            )
            .await
            .unwrap()
            .expect("broad estimate available");
        assert!(est_broad.estimated_true_rows > est_sel.estimated_true_rows * 4);
        assert_eq!(
            lance_store.scheduler_stats().iops,
            iops_after_first_est,
            "warm-cache estimate on already-loaded page must perform 0 extra I/O"
        );

        // 4. Following `search(Equals(2))` must reuse the cached Buffer 1 offsets
        //    and issue ONLY 1 Buffer 0 I/O (zero duplicate Buffer 1 read), while
        //    returning bit-exact row addresses matching the uncached decoder path.
        let expected_key2: RowAddrTreeMap = (0..total_rows)
            .filter(|i| i % 100 == 80)
            .map(|i| ((i % 256) << 32) | ((i / 256) * 5))
            .collect();
        let search_res = index
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(2))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(search_res, SearchResult::exact(expected_key2.clone()));
        let iops_after_search = lance_store.scheduler_stats().iops;
        assert_eq!(
            iops_after_search,
            iops_after_first_est + 1,
            "point search after cost estimate must reuse cached Buffer 1 offsets (1 Buffer 0 GET, 0 duplicate Buffer 1 GET)"
        );

        // 5. Cross-check against uncached fallback path (`no_cache`).
        let uncached_index = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        let uncached_res = uncached_index
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(2))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(uncached_res, SearchResult::exact(expected_key2.clone()));

        // 6. Also verify the V2.2 plain FullZip (`FullZipLenPrefixed32`) fast path
        //    reuses cached Buffer 1 offsets with exactly 1 Buffer 0 I/O and bit-exact results.
        let key1_map: RowAddrTreeMap = (0..total_rows)
            .filter(|i| i % 100 < 80)
            .map(|i| ((i % 256) << 32) | ((i / 256) * 5))
            .collect();
        let key3_map: RowAddrTreeMap = (0..total_rows)
            .filter(|i| i % 100 > 80)
            .map(|i| ((i % 256) << 32) | ((i / 256) * 5))
            .collect();
        let (_fz_tmp, fz_store) = test_util::full_zip_posting_store(
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            &[key1_map, expected_key2.clone(), key3_map],
        )
        .await;
        let fz_cache = LanceCache::with_capacity(8 * 1024 * 1024);
        let fz_index = BitmapIndex::load(fz_store.clone(), None, &fz_cache, true)
            .await
            .unwrap();
        let fz_iops_load = fz_store.scheduler_stats().iops;
        let fz_est = fz_index
            .estimate_search_cost(
                &SargableQuery::Equals(ScalarValue::Int32(Some(2))),
                SearchOptions::default(),
                total_rows,
            )
            .await
            .unwrap()
            .expect("full-zip estimate");
        assert!(fz_est.estimated_true_rows < 10_000);
        let fz_iops_est = fz_store.scheduler_stats().iops;
        assert_eq!(fz_iops_est, fz_iops_load + 1);
        let fz_res = fz_index
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(2))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(fz_res, SearchResult::exact(expected_key2));
        assert_eq!(
            fz_store.scheduler_stats().iops,
            fz_iops_est + 1,
            "V2.2 FullZip point search after cost estimate must issue exactly 1 Buffer 0 GET"
        );
    }
}
