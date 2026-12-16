// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::Arc;

use lance_core::cache::{CacheKey, CacheKeySchema, Context, DeepSizeOf, KeyBuilder, LanceCache};
use lance_core::{Error, Result};
use tokio::sync::{OnceCell, Semaphore};

use crate::EncodingsIo;
use crate::decoder::{ColumnInfo, PageEncoding, PageInfo};
use crate::encoder::DEFAULT_PAGE_BUFFER_ALIGNMENT;
use crate::format::pb23::value_plane::Codec;

use super::super::fullzip_decode::{FullZipCacheableState, MAX_CLUSTERED_REP_INDEX_BYTES};
use super::super::{CachedPage, PageCacheView, PageDataCacheKey};
use super::{PageCacheMiss, PageInfoAndScheduler};

// Match the v2.3 writer's file tail limit, including alignment padding.
const MAX_BLOCK_BYTES: u64 = 1024 * 1024;
// Leave room in the shared cache for file metadata and demand-loaded pages.
const CACHE_FRACTION_DIVISOR: usize = 4;
// Estimate the cost of a small per-page cache entry, including its key and
// bookkeeping, in addition to the separately accounted index bytes and type tag.
const PAGE_CACHE_OVERHEAD: usize = 256;
// Scan schedulers can bypass byte backpressure for requests at the same priority.
// Cap concurrent speculative bytes even when readers have independent schedulers.
static IN_FLIGHT_BYTES: Semaphore = Semaphore::const_new(8 * MAX_BLOCK_BYTES as usize);

struct IndexRegion {
    bytes: Range<u64>,
    data_end: u64,
}

impl IndexRegion {
    fn for_page(page: &PageInfo) -> Option<Self> {
        // Only the dense zipped layout uses the second buffer as a top-level
        // FullZip index. Sparse offsets address materialized slots instead.
        let PageEncoding::Planar(layout) = &page.encoding else {
            return None;
        };
        if layout.sparse().is_some() {
            return None;
        }
        let Codec::Zipped(zipped) = layout.values.as_ref()?.codec.as_ref()? else {
            return None;
        };
        if !zipped.has_repetition_index() {
            return None;
        }
        let &[(data_start, data_size), (index_start, index_size)] =
            page.buffer_offsets_and_sizes.as_ref()
        else {
            return None;
        };
        let offsets = page.num_rows.checked_add(1)?;
        let data_end = data_start.checked_add(data_size)?;
        if index_size > MAX_CLUSTERED_REP_INDEX_BYTES
            || !index_start.is_multiple_of(DEFAULT_PAGE_BUFFER_ALIGNMENT)
            || !index_size.is_multiple_of(offsets)
            || !matches!(index_size / offsets, 1 | 2 | 4 | 8)
            || data_end > index_start
        {
            return None;
        }
        Some(Self {
            bytes: index_start..index_start.checked_add(index_size)?,
            data_end,
        })
    }
}

fn are_adjacent(end: u64, next_start: u64) -> bool {
    end.checked_next_multiple_of(DEFAULT_PAGE_BUFFER_ALIGNMENT) == Some(next_start)
}

#[derive(Debug)]
pub(super) struct FullZipIndexBlock {
    pub(super) pages: Range<usize>,
    bytes: Range<u64>,
}

impl FullZipIndexBlock {
    pub(super) fn find(
        column: &ColumnInfo,
        built_pages: &[PageInfoAndScheduler],
        misses: &[PageCacheMiss],
        cache: &LanceCache,
        io: &dyn EncodingsIo,
        target_data_type_tag: &str,
    ) -> Option<Self> {
        let pages = &column.page_infos;
        if !matches!(&pages.first()?.encoding, PageEncoding::Planar(_)) {
            return None;
        }
        let byte_limit = io.max_single_prefetch_size()?.min(MAX_BLOCK_BYTES);
        let cache_limit = cache.capacity_bytes()? / CACHE_FRACTION_DIVISOR;
        let entry_overhead = PAGE_CACHE_OVERHEAD + target_data_type_tag.len();
        if byte_limit <= DEFAULT_PAGE_BUFFER_ALIGNMENT || cache_limit < 2 * entry_overhead {
            return None;
        }
        // Probe only requested cache misses. A dispersed page is rejected after
        // looking at its immediate neighbors, even in a very large column.
        let (page_index, index) = misses.iter().find_map(|miss| {
            if !miss.can_prefetch || miss.cache_key.view != PageCacheView::Native {
                return None;
            }
            let page_index = built_pages[miss.page_idx].page_index;
            let index = IndexRegion::for_page(pages.get(page_index)?)?;
            if !miss.initialization.required_ranges().eq([&index.bytes]) {
                return None;
            }
            let previous = page_index.checked_sub(1).and_then(|i| pages.get(i));
            let next = pages.get(page_index + 1);
            let adjacent = previous
                .and_then(IndexRegion::for_page)
                .is_some_and(|previous| are_adjacent(previous.bytes.end, index.bytes.start))
                || next
                    .and_then(IndexRegion::for_page)
                    .is_some_and(|next| are_adjacent(index.bytes.end, next.bytes.start));
            adjacent.then_some((page_index, index))
        })?;
        let mut block = Self {
            pages: page_index..page_index + 1,
            bytes: index.bytes,
        };
        let mut last_data_end = index.data_end;
        let fits = |block: &Self| {
            let bytes = block.bytes.end - block.bytes.start;
            bytes <= byte_limit
                && bytes as usize + block.pages.len() * entry_overhead <= cache_limit
        };
        while let Some((previous, index)) = block.pages.start.checked_sub(1).and_then(|i| {
            let index = IndexRegion::for_page(&pages[i])?;
            are_adjacent(index.bytes.end, block.bytes.start).then_some((i, index))
        }) {
            block.pages.start = previous;
            block.bytes.start = index.bytes.start;
            last_data_end = last_data_end.max(index.data_end);
            if !fits(&block) || last_data_end > block.bytes.start {
                return None;
            }
        }
        while let Some(index) = pages.get(block.pages.end).and_then(IndexRegion::for_page) {
            if !are_adjacent(block.bytes.end, index.bytes.start) {
                break;
            }
            block.pages.end += 1;
            block.bytes.end = index.bytes.end;
            if !fits(&block) || index.data_end > block.bytes.start {
                return None;
            }
        }
        u32::try_from(block.pages.end - 1).ok()?;
        Some(block)
    }

    pub(super) fn has_unrequested_pages(&self, requested_pages: &[usize]) -> bool {
        // Demand initialization already batches the required ranges when the
        // selection covers this whole run, including across partial cache hits.
        let start = requested_pages.partition_point(|&page| page < self.pages.start);
        let end = requested_pages.partition_point(|&page| page < self.pages.end);
        end - start < self.pages.len()
    }

    /// Fill the regular page cache, sharing the load with readers that reopened
    /// the same file. The cache retains the completion marker independently
    /// of the page entries. Failed or cancelled loads leave it retryable.
    pub(super) async fn prefetch(
        &self,
        column: &ColumnInfo,
        target_data_type_tag: &Arc<str>,
        cache: &LanceCache,
        io: &dyn EncodingsIo,
    ) -> bool {
        let key = FullZipPrefetchKey {
            column_index: column.index,
            bytes: self.bytes.clone(),
            target_data_type_tag: target_data_type_tag.clone(),
        };
        let state = match cache
            .get_or_insert_with_key(key, || async { Ok(FullZipPrefetchState::default()) })
            .await
        {
            Ok(state) => state,
            Err(error) => {
                log::debug!("Full-zip repetition index prefetch cache lookup failed: {error}");
                return false;
            }
        };
        state
            .complete
            .get_or_try_init(|| async {
                let size = (self.bytes.end - self.bytes.start) as u32;
                let _permit = IN_FLIGHT_BYTES.try_acquire_many(size).map_err(|_| ())?;
                self.load(column, target_data_type_tag, cache, io)
                    .await
                    .map_err(|error| {
                        log::debug!("Full-zip repetition index prefetch failed: {error}");
                    })
            })
            .await
            .is_ok()
    }

    async fn load(
        &self,
        column: &ColumnInfo,
        target_data_type_tag: &Arc<str>,
        cache: &LanceCache,
        io: &dyn EncodingsIo,
    ) -> Result<()> {
        let (buffers, _reservation) = match io.submit_request_or_sync(vec![self.bytes.clone()], 0) {
            crate::SubmittedIoRequest::Ready(result, reservation) => (result?, reservation),
            crate::SubmittedIoRequest::Pending(future) => (future.await?, None),
        };
        let [buffer] = buffers.as_slice() else {
            return Err(Error::io(
                "Full-zip index prefetch did not return one buffer",
            ));
        };
        if buffer.len() as u64 != self.bytes.end - self.bytes.start {
            return Err(Error::io(format!(
                "Full-zip index prefetch received {} bytes for range {:?}",
                buffer.len(),
                self.bytes
            )));
        }
        for page_index in self.pages.clone() {
            let (position, size) = column.page_infos[page_index].buffer_offsets_and_sizes[1];
            let start = (position - self.bytes.start) as usize;
            let end = start + size as usize;
            let cache_key = PageDataCacheKey {
                page_index: page_index as u32,
                column_index: column.index,
                view: PageCacheView::Native,
                target_data_type_tag: target_data_type_tag.clone(),
            };
            if !cache.peek_resident_with_key(&cache_key).await {
                let data = FullZipCacheableState::unvalidated(buffer.slice(start..end));
                cache
                    .insert_with_key(
                        &cache_key,
                        Arc::new(CachedPage {
                            data: Arc::new(data),
                        }),
                    )
                    .await;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
struct FullZipPrefetchState {
    complete: OnceCell<()>,
}

impl DeepSizeOf for FullZipPrefetchState {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        0
    }
}

struct FullZipPrefetchKey {
    column_index: u32,
    bytes: Range<u64>,
    target_data_type_tag: Arc<str>,
}

impl CacheKey for FullZipPrefetchKey {
    type ValueType = FullZipPrefetchState;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!(
            "fullzip_prefetch/{}/{}/{}/{}",
            self.column_index, self.bytes.start, self.bytes.end, self.target_data_type_tag
        )
        .into()
    }

    fn type_name() -> &'static str {
        "FullZipPrefetch"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.encoding.fullzip-prefetch", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.column_index);
        builder.write_u64(self.bytes.start);
        builder.write_u64(self.bytes.end);
        builder.write_str(&self.target_data_type_tag);
    }
}
