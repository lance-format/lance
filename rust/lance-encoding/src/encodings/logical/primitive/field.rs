// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::fmt::Debug;
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
use std::ops::{Deref, Range};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock, Weak};
use std::vec;

use arrow_array::{Array, cast::AsArray, make_array};
use arrow_schema::{DataType, Field as ArrowField};
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::stream::FuturesOrdered;
use futures::{FutureExt, TryStreamExt};
use itertools::Itertools;
use lance_arrow::{DataTypeExt, FieldExt, r#struct::StructArrayExt};
use lance_core::Result;
use lance_core::cache::{CacheKey, CacheKeySchema, DeepSizeOf, KeyBuilder, LanceCache};
use lance_core::datatypes::Field;
use lance_core::error::{Error, LanceOptionExt};
use log::{debug, trace};

use crate::EncodingsIo;
use crate::buffer::LanceBuffer;
use crate::compression::{
    DecompressionStrategy, PlanarDecompressionStrategy, VariableWidthOffsets,
};
use crate::data::{
    BlockInfo, DataBlock, VariableWidthBlock, concat_decoded_arrays, dictionary_batch_limit,
};
use crate::decoder::byte_views::ByteViewTask;
use crate::decoder::{
    ColumnInfo, DecodePageTask, DecodedArray, DecodedPage, DrainLimit, FilterExpression,
    IO_REQUEST_BATCH_BYTES, ListReadMode, LoadedPageShard, MessageType, PageEncoding, PageInfo,
    RequestBatch, ScheduledScanLine, SchedulerContext, StructuralDecodeArrayTask,
    StructuralFieldDecoder, StructuralFieldScheduler, StructuralPageDecoder,
    StructuralSchedulingJob, UnloadedPageShard, VariablePageDecodePlan,
};
use crate::encodings::logical::primitive::blob::{BlobDescriptionPageScheduler, BlobPageScheduler};
use crate::format::metadata::PageLayout;
use crate::format::{EncodingUtils, metadata};
use crate::repdef::{CompositeRepDefUnraveler, DefinitionInterpretation, RepDefUnraveler};

use super::blob_layers::align_older_blob_v2_page;
use super::fullzip_decode::{MAX_TILE_FILL_BYTES_PER_READ, ZippedCachePolicy};
use super::structure::StructuralProjection;
use super::{
    CachedPage, CachedPageData, ComplexAllNullScheduler, FullZipScheduler, LevelCodec,
    MiniBlockScheduler, NoCachedPageData, PageDataCacheKey, PageInitialization,
    SimpleAllNullScheduler, StructuralPageScheduler,
};
use super::{constant, planar, sparse};

mod fullzip_prefetch;

use fullzip_prefetch::FullZipIndexBlock;

#[derive(Debug)]
struct StructuralPrimitiveFieldSchedulingJob<'a> {
    scheduler: &'a StructuralPrimitiveFieldScheduler,
    mappings: Arc<[PageRangeMapping]>,
    next_page: usize,
    tile_fill_budget: Arc<AtomicU64>,
}

impl StructuralSchedulingJob for StructuralPrimitiveFieldSchedulingJob<'_> {
    fn schedule_next(&mut self, context: &mut SchedulerContext) -> Result<Vec<ScheduledScanLine>> {
        let Some(first_mapping) = self.mappings.get(self.next_page) else {
            return Ok(Vec::new());
        };
        let cur_path = context.current_path();
        // Only struct schedulers push child indices, including the synthetic root.
        let page_context = super::PageSchedulingContext {
            struct_depth: cur_path.len().saturating_sub(1),
            fsl_depth: context.fsl_depth(),
            row_group_size: context.row_group_size(),
            tile_fill_budget: Some(&self.tile_fill_budget),
        };

        // Fast path: when only a single page is touched (the common case for
        // point takes and single-page reads), schedule directly into
        // `context.io()` (which is already a `RequestBatch`) without allocating
        // an extra per-column nested `RequestBatch`.
        self.next_page += 1;
        if self.next_page == self.mappings.len() {
            let cur_page = self.scheduler.built_page(first_mapping.page_idx)?;
            trace!(
                "Scheduling {} rows across {} ranges from page with {} rows (column_index={}, page_index={})",
                first_mapping
                    .ranges_in_page
                    .iter()
                    .map(|r| r.end - r.start)
                    .sum::<u64>(),
                first_mapping.ranges_in_page.len(),
                cur_page.row_range.end - cur_page.row_range.start,
                self.scheduler.column_index,
                cur_page.page_index,
            );
            let page_decoders = cur_page.scheduler.schedule_ranges_with_context(
                &first_mapping.ranges_in_page,
                context.io(),
                page_context,
            )?;
            let mut scan_lines = Vec::with_capacity(page_decoders.len());
            if page_decoders.len() == 1 {
                let page_load_task = page_decoders.into_iter().next().unwrap();
                let page_decoder = page_load_task.decoder_fut;
                let unloaded_page = async move {
                    let page_decoder = page_decoder.await?;
                    Ok(LoadedPageShard {
                        decoder: page_decoder,
                        path: cur_path,
                    })
                }
                .boxed();
                scan_lines.push(ScheduledScanLine {
                    decoders: vec![MessageType::UnloadedPage(UnloadedPageShard(unloaded_page))],
                    rows_scheduled: page_load_task.num_rows,
                });
            } else {
                for page_load_task in page_decoders {
                    let cur_path = cur_path.clone();
                    let page_decoder = page_load_task.decoder_fut;
                    let unloaded_page = async move {
                        let page_decoder = page_decoder.await?;
                        Ok(LoadedPageShard {
                            decoder: page_decoder,
                            path: cur_path,
                        })
                    }
                    .boxed();
                    scan_lines.push(ScheduledScanLine {
                        decoders: vec![MessageType::UnloadedPage(UnloadedPageShard(unloaded_page))],
                        rows_scheduled: page_load_task.num_rows,
                    });
                }
            }
            return Ok(scan_lines);
        }

        // Pages are scheduled in row order until their reads add up to a
        // batch, then submitted together so the I/O scheduler can coalesce
        // neighbouring pages.
        let batch = Arc::new(RequestBatch::new(context.io().clone()));
        let batch_io: Arc<dyn EncodingsIo> = batch.clone();
        let mut scan_lines = Vec::new();
        let mut mapping = Some(first_mapping);
        while let Some(cur_mapping) = mapping.take() {
            let cur_page = self.scheduler.built_page(cur_mapping.page_idx)?;

            trace!(
                "Scheduling {} rows across {} ranges from page with {} rows (column_index={}, page_index={})",
                cur_mapping
                    .ranges_in_page
                    .iter()
                    .map(|r| r.end - r.start)
                    .sum::<u64>(),
                cur_mapping.ranges_in_page.len(),
                cur_page.row_range.end - cur_page.row_range.start,
                self.scheduler.column_index,
                cur_page.page_index,
            );

            let page_decoders = cur_page.scheduler.schedule_ranges_with_context(
                &cur_mapping.ranges_in_page,
                &batch_io,
                page_context,
            )?;

            scan_lines.extend(page_decoders.into_iter().map(|page_load_task| {
                let cur_path = cur_path.clone();
                let page_decoder = page_load_task.decoder_fut;
                let unloaded_page = async move {
                    let page_decoder = page_decoder.await?;
                    Ok(LoadedPageShard {
                        decoder: page_decoder,
                        path: cur_path,
                    })
                }
                .boxed();
                ScheduledScanLine {
                    decoders: vec![MessageType::UnloadedPage(UnloadedPageShard(unloaded_page))],
                    rows_scheduled: page_load_task.num_rows,
                }
            }));

            if batch.pending_bytes() < IO_REQUEST_BATCH_BYTES {
                mapping = self.mappings.get(self.next_page);
                self.next_page += usize::from(mapping.is_some());
            }
        }
        batch.flush();
        Ok(scan_lines)
    }
}

#[derive(Debug)]
struct PageInfoAndScheduler {
    page_index: usize,
    row_range: Range<u64>,
    scheduler: Box<dyn StructuralPageScheduler>,
}

enum PageRef<'a> {
    Borrowed(&'a PageInfoAndScheduler),
    Owned(Arc<PageInfoAndScheduler>),
}

impl Deref for PageRef<'_> {
    type Target = PageInfoAndScheduler;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(page) => page,
            Self::Owned(page) => page,
        }
    }
}

#[derive(Debug)]
struct CachedPageScheduler {
    #[allow(dead_code)]
    page: Arc<PageInfoAndScheduler>,
    deep_size_bytes: usize,
}

impl DeepSizeOf for CachedPageScheduler {
    fn deep_size_of_children(&self, _context: &mut lance_core::cache::Context) -> usize {
        self.deep_size_bytes
    }
}

/// A retention slot in the file's cache namespace. Each pool schedules through
/// its own weak page handles, so cache entries only manage ownership and weight.
#[derive(Debug, Clone)]
struct PooledPageSchedulerCacheKey {
    column_index: u32,
    page_index: u32,
    cache_repetition_index: bool,
    cache_value_tiles: bool,
    list_read_mode: Option<ListReadMode>,
    target_data_type_hash: u64,
}

impl PooledPageSchedulerCacheKey {
    fn list_read_mode_tag(&self) -> u8 {
        match self.list_read_mode {
            None => 0,
            Some(ListReadMode::Length) => 1,
            Some(ListReadMode::NonEmpty) => 2,
        }
    }
}

impl CacheKey for PooledPageSchedulerCacheKey {
    type ValueType = CachedPageScheduler;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!(
            "pooled_page_sched/{}/{}/{}/{}/{}/{:016x}",
            self.column_index,
            self.page_index,
            u8::from(self.cache_repetition_index),
            u8::from(self.cache_value_tiles),
            self.list_read_mode_tag(),
            self.target_data_type_hash
        )
        .into()
    }

    fn type_name() -> &'static str {
        "PooledPageScheduler"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.encoding.logical.primitive.pooled-page-scheduler", 4)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.column_index);
        builder.write_u32(self.page_index);
        builder.write_u8(u8::from(self.cache_repetition_index));
        builder.write_u8(u8::from(self.cache_value_tiles));
        builder.write_u8(self.list_read_mode_tag());
        builder.write_u64(self.target_data_type_hash);
    }
}

/// Locates a column's [`SharedColumnPages::deferred_rows`] in the pool's cache.
#[derive(Debug)]
struct DeferredRowsCacheKey {
    column_index: u32,
    target_data_type_tag: Arc<str>,
}

impl CacheKey for DeferredRowsCacheKey {
    type ValueType = Box<[AtomicU64]>;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!(
            "deferred_rows/{}/{}",
            self.column_index, self.target_data_type_tag
        )
        .into()
    }

    fn type_name() -> &'static str {
        "DeferredRows"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.encoding.logical.primitive.deferred-rows", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.column_index);
        builder.write_str(&self.target_data_type_tag);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PageSchedulerPoolKey {
    column_index: u32,
    target_data_type: DataType,
    list_read_mode: Option<ListReadMode>,
    cache_repetition_index: bool,
    cache_value_tiles: bool,
    /// Set for Blob v2, whose older pages are read by the depth of the field.
    blob_v2_layers: Option<usize>,
}

/// Shared, lazily initialized per-page scheduler storage for one column.
///
/// Strong ownership of idle initialized page schedulers lives inside the
/// pool's [`LanceCache`] (subject to its byte capacity and eviction policy).
/// This table stores only [`Weak`] fast-path handles so hot cached reads
/// upgrade in O(1) without touching the cache, while evicted entries (or
/// `LanceCache::no_cache()`) release heavy page state as soon as active reads
/// finish scheduling.
#[derive(Debug)]
struct SharedColumnPages {
    page_row_ends: Arc<[u64]>,
    pages: Box<[RwLock<Weak<PageInfoAndScheduler>>]>,
    // Records a successful speculative load for this column in this pool,
    // independently of subsequent cache eviction.
    init_lock: tokio::sync::Mutex<bool>,
    cache: Arc<LanceCache>,
    page_source: PageSchedulerSource,
    column_index: u32,
    target_data_type_tag: Arc<str>,
    target_data_type_hash: u64,
    /// Rows that earlier requests read from each page without initializing
    /// it. See [`SparseInitialization`]. Shared through `cache` because dataset
    /// reads open a new reader, and so a new pool, for every request.
    deferred_rows: tokio::sync::OnceCell<Arc<Box<[AtomicU64]>>>,
    #[cfg(test)]
    page_inits: Arc<AtomicU64>,
}

impl SharedColumnPages {
    fn try_new(
        column_info: Arc<ColumnInfo>,
        decompressors: Arc<dyn DecompressionStrategy>,
        cache_repetition_index: bool,
        target_field: &Field,
        list_read_mode: Option<ListReadMode>,
        cache: Arc<LanceCache>,
        #[cfg(test)] page_inits: Arc<AtomicU64>,
    ) -> Result<Self> {
        let page_row_ends = StructuralPrimitiveFieldScheduler::page_row_ends(&column_info)?;
        let num_pages = page_row_ends.len();
        let mut pages = Vec::with_capacity(num_pages);
        pages.resize_with(num_pages, || RwLock::new(Weak::new()));
        let target_data_type = target_field.data_type();
        // Arrow's hash orders child field metadata consistently across reopens.
        let target_data_type_hash =
            BuildHasherDefault::<DefaultHasher>::default().hash_one(&target_data_type);
        let mut target_data_type_tag = format!("{target_data_type:?}");
        if list_read_mode.is_some() {
            target_data_type_tag.push_str(":structure");
        }
        let column_index = column_info.index;
        Ok(Self {
            page_row_ends: page_row_ends.into(),
            pages: pages.into_boxed_slice(),
            init_lock: tokio::sync::Mutex::new(false),
            cache,
            page_source: PageSchedulerSource {
                column_info,
                decompressors,
                cache_repetition_index,
                target_field: target_field.clone(),
                num_layers: 0,
                list_read_mode,
            },
            column_index,
            target_data_type_tag: target_data_type_tag.into(),
            target_data_type_hash,
            deferred_rows: tokio::sync::OnceCell::new(),
            #[cfg(test)]
            page_inits,
        })
    }

    fn page_row_range(&self, page_index: usize) -> Range<u64> {
        let start = match page_index.checked_sub(1) {
            Some(previous) => self.page_row_ends[previous],
            None => 0,
        };
        start..self.page_row_ends[page_index]
    }

    fn upgrade_page(&self, page_index: usize) -> Option<Arc<PageInfoAndScheduler>> {
        self.pages
            .get(page_index)
            .and_then(|slot| slot.read().unwrap().upgrade())
    }

    fn built_page(&self, page_index: usize) -> Result<Arc<PageInfoAndScheduler>> {
        self.upgrade_page(page_index).ok_or_else(|| {
            Error::internal(format!(
                "Page {page_index} of column {} was scheduled but not initialized; the scheduled ranges must be covered by the ranges passed to initialize",
                self.column_index
            ))
        })
    }

    fn try_pin_initialized(
        &self,
        requested_ranges: Option<&[Range<u64>]>,
        pinned: &mut crate::decoder::PinnedPages,
    ) -> bool {
        let start_len = pinned.len();
        match requested_ranges {
            None => {
                for idx in 0..self.pages.len() {
                    if let Some(page) = self.upgrade_page(idx) {
                        pinned.push(page as Arc<dyn Any + Send + Sync>);
                    } else {
                        pinned.truncate(start_len);
                        return false;
                    }
                }
                true
            }
            Some(ranges) => {
                for (idx, _, _) in page_slices(&self.page_row_ends, ranges) {
                    let Some(page) = self.upgrade_page(idx) else {
                        pinned.truncate(start_len);
                        return false;
                    };
                    pinned.push(page as Arc<dyn Any + Send + Sync>);
                }
                true
            }
        }
    }

    async fn initialize_and_pin(
        &self,
        requested_ranges: Option<&[Range<u64>]>,
        context: &SchedulerContext,
    ) -> Result<crate::decoder::PinnedPages> {
        let page_indices = match requested_ranges {
            None => (0..self.page_row_ends.len()).collect::<Vec<_>>(),
            Some(ranges) => pages_overlapping_ranges(&self.page_row_ends, ranges),
        };
        let mut pinned = crate::decoder::PinnedPages::with_capacity(page_indices.len());
        let mut all_ready = true;
        for &idx in &page_indices {
            if let Some(page) = self.upgrade_page(idx) {
                pinned.push(page as Arc<dyn Any + Send + Sync>);
            } else {
                all_ready = false;
                break;
            }
        }
        if all_ready {
            return Ok(pinned);
        }

        let mut did_prefetch = self.init_lock.lock().await;
        pinned.clear();
        let mut missing_indices = Vec::new();
        for &idx in &page_indices {
            if let Some(page) = self.upgrade_page(idx) {
                pinned.push(page as Arc<dyn Any + Send + Sync>);
            } else {
                missing_indices.push(idx);
            }
        }
        if missing_indices.is_empty() {
            return Ok(pinned);
        }

        let mut built_pages = Vec::with_capacity(missing_indices.len());
        for page_index in missing_indices {
            let page_info = self
                .page_source
                .column_info
                .page_infos
                .get(page_index)
                .ok_or_else(|| {
                    Error::internal(format!(
                        "Page {page_index} is out of bounds for column {} with {} pages",
                        self.column_index,
                        self.page_source.column_info.page_infos.len()
                    ))
                })?;
            let aligned = self.page_source.align_older_page(page_info);
            built_pages.push(StructuralPrimitiveFieldScheduler::page_info_to_scheduler(
                aligned.as_ref().unwrap_or(page_info),
                page_index,
                self.page_row_range(page_index),
                self.page_source.decompressors.as_ref(),
                self.page_source.cache_repetition_index,
                &self.page_source.target_field,
                self.page_source.list_read_mode,
            )?);
        }

        let num_built = built_pages.len();
        let mut page_cached_sizes = vec![0usize; num_built];
        let deferred_rows = match requested_ranges {
            Some(_) => Some(
                self.deferred_rows
                    .get_or_try_init(|| {
                        let num_pages = self.page_row_ends.len();
                        self.cache.get_or_insert_with_key(
                            DeferredRowsCacheKey {
                                column_index: self.column_index,
                                target_data_type_tag: self.target_data_type_tag.clone(),
                            },
                            move || async move {
                                Ok((0..num_pages).map(|_| AtomicU64::new(0)).collect())
                            },
                        )
                    })
                    .await?,
            ),
            None => None,
        };
        let sparse = requested_ranges.map(|ranges| {
            SparseInitialization::new(
                &self.page_row_ends,
                ranges,
                context.io().as_ref(),
                deferred_rows.map(|rows| &rows[..]),
            )
        });
        let (mut misses, deferred) = find_cache_misses_in_slice(
            &mut built_pages,
            0..num_built,
            self.column_index,
            &self.target_data_type_tag,
            &self.cache,
            Some(&mut page_cached_sizes),
            sparse.as_ref(),
        )
        .await?;
        if self.page_source.cache_repetition_index
            && !context.io().has_payload_read_budget()
            && !*did_prefetch
            && !misses.is_empty()
            && page_indices.len() < self.pages.len()
        {
            let column = &self.page_source.column_info;
            let io = context.unbatched_io();
            if let Some(block) = FullZipIndexBlock::find(
                column,
                &built_pages,
                &misses,
                &self.cache,
                io,
                &self.target_data_type_tag,
            ) && block.has_unrequested_pages(&page_indices)
                && block
                    .prefetch(column, &self.target_data_type_tag, &self.cache, io)
                    .await
            {
                *did_prefetch = true;
                let mut still_missing = Vec::with_capacity(misses.len());
                for miss in misses {
                    let page = &mut built_pages[miss.page_idx];
                    if miss.can_prefetch
                        && block.pages.contains(&page.page_index)
                        && let Ok(Some(cached)) =
                            load_cached_page(&self.cache, &miss.cache_key, page).await
                    {
                        page_cached_sizes[miss.page_idx] = cached.data.deep_size_of();
                    } else {
                        still_missing.push(miss);
                    }
                }
                misses = still_missing;
            }
        }
        if !misses.is_empty() {
            let all_ranges = StructuralPrimitiveFieldScheduler::initialization_ranges(&misses);
            let buffers = read_page_initialization_buffers(context.io(), all_ranges).await?;
            let miss_sizes = initialize_cache_misses_in_slice(
                &mut built_pages,
                misses,
                buffers,
                self.cache.clone(),
                context.io(),
            )
            .await?;
            for (slot_idx, size) in miss_sizes {
                page_cached_sizes[slot_idx] = size;
            }
        }

        let cache_enabled = self.cache.capacity_bytes().is_none_or(|cap| cap > 0);
        #[cfg(test)]
        self.page_inits
            .fetch_add(built_pages.len() as u64, Ordering::Relaxed);
        for (position, (page, cached_size_bytes)) in
            built_pages.into_iter().zip(page_cached_sizes).enumerate()
        {
            let page_index = page.page_index;
            let deep_size_bytes = std::mem::size_of::<PageInfoAndScheduler>()
                .saturating_add(page.scheduler.estimated_size_bytes())
                .saturating_add(cached_size_bytes);
            // A deferred page holds no metadata, so rebuilding it is cheap, and
            // keeping it out of the pool lets a later request initialize it.
            let is_deferred = deferred.binary_search(&position).is_ok();
            let arc = Arc::new(page);
            if cache_enabled
                && !is_deferred
                && let Ok(page_index_u32) = u32::try_from(page_index)
            {
                let cache_key = PooledPageSchedulerCacheKey {
                    column_index: self.column_index,
                    page_index: page_index_u32,
                    cache_repetition_index: self.page_source.cache_repetition_index,
                    cache_value_tiles: self.page_source.cache_repetition_index
                        && self.page_source.target_field.is_blob_v2(),
                    list_read_mode: self.page_source.list_read_mode,
                    target_data_type_hash: self.target_data_type_hash,
                };
                self.cache
                    .insert_with_key(
                        &cache_key,
                        Arc::new(CachedPageScheduler {
                            page: arc.clone(),
                            deep_size_bytes,
                        }),
                    )
                    .await;
            }
            // Write the weak pointer only while holding `init_lock` and after
            // confirming no active read already holds an Arc for this page.
            *self.pages[page_index].write().unwrap() = Arc::downgrade(&arc);
            pinned.push(arc as Arc<dyn Any + Send + Sync>);
        }
        Ok(pinned)
    }

    #[cfg(test)]
    fn live_page_count(&self) -> usize {
        self.pages
            .iter()
            .filter(|slot| slot.read().unwrap().upgrade().is_some())
            .count()
    }
}

/// File-scoped pool of lazily initialized per-column page schedulers backed by
/// a fixed [`LanceCache`].
///
/// Sharing initialized page schedulers across projections and repeated reads on
/// the same file avoids rebuilding page schedulers and re-fetching page metadata
/// (chunk indices, dictionaries, repetition indices) on every read, while
/// keeping idle page memory strictly bounded by the pool's `LanceCache` and
/// releasing column metadata as soon as no cached projection references it.
#[derive(Debug)]
pub struct PageSchedulerPool {
    cache: Arc<LanceCache>,
    columns: RwLock<HashMap<PageSchedulerPoolKey, Weak<SharedColumnPages>>>,
    next_prune_at: AtomicUsize,
    #[cfg(test)]
    page_inits: Arc<AtomicU64>,
}

impl PageSchedulerPool {
    const INITIAL_PRUNE_THRESHOLD: usize = 64;

    /// Create a pool backed by `cache`, automatically isolating all cache keys
    /// (both pooled page schedulers and per-page metadata) under a unique pool
    /// prefix so callers passing a shared un-prefixed `LanceCache` across
    /// multiple files cannot collide.
    pub fn new(cache: Arc<LanceCache>) -> Self {
        static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);
        let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        let pool_cache = cache
            .with_key_prefix("page_pool")
            .with_key_prefix(&pool_id.to_string());
        Self::new_with_file_scoped_cache(Arc::new(pool_cache))
    }

    /// Create a pool backed by a `LanceCache` namespace for one file identity.
    /// Reopens in the same namespace reuse portable page metadata. Each pool
    /// initializes its own page schedulers and replaces the previous retention
    /// slot for that page. Active reads keep their own pins across replacements.
    pub fn new_with_file_scoped_cache(file_scoped_cache: Arc<LanceCache>) -> Self {
        Self {
            cache: file_scoped_cache,
            columns: RwLock::new(HashMap::new()),
            next_prune_at: AtomicUsize::new(Self::INITIAL_PRUNE_THRESHOLD),
            #[cfg(test)]
            page_inits: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn cache(&self) -> &Arc<LanceCache> {
        &self.cache
    }

    #[cfg(test)]
    pub(crate) fn live_page_count(&self) -> usize {
        self.columns
            .read()
            .unwrap()
            .values()
            .filter_map(Weak::upgrade)
            .map(|col| col.live_page_count())
            .sum()
    }

    #[cfg(test)]
    pub(crate) fn live_column_count(&self) -> usize {
        self.columns
            .read()
            .unwrap()
            .values()
            .filter(|col| col.strong_count() > 0)
            .count()
    }

    #[cfg(test)]
    pub(crate) fn page_init_count(&self) -> u64 {
        self.page_inits.load(Ordering::Acquire)
    }

    fn get_or_try_init(
        &self,
        column_info: Arc<ColumnInfo>,
        decompressors: Arc<dyn DecompressionStrategy>,
        cache_repetition_index: bool,
        target_field: &Field,
        num_layers: usize,
        list_read_mode: Option<ListReadMode>,
    ) -> Result<Arc<SharedColumnPages>> {
        let key = PageSchedulerPoolKey {
            column_index: column_info.index,
            target_data_type: target_field.data_type(),
            list_read_mode,
            cache_repetition_index,
            cache_value_tiles: cache_repetition_index && target_field.is_blob_v2(),
            blob_v2_layers: target_field.is_blob_v2().then_some(num_layers),
        };
        if let Some(existing) = self
            .columns
            .read()
            .unwrap()
            .get(&key)
            .and_then(Weak::upgrade)
        {
            return Ok(existing);
        }
        let mut created = SharedColumnPages::try_new(
            column_info,
            decompressors,
            cache_repetition_index,
            target_field,
            list_read_mode,
            self.cache.clone(),
            #[cfg(test)]
            self.page_inits.clone(),
        )?;
        created.page_source.num_layers = num_layers;
        let created = Arc::new(created);
        let mut guard = self.columns.write().unwrap();
        if guard.len() >= self.next_prune_at.load(Ordering::Relaxed) {
            guard.retain(|_, weak| weak.strong_count() > 0);
            self.next_prune_at.store(
                guard
                    .len()
                    .saturating_mul(2)
                    .max(Self::INITIAL_PRUNE_THRESHOLD),
                Ordering::Relaxed,
            );
        }
        if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
            return Ok(existing);
        }
        guard.insert(key, Arc::downgrade(&created));
        Ok(created)
    }
}

/// Everything needed to build a page scheduler from its `PageInfo` on demand.
///
/// Building a page scheduler clones buffer tables and instantiates
/// decompressors, so a column with hundreds of thousands of pages must not pay
/// for every page on every read. The field scheduler keeps this source and
/// builds only the pages `initialize` is asked to cover.
#[derive(Debug)]
struct PageSchedulerSource {
    column_info: Arc<ColumnInfo>,
    decompressors: Arc<dyn DecompressionStrategy>,
    cache_repetition_index: bool,
    target_field: Field,
    /// How many validity and list layers a page of the field stores.
    num_layers: usize,
    list_read_mode: Option<ListReadMode>,
}

impl PageSchedulerSource {
    fn align_older_page(&self, page: &PageInfo) -> Option<PageInfo> {
        align_older_blob_v2_page(page, &self.target_field, self.num_layers)
    }
}

/// A scheduler for a leaf node
///
/// Here we look at the layout of the various pages and delegate scheduling to a scheduler
/// appropriate for the layout of the page.
#[derive(Debug)]
pub struct StructuralPrimitiveFieldScheduler {
    /// Exclusive end row of every page in the column, in page order, so page
    /// `i` covers `page_row_ends[i - 1]..page_row_ends[i]` (page 0 starts at 0).
    page_row_ends: Vec<u64>,
    /// Page schedulers built so far, ordered by `page_index`. After
    /// `initialize` this holds exactly the pages the requested ranges touch,
    /// or every page when no ranges were given. Unused when `shared_pages` is
    /// `Some`.
    page_schedulers: Vec<PageInfoAndScheduler>,
    /// Metadata to build pages that are not in `page_schedulers` yet. `None`
    /// once every page has been built or when `shared_pages` is `Some`.
    page_source: Option<PageSchedulerSource>,
    /// Shared lock-free per-page storage when constructed from a
    /// [`PageSchedulerPool`] for reusable scheduling across reads.
    shared_pages: Option<Arc<SharedColumnPages>>,
    column_index: u32,
    target_data_type_tag: Arc<str>,
}

impl StructuralPrimitiveFieldScheduler {
    /// Creates the scheduler and builds every page scheduler up front.
    ///
    /// This pays for all pages of the column on every read. Prefer
    /// [`Self::try_new_lazy`], which builds only the pages a read touches.
    #[deprecated(
        since = "13.0.0",
        note = "builds every page scheduler eagerly; use try_new_lazy"
    )]
    pub fn try_new(
        column_info: &ColumnInfo,
        decompressors: &dyn DecompressionStrategy,
        cache_repetition_index: bool,
        target_field: &Field,
    ) -> Result<Self> {
        let page_row_ends = Self::page_row_ends(column_info)?;
        let mut page_schedulers = Vec::with_capacity(page_row_ends.len());
        let mut row_start = 0_u64;
        for (page_index, (page_info, &row_end)) in column_info
            .page_infos
            .iter()
            .zip(&page_row_ends)
            .enumerate()
        {
            page_schedulers.push(Self::page_info_to_scheduler(
                page_info,
                page_index,
                row_start..row_end,
                decompressors,
                cache_repetition_index,
                target_field,
                None,
            )?);
            row_start = row_end;
        }
        Ok(Self {
            page_row_ends,
            page_schedulers,
            page_source: None,
            shared_pages: None,
            column_index: column_info.index,
            target_data_type_tag: format!("{:?}", target_field.data_type()).into(),
        })
    }

    /// Creates the scheduler without building any page schedulers.
    ///
    /// Only the per-page row boundaries are computed here. Page schedulers
    /// are built in [`StructuralFieldScheduler::initialize`] for the pages the
    /// requested ranges touch (or for every page when no ranges are given), so
    /// a small read from a column with many pages stays cheap.
    pub fn try_new_lazy(
        column_info: Arc<ColumnInfo>,
        decompressors: Arc<dyn DecompressionStrategy>,
        cache_repetition_index: bool,
        target_field: &Field,
    ) -> Result<Self> {
        Ok(Self {
            page_row_ends: Self::page_row_ends(&column_info)?,
            page_schedulers: Vec::new(),
            column_index: column_info.index,
            target_data_type_tag: format!("{:?}", target_field.data_type()).into(),
            page_source: Some(PageSchedulerSource {
                column_info,
                decompressors,
                cache_repetition_index,
                target_field: target_field.clone(),
                num_layers: 0,
                list_read_mode: None,
            }),
            shared_pages: None,
        })
    }

    /// Creates a reusable scheduler backed by a file-scoped [`PageSchedulerPool`].
    pub(crate) fn try_new_pooled(
        column_info: Arc<ColumnInfo>,
        decompressors: Arc<dyn DecompressionStrategy>,
        cache_repetition_index: bool,
        target_field: &Field,
        num_layers: usize,
        list_read_mode: Option<ListReadMode>,
        pool: &PageSchedulerPool,
    ) -> Result<Self> {
        let shared = pool.get_or_try_init(
            column_info,
            decompressors,
            cache_repetition_index,
            target_field,
            num_layers,
            list_read_mode,
        )?;
        let column_index = shared.column_index;
        let target_data_type_tag = shared.target_data_type_tag.clone();
        Ok(Self {
            page_row_ends: Vec::new(),
            page_schedulers: Vec::new(),
            page_source: None,
            shared_pages: Some(shared),
            column_index,
            target_data_type_tag,
        })
    }

    /// Sets how many validity and list layers a page of the field stores: one for the
    /// field and one for each parent. Older Blob v2 pages are recognized by it.
    pub(crate) fn with_num_layers(mut self, num_layers: usize) -> Self {
        if let Some(source) = &mut self.page_source {
            source.num_layers = num_layers;
        }
        self
    }

    pub(crate) fn with_optional_list_read_mode(mut self, mode: Option<ListReadMode>) -> Self {
        debug_assert!(self.shared_pages.is_none());
        if let Some(source) = &mut self.page_source {
            source.list_read_mode = mode;
        }
        if mode.is_some() {
            self.target_data_type_tag = format!("{}:structure", self.target_data_type_tag).into();
        }
        self
    }

    fn page_row_ends_slice(&self) -> &[u64] {
        match &self.shared_pages {
            Some(shared) => &shared.page_row_ends,
            None => &self.page_row_ends,
        }
    }

    /// Exclusive end row of every page of `column_info`, in page order.
    fn page_row_ends(column_info: &ColumnInfo) -> Result<Vec<u64>> {
        let mut page_row_ends = Vec::with_capacity(column_info.page_infos.len());
        let mut row_start = 0_u64;
        for (page_index, page_info) in column_info.page_infos.iter().enumerate() {
            let row_end = row_start.checked_add(page_info.num_rows).ok_or_else(|| {
                Error::invalid_input_source(
                    format!(
                        "Page row range overflowed for column {} at page {page_index}: start={row_start}, rows={}",
                        column_info.index, page_info.num_rows
                    )
                    .into(),
                )
            })?;
            page_row_ends.push(row_end);
            row_start = row_end;
        }
        Ok(page_row_ends)
    }

    #[cfg(test)]
    pub(super) fn from_test_pages<P: StructuralPageScheduler + 'static>(
        pages: impl IntoIterator<Item = (Range<u64>, P)>,
    ) -> Self {
        let pages = pages
            .into_iter()
            .enumerate()
            .map(
                |(page_index, (row_range, scheduler))| PageInfoAndScheduler {
                    page_index,
                    row_range,
                    scheduler: Box::new(scheduler),
                },
            )
            .collect();
        Self::from_page_schedulers(pages, 0, Arc::from("test"))
    }

    /// Wraps already-built page schedulers; nothing is built lazily.
    #[cfg(test)]
    fn from_page_schedulers(
        page_schedulers: Vec<PageInfoAndScheduler>,
        column_index: u32,
        target_data_type_tag: Arc<str>,
    ) -> Self {
        Self {
            page_row_ends: page_schedulers
                .iter()
                .map(|page| page.row_range.end)
                .collect(),
            page_schedulers,
            page_source: None,
            shared_pages: None,
            column_index,
            target_data_type_tag,
        }
    }

    fn page_row_range(&self, page_index: usize) -> Range<u64> {
        let start = match page_index.checked_sub(1) {
            Some(previous) => self.page_row_ends[previous],
            None => 0,
        };
        start..self.page_row_ends[page_index]
    }

    /// Position of `page_index` in `page_schedulers` if it has been built.
    fn built_page_position(&self, page_index: usize) -> Option<usize> {
        self.page_schedulers
            .binary_search_by_key(&page_index, |page| page.page_index)
            .ok()
    }

    fn built_page(&self, page_index: usize) -> Result<PageRef<'_>> {
        if let Some(shared) = &self.shared_pages {
            return shared.built_page(page_index).map(PageRef::Owned);
        }
        let position = self.built_page_position(page_index).ok_or_else(|| {
            Error::internal(format!(
                "Page {page_index} of column {} was scheduled but not initialized; the scheduled ranges must be covered by the ranges passed to initialize",
                self.column_index
            ))
        })?;
        Ok(PageRef::Borrowed(&self.page_schedulers[position]))
    }

    /// Builds the schedulers for `page_indices` (ascending) that do not exist
    /// yet and returns the positions of all of them in `page_schedulers`.
    fn build_pages(&mut self, page_indices: &[usize]) -> Result<Vec<usize>> {
        if let Some(source) = &self.page_source {
            let mut missing = Vec::new();
            for &page_index in page_indices {
                if self.built_page_position(page_index).is_some() {
                    continue;
                }
                let page_info = source
                    .column_info
                    .page_infos
                    .get(page_index)
                    .ok_or_else(|| {
                        Error::internal(format!(
                            "Page {page_index} is out of bounds for column {} with {} pages",
                            self.column_index,
                            source.column_info.page_infos.len()
                        ))
                    })?;
                let aligned = source.align_older_page(page_info);
                missing.push(Self::page_info_to_scheduler(
                    aligned.as_ref().unwrap_or(page_info),
                    page_index,
                    self.page_row_range(page_index),
                    source.decompressors.as_ref(),
                    source.cache_repetition_index,
                    &source.target_field,
                    source.list_read_mode,
                )?);
            }
            if !missing.is_empty() {
                self.page_schedulers = std::mem::take(&mut self.page_schedulers)
                    .into_iter()
                    .merge_by(missing, |built, new| built.page_index < new.page_index)
                    .collect();
            }
            if self.page_schedulers.len() == self.page_row_ends.len() {
                self.page_source = None;
            }
        }
        page_indices
            .iter()
            .map(|&page_index| {
                self.built_page_position(page_index).ok_or_else(|| {
                    Error::internal(format!(
                        "Page {page_index} of column {} is missing after construction",
                        self.column_index
                    ))
                })
            })
            .collect()
    }

    fn page_layout_to_scheduler(
        page_info: &PageInfo,
        page_layout: &PageLayout,
        decompressors: &dyn DecompressionStrategy,
        cache_repetition_index: bool,
        target_field: &Field,
        list_read_mode: Option<ListReadMode>,
        allow_simple_sharding: bool,
    ) -> Result<Box<dyn StructuralPageScheduler>> {
        use metadata::page_layout::Layout;
        Ok(match page_layout.layout.as_ref().expect_ok()? {
            Layout::MiniBlockLayout(mini_block) => {
                // Only a 2.3 dense Planar page declares the top-level row count that
                // its repetition index must cover; stable pages keep their mapping.
                let planar_page_rows = matches!(&page_info.encoding, PageEncoding::Planar(_))
                    .then_some(page_info.num_rows);
                let mut scheduler = MiniBlockScheduler::try_new(
                    &page_info.buffer_offsets_and_sizes,
                    page_info.priority,
                    planar_page_rows,
                    mini_block,
                    decompressors,
                )?;
                if allow_simple_sharding && list_read_mode.is_none() {
                    scheduler.enable_sharding_for(&target_field.data_type());
                }
                scheduler.structural_projection = list_read_mode.map(|mode| StructuralProjection {
                    mode,
                    data_type: target_field.data_type(),
                });
                Box::new(scheduler)
            }
            Layout::FullZipLayout(full_zip) => {
                let mut scheduler = FullZipScheduler::try_new(
                    &page_info.buffer_offsets_and_sizes,
                    page_info.priority,
                    page_info.num_rows,
                    full_zip,
                    decompressors,
                )?;
                scheduler.cache_policy = if !cache_repetition_index {
                    ZippedCachePolicy::None
                } else if target_field.is_blob_v2() {
                    ZippedCachePolicy::IndexAndValueTiles
                } else {
                    ZippedCachePolicy::RepIndexOnly
                };
                scheduler.allow_simple_sharding = allow_simple_sharding;
                scheduler.structural_projection = list_read_mode.map(|mode| StructuralProjection {
                    mode,
                    data_type: target_field.data_type(),
                });
                Box::new(scheduler)
            }
            Layout::ConstantLayout(constant_layout) => {
                let def_meaning = constant_layout
                    .layers
                    .iter()
                    .map(|l| EncodingUtils::try_repdef_layer_to_def_interp(*l))
                    .collect::<Result<Vec<_>>>()?;
                let has_scalar_value = constant_layout.inline_value.is_some()
                    || page_info.buffer_offsets_and_sizes.len() == 1
                    || page_info.buffer_offsets_and_sizes.len() == 3;
                if has_scalar_value {
                    let mut scheduler = constant::ConstantPageScheduler::try_new(
                        page_info.buffer_offsets_and_sizes.clone(),
                        constant_layout.inline_value.clone(),
                        target_field.data_type(),
                        def_meaning.into(),
                    )?;
                    scheduler.structural_projection =
                        list_read_mode.map(|mode| StructuralProjection {
                            mode,
                            data_type: target_field.data_type(),
                        });
                    Box::new(scheduler) as Box<dyn StructuralPageScheduler>
                } else if def_meaning.len() == 1
                    && def_meaning[0] == DefinitionInterpretation::NullableItem
                {
                    if matches!(target_field.data_type(), DataType::Struct(fields) if fields.is_empty())
                    {
                        // Dense empty structs use the all-null layout only as
                        // a row-count marker. Preserve their all-valid read
                        // behavior; sparse pages carry real struct validity.
                        Box::new(ComplexAllNullScheduler::new(
                            vec![(0, 0), (0, 0)].into(),
                            Arc::new([DefinitionInterpretation::AllValidItem]),
                            LevelCodec::Uncompressed,
                            LevelCodec::Uncompressed,
                            0,
                            0,
                        )) as Box<dyn StructuralPageScheduler>
                    } else {
                        Box::new(SimpleAllNullScheduler::default())
                            as Box<dyn StructuralPageScheduler>
                    }
                } else {
                    // RLE levels select a validated cache representation; other
                    // block compressions keep flowing through the eager decompressor.
                    let rep_codec = LevelCodec::try_new(
                        constant_layout.rep_compression.as_ref(),
                        decompressors,
                    )?;
                    let def_codec = LevelCodec::try_new(
                        constant_layout.def_compression.as_ref(),
                        decompressors,
                    )?;

                    Box::new(ComplexAllNullScheduler::new(
                        page_info.buffer_offsets_and_sizes.clone(),
                        def_meaning.into(),
                        rep_codec,
                        def_codec,
                        constant_layout.num_rep_values,
                        constant_layout.num_def_values,
                    )) as Box<dyn StructuralPageScheduler>
                }
            }
            Layout::BlobLayout(blob) => {
                let inner_scheduler = Self::page_layout_to_scheduler(
                    page_info,
                    blob.inner_layout.as_ref().expect_ok()?.as_ref(),
                    decompressors,
                    cache_repetition_index,
                    target_field,
                    None,
                    false,
                )?;
                let def_meaning = blob
                    .layers
                    .iter()
                    .map(|l| EncodingUtils::try_repdef_layer_to_def_interp(*l))
                    .collect::<Result<Vec<_>>>()?;
                // Older writers accepted blobs inside a list but dropped the repetition
                // levels, so nothing in the page says which row a blob belongs to.
                if def_meaning.iter().any(DefinitionInterpretation::is_list) {
                    return Err(Error::corrupt_file_named(
                        &target_field.name,
                        "the blobs of this field are inside a list, but the file does not record \
                         which row each blob belongs to, so the lists cannot be read",
                    ));
                }
                if matches!(target_field.data_type(), DataType::Struct(_)) {
                    // User wants to decode blob into struct
                    let mut scheduler =
                        BlobDescriptionPageScheduler::new(inner_scheduler, def_meaning.into());
                    scheduler.structural_projection =
                        list_read_mode.map(|mode| StructuralProjection {
                            mode,
                            data_type: target_field.data_type(),
                        });
                    Box::new(scheduler)
                } else {
                    // User wants to decode blob into binary data
                    let mut scheduler = BlobPageScheduler::new(
                        inner_scheduler,
                        page_info.priority,
                        page_info.num_rows,
                        def_meaning.into(),
                    );
                    scheduler.omit_values = list_read_mode.is_some();
                    Box::new(scheduler)
                }
            }
        })
    }

    fn page_info_to_scheduler(
        page_info: &PageInfo,
        page_index: usize,
        row_range: Range<u64>,
        decompressors: &dyn DecompressionStrategy,
        cache_repetition_index: bool,
        target_field: &Field,
        list_read_mode: Option<ListReadMode>,
    ) -> Result<PageInfoAndScheduler> {
        if let PageEncoding::Planar(layout) = &page_info.encoding {
            let scheduler = if layout.sparse().is_some() {
                Box::new(
                    sparse::planar::PlanarSparseScheduler::try_new(
                        page_info,
                        layout,
                        target_field,
                        decompressors,
                    )?
                    .with_value_tile_cache(cache_repetition_index && target_field.is_blob_v2())
                    .with_structural_projection(list_read_mode.map(|mode| StructuralProjection {
                        mode,
                        data_type: target_field.data_type(),
                    })),
                ) as Box<dyn StructuralPageScheduler>
            } else {
                let decompressors =
                    PlanarDecompressionStrategy::with_field(decompressors, target_field);
                planar::validate_page(page_info, layout, target_field, &decompressors)?;
                Self::page_layout_to_scheduler(
                    page_info,
                    &layout.dense_execution_layout()?,
                    &decompressors,
                    cache_repetition_index,
                    target_field,
                    list_read_mode,
                    true,
                )?
            };
            return Ok(PageInfoAndScheduler {
                page_index,
                row_range,
                scheduler,
            });
        }
        let page_layout = page_info.encoding.as_structural();
        let scheduler = Self::page_layout_to_scheduler(
            page_info,
            page_layout,
            decompressors,
            cache_repetition_index,
            target_field,
            list_read_mode,
            true,
        )?;
        Ok(PageInfoAndScheduler {
            page_index,
            row_range,
            scheduler,
        })
    }
}

/// One page's slice of a scheduling request: the page's index and the
/// page-local row sub-ranges (relative to the page's first row) of the request
/// that fall in it.
#[derive(Debug)]
struct PageRangeMapping {
    page_idx: usize,
    ranges_in_page: Vec<Range<u64>>,
}

/// A single struct read can have many columns with the same page boundaries.
/// Borrow the boundaries only while building jobs. Each job retains its own
/// cursor into the shared immutable page splits.
#[doc(hidden)]
pub struct StructuralSelection<'r, 's> {
    pub(crate) ranges: &'r [Range<u64>],
    mappings: HashMap<&'s [u64], Arc<[PageRangeMapping]>>,
}

impl<'r, 's> StructuralSelection<'r, 's> {
    pub(crate) fn try_new(ranges: &'r [Range<u64>]) -> Result<Self> {
        Self::validate(ranges)?;
        Ok(Self {
            ranges,
            mappings: HashMap::new(),
        })
    }

    fn pages(&mut self, ends: &'s [u64]) -> Arc<[PageRangeMapping]> {
        // Avoid hashing a large page directory for point lookups and scans.
        if self.ranges.len() <= ends.len() {
            return map_ranges_to_pages(ends, self.ranges).into();
        }
        self.mappings
            .entry(ends)
            .or_insert_with(|| map_ranges_to_pages(ends, self.ranges).into())
            .clone()
    }

    pub(crate) fn validate(ranges: &[Range<u64>]) -> Result<()> {
        for (range_idx, range) in ranges.iter().enumerate() {
            if range.start > range.end {
                return Err(Error::invalid_input(format!(
                    "Requested row range {range_idx} is reversed: {}..{}",
                    range.start, range.end
                )));
            }
            if range_idx > 0 {
                let previous = &ranges[range_idx - 1];
                if previous.start >= range.start || previous.end > range.start {
                    return Err(Error::invalid_input(format!(
                        "Requested row ranges overlap or are not strictly ordered at index {range_idx}: {previous:?}, then {range:?}"
                    )));
                }
            }
        }

        Ok(())
    }
}

/// Jump over gaps in either sorted sequence. A range spanning several pages
/// stays at the front until its last page. Metadata lookups need only the page
/// indices and can skip all the intervening ranges without materializing them.
fn page_slices<'a>(
    ends: &'a [u64],
    mut ranges: &'a [Range<u64>],
) -> impl Iterator<Item = (usize, Range<u64>, &'a [Range<u64>])> {
    let mut idx = 0;
    std::iter::from_fn(move || {
        while ranges.first().is_some_and(Range::is_empty) {
            ranges = &ranges[1..];
        }
        let first = ranges.first()?;
        let next_row = if idx == 0 {
            first.start
        } else {
            first.start.max(ends[idx - 1])
        };
        if *ends.get(idx)? <= next_row {
            idx += ends[idx..].partition_point(|&end| end <= next_row);
        }
        let end = *ends.get(idx)?;
        let start = if idx == 0 { 0 } else { ends[idx - 1] };
        let count = if first.end >= end {
            1
        } else if ranges.last().is_some_and(|range| range.start < end) {
            ranges.len()
        } else {
            1 + ranges[1..].partition_point(|range| range.start < end)
        };
        let page = &ranges[..count];
        ranges = &ranges[count - usize::from(page[count - 1].end > end)..];
        idx += 1;
        Some((idx - 1, start..end, page))
    })
}

fn map_ranges_to_pages(ends: &[u64], ranges: &[Range<u64>]) -> Vec<PageRangeMapping> {
    page_slices(ends, ranges)
        .map(|(page_idx, page, ranges)| {
            let mut ranges_in_page = Vec::with_capacity(ranges.len());
            for range in ranges.iter().filter(|range| !range.is_empty()) {
                let start = range.start.max(page.start) - page.start;
                let end = range.end.min(page.end) - page.start;
                ranges_in_page.push(start..end);
            }
            PageRangeMapping {
                page_idx,
                ranges_in_page,
            }
        })
        .collect()
}

fn pages_overlapping_ranges(ends: &[u64], ranges: &[Range<u64>]) -> Vec<usize> {
    page_slices(ends, ranges).map(|(idx, _, _)| idx).collect()
}

#[derive(Debug)]
struct PageCacheMiss {
    /// Position of the page in `StructuralPrimitiveFieldScheduler::page_schedulers`,
    /// which holds only the built pages and so may differ from `page_index`.
    page_idx: usize,
    cache_key: PageDataCacheKey,
    initialization: PageInitialization,
    /// A missing cache entry can seed a prefetch. An invalid one needs a
    /// demand read and validation so it can be replaced with trusted bytes.
    can_prefetch: bool,
}

async fn read_page_initialization_buffers(
    io: &Arc<dyn EncodingsIo>,
    all_ranges: Vec<Range<u64>>,
) -> Result<Vec<Bytes>> {
    // `submit_request` coalesces (and later un-coalesces) in one forward
    // pass, so submit ranges in file order. Page layouts are not required
    // to declare their initialization ranges in that order, so retain each
    // range's original position and restore it before initializing pages.
    let mut sorted_ranges = all_ranges.into_iter().enumerate().collect::<Vec<_>>();
    sorted_ranges.sort_unstable_by_key(|(_, range)| (range.start, range.end));
    let sorted_requests = sorted_ranges
        .iter()
        .map(|(_, range)| range.clone())
        .collect::<Vec<_>>();
    let expected_buffer_count = sorted_requests.len();
    let sorted_buffers = if sorted_requests.is_empty() {
        Vec::new()
    } else {
        match io.submit_request_or_sync(sorted_requests, 0) {
            crate::SubmittedIoRequest::Ready(sync_res, _guard) => sync_res?,
            crate::SubmittedIoRequest::Pending(fut) => fut.await?,
        }
    };
    if sorted_buffers.len() != expected_buffer_count {
        return Err(Error::invalid_input_source(
            format!(
                "Page initialization I/O returned {} buffers for {} ranges",
                sorted_buffers.len(),
                expected_buffer_count
            )
            .into(),
        ));
    }
    let mut buffers = vec![None; expected_buffer_count];
    for ((original_idx, _), buffer) in sorted_ranges.into_iter().zip(sorted_buffers) {
        buffers[original_idx] = Some(buffer);
    }
    buffers
        .into_iter()
        .map(|buffer| {
            buffer.ok_or_else(|| Error::internal("Page initialization buffer was not assigned"))
        })
        .collect()
}

async fn cache_initialized_page(
    cache: Arc<LanceCache>,
    cache_key: PageDataCacheKey,
    data: Arc<dyn CachedPageData>,
) {
    if data
        .clone()
        .as_arc_any()
        .downcast::<NoCachedPageData>()
        .is_err()
    {
        cache
            .insert_with_key(&cache_key, Arc::new(CachedPage { data }))
            .await;
    }
}

async fn load_cached_page(
    cache: &LanceCache,
    key: &PageDataCacheKey,
    page: &mut PageInfoAndScheduler,
) -> Result<Option<Arc<CachedPage>>> {
    let Some(cached_page) = cache.get_with_key(key).await else {
        return Ok(None);
    };
    page.scheduler
        .try_load(&cached_page.data)
        .inspect_err(|error| {
            debug!("Replacing invalid cached page data for {key:?}: {error}");
        })?;
    Ok(Some(cached_page))
}

/// A read costs at least one 4 KiB block, even when the I/O doesn't merge
/// nearby ranges.
const MIN_DEFERRED_READ_BYTES: u64 = 4096;

/// Decides when a request reads too few rows of a page to load the page's whole
/// initialization metadata. Applies to pages whose
/// [`StructuralPageScheduler::can_defer_initialization`] is true.
///
/// A page read without its metadata reads the part it needs for each requested
/// range, which costs at most one extra read per requested row. Each extra read
/// is priced at the I/O's coalescing gap ([`EncodingsIo::coalesce_gap`]: the
/// store's block size, 4 KiB on local disks and 64 KiB on object stores),
/// because the I/O already reads through a smaller gap rather than issue a
/// second read. Loading the metadata costs its size once, and then the page's
/// later reads need no extra reads.
///
/// A page is deferred only while all the rows read from it without metadata,
/// counting rows deferred by earlier requests, cost less than loading it. A page
/// that keeps getting sparse requests is therefore loaded eventually, and no
/// sequence of requests pays more than about twice the cheaper of the two
/// choices (the ski-rental rule).
struct SparseInitialization<'a> {
    /// Requested rows of each page the request touches, as `(page index, rows)`
    /// in page order.
    rows_per_page: Vec<(usize, u64)>,
    bytes_per_read: u64,
    /// Rows that earlier requests read from each page without initializing it.
    /// `None` when the page schedulers don't outlive the request.
    deferred_rows: Option<&'a [AtomicU64]>,
}

impl<'a> SparseInitialization<'a> {
    fn new(
        page_row_ends: &[u64],
        ranges: &[Range<u64>],
        io: &dyn EncodingsIo,
        deferred_rows: Option<&'a [AtomicU64]>,
    ) -> Self {
        let rows_per_page = page_slices(page_row_ends, ranges)
            .map(|(page_index, page, ranges)| {
                let rows = ranges
                    .iter()
                    .map(|range| {
                        range
                            .end
                            .min(page.end)
                            .saturating_sub(range.start.max(page.start))
                    })
                    .sum();
                (page_index, rows)
            })
            .collect();
        Self {
            rows_per_page,
            bytes_per_read: io.coalesce_gap().max(MIN_DEFERRED_READ_BYTES),
            deferred_rows,
        }
    }

    /// Whether to read page `page_index` without the metadata `initialization`
    /// declares. Counts the page's requested rows as deferred when it does.
    fn defer(&self, page_index: usize, initialization: &PageInitialization) -> bool {
        let Ok(position) = self
            .rows_per_page
            .binary_search_by_key(&page_index, |(index, _)| *index)
        else {
            return false;
        };
        let rows = self.rows_per_page[position].1;
        let counter = self
            .deferred_rows
            .and_then(|counters| counters.get(page_index));
        let earlier_rows = counter.map_or(0, |counter| counter.load(Ordering::Relaxed));
        let init_bytes: u64 = initialization
            .required_ranges()
            .map(|range| range.end - range.start)
            .sum();
        if earlier_rows
            .saturating_add(rows)
            .saturating_mul(self.bytes_per_read)
            >= init_bytes
        {
            return false;
        }
        if let Some(counter) = counter {
            counter.fetch_add(rows, Ordering::Relaxed);
        }
        true
    }
}

/// Returns the pages that must be read to initialize them, and the positions
/// of the pages that `sparse` left uninitialized, both in position order.
async fn find_cache_misses_in_slice(
    page_schedulers: &mut [PageInfoAndScheduler],
    positions: impl ExactSizeIterator<Item = usize>,
    column_index: u32,
    target_data_type_tag: &Arc<str>,
    cache: &Arc<LanceCache>,
    mut cached_sizes: Option<&mut [usize]>,
    sparse: Option<&SparseInitialization<'_>>,
) -> Result<(Vec<PageCacheMiss>, Vec<usize>)> {
    // Serve cache hits in place; the rest are misses we must read.
    let mut misses = Vec::with_capacity(positions.len());
    let mut deferred = Vec::new();
    for page_idx in positions {
        page_schedulers[page_idx].scheduler.set_cache(cache);
        let page = &page_schedulers[page_idx];
        if !page.scheduler.needs_initialization() {
            continue;
        }
        let page_index = u32::try_from(page.page_index).map_err(|_| {
            Error::invalid_input_source(
                format!("Page index does not fit u32: {}", page.page_index).into(),
            )
        })?;
        let cache_key = PageDataCacheKey {
            column_index,
            page_index,
            view: page.scheduler.cache_view(),
            target_data_type_tag: target_data_type_tag.clone(),
        };
        let page = &mut page_schedulers[page_idx];
        let cached = load_cached_page(cache, &cache_key, page).await;
        let can_prefetch = matches!(cached, Ok(None));
        if let Ok(Some(cached)) = cached {
            if let Some(sizes) = cached_sizes.as_deref_mut() {
                sizes[page_idx] = cached.data.deep_size_of();
            }
            continue;
        }
        let initialization = page.scheduler.init_layout()?;
        if let Some(sparse) = sparse
            && page.scheduler.can_defer_initialization()
            && sparse.defer(page.page_index, &initialization)
        {
            deferred.push(page_idx);
            continue;
        }
        misses.push(PageCacheMiss {
            page_idx,
            cache_key,
            initialization,
            can_prefetch,
        });
    }
    Ok((misses, deferred))
}

async fn initialize_cache_misses_in_slice(
    page_schedulers: &mut [PageInfoAndScheduler],
    misses: Vec<PageCacheMiss>,
    buffers: Vec<Bytes>,
    cache: Arc<LanceCache>,
    io: &Arc<dyn EncodingsIo>,
) -> Result<Vec<(usize, usize)>> {
    let mut buffers = buffers.into_iter();

    // Initialize each missing page from its slice of the buffers, in file
    // order. `init_from_buffers` can perform further I/O (e.g. loading blob
    // descriptions), so run pages concurrently; peel disjoint `&mut` page
    // borrows off the slice to satisfy the borrow checker without a lookup
    // table.
    let mut tail = page_schedulers;
    let mut next_page = 0;
    let mut page_inits = FuturesOrdered::new();
    for miss in misses {
        let PageCacheMiss {
            page_idx,
            cache_key,
            initialization,
            ..
        } = miss;
        let relative_idx = page_idx
            .checked_sub(next_page)
            .ok_or_else(|| Error::internal("Page initialization indices are not ordered"))?;
        if relative_idx >= tail.len() {
            return Err(Error::internal(format!(
                "Page initialization index {page_idx} is out of bounds"
            )));
        }
        let (_, rest) = tail.split_at_mut(relative_idx);
        let (page, rest) = rest.split_first_mut().ok_or_else(|| {
            Error::internal(format!(
                "Page initialization index {page_idx} is out of bounds"
            ))
        })?;
        tail = rest;
        next_page = page_idx + 1;

        let count = initialization.num_required_ranges();
        let page_buffers = buffers.by_ref().take(count).collect::<Vec<_>>();
        if page_buffers.len() != count {
            return Err(Error::invalid_input_source(
                format!(
                    "Page {page_idx} received {} initialization buffers, expected {count}",
                    page_buffers.len()
                )
                .into(),
            ));
        }
        let page_buffers = initialization.with_buffers(page_buffers)?;
        let cache = cache.clone();
        let scheduler = &mut page.scheduler;
        page_inits.push_back(async move {
            let cached = scheduler.init_from_buffers(page_buffers, io).await?;
            scheduler.try_load(&cached)?;
            let cached_size = cached.deep_size_of();
            cache_initialized_page(cache, cache_key, cached).await;
            Ok::<(usize, usize), Error>((page_idx, cached_size))
        });
    }
    if buffers.next().is_some() {
        return Err(Error::invalid_input_source(
            "Page initialization returned unassigned buffers".into(),
        ));
    }

    page_inits.try_collect::<Vec<(usize, usize)>>().await
}

impl StructuralPrimitiveFieldScheduler {
    fn initialization_ranges(misses: &[PageCacheMiss]) -> Vec<Range<u64>> {
        let num_ranges = misses
            .iter()
            .map(|miss| miss.initialization.num_required_ranges())
            .sum();
        let mut all_ranges = Vec::with_capacity(num_ranges);
        for miss in misses {
            all_ranges.extend(miss.initialization.required_ranges().cloned());
        }
        all_ranges
    }

    async fn initialize_pages(
        &mut self,
        requested_ranges: Option<&[Range<u64>]>,
        context: &SchedulerContext,
    ) -> Result<()> {
        if let Some(shared) = &self.shared_pages {
            let _ = shared.initialize_and_pin(requested_ranges, context).await?;
            return Ok(());
        }
        let cache = context.cache().clone();
        let page_indices = match requested_ranges {
            None => (0..self.page_row_ends.len()).collect::<Vec<_>>(),
            Some(ranges) => pages_overlapping_ranges(&self.page_row_ends, ranges),
        };
        let positions = self.build_pages(&page_indices)?;
        let sparse = requested_ranges.map(|ranges| {
            SparseInitialization::new(&self.page_row_ends, ranges, context.io().as_ref(), None)
        });
        let (misses, _) = find_cache_misses_in_slice(
            &mut self.page_schedulers,
            positions.into_iter(),
            self.column_index,
            &self.target_data_type_tag,
            &cache,
            None,
            sparse.as_ref(),
        )
        .await?;

        if misses.is_empty() {
            return Ok(());
        }

        // Concatenate the misses' metadata ranges into one request so adjacent
        // ranges coalesce into shared GETs instead of one request per page.
        let all_ranges = Self::initialization_ranges(&misses);
        let buffers = read_page_initialization_buffers(context.io(), all_ranges).await?;
        initialize_cache_misses_in_slice(
            &mut self.page_schedulers,
            misses,
            buffers,
            cache,
            context.io(),
        )
        .await?;
        Ok(())
    }
}

impl StructuralFieldScheduler for StructuralPrimitiveFieldScheduler {
    fn initialize<'a>(
        &'a mut self,
        requested_ranges: Option<&'a [Range<u64>]>,
        _filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>> {
        if let Some(ranges) = requested_ranges
            && let Err(err) = StructuralSelection::validate(ranges)
        {
            return futures::future::ready(Err(err)).boxed();
        }
        self.initialize_pages(requested_ranges, context).boxed()
    }

    fn initialize_selection<'a>(
        &'a mut self,
        selection: &StructuralSelection<'a, '_>,
        _filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>> {
        self.initialize_pages(Some(selection.ranges), context)
            .boxed()
    }

    fn schedule_ranges<'a>(
        &'a self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
    ) -> Result<Box<dyn StructuralSchedulingJob + 'a>> {
        self.schedule_selection(&mut StructuralSelection::try_new(ranges)?, filter)
    }

    fn schedule_selection<'a>(
        &'a self,
        selection: &mut StructuralSelection<'_, 'a>,
        _filter: &FilterExpression,
    ) -> Result<Box<dyn StructuralSchedulingJob + 'a>> {
        Ok(Box::new(StructuralPrimitiveFieldSchedulingJob {
            scheduler: self,
            mappings: selection.pages(self.page_row_ends_slice()),
            next_page: 0,
            tile_fill_budget: Arc::new(AtomicU64::new(MAX_TILE_FILL_BYTES_PER_READ)),
        }))
    }
}

impl crate::decoder::ReusableFieldScheduler for StructuralPrimitiveFieldScheduler {
    fn try_pin_initialized(
        &self,
        requested_ranges: Option<&[Range<u64>]>,
        pinned: &mut crate::decoder::PinnedPages,
    ) -> bool {
        match &self.shared_pages {
            Some(shared) => shared.try_pin_initialized(requested_ranges, pinned),
            None => false,
        }
    }

    fn initialize_and_pin<'a>(
        &'a self,
        requested_ranges: Option<&'a [Range<u64>]>,
        _filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<crate::decoder::PinnedPages>> {
        match &self.shared_pages {
            Some(shared) => shared.initialize_and_pin(requested_ranges, context).boxed(),
            None => futures::future::ready(Err(Error::internal(
                "initialize_and_pin called on a non-pooled StructuralPrimitiveFieldScheduler"
                    .to_string(),
            )))
            .boxed(),
        }
    }
}

type VariableBatchDecodePlan = (VariablePageDecodePlan, Vec<(u64, u64)>);

/// Takes the output from several pages decoders and
/// concatenates them.
#[derive(Debug)]
pub struct StructuralCompositeDecodeArrayTask {
    tasks: Vec<Box<dyn DecodePageTask>>,
    should_validate: bool,
    data_type: DataType,
}

impl StructuralCompositeDecodeArrayTask {
    fn variable_offset_width(&self) -> Option<u8> {
        if self.tasks.len() <= 1 {
            return None;
        }
        match self.data_type {
            DataType::Utf8 | DataType::Binary => Some(32),
            DataType::LargeUtf8 | DataType::LargeBinary => Some(64),
            _ => None,
        }
    }

    fn variable_decode_plan(&self) -> Option<VariableBatchDecodePlan> {
        let bits_per_offset = self.variable_offset_width()?;
        Self::combine_variable_plans(
            bits_per_offset,
            self.tasks.iter().map(|task| task.variable_decode_plan()),
        )
    }

    fn combine_variable_plans(
        bits_per_offset: u8,
        plans: impl ExactSizeIterator<Item = Option<VariablePageDecodePlan>>,
    ) -> Option<VariableBatchDecodePlan> {
        let mut num_values = 0u64;
        let mut decompressed_bytes = 0u64;
        let mut page_plans = Vec::with_capacity(plans.len());
        for plan in plans {
            let plan = plan?;
            if plan.bits_per_offset != bits_per_offset {
                return None;
            }
            num_values = num_values.checked_add(plan.num_values)?;
            decompressed_bytes = decompressed_bytes.checked_add(plan.decompressed_bytes)?;
            page_plans.push((plan.num_values, plan.decompressed_bytes));
        }
        if bits_per_offset == 32 && decompressed_bytes > i32::MAX as u64 {
            // Let Arrow's existing concatenation path handle an overflowing offset.
            return None;
        }
        Some((
            VariablePageDecodePlan {
                num_values,
                decompressed_bytes,
                bits_per_offset,
            },
            page_plans,
        ))
    }

    fn prepare_dictionary_pages(
        &mut self,
        bits_per_offset: u8,
    ) -> Result<Option<VariableBatchDecodePlan>> {
        // A dictionary's selected keys are available after page decode, but its
        // payload has not been expanded yet. Keep the decoded page for fallback
        // as well, so keys and definition levels are never decoded twice.
        let mut tasks = std::mem::take(&mut self.tasks).into_iter();
        self.tasks.reserve(tasks.len());
        let mut plans = Vec::with_capacity(tasks.len());
        for task in tasks.by_ref() {
            let (task, plan) = if let Some(plan) = task.variable_decode_plan() {
                (task, Some(plan))
            } else {
                let page = task.decode()?;
                let plan = match &page.data {
                    DataBlock::Dictionary(dict) => dict.variable_decode_plan(),
                    _ => None,
                };
                let task: Box<dyn DecodePageTask> = Box::new(PreparedVariablePage { page, plan });
                (task, plan)
            };
            self.tasks.push(task);
            plans.push(plan);
            if plan.is_none_or(|plan| plan.bits_per_offset != bits_per_offset) {
                self.tasks.extend(tasks);
                return Ok(None);
            }
        }
        Ok(Self::combine_variable_plans(
            bits_per_offset,
            plans.into_iter(),
        ))
    }

    fn decode_variable(
        self,
        plan: VariablePageDecodePlan,
        page_plans: Vec<(u64, u64)>,
    ) -> Result<DecodedArray> {
        fn reserve<T>(len: u64) -> Result<Vec<T>> {
            let capacity = usize::try_from(len).map_err(|_| {
                Error::invalid_input(format!("Decode buffer length {len} exceeds usize"))
            })?;
            let mut buffer = Vec::new();
            let reserve_err = |err| {
                Error::invalid_input(format!(
                    "Cannot reserve {capacity} decode buffer elements: {err}"
                ))
            };
            if let Err(first_err) = buffer.try_reserve_exact(capacity) {
                if crate::output_pool::drain_var_buffer_pool() == 0 {
                    return Err(reserve_err(first_err));
                }
                buffer.try_reserve_exact(capacity).map_err(reserve_err)?;
            }
            Ok(buffer)
        }

        fn offsets_len(offsets: &VariableWidthOffsets) -> usize {
            match offsets {
                VariableWidthOffsets::U32(offsets) => offsets.len(),
                VariableWidthOffsets::U64(offsets) => offsets.len(),
            }
        }

        trace!(
            "Bridging {} variable-width pages with {} payload bytes",
            page_plans.len(),
            plan.decompressed_bytes
        );
        let data_capacity = usize::try_from(plan.decompressed_bytes).map_err(|_| {
            Error::invalid_input(format!(
                "Decode buffer length {} exceeds usize",
                plan.decompressed_bytes
            ))
        })?;
        let mut data = crate::output_pool::checkout_var_buffer(data_capacity)?;
        let num_offsets = plan.num_values.checked_add(1).ok_or_else(|| {
            Error::invalid_input(format!(
                "Offset count overflowed for {} values",
                plan.num_values
            ))
        })?;
        let mut offsets = if plan.bits_per_offset == 32 {
            let mut offsets = reserve(num_offsets)?;
            offsets.push(0);
            VariableWidthOffsets::U32(offsets)
        } else {
            let mut offsets = reserve(num_offsets)?;
            offsets.push(0);
            VariableWidthOffsets::U64(offsets)
        };
        let mut unravelers = Vec::with_capacity(self.tasks.len());
        for (page_idx, (task, (expected_values, expected_bytes))) in
            self.tasks.into_iter().zip(page_plans).enumerate()
        {
            let data_start = data.len();
            let offsets_start = offsets_len(&offsets);
            unravelers.push(task.decode_variable_into(&mut data, &mut offsets)?);
            let produced_bytes = data.len().checked_sub(data_start).ok_or_else(|| {
                Error::corrupt_file_named(
                    "variable_page_bridge",
                    format!("page {page_idx} shortened the shared data buffer"),
                )
            })? as u64;
            if produced_bytes != expected_bytes {
                return Err(Error::corrupt_file_named(
                    "variable_page_bridge",
                    format!(
                        "page {page_idx} produced {produced_bytes} bytes, expected {expected_bytes}"
                    ),
                ));
            }
            let produced_offsets = offsets_len(&offsets)
                .checked_sub(offsets_start)
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "variable_page_bridge",
                        format!("page {page_idx} shortened the shared offsets buffer"),
                    )
                })? as u64;
            if produced_offsets != expected_values {
                return Err(Error::corrupt_file_named(
                    "variable_page_bridge",
                    format!(
                        "page {page_idx} produced {produced_offsets} offsets, expected {expected_values}"
                    ),
                ));
            }
        }
        let offsets = match offsets {
            VariableWidthOffsets::U32(offsets) => LanceBuffer::reinterpret_vec(offsets),
            VariableWidthOffsets::U64(offsets) => LanceBuffer::reinterpret_vec(offsets),
        };
        let data = DataBlock::VariableWidth(VariableWidthBlock {
            bits_per_offset: plan.bits_per_offset,
            data: data.into_pooled_buffer(),
            offsets,
            num_values: plan.num_values,
            block_info: BlockInfo::new(),
        });
        let data_size = data.data_size();
        let array = make_array(data.into_arrow(self.data_type, self.should_validate)?);
        let mut repdef = CompositeRepDefUnraveler::new(unravelers);
        let array = Self::restore_validity(array, &mut repdef)?;
        Ok(DecodedArray {
            array,
            repdef,
            data_size,
        })
    }

    fn restore_validity(
        array: Arc<dyn Array>,
        unraveler: &mut CompositeRepDefUnraveler,
    ) -> Result<Arc<dyn Array>> {
        let validity = unraveler.unravel_validity(array.len())?;
        if let Some(validity) = &validity
            && validity.len() != array.len()
        {
            return Err(Error::invalid_input_source(
                format!(
                    "Structural validity has {} entries for an array with {} values",
                    validity.len(),
                    array.len()
                )
                .into(),
            ));
        }
        // A sparse page masked entirely by an ancestor contributes null keys and
        // no entries. Only now can we reuse a merged value without consuming an
        // extra dictionary key. Null key bytes from concat need not be in bounds.
        if let DataType::Dictionary(key_type, _) = array.data_type()
            && let Some(keys) = array.nulls()
            && keys.null_count() != 0
            && unraveler.has_sparse()
            && !validity
                .as_ref()
                .is_some_and(|validity| validity.contains(keys))
        {
            let data = array.to_data();
            let width = key_type.byte_width();
            let mut indices = arrow_buffer::MutableBuffer::from_len_zeroed(array.len() * width);
            let source = &data.buffers()[0].as_slice()[data.offset() * width..];
            for (start, end) in keys.valid_slices() {
                let range = start * width..end * width;
                indices.as_slice_mut()[range.clone()].copy_from_slice(&source[range]);
            }
            let mut builder = data.into_builder().offset(0).buffers(vec![indices.into()]);
            if array.as_any_dictionary().values().is_empty() {
                let value = super::structure::valid_placeholder(arrow_data::ArrayData::new_null(
                    array.as_any_dictionary().values().data_type(),
                    1,
                ))?;
                builder = builder.child_data(vec![value]);
            }
            return Ok(make_array(builder.nulls(validity).build()?));
        }
        let Some(validity) = validity else {
            if matches!(array.data_type(), DataType::Struct(fields) if fields.is_empty()) {
                return Ok(Arc::new(arrow_array::StructArray::new_empty_fields(
                    array.len(),
                    None,
                )));
            }
            return Ok(array);
        };
        if array.data_type() == &DataType::Null {
            // We unravel from a null array but we don't add the null buffer because arrow-rs doesn't like it
            return Ok(array);
        }
        // SAFETY: The array buffers have already been validated and the null buffer length
        // matches the array. We are only attaching the null buffer here.
        let array = make_array(unsafe {
            array
                .to_data()
                .into_builder()
                .nulls(Some(validity))
                .build_unchecked()
        });
        if let Some(struct_array) = array.as_struct_opt() {
            // Packed structs (including blob descriptors) restore validity at the
            // parent level. Field access reads the child arrays directly, so those
            // arrays must also mask values beneath a null parent.
            Ok(Arc::new(struct_array.pushdown_nulls()?))
        } else {
            Ok(array)
        }
    }
}

#[derive(Debug)]
struct PreparedVariablePage {
    page: DecodedPage,
    plan: Option<VariablePageDecodePlan>,
}

impl DecodePageTask for PreparedVariablePage {
    fn decode(self: Box<Self>) -> Result<DecodedPage> {
        Ok(self.page)
    }

    fn variable_decode_plan(&self) -> Option<VariablePageDecodePlan> {
        self.plan
    }

    fn decode_variable_into(
        self: Box<Self>,
        out_data: &mut Vec<u8>,
        out_offsets: &mut VariableWidthOffsets,
    ) -> Result<RepDefUnraveler> {
        let DataBlock::Dictionary(dict) = &self.page.data else {
            return Err(Error::internal("Expected a prepared dictionary page"));
        };
        dict.append_planned_variable(out_data, out_offsets)?;
        Ok(self.page.repdef)
    }
}

impl StructuralDecodeArrayTask for StructuralCompositeDecodeArrayTask {
    fn decode(mut self: Box<Self>) -> Result<DecodedArray> {
        if let Some((plan, page_plans)) = self.variable_decode_plan() {
            return self.decode_variable(plan, page_plans);
        }
        if let Some(bits_per_offset) = self.variable_offset_width()
            && let Some((plan, page_plans)) = self.prepare_dictionary_pages(bits_per_offset)?
        {
            return self.decode_variable(plan, page_plans);
        }
        if self.tasks.len() == 1 {
            let task = self.tasks.pop().unwrap();
            let decoded = task.decode()?;
            let data_size = decoded.data.data_size();
            let array = make_array(
                decoded
                    .data
                    .into_arrow(self.data_type, self.should_validate)?,
            );
            let mut repdef = CompositeRepDefUnraveler::new(vec![decoded.repdef]);
            let array = Self::restore_validity(array, &mut repdef)?;
            return Ok(DecodedArray {
                array,
                repdef,
                data_size,
            });
        }
        let mut arrays = Vec::with_capacity(self.tasks.len());
        let mut unravelers = Vec::with_capacity(self.tasks.len());
        let mut data_size = 0u64;
        for task in self.tasks {
            let decoded = task.decode()?;
            data_size += decoded.data.data_size();
            unravelers.push(decoded.repdef);

            let array = make_array(
                decoded
                    .data
                    .into_arrow(self.data_type.clone(), self.should_validate)?,
            );

            arrays.push(array);
        }
        let array_refs = arrays.iter().map(|arr| arr.as_ref()).collect::<Vec<_>>();
        let array = concat_decoded_arrays(&array_refs)?;
        let mut repdef = CompositeRepDefUnraveler::new(unravelers);

        let array = Self::restore_validity(array, &mut repdef)?;

        Ok(DecodedArray {
            array,
            repdef,
            data_size,
        })
    }
}

/// Returns schema-based data and validity bytes, or `None` for layouts without a bound.
pub fn fixed_width_decoded_bytes(
    data_type: &DataType,
    rows: u64,
    is_nullable: bool,
) -> Result<Option<u64>> {
    let overflow = || {
        Error::not_supported(format!(
            "Fixed-width decoded byte count overflowed u64 for {rows} rows of {data_type}"
        ))
    };
    let bytes = match data_type {
        DataType::Null => return Ok(Some(0)),
        DataType::Boolean => rows.div_ceil(8),
        DataType::Struct(fields) => {
            // Packed fields can contain nested Structs and primitive FSLs.
            // Variable-width leaves and independently encoded blob fields need
            // other bounds.
            if fields.is_empty()
                || fields.iter().any(|field| {
                    field.is_blob()
                        || !matches!(field.data_type(), DataType::Struct(..))
                            && (field.is_packed_struct()
                                || !field
                                    .data_type()
                                    .byte_width_opt()
                                    .is_some_and(|width| width > 0))
                })
            {
                return Ok(None);
            }
            let mut bytes = 0_u64;
            for field in fields {
                // Packed Struct validity is pushed into its children, including
                // fields whose schema does not declare them nullable.
                let Some(child_bytes) = fixed_width_decoded_bytes(
                    field.data_type(),
                    rows,
                    is_nullable || field.is_nullable(),
                )?
                else {
                    return Ok(None);
                };
                bytes = bytes.checked_add(child_bytes).ok_or_else(overflow)?;
            }
            bytes
        }
        DataType::FixedSizeList(child_field, dimension) => {
            if child_field.is_blob()
                || child_field.is_packed_struct()
                    && !matches!(child_field.data_type(), DataType::Struct(..))
            {
                return Ok(None);
            }
            let dimension = u64::try_from(*dimension)
                .ok()
                .filter(|&dimension| dimension > 0)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "FixedSizeList dimension must be positive, got {dimension}"
                    ))
                })?;
            let child_rows = rows.checked_mul(dimension).ok_or_else(overflow)?;
            // All-null materialization creates child bitmaps even for fields
            // declared non-nullable when a list or ancestor supplies the nulls.
            let Some(child_bytes) = fixed_width_decoded_bytes(
                child_field.data_type(),
                child_rows,
                is_nullable || child_field.is_nullable(),
            )?
            else {
                return Ok(None);
            };
            child_bytes
        }
        _ => {
            let Some(width) = data_type.byte_width_opt() else {
                return Ok(None);
            };
            rows.checked_mul(width as u64).ok_or_else(overflow)?
        }
    };
    let validity = if is_nullable { rows.div_ceil(8) } else { 0 };
    bytes.checked_add(validity).map(Some).ok_or_else(overflow)
}

#[derive(Clone, Copy)]
enum FixedWidthPadding {
    Bitmaps,
    AllBuffers,
}

/// Allow for Arrow's 64-byte allocation granularity on materialized buffers.
fn fixed_width_allocation_padding(
    data_type: &DataType,
    is_nullable: bool,
    buffers: FixedWidthPadding,
) -> Result<u64> {
    if data_type == &DataType::Null {
        return Ok(0);
    }
    let has_value_buffer = data_type == &DataType::Boolean
        || matches!(buffers, FixedWidthPadding::AllBuffers)
            && !matches!(
                data_type,
                DataType::Struct(..) | DataType::FixedSizeList(..)
            );
    let padding = 64 * (u64::from(is_nullable) + u64::from(has_value_buffer));
    let children = match data_type {
        DataType::FixedSizeList(child, _) => std::slice::from_ref(child),
        DataType::Struct(fields) => fields.as_ref(),
        _ => return Ok(padding),
    };
    children.iter().try_fold(padding, |padding, child| {
        fixed_width_allocation_padding(
            child.data_type(),
            is_nullable || child.is_nullable(),
            buffers,
        )?
        .checked_add(padding)
        .ok_or_else(|| Error::not_supported("Fixed-width allocation padding overflowed u64"))
    })
}

fn has_view_type(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8View | DataType::BinaryView => true,
        DataType::FixedSizeList(child, _)
        | DataType::List(child)
        | DataType::LargeList(child)
        | DataType::Map(child, _) => has_view_type(child.data_type()),
        DataType::Struct(fields) => fields.iter().any(|field| has_view_type(field.data_type())),
        DataType::Dictionary(_, value_type) => has_view_type(value_type),
        _ => false,
    }
}

/// Whether the schema contains a retained Arrow Dictionary at any depth.
pub fn has_dictionary(data_type: &DataType) -> bool {
    match data_type {
        DataType::Dictionary(..) => true,
        DataType::FixedSizeList(child, _)
        | DataType::List(child)
        | DataType::LargeList(child)
        | DataType::Map(child, _) => has_dictionary(child.data_type()),
        DataType::Struct(fields) => fields.iter().any(|field| has_dictionary(field.data_type())),
        _ => false,
    }
}

/// Bounds Arrow null materialization, including empty dictionary value arrays.
/// Only call this after the page proves that no selected values are materialized.
fn all_null_decoded_bytes(data_type: &DataType, rows: u64) -> Result<u64> {
    empty_materialization_bytes(data_type, rows, EmptyMaterialization::Null)
}

/// How an empty value array reaches the page output.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EmptyMaterialization {
    Null,
    Projected,
    Rewrapped,
}

/// Buffers for zero-valued placeholders or null arrays, including restoration
/// bitmaps. Projected dictionary keys need one valid value when nonempty.
pub(super) fn empty_materialization_bytes(
    data_type: &DataType,
    rows: u64,
    mode: EmptyMaterialization,
) -> Result<u64> {
    let overflow = || {
        Error::not_supported(format!(
            "All-null buffers overflowed u64 for {rows} rows of {data_type}"
        ))
    };
    let buffer = |bytes: u64| bytes.checked_add(64).ok_or_else(overflow);
    let offsets = |width: u64| {
        rows.checked_add(1)
            .and_then(|count| count.checked_mul(width))
            .ok_or_else(overflow)
            .and_then(buffer)
    };
    let bytes = match data_type {
        DataType::Null => return Ok(0),
        DataType::Boolean => buffer(rows.div_ceil(8))?,
        DataType::Utf8 | DataType::Binary => offsets(4)?,
        DataType::LargeUtf8 | DataType::LargeBinary => offsets(8)?,
        DataType::Dictionary(keys, values) => {
            let width = keys.byte_width_opt().ok_or_else(|| {
                Error::not_supported(format!("Cannot size Dictionary key type {keys}"))
            })? as u64;
            buffer(rows.checked_mul(width).ok_or_else(overflow)?)?
                .checked_add(empty_materialization_bytes(
                    values,
                    u64::from(mode == EmptyMaterialization::Projected && rows != 0),
                    mode,
                )?)
                .ok_or_else(overflow)?
        }
        DataType::Struct(fields) => fields.iter().try_fold(0_u64, |bytes, field| {
            // Arrow restores null children even when their schema is non-nullable.
            bytes
                .checked_add(empty_materialization_bytes(field.data_type(), rows, mode)?)
                .ok_or_else(overflow)
        })?,
        DataType::FixedSizeList(child, dimension) => {
            let dimension = u64::try_from(*dimension)
                .ok()
                .filter(|dimension| *dimension > 0)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "FixedSizeList dimension must be positive, got {dimension}"
                    ))
                })?;
            empty_materialization_bytes(
                child.data_type(),
                rows.checked_mul(dimension).ok_or_else(overflow)?,
                mode,
            )?
        }
        DataType::List(child) | DataType::LargeList(child) | DataType::Map(child, _) => {
            let width = if matches!(data_type, DataType::LargeList(_)) {
                8
            } else {
                4
            };
            offsets(width)?
                .checked_add(empty_materialization_bytes(child.data_type(), 0, mode)?)
                .ok_or_else(overflow)?
        }
        _ => {
            let width = data_type.byte_width_opt().ok_or_else(|| {
                Error::not_supported(format!("Cannot size all-null values of {data_type}"))
            })? as u64;
            buffer(rows.checked_mul(width).ok_or_else(overflow)?)?
        }
    };
    bytes
        .checked_add(buffer(rows.div_ceil(8))?)
        .ok_or_else(overflow)
}

// Dictionary concatenation may introduce validity for values that were all-valid
// on their original page, including children of fixed-size lists.
fn dictionary_concat_validity_bytes(data_type: &DataType, num_values: u64) -> Result<u64> {
    let validity = num_values.div_ceil(8);
    let DataType::FixedSizeList(child, dimension) = data_type else {
        return Ok(validity);
    };
    let dimension = u64::try_from(*dimension)
        .ok()
        .filter(|&dimension| dimension > 0)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "FixedSizeList dimension must be positive, got {dimension}"
            ))
        })?;
    let overflow = || {
        Error::not_supported(format!(
            "Dictionary concatenation validity overflowed u64 for {num_values} values of {data_type}"
        ))
    };
    let child_values = num_values.checked_mul(dimension).ok_or_else(overflow)?;
    dictionary_concat_validity_bytes(child.data_type(), child_values)?
        .checked_add(validity)
        .ok_or_else(overflow)
}

#[derive(Debug)]
pub struct StructuralPrimitiveFieldDecoder {
    field: Arc<ArrowField>,
    has_nullable_ancestor: bool,
    byte_views: bool,
    page_decoders: VecDeque<Box<dyn StructuralPageDecoder>>,
    should_validate: bool,
    rows_drained_in_current: u64,
}

impl StructuralPrimitiveFieldDecoder {
    pub fn new(field: &Arc<ArrowField>, should_validate: bool) -> Self {
        Self {
            field: field.clone(),
            has_nullable_ancestor: false,
            byte_views: false,
            page_decoders: VecDeque::new(),
            should_validate,
            rows_drained_in_current: 0,
        }
    }

    pub(crate) fn with_byte_views(mut self) -> Self {
        self.byte_views = true;
        self
    }

    pub(crate) fn with_nullable_ancestor(mut self, has_nullable_ancestor: bool) -> Self {
        self.has_nullable_ancestor = has_nullable_ancestor;
        self
    }

    fn decoded_bytes_for_rows(&self, rows: u64) -> lance_core::Result<u64> {
        // Page bounds describe offset/value buffers, not Arrow view descriptors
        // or retained buffers. Primitive fields can also wrap views in FSLs.
        if rows != 0 && has_view_type(self.field.data_type()) {
            return Err(Error::not_supported(format!(
                "Cannot bound view descriptors and buffers for {rows} rows of field '{}' ({})",
                self.field.name(),
                self.field.data_type()
            )));
        }
        let has_dictionary = has_dictionary(self.field.data_type());
        let mut remaining = rows;
        let mut total = 0u64;
        let offset_width = match self.field.data_type() {
            DataType::Utf8 | DataType::Binary => Some(4),
            DataType::LargeUtf8 | DataType::LargeBinary => Some(8),
            _ => None,
        };
        let dictionary_value_type = match self.field.data_type() {
            DataType::Dictionary(_, value_type) => Some(value_type.as_ref()),
            _ => None,
        };
        let mut dictionary_pages = 0_usize;
        let mut dictionary_validity_bytes = 0_u64;
        for (page_num, page) in self.page_decoders.iter().enumerate() {
            if remaining == 0 {
                break;
            }
            let available = if page_num == 0 {
                page.num_rows().saturating_sub(self.rows_drained_in_current)
            } else {
                page.num_rows()
            };
            let take = available.min(remaining);
            if take == 0 {
                continue;
            }
            // Retained dictionary pages bound both keys and shared values.
            // Other layouts, including all-null pages, may materialize buffers
            // that their page estimate omits. Only inspect selected pages.
            let null_items = page.all_null_size(take)?;
            let page_bytes = if let Some(projected) = page.decoded_projection_size(take)? {
                projected.bytes
            } else if let Some(items) = null_items {
                if dictionary_value_type.is_some() {
                    dictionary_pages += 1;
                }
                all_null_decoded_bytes(self.field.data_type(), items.max_items)?
                    .checked_add(items.bytes)
                    .ok_or_else(|| Error::not_supported("All-null field buffers overflowed u64"))?
            } else if let Some(value_type) = dictionary_value_type {
                let estimate = page.decoded_dictionary_bytes(take).map_err(|error| match error {
                    Error::NotSupported { .. } => Error::not_supported(format!(
                        "Cannot bound materialized buffers for {take} rows of field '{}' ({}) on page {page_num}: {error}",
                        self.field.name(),
                        self.field.data_type()
                    )),
                    other => other,
                })?;
                let validity =
                    dictionary_concat_validity_bytes(value_type, estimate.dictionary_items)?;
                dictionary_validity_bytes = dictionary_validity_bytes
                    .checked_add(validity)
                    .ok_or_else(|| {
                        Error::not_supported("Dictionary concatenation validity overflowed u64")
                    })?;
                dictionary_pages += 1;
                estimate.bytes
            } else if has_dictionary
                || matches!(self.field.data_type(), DataType::FixedSizeList(..))
            {
                return Err(Error::not_supported(format!(
                    "Cannot bound materialized buffers for composite field '{}' ({})",
                    self.field.name(),
                    self.field.data_type()
                )));
            } else if let Some(offset_width) = offset_width {
                let page_bytes = page.decoded_expanded_bytes(take)?;
                let offset_bytes = take
                    .checked_add(1)
                    .and_then(|offsets| offsets.checked_mul(offset_width))
                    .ok_or_else(|| {
                        Error::not_supported(format!(
                            "Variable-width offsets overflowed u64 for {take} rows of {:?}",
                            self.field.data_type()
                        ))
                    })?;
                // All-null pages have no stored values, but Arrow still
                // materializes offsets. Other page estimates include them.
                page_bytes.max(offset_bytes)
            } else {
                page.decoded_bytes(take)?
            };
            total = total.checked_add(page_bytes).ok_or_else(|| {
                lance_core::Error::not_supported(
                    "plan_decoded_bytes: decoded byte count overflowed u64".to_string(),
                )
            })?;
            remaining -= take;
        }
        if remaining > 0 {
            return Err(lance_core::Error::not_supported(format!(
                "Cannot bound materialized buffers for field '{}' ({}): queued pages cover only {} of {} requested rows",
                self.field.name(),
                self.field.data_type(),
                rows - remaining,
                rows,
            )));
        }
        if dictionary_pages > 1 {
            total = total
                .checked_add(dictionary_validity_bytes)
                .ok_or_else(|| {
                    Error::not_supported("Concatenated dictionary byte count overflowed u64")
                })?;
        }
        Ok(total)
    }
}

impl StructuralFieldDecoder for StructuralPrimitiveFieldDecoder {
    fn max_rows_to_drain(&self, num_rows: u64, _byte_budget: u64) -> Result<DrainLimit> {
        let dictionary_rows = self
            .page_decoders
            .iter()
            .filter_map(|page| page.dictionary_len())
            .filter_map(|len| dictionary_batch_limit(self.field.data_type(), len))
            .min();
        Ok(DrainLimit {
            rows: num_rows,
            bytes: 0,
            dictionary_rows,
        })
    }

    fn accept_page(&mut self, child: LoadedPageShard) -> Result<()> {
        assert!(child.path.is_empty());
        self.page_decoders.push_back(child.decoder);
        Ok(())
    }

    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn StructuralDecodeArrayTask>> {
        let mut remaining = num_rows;
        let mut tasks = Vec::new();
        while remaining > 0 {
            let queued_pages = self.page_decoders.len();
            let Some(cur_page) = self.page_decoders.front_mut() else {
                return Err(Error::internal(format!(
                    "Primitive decoder missing page decoder while draining field '{}' (data_type={:?}, requested_rows={}, remaining_rows={}, rows_drained_in_current={}, queued_pages={})",
                    self.field.name(),
                    self.field.data_type(),
                    num_rows,
                    remaining,
                    self.rows_drained_in_current,
                    queued_pages
                )));
            };
            let num_in_page = cur_page.num_rows() - self.rows_drained_in_current;
            let to_take = num_in_page.min(remaining);

            let task = cur_page.drain(to_take)?;
            tasks.push(task);

            if to_take == num_in_page {
                self.page_decoders.pop_front();
                self.rows_drained_in_current = 0;
            } else {
                self.rows_drained_in_current += to_take;
            }

            remaining -= to_take;
        }
        if self.byte_views {
            return Ok(Box::new(ByteViewTask {
                tasks,
                data_type: self.field.data_type().clone(),
                should_validate: self.should_validate,
                num_rows,
            }));
        }
        Ok(Box::new(StructuralCompositeDecodeArrayTask {
            tasks,
            should_validate: self.should_validate,
            data_type: self.field.data_type().clone(),
        }))
    }

    fn data_type(&self) -> &DataType {
        self.field.data_type()
    }

    fn decoded_repeated_bytes(
        &self,
        num_rows: u64,
    ) -> Result<crate::decoder::RepeatedSizeEstimate> {
        let mut estimate = crate::decoder::RepeatedSizeEstimate::default();
        if num_rows == 0 {
            return Ok(estimate);
        }
        let data_type = self.field.data_type();
        let is_fixed_size_list = matches!(data_type, DataType::FixedSizeList(..));
        let is_packed_struct = matches!(data_type, DataType::Struct(..));
        let is_nullable = self.field.is_nullable() || self.has_nullable_ancestor;
        let dictionary_value_type = match data_type {
            DataType::Dictionary(_, value_type) => Some(value_type.as_ref()),
            _ => None,
        };
        let requires_all_null = dictionary_value_type.is_some_and(|value_type| {
            matches!(value_type, DataType::FixedSizeList(..))
                || value_type.byte_width_opt().is_none()
                    && !matches!(
                        value_type,
                        DataType::Boolean
                            | DataType::Utf8
                            | DataType::Binary
                            | DataType::LargeUtf8
                            | DataType::LargeBinary
                    )
        });
        if has_view_type(data_type)
            || is_packed_struct
                && !self.field.is_packed_struct()
                && !self.field.is_blob()
                && !matches!(data_type, DataType::Struct(fields) if fields.is_empty())
        {
            return Err(Error::not_supported(format!(
                "Repeated byte planning is unavailable for {data_type:?}"
            )));
        }
        let bits_per_value = match data_type {
            DataType::Boolean => Some(1),
            DataType::Null => Some(0),
            // The page supplies stored allocations and a bound on composite slots.
            // Account for all child values and validity below using that bound.
            DataType::FixedSizeList(..) | DataType::Struct(..) => {
                fixed_width_decoded_bytes(data_type, 0, is_nullable)?.map(|_| 0)
            }
            data_type => data_type
                .byte_width_opt()
                .map(|width| {
                    (width as u64).checked_mul(8).ok_or_else(|| {
                        Error::not_supported(format!("Repeated value width {width} overflowed u64"))
                    })
                })
                .transpose()?,
        };
        let mut materialized_items = 0_u64;
        let mut has_value_pages = false;
        let mut remaining = num_rows;
        let mut dictionary_pages = 0_usize;
        let mut dictionary_validity_bytes = 0_u64;
        for (page_num, page) in self.page_decoders.iter().enumerate() {
            if remaining == 0 {
                break;
            }
            let available = if page_num == 0 {
                page.num_rows().saturating_sub(self.rows_drained_in_current)
            } else {
                page.num_rows()
            };
            let take = available.min(remaining);
            if take == 0 {
                continue;
            }
            if let Some(projected) = page.decoded_projection_size(take)? {
                estimate.bytes = estimate
                    .bytes
                    .checked_add(projected.bytes)
                    .ok_or_else(|| Error::not_supported("Projected field bytes overflowed u64"))?;
                estimate.max_items = estimate
                    .max_items
                    .checked_add(projected.max_items)
                    .ok_or_else(|| Error::not_supported("Projected item count overflowed u64"))?;
                remaining -= take;
                continue;
            }
            let null_items = page.all_null_size(take)?;
            has_value_pages = true;
            if requires_all_null && null_items.is_none() {
                return Err(Error::not_supported(format!(
                    "Repeated byte planning is unavailable for {data_type:?}: no all-null materialization bound"
                )));
            }
            if take != 0 && is_packed_struct && page.dictionary_len().is_some() {
                return Err(Error::not_supported(
                    "Repeated packed Struct dictionary estimates are unavailable",
                ));
            }
            let page = if let Some(items) = null_items {
                if dictionary_value_type.is_some() {
                    dictionary_pages += 1;
                }
                crate::decoder::RepeatedSizeEstimate {
                    bytes: all_null_decoded_bytes(data_type, items.max_items)?
                        .checked_add(items.bytes)
                        .ok_or_else(|| {
                            Error::not_supported("All-null field buffers overflowed u64")
                        })?,
                    max_items: items.max_items,
                }
            } else if let Some(value_type) = dictionary_value_type {
                let page = page.decoded_repeated_dictionary_size(take).map_err(|error| match error {
                    Error::NotSupported { .. } => Error::not_supported(format!(
                        "Cannot bound retained dictionary buffers for {take} parent rows of field '{}' ({data_type}) on page {page_num}: {error}",
                        self.field.name(),
                    )),
                    other => other,
                })?;
                dictionary_validity_bytes = dictionary_validity_bytes
                    .checked_add(dictionary_concat_validity_bytes(
                        value_type,
                        page.dictionary_items,
                    )?)
                    .ok_or_else(|| {
                        Error::not_supported(
                            "Repeated dictionary concatenation validity overflowed u64",
                        )
                    })?;
                dictionary_pages += 1;
                page.repeated
            } else {
                page.decoded_repeated_bytes(take, bits_per_value)?
            };
            materialized_items = materialized_items
                .checked_add(page.max_items)
                .ok_or_else(|| Error::not_supported("Materialized item count overflowed u64"))?;
            estimate.bytes = estimate
                .bytes
                .checked_add(page.bytes)
                .ok_or_else(|| Error::not_supported("Repeated page bytes overflowed u64"))?;
            estimate.max_items = estimate
                .max_items
                .checked_add(page.max_items)
                .ok_or_else(|| Error::not_supported("Repeated page item count overflowed u64"))?;
            remaining -= take;
        }
        if remaining > 0 {
            return Err(Error::not_supported(format!(
                "Repeated byte planning is unavailable for {data_type:?}: queued pages cover only {} of {num_rows} requested rows",
                num_rows - remaining,
            )));
        }
        if dictionary_pages > 1 {
            estimate.bytes = estimate
                .bytes
                .checked_add(dictionary_validity_bytes)
                .ok_or_else(|| {
                    Error::not_supported("Repeated concatenated dictionary bytes overflowed u64")
                })?;
        }
        let materialized_bytes = if requires_all_null || !has_value_pages {
            // Null-only schemas and projection pages already sized their output.
            0
        } else if is_fixed_size_list || is_packed_struct {
            // Structural levels count composite slots, including null placeholders,
            // rather than scalar children. Keep max_items in that coordinate
            // system for enclosing lists and scale only the materialized buffers.
            let fixed_bytes =
                fixed_width_decoded_bytes(data_type, materialized_items, is_nullable)?;
            let mut bytes = if let Some(bytes) = fixed_bytes {
                bytes
            } else {
                empty_materialization_bytes(
                    data_type,
                    materialized_items,
                    EmptyMaterialization::Null,
                )?
            };
            if is_packed_struct {
                // Packed builders divide their reservation evenly among children.
                // Unequal widths can grow beyond their shares. Adaptive codecs
                // for nested fields can reserve the exact decoded size instead
                // of twice the stored bytes, so cover that initial reservation too.
                let growth_factor = match data_type {
                    DataType::Struct(fields)
                        if fields.iter().any(|field| {
                            matches!(
                                field.data_type(),
                                DataType::Struct(..) | DataType::FixedSizeList(..)
                            )
                        }) =>
                    {
                        3
                    }
                    _ => 2,
                };
                estimate.bytes = estimate.bytes.checked_mul(2).ok_or_else(|| {
                    Error::not_supported("Repeated packed Struct reservation overflowed u64")
                })?;
                bytes = bytes.checked_mul(growth_factor).ok_or_else(|| {
                    Error::not_supported("Repeated packed Struct buffers overflowed u64")
                })?;
            }
            // Each child buffer can retain a separate 64-byte allocation even
            // for a tiny selection. The page's 8-byte stored-buffer alignment
            // does not cover this repeated allocation slack.
            bytes
                .checked_add(if fixed_bytes.is_none() {
                    0
                } else {
                    fixed_width_allocation_padding(
                        data_type,
                        is_nullable,
                        if is_packed_struct {
                            FixedWidthPadding::AllBuffers
                        } else {
                            FixedWidthPadding::Bitmaps
                        },
                    )?
                })
                .ok_or_else(|| Error::not_supported("Repeated composite buffers overflowed u64"))?
        } else if let Some(value_type) = dictionary_value_type {
            // Concatenation can create key and value validity, and Boolean
            // dictionary values use another bitmap. Each can retain a separate
            // 64-byte allocation even for a single selected key.
            let bitmap_padding = 64 * (2 + u64::from(value_type == &DataType::Boolean));
            estimate
                .max_items
                .div_ceil(8)
                .checked_add(bitmap_padding)
                .ok_or_else(|| {
                    Error::not_supported("Repeated dictionary bitmap buffers overflowed u64")
                })?
        } else if data_type != &DataType::Null && is_nullable {
            estimate.max_items.div_ceil(8)
        } else {
            0
        };
        estimate.bytes = estimate
            .bytes
            .checked_add(materialized_bytes)
            .ok_or_else(|| Error::not_supported("Repeated field buffers overflowed u64"))?;
        Ok(estimate)
    }

    fn decoded_bytes(&self, num_rows: u64) -> Result<u64> {
        let data_type = self.field.data_type();
        // Struct encoding pushes parent nulls into children without changing
        // their schema, so a non-nullable field can still restore a bitmap.
        let is_nullable = self.field.is_nullable() || self.has_nullable_ancestor;

        if let Some(bytes) = fixed_width_decoded_bytes(data_type, num_rows, is_nullable)? {
            return Ok(bytes);
        }
        let mut bytes = self.decoded_bytes_for_rows(num_rows)?;
        if self.byte_views {
            // Page offsets remain live while the view descriptors are built.
            bytes = bytes.saturating_add(num_rows.saturating_mul(16));
        }
        if is_nullable {
            let validity_bytes = num_rows.div_ceil(8);
            bytes = bytes.checked_add(validity_bytes).ok_or_else(|| {
                Error::not_supported(format!(
                    "plan_decoded_bytes: {bytes} data bytes plus {validity_bytes} validity bytes overflowed u64 for field '{}'",
                    self.field.name()
                ))
            })?;
        }
        Ok(bytes)
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::{
        Array, ArrayRef, BooleanArray, FixedSizeListArray, Int32Array, StringArray, StructArray,
        cast::AsArray,
    };
    use arrow_schema::{DataType, Field as ArrowField};
    use bytes::Bytes;
    use lance_arrow::BLOB_META_KEY;
    use lance_core::{Error, Result};

    use crate::EncodingsIo;
    use crate::buffer::LanceBuffer;
    #[cfg(feature = "zstd")]
    use crate::compression::VariablePerValueDecompressor;
    use crate::compression::VariableWidthOffsets;
    use crate::constants::PACKED_STRUCT_META_KEY;
    use crate::data::{BlockInfo, DataBlock, DictionaryDataBlock, FixedWidthDataBlock};
    use crate::decoder::{
        DecodePageTask, DecodedPage, FilterExpression, RepeatedSizeEstimate, RequestBatch,
        SchedulerContext, StructuralDecodeArrayTask, StructuralFieldDecoder,
        StructuralFieldScheduler, StructuralPageDecoder, VariablePageDecodePlan,
    };
    use crate::encodings::logical::primitive::fullzip_decode::tests::{
        variable_bridge_raw_task, variable_bridge_test_page,
    };
    use crate::encodings::logical::primitive::{
        CachedPage, CachedPageData, PageCacheView, PageDataCacheKey, SimpleAllNullScheduler,
        StructuralPageScheduler,
    };
    use crate::encodings::physical::binary::VariableDecoder;
    #[cfg(any(feature = "zstd", feature = "lz4"))]
    use crate::encodings::physical::block::CompressionScheme;
    #[cfg(feature = "zstd")]
    use crate::encodings::physical::block::{CompressedBufferEncoder, CompressionConfig};
    use crate::format::metadata;
    use crate::repdef::{CompositeRepDefUnraveler, DefinitionInterpretation, RepDefUnraveler};
    use crate::testing::SimulatedScheduler;

    use super::{
        ByteViewTask, PageInfoAndScheduler, StructuralCompositeDecodeArrayTask,
        StructuralPrimitiveFieldDecoder, StructuralPrimitiveFieldScheduler, StructuralSelection,
        pages_overlapping_ranges,
    };

    #[derive(Debug)]
    struct CacheMarker(u8);

    #[rstest::rstest]
    #[case::boolean(DataType::Boolean)]
    #[case::int64(DataType::Int64)]
    #[case::float64(DataType::Float64)]
    #[case::decimal(DataType::Decimal128(20, 3))]
    #[case::fixed_binary(DataType::FixedSizeBinary(9))]
    #[case::utf8(DataType::Utf8)]
    #[case::binary(DataType::Binary)]
    #[case::large_utf8(DataType::LargeUtf8)]
    #[case::large_binary(DataType::LargeBinary)]
    #[case::null(DataType::Null)]
    fn test_all_null_dictionary_materialization(
        #[case] values: DataType,
        #[values(
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64
        )]
        keys: DataType,
        #[values(0, 1, 3, 65)] rows: usize,
    ) {
        let data_type = DataType::Dictionary(Box::new(keys), Box::new(values));
        let array = arrow_array::new_null_array(&data_type, rows);
        let bound = super::all_null_decoded_bytes(&data_type, rows as u64).unwrap();
        assert!(bound >= array.get_buffer_memory_size() as u64);
        assert_eq!(array.to_data().child_data()[0].len(), 0);
    }

    #[rstest::rstest]
    #[case::keys(
        DataType::Dictionary(Box::new(DataType::UInt64), Box::new(DataType::Utf8)),
        u64::MAX
    )]
    #[case::offset_count(DataType::Utf8, u64::MAX)]
    #[case::offset_bytes(DataType::LargeBinary, u64::MAX / 8)]
    #[case::children(DataType::FixedSizeList(Arc::new(ArrowField::new("item", DataType::Int64, false)), 3), u64::MAX / 2)]
    fn test_all_null_dictionary_materialization_overflow(
        #[case] data_type: DataType,
        #[case] rows: u64,
    ) {
        let error = super::all_null_decoded_bytes(&data_type, rows).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("overflowed u64"));
    }

    #[test]
    fn test_all_null_dictionary_non_nullable_children() {
        let dictionary = DataType::Dictionary(Box::new(DataType::UInt8), Box::new(DataType::Utf8));
        let data_type = DataType::Struct(
            vec![
                ArrowField::new("dictionary", dictionary.clone(), false),
                ArrowField::new(
                    "vectors",
                    DataType::FixedSizeList(
                        Arc::new(ArrowField::new("item", dictionary, false)),
                        3,
                    ),
                    false,
                ),
            ]
            .into(),
        );
        let array = arrow_array::new_null_array(&data_type, 7);
        let bound = super::all_null_decoded_bytes(&data_type, 7).unwrap();
        assert!(bound >= array.get_buffer_memory_size() as u64);
        assert_eq!(array.to_data().child_data()[0].null_count(), 7);
        assert_eq!(
            array.to_data().child_data()[1].child_data()[0].null_count(),
            21
        );
    }

    #[derive(Debug)]
    struct MockVariablePageTask {
        plan: Option<VariablePageDecodePlan>,
        append_bytes: Vec<u8>,
        append_offsets: Vec<u64>,
    }

    impl DecodePageTask for MockVariablePageTask {
        fn decode(self: Box<Self>) -> Result<DecodedPage> {
            Err(Error::not_supported("mock decode unused".to_string()))
        }

        fn variable_decode_plan(&self) -> Option<VariablePageDecodePlan> {
            self.plan
        }

        fn decode_variable_into(
            self: Box<Self>,
            out_data: &mut Vec<u8>,
            out_offsets: &mut VariableWidthOffsets,
        ) -> Result<RepDefUnraveler> {
            let num_rows = self.plan.map_or(0, |p| p.num_values);
            out_data.extend_from_slice(&self.append_bytes);
            match out_offsets {
                VariableWidthOffsets::U32(offsets) => {
                    offsets.extend(self.append_offsets.iter().map(|&v| v as u32));
                }
                VariableWidthOffsets::U64(offsets) => {
                    offsets.extend(self.append_offsets.iter().copied());
                }
            }
            Ok(RepDefUnraveler::new(
                None,
                None,
                vec![DefinitionInterpretation::AllValidItem].into(),
                num_rows,
            ))
        }
    }

    fn mock_variable_page_with_plan(plan: VariablePageDecodePlan) -> Box<MockVariablePageTask> {
        Box::new(MockVariablePageTask {
            plan: Some(plan),
            append_bytes: Vec::new(),
            append_offsets: Vec::new(),
        })
    }

    fn mock_variable_composite(
        data_type: DataType,
        tasks: Vec<Box<dyn DecodePageTask>>,
    ) -> StructuralCompositeDecodeArrayTask {
        StructuralCompositeDecodeArrayTask {
            tasks,
            should_validate: true,
            data_type,
        }
    }

    #[test]
    fn fullzip_byte_views_retain_both_page_payloads() {
        let first = b"first long string".to_vec();
        let second = b"second long string".to_vec();
        let pointers = [first.as_ptr(), second.as_ptr()];
        let tasks = [first, second]
            .into_iter()
            .map(|bytes| {
                let end = bytes.len() as u32;
                variable_bridge_raw_task(
                    Arc::new(VariableDecoder::default()),
                    bytes,
                    LanceBuffer::reinterpret_vec(vec![0_u32, end, end]),
                    32,
                    2,
                    vec![0, 1],
                )
            })
            .collect();
        let decoded = Box::new(ByteViewTask {
            tasks,
            data_type: DataType::Utf8,
            should_validate: true,
            num_rows: 4,
        })
        .decode()
        .unwrap();
        let views = decoded.array.as_string_view();
        assert_eq!(
            views.iter().collect::<Vec<_>>(),
            [
                Some("first long string"),
                None,
                Some("second long string"),
                None
            ]
        );
        assert_eq!(views.data_buffers().len(), 2);
        assert_eq!([views.value(0).as_ptr(), views.value(2).as_ptr()], pointers);
    }

    /// Byte views keep a page payload only if `Buffer::into_mutable` accepts it, which never
    /// holds for a pooled (custom) allocation. A compressed page above the pool threshold must
    /// therefore still decode into a standard allocation and be retained zero-copy.
    #[cfg(feature = "zstd")]
    #[test]
    fn compressed_byte_view_page_above_pool_threshold_is_retained() {
        // A value above the 1 MiB pool threshold plus an inline-sized one. A retained page keeps
        // the inline bytes in its data buffer; a copied page holds only the referenced bytes.
        let large = vec![b'v'; 3 << 19];
        let small = b"tiny";
        let mut raw = large.clone();
        raw.extend_from_slice(small);
        let value_offsets = [0_u64, large.len() as u64, raw.len() as u64];
        let compressor = CompressedBufferEncoder::try_new(CompressionConfig::new(
            CompressionScheme::Zstd,
            Some(0),
        ))
        .unwrap();
        let mut compressed = Vec::new();
        let offsets = compressor
            .per_value_compress(&raw, &value_offsets, &mut compressed)
            .unwrap();
        let decompressor: Arc<dyn VariablePerValueDecompressor> = Arc::new(compressor);
        let task = variable_bridge_raw_task(decompressor, compressed, offsets, 64, 2, vec![0, 0]);

        let decoded = Box::new(ByteViewTask {
            tasks: vec![task],
            data_type: DataType::LargeBinary,
            should_validate: true,
            num_rows: 2,
        })
        .decode()
        .unwrap();
        let views = decoded.array.as_binary_view();
        assert_eq!(views.value(0), large.as_slice());
        assert_eq!(views.value(1), small);
        assert_eq!(views.data_buffers().len(), 1);
        assert_eq!(
            views.data_buffers()[0].len(),
            raw.len(),
            "the decompressed page payload was copied instead of retained"
        );
    }

    #[derive(Debug)]
    struct CountingPageTask {
        page: DecodedPage,
        decode_calls: Arc<AtomicUsize>,
    }

    impl DecodePageTask for CountingPageTask {
        fn decode(self: Box<Self>) -> Result<DecodedPage> {
            self.decode_calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.page)
        }
    }

    #[rstest::rstest]
    #[case::bridge(true)]
    #[case::fallback(false)]
    fn test_dictionary_bridge_reuses_decoded_keys(#[case] can_bridge: bool) {
        fn string_block(items: Vec<&str>) -> DataBlock {
            DataBlock::from_decoded_array(Arc::new(StringArray::from(items)))
        }

        fn dictionary(items: Vec<&str>) -> DataBlock {
            DataBlock::Dictionary(DictionaryDataBlock::from_parts(
                FixedWidthDataBlock {
                    data: LanceBuffer::from(vec![1_u8, 0, 1]),
                    bits_per_value: 8,
                    num_values: 3,
                    block_info: BlockInfo::new(),
                },
                string_block(items),
            ))
        }

        let first_calls = Arc::new(AtomicUsize::new(0));
        let second_calls = Arc::new(AtomicUsize::new(0));
        let make_task = |data: DataBlock, decode_calls| {
            let repdef = RepDefUnraveler::new(
                None,
                None,
                vec![DefinitionInterpretation::AllValidItem].into(),
                data.num_values(),
            );
            Box::new(CountingPageTask {
                page: DecodedPage { data, repdef },
                decode_calls,
            })
        };
        let second = if can_bridge {
            dictionary(vec!["much longer", ""])
        } else {
            string_block(vec!["", "much longer", ""])
        };
        let mut composite = mock_variable_composite(
            DataType::Utf8,
            vec![
                make_task(dictionary(vec!["a", "beta"]), first_calls.clone()),
                make_task(second, second_calls.clone()),
            ],
        );

        assert_eq!(
            composite.prepare_dictionary_pages(32).unwrap().is_some(),
            can_bridge
        );
        let actual = Box::new(composite).decode().unwrap();
        let expected = StringArray::from(vec!["beta", "a", "beta", "", "much longer", ""]);
        assert_eq!(actual.array.as_ref(), &expected as &dyn Array);
        assert_eq!(first_calls.load(Ordering::Relaxed), 1);
        assert_eq!(second_calls.load(Ordering::Relaxed), 1);
    }

    #[rstest::rstest]
    #[case::i32_bytes(DataType::Utf8, 32, 1, i32::MAX as u64, 1)]
    #[case::u64_bytes(DataType::LargeBinary, 64, 1, u64::MAX, 1)]
    #[case::u64_values(DataType::LargeBinary, 64, u64::MAX, 0, 0)]
    fn test_variable_decode_plan_returns_none_on_overflow(
        #[case] data_type: DataType,
        #[case] bits_per_offset: u8,
        #[case] first_values: u64,
        #[case] first_bytes: u64,
        #[case] second_bytes: u64,
    ) {
        let task = mock_variable_composite(
            data_type,
            vec![
                mock_variable_page_with_plan(VariablePageDecodePlan {
                    num_values: first_values,
                    decompressed_bytes: first_bytes,
                    bits_per_offset,
                }),
                mock_variable_page_with_plan(VariablePageDecodePlan {
                    num_values: 1,
                    decompressed_bytes: second_bytes,
                    bits_per_offset,
                }),
            ],
        );
        assert_eq!(task.variable_decode_plan(), None);
    }

    #[rstest::rstest]
    #[case::extra_offsets(vec![1], vec![1, 2], 1)]
    #[case::missing_offsets(vec![1], vec![], 1)]
    #[case::balanced_total(vec![1, 1], vec![], 0)]
    fn test_decode_variable_rejects_mismatched_offset_count(
        #[case] first_offsets: Vec<u64>,
        #[case] second_offsets: Vec<u64>,
        #[case] error_page: usize,
    ) {
        let plan = VariablePageDecodePlan {
            num_values: 1,
            decompressed_bytes: 1,
            bits_per_offset: 32,
        };
        let task = Box::new(mock_variable_composite(
            DataType::Binary,
            vec![
                Box::new(MockVariablePageTask {
                    plan: Some(plan),
                    append_bytes: vec![b'a'],
                    append_offsets: first_offsets,
                }),
                Box::new(MockVariablePageTask {
                    plan: Some(plan),
                    append_bytes: vec![b'b'],
                    append_offsets: second_offsets,
                }),
            ],
        ));
        let Err(err) = task.decode() else {
            panic!("expected decode error");
        };
        assert!(
            matches!(err, Error::CorruptFile { .. }),
            "unexpected: {err}"
        );
        assert!(
            err.to_string().contains(&format!("page {error_page}")),
            "unexpected: {err}"
        );
        assert!(err.to_string().contains("offsets"), "unexpected: {err}");
    }

    #[test]
    fn test_variable_fullzip_plan_rejects_bad_offsets_and_nonzero_start() {
        let raw_decoder = Arc::new(VariableDecoder::default());
        for offsets in [
            vec![0_u32, 3],
            vec![0_u32, 3, 3, 3, 3],
            vec![1_u32, 3, 3, 3],
        ] {
            let task = variable_bridge_raw_task(
                raw_decoder.clone(),
                b"abc".to_vec(),
                LanceBuffer::reinterpret_vec(offsets),
                32,
                3,
                vec![0_u16, 1, 0],
            );
            assert_eq!(task.variable_decode_plan(), None);
        }

        let composite = StructuralCompositeDecodeArrayTask {
            tasks: vec![
                variable_bridge_test_page("left", 32, None),
                variable_bridge_raw_task(
                    raw_decoder,
                    b"xxright".to_vec(),
                    LanceBuffer::reinterpret_vec(vec![2_u32, 7, 7, 7]),
                    32,
                    3,
                    vec![0_u16, 1, 0],
                ),
            ],
            should_validate: true,
            data_type: DataType::Utf8,
        };
        assert_eq!(composite.variable_decode_plan(), None);
    }

    #[cfg(any(feature = "zstd", feature = "lz4"))]
    fn assert_variable_bridging_case(
        data_type: DataType,
        bits_per_offset: u8,
        scheme: CompressionScheme,
        compress_second_page: bool,
    ) {
        let second_scheme = compress_second_page.then_some(scheme);
        let task = Box::new(StructuralCompositeDecodeArrayTask {
            tasks: vec![
                variable_bridge_test_page("left", bits_per_offset, Some(scheme)),
                variable_bridge_test_page("β", bits_per_offset, second_scheme),
            ],
            should_validate: true,
            data_type: data_type.clone(),
        });
        let (plan, page_plans) = task
            .variable_decode_plan()
            .expect("valid FullZip pages should bridge");
        assert_eq!(
            plan,
            VariablePageDecodePlan {
                num_values: 6,
                decompressed_bytes: 6,
                bits_per_offset,
            }
        );
        assert_eq!(page_plans, [(3, 4), (3, 2)]);

        let result = task.decode().unwrap();
        assert_eq!(result.data_size, 6 + 7 * u64::from(bits_per_offset / 8));
        let expected = StringArray::from(vec![
            Some("left"),
            None,
            Some(""),
            Some("β"),
            None,
            Some(""),
        ]);
        let expected = arrow_cast::cast(&expected, &data_type).unwrap();
        assert_eq!(result.array.as_ref(), expected.as_ref());
        assert_eq!(
            result.array.to_data().buffers()[0],
            expected.to_data().buffers()[0],
            "rebased offsets"
        );
    }

    #[cfg(feature = "zstd")]
    mod zstd {
        use std::collections::HashMap;
        use std::sync::Arc;

        use arrow_array::{Array, LargeBinaryArray, ListArray, StringArray};
        use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
        use arrow_schema::{DataType, Field as ArrowField};
        use rstest::rstest;

        use crate::buffer::LanceBuffer;
        use crate::constants::{
            COMPRESSION_META_KEY, DICT_DIVISOR_META_KEY, DICT_SIZE_RATIO_META_KEY,
            STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
        };
        use crate::decoder::StructuralDecodeArrayTask;
        use crate::encodings::logical::primitive::fullzip_decode::tests::variable_bridge_raw_task;
        use crate::encodings::physical::block::{
            CompressedBufferEncoder, CompressionConfig, CompressionScheme,
        };
        use crate::testing::{TestCases, check_round_trip_encoding_of_data};

        use super::{StructuralCompositeDecodeArrayTask, assert_variable_bridging_case};

        fn zstd_fullzip_metadata() -> HashMap<String, String> {
            HashMap::from([
                (COMPRESSION_META_KEY.to_string(), "zstd".to_string()),
                (
                    STRUCTURAL_ENCODING_META_KEY.to_string(),
                    STRUCTURAL_ENCODING_FULLZIP.to_string(),
                ),
                (DICT_DIVISOR_META_KEY.to_string(), "100000".to_string()),
                (DICT_SIZE_RATIO_META_KEY.to_string(), "0.0001".to_string()),
            ])
        }

        #[rstest]
        #[case::utf8(DataType::Utf8, 32, true)]
        #[case::large_utf8(DataType::LargeUtf8, 64, true)]
        #[case::binary(DataType::Binary, 32, true)]
        #[case::large_binary(DataType::LargeBinary, 64, true)]
        #[case::mixed_compression(DataType::Utf8, 32, false)]
        #[case::mixed_large_binary(DataType::LargeBinary, 64, false)]
        fn test_variable_fullzip_page_bridging(
            #[case] data_type: DataType,
            #[case] bits_per_offset: u8,
            #[case] compress_second_page: bool,
        ) {
            assert_variable_bridging_case(
                data_type,
                bits_per_offset,
                CompressionScheme::Zstd,
                compress_second_page,
            );
        }

        #[test]
        fn test_variable_fullzip_raw_zstd_falls_back() {
            let encoder = Arc::new(
                CompressedBufferEncoder::try_new(CompressionConfig::new(
                    CompressionScheme::Zstd,
                    Some(0),
                ))
                .unwrap(),
            );
            let make_raw_page = |val: &str| {
                let raw = ::zstd::bulk::compress(val.as_bytes(), 0).unwrap();
                let end = raw.len() as u32;
                variable_bridge_raw_task(
                    encoder.clone(),
                    raw,
                    LanceBuffer::reinterpret_vec(vec![0_u32, end, end]),
                    32,
                    2,
                    vec![0_u16, 1],
                )
            };
            let task = Box::new(StructuralCompositeDecodeArrayTask {
                tasks: vec![make_raw_page("raw-left"), make_raw_page("raw-right")],
                should_validate: true,
                data_type: DataType::Utf8,
            });
            assert_eq!(task.variable_decode_plan(), None);
            let result = task.decode().unwrap().array;
            let expected = StringArray::from(vec![Some("raw-left"), None, Some("raw-right"), None]);
            assert_eq!(result.as_ref(), &expected);
        }

        #[test]
        fn test_variable_fullzip_zstd_longer_than_declared_errors() {
            let encoder = Arc::new(
                CompressedBufferEncoder::try_new(CompressionConfig::new(
                    CompressionScheme::Zstd,
                    Some(0),
                ))
                .unwrap(),
            );
            let mut bad_data = Vec::new();
            encoder
                .per_value_compress(b"ten-bytes!", &[0, 10], &mut bad_data)
                .unwrap();
            bad_data[..8].copy_from_slice(&4_u64.to_le_bytes());
            let bad_end = bad_data.len() as u32;
            let page0 = variable_bridge_raw_task(
                encoder.clone(),
                bad_data,
                LanceBuffer::reinterpret_vec(vec![0_u32, bad_end]),
                32,
                1,
                vec![0_u16],
            );

            let mut ok_data = Vec::new();
            encoder
                .per_value_compress(b"twenty-bytes-payload", &[0, 20], &mut ok_data)
                .unwrap();
            let ok_end = ok_data.len() as u32;
            let page1 = variable_bridge_raw_task(
                encoder,
                ok_data,
                LanceBuffer::reinterpret_vec(vec![0_u32, ok_end]),
                32,
                1,
                vec![0_u16],
            );

            let task = Box::new(StructuralCompositeDecodeArrayTask {
                tasks: vec![page0, page1],
                should_validate: true,
                data_type: DataType::Utf8,
            });
            assert!(task.variable_decode_plan().is_some());
            let Err(err) = task.decode() else {
                panic!("expected decode error");
            };
            assert!(
                matches!(err, lance_core::Error::CorruptFile { .. }),
                "unexpected: {err}"
            );
            assert!(
                err.to_string()
                    .contains("Zstd produced 10 bytes, expected 4"),
                "unexpected: {err}"
            );
        }

        #[tokio::test]
        async fn test_variable_fullzip_zstd_multipage_round_trip() {
            let repeated = "zstd-bridged-payload-".repeat(160);
            let make_utf8_chunk = |page_idx: usize| -> Arc<dyn Array> {
                let mut rows = Vec::with_capacity(16);
                for row_idx in 0..16 {
                    if row_idx == 2 {
                        rows.push(None);
                    } else if row_idx == 5 {
                        rows.push(Some(String::new()));
                    } else {
                        rows.push(Some(format!("{repeated}p{page_idx}-r{row_idx}")));
                    }
                }
                Arc::new(StringArray::from(rows))
            };
            let utf8_chunks = vec![make_utf8_chunk(0), make_utf8_chunk(1), make_utf8_chunk(2)];
            let test_cases = TestCases::default()
                .with_structural_encodings()
                .with_page_sizes(vec![1])
                .with_slicing_modes([false, true])
                .with_ingest_batch_counts([1])
                .with_batch_size(10)
                .with_range(5..42)
                .with_indices(vec![2, 18, 35, 46])
                .with_expected_encoding("zstd");
            check_round_trip_encoding_of_data(utf8_chunks, &test_cases, zstd_fullzip_metadata())
                .await;

            let make_large_binary_chunk = |page_idx: usize| -> Arc<dyn Array> {
                let mut rows = Vec::with_capacity(16);
                for row_idx in 0..16 {
                    if row_idx == 3 {
                        rows.push(None);
                    } else if row_idx == 7 {
                        rows.push(Some(Vec::new()));
                    } else {
                        rows.push(Some(
                            format!("{repeated}bin-p{page_idx}-r{row_idx}").into_bytes(),
                        ));
                    }
                }
                let refs: Vec<Option<&[u8]>> = rows.iter().map(|r| r.as_deref()).collect();
                Arc::new(LargeBinaryArray::from(refs))
            };
            let binary_chunks = vec![
                make_large_binary_chunk(0),
                make_large_binary_chunk(1),
                make_large_binary_chunk(2),
            ];
            check_round_trip_encoding_of_data(binary_chunks, &test_cases, zstd_fullzip_metadata())
                .await;

            let item_field = Arc::new(
                ArrowField::new("item", DataType::Utf8, true)
                    .with_metadata(zstd_fullzip_metadata()),
            );
            let make_list_chunk = |page_idx: usize| -> Arc<dyn Array> {
                let mut list_validity = Vec::with_capacity(16);
                let mut list_offsets = Vec::with_capacity(17);
                let mut items: Vec<Option<String>> = Vec::new();
                list_offsets.push(0_i32);
                for row_idx in 0..16 {
                    if row_idx == 1 {
                        list_validity.push(false);
                    } else if row_idx == 4 {
                        list_validity.push(true);
                    } else if row_idx == 8 {
                        list_validity.push(true);
                        items.push(None);
                        items.push(Some(format!("{repeated}list-p{page_idx}-r{row_idx}")));
                    } else {
                        list_validity.push(true);
                        items.push(Some(format!("{repeated}list-p{page_idx}-r{row_idx}-a")));
                        items.push(Some(format!("{repeated}list-p{page_idx}-r{row_idx}-b")));
                    }
                    list_offsets.push(items.len() as i32);
                }
                let values = Arc::new(StringArray::from(items));
                Arc::new(ListArray::new(
                    item_field.clone(),
                    OffsetBuffer::new(ScalarBuffer::from(list_offsets)),
                    values,
                    Some(NullBuffer::from(list_validity)),
                ))
            };
            let list_chunks = vec![make_list_chunk(0), make_list_chunk(1), make_list_chunk(2)];
            check_round_trip_encoding_of_data(list_chunks, &test_cases, HashMap::new()).await;
        }
    }

    #[cfg(feature = "lz4")]
    mod lz4 {
        use std::sync::Arc;

        use arrow_schema::DataType;
        use rstest::rstest;

        use crate::buffer::LanceBuffer;
        use crate::decoder::StructuralDecodeArrayTask;
        use crate::encodings::logical::primitive::fullzip_decode::tests::variable_bridge_raw_task;
        use crate::encodings::physical::block::{
            CompressedBufferEncoder, CompressionConfig, CompressionScheme,
        };

        use super::{StructuralCompositeDecodeArrayTask, assert_variable_bridging_case};

        #[rstest]
        #[case::utf8(DataType::Utf8, 32, true)]
        #[case::large_utf8(DataType::LargeUtf8, 64, true)]
        #[case::binary(DataType::Binary, 32, true)]
        #[case::large_binary(DataType::LargeBinary, 64, true)]
        #[case::mixed_compression(DataType::Utf8, 32, false)]
        #[case::mixed_large_binary(DataType::LargeBinary, 64, false)]
        fn test_variable_fullzip_page_bridging(
            #[case] data_type: DataType,
            #[case] bits_per_offset: u8,
            #[case] compress_second_page: bool,
        ) {
            assert_variable_bridging_case(
                data_type,
                bits_per_offset,
                CompressionScheme::Lz4,
                compress_second_page,
            );
        }

        #[test]
        fn test_variable_fullzip_lz4_forged_prefix_skips_bridging_and_errors() {
            let encoder = Arc::new(
                CompressedBufferEncoder::try_new(CompressionConfig::new(
                    CompressionScheme::Lz4,
                    None,
                ))
                .unwrap(),
            );
            let mut forged = Vec::new();
            encoder
                .per_value_compress(b"lz4-value", &[0, 9], &mut forged)
                .unwrap();
            forged[..4].copy_from_slice(&u32::MAX.to_le_bytes());
            let end = forged.len() as u64;

            let make_bad_page = || {
                variable_bridge_raw_task(
                    encoder.clone(),
                    forged.clone(),
                    LanceBuffer::reinterpret_vec(vec![0_u64, end]),
                    64,
                    1,
                    vec![0_u16],
                )
            };
            let task = Box::new(StructuralCompositeDecodeArrayTask {
                tasks: vec![make_bad_page(), make_bad_page()],
                should_validate: true,
                data_type: DataType::LargeBinary,
            });
            assert_eq!(task.variable_decode_plan(), None);
            let Err(err) = task.decode() else {
                panic!("expected decode error");
            };
            assert!(
                matches!(err, lance_core::Error::InvalidInput { .. }),
                "unexpected: {err}"
            );
            assert!(
                err.to_string()
                    .contains("LZ4 declares 4294967295 output bytes"),
                "unexpected: {err}"
            );
        }
    }

    #[test]
    fn test_packed_struct_restores_child_validity() {
        let array = StructArray::new(
            vec![Arc::new(ArrowField::new("value", DataType::Int32, false))].into(),
            vec![Arc::new(Int32Array::from(vec![5, 0, 7])) as ArrayRef],
            None,
        );
        let mut repdef = CompositeRepDefUnraveler::new(vec![RepDefUnraveler::new(
            None,
            Some(vec![0, 1, 0]),
            vec![DefinitionInterpretation::NullableItem].into(),
            3,
        )]);
        let result =
            StructuralCompositeDecodeArrayTask::restore_validity(Arc::new(array), &mut repdef)
                .unwrap();
        let result = result.as_struct();
        assert_eq!(result.null_count(), 1);
        assert_eq!(result.column(0).nulls(), result.nulls());
        assert!(result.column(0).is_null(1));
        result.to_data().validate_full().unwrap();
    }

    impl lance_core::cache::DeepSizeOf for CacheMarker {
        fn deep_size_of_children(&self, _context: &mut lance_core::cache::Context) -> usize {
            0
        }
    }

    impl CachedPageData for CacheMarker {
        fn as_arc_any(self: Arc<Self>) -> Arc<dyn std::any::Any + Send + Sync + 'static> {
            self
        }
    }

    #[test]
    fn test_primitive_decoder_empty_page_queue_returns_error() {
        let field = Arc::new(ArrowField::new("vector", DataType::Float32, true));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, false);

        let err = decoder.drain(1).unwrap_err();
        assert!(
            matches!(&err, lance_core::Error::Internal { .. }),
            "expected internal error, got: {err:?}"
        );
        let message = err.to_string();
        for expected in [
            "Primitive decoder missing page decoder",
            "field 'vector'",
            "data_type=Float32",
            "requested_rows=1",
            "remaining_rows=1",
            "rows_drained_in_current=0",
            "queued_pages=0",
        ] {
            assert!(
                message.contains(expected),
                "expected error to contain {expected:?}, got: {message}"
            );
        }
    }

    #[rstest::rstest]
    #[case::boolean(DataType::Boolean)]
    #[case::integer(DataType::Int32)]
    #[case::decimal(DataType::Decimal128(12, 4))]
    #[case::empty_binary(DataType::FixedSizeBinary(0))]
    #[case::null(DataType::Null)]
    fn test_decoded_bytes_fsl_all_null_buffers(
        #[case] leaf_type: DataType,
        #[values(false, true)] is_child_nullable: bool,
        #[values(false, true)] has_nullable_ancestor: bool,
        #[values(1, 2)] depth: usize,
        #[values(0, 1, 7, 8, 9, 128)] rows: usize,
    ) {
        let mut data_type = leaf_type;
        for dimension in [5, 3].into_iter().take(depth) {
            data_type = DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", data_type, is_child_nullable)),
                dimension,
            );
        }
        let field = Arc::new(ArrowField::new(
            "value",
            data_type.clone(),
            !has_nullable_ancestor,
        ));
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, true)
            .with_nullable_ancestor(has_nullable_ancestor);
        // Arrow materializes all-null children even when only an ancestor is nullable.
        // This also covers schemas the writer cannot currently encode as all-null pages.
        let array = arrow_array::new_null_array(&data_type, rows);
        let actual = array.to_data().get_slice_memory_size().unwrap() as u64;
        let planned = decoder.decoded_bytes(rows as u64).unwrap();
        assert_eq!(planned, actual, "{rows} rows of {data_type}");
        assert_eq!(decoder.decoded_bytes(rows as u64).unwrap(), planned);
        assert_eq!(decoder.plan_decoded_bytes(rows as u64).unwrap()[7], planned);
    }

    #[rstest::rstest]
    fn test_decoded_bytes_fsl_non_nullable_boolean(#[values(1, 2)] depth: usize) {
        let rows = 7;
        let dimensions = &[5, 3][..depth];
        let leaf_rows = rows * dimensions.iter().product::<i32>() as usize;
        let mut array: ArrayRef = Arc::new(BooleanArray::from(vec![true; leaf_rows]));
        for &dimension in dimensions {
            array = Arc::new(FixedSizeListArray::new(
                Arc::new(ArrowField::new("item", array.data_type().clone(), false)),
                dimension,
                array,
                None,
            ));
        }
        assert_eq!(array.len(), rows);
        let field = Arc::new(ArrowField::new("value", array.data_type().clone(), false));
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        let actual = array.to_data().get_slice_memory_size().unwrap() as u64;
        assert_eq!(actual, leaf_rows.div_ceil(8) as u64);
        assert_eq!(decoder.decoded_bytes(rows as u64).unwrap(), actual);
    }

    #[rstest::rstest]
    #[case::parent(true, false)]
    #[case::ancestor(false, true)]
    #[case::child(false, false)]
    fn test_decoded_bytes_packed_struct_validity(
        #[case] nullable: bool,
        #[case] ancestor: bool,
        #[values(0, 1, 7, 8, 9)] rows: u64,
    ) {
        let data_type = DataType::Struct(
            vec![
                ArrowField::new("small", DataType::Int8, false),
                ArrowField::new("large", DataType::Int64, true),
            ]
            .into(),
        );
        let field = Arc::new(
            ArrowField::new("packed", data_type.clone(), nullable).with_metadata(
                std::collections::HashMap::from([(
                    PACKED_STRUCT_META_KEY.to_owned(),
                    "true".to_owned(),
                )]),
            ),
        );
        let decoder =
            StructuralPrimitiveFieldDecoder::new(&field, true).with_nullable_ancestor(ancestor);
        let expected = rows * 9 + rows.div_ceil(8) * if nullable || ancestor { 3 } else { 1 };
        assert_eq!(decoder.decoded_bytes(rows).unwrap(), expected);
        assert_eq!(decoder.plan_decoded_bytes(rows).unwrap()[7], expected);
        if nullable || ancestor {
            let array = arrow_array::new_null_array(&data_type, rows as usize);
            assert_eq!(
                expected,
                array.to_data().get_slice_memory_size().unwrap() as u64
            );
        }
    }

    #[rstest::rstest]
    fn test_decoded_bytes_nested_packed_struct_null_buffers(
        #[values(0, 1, 7, 9)] rows: usize,
        #[values(1, 2)] depth: usize,
    ) {
        let mut data_type =
            DataType::FixedSizeList(Arc::new(ArrowField::new("item", DataType::Int32, false)), 3);
        for _ in 0..depth {
            data_type = DataType::Struct(
                vec![
                    ArrowField::new("inner", data_type, false),
                    ArrowField::new("tag", DataType::Int8, false),
                ]
                .into(),
            );
        }
        let field = Arc::new(ArrowField::new("packed", data_type.clone(), true));
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        let array = arrow_array::new_null_array(&data_type, rows);
        assert_eq!(
            decoder.decoded_bytes(rows as u64).unwrap(),
            array.to_data().get_slice_memory_size().unwrap() as u64
        );
    }

    #[rstest::rstest]
    fn test_decoded_bytes_fsl_dictionary_unsupported(#[values(1, 2)] depth: usize) {
        let mut data_type =
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        for _ in 0..depth {
            data_type =
                DataType::FixedSizeList(Arc::new(ArrowField::new("item", data_type, true)), 3);
        }
        let field = Arc::new(ArrowField::new("value", data_type.clone(), true));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        // Loaded values are not proof of all-null materialization.
        decoder
            .page_decoders
            .push_back(Box::new(RepeatedEstimatePage {
                estimate: RepeatedSizeEstimate {
                    bytes: 32,
                    max_items: 2,
                },
                dictionary_len: Some(4),
            }));
        // The writer does not support this layout; exercise the decoder directly.
        assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
        assert_eq!(decoder.plan_decoded_bytes(0).unwrap(), [0; 8]);
        for rows in [1, 128] {
            for err in [
                decoder.decoded_bytes(rows).unwrap_err(),
                decoder.plan_decoded_bytes(rows).unwrap_err(),
            ] {
                assert!(matches!(err, Error::NotSupported { .. }));
                assert!(err.to_string().contains("materialized buffers"));
                assert!(err.to_string().contains(&data_type.to_string()));
            }
        }
    }

    #[rstest::rstest]
    #[case::child_rows(DataType::Boolean, 3, u64::MAX, 1)]
    #[case::value_bytes(DataType::Int32, 1, u64::MAX, 1)]
    #[case::bitmap_sum(DataType::Null, 1, u64::MAX, 8)]
    fn test_decoded_bytes_fsl_overflow(
        #[case] leaf_type: DataType,
        #[case] dimension: i32,
        #[case] rows: u64,
        #[case] depth: usize,
    ) {
        let mut data_type = leaf_type;
        for _ in 0..depth {
            data_type = DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", data_type, true)),
                dimension,
            );
        }
        let field = Arc::new(ArrowField::new("value", data_type, true));
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
        let err = decoder.decoded_bytes(rows).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));
        assert!(err.to_string().contains("overflowed u64"));
    }

    #[rstest::rstest]
    #[case::zero(0)]
    #[case::negative(-1)]
    fn test_decoded_bytes_fsl_invalid_dimension(#[case] dimension: i32) {
        let data_type = DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Boolean, true)),
            dimension,
        );
        let field = Arc::new(ArrowField::new("value", data_type, true));
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        let err = decoder.decoded_bytes(1).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains(&format!("dimension must be positive, got {dimension}"))
        );
    }

    #[rstest::rstest]
    #[case::utf8_view(DataType::Utf8View)]
    #[case::binary_view(DataType::BinaryView)]
    fn test_decoded_repeated_bytes_view_unsupported(#[case] data_type: DataType) {
        let field = Arc::new(ArrowField::new("value", data_type.clone(), true));
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        let empty = decoder.decoded_repeated_bytes(0).unwrap();
        assert_eq!(empty.bytes, 0);
        assert_eq!(empty.max_items, 0);
        let err = decoder.decoded_repeated_bytes(1).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));
        assert!(err.to_string().contains(&format!(
            "Repeated byte planning is unavailable for {data_type}"
        )));
    }

    #[derive(Debug)]
    struct RepeatedEstimatePage {
        estimate: RepeatedSizeEstimate,
        dictionary_len: Option<u64>,
    }

    impl StructuralPageDecoder for RepeatedEstimatePage {
        fn num_rows(&self) -> u64 {
            2
        }

        fn dictionary_len(&self) -> Option<u64> {
            self.dictionary_len
        }

        fn drain(&mut self, _: u64) -> Result<Box<dyn DecodePageTask>> {
            Err(Error::not_supported("mock drain unused"))
        }

        fn decoded_repeated_bytes(
            &self,
            num_rows: u64,
            bits_per_value: Option<u64>,
        ) -> Result<RepeatedSizeEstimate> {
            assert!(num_rows <= self.num_rows());
            assert_eq!(bits_per_value, Some(0));
            Ok(self.estimate)
        }

        fn decoded_repeated_dictionary_bytes(&self, num_rows: u64) -> Result<RepeatedSizeEstimate> {
            assert!(num_rows <= self.num_rows());
            assert!(self.dictionary_len.is_some());
            Ok(self.estimate)
        }
    }

    #[rstest::rstest]
    #[case::reservation(u64::MAX / 2 + 1, 0, false)]
    #[case::child_sum(0, u64::MAX / 8, false)]
    #[case::buffer_growth(0, u64::MAX / 24, false)]
    #[case::padding(u64::MAX / 2, 0, false)]
    #[case::adaptive_reservation(0, u64::MAX / 40, true)]
    fn test_repeated_packed_struct_overflow(
        #[case] bytes: u64,
        #[case] max_items: u64,
        #[case] nested: bool,
    ) {
        let mut data_type = DataType::Struct(
            vec![
                ArrowField::new("a", DataType::Int64, false),
                ArrowField::new("b", DataType::Int64, false),
            ]
            .into(),
        );
        if nested {
            data_type = DataType::Struct(vec![ArrowField::new("inner", data_type, false)].into());
        }
        let field = Arc::new(ArrowField::new("packed", data_type, true).with_metadata(
            std::collections::HashMap::from([(
                PACKED_STRUCT_META_KEY.to_owned(),
                "true".to_owned(),
            )]),
        ));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        decoder
            .page_decoders
            .push_back(Box::new(RepeatedEstimatePage {
                estimate: RepeatedSizeEstimate { bytes, max_items },
                dictionary_len: None,
            }));
        assert_eq!(
            decoder.decoded_repeated_bytes(0).unwrap(),
            RepeatedSizeEstimate::default()
        );
        let error = decoder.decoded_repeated_bytes(1).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("overflowed u64"), "{error}");
    }

    #[rstest::rstest]
    #[case::variable(DataType::Utf8)]
    #[case::boolean(DataType::Boolean)]
    #[case::null(DataType::Null)]
    #[case::zero_width(DataType::FixedSizeBinary(0))]
    #[case::fsl_struct(DataType::FixedSizeList(
        Arc::new(ArrowField::new("item", DataType::Struct(vec![ArrowField::new("value", DataType::Int32, true)].into()), true)),
        3
    ))]
    #[case::nested_variable_struct(DataType::Struct(vec![ArrowField::new("item", DataType::Utf8, true)].into()))]
    #[case::dictionary(DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Int32)))]
    fn test_repeated_packed_struct_dictionary_unsupported(#[case] child_type: DataType) {
        let field = Arc::new(
            ArrowField::new(
                "packed",
                DataType::Struct(vec![ArrowField::new("child", child_type, true)].into()),
                true,
            )
            .with_metadata(std::collections::HashMap::from([(
                PACKED_STRUCT_META_KEY.to_owned(),
                "true".to_owned(),
            )])),
        );
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        // Loaded values are not proof of all-null materialization.
        decoder
            .page_decoders
            .push_back(Box::new(RepeatedEstimatePage {
                estimate: RepeatedSizeEstimate {
                    bytes: 32,
                    max_items: 2,
                },
                dictionary_len: Some(4),
            }));
        let error = decoder.decoded_repeated_bytes(1).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains("Repeated packed Struct dictionary estimates are unavailable")
        );
    }

    #[rstest::rstest]
    #[case::blob(BLOB_META_KEY)]
    #[case::packed(PACKED_STRUCT_META_KEY)]
    fn test_repeated_packed_struct_child_metadata(
        #[case] metadata_key: &str,
        #[values(false, true)] inside_fsl: bool,
    ) {
        let mut child = ArrowField::new("child", DataType::Int32, false).with_metadata(
            std::collections::HashMap::from([(metadata_key.to_owned(), "true".to_owned())]),
        );
        if inside_fsl {
            child = ArrowField::new("vector", DataType::FixedSizeList(Arc::new(child), 3), false);
        }
        let field = Arc::new(
            ArrowField::new("packed", DataType::Struct(vec![child].into()), false).with_metadata(
                std::collections::HashMap::from([(
                    PACKED_STRUCT_META_KEY.to_owned(),
                    "true".to_owned(),
                )]),
            ),
        );
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        let error = decoder.decoded_repeated_bytes(1).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains("Repeated byte planning is unavailable")
        );
    }

    #[test]
    fn test_repeated_packed_struct_selected_pages() {
        let data_type =
            DataType::Struct(vec![ArrowField::new("child", DataType::Int32, false)].into());
        let field = Arc::new(
            ArrowField::new("packed", data_type.clone(), false).with_metadata(
                std::collections::HashMap::from([(
                    PACKED_STRUCT_META_KEY.to_owned(),
                    "true".to_owned(),
                )]),
            ),
        );
        let mut decoder =
            StructuralPrimitiveFieldDecoder::new(&field, true).with_nullable_ancestor(true);
        for dictionary_len in [None, None, Some(1)] {
            decoder
                .page_decoders
                .push_back(Box::new(RepeatedEstimatePage {
                    estimate: RepeatedSizeEstimate {
                        bytes: 8,
                        max_items: 7,
                    },
                    dictionary_len,
                }));
        }
        let first = decoder.decoded_repeated_bytes(2).unwrap();
        let both = decoder.decoded_repeated_bytes(4).unwrap();
        assert_eq!(first.max_items, 7);
        assert_eq!(both.max_items, 14);
        let array = arrow_array::new_null_array(&data_type, 14);
        assert!(both.bytes >= array.get_buffer_memory_size() as u64);
        assert!(
            decoder
                .decoded_repeated_bytes(5)
                .unwrap_err()
                .to_string()
                .contains("packed Struct dictionary")
        );
        assert_eq!(decoder.decoded_repeated_bytes(2).unwrap(), first);
    }

    #[rstest::rstest]
    #[case::fsl(DataType::FixedSizeList(
        Arc::new(ArrowField::new("item", DataType::Int32, true)),
        3
    ))]
    #[case::list(DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))))]
    #[case::struct_type(DataType::Struct(vec![ArrowField::new("item", DataType::Int32, true)].into()))]
    #[case::dictionary(DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Int32)))]
    #[case::view(DataType::Utf8View)]
    #[case::null(DataType::Null)]
    fn test_decoded_repeated_bytes_retained_dictionary_unsupported(#[case] value_type: DataType) {
        let data_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(value_type));
        let field = Arc::new(ArrowField::new("items", data_type.clone(), true));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        // Loaded values are not proof of all-null materialization.
        decoder
            .page_decoders
            .push_back(Box::new(RepeatedEstimatePage {
                estimate: RepeatedSizeEstimate {
                    bytes: 32,
                    max_items: 2,
                },
                dictionary_len: Some(4),
            }));
        assert_eq!(
            decoder.decoded_repeated_bytes(0).unwrap(),
            RepeatedSizeEstimate::default()
        );
        let error = decoder.decoded_repeated_bytes(1).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains("Repeated byte planning is unavailable")
        );
        assert!(error.to_string().contains(&format!("{data_type:?}")));
    }

    #[rstest::rstest]
    #[case::page_bytes(u64::MAX, 1, 1)]
    #[case::item_count(0, u64::MAX, 1)]
    #[case::concat_validity(u64::MAX / 2, 1, 8)]
    fn test_decoded_repeated_bytes_retained_dictionary_overflow(
        #[case] bytes: u64,
        #[case] max_items: u64,
        #[case] dictionary_len: u64,
    ) {
        let field = Arc::new(ArrowField::new(
            "items",
            DataType::Dictionary(Box::new(DataType::UInt64), Box::new(DataType::Utf8)),
            true,
        ));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        for _ in 0..2 {
            decoder
                .page_decoders
                .push_back(Box::new(RepeatedEstimatePage {
                    estimate: RepeatedSizeEstimate { bytes, max_items },
                    dictionary_len: Some(dictionary_len),
                }));
        }
        let error = decoder.decoded_repeated_bytes(4).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("overflowed u64"), "{error}");
    }

    #[test]
    fn test_decoded_repeated_bytes_retained_dictionary_selected_pages() {
        let field = Arc::new(ArrowField::new(
            "items",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            false,
        ));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        for dictionary_len in [Some(17), Some(25), None] {
            decoder
                .page_decoders
                .push_back(Box::new(RepeatedEstimatePage {
                    estimate: RepeatedSizeEstimate {
                        bytes: 100,
                        max_items: 32,
                    },
                    dictionary_len,
                }));
        }
        let first = decoder.decoded_repeated_bytes(2).unwrap();
        let both = decoder.decoded_repeated_bytes(4).unwrap();
        assert_eq!(first.max_items, 32);
        assert_eq!(both.max_items, 64);
        assert!(first.bytes >= 100 + 4);
        assert!(both.bytes >= 200 + 8 + 3 + 4);
        let error = decoder.decoded_repeated_bytes(5).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("on page 2"));
        assert!(error.to_string().contains("without a retained dictionary"));
        assert_eq!(decoder.decoded_repeated_bytes(2).unwrap(), first);
    }

    #[rstest::rstest]
    #[case::boolean(DataType::Boolean)]
    #[case::integer(DataType::Int32)]
    fn test_decoded_repeated_bytes_fsl_item_count(
        #[case] leaf_type: DataType,
        #[values(false, true)] has_nullable_ancestor: bool,
    ) {
        let data_type = DataType::FixedSizeList(
            Arc::new(ArrowField::new(
                "item",
                DataType::FixedSizeList(Arc::new(ArrowField::new("value", leaf_type, false)), 3),
                false,
            )),
            5,
        );
        let field = Arc::new(ArrowField::new(
            "items",
            data_type.clone(),
            !has_nullable_ancestor,
        ));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true)
            .with_nullable_ancestor(has_nullable_ancestor);
        for _ in 0..2 {
            decoder
                .page_decoders
                .push_back(Box::new(RepeatedEstimatePage {
                    estimate: RepeatedSizeEstimate {
                        bytes: 32,
                        max_items: 7,
                    },
                    dictionary_len: None,
                }));
        }
        let array = arrow_array::new_null_array(&data_type, 14);
        let estimate = decoder.decoded_repeated_bytes(4).unwrap();
        assert_eq!(estimate.max_items, 14);
        assert!(estimate.bytes >= 64 + array.get_buffer_memory_size() as u64);
        assert_eq!(decoder.decoded_repeated_bytes(4).unwrap(), estimate);
        assert_eq!(
            decoder.decoded_repeated_bytes(0).unwrap(),
            RepeatedSizeEstimate::default()
        );
        let err = decoder.decoded_repeated_bytes(5).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));
        assert!(err.to_string().contains("queued pages cover only 4 of 5"));
    }

    #[rstest::rstest]
    #[case::child_count(DataType::Boolean, 3, 1, 0, u64::MAX, 1)]
    #[case::dimension_product(DataType::Boolean, i32::MAX, 3, 0, 2, 1)]
    #[case::value_bytes(DataType::Int32, 1, 1, 0, u64::MAX, 1)]
    #[case::bitmap_sum(DataType::Null, 1, 8, 0, u64::MAX, 1)]
    #[case::field_bytes(DataType::Boolean, 1, 1, u64::MAX, 1, 1)]
    #[case::page_bytes(DataType::Boolean, 1, 1, u64::MAX, 0, 2)]
    #[case::item_count(DataType::Boolean, 1, 1, 0, u64::MAX, 2)]
    fn test_decoded_repeated_bytes_fsl_overflow(
        #[case] leaf_type: DataType,
        #[case] dimension: i32,
        #[case] depth: usize,
        #[case] bytes: u64,
        #[case] max_items: u64,
        #[case] num_pages: u64,
        #[values(false, true)] has_dictionary: bool,
    ) {
        let mut data_type = leaf_type;
        for _ in 0..depth {
            data_type = DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", data_type, true)),
                dimension,
            );
        }
        let field = Arc::new(ArrowField::new("items", data_type, true));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        for _ in 0..num_pages {
            decoder
                .page_decoders
                .push_back(Box::new(RepeatedEstimatePage {
                    estimate: RepeatedSizeEstimate { bytes, max_items },
                    dictionary_len: has_dictionary.then_some(1),
                }));
        }
        assert_eq!(
            decoder.decoded_repeated_bytes(0).unwrap(),
            RepeatedSizeEstimate::default()
        );
        let err = decoder.decoded_repeated_bytes(2 * num_pages).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));
        assert!(err.to_string().contains("overflowed u64"));
    }

    #[rstest::rstest]
    #[case::zero(0)]
    #[case::negative(-1)]
    fn test_decoded_repeated_bytes_fsl_invalid_dimension(#[case] dimension: i32) {
        let field = Arc::new(ArrowField::new(
            "items",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Boolean, true)),
                dimension,
            ),
            true,
        ));
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        let err = decoder.decoded_repeated_bytes(1).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains(&format!("dimension must be positive, got {dimension}"))
        );
    }

    #[test]
    fn test_decoded_repeated_bytes_fsl_dictionary_pages() {
        let field = Arc::new(ArrowField::new(
            "items",
            DataType::FixedSizeList(Arc::new(ArrowField::new("item", DataType::Int32, false)), 3),
            false,
        ));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        for dictionary_len in [None, Some(1)] {
            decoder
                .page_decoders
                .push_back(Box::new(RepeatedEstimatePage {
                    estimate: RepeatedSizeEstimate {
                        bytes: 8,
                        max_items: 4,
                    },
                    dictionary_len,
                }));
        }
        // Dictionary cardinality does not change the enclosing list's item count.
        let first = decoder.decoded_repeated_bytes(2).unwrap();
        assert_eq!(
            first,
            RepeatedSizeEstimate {
                bytes: 56,
                max_items: 4
            }
        );
        assert_eq!(
            decoder.decoded_repeated_bytes(3).unwrap(),
            RepeatedSizeEstimate {
                bytes: 112,
                max_items: 8,
            }
        );
        assert_eq!(decoder.decoded_repeated_bytes(2).unwrap(), first);
    }

    #[rstest::rstest]
    #[case::utf8(DataType::Utf8)]
    #[case::binary(DataType::Binary)]
    #[case::large_utf8(DataType::LargeUtf8)]
    #[case::large_binary(DataType::LargeBinary)]
    #[case::utf8_view(DataType::Utf8View)]
    #[case::binary_view(DataType::BinaryView)]
    #[case::dictionary(DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Int32)))]
    #[case::list(DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))))]
    fn test_decoded_repeated_bytes_fsl_unsupported(
        #[case] leaf_type: DataType,
        #[values(1, 2)] depth: usize,
    ) {
        let mut data_type = leaf_type;
        for _ in 0..depth {
            data_type =
                DataType::FixedSizeList(Arc::new(ArrowField::new("item", data_type, true)), 3);
        }
        let field = Arc::new(ArrowField::new("items", data_type.clone(), true));
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        assert_eq!(
            decoder.decoded_repeated_bytes(0).unwrap(),
            RepeatedSizeEstimate::default()
        );
        let err = decoder.decoded_repeated_bytes(1).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));
        assert!(
            err.to_string()
                .contains("Repeated byte planning is unavailable")
        );
        assert!(err.to_string().contains(&format!("{data_type:?}")));
    }

    #[rstest::rstest]
    #[case::offset_count(DataType::Utf8, u64::MAX)]
    #[case::offset_bytes(DataType::Utf8, u64::MAX / 4)]
    #[case::large_offset_count(DataType::LargeBinary, u64::MAX)]
    #[case::large_offset_bytes(DataType::LargeBinary, u64::MAX / 8)]
    #[tokio::test]
    async fn test_decoded_bytes_all_null_offset_overflow(
        #[case] data_type: DataType,
        #[case] num_rows: u64,
    ) {
        let field = Arc::new(ArrowField::new("value", data_type, true));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        let io: Arc<dyn crate::EncodingsIo> = Arc::new(SimulatedScheduler::new(Bytes::new()));
        let page = SimpleAllNullScheduler::default()
            .schedule_ranges(&[0..num_rows], &io)
            .unwrap()
            .pop()
            .unwrap()
            .decoder_fut
            .await
            .unwrap();
        decoder.page_decoders.push_back(page);
        let err = decoder.decoded_bytes(num_rows).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));
        assert!(err.to_string().contains("All-null buffers overflowed u64"));
    }

    #[test]
    fn test_plan_decoded_bytes_i32() {
        use crate::decoder::CANDIDATE_BATCH_SIZES;

        let field = Arc::new(ArrowField::new("x", DataType::Int32, false));
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, false);

        let rows_remaining = 100u64;
        let bytes = decoder.plan_decoded_bytes(rows_remaining).unwrap();

        for (i, &candidate) in CANDIDATE_BATCH_SIZES.iter().enumerate() {
            let rows = (candidate as u64).min(rows_remaining);
            assert_eq!(bytes[i], rows * 4, "candidate batch size {candidate}");
        }
    }

    #[test]
    fn test_plan_decoded_bytes_i32_with_nulls() {
        use arrow_array::Int32Array;

        // Use N == CANDIDATE_BATCH_SIZES[5] == 1024.  At this size both the
        // values buffer (1024*4 = 4096 bytes) and the validity bitmap
        // (ceil(1024/8) = 128 bytes) are naturally aligned to Arrow's 64-byte
        // allocation boundary, so plan_decoded_bytes matches
        // get_buffer_memory_size exactly without needing alignment arithmetic.
        const N: i32 = 1024;
        let array = Int32Array::from_iter((0..N).map(|i| if i % 2 == 0 { Some(i) } else { None }));
        let expected = array.get_buffer_memory_size() as u64;

        let field = Arc::new(ArrowField::new("x", DataType::Int32, true));
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, false);

        let bytes = decoder.plan_decoded_bytes(N as u64).unwrap();
        // bytes[5] corresponds to CANDIDATE_BATCH_SIZES[5] == 1024 == N
        assert_eq!(
            bytes[5], expected,
            "plan_decoded_bytes({N}) = {} but get_buffer_memory_size = {expected}",
            bytes[5],
        );
    }

    #[test]
    fn test_plan_decoded_bytes_nullable_fsl_with_nullable_items() {
        // FixedSizeList<nullable i32, DIM> where the FSL itself is also nullable.
        // Arrow allocates three buffers:
        //   1. FSL null bitmap:       ceil(rows / 8)
        //   2. Child i32 null bitmap: ceil(rows * DIM / 8)
        //   3. Child i32 values:      rows * DIM * 4
        //
        // N=1024, DIM=4 keeps all three naturally 64-byte aligned so the
        // comparison against get_buffer_memory_size() is exact.
        use arrow_array::{FixedSizeListArray, Int32Array};
        use arrow_buffer::NullBuffer;

        const N: usize = 1024;
        const DIM: i32 = 4;

        let child_values = Int32Array::from_iter(
            (0..(N as i32 * DIM)).map(|i| if i % 2 == 0 { Some(i) } else { None }),
        );
        let item_field = Arc::new(ArrowField::new("item", DataType::Int32, true));
        let fsl_nulls = NullBuffer::from((0..N).map(|i| i % 3 != 0).collect::<Vec<_>>());
        let fsl_array = FixedSizeListArray::new(
            item_field.clone(),
            DIM,
            Arc::new(child_values),
            Some(fsl_nulls),
        );
        let expected = fsl_array.get_buffer_memory_size() as u64;

        let fsl_type = DataType::FixedSizeList(item_field, DIM);
        let field = Arc::new(ArrowField::new("v", fsl_type, true));
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, false);

        let bytes = decoder.plan_decoded_bytes(N as u64).unwrap();
        // bytes[5] corresponds to CANDIDATE_BATCH_SIZES[5] == 1024 == N
        assert_eq!(
            bytes[5], expected,
            "plan_decoded_bytes({N}) = {} but get_buffer_memory_size = {expected}",
            bytes[5],
        );
    }

    #[test]
    fn test_plan_decoded_bytes_fixed_size_list_of_f32() {
        use crate::decoder::CANDIDATE_BATCH_SIZES;

        const DIMENSION: i32 = 8;
        // Items are non-nullable, which is the typical case for vector embeddings.
        let item_field = Arc::new(ArrowField::new("item", DataType::Float32, false));
        let fsl_type = DataType::FixedSizeList(item_field, DIMENSION);
        let field = Arc::new(ArrowField::new("vector", fsl_type, true));
        let decoder = StructuralPrimitiveFieldDecoder::new(&field, false);

        let rows_remaining = 100u64;
        let bytes = decoder.plan_decoded_bytes(rows_remaining).unwrap();

        // An all-null list also materializes child validity despite the
        // non-nullable item field, so reserve that bitmap as well.
        let bytes_per_row = DIMENSION as u64 * 4;
        for (i, &candidate) in CANDIDATE_BATCH_SIZES.iter().enumerate() {
            let rows = (candidate as u64).min(rows_remaining);
            assert_eq!(
                bytes[i],
                rows * bytes_per_row + rows.div_ceil(8) + (rows * DIMENSION as u64).div_ceil(8),
                "candidate batch size {candidate}"
            );
        }
    }

    /// Prove that an N-page cache miss issues one `submit_request` carrying every
    /// page's metadata range, rather than one submission per page. The production
    /// I/O scheduler can then coalesce adjacent ranges within that batch.
    #[tokio::test]
    async fn test_initialize_coalesces_missed_page_metadata() {
        use std::ops::Range;

        use futures::FutureExt;
        use futures::future::BoxFuture;

        use super::{
            CachedPage, CachedPageData, Error, PageDataCacheKey, PageInfoAndScheduler,
            PageInitialization, StructuralPrimitiveFieldScheduler,
        };
        use crate::decoder::{FilterExpression, SchedulerContext, StructuralFieldScheduler};
        use crate::encodings::logical::primitive::{
            PageCacheView, PageInitializationBuffers, PageLoadTask,
        };

        // Give each fake page one fixed-size metadata buffer. The ranges are far
        // apart because this test observes batching, not the I/O layer's distance-
        // based range coalescing.
        #[derive(Debug)]
        struct FakePageScheduler {
            meta_range: Range<u64>,
        }
        impl StructuralPageScheduler for FakePageScheduler {
            fn init_layout(&self) -> crate::Result<PageInitialization> {
                Ok(PageInitialization::new([Some(self.meta_range.clone())]))
            }
            fn init_from_buffers<'a>(
                &'a mut self,
                buffers: PageInitializationBuffers,
                _io: &Arc<dyn EncodingsIo>,
            ) -> BoxFuture<'a, crate::Result<Arc<dyn CachedPageData>>> {
                let [buffer] = buffers.try_into_array("fake").unwrap();
                let buffer = buffer.unwrap();
                assert_eq!(
                    &buffer[..8],
                    &self.meta_range.start.to_le_bytes(),
                    "each page gets the buffer for its own range"
                );
                std::future::ready(Ok(Arc::new(CacheMarker(42)) as Arc<dyn CachedPageData>)).boxed()
            }
            fn try_load(&mut self, data: &Arc<dyn CachedPageData>) -> crate::Result<()> {
                data.clone()
                    .as_arc_any()
                    .downcast::<CacheMarker>()
                    .map(|_| ())
                    .map_err(|_| {
                        Error::invalid_input_source(
                            "Fake page cache data has an unexpected type".into(),
                        )
                    })
            }
            fn schedule_ranges(
                &self,
                _ranges: &[Range<u64>],
                _io: &Arc<dyn EncodingsIo>,
            ) -> crate::Result<Vec<PageLoadTask>> {
                unreachable!("initialize never schedules data reads");
            }
        }

        const NUM_PAGES: u64 = 64;
        const META_LEN: u64 = 64;
        const STRIDE: u64 = 1024 * 1024;
        let page_schedulers = (0..NUM_PAGES)
            .map(|i| PageInfoAndScheduler {
                page_index: i as usize,
                row_range: (i * 100)..((i + 1) * 100),
                scheduler: Box::new(FakePageScheduler {
                    meta_range: (i * STRIDE)..(i * STRIDE + META_LEN),
                }),
            })
            .collect();
        let mut scheduler = StructuralPrimitiveFieldScheduler::from_page_schedulers(
            page_schedulers,
            0,
            Arc::from("test"),
        );

        let io = Arc::new(RecordingScheduler::default());
        // A no-op cache always misses, so every page is a miss.
        let cache = Arc::new(lance_core::cache::LanceCache::no_cache());
        let context = SchedulerContext::new(io.clone(), cache.clone());

        // `None` requests every page; against an always-miss cache that's an
        // N-page miss.
        let filter = FilterExpression::no_filter();
        scheduler.initialize(None, &filter, &context).await.unwrap();

        {
            let requests = io.requests.lock().unwrap();
            assert_eq!(
                requests.len(),
                1,
                "an N-page miss must issue exactly one request, not one per page"
            );
            assert_eq!(
                requests[0].len() as u64,
                NUM_PAGES,
                "the single request must carry every missed page's metadata range"
            );
        }

        io.requests.lock().unwrap().clear();
        let cache_misses_before = cache.stats().await.misses;
        let requested_ranges = Arc::<[Range<u64>]>::from([150..151, 6_350..6_351]);
        scheduler
            .initialize(Some(&requested_ranges), &filter, &context)
            .await
            .unwrap();
        assert_eq!(
            cache.stats().await.misses - cache_misses_before,
            2,
            "range-scoped initialization must only look up touched pages"
        );

        {
            let requests = io.requests.lock().unwrap();
            assert_eq!(requests.len(), 1);
            assert_eq!(
                requests[0],
                vec![
                    STRIDE..(STRIDE + META_LEN),
                    63 * STRIDE..(63 * STRIDE + META_LEN),
                ],
                "range-scoped initialization must omit untouched pages"
            );
        }

        io.requests.lock().unwrap().clear();
        let cache = Arc::new(lance_core::cache::LanceCache::with_capacity(4 * 1024));
        let cache_key = PageDataCacheKey {
            column_index: 9,
            page_index: 0,
            view: PageCacheView::Native,
            target_data_type_tag: Arc::from("test"),
        };
        cache
            .insert_with_key(
                &cache_key,
                Arc::new(CachedPage {
                    data: Arc::new(super::NoCachedPageData),
                }),
            )
            .await;
        let mut recovering_scheduler = StructuralPrimitiveFieldScheduler::from_page_schedulers(
            vec![PageInfoAndScheduler {
                page_index: 0,
                row_range: 0..100,
                scheduler: Box::new(FakePageScheduler {
                    meta_range: 0..META_LEN,
                }),
            }],
            9,
            Arc::from("test"),
        );
        let recovering_context = SchedulerContext::new(io.clone(), cache.clone());
        recovering_scheduler
            .initialize(None, &filter, &recovering_context)
            .await
            .unwrap();
        assert_eq!(io.requests.lock().unwrap().as_slice(), &[vec![0..META_LEN]]);

        io.requests.lock().unwrap().clear();
        let mut warm_scheduler = StructuralPrimitiveFieldScheduler::from_page_schedulers(
            vec![PageInfoAndScheduler {
                page_index: 0,
                row_range: 0..100,
                scheduler: Box::new(FakePageScheduler {
                    meta_range: 0..META_LEN,
                }),
            }],
            9,
            Arc::from("test"),
        );
        warm_scheduler
            .initialize(None, &filter, &recovering_context)
            .await
            .unwrap();
        assert!(
            io.requests.lock().unwrap().is_empty(),
            "the rebuilt cache entry must be reusable"
        );

        let mut out_of_order_scheduler = StructuralPrimitiveFieldScheduler::from_page_schedulers(
            vec![
                PageInfoAndScheduler {
                    page_index: 0,
                    row_range: 0..100,
                    scheduler: Box::new(FakePageScheduler {
                        meta_range: STRIDE..(STRIDE + META_LEN),
                    }),
                },
                PageInfoAndScheduler {
                    page_index: 1,
                    row_range: 100..200,
                    scheduler: Box::new(FakePageScheduler {
                        meta_range: 0..META_LEN,
                    }),
                },
            ],
            0,
            Arc::from("test"),
        );
        out_of_order_scheduler
            .initialize(None, &filter, &context)
            .await
            .unwrap();
        assert_eq!(
            io.requests.lock().unwrap().as_slice(),
            &[vec![0..META_LEN, STRIDE..(STRIDE + META_LEN)]],
            "metadata reads must be sorted without changing page buffer assignment"
        );
    }

    #[tokio::test]
    async fn page_cache_key_distinguishes_page_view_and_target_type() {
        let cache = lance_core::cache::LanceCache::with_capacity(4 * 1024);
        let cases = [
            (
                PageDataCacheKey {
                    column_index: 7,
                    page_index: 0,
                    view: PageCacheView::Native,
                    target_data_type_tag: Arc::from("Boolean"),
                },
                10,
            ),
            (
                PageDataCacheKey {
                    column_index: 7,
                    page_index: 1,
                    view: PageCacheView::Native,
                    target_data_type_tag: Arc::from("Boolean"),
                },
                11,
            ),
            (
                PageDataCacheKey {
                    column_index: 7,
                    page_index: 0,
                    view: PageCacheView::Native,
                    target_data_type_tag: Arc::from("UInt8"),
                },
                12,
            ),
            (
                PageDataCacheKey {
                    column_index: 7,
                    page_index: 0,
                    view: PageCacheView::BlobDescriptor,
                    target_data_type_tag: Arc::from("Struct"),
                },
                20,
            ),
            (
                PageDataCacheKey {
                    column_index: 7,
                    page_index: 0,
                    view: PageCacheView::BlobPayload,
                    target_data_type_tag: Arc::from("LargeBinary"),
                },
                21,
            ),
        ];

        for (key, marker) in &cases {
            cache
                .insert_with_key(
                    key,
                    Arc::new(CachedPage {
                        data: Arc::new(CacheMarker(*marker)),
                    }),
                )
                .await;
        }

        assert_eq!(cache.size().await, cases.len());
        for (key, expected) in &cases {
            let cached = cache.get_with_key(key).await.unwrap();
            let marker = cached
                .data
                .clone()
                .as_arc_any()
                .downcast::<CacheMarker>()
                .unwrap();
            assert_eq!(marker.0, *expected);
        }
    }

    #[tokio::test]
    async fn no_op_pages_do_not_create_cache_entries() {
        let mut scheduler = StructuralPrimitiveFieldScheduler::from_page_schedulers(
            vec![PageInfoAndScheduler {
                page_index: 0,
                row_range: 0..10,
                scheduler: Box::new(SimpleAllNullScheduler::default()),
            }],
            3,
            Arc::from("test"),
        );
        let io: Arc<dyn crate::EncodingsIo> =
            Arc::new(SimulatedScheduler::new(bytes::Bytes::new()));
        let cache = Arc::new(lance_core::cache::LanceCache::with_capacity(4 * 1024));
        let context = SchedulerContext::new(io, cache.clone());

        scheduler
            .initialize(None, &FilterExpression::no_filter(), &context)
            .await
            .unwrap();

        assert_eq!(cache.size().await, 0);
    }

    /// Older writers stored lists of blobs without their repetition levels. Such a
    /// page must be an error, both as binary data and as blob descriptions.
    #[rstest::rstest]
    #[case::list(&[metadata::RepDefLayer::RepdefNullableItem, metadata::RepDefLayer::RepdefAllValidList], true)]
    #[case::nullable_list(&[metadata::RepDefLayer::RepdefAllValidItem, metadata::RepDefLayer::RepdefNullableList], true)]
    #[case::emptyable_list(&[metadata::RepDefLayer::RepdefNullableItem, metadata::RepDefLayer::RepdefEmptyableList], true)]
    #[case::null_and_empty_list(&[metadata::RepDefLayer::RepdefNullableItem, metadata::RepDefLayer::RepdefNullAndEmptyList], true)]
    #[case::struct_field(&[metadata::RepDefLayer::RepdefNullableItem, metadata::RepDefLayer::RepdefNullableItem], false)]
    #[case::top_level(&[metadata::RepDefLayer::RepdefNullableItem], false)]
    fn blob_page_inside_a_list_is_refused(
        #[case] layers: &[metadata::RepDefLayer],
        #[case] refused: bool,
        #[values(DataType::LargeBinary, lance_core::datatypes::BLOB_DESC_TYPE.clone())]
        read_as: DataType,
    ) {
        use crate::compression::DefaultDecompressionStrategy;
        use crate::decoder::{ColumnInfo, PageEncoding, PageInfo};
        use crate::format::pb;
        use lance_core::datatypes::Field;

        let inner_layout = metadata::PageLayout {
            layout: Some(metadata::page_layout::Layout::ConstantLayout(
                metadata::ConstantLayout {
                    layers: vec![metadata::RepDefLayer::RepdefNullableItem as i32],
                    ..Default::default()
                },
            )),
        };
        let page = PageInfo {
            num_rows: 3,
            priority: 0,
            encoding: PageEncoding::from(metadata::PageLayout {
                layout: Some(metadata::page_layout::Layout::BlobLayout(Box::new(
                    metadata::BlobLayout {
                        inner_layout: Some(Box::new(inner_layout)),
                        layers: layers.iter().map(|layer| *layer as i32).collect(),
                    },
                ))),
            }),
            buffer_offsets_and_sizes: Arc::new([]),
        };
        let column_info = ColumnInfo::new(
            0,
            Arc::from([page]),
            Vec::new(),
            pb::ColumnEncoding::default(),
        );
        let field = Field::try_from(&ArrowField::new("item", read_as, true)).unwrap();
        #[allow(deprecated)]
        let scheduler = StructuralPrimitiveFieldScheduler::try_new(
            &column_info,
            &DefaultDecompressionStrategy {},
            false,
            &field,
        );
        match scheduler {
            Err(error) => {
                assert!(refused, "{error}");
                assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
                assert!(
                    error.to_string().contains("which row each blob belongs to"),
                    "{error}"
                );
            }
            Ok(_) => assert!(!refused, "a blob page inside a list was accepted"),
        }
    }

    #[tokio::test]
    async fn initialize_builds_only_requested_page_schedulers() {
        use crate::compression::DefaultDecompressionStrategy;
        use crate::decoder::{
            ColumnInfo, FilterExpression, PageEncoding, PageInfo, SchedulerContext,
            StructuralFieldScheduler,
        };
        use crate::format::pb;
        use lance_core::datatypes::Field;

        const NUM_PAGES: u64 = 64;
        const ROWS_PER_PAGE: u64 = 100;
        // All-null constant pages need no initialization I/O, so this test
        // observes construction alone.
        let page_infos = (0..NUM_PAGES)
            .map(|page_index| PageInfo {
                num_rows: ROWS_PER_PAGE,
                priority: page_index * ROWS_PER_PAGE,
                encoding: PageEncoding::from(metadata::PageLayout {
                    layout: Some(metadata::page_layout::Layout::ConstantLayout(
                        metadata::ConstantLayout {
                            layers: vec![metadata::RepDefLayer::RepdefNullableItem as i32],
                            ..Default::default()
                        },
                    )),
                }),
                buffer_offsets_and_sizes: Arc::new([]),
            })
            .collect::<Vec<_>>();
        let column_info = Arc::new(ColumnInfo::new(
            3,
            Arc::from(page_infos),
            Vec::new(),
            pb::ColumnEncoding::default(),
        ));
        let field = Field::try_from(&ArrowField::new("x", DataType::Int32, true)).unwrap();
        #[allow(deprecated)]
        let eager = StructuralPrimitiveFieldScheduler::try_new(
            &column_info,
            &DefaultDecompressionStrategy {},
            false,
            &field,
        )
        .unwrap();
        assert_eq!(eager.page_schedulers.len(), NUM_PAGES as usize);
        assert!(eager.page_source.is_none());

        let mut scheduler = StructuralPrimitiveFieldScheduler::try_new_lazy(
            column_info,
            Arc::new(DefaultDecompressionStrategy {}),
            false,
            &field,
        )
        .unwrap();
        assert!(
            scheduler.page_schedulers.is_empty(),
            "construction must not build page schedulers"
        );
        assert_eq!(scheduler.page_row_ends.len(), NUM_PAGES as usize);

        let io: Arc<dyn EncodingsIo> = Arc::new(SimulatedScheduler::new(bytes::Bytes::new()));
        let cache = Arc::new(lance_core::cache::LanceCache::no_cache());
        let mut context = SchedulerContext::new(io, cache);
        let filter = FilterExpression::no_filter();

        let requested_ranges = [150..151, 6_350..6_351];
        scheduler
            .initialize(Some(&requested_ranges), &filter, &context)
            .await
            .unwrap();
        let built_pages = |scheduler: &StructuralPrimitiveFieldScheduler| {
            scheduler
                .page_schedulers
                .iter()
                .map(|page| page.page_index)
                .collect::<Vec<_>>()
        };
        assert_eq!(built_pages(&scheduler), [1, 63]);
        assert_eq!(scheduler.page_schedulers[1].row_range, 6_300..6_400);
        assert!(scheduler.page_source.is_some());

        {
            let mut job = scheduler
                .schedule_ranges(&requested_ranges, &filter)
                .unwrap();
            // Both pages fit one read batch, so one call schedules them together.
            assert_eq!(job.schedule_next(&mut context).unwrap().len(), 2);
            assert!(job.schedule_next(&mut context).unwrap().is_empty());

            // Rows outside the initialized ranges must fail cleanly, not panic
            // on an uninitialized page.
            let mut job = scheduler.schedule_ranges(&[0..1], &filter).unwrap();
            let error = job.schedule_next(&mut context).unwrap_err();
            assert!(matches!(error, lance_core::Error::Internal { .. }));
            assert!(error.to_string().contains("not initialized"));
        }

        // Widening the request builds only the new pages and keeps page order.
        scheduler
            .initialize(Some(&[0..250]), &filter, &context)
            .await
            .unwrap();
        assert_eq!(built_pages(&scheduler), [0, 1, 2, 63]);

        // The eager path builds every page and releases the page source.
        scheduler.initialize(None, &filter, &context).await.unwrap();
        assert_eq!(scheduler.page_schedulers.len(), NUM_PAGES as usize);
        assert!(scheduler.page_source.is_none());
        let mut job = scheduler.schedule_ranges(&[0..1], &filter).unwrap();
        assert_eq!(job.schedule_next(&mut context).unwrap().len(), 1);
    }

    /// Records every `submit_request` (ranges and priority) and answers each
    /// range with a zero buffer that starts with the range's offset, so a test
    /// can count requests and check that every reader got its own ranges back.
    #[derive(Debug, Default)]
    struct RecordingScheduler {
        requests: std::sync::Mutex<Vec<Vec<Range<u64>>>>,
        priorities: std::sync::Mutex<Vec<u64>>,
    }

    impl crate::EncodingsIo for RecordingScheduler {
        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            priority: u64,
        ) -> futures::future::BoxFuture<'static, crate::Result<Vec<Bytes>>> {
            use futures::FutureExt;

            let buffers = ranges
                .iter()
                .map(|range| {
                    let mut buffer = vec![0u8; (range.end - range.start) as usize];
                    let marker = range.start.to_le_bytes();
                    let marker_len = marker.len().min(buffer.len());
                    buffer[..marker_len].copy_from_slice(&marker[..marker_len]);
                    Bytes::from(buffer)
                })
                .collect();
            self.requests.lock().unwrap().push(ranges);
            self.priorities.lock().unwrap().push(priority);
            std::future::ready(Ok(buffers)).boxed()
        }
    }

    #[tokio::test]
    async fn page_read_batch_submits_pending_reads_as_one_request() {
        let io = Arc::new(RecordingScheduler::default());
        let batch = RequestBatch::new(io.clone());
        let first = batch.submit_request(vec![100..108, 300..308], 7);
        let second = batch.submit_request(vec![200..208], 3);
        assert_eq!(batch.pending_bytes(), 24);
        assert!(
            io.requests.lock().unwrap().is_empty(),
            "nothing is read before the flush"
        );

        batch.flush();
        {
            let requests = io.requests.lock().unwrap();
            assert_eq!(requests.len(), 1, "the batch is one request");
            assert_eq!(
                requests[0],
                vec![100..108, 200..208, 300..308],
                "the batch is sorted by file offset"
            );
        }
        assert_eq!(
            io.priorities.lock().unwrap()[0],
            3,
            "the batch takes the lowest priority"
        );
        let first = first.await.unwrap();
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].as_ref(), &100_u64.to_le_bytes());
        assert_eq!(first[1].as_ref(), &300_u64.to_le_bytes());
        let second = second.await.unwrap();
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].as_ref(), &200_u64.to_le_bytes());

        // A read submitted after the flush is batched until it is awaited.
        let late = batch.submit_request(vec![400..408], 9).await.unwrap();
        assert_eq!(late[0].as_ref(), &400_u64.to_le_bytes());
        assert_eq!(io.requests.lock().unwrap().len(), 2);

        // Queued reads that would exceed the budget are submitted first, so
        // no batch grows past it.
        let io = Arc::new(RecordingScheduler::default());
        let batch = RequestBatch::new(io.clone());
        let budget = crate::decoder::IO_REQUEST_BATCH_BYTES;
        let first = batch.submit_request(vec![0..budget], 1);
        assert!(io.requests.lock().unwrap().is_empty());
        let second = batch.submit_request(vec![budget..(budget + 8)], 2);
        assert_eq!(
            io.requests.lock().unwrap().as_slice(),
            &[vec![0..budget]],
            "the full batch is submitted before the read that would overflow it"
        );
        batch.flush();
        assert_eq!(io.requests.lock().unwrap().len(), 2);
        assert_eq!(first.await.unwrap()[0].len(), budget as usize);
        assert_eq!(second.await.unwrap()[0].as_ref(), &budget.to_le_bytes());
    }

    #[tokio::test]
    async fn request_batch_sorts_a_lone_unsorted_read() {
        let io = Arc::new(RecordingScheduler::default());
        let batch = RequestBatch::new(io.clone());
        let read = batch.submit_request(vec![300..308, 100..108, 200..208], 1);
        batch.flush();
        assert_eq!(
            io.requests.lock().unwrap().as_slice(),
            &[vec![100..108, 200..208, 300..308]],
            "the I/O layer only accepts ranges sorted by offset"
        );
        let starts = read
            .await
            .unwrap()
            .iter()
            .map(|bytes| u64::from_le_bytes(bytes[..8].try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(starts, [300, 100, 200], "results come back in caller order");
    }

    /// Fails every request with the error its function builds.
    #[derive(Debug)]
    struct FailingScheduler(fn() -> lance_core::Error);

    impl crate::EncodingsIo for FailingScheduler {
        fn submit_request(
            &self,
            _ranges: Vec<Range<u64>>,
            _priority: u64,
        ) -> futures::future::BoxFuture<'static, crate::Result<Vec<Bytes>>> {
            futures::FutureExt::boxed(std::future::ready(Err((self.0)())))
        }
    }

    #[derive(Debug)]
    struct Cause;

    impl std::fmt::Display for Cause {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "typed cause")
        }
    }

    impl std::error::Error for Cause {}

    fn chain_has_cause(error: &lance_core::Error) -> bool {
        let mut next: Option<&(dyn std::error::Error + 'static)> = Some(error);
        while let Some(error) = next {
            if error.is::<Cause>() {
                return true;
            }
            next = error.source();
        }
        false
    }

    #[rstest::rstest]
    #[case::io_source(
        || lance_core::Error::io_source(Box::new(Cause)),
        chain_has_cause
    )]
    #[case::invalid_input(
        || lance_core::Error::invalid_input_source(Box::new(Cause)),
        chain_has_cause
    )]
    #[case::corrupt_file(
        || lance_core::Error::corrupt_file_named("data.lance", "bad page"),
        |e: &lance_core::Error| matches!(e.find_root(), lance_core::Error::CorruptFile { path, .. } if path.as_ref() == "data.lance")
    )]
    #[case::internal(|| lance_core::Error::internal("bug"), |_: &lance_core::Error| true)]
    #[case::timeout(|| lance_core::Error::timeout("slow"), |_: &lance_core::Error| true)]
    #[case::not_found(|| lance_core::Error::not_found("data.lance"), |e: &lance_core::Error| e.is_not_found())]
    #[case::wrapped_not_found(
        || lance_core::Error::wrapped(Box::new(lance_core::Error::not_found("data.lance"))),
        |e: &lance_core::Error| e.is_not_found()
    )]
    #[case::commit_status_unknown(
        || lance_core::Error::commit_status_unknown_source(7, Box::new(Cause)),
        |e: &lance_core::Error| e.is_commit_status_unknown() && chain_has_cause(e)
    )]
    #[case::external(
        || lance_core::Error::external(Box::new(Cause)),
        |e: &lance_core::Error| e.external_source().is_some_and(|source| source.is::<Cause>())
    )]
    #[case::fenced(
        || lance_core::Error::fenced_by_peer("epoch 7"),
        |e: &lance_core::Error| e.fence_reason() == Some(lance_core::error::FenceReason::PeerClaimedEpoch)
    )]
    #[case::backpressure(|| lance_core::Error::backpressure("full"), |e: &lance_core::Error| e.is_backpressure())]
    #[tokio::test]
    async fn request_batch_shares_the_original_error(
        #[case] failure: fn() -> lance_core::Error,
        #[case] check: fn(&lance_core::Error) -> bool,
    ) {
        let expected = failure();
        assert!(check(&expected), "{expected:?}");
        let batch = RequestBatch::new(Arc::new(FailingScheduler(failure)));
        let first = batch.submit_request(vec![0..8], 0);
        let second = batch.submit_request(vec![8..16], 0);
        batch.flush();
        for error in [first.await.unwrap_err(), second.await.unwrap_err()] {
            // The batch hands out `Error::Shared` while other readers still hold
            // the error, so compare the variant it wraps.
            assert_eq!(
                std::mem::discriminant(error.find_root()),
                std::mem::discriminant(&expected),
                "{error:?}"
            );
            assert_eq!(error.to_string(), expected.to_string());
            assert!(check(&error), "{error:?}");
        }
    }

    #[tokio::test]
    async fn request_batch_flush_keeps_collecting_and_awaiting_flushes() {
        let io = Arc::new(RecordingScheduler::default());
        let batch = RequestBatch::new(io.clone());
        let first = batch.submit_request(vec![100..108], 1);
        let second = batch.submit_request(vec![300..308], 2);
        batch.flush();
        assert_eq!(
            io.requests.lock().unwrap().as_slice(),
            &[vec![100..108, 300..308]],
            "a flush submits the collected reads as one request"
        );
        // The batch keeps collecting after a flush.
        let third = batch.submit_request(vec![500..508], 3);
        let fourth = batch.submit_request(vec![700..708], 4);
        assert_eq!(batch.pending_bytes(), 16);
        assert_eq!(io.requests.lock().unwrap().len(), 1);
        // Awaiting a read submits whatever is queued, so a read queued outside
        // a scheduling step (indirect I/O) is never stuck behind a missing flush.
        assert_eq!(third.await.unwrap()[0].as_ref(), &500_u64.to_le_bytes());
        assert_eq!(
            io.requests.lock().unwrap().as_slice(),
            &[vec![100..108, 300..308], vec![500..508, 700..708]]
        );
        assert_eq!(fourth.await.unwrap()[0].as_ref(), &700_u64.to_le_bytes());
        assert_eq!(first.await.unwrap()[0].as_ref(), &100_u64.to_le_bytes());
        assert_eq!(second.await.unwrap()[0].as_ref(), &300_u64.to_le_bytes());
        assert_eq!(io.requests.lock().unwrap().len(), 2);

        // Futures that submit when first polled and are polled in the same
        // pass (struct children initializing, list columns fetching items)
        // end up in one request: the flush waits for one yield.
        let (fifth, sixth) = futures::join!(
            async { batch.submit_request(vec![900..908], 5).await.unwrap() },
            async { batch.submit_request(vec![1100..1108], 6).await.unwrap() },
        );
        assert_eq!(fifth[0].as_ref(), &900_u64.to_le_bytes());
        assert_eq!(sixth[0].as_ref(), &1100_u64.to_le_bytes());
        assert_eq!(
            io.requests.lock().unwrap().last().unwrap(),
            &vec![900..908, 1100..1108],
            "reads submitted by sibling futures share one request"
        );
        assert_eq!(io.requests.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn schedule_next_batches_page_reads_up_to_the_budget() {
        use super::{
            CachedPageData, IO_REQUEST_BATCH_BYTES, PageInfoAndScheduler, PageInitialization,
            StructuralPageScheduler, StructuralPrimitiveFieldScheduler,
        };
        use crate::decoder::{FilterExpression, SchedulerContext, StructuralFieldScheduler};
        use crate::encodings::logical::primitive::{PageInitializationBuffers, PageLoadTask};

        /// A page that reads `data_ranges`, one shard (and one load task) per
        /// range. The bytes it gets back are covered by the batch test, so its
        /// load futures just fail and the test never has to build a decoder.
        #[derive(Debug)]
        struct FakeDataPage {
            data_ranges: Vec<Range<u64>>,
        }

        impl StructuralPageScheduler for FakeDataPage {
            fn needs_initialization(&self) -> bool {
                false
            }

            fn init_layout(&self) -> crate::Result<PageInitialization> {
                unreachable!("fake data pages need no initialization")
            }

            fn init_from_buffers<'a>(
                &'a mut self,
                _buffers: PageInitializationBuffers,
                _io: &Arc<dyn EncodingsIo>,
            ) -> futures::future::BoxFuture<'a, crate::Result<Arc<dyn CachedPageData>>>
            {
                unreachable!("fake data pages need no initialization")
            }

            fn try_load(&mut self, _data: &Arc<dyn CachedPageData>) -> crate::Result<()> {
                Ok(())
            }

            fn schedule_ranges(
                &self,
                ranges: &[Range<u64>],
                io: &Arc<dyn EncodingsIo>,
            ) -> crate::Result<Vec<PageLoadTask>> {
                use futures::FutureExt;

                let num_rows = ranges.iter().map(|r| r.end - r.start).sum();
                Ok(self
                    .data_ranges
                    .iter()
                    .enumerate()
                    .map(|(shard, range)| {
                        let read = io.submit_request(vec![range.clone()], range.start);
                        PageLoadTask {
                            decoder_fut: read
                                .map(|_| Err(lance_core::Error::internal("fake page")))
                                .boxed(),
                            // The page's rows are reported once, on the first shard.
                            num_rows: if shard == 0 { num_rows } else { 0 },
                        }
                    })
                    .collect())
            }
        }

        fn scheduler_with_pages(
            page_bytes: u64,
            num_pages: u64,
        ) -> StructuralPrimitiveFieldScheduler {
            // Leave a gap between pages so the test can tell batching from
            // the I/O layer's coalescing of adjacent ranges.
            let stride = page_bytes * 2;
            let pages = (0..num_pages)
                .map(|page| PageInfoAndScheduler {
                    page_index: page as usize,
                    row_range: (page * 10)..((page + 1) * 10),
                    scheduler: Box::new(FakeDataPage {
                        data_ranges: vec![(page * stride)..(page * stride + page_bytes)],
                    }),
                })
                .collect();
            StructuralPrimitiveFieldScheduler::from_page_schedulers(pages, 0, Arc::from("test"))
        }

        let filter = FilterExpression::no_filter();
        let cache = Arc::new(lance_core::cache::LanceCache::no_cache());

        // Small pages: every page of the request is read in one batch.
        let io = Arc::new(RecordingScheduler::default());
        let scheduler = scheduler_with_pages(64, 6);
        let mut context = SchedulerContext::new(io.clone(), cache.clone());
        let mut job = scheduler.schedule_ranges(&[5..45], &filter).unwrap();
        let scan_lines = job.schedule_next(&mut context).unwrap();
        context.flush_io();
        assert_eq!(scan_lines.len(), 5, "one scan line per touched page");
        assert_eq!(
            scan_lines
                .iter()
                .map(|line| line.rows_scheduled)
                .sum::<u64>(),
            40
        );
        assert!(job.schedule_next(&mut context).unwrap().is_empty());
        {
            let requests = io.requests.lock().unwrap();
            assert_eq!(requests.len(), 1, "five pages cost one request");
            assert_eq!(
                requests[0],
                vec![0..64, 128..192, 256..320, 384..448, 512..576],
                "the untouched last page is not read"
            );
        }
        assert_eq!(
            io.priorities.lock().unwrap()[0],
            0,
            "the batch carries the first page's priority"
        );

        // Pages as large as the batch budget are read one request at a time.
        let io = Arc::new(RecordingScheduler::default());
        let scheduler = scheduler_with_pages(IO_REQUEST_BATCH_BYTES, 2);
        let mut context = SchedulerContext::new(io.clone(), cache);
        let mut job = scheduler.schedule_ranges(&[0..20], &filter).unwrap();
        let first = job.schedule_next(&mut context).unwrap();
        context.flush_io();
        assert_eq!(first.len(), 1);
        assert_eq!(io.requests.lock().unwrap().len(), 1);
        let second = job.schedule_next(&mut context).unwrap();
        context.flush_io();
        assert_eq!(second.len(), 1);
        assert_eq!(io.requests.lock().unwrap().len(), 2);
        assert!(job.schedule_next(&mut context).unwrap().is_empty());

        // A page that shards its own reads (like a blob page) keeps every
        // shard in a bounded read instead of one request for the whole page.
        let io = Arc::new(RecordingScheduler::default());
        let shard = IO_REQUEST_BATCH_BYTES;
        let scheduler = StructuralPrimitiveFieldScheduler::from_page_schedulers(
            vec![PageInfoAndScheduler {
                page_index: 0,
                row_range: 0..10,
                scheduler: Box::new(FakeDataPage {
                    data_ranges: vec![0..shard, (2 * shard)..(3 * shard)],
                }),
            }],
            0,
            Arc::from("test"),
        );
        let mut context = SchedulerContext::new(
            io.clone(),
            Arc::new(lance_core::cache::LanceCache::no_cache()),
        );
        let mut job = scheduler.schedule_ranges(&[0..10], &filter).unwrap();
        let scan_lines = job.schedule_next(&mut context).unwrap();
        context.flush_io();
        assert_eq!(scan_lines.len(), 2, "one scan line per shard");
        assert_eq!(
            io.requests.lock().unwrap().as_slice(),
            &[vec![0..shard], vec![(2 * shard)..(3 * shard)]],
            "each shard stays its own bounded request"
        );
        assert!(job.schedule_next(&mut context).unwrap().is_empty());
    }

    #[test]
    fn page_range_mapping_validates_and_splits_ranges() {
        // Exclusive end rows of three ten-row pages.
        let pages = [10_u64, 20, 30];

        let mappings = StructuralSelection::try_new(&[8..22])
            .unwrap()
            .pages(&pages);
        assert_eq!(mappings.len(), 3);
        assert_eq!(mappings[0].page_idx, 0);
        assert_eq!(mappings[0].ranges_in_page, [8..10]);
        assert_eq!(mappings[1].page_idx, 1);
        assert_eq!(mappings[1].ranges_in_page, [0..10]);
        assert_eq!(mappings[2].page_idx, 2);
        assert_eq!(mappings[2].ranges_in_page, [0..2]);

        // An empty page inside a spanning range and empty selections must
        // neither pin pages nor create zero-length decoder tasks.
        let with_empty = [0, 10, 10, 20, 30];
        let spans = [0..0, 8..12, 15..15, 20..20];
        assert_eq!(pages_overlapping_ranges(&with_empty, &spans), [1, 3]);
        let split = StructuralSelection::try_new(&spans)
            .unwrap()
            .pages(&with_empty);
        assert_eq!(split.len(), 2);
        assert_eq!(split[0].ranges_in_page, [8..10]);
        assert_eq!(split[1].ranges_in_page, [0..2]);

        let ranges = [1..2, 3..4, 5..6, 28..29];
        let mut selection = StructuralSelection::try_new(&ranges).unwrap();
        let sparse_mappings = selection.pages(&pages);
        assert!(Arc::ptr_eq(
            &sparse_mappings,
            &selection.pages(&[10, 20, 30])
        ));
        let other = selection.pages(&[4, 30]);
        assert_eq!(other[1].ranges_in_page, [1..2, 24..25]);
        assert_eq!(sparse_mappings.len(), 2);
        assert_eq!(sparse_mappings[0].page_idx, 0);
        assert_eq!(sparse_mappings[0].ranges_in_page, [1..2, 3..4, 5..6]);
        assert_eq!(sparse_mappings[1].page_idx, 2);
        assert_eq!(sparse_mappings[1].ranges_in_page, [8..9]);
        assert_eq!(
            pages_overlapping_ranges(&pages, &[1..2, 3..4, 28..29]),
            [0, 2]
        );

        for (ranges, expected_message) in [
            (vec![Range { start: 2, end: 1 }], "is reversed"),
            (vec![15..16, 5..6], "not strictly ordered"),
            (vec![5..15, 10..20], "overlap"),
            (vec![5..5, 5..6], "not strictly ordered"),
        ] {
            let error = StructuralSelection::try_new(&ranges).err().unwrap();
            assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
            assert!(error.to_string().contains(expected_message));
        }
    }

    /// Serves a file from memory, records every requested range, and reports
    /// `coalesce_gap` as the I/O's coalescing gap. Requests inside a stalled
    /// range never complete.
    #[derive(Debug)]
    struct GapRecordingIo {
        data: Bytes,
        coalesce_gap: u64,
        stalled: Vec<Range<u64>>,
        requests: std::sync::Mutex<Vec<Range<u64>>>,
    }

    impl GapRecordingIo {
        fn new(data: Bytes, coalesce_gap: u64) -> Self {
            Self {
                data,
                coalesce_gap,
                stalled: Vec::new(),
                requests: Default::default(),
            }
        }

        fn with_stalled_reads(mut self, stalled: Vec<Range<u64>>) -> Self {
            self.stalled = stalled;
            self
        }

        fn take_requests(&self) -> Vec<Range<u64>> {
            std::mem::take(&mut self.requests.lock().unwrap())
        }
    }

    impl EncodingsIo for GapRecordingIo {
        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            _priority: u64,
        ) -> futures::future::BoxFuture<'static, Result<Vec<Bytes>>> {
            use futures::FutureExt;

            let buffers = ranges
                .iter()
                .map(|range| self.data.slice(range.start as usize..range.end as usize))
                .collect();
            let is_stalled = ranges.iter().any(|range| {
                self.stalled
                    .iter()
                    .any(|stalled| range.start >= stalled.start && range.end <= stalled.end)
            });
            self.requests.lock().unwrap().extend(ranges);
            if is_stalled {
                return futures::future::pending().boxed();
            }
            std::future::ready(Ok(buffers)).boxed()
        }

        fn coalesce_gap(&self) -> u64 {
            self.coalesce_gap
        }
    }

    #[rstest::rstest]
    #[case::local_disk(4096, [true, false, false, false])]
    #[case::no_coalescing(0, [true, false, false, false])]
    #[case::object_store(64 * 1024, [false, false, false, false])]
    fn sparse_initialization_prices_reads_at_the_coalescing_gap(
        #[case] coalesce_gap: u64,
        // Whether pages 0 and 2, then page 0 again and an unrequested page, defer.
        #[case] expected: [bool; 4],
    ) {
        use std::sync::atomic::AtomicU64;

        use super::{PageInitialization, SparseInitialization};

        let io = GapRecordingIo::new(Bytes::new(), coalesce_gap);
        let page_row_ends = [100, 200, 300, 400];
        // Covers the first and last row of page 0, a range across the page 0/1
        // boundary, and empty ranges inside page 0 and at the start of page 2.
        let ranges = [0..1, 50..50, 99..101, 199..200, 200..200, 250..260];
        let deferred_rows: Vec<AtomicU64> = (0..4).map(|_| AtomicU64::new(0)).collect();
        let sparse =
            SparseInitialization::new(&page_row_ends, &ranges, &io, Some(&deferred_rows[..]));
        assert_eq!(sparse.rows_per_page, [(0, 2), (1, 2), (2, 10)]);

        // Three 4 KiB reads cost less than this; four cost more.
        let initialization = PageInitialization::new([Some(1_000..1_000 + 3 * 4096 + 1)]);
        assert_eq!(sparse.defer(0, &initialization), expected[0]);
        assert_eq!(sparse.defer(2, &initialization), expected[1]);
        // Page 0 already deferred 2 rows, and 2 more would reach the load cost.
        assert_eq!(sparse.defer(0, &initialization), expected[2]);
        assert_eq!(sparse.defer(3, &initialization), expected[3]);
        let deferred = deferred_rows
            .iter()
            .map(|rows| rows.load(Ordering::Relaxed))
            .collect::<Vec<_>>();
        let page_0_rows = if expected[0] { 2 } else { 0 };
        assert_eq!(deferred, [page_0_rows, 0, 0, 0]);
    }

    #[tokio::test]
    async fn sparse_takes_defer_full_zip_repetition_index() {
        use std::collections::HashMap;

        use futures::TryStreamExt;
        use lance_core::cache::LanceCache;
        use lance_core::datatypes::Schema as LanceSchema;

        use crate::constants::{STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY};
        use crate::decoder::{
            ColumnInfo, DecoderConfig, PageEncoding, PageInfo, ReusableStructuralScheduler,
        };
        use crate::encoder::{ColumnIndexSequence, EncodingOptions, OutOfLineBuffers};
        use crate::format::pb;
        use crate::repdef::RepDefBuilder;
        use crate::testing::{TestEncoding, create_test_field_encoder, test_encoding_strategy};

        use super::{MIN_DEFERRED_READ_BYTES, PageSchedulerPool};

        const ROWS_PER_PAGE: u64 = 8192;
        let values =
            StringArray::from_iter_values((0..2 * ROWS_PER_PAGE).map(|i| format!("row-{i:06}")));
        let arrow_schema = arrow_schema::Schema::new(vec![
            ArrowField::new("s", DataType::Utf8, false).with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_FULLZIP.to_string(),
            )])),
        ]);
        let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();
        let encoding_strategy = test_encoding_strategy(TestEncoding::StructuralU32);
        let encoding_options = EncodingOptions {
            cache_bytes_per_column: 64 * 1024 * 1024,
            max_page_bytes: 64 * 1024 * 1024,
            keep_original_array: false,
            buffer_alignment: 64,
        };
        let mut encoder = create_test_field_encoder(
            encoding_strategy.as_ref(),
            &lance_schema.fields[0],
            &mut ColumnIndexSequence::default(),
            &encoding_options,
        )
        .unwrap();
        let mut out_of_line = OutOfLineBuffers::new(0, 64);
        let mut file_bytes = Vec::new();
        let mut page_infos = Vec::new();
        for page_start in [0, ROWS_PER_PAGE] {
            encoder.prepare_for_flush();
            let tasks = encoder
                .maybe_encode(
                    Arc::new(values.slice(page_start as usize, ROWS_PER_PAGE as usize)),
                    &mut out_of_line,
                    RepDefBuilder::default(),
                    page_start,
                    ROWS_PER_PAGE,
                )
                .unwrap();
            for task in tasks {
                let page = task.await.unwrap();
                let mut buffers = Vec::new();
                for buffer in page.data {
                    let position = file_bytes.len() as u64;
                    file_bytes.extend_from_slice(&buffer);
                    buffers.push((position, buffer.len() as u64));
                }
                page_infos.push(PageInfo {
                    num_rows: page.num_rows,
                    priority: page.row_number,
                    encoding: page.description,
                    buffer_offsets_and_sizes: Arc::from(buffers),
                });
            }
        }
        let data_ranges = page_infos
            .iter()
            .map(|page| {
                let (position, size) = page.buffer_offsets_and_sizes[0];
                position..position + size
            })
            .collect::<Vec<_>>();
        // Each page is full-zip with a data buffer and a repetition index.
        let index_ranges = page_infos
            .iter()
            .map(|page| {
                let PageEncoding::Structural(layout) = &page.encoding else {
                    panic!("expected a structural page, got {:?}", page.encoding);
                };
                assert!(
                    matches!(
                        layout.layout,
                        Some(metadata::page_layout::Layout::FullZipLayout(_))
                    ),
                    "expected a full-zip page, got {layout:?}"
                );
                assert_eq!(page.num_rows, ROWS_PER_PAGE);
                let (position, size) = page.buffer_offsets_and_sizes[1];
                position..position + size
            })
            .collect::<Vec<_>>();
        assert_eq!(index_ranges.len(), 2);
        let index_bytes = index_ranges[0].end - index_ranges[0].start;
        // A page is loaded once this many of its rows were requested.
        let load_rows = index_bytes.div_ceil(MIN_DEFERRED_READ_BYTES);
        assert!(
            load_rows > 4,
            "the index must outweigh the sparse takes below"
        );
        let column_infos = vec![Arc::new(ColumnInfo::new(
            0,
            Arc::from(page_infos),
            Vec::new(),
            pb::ColumnEncoding {
                column_encoding: Some(pb::column_encoding::ColumnEncoding::Values(())),
            },
        ))];
        let file_bytes = Bytes::from(file_bytes);
        let config = DecoderConfig {
            cache_repetition_index: true,
            ..Default::default()
        };

        let open = |coalesce_gap: u64| {
            let io = Arc::new(GapRecordingIo::new(file_bytes.clone(), coalesce_gap));
            let pool =
                PageSchedulerPool::new(Arc::new(LanceCache::with_capacity(64 * 1024 * 1024)));
            let scheduler = ReusableStructuralScheduler::try_new(
                &lance_schema,
                &[0],
                &column_infos,
                &config,
                &pool,
            )
            .unwrap();
            (io, pool, scheduler)
        };
        // Takes `ranges`, checks the values, and returns the index reads of each
        // page: (whole-index loads, bytes read from part of the index).
        let take = |io: Arc<GapRecordingIo>,
                    scheduler: ReusableStructuralScheduler,
                    ranges: Vec<Range<u64>>| {
            let values = values.clone();
            let index_ranges = index_ranges.clone();
            async move {
                let batches = scheduler
                    .schedule_and_decode_direct(
                        crate::decoder::RequestedRows::Ranges(ranges.clone()),
                        FilterExpression::no_filter(),
                        1024,
                        None,
                        io.clone(),
                    )
                    .await
                    .unwrap()
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap();
                let actual = batches
                    .iter()
                    .flat_map(|batch| {
                        batch
                            .column(0)
                            .as_string::<i32>()
                            .iter()
                            .flatten()
                            .map(str::to_string)
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let expected = ranges
                    .iter()
                    .flat_map(|range| range.clone())
                    .map(|row| values.value(row as usize).to_string())
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected, "values of {ranges:?}");
                let requests = io.take_requests();
                index_ranges
                    .iter()
                    .map(|index| {
                        let loads = requests
                            .iter()
                            .filter(|range| range.start <= index.start && range.end >= index.end)
                            .count();
                        let partial_bytes = requests
                            .iter()
                            .filter(|range| {
                                range.start >= index.start
                                    && range.end <= index.end
                                    && range.end - range.start < index.end - index.start
                            })
                            .map(|range| range.end - range.start)
                            .sum::<u64>();
                        (loads, partial_bytes)
                    })
                    .collect::<Vec<_>>()
            }
        };

        let (io, pool, scheduler) = open(4096);
        // The first, a middle and the last row of page 0 read only the index
        // entries around them and leave page 1 alone.
        let reads = take(
            io.clone(),
            scheduler.clone(),
            vec![0..1, 4000..4001, 8191..8192],
        )
        .await;
        assert_eq!(reads[0].0, 0, "a sparse take must not load the whole index");
        assert!(reads[0].1 > 0 && reads[0].1 <= 6 * 8, "{reads:?}");
        assert_eq!(reads[1], (0, 0));
        assert_eq!(
            pool.live_page_count(),
            0,
            "a deferred page must not be cached"
        );

        // One request mixing a sparse take on page 0 with a dense one on page 1
        // keeps deferring page 0 and loads page 1.
        let reads = take(
            io.clone(),
            scheduler.clone(),
            vec![10..11, ROWS_PER_PAGE..ROWS_PER_PAGE + 4096],
        )
        .await;
        assert_eq!(reads[0].0, 0);
        assert!(reads[0].1 > 0);
        assert_eq!(reads[1], (1, 0), "a dense take must load the whole index");

        // Page 1's index is cached now, so a sparse take reads no index.
        let reads = take(
            io.clone(),
            scheduler.clone(),
            vec![ROWS_PER_PAGE + 5..ROWS_PER_PAGE + 6],
        )
        .await;
        assert_eq!(reads[1], (0, 0));

        // Page 0 keeps deferring until its requested rows would have cost as much
        // as its index, then loads and caches it. Four rows were requested above.
        let mut requested_rows = 4;
        loop {
            let row = 100 + requested_rows;
            let reads = take(io.clone(), scheduler.clone(), vec![row..row + 1]).await;
            requested_rows += 1;
            if requested_rows < load_rows {
                assert_eq!(reads[0].0, 0, "row {requested_rows} of {load_rows}");
            } else {
                assert_eq!(reads[0], (1, 0), "row {requested_rows} of {load_rows}");
                break;
            }
        }
        let reads = take(io.clone(), scheduler.clone(), vec![7000..7001]).await;
        assert_eq!(reads[0], (0, 0));

        // Dataset takes open a new reader and pool per request over the same
        // file-scoped cache, so the rows a page deferred carry over to the next
        // reader and the page still loads once they would have cost its index.
        let cache = Arc::new(LanceCache::with_capacity(64 * 1024 * 1024));
        let open_reopened = || {
            let pool = PageSchedulerPool::new_with_file_scoped_cache(cache.clone());
            let scheduler = ReusableStructuralScheduler::try_new(
                &lance_schema,
                &[0],
                &column_infos,
                &config,
                &pool,
            )
            .unwrap();
            (
                Arc::new(GapRecordingIo::new(file_bytes.clone(), 4096)),
                scheduler,
            )
        };
        for requested_rows in 1..=load_rows {
            let (io, scheduler) = open_reopened();
            let row = 100 + requested_rows;
            let reads = take(io, scheduler, vec![row..row + 1]).await;
            if requested_rows < load_rows {
                assert_eq!(reads[0].0, 0, "reader {requested_rows} of {load_rows}");
            } else {
                assert_eq!(reads[0], (1, 0), "reader {requested_rows} of {load_rows}");
            }
        }
        let (io, scheduler) = open_reopened();
        let reads = take(io, scheduler, vec![7000..7001]).await;
        assert_eq!(
            reads[0],
            (0, 0),
            "a reopened reader must reuse the cached index"
        );

        // A deferred page starts its value read once its index entries arrive,
        // before the decoder reaches the page, so a sparse take over many pages
        // doesn't read their values one page at a time. The value reads never
        // complete, so dropping the take must cancel them.
        let (_, _pool, scheduler) = open(4096);
        let io = Arc::new(
            GapRecordingIo::new(file_bytes.clone(), 4096).with_stalled_reads(data_ranges.clone()),
        );
        let stream = scheduler
            .schedule_and_decode_direct(
                crate::decoder::RequestedRows::Ranges(vec![
                    3..4,
                    ROWS_PER_PAGE + 3..ROWS_PER_PAGE + 4,
                ]),
                FilterExpression::no_filter(),
                1024,
                None,
                io.clone(),
            )
            .await
            .unwrap();
        let reads_values = |page: usize| {
            io.requests.lock().unwrap().iter().any(|range| {
                range.start >= data_ranges[page].start && range.end <= data_ranges[page].end
            })
        };
        for _ in 0..100 {
            if reads_values(0) && reads_values(1) {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            reads_values(0) && reads_values(1),
            "value reads must not wait for the decoder"
        );
        drop(stream);
        for _ in 0..100 {
            if Arc::strong_count(&io) == 1 {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(
            Arc::strong_count(&io),
            1,
            "dropping a take must cancel its value reads"
        );

        // On an object store one extra request outweighs this index, so even a
        // one-row take loads and caches it.
        let (io, _pool, scheduler) = open(64 * 1024);
        let reads = take(io.clone(), scheduler.clone(), vec![3..4]).await;
        assert_eq!(reads[0], (1, 0));
        let reads = take(io, scheduler, vec![5..6]).await;
        assert_eq!(reads[0], (0, 0));
    }
}
