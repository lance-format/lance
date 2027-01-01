// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, fmt::Debug, pin::Pin, sync::Arc};

use arrow_array::{RecordBatch, cast::AsArray, types::UInt64Type};
use arrow_schema::Schema;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder, WeakLanceCache};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::utils::tracing::{IO_TYPE_LOAD_SCALAR_PART, TRACE_IO_EVENTS};
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_io::stream::RecordBatchStream;
use rangemap::RangeInclusiveMap;
use tokio::sync::{Mutex, OnceCell};
use tracing::debug;

use super::{
    BTREE_IDS_COLUMN, BTREE_PAGES_NAME, BTreeLookup, Matches, PAGE_PREFETCH_CHUNK_SIZE, PageQuery,
    flat::PageMatches,
};
use crate::metrics::{MetricsCollector, reserve_index_load};
use crate::scalar::{IndexReader, IndexStore};

impl BTreeLookup {
    /// Partition `missing` pages into `(ids_only, full)` for cold page reads.
    ///
    /// Keeps short `Matches::All` / `Matches::AllUnknown` runs sandwiched next to
    /// `Matches::Some` pages in `full` so contiguous page runs coalesce into a
    /// single storage read instead of punching holes and multiplying object-store
    /// GET requests.
    pub(super) fn split_ids_only_pages(
        &self,
        mut missing: Vec<Matches>,
        can_project_all_ids: bool,
        all_pages_include_nulls: bool,
    ) -> (Vec<Matches>, Vec<Matches>) {
        // Minimum contiguous ids-only run length worth splitting out when
        // `Matches::Some` pages are also present.
        const MIN_IDS_ONLY_RUN_PAGES: usize = 4;

        missing.sort_unstable_by_key(PageQuery::page_id);
        if !can_project_all_ids || missing.is_empty() {
            return (Vec::new(), missing);
        }

        let is_eligible = |m: Matches| match m {
            Matches::All(page_id) => all_pages_include_nulls || self.page_has_no_nulls(page_id),
            Matches::AllUnknown(_) => true,
            Matches::Some(_) => false,
        };

        if missing.iter().copied().all(is_eligible) {
            return (missing, Vec::new());
        }

        let mut ids_only = Vec::new();
        let mut full = Vec::with_capacity(missing.len());
        let mut i = 0;
        while i < missing.len() {
            if !is_eligible(missing[i]) {
                full.push(missing[i]);
                i += 1;
                continue;
            }
            let start = i;
            i += 1;
            while i < missing.len()
                && is_eligible(missing[i])
                && missing[i].page_id() == missing[i - 1].page_id().saturating_add(1)
            {
                i += 1;
            }
            if i - start >= MIN_IDS_ONLY_RUN_PAGES {
                ids_only.extend_from_slice(&missing[start..i]);
            } else {
                full.extend_from_slice(&missing[start..i]);
            }
        }
        (ids_only, full)
    }
}

/// The rows of page `page_number` in a pages file of `batch_size` rows per page.
pub(super) fn page_rows(page_number: u32, batch_size: u64) -> std::ops::Range<usize> {
    let start = page_number as usize * batch_size as usize;
    start..start + batch_size as usize
}

/// Read `ids`-only projections for fully-matched (`Matches::All`) or
/// all-unknown (`Matches::AllUnknown`) cold BTree pages in bounded chunks
/// without decoding the `values` column, preserving each page's tag.
pub(super) async fn read_ids_only_pages(
    page_reader: &LazyIndexReader,
    pages: &[Matches],
    batch_size: u64,
    metrics: &dyn MetricsCollector,
) -> Result<Vec<PageMatches>> {
    let mut out = Vec::with_capacity(pages.len());
    if pages.is_empty() {
        return Ok(out);
    }
    let io_stats = metrics.io_stats().map(|s| s.recorder());
    let reader = page_reader.get_with_io_stats(io_stats).await?;
    for chunk in pages.chunks(PAGE_PREFETCH_CHUNK_SIZE) {
        let batch_numbers: Vec<u64> = chunk.iter().map(|m| m.page_id() as u64).collect();
        let _reservation = reserve_index_load(metrics, || {
            let pages: Vec<_> = chunk
                .iter()
                .map(|m| page_rows(m.page_id(), batch_size))
                .collect();
            let reader = reader.clone();
            async move {
                reader
                    .estimate_read(&pages, Some(&[BTREE_IDS_COLUMN]))
                    .await
            }
        })
        .await;
        let batches = reader
            .read_record_batches_projected(&batch_numbers, batch_size, Some(&[BTREE_IDS_COLUMN]))
            .await?;
        metrics.record_batch_read();
        if batches.len() != chunk.len() {
            return Err(Error::internal(format!(
                "index reader returned {} batches for {} requested pages",
                batches.len(),
                chunk.len()
            )));
        }
        for (&m, batch) in chunk.iter().zip(batches) {
            let page_id = m.page_id();
            metrics.record_part_load();
            metrics.record_index_cache_miss();
            debug!(
                target: TRACE_IO_EVENTS,
                r#type = IO_TYPE_LOAD_SCALAR_PART,
                index_type = "btree",
                part_id = page_id
            );
            let ids = batch
                .column_by_name(BTREE_IDS_COLUMN)
                .ok_or_else(|| Error::internal("projected BTree page missing ids column"))?
                .as_primitive::<UInt64Type>()
                .clone();
            match m {
                Matches::All(_) => out.push(PageMatches::from_all_ids(ids)),
                Matches::AllUnknown(_) => out.push(PageMatches::from_all_ids_as_nulls(ids)),
                Matches::Some(_) => {
                    return Err(Error::internal(format!(
                        "unexpected Matches::Some({page_id}) in ids-only page reader"
                    )));
                }
            }
        }
    }
    Ok(out)
}

/// Cached remote page-file reader stored in `index_cache` as an independently
/// weighted entry so retained file metadata and page-scheduler structures stay
/// strictly bounded by the index cache capacity.
struct CachedPageFileReader {
    store: Arc<dyn IndexStore>,
    reader: Arc<dyn IndexReader>,
    retained_bytes: usize,
}

impl std::fmt::Debug for CachedPageFileReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedPageFileReader")
            .field("store", &self.store)
            .field("retained_bytes", &self.retained_bytes)
            .finish_non_exhaustive()
    }
}

impl CachedPageFileReader {
    fn try_new(store: Arc<dyn IndexStore>, reader: Arc<dyn IndexReader>) -> Option<Self> {
        let retained_bytes = reader.retained_size_bytes()?;
        Some(Self {
            store,
            reader,
            retained_bytes,
        })
    }
}

impl DeepSizeOf for CachedPageFileReader {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.store.deep_size_of_children(context) + self.retained_bytes
    }
}

/// Per-index cache key for an opened remote BTree page file.
///
/// The cache is already namespaced per index, so keying by `file_name` isolates
/// both single-file (`page_data.lance`) and range-partitioned
/// (`part_i_page_file.lance`) readers while letting the cache evict each file
/// independently.
struct BTreePageReaderKey<'a> {
    file_name: &'a str,
}

impl CacheKey for BTreePageReaderKey<'_> {
    type ValueType = CachedPageFileReader;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("page-reader-{}", self.file_name).into()
    }

    fn type_name() -> &'static str {
        "BTreePageReader"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.btree-page-reader-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_str(self.file_name);
    }
}

#[cfg(test)]
pub async fn get_cached_page_reader(
    cache: &lance_core::cache::LanceCache,
    file_name: &str,
) -> Option<Arc<dyn IndexReader>> {
    let key = BTreePageReaderKey { file_name };
    cache.get_with_key(&key).await.map(|c| c.reader.clone())
}

pub(super) async fn lookup_cached_page_file(
    store: &Arc<dyn IndexStore>,
    file_name: &str,
    reader_cache: Option<&WeakLanceCache>,
) -> Option<Arc<dyn IndexReader>> {
    let cache =
        reader_cache.filter(|cache| cache.is_enabled() && store.can_cache_readers_in(cache))?;
    let key = BTreePageReaderKey { file_name };
    let cached = cache.get_with_key(&key).await?;
    store
        .is_same_storage_binding(cached.store.as_ref())
        .then(|| cached.reader.clone())
}

pub(super) async fn seed_prefetched_page_file(
    store: &Arc<dyn IndexStore>,
    file_name: &str,
    reader: &Arc<dyn IndexReader>,
    cache: &lance_core::cache::LanceCache,
) {
    let weak = WeakLanceCache::from(cache);
    if !weak.is_enabled() || !store.can_cache_readers_in(&weak) {
        return;
    }
    if let Some(entry) = CachedPageFileReader::try_new(store.clone(), reader.clone()) {
        let key = BTreePageReaderKey { file_name };
        cache.insert_with_key(&key, Arc::new(entry)).await;
    }
}

async fn open_or_reuse_page_file(
    store: &Arc<dyn IndexStore>,
    file_name: &str,
    reader_cache: Option<&WeakLanceCache>,
    open_io_stats: Option<Arc<dyn IoStatsRecorder>>,
) -> Result<Arc<dyn IndexReader>> {
    let open_unbound = |open_stats: Option<Arc<dyn IoStatsRecorder>>| async move {
        match open_stats {
            Some(stats) => store.open_index_file_recording_open(file_name, stats).await,
            None => store.open_index_file(file_name).await,
        }
    };
    let Some(cache) =
        reader_cache.filter(|cache| cache.is_enabled() && store.can_cache_readers_in(cache))
    else {
        return open_unbound(open_io_stats).await;
    };

    if let Some(reader) = lookup_cached_page_file(store, file_name, Some(cache)).await {
        return Ok(reader);
    }

    // Open on miss or storage-binding rotation. Only admit unbound readers
    // that report a complete retained-size estimate so legacy readers remain
    // query scoped and cached readers never retain per-query `IoStatsRecorder`.
    let key = BTreePageReaderKey { file_name };
    let reader = open_unbound(open_io_stats).await?;
    if let Some(entry) = CachedPageFileReader::try_new(store.clone(), reader.clone()) {
        cache.insert_with_key(&key, Arc::new(entry)).await;
    }
    Ok(reader)
}

/// Lazily opens the BTree page file reader on first miss and shares it across reads.
///
/// If all pages are cached we never open the page file. Once opened, subsequent
/// callers reuse the initialized reader without acquiring a mutex. When backed
/// by a `reader_cache`, remote readers with stable storage bindings are cached
/// per page file with weighted eviction so cross-query opens reuse them without
/// pinning unbounded memory in `BTreeIndexState`.
#[derive(Clone)]
pub(super) struct LazyIndexReader {
    index_reader: Arc<ReaderCell>,
    store: Arc<dyn IndexStore>,
    ranges_to_files: Option<Arc<RangeInclusiveMap<u32, (String, u32)>>>,
    reader_cache: Option<WeakLanceCache>,
}

type ReaderCell = OnceCell<Arc<dyn IndexReader>>;

impl Debug for LazyIndexReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyIndexReader")
            .field("initialized", &self.index_reader.initialized())
            .finish()
    }
}

impl LazyIndexReader {
    pub(super) fn new(
        store: Arc<dyn IndexStore>,
        ranges_to_files: Option<Arc<RangeInclusiveMap<u32, (String, u32)>>>,
    ) -> Self {
        Self {
            index_reader: Arc::new(OnceCell::new()),
            store,
            ranges_to_files,
            reader_cache: None,
        }
    }

    pub(super) fn with_reader_cache(
        store: Arc<dyn IndexStore>,
        ranges_to_files: Option<Arc<RangeInclusiveMap<u32, (String, u32)>>>,
        reader_cache: WeakLanceCache,
    ) -> Self {
        Self {
            index_reader: Arc::new(OnceCell::new()),
            store,
            ranges_to_files,
            reader_cache: Some(reader_cache),
        }
    }

    /// Create a request-scoped reader pre-populated with a prefetched default
    /// page-file handle. Callers MUST only use this when `reader_cache` is
    /// disabled (`LanceCache::no_cache()`) so cache-retained live indexes never
    /// pin an uncharged reader.
    pub(super) fn with_prefetched_reader(
        store: Arc<dyn IndexStore>,
        reader_cache: WeakLanceCache,
        reader: Arc<dyn IndexReader>,
    ) -> Self {
        debug_assert!(!reader_cache.is_enabled());
        Self {
            index_reader: Arc::new(OnceCell::new_with(Some(reader))),
            store,
            ranges_to_files: None,
            reader_cache: Some(reader_cache),
        }
    }

    #[cfg(test)]
    pub(super) fn is_initialized(&self) -> bool {
        self.index_reader.initialized()
    }

    pub(super) async fn get(&self) -> Result<Arc<dyn IndexReader>> {
        self.get_with_io_stats(None).await
    }

    pub(super) async fn get_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Result<Arc<dyn IndexReader>> {
        let open_io_stats = io_stats.clone();
        let reader = self
            .index_reader
            .get_or_try_init(|| async {
                if let Some(ranges_to_files) = &self.ranges_to_files {
                    Ok(Arc::new(LazyRangedIndexReader::new(
                        self.store.clone(),
                        ranges_to_files.clone(),
                        self.reader_cache.clone(),
                    )) as Arc<dyn IndexReader>)
                } else {
                    open_or_reuse_page_file(
                        &self.store,
                        BTREE_PAGES_NAME,
                        self.reader_cache.as_ref(),
                        open_io_stats,
                    )
                    .await
                }
            })
            .await?;
        Ok(match io_stats {
            Some(stats) => reader
                .with_io_stats(stats)
                .unwrap_or_else(|| reader.clone()),
            None => reader.clone(),
        })
    }
}

/// Index reader that dispatches global page numbers to their corresponding
/// range-partitioned page files.
struct LazyRangedIndexReader {
    readers: Arc<Mutex<HashMap<String, Arc<ReaderCell>>>>,
    store: Arc<dyn IndexStore>,
    ranges_to_files: Arc<RangeInclusiveMap<u32, (String, u32)>>,
    reader_cache: Option<WeakLanceCache>,
    io_stats: Option<Arc<dyn IoStatsRecorder>>,
    batch_size_bytes: Option<u64>,
}

impl LazyRangedIndexReader {
    fn new(
        store: Arc<dyn IndexStore>,
        ranges_to_files: Arc<RangeInclusiveMap<u32, (String, u32)>>,
        reader_cache: Option<WeakLanceCache>,
    ) -> Self {
        Self {
            readers: Arc::new(Mutex::new(HashMap::new())),
            store,
            ranges_to_files,
            reader_cache,
            io_stats: None,
            batch_size_bytes: None,
        }
    }

    async fn get_reader(&self, file_name: &str) -> Result<Arc<dyn IndexReader>> {
        let reader_cell = {
            let mut guard = self.readers.lock().await;
            guard
                .entry(file_name.to_string())
                .or_insert_with(|| Arc::new(OnceCell::new()))
                .clone()
        };
        let open_io_stats = self.io_stats.clone();
        let reader = reader_cell
            .get_or_try_init(|| async {
                open_or_reuse_page_file(
                    &self.store,
                    file_name,
                    self.reader_cache.as_ref(),
                    open_io_stats,
                )
                .await
            })
            .await?;
        Ok(match &self.io_stats {
            Some(stats) => reader
                .with_io_stats(stats.clone())
                .unwrap_or_else(|| reader.clone()),
            None => reader.clone(),
        })
    }

    async fn get_reader_and_local_page_idx(
        &self,
        page_idx: u32,
    ) -> Result<(Arc<dyn IndexReader>, u32)> {
        let (page_file_name, offset) = self.ranges_to_files.get(&page_idx).ok_or_else(|| {
            Error::internal(format!(
                "Unexpected page index, index {} is out of range.",
                page_idx
            ))
        })?;
        let reader = self.get_reader(page_file_name).await?;
        Ok((reader, page_idx - *offset))
    }
}

#[async_trait]
impl IndexReader for LazyRangedIndexReader {
    fn with_io_stats(&self, stats: Arc<dyn IoStatsRecorder>) -> Option<Arc<dyn IndexReader>> {
        Some(Arc::new(Self {
            readers: self.readers.clone(),
            store: self.store.clone(),
            ranges_to_files: self.ranges_to_files.clone(),
            reader_cache: self.reader_cache.clone(),
            io_stats: Some(stats),
            batch_size_bytes: self.batch_size_bytes,
        }))
    }

    fn with_batch_size_bytes(&self, bytes: u64) -> Option<Arc<dyn IndexReader>> {
        Some(Arc::new(Self {
            readers: self.readers.clone(),
            store: self.store.clone(),
            ranges_to_files: self.ranges_to_files.clone(),
            reader_cache: self.reader_cache.clone(),
            io_stats: self.io_stats.clone(),
            batch_size_bytes: Some(bytes),
        }))
    }

    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
        let (reader, local_page_idx) = self.get_reader_and_local_page_idx(n as u32).await?;
        reader
            .read_record_batch(local_page_idx as u64, batch_size)
            .await
    }

    /// Group the requested pages by the file that holds them, so each file
    /// coalesces its own pages into one read rather than one read per page.
    async fn read_record_batches(
        &self,
        batch_numbers: &[u64],
        batch_size: u64,
    ) -> Result<Vec<RecordBatch>> {
        self.read_record_batches_projected(batch_numbers, batch_size, None)
            .await
    }

    async fn read_record_batches_projected(
        &self,
        batch_numbers: &[u64],
        batch_size: u64,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        // Keep each page's position in the request so the grouped reads can be
        // scattered back into the order the caller asked for.
        let mut by_file: HashMap<String, (Vec<u64>, Vec<usize>)> = HashMap::new();
        for (position, page) in batch_numbers.iter().enumerate() {
            let page_idx = *page as u32;
            let (file_name, offset) = self.ranges_to_files.get(&page_idx).ok_or_else(|| {
                Error::internal(format!(
                    "Unexpected page index, index {} is out of range.",
                    page_idx
                ))
            })?;
            let entry = by_file.entry(file_name.clone()).or_default();
            entry.0.push((page_idx - *offset) as u64);
            entry.1.push(position);
        }

        let groups = by_file
            .into_iter()
            .map(|(file_name, (local_pages, positions))| async move {
                let reader = self.get_reader(&file_name).await?;
                let batches = reader
                    .read_record_batches_projected(&local_pages, batch_size, projection)
                    .await?;
                if batches.len() != positions.len() {
                    return Err(Error::internal(format!(
                        "index file {file_name} returned {} batches for {} requested pages",
                        batches.len(),
                        positions.len()
                    )));
                }
                Ok(positions.into_iter().zip(batches))
            });
        let mut groups = stream::iter(groups).buffer_unordered(self.store.io_parallelism().max(1));
        let mut results: Vec<Option<RecordBatch>> = vec![None; batch_numbers.len()];
        while let Some(group) = groups.try_next().await? {
            for (position, batch) in group {
                results[position] = Some(batch);
            }
        }
        results
            .into_iter()
            .map(|batch| {
                batch
                    .ok_or_else(|| Error::internal("Missing page in ranged index read".to_string()))
            })
            .collect()
    }

    async fn read_range(
        &self,
        _range: std::ops::Range<usize>,
        _projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        unimplemented!("Read range is not implemented for lazy page file reader.");
    }

    /// Streams the partition page files one after another in global page order.
    ///
    /// Each partition file is streamed on its own so a short final page in one
    /// partition stays a page of its own (exactly as `read_record_batch` would
    /// return it) instead of being merged with the next partition's first page.
    async fn read_record_batch_stream(
        self: Arc<Self>,
        batch_size: u64,
        batch_readahead: u32,
    ) -> Result<Pin<Box<dyn RecordBatchStream>>> {
        // `RangeInclusiveMap` iterates in ascending key order, i.e. global page order.
        let file_names = self
            .ranges_to_files
            .iter()
            .map(|(_, (file_name, _))| file_name.clone())
            .collect::<Vec<_>>();
        let schema: Arc<Schema> = match file_names.first() {
            Some(first) => Arc::new(self.get_reader(first).await?.schema().into()),
            None => Arc::new(Schema::empty()),
        };
        let stream = stream::iter(file_names)
            .then(move |file_name| {
                let this = self.clone();
                async move {
                    let reader = this.get_reader(&file_name).await?;
                    let reader = match this.batch_size_bytes {
                        Some(bytes) => reader.with_batch_size_bytes(bytes).unwrap_or(reader),
                        None => reader,
                    };
                    reader
                        .read_record_batch_stream(batch_size, batch_readahead)
                        .await
                }
            })
            .try_flatten();
        Ok(Box::pin(lance_io::stream::RecordBatchStreamAdapter::new(
            schema, stream,
        )))
    }

    async fn num_batches(&self, batch_size: u64) -> u32 {
        let mut total_batches = 0;
        for (_, (file_name, _)) in self.ranges_to_files.iter() {
            let reader = self
                .get_reader(file_name)
                .await
                .unwrap_or_else(|_| panic!("Cannot open page file {}.", file_name));
            total_batches += reader.as_ref().num_batches(batch_size).await;
        }
        total_batches
    }

    fn num_rows(&self) -> usize {
        unimplemented!("only async functions are available for lazy page index reader.");
    }

    fn schema(&self) -> &lance_core::datatypes::Schema {
        unimplemented!("only async functions are available for lazy page index reader.");
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Bound;
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Int32Array, RecordBatch, UInt32Array, record_batch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_common::ScalarValue;
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use futures::stream;
    use lance_core::{ROW_ADDR, cache::LanceCache, utils::address::RowAddress};
    use lance_file::version::ConcreteFileVersion;
    use lance_io::storage::Path;
    use lance_io::storage::Storage;
    use lance_select::RowAddrTreeMap;

    use super::super::{BTreeIndex, BTreeLookup, Matches, train_btree_index};
    use crate::metrics::LocalMetricsCollector;
    use crate::scalar::{SargableQuery, ScalarIndex, SearchResult, lance_format::LanceIndexStore};

    #[tokio::test]
    async fn test_null_heavy_range_reads_projected_pages() {
        let store = Arc::new(LanceIndexStore::with_format_version(
            Arc::new(Storage::memory()),
            Path::default(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        ));
        // Eight all-null pages, one mixed page, and a run of fully covered
        // pages between two pages that still need predicate evaluation.
        let null_count = 8_u32 * 16 + 3;
        let values = std::iter::repeat_n(None, null_count as usize)
            .chain((0..140).map(|key| Some(format!("{key:03}"))))
            .collect::<Vec<_>>();
        let address = |row: u32| u64::from(RowAddress::new_from_parts(row % 3, row / 3));
        let ids = (0..null_count + 140).map(address).collect::<Vec<_>>();
        let batch = record_batch!(("value", Utf8, values), (ROW_ADDR, UInt64, ids)).unwrap();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter([Ok(batch)]),
        ));
        train_btree_index(input, store.as_ref(), 16, None, None)
            .await
            .unwrap();

        let cache = LanceCache::no_cache();
        let index = BTreeIndex::load(store, None, &cache, true).await.unwrap();
        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::Utf8(Some("010".into()))),
            Bound::Excluded(ScalarValue::Utf8(Some("130".into()))),
        );
        let metrics = LocalMetricsCollector::default();
        let SearchResult::Exact(result) = index.search(&query, &metrics).await.unwrap() else {
            panic!("BTree must return an exact result");
        };
        assert_eq!(
            result.selected_rows(),
            &RowAddrTreeMap::from_iter((10..130).map(|key| address(null_count + key)))
        );
        assert_eq!(
            result.null_rows(),
            &RowAddrTreeMap::from_iter((0..null_count).map(address))
        );
        assert_eq!(
            metrics.batch_reads(),
            2,
            "one projected read and one full read"
        );

        let reader = index.page_reader().get().await.unwrap();
        let reused = index.page_reader().get().await.unwrap();
        assert!(Arc::ptr_eq(&reader, &reused));
        let rebound = index.with_io_buffer_size(1024 * 1024);
        let rebound_reader = rebound.page_reader().get().await.unwrap();
        assert!(!Arc::ptr_eq(&reader, &rebound_reader));
    }

    #[test]
    fn test_page_has_no_nulls_and_split_ids_only_pages() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("min", DataType::Int32, true),
            Field::new("max", DataType::Int32, true),
            Field::new("null_count", DataType::UInt32, false),
            Field::new("page_idx", DataType::UInt32, false),
        ]));
        // Page 0: all-null, Page 1: partial-null, Pages 2..100: no nulls.
        let mut mins = vec![None, None];
        let mut maxs = vec![None, Some(10)];
        let mut null_counts = vec![4096_u32, 5_u32];
        let mut page_ids = vec![0_u32, 1_u32];
        for p in 2..100_u32 {
            mins.push(Some((p * 10) as i32));
            maxs.push(Some((p * 10 + 9) as i32));
            null_counts.push(0);
            page_ids.push(p);
        }
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(mins)) as ArrayRef,
                Arc::new(Int32Array::from(maxs)) as ArrayRef,
                Arc::new(UInt32Array::from(null_counts)) as ArrayRef,
                Arc::new(UInt32Array::from(page_ids)) as ArrayRef,
            ],
        )
        .unwrap();

        let lookup = BTreeLookup::try_new(batch).unwrap();
        assert!(lookup.has_any_nulls());
        assert!(!lookup.page_has_no_nulls(0));
        assert!(!lookup.page_has_no_nulls(1));
        for p in 2..100_u32 {
            assert!(lookup.page_has_no_nulls(p));
        }

        // Sandwiched short All runs (< 4 contiguous pages) stay in `full` so
        // contiguous storage reads stay coalesced; long runs (>= 4) split out,
        // preserving mixed `All` and `AllUnknown` tags.
        let (ids_only, full) = lookup.split_ids_only_pages(
            vec![
                Matches::Some(10),
                Matches::All(11),
                Matches::Some(12),
                Matches::Some(20),
                Matches::All(21),
                Matches::AllUnknown(22),
                Matches::All(23),
                Matches::AllUnknown(24),
                Matches::Some(25),
            ],
            true,
            false,
        );
        assert_eq!(
            ids_only,
            vec![
                Matches::All(21),
                Matches::AllUnknown(22),
                Matches::All(23),
                Matches::AllUnknown(24),
            ]
        );
        assert_eq!(
            full,
            vec![
                Matches::Some(10),
                Matches::All(11),
                Matches::Some(12),
                Matches::Some(20),
                Matches::Some(25),
            ]
        );

        // When every missing page is eligible, all go to `ids_only` even if < 4.
        let (all_ids, no_full) =
            lookup.split_ids_only_pages(vec![Matches::All(5), Matches::AllUnknown(2)], true, false);
        assert_eq!(all_ids, vec![Matches::AllUnknown(2), Matches::All(5)]);
        assert!(no_full.is_empty());

        // Pages containing nulls stay in `full` when marked `Matches::All` unless
        // `all_pages_include_nulls` is true (e.g. unbounded Range).
        let (no_null_ids, has_null_full) =
            lookup.split_ids_only_pages(vec![Matches::All(1), Matches::All(2)], true, false);
        assert!(no_null_ids.is_empty());
        assert_eq!(has_null_full, vec![Matches::All(1), Matches::All(2)]);

        let (unbounded_ids, unbounded_full) =
            lookup.split_ids_only_pages(vec![Matches::All(1), Matches::All(2)], true, true);
        assert_eq!(unbounded_ids, vec![Matches::All(1), Matches::All(2)]);
        assert!(unbounded_full.is_empty());
    }
}
