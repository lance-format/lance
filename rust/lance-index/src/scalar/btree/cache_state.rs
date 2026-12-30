// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicUsize, Ordering as AtomicOrdering},
};

use lance_core::deepsize::DeepSizeOf;
use lance_core::{
    Error, Result,
    cache::{
        CacheCodec, CacheCodecImpl, CacheEntryReader, CacheEntryWriter, CacheKey, CacheKeySchema,
        KeyBuilder, LanceCache, PreparedCacheKey, WeakLanceCache,
    },
};
use rangemap::RangeInclusiveMap;

use crate::cache_pb::{BTreeIndexHeader, RangeToFile};
use crate::scalar::{IndexStore, RowIdRemapper, ScalarIndex};

use super::{
    BTreeIndex, BTreeLookup, BTreePageKey, checked_batch_size, lookup,
    page_reader::LazyIndexReader, result_cache::ResultCacheState,
};

/// Number of prepared page-cache key slots per lazily allocated chunk.
///
/// Chunked allocation keeps point-lookup setup O(1) even on multi-million-page
/// segments while preserving direct slice indexing for repeated page probes.
const PAGE_KEY_CHUNK_SIZE: usize = 256;

/// Maximum number of prepared page-key chunks retained per BTree segment
/// (`64 * 256 = 16,384` pages, ~900 KiB worst case).
///
/// Bounding chunk allocations keeps `BTreeIndexState` cache memory predictable
/// even after a full-index scan over a multi-million-page segment. Lookups
/// hitting unallocated chunks beyond the cap fall back to hashing `BTreePageKey`
/// directly on the stack.
const MAX_PAGE_KEY_CHUNKS: usize = 64;

type PageKeyChunk = Box<[OnceLock<PreparedCacheKey<BTreePageKey>>]>;

#[derive(Debug)]
enum PageKeyLayout {
    /// Page numbers are `0..num_pages`, indexed directly without sorting.
    Consecutive { num_pages: usize },
    /// Non-consecutive or unsorted page numbers (merged or externally built roots).
    Sparse { page_ids: Box<[u32]> },
}

/// Lazily chunked table of prepared [`BTreePageKey`] digests shared across warm opens.
#[derive(Debug)]
pub(super) struct PageKeySlots {
    layout: PageKeyLayout,
    chunks: Box<[OnceLock<PageKeyChunk>]>,
    allocated_chunks: AtomicUsize,
}

impl PageKeySlots {
    pub(super) fn from_consecutive(num_pages: usize) -> Self {
        let num_chunks = num_pages.div_ceil(PAGE_KEY_CHUNK_SIZE);
        let chunks = (0..num_chunks).map(|_| OnceLock::new()).collect();
        Self {
            layout: PageKeyLayout::Consecutive { num_pages },
            chunks,
            allocated_chunks: AtomicUsize::new(0),
        }
    }

    pub(super) fn from_sparse(page_numbers: &[u32]) -> Self {
        let mut page_ids = page_numbers.to_vec();
        page_ids.sort_unstable();
        page_ids.dedup();
        let num_pages = page_ids.len();
        let num_chunks = num_pages.div_ceil(PAGE_KEY_CHUNK_SIZE);
        let chunks = (0..num_chunks).map(|_| OnceLock::new()).collect();
        Self {
            layout: PageKeyLayout::Sparse {
                page_ids: page_ids.into_boxed_slice(),
            },
            chunks,
            allocated_chunks: AtomicUsize::new(0),
        }
    }

    pub(super) fn get_or_prepare(
        &self,
        page_number: u32,
        index_cache: &WeakLanceCache,
    ) -> Result<Option<&PreparedCacheKey<BTreePageKey>>> {
        let (position, num_pages) = match &self.layout {
            PageKeyLayout::Consecutive { num_pages } => {
                let position = page_number as usize;
                if position >= *num_pages {
                    return Err(Error::internal(format!(
                        "BTree directory has no page {page_number}"
                    )));
                }
                (position, *num_pages)
            }
            PageKeyLayout::Sparse { page_ids } => {
                let position = page_ids.binary_search(&page_number).map_err(|_| {
                    Error::internal(format!("BTree directory has no page {page_number}"))
                })?;
                (position, page_ids.len())
            }
        };
        let chunk_idx = position / PAGE_KEY_CHUNK_SIZE;
        let slot_idx = position % PAGE_KEY_CHUNK_SIZE;
        let chunk = if let Some(chunk) = self.chunks[chunk_idx].get() {
            chunk
        } else if self
            .allocated_chunks
            .try_update(AtomicOrdering::Relaxed, AtomicOrdering::Relaxed, |count| {
                (count < MAX_PAGE_KEY_CHUNKS).then_some(count + 1)
            })
            .is_ok()
        {
            let mut initialized = false;
            let chunk = self.chunks[chunk_idx].get_or_init(|| {
                initialized = true;
                let chunk_start = chunk_idx * PAGE_KEY_CHUNK_SIZE;
                let chunk_len = (num_pages - chunk_start).min(PAGE_KEY_CHUNK_SIZE);
                (0..chunk_len).map(|_| OnceLock::new()).collect()
            });
            if !initialized {
                // Another thread initialized this chunk concurrently; release our reservation.
                self.allocated_chunks.fetch_sub(1, AtomicOrdering::Relaxed);
            }
            chunk
        } else if let Some(chunk) = self.chunks[chunk_idx].get() {
            chunk
        } else {
            return Ok(None);
        };
        Ok(Some(chunk[slot_idx].get_or_init(|| {
            index_cache.prepare_key(BTreePageKey { page_number })
        })))
    }

    pub(super) fn max_deep_size(page_lookup: &BTreeLookup) -> usize {
        let num_pages = page_lookup.batch.num_rows();
        let num_chunks = num_pages.div_ceil(PAGE_KEY_CHUNK_SIZE);
        let max_cached_pages = num_pages.min(MAX_PAGE_KEY_CHUNKS * PAGE_KEY_CHUNK_SIZE);
        let sparse_ids = if page_lookup.has_consecutive_page_numbers {
            0
        } else {
            num_pages * std::mem::size_of::<u32>()
        };
        std::mem::size_of::<OnceLock<Self>>()
            + num_chunks * std::mem::size_of::<OnceLock<PageKeyChunk>>()
            + sparse_ids
            + max_cached_pages * std::mem::size_of::<OnceLock<PreparedCacheKey<BTreePageKey>>>()
    }
}

pub(super) fn compute_regular_u64_pages(
    page_lookup: &BTreeLookup,
    results_are_row_addresses: bool,
) -> Option<lookup::RegularU64Pages> {
    if results_are_row_addresses && page_lookup.is_directory_ordered {
        lookup::RegularU64Pages::try_new(&page_lookup.batch, page_lookup.search_start)
    } else {
        None
    }
}

/// The cached state of a [`BTreeIndex`].
///
/// A `BTreeIndex` holds non-serializable infrastructure (an `IndexStore`, a
/// cache handle, a fragment-reuse index). `BTreeIndexState` captures the
/// serializable directory metadata (`page_lookup`, `batch_size`,
/// `ranges_to_files`, `results_are_row_addresses`) alongside ephemeral
/// in-memory state (`result_cache`, `regular_u64_pages`, `page_keys`) that is
/// excluded from `CacheCodecImpl` serialization and lazily repopulated after
/// deserialization. Opened remote page-file readers are cached separately in
/// `index_cache` with their own weighted entries rather than retained here.
#[derive(Debug, Clone)]
pub(super) struct BTreeIndexState {
    pub(super) page_lookup: Arc<BTreeLookup>,
    pub(super) result_cache: Arc<ResultCacheState>,
    regular_u64_pages: Option<lookup::RegularU64Pages>,
    page_keys: Arc<OnceLock<PageKeySlots>>,
    pub(super) batch_size: u64,
    pub(super) ranges_to_files: Option<Arc<RangeInclusiveMap<u32, (String, u32)>>>,
    pub(super) results_are_row_addresses: bool,
}

impl DeepSizeOf for BTreeIndexState {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // `ranges_to_files` is tiny and `RangeInclusiveMap` is not `DeepSizeOf`;
        // precharge the bounded page-key slots so lazy chunk initialization
        // cannot outgrow cache admission.
        let page_keys_size = if context.mark_seen(Arc::as_ptr(&self.page_keys) as usize) {
            PageKeySlots::max_deep_size(&self.page_lookup)
        } else {
            0
        };
        self.page_lookup.deep_size_of_children(context)
            + self.result_cache.deep_size_of_children(context)
            + page_keys_size
    }
}

impl BTreeIndexState {
    pub(super) fn new(
        page_lookup: Arc<BTreeLookup>,
        batch_size: u64,
        ranges_to_files: Option<Arc<RangeInclusiveMap<u32, (String, u32)>>>,
        results_are_row_addresses: bool,
    ) -> Self {
        let regular_u64_pages = compute_regular_u64_pages(&page_lookup, results_are_row_addresses);
        Self {
            page_lookup,
            result_cache: Arc::default(),
            regular_u64_pages,
            page_keys: Arc::new(OnceLock::new()),
            batch_size,
            ranges_to_files,
            results_are_row_addresses,
        }
    }

    pub(super) fn from_index(index: &dyn ScalarIndex) -> Result<Self> {
        let btree = index.as_any().downcast_ref::<BTreeIndex>().ok_or_else(|| {
            Error::internal("BTreeIndexState::from_index called with a non-BTree index")
        })?;
        Ok(Self {
            page_lookup: btree.page_lookup.clone(),
            result_cache: btree.result_cache.clone(),
            regular_u64_pages: btree.regular_u64_pages,
            page_keys: btree.page_keys.clone(),
            batch_size: btree.batch_size,
            ranges_to_files: btree.ranges_to_files.clone(),
            results_are_row_addresses: btree.results_are_row_addresses,
        })
    }

    pub(super) fn reconstruct(
        &self,
        store: Arc<dyn IndexStore>,
        index_cache: &LanceCache,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let data_type = self.page_lookup.batch.column(0).data_type().clone();
        let weak_cache = WeakLanceCache::from(index_cache);
        let page_reader = LazyIndexReader::with_reader_cache(
            store.clone(),
            self.ranges_to_files.clone(),
            weak_cache.clone(),
        );
        let index = BTreeIndex::from_parts(
            self.page_lookup.clone(),
            store,
            data_type,
            weak_cache,
            self.batch_size,
            self.ranges_to_files.clone(),
            frag_reuse_index,
            self.results_are_row_addresses,
            self.result_cache.clone(),
            self.regular_u64_pages,
            self.page_keys.clone(),
            page_reader,
        );
        Ok(Arc::new(index) as Arc<dyn ScalarIndex>)
    }
}

impl CacheCodecImpl for BTreeIndexState {
    const TYPE_ID: &'static str = "lance.scalar.BTreeIndexState";
    const CURRENT_VERSION: u32 = 1;

    /// Wire format:
    /// ```text
    /// HEADER    : BTreeIndexHeader proto (batch_size + page-range mapping)
    /// ARROW_IPC : page-lookup batch
    /// ```
    fn serialize(&self, w: &mut CacheEntryWriter<'_>) -> Result<()> {
        let ranges_to_files = match &self.ranges_to_files {
            None => Vec::new(),
            Some(ranges) => ranges
                .iter()
                .map(|(range, (path, page_offset))| RangeToFile {
                    start: *range.start(),
                    end: *range.end(),
                    page_offset: *page_offset,
                    path: path.clone(),
                })
                .collect(),
        };
        let header = BTreeIndexHeader {
            batch_size: self.batch_size,
            has_ranges_to_files: self.ranges_to_files.is_some(),
            ranges_to_files,
            results_are_row_addresses: self.results_are_row_addresses,
        };
        w.write_header(&header)?;
        w.write_ipc(&self.page_lookup.batch)?;
        Ok(())
    }

    fn deserialize(r: &mut CacheEntryReader<'_>) -> Result<Self> {
        let header: BTreeIndexHeader = r.read_header()?;
        let batch_size = header.batch_size;
        checked_batch_size(header.batch_size)
            .map_err(|error| Error::corrupt_file_named("BTree index cache metadata", error))?;
        let ranges_to_files = if header.has_ranges_to_files {
            let map: RangeInclusiveMap<u32, (String, u32)> = header
                .ranges_to_files
                .into_iter()
                .map(|entry| (entry.start..=entry.end, (entry.path, entry.page_offset)))
                .collect();
            Some(Arc::new(map))
        } else {
            None
        };
        let page_lookup = Arc::new(BTreeLookup::try_new(r.read_ipc()?)?);
        Ok(Self::new(
            page_lookup,
            batch_size,
            ranges_to_files,
            header.results_are_row_addresses,
        ))
    }
}

/// Cache key for a [`BTreeIndexState`]. The cache it is used with is already
/// namespaced per-index, so the key string is a constant.
pub(super) struct BTreeIndexStateKey;

impl CacheKey for BTreeIndexStateKey {
    type ValueType = BTreeIndexState;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        "state".into()
    }

    fn type_name() -> &'static str {
        "BTreeIndexState"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.btree-index-state-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_variant(0);
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<BTreeIndexState>())
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Bound;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow::datatypes::{Int32Type, UInt64Type};
    use arrow_array::{Int32Array, RecordBatch, UInt32Array, record_batch};
    use datafusion_common::ScalarValue;
    use lance_core::cache::{
        CacheCodecImpl, CacheEntryReader, CacheEntryWriter, CacheKey, CacheKeySchema, KeyBuilder,
        LanceCache, QuickCacheBackend, WeakLanceCache,
    };
    use lance_core::deepsize::DeepSizeOf;
    use lance_datafusion_exec::datagen::DatafusionDatagenExt;
    use lance_datagen::{BatchCount, RowCount, array, gen_batch};
    use lance_file::reader::CachedFileMetadata;
    use lance_index_core::Index;
    use lance_io::storage::Storage;
    use lance_io::storage::{
        BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload,
        ObjectMeta, PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions,
        PutOptions, PutPayload, PutResult, RenameOptions, Result as StorageResult, StorageBackend,
    };
    use lance_io::utils::testing::{TestBackendWrapper, memory_backend};

    use crate::metrics::NoOpMetricsCollector;
    use crate::progress::noop_progress;
    use crate::scalar::btree::flat::FlatIndex;
    use crate::scalar::btree::{
        BTREE_PAGES_NAME, BTreeIndex, BTreeIndexPlugin, BTreeLookup, BTreePageKey,
        DEFAULT_BTREE_BATCH_SIZE, merge_metadata_files, part_lookup_file_path,
        part_page_data_file_path, train_btree_index,
    };
    use crate::scalar::lance_format::LanceIndexStore;
    use crate::scalar::registry::ScalarIndexPlugin;
    use crate::scalar::{IndexStore, SargableQuery, ScalarIndex};

    use super::{
        BTreeIndexState, BTreeIndexStateKey, MAX_PAGE_KEY_CHUNKS, PAGE_KEY_CHUNK_SIZE, PageKeySlots,
    };

    fn roundtrip_state(state: &BTreeIndexState) -> BTreeIndexState {
        let mut buf = Vec::new();
        state
            .serialize(&mut CacheEntryWriter::new(&mut buf))
            .unwrap();
        let data = bytes::Bytes::from(buf);
        let mut reader = CacheEntryReader::new(&data, 0, BTreeIndexState::CURRENT_VERSION);
        BTreeIndexState::deserialize(&mut reader).unwrap()
    }

    #[derive(Debug)]
    struct BindingCountingStore {
        inner: Arc<dyn IndexStore>,
        binding_id: Option<u64>,
        pins_local_files: bool,
        page_file_opens: Arc<AtomicUsize>,
    }

    impl BindingCountingStore {
        fn new(
            inner: Arc<dyn IndexStore>,
            binding_id: Option<u64>,
            pins_local_files: bool,
            page_file_opens: Arc<AtomicUsize>,
        ) -> Arc<Self> {
            Arc::new(Self {
                inner,
                binding_id,
                pins_local_files,
                page_file_opens,
            })
        }
    }

    impl DeepSizeOf for BindingCountingStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[lance_derive::async_trait]
    impl IndexStore for BindingCountingStore {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.clone(),
                binding_id: self.binding_id,
                pins_local_files: self.pins_local_files,
                page_file_opens: self.page_file_opens.clone(),
            })
        }

        fn is_same_storage_binding(&self, other: &dyn IndexStore) -> bool {
            let Some(binding_id) = self.binding_id else {
                return false;
            };
            other
                .as_any()
                .downcast_ref::<Self>()
                .is_some_and(|other| other.binding_id == Some(binding_id))
        }

        fn readers_may_pin_local_files(&self) -> bool {
            self.pins_local_files
        }

        fn can_cache_readers_in(&self, cache: &WeakLanceCache) -> bool {
            self.binding_id.is_some()
                && !self.pins_local_files
                && self.inner.can_cache_readers_in(cache)
        }

        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }

        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_priority(io_priority),
                binding_id: self.binding_id,
                pins_local_files: self.pins_local_files,
                page_file_opens: self.page_file_opens.clone(),
            })
        }

        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
                binding_id: self.binding_id,
                pins_local_files: self.pins_local_files,
                page_file_opens: self.page_file_opens.clone(),
            })
        }

        async fn new_index_file(
            &self,
            name: &str,
            schema: Arc<arrow_schema::Schema>,
        ) -> lance_core::Result<Box<dyn crate::scalar::IndexWriter>> {
            self.inner.new_index_file(name, schema).await
        }

        async fn open_index_file(
            &self,
            name: &str,
        ) -> lance_core::Result<Arc<dyn crate::scalar::IndexReader>> {
            if name == BTREE_PAGES_NAME {
                self.page_file_opens.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.open_index_file(name).await
        }

        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> lance_core::Result<crate::scalar::IndexFile> {
            self.inner.copy_index_file(name, dest_store).await
        }

        async fn rename_index_file(
            &self,
            name: &str,
            new_name: &str,
        ) -> lance_core::Result<crate::scalar::IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }

        async fn delete_index_file(&self, name: &str) -> lance_core::Result<()> {
            self.inner.delete_index_file(name).await
        }

        async fn list_files_with_sizes(&self) -> lance_core::Result<Vec<crate::scalar::IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    #[tokio::test]
    async fn test_btree_index_state_reuses_remote_page_reader_across_opens() {
        let storage = Arc::new(Storage::memory());
        let index_dir = Path::from("btree_remote_reader_reuse");
        let base_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            storage,
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));

        let stream = gen_batch()
            .col("value", array::step::<UInt64Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(100), BatchCount::from(5));
        train_btree_index(stream, base_store.as_ref(), 100, None, None)
            .await
            .unwrap();

        let binding_a_opens = Arc::new(AtomicUsize::new(0));
        let binding_b_opens = Arc::new(AtomicUsize::new(0));
        let store_a1: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_store.clone(), Some(1), false, binding_a_opens.clone());
        let store_a2: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_store.clone(), Some(1), false, binding_a_opens.clone());
        let store_b1: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_store.clone(), Some(2), false, binding_b_opens.clone());
        let store_b2: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_store, Some(2), false, binding_b_opens.clone());

        let cache = LanceCache::with_capacity(64 * 1024 * 1024);

        let open = |store: Arc<dyn IndexStore>| {
            let cache = cache.clone();
            async move {
                let load_store = store.clone();
                let load_cache = cache.clone();
                BTreeIndexPlugin
                    .get_or_insert_in_cache(
                        store,
                        None,
                        &cache,
                        Box::pin(async move {
                            Ok(BTreeIndex::load(load_store, None, &load_cache, true).await?
                                as Arc<dyn ScalarIndex>)
                        }),
                    )
                    .await
                    .unwrap()
            }
        };

        // First open caches BTreeIndexState and caches the opened remote reader in index_cache.
        let opened_a1 = open(store_a1).await;
        let btree_a1 = opened_a1.as_any().downcast_ref::<BTreeIndex>().unwrap();
        assert!(btree_a1.regular_u64_pages.is_some());
        let res1 = opened_a1
            .search(
                &SargableQuery::Equals(ScalarValue::UInt64(Some(10))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(res1.row_addrs().len(), Some(1));
        assert_eq!(binding_a_opens.load(Ordering::SeqCst), 1);

        // Warm open with the same storage binding reuses page_keys, regular_u64_pages,
        // and the cached remote page reader (searching a different page does not reopen).
        let opened_a2 = open(store_a2).await;
        let btree_a2 = opened_a2.as_any().downcast_ref::<BTreeIndex>().unwrap();
        assert!(Arc::ptr_eq(&btree_a1.page_keys, &btree_a2.page_keys));
        assert!(btree_a2.regular_u64_pages.is_some());
        let reader_a1 = btree_a1.page_reader().get().await.unwrap();
        let reader_a2 = btree_a2.page_reader().get().await.unwrap();
        assert!(Arc::ptr_eq(&reader_a1, &reader_a2));

        let res2 = opened_a2
            .search(
                &SargableQuery::Equals(ScalarValue::UInt64(Some(250))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(res2.row_addrs().len(), Some(1));
        assert_eq!(
            binding_a_opens.load(Ordering::SeqCst),
            1,
            "warm open with same storage binding must reuse cached page_data.lance reader"
        );

        // Storage binding / credential rotation replaces the cached reader rather than
        // reading through the old store.
        let opened_b1 = open(store_b1).await;
        let btree_b1 = opened_b1.as_any().downcast_ref::<BTreeIndex>().unwrap();
        assert!(Arc::ptr_eq(&btree_a1.page_keys, &btree_b1.page_keys));
        let res3 = opened_b1
            .search(
                &SargableQuery::Equals(ScalarValue::UInt64(Some(350))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(res3.row_addrs().len(), Some(1));
        assert_eq!(binding_a_opens.load(Ordering::SeqCst), 1);
        assert_eq!(
            binding_b_opens.load(Ordering::SeqCst),
            1,
            "rotated storage binding must open page_data.lance through the new store"
        );
        let reader_b1 = btree_b1.page_reader().get().await.unwrap();
        assert!(!Arc::ptr_eq(&reader_a1, &reader_b1));

        // Subsequent warm opens on the rotated binding reuse the new reader.
        let opened_b2 = open(store_b2).await;
        let btree_b2 = opened_b2.as_any().downcast_ref::<BTreeIndex>().unwrap();
        let reader_b2 = btree_b2.page_reader().get().await.unwrap();
        assert!(Arc::ptr_eq(&reader_b1, &reader_b2));
        let res4 = opened_b2
            .search(
                &SargableQuery::Equals(ScalarValue::UInt64(Some(450))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(res4.row_addrs().len(), Some(1));
        assert_eq!(binding_b_opens.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_page_reader_cache_skips_local_unbound_budgeted_and_prioritized_stores() {
        let storage = Arc::new(Storage::memory());
        let base_store = Arc::new(LanceIndexStore::new(
            storage,
            Path::from("btree_local_and_unbound_readers"),
            Arc::new(LanceCache::no_cache()),
        ));
        let base_dyn: Arc<dyn IndexStore> = base_store.clone();

        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(100), BatchCount::from(2));
        train_btree_index(stream, base_store.as_ref(), 100, None, None)
            .await
            .unwrap();

        let cache = LanceCache::with_capacity(64 * 1024 * 1024);

        // Local stores (readers_may_pin_local_files == true) must not cache readers.
        let local_opens = Arc::new(AtomicUsize::new(0));
        let local_store: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_dyn.clone(), Some(1), true, local_opens.clone());
        let local_index = BTreeIndex::load(local_store.clone(), None, &cache, true)
            .await
            .unwrap();
        let local_state = BTreeIndexState::from_index(local_index.as_ref()).unwrap();
        let local_reconstructed = local_state.reconstruct(local_store, &cache, None).unwrap();
        let local_btree = local_reconstructed
            .as_any()
            .downcast_ref::<BTreeIndex>()
            .unwrap();
        let r1 = local_btree.page_reader().get().await.unwrap();
        let r2 = local_btree.page_reader().get().await.unwrap();
        assert!(!Arc::ptr_eq(&r1, &r2));
        assert_eq!(local_opens.load(Ordering::SeqCst), 2);

        // Stores that do not opt into is_same_storage_binding must not cache readers.
        let unbound_opens = Arc::new(AtomicUsize::new(0));
        let unbound_store_1: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_dyn.clone(), None, false, unbound_opens.clone());
        let unbound_store_2: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_dyn.clone(), None, false, unbound_opens.clone());
        let u1 = local_state
            .reconstruct(unbound_store_1, &cache, None)
            .unwrap();
        let u2 = local_state
            .reconstruct(unbound_store_2, &cache, None)
            .unwrap();
        let ur1 = u1
            .as_any()
            .downcast_ref::<BTreeIndex>()
            .unwrap()
            .page_reader()
            .get()
            .await
            .unwrap();
        let ur2 = u2
            .as_any()
            .downcast_ref::<BTreeIndex>()
            .unwrap()
            .page_reader()
            .get()
            .await
            .unwrap();
        assert!(!Arc::ptr_eq(&ur1, &ur2));
        assert_eq!(unbound_opens.load(Ordering::SeqCst), 2);

        // Stores scoped by with_io_buffer_size or non-default with_io_priority must neither
        // reuse the default cached reader nor poison the cache for default-scoped stores.
        let budgeted = base_dyn.with_io_buffer_size(64 * 1024);
        let prioritized = base_dyn.with_io_priority(7);
        let b_idx = local_state.reconstruct(budgeted, &cache, None).unwrap();
        let p_idx = local_state.reconstruct(prioritized, &cache, None).unwrap();
        let d_idx_1 = local_state
            .reconstruct(base_dyn.clone(), &cache, None)
            .unwrap();
        let d_idx_2 = local_state
            .reconstruct(base_dyn.clone(), &cache, None)
            .unwrap();
        let b_reader = b_idx
            .as_any()
            .downcast_ref::<BTreeIndex>()
            .unwrap()
            .page_reader()
            .get()
            .await
            .unwrap();
        let p_reader = p_idx
            .as_any()
            .downcast_ref::<BTreeIndex>()
            .unwrap()
            .page_reader()
            .get()
            .await
            .unwrap();
        let d_reader_1 = d_idx_1
            .as_any()
            .downcast_ref::<BTreeIndex>()
            .unwrap()
            .page_reader()
            .get()
            .await
            .unwrap();
        let d_reader_2 = d_idx_2
            .as_any()
            .downcast_ref::<BTreeIndex>()
            .unwrap()
            .page_reader()
            .get()
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&d_reader_1, &d_reader_2));
        assert!(!Arc::ptr_eq(&b_reader, &d_reader_1));
        assert!(!Arc::ptr_eq(&p_reader, &d_reader_1));

        // A deserialized state reuses cached remote readers via index_cache.
        let remote_cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let remote_opens = Arc::new(AtomicUsize::new(0));
        let remote_1: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_dyn.clone(), Some(7), false, remote_opens.clone());
        let remote_2: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_dyn, Some(7), false, remote_opens.clone());
        let restored = roundtrip_state(&local_state);
        let idx1 = restored.reconstruct(remote_1, &remote_cache, None).unwrap();
        let idx2 = restored.reconstruct(remote_2, &remote_cache, None).unwrap();
        let reader1 = idx1
            .as_any()
            .downcast_ref::<BTreeIndex>()
            .unwrap()
            .page_reader()
            .get()
            .await
            .unwrap();
        let reader2 = idx2
            .as_any()
            .downcast_ref::<BTreeIndex>()
            .unwrap()
            .page_reader()
            .get()
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&reader1, &reader2));
        assert_eq!(remote_opens.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_remote_partition_readers_are_weighted_and_bounded_by_index_cache() {
        #[derive(Debug)]
        struct MetadataKey(Path);
        impl CacheKey for MetadataKey {
            type ValueType = CachedFileMetadata;
            fn key(&self) -> std::borrow::Cow<'_, str> {
                self.0.as_ref().into()
            }
            fn type_name() -> &'static str {
                "IndexFileMetadata"
            }
            fn schema() -> CacheKeySchema {
                CacheKeySchema::new("lance.scalar.lance-format.index-file-metadata-key", 1)
            }
            fn write_key(&self, builder: &mut KeyBuilder) {
                builder.write_str(self.0.as_ref());
            }
        }

        const PARTS: u32 = 32;
        // Use Quick for the ownership check because Moka can defer dropping
        // invalidated entries even after the cache is dropped.
        let index_cache =
            LanceCache::with_backend(Arc::new(QuickCacheBackend::with_shared_capacity(64 << 20)));
        let metadata_cache = Arc::new(LanceCache::with_backend(Arc::new(
            QuickCacheBackend::with_capacity(64 << 20),
        )));
        let storage = Arc::new(Storage::memory());
        let store = Arc::new(LanceIndexStore::new(
            storage.clone(),
            Path::default(),
            metadata_cache.clone(),
        ));
        for part in 0..PARTS {
            let input = gen_batch()
                .col(
                    "value",
                    array::step_custom::<Int32Type>((part * 2) as i32, 1),
                )
                .col(
                    "_rowaddr",
                    array::step_custom::<UInt64Type>((part * 2) as u64, 1),
                )
                .into_df_stream(RowCount::from(2), BatchCount::from(1));
            train_btree_index(input, store.as_ref(), 2, None, Some(part))
                .await
                .unwrap();
        }
        let page_files: Vec<_> = (0..PARTS)
            .map(|p| part_page_data_file_path((p as u64) << 32))
            .collect();
        let lookup_files: Vec<_> = (0..PARTS)
            .map(|p| part_lookup_file_path((p as u64) << 32))
            .collect();
        merge_metadata_files(
            store.as_ref(),
            &page_files,
            &lookup_files,
            Some(1),
            noop_progress(),
        )
        .await
        .unwrap();

        // With a large index cache, partition readers have their own weighted
        // entries, and file metadata is released while BTreeIndexState stays alive.
        let index = BTreeIndex::load(store.clone(), None, &index_cache, true)
            .await
            .unwrap();
        BTreeIndexPlugin
            .put_in_cache(store.clone(), &index_cache, index.clone())
            .await
            .unwrap();
        let state = index_cache.get_with_key(&BTreeIndexStateKey).await.unwrap();
        let state_size_before = state.deep_size_of();
        let cache_bytes_before = index_cache.size_bytes().await;

        metadata_cache.clear().await;
        let result = index
            .search(
                &SargableQuery::Range(Bound::Unbounded, Bound::Unbounded),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(result.row_addrs().len(), Some((PARTS * 2) as u64));

        let mut weak_metadata = Vec::new();
        let mut total_metadata_bytes = 0usize;
        for file in &page_files {
            let metadata = store
                .scoped_metadata_cache()
                .get_with_key(&MetadataKey(Path::from(file.as_str())))
                .await
                .unwrap();
            total_metadata_bytes += metadata.deep_size_of();
            weak_metadata.push(Arc::downgrade(&metadata));
        }
        assert_eq!(state.deep_size_of(), state_size_before);
        let cache_bytes_after = index_cache.size_bytes().await;
        assert!(
            cache_bytes_after >= cache_bytes_before + total_metadata_bytes,
            "index_cache weight ({cache_bytes_after}) must account for cached partition readers (>= {})",
            cache_bytes_before + total_metadata_bytes
        );

        drop(index);
        drop(result);
        index_cache.clear().await;
        metadata_cache.clear().await;
        assert_eq!(index_cache.size_bytes().await, 0);
        drop(index_cache);
        drop(store);
        drop(metadata_cache);
        let retained_after_drop = weak_metadata
            .iter()
            .filter(|weak| weak.upgrade().is_some())
            .count();
        assert_eq!(
            retained_after_drop, 0,
            "partition metadata must be released while BTreeIndexState is still alive"
        );
        // Keep `state` alive across the assertion to prove it holds no readers.
        assert_eq!(state.deep_size_of(), state_size_before);

        // A small Moka index cache must stay within its budget across all partitions.
        let small_budget = (total_metadata_bytes / 4).max(4096);
        let small_cache = LanceCache::with_capacity(small_budget);
        let store = Arc::new(LanceIndexStore::new(
            storage,
            Path::default(),
            Arc::new(LanceCache::with_capacity(64 << 20)),
        ));
        let small_index = BTreeIndex::load(store, None, &small_cache, true)
            .await
            .unwrap();
        let result = small_index
            .search(
                &SargableQuery::Range(Bound::Unbounded, Bound::Unbounded),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(result.row_addrs().len(), Some((PARTS * 2) as u64));
        drop(small_index);
        drop(result);
        let used = small_cache.size_bytes().await;
        assert!(
            used <= small_budget,
            "small index_cache ({used} bytes) must stay within budget ({small_budget} bytes)"
        );
    }

    #[tokio::test]
    async fn test_shared_metadata_and_index_cache_does_not_create_arc_cycle() {
        #[derive(Debug)]
        struct SentinelVal;
        impl DeepSizeOf for SentinelVal {
            fn deep_size_of_children(&self, _: &mut lance_core::deepsize::Context) -> usize {
                0
            }
        }
        struct SentinelKey;
        impl CacheKey for SentinelKey {
            type ValueType = SentinelVal;
            fn key(&self) -> std::borrow::Cow<'_, str> {
                "sentinel".into()
            }
            fn type_name() -> &'static str {
                "SentinelVal"
            }
        }

        let weak_sentinel;
        {
            let shared_cache = Arc::new(LanceCache::with_capacity(64 << 20));
            let sentinel = Arc::new(SentinelVal);
            weak_sentinel = Arc::downgrade(&sentinel);
            shared_cache.insert_with_key(&SentinelKey, sentinel).await;

            let store = Arc::new(LanceIndexStore::new(
                Arc::new(Storage::memory()),
                Path::from("btree_shared_cache_no_cycle"),
                shared_cache.clone(),
            ));
            let stream = gen_batch()
                .col("value", array::step::<Int32Type>())
                .col("_rowaddr", array::step::<UInt64Type>())
                .into_df_stream(RowCount::from(100), BatchCount::from(2));
            train_btree_index(stream, store.as_ref(), 100, None, None)
                .await
                .unwrap();

            let index = BTreeIndex::load(store.clone(), None, &shared_cache, true)
                .await
                .unwrap();
            BTreeIndexPlugin
                .put_in_cache(store, &shared_cache, index.clone())
                .await
                .unwrap();
            let _ = index
                .search(
                    &SargableQuery::Equals(ScalarValue::Int32(Some(10))),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap();
        }
        assert!(
            weak_sentinel.upgrade().is_none(),
            "sharing one LanceCache between metadata_cache and index_cache must not leak via Arc cycle"
        );
    }

    #[tokio::test]
    async fn test_page_key_slots_lazy_chunks_sparse_edge_cases_and_concurrency() {
        let cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let weak_cache = WeakLanceCache::from(&cache);
        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::memory()),
            Path::from("btree_page_key_slots"),
            Arc::new(LanceCache::no_cache()),
        ));

        // 0-page (empty) BTree directory.
        let empty_batch = record_batch!(
            ("min", Int32, Vec::<i32>::new()),
            ("max", Int32, Vec::<i32>::new()),
            ("null_count", UInt32, Vec::<u32>::new()),
            ("page_idx", UInt32, Vec::<u32>::new())
        )
        .unwrap();
        let empty_lookup = Arc::new(BTreeLookup::try_new(empty_batch).unwrap());
        assert!(empty_lookup.has_consecutive_page_numbers);
        let empty_slots = PageKeySlots::from_consecutive(0);
        assert!(empty_slots.get_or_prepare(0, &weak_cache).is_err());
        assert!(PageKeySlots::max_deep_size(&empty_lookup) > 0);

        // Consecutive page numbers: only touched chunks are allocated.
        let total_pages = (MAX_PAGE_KEY_CHUNKS + 2) * PAGE_KEY_CHUNK_SIZE;
        let mins = Int32Array::from_iter_values(0..total_pages as i32);
        let maxs = Int32Array::from_iter_values(0..total_pages as i32);
        let nulls = UInt32Array::from(vec![0u32; total_pages]);
        let page_ids = UInt32Array::from_iter_values(0..total_pages as u32);
        let batch = RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("min", arrow_schema::DataType::Int32, true),
                arrow_schema::Field::new("max", arrow_schema::DataType::Int32, true),
                arrow_schema::Field::new("null_count", arrow_schema::DataType::UInt32, false),
                arrow_schema::Field::new("page_idx", arrow_schema::DataType::UInt32, false),
            ])),
            vec![
                Arc::new(mins),
                Arc::new(maxs),
                Arc::new(nulls),
                Arc::new(page_ids),
            ],
        )
        .unwrap();
        let lookup = Arc::new(BTreeLookup::try_new(batch).unwrap());
        assert!(lookup.has_consecutive_page_numbers);

        let state = BTreeIndexState::new(lookup, DEFAULT_BTREE_BATCH_SIZE, None, true);
        let charged_before = state.deep_size_of();
        let reconstructed = state.reconstruct(store, &cache, None).unwrap();
        let btree = reconstructed.as_any().downcast_ref::<BTreeIndex>().unwrap();

        // Single probe allocates only chunk 0, not the rest of the directory.
        assert!(btree.page_cache_key(5).unwrap().is_some());
        let slots = btree.page_keys.get().unwrap();
        assert_eq!(slots.allocated_chunks.load(Ordering::Relaxed), 1);
        assert!(slots.chunks[0].get().is_some());
        assert!(slots.chunks[1].get().is_none());
        assert_eq!(
            state.deep_size_of(),
            charged_before,
            "deep_size_of must stay stable as lazy page-key chunks initialize"
        );

        // Out-of-range page still errors.
        let err = btree.page_cache_key(total_pages as u32).unwrap_err();
        assert!(
            matches!(err, lance_core::Error::Internal { .. }),
            "expected Internal error, got {err:?}"
        );
        assert!(err.to_string().contains("BTree directory has no page"));

        // Multi-threaded race across the MAX_PAGE_KEY_CHUNKS boundary never exceeds
        // the cap or underflows allocated_chunks.
        let concurrent_slots = Arc::new(PageKeySlots::from_consecutive(total_pages));
        std::thread::scope(|scope| {
            for t in 0..8usize {
                let slots = concurrent_slots.clone();
                let weak = weak_cache.clone();
                scope.spawn(move || {
                    for chunk_idx in 0..(MAX_PAGE_KEY_CHUNKS + 2) {
                        let page_id =
                            ((chunk_idx + t) % (MAX_PAGE_KEY_CHUNKS + 2)) * PAGE_KEY_CHUNK_SIZE;
                        let _ = slots.get_or_prepare(page_id as u32, &weak).unwrap();
                    }
                });
            }
        });
        // Racing initializers can temporarily reserve multiple slots for one chunk,
        // leaving other chunks uncached even after the extra reservations are released.
        let initialized_chunks = || {
            concurrent_slots
                .chunks
                .iter()
                .filter(|chunk| chunk.get().is_some())
                .count()
        };
        let allocated = concurrent_slots.allocated_chunks.load(Ordering::Relaxed);
        assert!(allocated <= MAX_PAGE_KEY_CHUNKS);
        assert_eq!(allocated, initialized_chunks());

        // With no competing reservations, a second pass must fill the remaining capacity.
        for chunk_idx in 0..concurrent_slots.chunks.len() {
            let page_id = (chunk_idx * PAGE_KEY_CHUNK_SIZE) as u32;
            concurrent_slots
                .get_or_prepare(page_id, &weak_cache)
                .unwrap();
        }
        assert_eq!(initialized_chunks(), MAX_PAGE_KEY_CHUNKS);
        assert_eq!(
            concurrent_slots.allocated_chunks.load(Ordering::Relaxed),
            MAX_PAGE_KEY_CHUNKS
        );

        // Touching one page per chunk caps allocated chunks at MAX_PAGE_KEY_CHUNKS,
        // and pages beyond the cap fall back cleanly to BTreePageKey.
        for chunk_idx in 0..(MAX_PAGE_KEY_CHUNKS + 2) {
            let page_id = (chunk_idx * PAGE_KEY_CHUNK_SIZE) as u32;
            let key = btree.page_cache_key(page_id).unwrap();
            assert_eq!(key.is_some(), chunk_idx < MAX_PAGE_KEY_CHUNKS);
        }
        assert_eq!(
            slots.allocated_chunks.load(Ordering::Relaxed),
            MAX_PAGE_KEY_CHUNKS
        );

        let overflow_page = ((MAX_PAGE_KEY_CHUNKS + 1) * PAGE_KEY_CHUNK_SIZE) as u32;
        let flat = FlatIndex::try_new(
            record_batch!(("values", Int32, [42]), ("ids", UInt64, [7u64])).unwrap(),
        )
        .unwrap();
        cache
            .insert_with_key(
                &BTreePageKey {
                    page_number: overflow_page,
                },
                Arc::new(flat),
            )
            .await;
        assert!(
            btree
                .get_cached_page(overflow_page, &crate::metrics::NoOpMetricsCollector)
                .await
                .unwrap()
                .is_some(),
            "pages beyond the prepared-key chunk cap must still hit the page cache"
        );

        // Non-consecutive / unsorted / duplicate / u32::MAX page numbers use Sparse.
        let sparse_batch = record_batch!(
            ("min", Int32, [10, 20, 30, 40, 50]),
            ("max", Int32, [19, 29, 39, 49, 59]),
            ("null_count", UInt32, [0, 0, 0, 0, 0]),
            ("page_idx", UInt32, [20, 5, 20, 100, u32::MAX])
        )
        .unwrap();
        let sparse_lookup = Arc::new(BTreeLookup::try_new(sparse_batch).unwrap());
        assert!(!sparse_lookup.has_consecutive_page_numbers);
        let sparse_slots =
            PageKeySlots::from_sparse(sparse_lookup.page_numbers().unwrap().values());
        assert!(
            sparse_slots
                .get_or_prepare(5, &weak_cache)
                .unwrap()
                .is_some()
        );
        assert!(
            sparse_slots
                .get_or_prepare(20, &weak_cache)
                .unwrap()
                .is_some()
        );
        assert!(
            sparse_slots
                .get_or_prepare(100, &weak_cache)
                .unwrap()
                .is_some()
        );
        assert!(
            sparse_slots
                .get_or_prepare(u32::MAX, &weak_cache)
                .unwrap()
                .is_some()
        );
        assert!(sparse_slots.get_or_prepare(10, &weak_cache).is_err());
    }

    #[tokio::test]
    async fn test_legacy_v1_page_reader_stays_query_scoped() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../test_data/v0.18.2/index_no_details.lance/_indices/f1fc279b-59f2-4617-a3e7-057af5fee009",
        );
        let storage = Arc::new(Storage::memory());
        for name in ["page_lookup.lance", BTREE_PAGES_NAME] {
            let bytes = std::fs::read(fixture.join(name)).unwrap();
            storage.put(&Path::from(name), &bytes).await.unwrap();
        }

        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            storage,
            Path::default(),
            Arc::new(LanceCache::no_cache()),
        ));
        let index_cache = LanceCache::with_capacity(64 << 20);
        let index = BTreeIndex::load(store, None, &index_cache, true)
            .await
            .unwrap();
        let reader = index.page_reader().get().await.unwrap();
        assert!(reader.retained_size_bytes().is_none());
        assert!(
            reader
                .read_record_batch(0, index.batch_size)
                .await
                .unwrap()
                .num_rows()
                > 0
        );
        let weak_reader = Arc::downgrade(&reader);
        drop(reader);
        drop(index);
        assert!(
            weak_reader.upgrade().is_none(),
            "legacy v1 page reader must stay query scoped and not be retained in index_cache"
        );
        assert_eq!(index_cache.size_bytes().await, 0);
    }

    #[derive(Debug)]
    struct ControlledDelayStore {
        inner: Arc<dyn StorageBackend>,
        delay_lookup_head_until_page_get: bool,
        stall_page_gets: Arc<std::sync::atomic::AtomicBool>,
        page_get_started: Arc<tokio::sync::Notify>,
        page_get_started_count: Arc<AtomicUsize>,
        page_get_release: Arc<tokio::sync::Notify>,
        lookup_head_seen: Arc<AtomicUsize>,
        permits: Arc<tokio::sync::Semaphore>,
    }

    impl std::fmt::Display for ControlledDelayStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ControlledDelayStore")
        }
    }

    #[lance_derive::async_trait]
    impl StorageBackend for ControlledDelayStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> StorageResult<PutResult> {
            let _permit = self.permits.acquire().await.unwrap();
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            let _permit = self.permits.acquire().await.unwrap();
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
            let _permit = self.permits.acquire().await.unwrap();
            let is_lookup = location.filename() == Some("page_lookup.lance");
            let is_page = location.filename() == Some(BTREE_PAGES_NAME);
            if is_lookup && options.head {
                self.lookup_head_seen.fetch_add(1, Ordering::SeqCst);
                if self.delay_lookup_head_until_page_get
                    && self.stall_page_gets.load(Ordering::SeqCst)
                    && self.page_get_started_count.load(Ordering::SeqCst) == 0
                {
                    // Wait until the speculative `page_data.lance` GET has started and
                    // grabbed its permit before returning lookup HEAD.
                    let notified = self.page_get_started.notified();
                    if self.page_get_started_count.load(Ordering::SeqCst) == 0 {
                        notified.await;
                    }
                }
            }
            if is_page && !options.head {
                self.page_get_started_count.fetch_add(1, Ordering::SeqCst);
                self.page_get_started.notify_waiters();
                if self.stall_page_gets.load(Ordering::SeqCst) {
                    let notified = self.page_get_release.notified();
                    if self.stall_page_gets.load(Ordering::SeqCst) {
                        notified.await;
                    }
                }
            }
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[std::ops::Range<u64>],
        ) -> StorageResult<Vec<bytes::Bytes>> {
            let _permit = self.permits.acquire().await.unwrap();
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, StorageResult<Path>>,
        ) -> futures::stream::BoxStream<'static, StorageResult<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            opts: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, opts).await
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
            let _permit = self.permits.acquire().await.unwrap();
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()> {
            let _permit = self.permits.acquire().await.unwrap();
            self.inner.copy_opts(from, to, opts).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: RenameOptions,
        ) -> StorageResult<()> {
            let _permit = self.permits.acquire().await.unwrap();
            self.inner.rename_opts(from, to, opts).await
        }
    }

    #[derive(Debug)]
    struct LimitControlledWrapper {
        delay_lookup_head_until_page_get: bool,
        stall_page_gets: Arc<std::sync::atomic::AtomicBool>,
        page_get_started: Arc<tokio::sync::Notify>,
        page_get_started_count: Arc<AtomicUsize>,
        page_get_release: Arc<tokio::sync::Notify>,
        lookup_head_seen: Arc<AtomicUsize>,
        max_permits: usize,
    }

    impl BackendWrapper for LimitControlledWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            Arc::new(ControlledDelayStore {
                inner: original,
                delay_lookup_head_until_page_get: self.delay_lookup_head_until_page_get,
                stall_page_gets: self.stall_page_gets.clone(),
                page_get_started: self.page_get_started.clone(),
                page_get_started_count: self.page_get_started_count.clone(),
                page_get_release: self.page_get_release.clone(),
                lookup_head_seen: self.lookup_head_seen.clone(),
                permits: Arc::new(tokio::sync::Semaphore::new(self.max_permits)),
            })
        }
    }

    #[derive(Debug)]
    struct CountingStorage {
        inner: Arc<dyn StorageBackend>,
        page_gets: Arc<AtomicUsize>,
    }

    impl std::fmt::Display for CountingStorage {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "CountingStorage")
        }
    }

    #[lance_derive::async_trait]
    impl StorageBackend for CountingStorage {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> StorageResult<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
            if location.filename() == Some(BTREE_PAGES_NAME) && !options.head {
                self.page_gets.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[std::ops::Range<u64>],
        ) -> StorageResult<Vec<bytes::Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, StorageResult<Path>>,
        ) -> futures::stream::BoxStream<'static, StorageResult<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            opts: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, opts).await
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()> {
            self.inner.copy_opts(from, to, opts).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: RenameOptions,
        ) -> StorageResult<()> {
            self.inner.rename_opts(from, to, opts).await
        }
    }

    #[derive(Debug)]
    struct PageGetCountingWrapper(Arc<AtomicUsize>);

    impl BackendWrapper for PageGetCountingWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            Arc::new(CountingStorage {
                inner: original,
                page_gets: self.0.clone(),
            })
        }
    }

    fn wrap_counting(mut os: Storage) -> (Arc<Storage>, Arc<AtomicUsize>) {
        let counter = Arc::new(AtomicUsize::new(0));
        os.apply_wrapper(&PageGetCountingWrapper(counter.clone()));
        (Arc::new(os), counter)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_btree_prefetch_limit_store_stalled_chunked_tail_and_v1() {
        // Share the fixture bytes, but give each scenario its own one-shot I/O limit.
        let backend = memory_backend();
        let new_store = || {
            let mut store = Storage::memory();
            store.apply_wrapper(&TestBackendWrapper::new(|_| backend.clone()));
            store
        };

        // Build a > 2 MiB `page_data.lance` so `block_size = 2 MiB` triggers parallel
        // chunked `read_tail` (two 1 MiB chunks) when `file_sizes` is empty.
        let backing_os = Arc::new(new_store());
        let valid_dir = Path::from("limit_store_valid");
        let build_store = LanceIndexStore::new(
            backing_os.clone(),
            valid_dir.clone(),
            Arc::new(LanceCache::no_cache()),
        );
        let values: Vec<String> = (0..18_000u32)
            .map(|i| format!("key-{i:08}-{}", "x".repeat(120)))
            .collect();
        let ids: Vec<u64> = (0..18_000u64).collect();
        let batch = arrow_array::RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("value", arrow_schema::DataType::Utf8, false),
                arrow_schema::Field::new("_rowaddr", arrow_schema::DataType::UInt64, false),
            ])),
            vec![
                Arc::new(arrow_array::StringArray::from(values)),
                Arc::new(arrow_array::UInt64Array::from(ids)),
            ],
        )
        .unwrap();
        let input = Box::pin(
            datafusion_physical_plan::stream::RecordBatchStreamAdapter::new(
                batch.schema(),
                futures::stream::iter([Ok(batch)]),
            ),
        );
        train_btree_index(input, &build_store, 1024, None, None)
            .await
            .unwrap();
        let page_size = backing_os
            .size(&valid_dir.clone().join(BTREE_PAGES_NAME))
            .await
            .unwrap();
        assert!(
            page_size > 2 * 1024 * 1024,
            "fixture page_data.lance must exceed 2 MiB to exercise chunked read_tail, got {page_size}"
        );

        // Also build an invalid lookup (`batch_size = 0`) paired with the same > 2 MiB page_data.lance.
        let invalid_dir = Path::from("limit_store_invalid");
        let invalid_schema = Arc::new(
            arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("min", arrow_schema::DataType::Int32, true),
                arrow_schema::Field::new("max", arrow_schema::DataType::Int32, true),
                arrow_schema::Field::new("null_count", arrow_schema::DataType::UInt32, false),
                arrow_schema::Field::new("page_idx", arrow_schema::DataType::UInt32, false),
            ])
            .with_metadata(std::collections::HashMap::from([(
                "batch_size".to_string(),
                "0".to_string(),
            )])),
        );
        let invalid_store = LanceIndexStore::new(
            backing_os.clone(),
            invalid_dir.clone(),
            Arc::new(LanceCache::no_cache()),
        );
        let mut bad_writer = invalid_store
            .new_index_file("page_lookup.lance", invalid_schema.clone())
            .await
            .unwrap();
        bad_writer
            .write_record_batch(
                arrow_array::RecordBatch::try_new(
                    invalid_schema,
                    vec![
                        Arc::new(arrow_array::Int32Array::from(vec![Some(1)])),
                        Arc::new(arrow_array::Int32Array::from(vec![Some(10)])),
                        Arc::new(arrow_array::UInt32Array::from(vec![0u32])),
                        Arc::new(arrow_array::UInt32Array::from(vec![0u32])),
                    ],
                )
                .unwrap(),
            )
            .await
            .unwrap();
        bad_writer.finish().await.unwrap();
        let page_bytes = backing_os
            .read_one_all(&valid_dir.clone().join(BTREE_PAGES_NAME))
            .await
            .unwrap();
        backing_os
            .put(&invalid_dir.clone().join(BTREE_PAGES_NAME), &page_bytes)
            .await
            .unwrap();

        // Also stage the legacy V1 fixture.
        let v1_dir = Path::from("limit_store_v1");
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../test_data/v0.18.2/index_no_details.lance/_indices/f1fc279b-59f2-4617-a3e7-057af5fee009",
        );
        for name in ["page_lookup.lance", BTREE_PAGES_NAME] {
            let bytes = std::fs::read(fixture.join(name)).unwrap();
            backing_os
                .put(&v1_dir.clone().join(name), &bytes)
                .await
                .unwrap();
        }

        let make_limited_os = |io_parallelism: usize, delay_lookup_head: bool| {
            let stall_page_gets = Arc::new(std::sync::atomic::AtomicBool::new(true));
            let page_get_started = Arc::new(tokio::sync::Notify::new());
            let page_get_started_count = Arc::new(AtomicUsize::new(0));
            let page_get_release = Arc::new(tokio::sync::Notify::new());
            let lookup_head_seen = Arc::new(AtomicUsize::new(0));
            let wrapper = LimitControlledWrapper {
                delay_lookup_head_until_page_get: delay_lookup_head,
                stall_page_gets: stall_page_gets.clone(),
                page_get_started,
                page_get_started_count: page_get_started_count.clone(),
                page_get_release: page_get_release.clone(),
                lookup_head_seen,
                max_permits: 2,
            };
            let mut os = new_store()
                .with_block_size(2 * 1024 * 1024)
                .with_io_parallelism(io_parallelism)
                .unwrap();
            os.apply_wrapper(&wrapper);
            (
                Arc::new(os),
                stall_page_gets,
                page_get_started_count,
                page_get_release,
            )
        };

        // (a) `io_parallelism = 2` + `LimitStore(2)` + `block_size = 2 MiB` + empty `file_sizes`:
        //     delayed lookup HEAD lets page_data.lance HEAD finish first and stall its chunked GET.
        //     Single-slot prefetch_scheduler + PermitGuardedReader keeps the 2nd LimitStore permit
        //     free so valid lookup, 4 concurrent opens, and back-to-back opens ALL return BEFORE unblock.
        let (os2, stall2, started2, release2) = make_limited_os(2, true);
        let store2 = Arc::new(LanceIndexStore::new(
            os2.clone(),
            valid_dir.clone(),
            Arc::new(LanceCache::with_capacity(64 << 20)),
        ));
        let index_cache = LanceCache::with_capacity(64 << 20);
        let idx = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            BTreeIndex::load(store2.clone(), None, &index_cache, true),
        )
        .await
        .expect("valid lookup must not deadlock on LimitStore(2) with stalled chunked page GET")
        .unwrap();
        assert_eq!(
            started2.load(Ordering::SeqCst),
            1,
            "isolated 1-slot prefetch must submit at most 1 stalled physical GET"
        );
        // `statistics()` and zero-page `eq_miss` succeed while page GET is still stalled!
        assert!(idx.statistics().is_ok());
        let miss = idx
            .search(
                &SargableQuery::Equals(ScalarValue::Utf8(Some("zzz-nonexistent".into()))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(miss.row_addrs().len(), Some(0));

        // 4 concurrent opens sharing `store2` AND 3 completely independent freshly constructed
        // `LanceIndexStore::new(os2.clone(), ...)` instances (modeling `open_index_store(..., None)`
        // after cancelling/dropping an earlier store while its stalled GET is still in flight)
        // must all share the same per-backend permit, skip speculation, and finish without deadlocking!
        let conc_futs = (0..4).map(|_| {
            let s = store2.clone();
            let c = index_cache.clone();
            async move { BTreeIndex::load(s, None, &c, true).await.unwrap() }
        });
        let conc_res = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            futures::future::join_all(conc_futs),
        )
        .await
        .expect("4 concurrent loads sharing store2 must complete while 1st prefetch is stalled");
        assert_eq!(conc_res.len(), 4);

        // Drop all references to `store2` and `idx`? Keep `idx` for later lazy search, and drop
        // a fresh store + construct brand-new independent `LanceIndexStore` instances on `os2`.
        let indep_futs = (0..3).map(|_| {
            let os = os2.clone();
            let dir = valid_dir.clone();
            async move {
                let fresh_store = Arc::new(LanceIndexStore::new(
                    os,
                    dir,
                    Arc::new(LanceCache::no_cache()),
                ));
                let fresh_cache = LanceCache::with_capacity(64 << 20);
                BTreeIndex::load(fresh_store, None, &fresh_cache, true)
                    .await
                    .unwrap()
            }
        });
        let indep_res = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            futures::future::join_all(indep_futs),
        )
        .await
        .expect("independent LanceIndexStore opens on shared os2 must not exhaust LimitStore(2)");
        assert_eq!(indep_res.len(), 3);
        assert_eq!(
            started2.load(Ordering::SeqCst),
            1,
            "per-backend prefetch_permits must prevent additional speculative GETs across independent LanceIndexStore instances while 1st GET is stalled"
        );

        // Even after dropping EVERY `LanceIndexStore` and `BTreeIndex` on `os2` (leaving ONLY the
        // stalled `PermitGuardedReader`'s `OwnedSemaphorePermit` keeping the semaphore alive), a
        // brand-new `LanceIndexStore::new` on `os2` must still see the held permit and avoid
        // issuing a 2nd speculative GET!
        drop(idx);
        drop(conc_res);
        drop(indep_res);
        drop(store2);
        let post_drop_store = Arc::new(LanceIndexStore::new(
            os2.clone(),
            valid_dir.clone(),
            Arc::new(LanceCache::with_capacity(64 << 20)),
        ));
        assert!(
            post_drop_store
                .prefetch_index_file(BTREE_PAGES_NAME)
                .await
                .unwrap()
                .is_none(),
            "per-backend semaphore must remain held after all LanceIndexStores are dropped while stalled GET is in flight"
        );
        let post_drop_idx = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            BTreeIndex::load(
                post_drop_store.clone(),
                None,
                &LanceCache::with_capacity(64 << 20),
                true,
            ),
        )
        .await
        .expect(
            "fresh LanceIndexStore after dropping original store must not deadlock LimitStore(2)",
        )
        .unwrap();
        assert!(post_drop_idx.statistics().is_ok());
        assert_eq!(started2.load(Ordering::SeqCst), 1);

        // Unblock the stalled GET -> verify the shared per-backend `prefetch_permits` semaphore
        // recovers cleanly for a brand-new independent `LanceIndexStore` on `os2`
        // (issuing a new `page_data.lance` GET), then verify cache seeding and lazy search succeed!
        stall2.store(false, Ordering::SeqCst);
        release2.notify_waiters();
        let mut recovered_reader = None;
        for _ in 0..200 {
            if let Some(reader) = post_drop_store
                .prefetch_index_file(BTREE_PAGES_NAME)
                .await
                .unwrap()
            {
                recovered_reader = Some(reader);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(
            recovered_reader.is_some(),
            "prefetch_permits semaphore must recover and allow a new speculative prefetch after stalled GET completes"
        );
        assert!(
            started2.load(Ordering::SeqCst) > 1,
            "recovered prefetch must execute a new physical page_data.lance GET, got {}",
            started2.load(Ordering::SeqCst)
        );
        let recovery_cache = LanceCache::with_capacity(64 << 20);
        let _ = BTreeIndex::load(post_drop_store.clone(), None, &recovery_cache, true)
            .await
            .unwrap();
        assert!(
            crate::scalar::btree::get_cached_page_reader(&recovery_cache, BTREE_PAGES_NAME)
                .await
                .is_some(),
            "post-recovery BTreeIndex::load must seed the prefetched page reader into index_cache"
        );

        let hit = post_drop_idx
            .search(
                &SargableQuery::Equals(ScalarValue::Utf8(Some(format!(
                    "key-00000042-{}",
                    "x".repeat(120)
                )))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(hit.row_addrs().len(), Some(1));

        // (b) Invalid `batch_size = 0` lookup on `LimitStore(2)` with stalled chunked page GET
        //     must return `Err` BEFORE unblocking the stalled page GET.
        let (os_bad, stall_bad, started_bad, release_bad) = make_limited_os(2, true);
        let store_bad: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            os_bad,
            invalid_dir,
            Arc::new(LanceCache::with_capacity(64 << 20)),
        ));
        let bad_err = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            BTreeIndex::load(store_bad, None, &LanceCache::with_capacity(64 << 20), true),
        )
        .await
        .expect("invalid batch_size lookup must return Err before stalled page GET unblocks")
        .unwrap_err();
        assert!(bad_err.to_string().contains("batch_size"), "{bad_err}");
        assert_eq!(started_bad.load(Ordering::SeqCst), 1);
        stall_bad.store(false, Ordering::SeqCst);
        release_bad.notify_waiters();

        // (c) `io_parallelism = 1` disables speculation completely (0 page_data.lance GETs).
        let (os1, _stall1, started1, _release1) = make_limited_os(1, false);
        let store1: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            os1,
            valid_dir.clone(),
            Arc::new(LanceCache::with_capacity(64 << 20)),
        ));
        let _idx1 = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            BTreeIndex::load(store1, None, &LanceCache::with_capacity(64 << 20), true),
        )
        .await
        .expect("io_parallelism = 1 must skip speculation and never stall")
        .unwrap();
        assert_eq!(started1.load(Ordering::SeqCst), 0);

        // (d) Legacy V1 fixture under `LimitStore(2)`: lookup completes while page GET is stalled,
        //     V1 is never cached in `index_cache`, and after unblock lazy search succeeds.
        let (os_v1, stall_v1, started_v1, release_v1) = make_limited_os(2, true);
        let store_v1: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            os_v1,
            v1_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        let v1_cache = LanceCache::with_capacity(64 << 20);
        let v1_idx = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            BTreeIndex::load(store_v1, None, &v1_cache, true),
        )
        .await
        .expect("legacy V1 load must not stall on LimitStore(2)")
        .unwrap();
        assert_eq!(started_v1.load(Ordering::SeqCst), 1);
        assert_eq!(v1_cache.size_bytes().await, 0);
        stall_v1.store(false, Ordering::SeqCst);
        release_v1.notify_waiters();
        let v1_reader = v1_idx.page_reader().get().await.unwrap();
        assert!(v1_reader.retained_size_bytes().is_none());
        assert!(
            v1_reader
                .read_record_batch(0, v1_idx.batch_size)
                .await
                .unwrap()
                .num_rows()
                > 0
        );
        assert_eq!(v1_cache.size_bytes().await, 0);
    }

    #[tokio::test]
    async fn test_btree_prefetch_small_reader_single_get_and_retained_bytes() {
        let (os, page_gets) = wrap_counting(
            Storage::memory()
                .with_block_size(256 * 1024)
                .with_io_parallelism(4)
                .unwrap(),
        );
        let dir = Path::from("small_reader_single_get");
        let build_store =
            LanceIndexStore::new(os.clone(), dir.clone(), Arc::new(LanceCache::no_cache()));
        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(100), BatchCount::from(2));
        train_btree_index(stream, &build_store, 100, None, None)
            .await
            .unwrap();
        let page_size = os.size(&dir.clone().join(BTREE_PAGES_NAME)).await.unwrap();
        assert!(page_size < 256 * 1024, "fixture must be a SmallReader file");

        let file_sizes = std::collections::HashMap::from([
            (
                "page_lookup.lance".to_string(),
                os.size(&dir.clone().join("page_lookup.lance"))
                    .await
                    .unwrap(),
            ),
            (BTREE_PAGES_NAME.to_string(), page_size),
        ]);

        // 1. Enabled cache via `single_flight_open`: 1 physical GET across load + first search,
        //    and `retained_size_bytes()` accounts for `SmallReader`'s whole-file buffer.
        let cache = LanceCache::with_capacity(64 << 20);
        let store_enabled: Arc<dyn IndexStore> = Arc::new(
            LanceIndexStore::new(
                os.clone(),
                dir.clone(),
                Arc::new(LanceCache::with_capacity(64 << 20)),
            )
            .with_file_sizes(file_sizes.clone()),
        );
        page_gets.store(0, Ordering::SeqCst);
        let s1 = store_enabled.clone();
        let c1 = cache.clone();
        let opened = BTreeIndexPlugin
            .get_or_insert_in_cache(
                store_enabled,
                None,
                &cache,
                Box::pin(async move {
                    Ok(BTreeIndex::load(s1, None, &c1, true).await? as Arc<dyn ScalarIndex>)
                }),
            )
            .await
            .unwrap();
        let cached_reader =
            super::super::page_reader::get_cached_page_reader(&cache, BTREE_PAGES_NAME)
                .await
                .expect("small page_data.lance prefetch must seed BTreePageReaderKey");
        assert!(
            cached_reader.retained_size_bytes().unwrap() >= page_size as usize,
            "retained_size_bytes must include SmallReader buffer"
        );
        assert!(cache.size_bytes().await >= page_size as usize);
        let res = opened
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(42))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(res.row_addrs().len(), Some(1));
        assert_eq!(
            page_gets.load(Ordering::SeqCst),
            1,
            "retained SmallReader prefetch must serve load + first search in exactly 1 physical GET"
        );

        // 2. Disabled cache (`no_cache()`): request-scoped prefetched SmallReader also serves
        //    load + first search in exactly 1 physical GET.
        let no_cache = LanceCache::no_cache();
        let store_nocache: Arc<dyn IndexStore> = Arc::new(
            LanceIndexStore::new(os.clone(), dir, Arc::new(LanceCache::no_cache()))
                .with_file_sizes(file_sizes),
        );
        page_gets.store(0, Ordering::SeqCst);
        let s2 = store_nocache.clone();
        let c2 = no_cache.clone();
        let opened_nc = BTreeIndexPlugin
            .get_or_insert_in_cache(
                store_nocache,
                None,
                &no_cache,
                Box::pin(async move {
                    Ok(BTreeIndex::load(s2, None, &c2, true).await? as Arc<dyn ScalarIndex>)
                }),
            )
            .await
            .unwrap();
        let res_nc = opened_nc
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(42))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(res_nc.row_addrs().len(), Some(1));
        assert_eq!(
            page_gets.load(Ordering::SeqCst),
            1,
            "no_cache SmallReader prefetch must serve load + first search in exactly 1 physical GET"
        );
    }

    #[test]
    fn test_btree_prefetch_runtime_without_time_driver() {
        // Explicitly omit `.enable_time()` to prove BTreeIndex::load never calls `tokio::time`.
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        rt.block_on(async {
            let os = Arc::new(Storage::memory().with_io_parallelism(4).unwrap());
            let dir = Path::from("no_time_driver");
            let store = Arc::new(LanceIndexStore::new(
                os.clone(),
                dir.clone(),
                Arc::new(LanceCache::with_capacity(64 << 20)),
            ));
            let stream = gen_batch()
                .col("value", array::step::<Int32Type>())
                .col("_rowaddr", array::step::<UInt64Type>())
                .into_df_stream(RowCount::from(64), BatchCount::from(2));
            train_btree_index(stream, store.as_ref(), 64, None, None)
                .await
                .unwrap();

            for cache in [LanceCache::with_capacity(64 << 20), LanceCache::no_cache()] {
                let idx = BTreeIndex::load(store.clone(), None, &cache, true)
                    .await
                    .unwrap();
                let res = idx
                    .search(
                        &SargableQuery::Equals(ScalarValue::Int32(Some(10))),
                        &NoOpMetricsCollector,
                    )
                    .await
                    .unwrap();
                assert_eq!(res.row_addrs().len(), Some(1));
            }
        });
    }

    #[tokio::test]
    async fn test_btree_prefetch_batch_remapping_eviction_and_v1_non_retention() {
        let (os, page_gets) = wrap_counting(Storage::memory().with_io_parallelism(4).unwrap());
        let dir = Path::from("batch_remapping_eviction");
        let build_store =
            LanceIndexStore::new(os.clone(), dir.clone(), Arc::new(LanceCache::no_cache()));
        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(100), BatchCount::from(2));
        train_btree_index(stream, &build_store, 100, None, None)
            .await
            .unwrap();

        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            os.clone(),
            dir,
            Arc::new(LanceCache::with_capacity(64 << 20)),
        ));
        let cache = LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(64 << 20)));
        let details =
            prost_types::Any::from_msg(&crate::pbold::BTreeIndexDetails::default()).unwrap();

        // Load through the real batch-remapping `single_flight_store_bound_open_with_snapshot` path.
        let load_store = store.clone();
        let load_cache = cache.clone();
        let load_details = details.clone();
        let opened = crate::scalar::registry::single_flight_store_bound_open_with_snapshot(
            store.clone(),
            &cache,
            Box::pin(async move {
                BTreeIndexPlugin
                    .load_index_with_remapping(
                        load_store,
                        &load_details,
                        crate::scalar::btree::BTREE_INDEX_VERSION,
                        None,
                        &load_cache,
                    )
                    .await
            }),
            |_| async { Ok(None) },
            |index| BTreeIndexPlugin.cache_snapshot(index),
        )
        .await
        .unwrap();

        let btree = opened.as_any().downcast_ref::<BTreeIndex>().unwrap();
        assert!(
            !btree.page_reader.is_initialized(),
            "enabled-cache BTreeIndex::load must NOT pre-populate index.page_reader on live-cached paths"
        );
        let seeded = super::super::page_reader::get_cached_page_reader(&cache, BTREE_PAGES_NAME)
            .await
            .expect("BTreePageReaderKey must be seeded");
        let weak_seeded = Arc::downgrade(&seeded);
        drop(seeded);

        // Evicting `index_cache` must drop the prefetched reader even while `opened` stays alive!
        cache.clear().await;
        assert!(
            weak_seeded.upgrade().is_none(),
            "evicting BTreePageReaderKey must drop prefetched reader while live BTreeIndex stays alive"
        );
        drop(opened);

        // Non-evicted path reuses the seeded reader on first search with 0 additional opens.
        let load_store2 = store.clone();
        let load_cache2 = cache.clone();
        page_gets.store(0, Ordering::SeqCst);
        let opened2 = crate::scalar::registry::single_flight_store_bound_open_with_snapshot(
            store.clone(),
            &cache,
            Box::pin(async move {
                BTreeIndexPlugin
                    .load_index_with_remapping(
                        load_store2,
                        &details,
                        crate::scalar::btree::BTREE_INDEX_VERSION,
                        None,
                        &load_cache2,
                    )
                    .await
            }),
            |_| async { Ok(None) },
            |index| BTreeIndexPlugin.cache_snapshot(index),
        )
        .await
        .unwrap();
        let res = opened2
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(10))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(res.row_addrs().len(), Some(1));
        assert_eq!(
            page_gets.load(Ordering::SeqCst),
            1,
            "batch-remapping path must reuse seeded reader without reopening page_data.lance"
        );

        // Legacy V1 fixture on the batch-remapping path must NEVER be retained in `index_cache`
        // or pre-populated into `index.page_reader`.
        let v1_dir = Path::from("batch_remapping_v1");
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../test_data/v0.18.2/index_no_details.lance/_indices/f1fc279b-59f2-4617-a3e7-057af5fee009",
        );
        for name in ["page_lookup.lance", BTREE_PAGES_NAME] {
            let bytes = std::fs::read(fixture.join(name)).unwrap();
            os.put(&v1_dir.clone().join(name), &bytes).await.unwrap();
        }
        let v1_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            os,
            v1_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        let v1_cache = LanceCache::with_capacity(64 << 20);
        let v1_load_store = v1_store.clone();
        let v1_load_cache = v1_cache.clone();
        let v1_details =
            prost_types::Any::from_msg(&crate::pbold::BTreeIndexDetails::default()).unwrap();
        let v1_opened = crate::scalar::registry::single_flight_store_bound_open_with_snapshot(
            v1_store,
            &v1_cache,
            Box::pin(async move {
                BTreeIndexPlugin
                    .load_index_with_remapping(
                        v1_load_store,
                        &v1_details,
                        crate::scalar::btree::BTREE_INDEX_VERSION,
                        None,
                        &v1_load_cache,
                    )
                    .await
            }),
            |_| async { Ok(None) },
            |index| BTreeIndexPlugin.cache_snapshot(index),
        )
        .await
        .unwrap();
        let v1_btree = v1_opened.as_any().downcast_ref::<BTreeIndex>().unwrap();
        assert!(!v1_btree.page_reader.is_initialized());
        assert!(
            super::super::page_reader::get_cached_page_reader(&v1_cache, BTREE_PAGES_NAME)
                .await
                .is_none(),
            "legacy V1 page reader must never be retained in index_cache on batch-remapping path"
        );
    }

    #[tokio::test]
    async fn test_btree_prefetch_eligibility_matrix() {
        let (os, page_gets) = wrap_counting(Storage::memory().with_io_parallelism(4).unwrap());
        let dir = Path::from("eligibility_matrix");
        let base = LanceIndexStore::new(
            os.clone(),
            dir.clone(),
            Arc::new(LanceCache::with_capacity(64 << 20)),
        );
        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(100), BatchCount::from(2));
        train_btree_index(stream, &base, 100, None, None)
            .await
            .unwrap();

        let enabled = LanceCache::with_capacity(64 << 20);
        let no_cache = LanceCache::no_cache();

        // 1. Excluded stores under BOTH enabled cache and `no_cache()`: 0 page_data.lance GETs on load.
        let budgeted: Arc<dyn IndexStore> = base.with_io_buffer_size(64 * 1024);
        let prioritized: Arc<dyn IndexStore> = base.with_io_priority(7);
        let shared_cache = Arc::new(LanceCache::with_capacity(64 << 20));
        let shared_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            os.clone(),
            dir.clone(),
            shared_cache.clone(),
        ));
        let wrapper_opens = Arc::new(AtomicUsize::new(0));
        let custom_wrapper: Arc<dyn IndexStore> = BindingCountingStore::new(
            Arc::new(base.clone()),
            Some(99),
            false,
            wrapper_opens.clone(),
        );
        let lookup_size = os.size(&dir.child("page_lookup.lance")).await.unwrap();
        let omitted_files: Arc<dyn IndexStore> = Arc::new(base.clone().with_file_sizes(
            std::collections::HashMap::from([("page_lookup.lance".to_string(), lookup_size)]),
        ));

        for (label, store, cache) in [
            ("budgeted+enabled", budgeted.clone(), &enabled),
            ("budgeted+nocache", budgeted, &no_cache),
            ("prioritized+enabled", prioritized.clone(), &enabled),
            ("prioritized+nocache", prioritized, &no_cache),
            ("shared_backend", shared_store, shared_cache.as_ref()),
            ("custom_wrapper+enabled", custom_wrapper.clone(), &enabled),
            ("custom_wrapper+nocache", custom_wrapper, &no_cache),
            (
                "file_sizes_omits_pages+enabled",
                omitted_files.clone(),
                &enabled,
            ),
            ("file_sizes_omits_pages+nocache", omitted_files, &no_cache),
        ] {
            page_gets.store(0, Ordering::SeqCst);
            let _ = BTreeIndex::load(store, None, cache, true).await.unwrap();
            assert_eq!(
                page_gets.load(Ordering::SeqCst),
                0,
                "{label} must NOT speculatively read page_data.lance during load"
            );
        }
        assert_eq!(wrapper_opens.load(Ordering::SeqCst), 0);

        // 2. Local Storage::local() under both enabled cache and `no_cache()`: 0 prefetch opens.
        let tmp = lance_core::utils::tempfile::TempObjDir::default();
        let (local_os, local_page_gets) = wrap_counting(Storage::local());
        let local_store = Arc::new(LanceIndexStore::new(
            local_os,
            tmp.as_ref().clone(),
            Arc::new(LanceCache::with_capacity(64 << 20)),
        ));
        let local_stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(100), BatchCount::from(2));
        train_btree_index(local_stream, local_store.as_ref(), 100, None, None)
            .await
            .unwrap();
        for cache in [&enabled, &no_cache] {
            local_page_gets.store(0, Ordering::SeqCst);
            let _ = BTreeIndex::load(local_store.clone(), None, cache, true)
                .await
                .unwrap();
            assert_eq!(
                local_page_gets.load(Ordering::SeqCst),
                0,
                "local store must never prefetch page_data.lance"
            );
        }

        // 3. Direct `BTreeIndex::load` when `BTreePageReaderKey` is already warm does 0 extra GETs.
        let fresh_cache = LanceCache::with_capacity(64 << 20);
        let remote_store: Arc<dyn IndexStore> = Arc::new(base);
        let _first = BTreeIndex::load(remote_store.clone(), None, &fresh_cache, true)
            .await
            .unwrap();
        assert!(
            super::super::page_reader::get_cached_page_reader(&fresh_cache, BTREE_PAGES_NAME)
                .await
                .is_some()
        );
        page_gets.store(0, Ordering::SeqCst);
        let _second = BTreeIndex::load(remote_store, None, &fresh_cache, true)
            .await
            .unwrap();
        assert_eq!(
            page_gets.load(Ordering::SeqCst),
            0,
            "warm BTreePageReaderKey must skip speculative page_data.lance GET"
        );
    }

    #[tokio::test]
    async fn test_btree_speculative_prefetch_io_stats_exact_and_unbound() {
        use crate::metrics::MetricsCollector;
        use lance_io::scheduler::IoStats;

        struct IoOnlyMetrics {
            io_stats: IoStats,
        }

        impl MetricsCollector for IoOnlyMetrics {
            fn record_parts_loaded(&self, _num_parts: usize) {}
            fn record_index_loads(&self, _num_indexes: usize) {}
            fn record_comparisons(&self, _num_comparisons: usize) {}
            fn io_stats(&self) -> Option<IoStats> {
                Some(self.io_stats.clone())
            }
        }

        #[derive(Debug)]
        struct IoCountingStorage {
            inner: Arc<dyn StorageBackend>,
            read_iops: Arc<std::sync::atomic::AtomicU64>,
            read_bytes: Arc<std::sync::atomic::AtomicU64>,
            page_data_gets: Arc<std::sync::atomic::AtomicU64>,
            page_data_get_done: Arc<tokio::sync::Notify>,
            delay_lookup: Arc<std::sync::atomic::AtomicBool>,
        }

        impl std::fmt::Display for IoCountingStorage {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "IoCountingStorage")
            }
        }

        #[lance_derive::async_trait]
        impl StorageBackend for IoCountingStorage {
            async fn put_opts(
                &self,
                location: &Path,
                payload: PutPayload,
                opts: PutOptions,
            ) -> StorageResult<PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &Path,
                opts: PutMultipartOptions,
            ) -> StorageResult<Box<dyn MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &Path,
                options: GetOptions,
            ) -> StorageResult<GetResult> {
                let is_head = options.head;
                if !is_head
                    && location.filename() == Some("page_lookup.lance")
                    && self.delay_lookup.load(Ordering::SeqCst)
                {
                    let notified = self.page_data_get_done.notified();
                    if self.page_data_gets.load(Ordering::SeqCst) == 0 {
                        notified.await;
                    }
                    // Let the in-memory speculative `page_data.lance` metadata open finish
                    // deterministically ahead of `page_lookup.lance` inside `BTreeIndex::load`.
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                }
                let res = self.inner.get_opts(location, options).await?;
                if !is_head {
                    self.read_iops.fetch_add(1, Ordering::SeqCst);
                    self.read_bytes
                        .fetch_add(res.range.end - res.range.start, Ordering::SeqCst);
                    if location.filename() == Some(BTREE_PAGES_NAME) {
                        self.page_data_gets.fetch_add(1, Ordering::SeqCst);
                        self.page_data_get_done.notify_waiters();
                    }
                }
                Ok(res)
            }

            async fn get_ranges(
                &self,
                location: &Path,
                ranges: &[std::ops::Range<u64>],
            ) -> StorageResult<Vec<bytes::Bytes>> {
                let res = self.inner.get_ranges(location, ranges).await?;
                self.read_iops
                    .fetch_add(ranges.len() as u64, Ordering::SeqCst);
                let bytes: u64 = res.iter().map(|b| b.len() as u64).sum();
                self.read_bytes.fetch_add(bytes, Ordering::SeqCst);
                Ok(res)
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<'static, StorageResult<Path>>,
            ) -> futures::stream::BoxStream<'static, StorageResult<Path>> {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&Path>,
            ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
                self.inner.list(prefix)
            }

            fn list_with_offset(
                &self,
                prefix: Option<&Path>,
                offset: &Path,
            ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
                self.inner.list_with_offset(prefix, offset)
            }

            async fn list_paginated(
                &self,
                prefix: Option<&str>,
                opts: PaginatedListOptions,
            ) -> StorageResult<PaginatedListResult> {
                self.inner.list_paginated(prefix, opts).await
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&Path>,
            ) -> StorageResult<ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &Path,
                to: &Path,
                opts: CopyOptions,
            ) -> StorageResult<()> {
                self.inner.copy_opts(from, to, opts).await
            }

            async fn rename_opts(
                &self,
                from: &Path,
                to: &Path,
                opts: RenameOptions,
            ) -> StorageResult<()> {
                self.inner.rename_opts(from, to, opts).await
            }
        }

        #[derive(Debug)]
        struct IoCountingWrapper {
            read_iops: Arc<std::sync::atomic::AtomicU64>,
            read_bytes: Arc<std::sync::atomic::AtomicU64>,
            page_data_gets: Arc<std::sync::atomic::AtomicU64>,
            page_data_get_done: Arc<tokio::sync::Notify>,
            delay_lookup: Arc<std::sync::atomic::AtomicBool>,
        }

        impl BackendWrapper for IoCountingWrapper {
            fn wrap(
                &self,
                _store_prefix: &str,
                original: Arc<dyn StorageBackend>,
            ) -> Arc<dyn StorageBackend> {
                Arc::new(IoCountingStorage {
                    inner: original,
                    read_iops: self.read_iops.clone(),
                    read_bytes: self.read_bytes.clone(),
                    page_data_gets: self.page_data_gets.clone(),
                    page_data_get_done: self.page_data_get_done.clone(),
                    delay_lookup: self.delay_lookup.clone(),
                })
            }
        }

        // Keep `block_size` strictly smaller than both `page_lookup.lance` and
        // `page_data.lance` so neither file uses `SmallReader`, making physical
        // backend GETs match scheduler `IoStats` 1:1.
        const BLOCK_SIZE: usize = 1024;
        let read_iops = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let read_bytes = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let page_data_gets = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let page_data_get_done = Arc::new(tokio::sync::Notify::new());
        let delay_lookup = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut raw_os = Storage::memory()
            .with_block_size(BLOCK_SIZE)
            .with_io_parallelism(4)
            .unwrap();
        raw_os.apply_wrapper(&IoCountingWrapper {
            read_iops: read_iops.clone(),
            read_bytes: read_bytes.clone(),
            page_data_gets: page_data_gets.clone(),
            page_data_get_done: page_data_get_done.clone(),
            delay_lookup: delay_lookup.clone(),
        });
        let os = Arc::new(raw_os);
        let dir = Path::from("prefetch_io_stats_exact");
        let store = Arc::new(LanceIndexStore::new(
            os.clone(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // 8192 rows with batch_size=64 produces 128 distinct pages so both
        // `page_lookup.lance` and `page_data.lance` exceed `BLOCK_SIZE` and
        // query 1 / query 2 target disjoint cold pages on the shared reader.
        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(8192), BatchCount::from(1));
        train_btree_index(stream, store.as_ref(), 64, None, None)
            .await
            .unwrap();
        assert!(store.can_prefetch_index_file(BTREE_PAGES_NAME));
        let lookup_size = os
            .size(&dir.clone().join("page_lookup.lance"))
            .await
            .unwrap();
        let page_size = os.size(&dir.clone().join(BTREE_PAGES_NAME)).await.unwrap();
        assert!(
            lookup_size > BLOCK_SIZE as u64,
            "page_lookup.lance ({lookup_size}) must exceed block_size ({BLOCK_SIZE}) to bypass SmallReader"
        );
        assert!(
            page_size > BLOCK_SIZE as u64,
            "page_data.lance ({page_size}) must exceed block_size ({BLOCK_SIZE}) to bypass SmallReader"
        );

        let cache = LanceCache::with_capacity(64 << 20);
        // Drain training I/O before measuring query 1.
        read_iops.store(0, Ordering::SeqCst);
        read_bytes.store(0, Ordering::SeqCst);
        page_data_gets.store(0, Ordering::SeqCst);
        delay_lookup.store(true, Ordering::SeqCst);

        let q1_metrics = IoOnlyMetrics {
            io_stats: IoStats::new(),
        };
        let q1_recorder = Some(q1_metrics.io_stats.recorder());
        let index = crate::scalar::lance_format::scope_index_io_stats(q1_recorder.clone(), async {
            BTreeIndex::load(store.clone(), None, &cache, true).await
        })
        .await
        .unwrap();
        delay_lookup.store(false, Ordering::SeqCst);

        // Verify speculative prefetch seeded `index_cache` and attributed its I/O
        // strictly during `load()`, BEFORE `search()` ever runs.
        assert!(
            super::super::page_reader::get_cached_page_reader(&cache, BTREE_PAGES_NAME)
                .await
                .is_some(),
            "speculative prefetch during BTreeIndex::load must seed BTreePageReaderKey before search"
        );
        assert!(
            page_data_gets.load(Ordering::SeqCst) > 0,
            "speculative prefetch must have issued physical GET(s) on page_data.lance during load"
        );
        let load_backend_iops = read_iops.swap(0, Ordering::SeqCst);
        let load_backend_bytes = read_bytes.swap(0, Ordering::SeqCst);
        let load_snap = q1_metrics.io_stats.snapshot();
        assert!(load_snap.bytes_read > 0);
        assert!(load_snap.iops > 0);
        assert_eq!(
            load_snap.bytes_read, load_backend_bytes,
            "cold BTree load bytes_read must match actual storage bytes (including speculative prefetch)"
        );
        assert_eq!(
            load_snap.iops, load_backend_iops,
            "cold BTree load iops must match actual storage read_iops (including speculative prefetch)"
        );

        crate::scalar::lance_format::scope_index_io_stats(q1_recorder, async {
            let res = index
                .search(
                    &SargableQuery::Equals(ScalarValue::Int32(Some(10))),
                    &q1_metrics,
                )
                .await?;
            assert_eq!(res.row_addrs().len(), Some(1));
            Ok::<_, lance_core::Error>(())
        })
        .await
        .unwrap();

        let q1_search_backend_iops = read_iops.swap(0, Ordering::SeqCst);
        let q1_search_backend_bytes = read_bytes.swap(0, Ordering::SeqCst);
        let q1_snap = q1_metrics.io_stats.snapshot();
        assert!(q1_snap.bytes_read > load_snap.bytes_read);
        assert!(q1_snap.iops > load_snap.iops);
        assert_eq!(
            q1_snap.bytes_read,
            load_backend_bytes + q1_search_backend_bytes,
            "cold BTree load+search bytes_read must match actual storage bytes"
        );
        assert_eq!(
            q1_snap.iops,
            load_backend_iops + q1_search_backend_iops,
            "cold BTree load+search iops must match actual storage read_iops"
        );

        // Query 2 reuses the cached prefetched page reader for a disjoint cold page.
        // Its reads must attribute strictly to q2_metrics and must NEVER leak into q1_metrics.
        let q2_metrics = IoOnlyMetrics {
            io_stats: IoStats::new(),
        };
        let q2_recorder = Some(q2_metrics.io_stats.recorder());
        crate::scalar::lance_format::scope_index_io_stats(q2_recorder, async {
            let res = index
                .search(
                    &SargableQuery::Equals(ScalarValue::Int32(Some(4500))),
                    &q2_metrics,
                )
                .await?;
            assert_eq!(res.row_addrs().len(), Some(1));
            Ok::<_, lance_core::Error>(())
        })
        .await
        .unwrap();

        let q2_backend_iops = read_iops.swap(0, Ordering::SeqCst);
        let q2_backend_bytes = read_bytes.swap(0, Ordering::SeqCst);
        let q2_snap = q2_metrics.io_stats.snapshot();
        assert!(q2_snap.bytes_read > 0);
        assert!(q2_snap.iops > 0);
        assert_eq!(q2_snap.bytes_read, q2_backend_bytes);
        assert_eq!(q2_snap.iops, q2_backend_iops);
        let q1_after = q1_metrics.io_stats.snapshot();
        assert_eq!(
            (q1_after.iops, q1_after.requests, q1_after.bytes_read),
            (q1_snap.iops, q1_snap.requests, q1_snap.bytes_read),
            "cached prefetched reader must remain unbound and never leak query 2 I/O into query 1"
        );
    }
}
