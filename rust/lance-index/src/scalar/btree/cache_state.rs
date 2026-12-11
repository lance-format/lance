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
            .fetch_update(AtomicOrdering::Relaxed, AtomicOrdering::Relaxed, |count| {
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
        LanceCache, WeakLanceCache,
    };
    use lance_core::deepsize::DeepSizeOf;
    use lance_datafusion_exec::datagen::DatafusionDatagenExt;
    use lance_datagen::{BatchCount, RowCount, array, gen_batch};
    use lance_file::reader::CachedFileMetadata;
    use lance_io::object_store::ObjectStore;
    use object_store::path::Path;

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
        let object_store = Arc::new(ObjectStore::memory());
        let index_dir = Path::from("btree_remote_reader_reuse");
        let base_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            object_store,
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
        let object_store = Arc::new(ObjectStore::memory());
        let base_store = Arc::new(LanceIndexStore::new(
            object_store,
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
        let object_store = Arc::new(ObjectStore::memory());
        let metadata_cache = Arc::new(LanceCache::with_capacity(64 << 20));
        let store = Arc::new(LanceIndexStore::new(
            object_store.clone(),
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

        // 1) With a large index_cache, partition readers are cached as weighted entries
        //    outside BTreeIndexState, and clearing index_cache + metadata_cache releases all
        //    file metadata even while BTreeIndexState stays alive.
        let index_cache = LanceCache::with_capacity(64 << 20);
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
            let metadata = metadata_cache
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
        // Drop both caches and the store while keeping `state` alive so moka's
        // lazy invalidation cannot retain entries and only `state` could hold
        // any metadata references.
        drop(index_cache);
        drop(store);
        drop(metadata_cache);
        let retained_after_drop = weak_metadata
            .iter()
            .filter(|weak| weak.upgrade().is_some())
            .count();
        assert_eq!(
            retained_after_drop, 0,
            "BTreeIndexState must not retain file metadata once caches are dropped"
        );
        // Keep `state` alive across the assertion to prove it holds no readers.
        assert_eq!(state.deep_size_of(), state_size_before);

        // 2) With a small bounded index_cache, scanning all 32 partitions evicts older
        //    partition readers rather than growing beyond the cache capacity.
        let small_budget = (total_metadata_bytes / 4).max(4096);
        let small_cache = LanceCache::with_capacity(small_budget);
        let store = Arc::new(LanceIndexStore::new(
            object_store,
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
                Arc::new(ObjectStore::memory()),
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
            Arc::new(ObjectStore::memory()),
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
                .get_cached_page(overflow_page)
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
        let object_store = Arc::new(ObjectStore::memory());
        for name in ["page_lookup.lance", BTREE_PAGES_NAME] {
            let bytes = std::fs::read(fixture.join(name)).unwrap();
            object_store.put(&Path::from(name), &bytes).await.unwrap();
        }

        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            object_store,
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
}
