// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use arrow_array::{RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_core::ROW_ADDR;
use lance_core::cache::{
    CacheBackend, CacheCodec, CacheEntry, InternalCacheKey, LanceCache, QuickCacheBackend,
};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::tempfile::TempObjDir;
use lance_derive::async_trait;
use lance_io::storage::{BackendWrapper, Storage, StorageBackend};
use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy};

use super::*;
use crate::Index;
use crate::metrics::NoOpMetricsCollector;
use crate::prefilter::NoFilter;
use crate::scalar::inverted::InvertedIndexPlugin;
use crate::scalar::inverted::documents::{AddressDocIdLookup, DocLengthsKey};
use crate::scalar::inverted::index::cache::{PartitionPostingMetadataKey, PostingListGroupKey};
use crate::scalar::inverted::index::grouping::PostingGroupBoundariesKey;
use crate::scalar::registry::{
    ScalarIndexCacheKey, ScalarIndexPlugin, single_flight_store_bound_open_with_snapshot,
};

#[derive(Debug, Default)]
struct VerifiedRequestWrapper {
    policy: Arc<Mutex<ProxyBackendPolicy>>,
}

impl BackendWrapper for VerifiedRequestWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(ProxyBackend::new(original, self.policy.clone()))
    }

    fn preserves_physical_store_identity(&self) -> bool {
        true
    }
}

/// Wrapper that intentionally leaves `preserves_physical_store_identity()` at
/// the fail-closed default `false`.
#[derive(Debug, Default)]
struct UnverifiedWrapper {
    policy: Arc<Mutex<ProxyBackendPolicy>>,
}

impl BackendWrapper for UnverifiedWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(ProxyBackend::new(original, self.policy.clone()))
    }
}

/// Custom `IndexStore` without `LanceIndexStore` downcasting -> `physical_store_identity() == None`.
#[derive(Debug)]
struct CustomIndexStore {
    inner: Arc<dyn IndexStore>,
}

impl DeepSizeOf for CustomIndexStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for CustomIndexStore {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.clone(),
        })
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }

    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<Schema>,
    ) -> Result<Box<dyn crate::scalar::IndexWriter>> {
        self.inner.new_index_file(name, schema).await
    }

    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
        self.inner.open_index_file(name).await
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
        })
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
        })
    }

    async fn copy_index_file(
        &self,
        name: &str,
        dest_store: &dyn IndexStore,
    ) -> Result<crate::scalar::IndexFile> {
        self.inner.copy_index_file(name, dest_store).await
    }

    async fn rename_index_file(
        &self,
        name: &str,
        new_name: &str,
    ) -> Result<crate::scalar::IndexFile> {
        self.inner.rename_index_file(name, new_name).await
    }

    async fn delete_index_file(&self, name: &str) -> Result<()> {
        self.inner.delete_index_file(name).await
    }

    async fn list_files_with_sizes(&self) -> Result<Vec<crate::scalar::IndexFile>> {
        self.inner.list_files_with_sizes().await
    }
}

async fn write_v2_fts_docs(store: &Arc<LanceIndexStore>, docs: &[(&str, u64)]) -> prost_types::Any {
    let schema = Arc::new(Schema::new(vec![
        Field::new("doc", DataType::Utf8, false),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let text = StringArray::from(docs.iter().map(|(t, _)| *t).collect::<Vec<_>>());
    let row_addrs = UInt64Array::from(docs.iter().map(|(_, r)| *r).collect::<Vec<_>>());
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(text), Arc::new(row_addrs)])
        .expect("valid batch");
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        futures::stream::iter(vec![Ok(batch)]),
    ));
    let params = InvertedIndexParams::default()
        .stem(false)
        .remove_stop_words(false)
        .format_version(InvertedListFormatVersion::V2);
    let mut builder = InvertedIndexBuilder::new(params);
    let files = builder.update(stream, store.as_ref(), None).await.unwrap();
    let created = builder
        .into_created_index(
            files,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
        )
        .unwrap();
    created.index_details
}

async fn search_term(index: &InvertedIndex, term: &str) -> Vec<u64> {
    let tokens = Arc::new(Tokens::new(vec![term.to_owned()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(64)));
    let (mut rows, _) = index
        .bm25_search(
            tokens,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    rows.sort_unstable();
    rows
}

#[tokio::test]
async fn test_verified_fts_remap_open_uses_direct_dictionary_admission() -> Result<()> {
    let directory = TempObjDir::default();
    let cache = LanceCache::no_cache();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        directory.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_v2_fts_docs(&store, &[("alpha common", 10), ("beta", 11)]).await;

    for batch in [false, true] {
        let open = || {
            let loader = if batch {
                InvertedIndex::load_with_remapping(store.clone(), None, &cache)
            } else {
                InvertedIndex::load(store.clone(), None, &cache)
            };
            loader
                .in_domain_of_version(crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION)
                .with_physical_cache()
                .into_future()
        };
        assert!(open().await?.physical_handle_ref().is_some());
        let remap = crate::scalar::inverted::open_with_fts_remap_budget(open).await?;
        assert!(remap.physical_handle_ref().is_none());
        assert_eq!(search_term(&remap, "alpha").await, vec![10]);
    }
    Ok(())
}

/// R5 Fix 1: Any `InvertedIndex` opened against an unverified `LanceIndexStore`
/// OR a custom `IndexStore` (including direct-load closures like `query.rs:403`)
/// must bypass `ScalarIndexCacheKey` publication completely and drop all weak
/// references immediately when the caller drops the handle.
#[tokio::test]
async fn test_unverified_fts_zero_retention_and_weak_release_direct_load() {
    let dir_a = TempObjDir::default();
    let dir_b = TempObjDir::default();
    let base_store_a = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_a.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let base_store_b = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_b.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let details_a = write_v2_fts_docs(&base_store_a, &[("alpha common", 10), ("beta", 11)]).await;
    let details_b = write_v2_fts_docs(&base_store_b, &[("alpha common", 20), ("gamma", 21)]).await;

    let cache = LanceCache::with_capacity(8 * 1024 * 1024);
    let direct_cache_a = cache.with_key_prefix("direct-a");
    let direct_cache_b = cache.with_key_prefix("direct-b");

    // 1. Unverified LanceIndexStore (wrapper returns preserves_physical_store_identity() == false)
    let wrapper = Arc::new(UnverifiedWrapper::default());
    let weak_wrapper = Arc::downgrade(&wrapper);
    let mut unverified_storage = Storage::local();
    unverified_storage.apply_wrapper(wrapper.as_ref());
    drop(wrapper);
    assert!(unverified_storage.physical_store_id().is_none());
    let unverified_storage = Arc::new(unverified_storage);
    let weak_unverified_storage = Arc::downgrade(&unverified_storage);
    let unverified_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
        unverified_storage,
        dir_a.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let weak_unverified_store = Arc::downgrade(&unverified_store);
    let opened_readers: Arc<Mutex<Vec<Weak<dyn IndexReader>>>> = Arc::new(Mutex::new(Vec::new()));

    #[derive(Debug)]
    struct ReaderTrackingIndexStore {
        inner: Arc<dyn IndexStore>,
        readers: Arc<Mutex<Vec<Weak<dyn IndexReader>>>>,
    }
    impl DeepSizeOf for ReaderTrackingIndexStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }
    #[async_trait]
    impl IndexStore for ReaderTrackingIndexStore {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.clone(),
                readers: self.readers.clone(),
            })
        }
        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }
        async fn new_index_file(
            &self,
            name: &str,
            schema: Arc<Schema>,
        ) -> Result<Box<dyn crate::scalar::IndexWriter>> {
            self.inner.new_index_file(name, schema).await
        }
        async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
            let reader = self.inner.open_index_file(name).await?;
            self.readers.lock().unwrap().push(Arc::downgrade(&reader));
            Ok(reader)
        }
        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_priority(io_priority),
                readers: self.readers.clone(),
            })
        }
        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
                readers: self.readers.clone(),
            })
        }
        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<crate::scalar::IndexFile> {
            self.inner.copy_index_file(name, dest_store).await
        }
        async fn rename_index_file(
            &self,
            name: &str,
            new_name: &str,
        ) -> Result<crate::scalar::IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }
        async fn delete_index_file(&self, name: &str) -> Result<()> {
            self.inner.delete_index_file(name).await
        }
        async fn list_files_with_sizes(&self) -> Result<Vec<crate::scalar::IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    let tracked_unverified_store: Arc<dyn IndexStore> = Arc::new(ReaderTrackingIndexStore {
        inner: unverified_store.clone(),
        readers: opened_readers.clone(),
    });
    let weak_tracked_store = Arc::downgrade(&tracked_unverified_store);
    let weak_index: Weak<dyn ScalarIndex> = {
        let load_store = tracked_unverified_store.clone();
        let load_cache = direct_cache_a.clone();
        let index = InvertedIndexPlugin
            .get_or_insert_in_cache(
                unverified_store.clone(),
                None,
                &cache,
                async move {
                    Ok(InvertedIndex::load(load_store, None, &load_cache).await?
                        as Arc<dyn ScalarIndex>)
                }
                .boxed(),
            )
            .await
            .unwrap();
        let inv = index.as_any().downcast_ref::<InvertedIndex>().unwrap();
        assert_eq!(search_term(inv, "alpha").await, vec![10]);
        // Explicit `put_in_cache` must also refuse publication.
        InvertedIndexPlugin
            .put_in_cache(unverified_store.clone(), &cache, index.clone())
            .await
            .unwrap();
        assert!(
            cache
                .get_unsized_with_key(&ScalarIndexCacheKey)
                .await
                .is_none(),
            "unverified LanceIndexStore must never publish to ScalarIndexCacheKey"
        );
        Arc::downgrade(&index)
    };
    drop(tracked_unverified_store);
    drop(unverified_store);
    assert_eq!(weak_index.strong_count(), 0);
    assert_eq!(weak_tracked_store.strong_count(), 0);
    assert_eq!(weak_unverified_store.strong_count(), 0);
    assert_eq!(weak_unverified_storage.strong_count(), 0);
    assert_eq!(weak_wrapper.strong_count(), 0);
    {
        let readers = opened_readers.lock().unwrap();
        assert!(
            !readers.is_empty(),
            "expected at least one opened IndexReader"
        );
        assert!(
            readers.iter().all(|w| w.strong_count() == 0),
            "all opened IndexReaders must be released immediately on handle drop without clearing cache"
        );
    }

    // 2. Custom IndexStore without physical identity via `single_flight_store_bound_open_with_snapshot`
    let custom_a: Arc<dyn IndexStore> = Arc::new(CustomIndexStore {
        inner: base_store_a.clone(),
    });
    let weak_custom_a = Arc::downgrade(&custom_a);
    let weak_custom_index: Weak<dyn ScalarIndex> = {
        let load_store = custom_a.clone();
        let load_cache = direct_cache_a.clone();
        let index = single_flight_store_bound_open_with_snapshot(
            custom_a.clone(),
            &cache,
            async move {
                Ok(InvertedIndex::load(load_store, None, &load_cache).await?
                    as Arc<dyn ScalarIndex>)
            }
            .boxed(),
            |_| async { Ok(None) },
            |idx| InvertedIndexPlugin.cache_snapshot(idx),
        )
        .await
        .unwrap();
        assert!(
            cache
                .get_unsized_with_key(&ScalarIndexCacheKey)
                .await
                .is_none(),
            "custom IndexStore must never publish an InvertedIndex to ScalarIndexCacheKey"
        );
        Arc::downgrade(&index)
    };
    drop(custom_a);
    assert_eq!(weak_custom_index.strong_count(), 0);
    assert_eq!(weak_custom_a.strong_count(), 0);

    // Direct load with caller-scoped prefix sees fresh dir_b data cleanly.
    let custom_b: Arc<dyn IndexStore> = Arc::new(CustomIndexStore {
        inner: base_store_b.clone(),
    });
    let index_b = InvertedIndex::load(custom_b.clone(), None, &direct_cache_b)
        .await
        .unwrap();
    assert_eq!(search_term(&index_b, "alpha").await, vec![20]);
    assert_eq!(search_term(&index_b, "gamma").await, vec![21]);

    // 3. Plugin path cross-store isolation on the SAME unprefixed `&cache`:
    // unverified opens receive distinct `unverified/{uuid}` namespaces so A and B
    // never cross-contaminate.
    let custom_a_plugin: Arc<dyn IndexStore> = Arc::new(CustomIndexStore {
        inner: base_store_a.clone(),
    });
    let plugin_a = InvertedIndexPlugin
        .load_index(
            custom_a_plugin,
            &details_a,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &cache,
        )
        .await
        .unwrap();
    let plugin_a_inv = plugin_a.as_any().downcast_ref::<InvertedIndex>().unwrap();
    assert_eq!(search_term(plugin_a_inv, "alpha").await, vec![10]);

    let plugin_b = InvertedIndexPlugin
        .load_index(
            custom_b,
            &details_b,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &cache,
        )
        .await
        .unwrap();
    let plugin_b_inv = plugin_b.as_any().downcast_ref::<InvertedIndex>().unwrap();
    assert_eq!(search_term(plugin_b_inv, "alpha").await, vec![20]);
    assert_eq!(search_term(plugin_b_inv, "gamma").await, vec![21]);
}

/// Verified plugin loads must release request-owned `IndexStore`/`Storage`/wrapper
/// immediately on drop while `FtsMappingSnapshot` remains cached, hold ZERO strong
/// references to `PhysicalInvertedIndex`/`TokenSet`/`PostingFileMetadata`/`PostingGroupBoundaries`
/// inside `FtsMappingSnapshot`, and rebind across credential rotation with 0 source reads.
#[tokio::test]
async fn test_verified_fts_idle_ownership_release_and_auth_rotation() {
    let dir = TempObjDir::default();
    let writer_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let details = write_v2_fts_docs(
        &writer_store,
        &[("alpha beta", 100), ("alpha gamma", 101), ("delta", 102)],
    )
    .await;
    // QuickCache drops entries during clear. Moka can defer reclamation past
    // size() == 0, leaving cache references indistinguishable from snapshot owners.
    let cache =
        LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(16 * 1024 * 1024)));
    let metadata_cache = Arc::new(LanceCache::with_capacity(4 * 1024 * 1024));

    let revoked_a = Arc::new(AtomicBool::new(false));
    let weak_store_a: Weak<dyn IndexStore>;
    let weak_storage_a: Weak<Storage>;
    let weak_wrapper_a: Weak<VerifiedRequestWrapper>;
    let weak_physical: Weak<PhysicalInvertedIndex>;
    let weak_tokens: Weak<TokenSet>;
    let weak_posting_meta: Weak<PostingFileMetadata>;

    {
        let wrapper_a = Arc::new(VerifiedRequestWrapper::default());
        weak_wrapper_a = Arc::downgrade(&wrapper_a);
        let revoked_flag = revoked_a.clone();
        wrapper_a.policy.lock().unwrap().set_before_policy(
            "auth_a",
            Arc::new(move |_, _| {
                if revoked_flag.load(Ordering::Relaxed) {
                    Err(Error::io("credentials A revoked"))
                } else {
                    Ok(())
                }
            }),
        );
        let mut storage_a = Storage::local();
        storage_a.apply_wrapper(wrapper_a.as_ref());
        assert!(storage_a.physical_store_id().is_some());
        let storage_a = Arc::new(storage_a);
        weak_storage_a = Arc::downgrade(&storage_a);
        let store_a: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            storage_a,
            dir.clone(),
            metadata_cache.clone(),
        ));
        weak_store_a = Arc::downgrade(&store_a);

        let load_store = store_a.clone();
        let load_details = details.clone();
        let load_cache = cache.clone();
        let index_a = InvertedIndexPlugin
            .get_or_insert_in_cache(
                store_a,
                None,
                &cache,
                async move {
                    InvertedIndexPlugin
                        .load_index(
                            load_store,
                            &load_details,
                            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
                            None,
                            &load_cache,
                        )
                        .await
                }
                .boxed(),
            )
            .await
            .unwrap();
        let inv_a = index_a.as_any().downcast_ref::<InvertedIndex>().unwrap();
        inv_a.prewarm().await.unwrap();
        assert!(inv_a.prewarm_residency_result(false).await.fully_resident);

        let phys = inv_a
            .physical_handle_ref()
            .expect("verified plugin load must attach physical_handle");
        weak_physical = Arc::downgrade(phys);
        weak_tokens = Arc::downgrade(&inv_a.partitions[0].tokens);
        weak_posting_meta = Arc::downgrade(&phys.partitions[0].posting_file_metadata);
    }

    // Request A dropped: `FtsMappingSnapshot` remains in `ScalarIndexCacheKey`,
    // yet all request-owned store/storage/wrapper objects are already released.
    assert_eq!(weak_store_a.strong_count(), 0);
    assert_eq!(weak_storage_a.strong_count(), 0);
    assert_eq!(weak_wrapper_a.strong_count(), 0);
    // `PhysicalInvertedIndex` is still cached under `FtsPhysicalIndexCacheKey`.
    assert!(weak_physical.strong_count() > 0);

    // Revoke credentials A and open with fresh credentials B counting all storage reads.
    revoked_a.store(true, Ordering::Relaxed);
    let reads_b = Arc::new(AtomicUsize::new(0));
    let wrapper_b = Arc::new(VerifiedRequestWrapper::default());
    let reads_b_clone = reads_b.clone();
    wrapper_b.policy.lock().unwrap().set_before_policy(
        "count_b",
        Arc::new(move |_, _| {
            reads_b_clone.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }),
    );
    let mut storage_b = Storage::local();
    storage_b.apply_wrapper(wrapper_b.as_ref());
    let store_b: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
        Arc::new(storage_b),
        dir.clone(),
        metadata_cache.clone(),
    ));

    {
        let load_store = store_b.clone();
        let load_details = details.clone();
        let load_cache = cache.clone();
        let index_b = InvertedIndexPlugin
            .get_or_insert_in_cache(
                store_b,
                None,
                &cache,
                async move {
                    InvertedIndexPlugin
                        .load_index(
                            load_store,
                            &load_details,
                            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
                            None,
                            &load_cache,
                        )
                        .await
                }
                .boxed(),
            )
            .await
            .unwrap();
        let inv_b = index_b.as_any().downcast_ref::<InvertedIndex>().unwrap();
        assert_eq!(
            reads_b.load(Ordering::Relaxed),
            0,
            "verified rebind after credential rotation must perform 0 storage reads"
        );
        assert!(inv_b.prewarmed_query_state_ready(false));
        assert_eq!(search_term(inv_b, "alpha").await, vec![100, 101]);
        assert_eq!(
            reads_b.load(Ordering::Relaxed),
            0,
            "warm search after verified credential rotation must perform 0 storage reads"
        );
    }

    // Snapshot entry itself holds ZERO strong refs to physical payload: clearing
    // `cache` (while holding the snapshot entry alive!) must drop physical objects.
    let retained_entry = cache
        .get_unsized_with_key(&ScalarIndexCacheKey)
        .await
        .expect("snapshot entry present before clear");
    cache.clear().await;
    assert_eq!(cache.size().await, 0);
    let snap_inv = retained_entry
        .index()
        .as_any()
        .downcast_ref::<InvertedIndex>()
        .unwrap()
        .clone();
    assert_eq!(
        weak_physical.strong_count(),
        0,
        "FtsMappingSnapshot must not retain PhysicalInvertedIndex after cache clear"
    );
    assert_eq!(weak_tokens.strong_count(), 0);
    assert_eq!(weak_posting_meta.strong_count(), 0);
    // Idle snapshot rejects direct execution fail-closed.
    assert!(snap_inv.live_store().is_err());
    drop(snap_inv);
    drop(retained_entry);
}

#[derive(Debug)]
struct SimulatedTieredBackend {
    /// RAM-only (`codec.is_none()`) entries that remain resident when persistent
    /// (`codec.is_some()`) entries are evicted from RAM to disk-only.
    ram_only: Mutex<HashMap<InternalCacheKey, (CacheEntry, usize)>>,
    /// RAM tier for persistent-eligible (`codec.is_some()`) entries.
    ram_persistent: QuickCacheBackend,
    /// Persistent disk tier for serialized (`codec.is_some()`) entries.
    disk: Mutex<HashMap<InternalCacheKey, (Vec<u8>, usize)>>,
    disk_reads: AtomicUsize,
    promotions: AtomicUsize,
}

impl SimulatedTieredBackend {
    fn new(ram_capacity: usize) -> Self {
        Self {
            ram_only: Mutex::new(HashMap::new()),
            ram_persistent: QuickCacheBackend::with_capacity(ram_capacity),
            disk: Mutex::new(HashMap::new()),
            disk_reads: AtomicUsize::new(0),
            promotions: AtomicUsize::new(0),
        }
    }

    async fn clear_persistent_ram_only(&self) {
        self.ram_persistent.clear().await;
    }
}

#[async_trait]
impl CacheBackend for SimulatedTieredBackend {
    async fn peek_resident(&self, key: &InternalCacheKey) -> bool {
        if self.ram_only.lock().unwrap().contains_key(key) {
            return true;
        }
        self.ram_persistent.peek_resident(key).await
    }

    async fn get_resident(&self, key: &InternalCacheKey) -> Option<CacheEntry> {
        if let Some((entry, _)) = self.ram_only.lock().unwrap().get(key) {
            return Some(entry.clone());
        }
        self.ram_persistent.get_resident(key).await
    }

    fn supports_non_promoting_reads(&self) -> bool {
        true
    }

    async fn get_without_promotion(
        &self,
        key: &InternalCacheKey,
        codec: Option<CacheCodec>,
    ) -> Option<CacheEntry> {
        if let Some(hit) = self.get_resident(key).await {
            return Some(hit);
        }
        let disk_entry = self.disk.lock().unwrap().get(key).cloned();
        if let Some((bytes, _size)) = disk_entry
            && let Some(codec) = codec
        {
            self.disk_reads.fetch_add(1, Ordering::Relaxed);
            return codec.deserialize(&bytes::Bytes::from(bytes)).hit();
        }
        None
    }

    async fn get(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry> {
        if let Some(hit) = self.get_resident(key).await {
            return Some(hit);
        }
        let disk_entry = self.disk.lock().unwrap().get(key).cloned();
        if let Some((bytes, size)) = disk_entry
            && let Some(codec) = codec
        {
            self.disk_reads.fetch_add(1, Ordering::Relaxed);
            self.promotions.fetch_add(1, Ordering::Relaxed);
            let decoded = codec.deserialize(&bytes::Bytes::from(bytes)).hit()?;
            self.ram_persistent
                .insert(key, decoded.clone(), size, Some(codec))
                .await;
            return Some(decoded);
        }
        None
    }

    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size: usize,
        codec: Option<CacheCodec>,
    ) {
        if let Some(codec) = codec {
            let mut buf = Vec::new();
            if codec.serialize(&entry, &mut buf).is_ok() {
                self.disk.lock().unwrap().insert(*key, (buf, size));
            }
            self.ram_persistent
                .insert(key, entry, size, Some(codec))
                .await;
        } else {
            self.ram_only.lock().unwrap().insert(*key, (entry, size));
        }
    }

    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: BoxFuture<'a, Result<(CacheEntry, usize)>>,
        codec: Option<CacheCodec>,
    ) -> Result<(CacheEntry, bool)> {
        if let Some(existing) = self.get(key, codec).await {
            return Ok((existing, true));
        }
        let (entry, size) = loader.await?;
        self.insert(key, entry.clone(), size, codec).await;
        Ok((entry, false))
    }

    async fn clear(&self) {
        self.ram_only.lock().unwrap().clear();
        self.ram_persistent.clear().await;
        self.disk.lock().unwrap().clear();
    }

    async fn num_entries(&self) -> usize {
        let ram_only_entries = self.ram_only.lock().unwrap().len();
        ram_only_entries + self.ram_persistent.num_entries().await
    }

    async fn size_bytes(&self) -> usize {
        let ram_only_bytes: usize = self
            .ram_only
            .lock()
            .unwrap()
            .values()
            .map(|(_, s)| *s)
            .sum();
        ram_only_bytes + self.ram_persistent.size_bytes().await
    }
}

/// R5 Fix 2 + Simulated tiered disk-only backend:
/// After RAM eviction of persistent entries (`PostingGroupBoundaries` and
/// posting groups) while disk tier still holds them and the SAME live handle
/// remains alive:
/// 1. Passive `prewarm_residency_result` performs 0 disk reads, 0 promotions,
///    and does NOT pin `PostingGroupBoundaries` in RAM;
/// 2. A real demand query (`search_term`, with NO manual boundary restore call)
///    on the SAME live handle restores `PostingGroupBoundaries` and posting
///    groups from the disk tier with 0 source storage reads and exact results.
#[tokio::test]
async fn test_demand_read_boundary_recovery_after_ram_eviction_and_disk_only_non_promotion() {
    let dir = TempObjDir::default();
    let writer_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let docs: Vec<(String, u64)> = (0..120)
        .map(|i| (format!("tok{:04} shared", i), i as u64))
        .collect();
    let doc_refs: Vec<(&str, u64)> = docs.iter().map(|(s, r)| (s.as_str(), *r)).collect();
    let details = write_v2_fts_docs(&writer_store, &doc_refs).await;

    let backend = Arc::new(SimulatedTieredBackend::new(16 * 1024 * 1024));
    let cache = LanceCache::with_backend(backend.clone());
    let reads = Arc::new(AtomicUsize::new(0));
    let wrapper = VerifiedRequestWrapper::default();
    let reads_clone = reads.clone();
    wrapper.policy.lock().unwrap().set_before_policy(
        "count_source",
        Arc::new(move |_, _| {
            reads_clone.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }),
    );
    let mut storage = Storage::local();
    storage.apply_wrapper(&wrapper);
    let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
        Arc::new(storage),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let index = InvertedIndexPlugin
        .load_index(
            store,
            &details,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &cache,
        )
        .await
        .unwrap();
    let inv = index.as_any().downcast_ref::<InvertedIndex>().unwrap();
    inv.prewarm().await.unwrap();
    assert!(inv.prewarm_residency_result(false).await.fully_resident);

    let weak_bounds = Arc::downgrade(
        &inv.partitions[0]
            .inverted_list
            .grouping
            .current_boundaries()
            .expect("modern V2 index must plan byte-bounded PostingGroupBoundaries on prewarm"),
    );

    // Evict persistent entries from RAM only while keeping disk tier and
    // RAM-only metadata intact AND keeping `index` alive!
    backend.clear_persistent_ram_only().await;
    assert_eq!(
        weak_bounds.strong_count(),
        0,
        "RAM clear must drop PostingGroupBoundaries while live handle is held"
    );
    backend.disk_reads.store(0, Ordering::Relaxed);
    backend.promotions.store(0, Ordering::Relaxed);
    reads.store(0, Ordering::Relaxed);

    // 1. Passive residency diagnostics (`passive_only = true`) must perform 0
    // disk reads, 0 promotions, 0 storage reads, and leave boundaries unpinned.
    let passive = inv.prewarm_residency_diagnostics(false).await;
    assert!(
        !passive.fully_resident(),
        "passive RAM-only diagnostics must report non-resident after persistent RAM eviction"
    );
    assert_eq!(backend.disk_reads.load(Ordering::Relaxed), 0);
    assert_eq!(backend.promotions.load(Ordering::Relaxed), 0);
    assert_eq!(reads.load(Ordering::Relaxed), 0);
    assert!(
        inv.partitions[0]
            .inverted_list
            .grouping
            .current_boundaries()
            .is_none(),
        "passive check must leave PostingGroupBoundaries unpromoted"
    );

    // 2. Active disk-only readiness (`prewarm_residency_result`, `passive_only = false`)
    // verifies persistent entries via non-promoting reads with 0 promotions,
    // 0 storage reads, and does NOT pin `PostingGroupBoundaries` in RAM.
    let active = inv.prewarm_residency_result(false).await;
    assert!(
        active.fully_resident,
        "active non-promoting readiness check must verify disk-only entries without promoting"
    );
    assert!(
        backend.disk_reads.load(Ordering::Relaxed) >= 1,
        "active readiness check must read disk tier via get_without_promotion"
    );
    assert_eq!(
        backend.promotions.load(Ordering::Relaxed),
        0,
        "active non-promoting readiness check must perform 0 RAM promotions"
    );
    assert_eq!(reads.load(Ordering::Relaxed), 0);
    assert!(
        inv.partitions[0]
            .inverted_list
            .grouping
            .current_boundaries()
            .is_none(),
        "active disk-only readiness check must NOT pin PostingGroupBoundaries in RAM"
    );

    // 3. Now execute a REAL demand query on the SAME live handle WITHOUT calling
    // `ensure_grouping_boundaries_restored()` manually: boundaries and posting
    // groups must recover from the disk tier with ZERO source storage reads!
    let rows = search_term(inv, "tok0042").await;
    assert_eq!(rows, vec![42]);
    assert!(
        inv.partitions[0]
            .inverted_list
            .grouping
            .current_boundaries()
            .is_some(),
        "real demand query on same live handle must restore PostingGroupBoundaries from disk tier"
    );
    assert!(backend.promotions.load(Ordering::Relaxed) >= 1);
    assert_eq!(
        reads.load(Ordering::Relaxed),
        0,
        "demand query after RAM-only eviction must recover from disk tier with 0 source reads"
    );
}

/// Zero-capacity to non-zero resize (`QuickCache::set_capacity(0 -> N)`):
/// Unconditional `phys/{store_id}/{index_dir}` prefix guarantees zero
/// cross-endpoint collisions across two distinct stores sharing the IDENTICAL
/// `index_dir` (`"index"`), AND local `OnceCell` demand loads executed while
/// capacity == 0 promote into the resized cache cleanly on `prewarm()`.
#[tokio::test]
async fn test_zero_capacity_to_nonzero_resize_cross_endpoint_isolation() {
    let shared_index_dir = lance_io::storage::Path::from("index");
    let storage_a = Arc::new(Storage::memory());
    let storage_b = Arc::new(Storage::memory());
    assert_ne!(storage_a.physical_store_id(), storage_b.physical_store_id());

    let writer_a = Arc::new(LanceIndexStore::new(
        storage_a.clone(),
        shared_index_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let writer_b = Arc::new(LanceIndexStore::new(
        storage_b.clone(),
        shared_index_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let details_a = write_v2_fts_docs(&writer_a, &[("shared", 1), ("onlya", 2)]).await;
    let details_b = write_v2_fts_docs(&writer_b, &[("shared", 101), ("onlyb", 102)]).await;

    let backend = Arc::new(QuickCacheBackend::with_capacity(0));
    let cache = LanceCache::with_backend(backend.clone());
    let meta_backend = Arc::new(QuickCacheBackend::with_capacity(0));
    let meta_cache = Arc::new(LanceCache::with_backend(meta_backend.clone()));

    let live_store_a: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
        storage_a,
        shared_index_dir.clone(),
        meta_cache.clone(),
    ));
    let live_store_b: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
        storage_b,
        shared_index_dir,
        meta_cache.clone(),
    ));

    // Open A and execute demand reads (lengths, projection, V2 metadata, search)
    // while both caches have capacity == 0 (populating local OnceCells).
    let idx_a = InvertedIndexPlugin
        .load_index(
            live_store_a,
            &details_a,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &cache,
        )
        .await
        .unwrap();
    let inv_a = idx_a.as_any().downcast_ref::<InvertedIndex>().unwrap();
    assert_eq!(search_term(inv_a, "shared").await, vec![1]);
    inv_a.partitions[0]
        .inverted_list
        .ensure_metadata_loaded()
        .await
        .unwrap();
    let _ = inv_a.partitions[0]
        .docs
        .modern()
        .unwrap()
        .lengths()
        .await
        .unwrap();
    let _ = inv_a.partitions[0]
        .docs
        .modern()
        .unwrap()
        .address_projection()
        .await
        .unwrap();

    // Resize both index and metadata caches from 0 -> 16 MiB, then warm A.
    // Local OnceCell entries must promote into the cache so residency is ready.
    backend.set_capacity(16 * 1024 * 1024);
    meta_backend.set_capacity(4 * 1024 * 1024);
    inv_a.prewarm().await.unwrap();
    assert!(
        inv_a.prewarm_residency_result(false).await.fully_resident,
        "after 0 -> N resize + prewarm, cache-backed residency must succeed even when demand reads ran at capacity 0"
    );
    assert_eq!(search_term(inv_a, "shared").await, vec![1]);

    // Open B on the IDENTICAL `index_dir` against the SAME cache handles;
    // B must never observe A's cached entries.
    let idx_b = InvertedIndexPlugin
        .load_index(
            live_store_b,
            &details_b,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &cache,
        )
        .await
        .unwrap();
    let inv_b = idx_b.as_any().downcast_ref::<InvertedIndex>().unwrap();
    assert_eq!(search_term(inv_b, "shared").await, vec![101]);
    assert_eq!(search_term(inv_b, "onlyb").await, vec![102]);
    assert!(search_term(inv_b, "onlya").await.is_empty());
}

/// Compact `AddressDocIdLookup` Moka weights: `Identity` charges 0 bytes of
/// child memory; `Sorted` charges `4 * live_docs` bytes.
#[test]
fn test_compact_address_doc_id_lookup_deep_size_weights() {
    let identity = AddressDocIdLookup::Identity;
    assert_eq!(
        identity.deep_size_of_children(&mut lance_core::deepsize::Context::default()),
        0
    );

    let sorted = AddressDocIdLookup::Sorted(vec![3, 1, 2, 0].into_boxed_slice());
    assert_eq!(
        sorted.deep_size_of_children(&mut lance_core::deepsize::Context::default()),
        4 * std::mem::size_of::<u32>()
    );
}

#[derive(Debug)]
struct CountingNoResidentProbeBackend {
    inner: QuickCacheBackend,
    gets: AtomicUsize,
    get_or_inserts: AtomicUsize,
}

#[async_trait]
impl CacheBackend for CountingNoResidentProbeBackend {
    async fn get(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry> {
        self.gets.fetch_add(1, Ordering::Relaxed);
        self.inner.get(key, codec).await
    }

    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size: usize,
        codec: Option<CacheCodec>,
    ) {
        self.inner.insert(key, entry, size, codec).await;
    }

    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: BoxFuture<'a, Result<(CacheEntry, usize)>>,
        codec: Option<CacheCodec>,
    ) -> Result<(CacheEntry, bool)> {
        self.get_or_inserts.fetch_add(1, Ordering::Relaxed);
        self.inner.get_or_insert(key, loader, codec).await
    }

    async fn clear(&self) {
        self.inner.clear().await;
    }

    async fn num_entries(&self) -> usize {
        self.inner.num_entries().await
    }

    async fn size_bytes(&self) -> usize {
        self.inner.size_bytes().await
    }
}

/// Plugin-level `CacheWithoutResidentProbe`: passive residency check on a
/// verified handle must not trigger demand `get`/`get_or_insert` calls or I/O.
#[tokio::test]
async fn test_plugin_cache_without_resident_probe_zero_demand_gets() {
    let dir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let details = write_v2_fts_docs(&store, &[("alpha", 1), ("beta", 2)]).await;

    let backend = Arc::new(CountingNoResidentProbeBackend {
        inner: QuickCacheBackend::with_capacity(8 * 1024 * 1024),
        gets: AtomicUsize::new(0),
        get_or_inserts: AtomicUsize::new(0),
    });
    let cache = LanceCache::with_backend(backend.clone());
    let index = InvertedIndexPlugin
        .load_index(
            store,
            &details,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &cache,
        )
        .await
        .unwrap();
    let inv = index.as_any().downcast_ref::<InvertedIndex>().unwrap();
    inv.prewarm().await.unwrap();

    backend.gets.store(0, Ordering::Relaxed);
    backend.get_or_inserts.store(0, Ordering::Relaxed);
    let _diag = inv.prewarm_residency_diagnostics(false).await;
    assert_eq!(
        backend.gets.load(Ordering::Relaxed),
        0,
        "passive residency check must not issue demand CacheBackend::get on backends without resident probe"
    );
    assert_eq!(
        backend.get_or_inserts.load(Ordering::Relaxed),
        0,
        "passive residency check must not issue CacheBackend::get_or_insert"
    );
}

/// Pin-proof eviction recovery: evicting RAM-only keys (`DocLengthsKey`,
/// `PartitionPostingMetadataKey`, `FtsPhysicalIndexCacheKey`) recovers cleanly
/// on subsequent `prewarm()` and queries, and whole-to-subset physical handle
/// slicing preserves subset-isolated `corpus_stats`.
#[tokio::test]
async fn test_pin_proof_eviction_recovery_and_whole_to_subset_slicing() {
    let dir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let params = InvertedIndexParams::default()
        .stem(false)
        .remove_stop_words(false)
        .format_version(InvertedListFormatVersion::V2);
    let format_version = params.resolved_format_version();
    for (part_id, term, row_id) in [(0_u64, "alpha", 10_u64), (1_u64, "beta", 20_u64)] {
        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            part_id,
            false,
            TokenSetFormat::default(),
            format_version,
            params.posting_block_size(),
        )
        .with_identity_column(ROW_ADDR);
        builder.tokens.get_or_add(term);
        let mut posting = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false,
            format_version.posting_tail_codec(),
            params.posting_block_size(),
        );
        posting.add(0, PositionRecorder::Count(1));
        builder.posting_lists.push(posting);
        builder.docs.append(row_id, 3);
        builder.write(store.as_ref()).await.unwrap();
    }
    write_test_metadata(&store, vec![0, 1], params).await;
    let details = prost_types::Any::from_msg(&crate::pbold::InvertedIndexDetails {
        document_granularity: crate::pbold::inverted_index_details::DocumentGranularity::Row as i32,
        ..Default::default()
    })
    .unwrap();

    let cache = LanceCache::with_capacity(16 * 1024 * 1024);
    let whole = InvertedIndexPlugin
        .load_index(
            store.clone(),
            &details,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &cache,
        )
        .await
        .unwrap();
    let whole_inv = whole.as_any().downcast_ref::<InvertedIndex>().unwrap();
    whole_inv.prewarm().await.unwrap();
    let (whole_tokens, whole_docs) = whole_inv.aggregate_corpus_stats().await.unwrap();
    assert_eq!((whole_tokens, whole_docs), (6, 2));

    // Subset load hits whole `FtsPhysicalIndexCacheKey` and slices partition 1
    // with its own isolated `corpus_stats` (NOT whole-segment totals).
    let subset = InvertedIndexPlugin
        .load_index_partitions(
            store.clone(),
            &details,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            None,
            Arc::from([1_u64]),
            &cache,
        )
        .await
        .unwrap();
    assert!(Arc::ptr_eq(
        whole_inv.physical_handle_ref().unwrap(),
        subset.physical_handle_ref().unwrap()
    ));
    let (sub_tokens, sub_docs) = subset.aggregate_corpus_stats().await.unwrap();
    assert_eq!((sub_tokens, sub_docs), (3, 1));

    // Evict all cache entries while handles stay alive; re-prewarm must recover
    // every RAM-only key cleanly (pin-proof recovery).
    cache.clear().await;
    assert!(
        !whole_inv
            .prewarm_residency_result(false)
            .await
            .fully_resident
    );
    whole_inv.prewarm().await.unwrap();
    assert!(
        whole_inv
            .prewarm_residency_result(false)
            .await
            .fully_resident
    );
    assert_eq!(search_term(whole_inv, "alpha").await, vec![10]);
    assert_eq!(search_term(whole_inv, "beta").await, vec![20]);
    let _ = (
        std::any::type_name::<DocLengthsKey>(),
        std::any::type_name::<PartitionPostingMetadataKey>(),
        std::any::type_name::<PostingListGroupKey>(),
        std::any::type_name::<PostingGroupBoundariesKey>(),
    );
}

/// Moka backend cross-mapping prebind + idle `FtsMappingSnapshot` fail-closed
/// guards on `statistics()`, `to_builder()`, `merge_segments()`, and
/// `merge_source_stream()`.
#[tokio::test]
async fn test_moka_cross_mapping_prebind_and_idle_snapshot_guards() {
    let dir = TempObjDir::default();
    let writer_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let details = write_v2_fts_docs(
        &writer_store,
        &[("alpha beta", 10), ("beta gamma", 20), ("delta", 30)],
    )
    .await;

    // `LanceCache::with_capacity` uses Moka (where immediate sync lookup returns Deferred).
    let cache = LanceCache::with_capacity(16 * 1024 * 1024);
    let reads = Arc::new(AtomicUsize::new(0));
    let wrapper = VerifiedRequestWrapper::default();
    let reads_clone = reads.clone();
    wrapper.policy.lock().unwrap().set_before_policy(
        "count_moka_reads",
        Arc::new(move |_, _| {
            reads_clone.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }),
    );
    let mut storage = Storage::local();
    storage.apply_wrapper(&wrapper);
    let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
        Arc::new(storage),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    // Warm mapping A on Moka.
    let idx_a = InvertedIndexPlugin
        .load_index(
            store.clone(),
            &details,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &cache,
        )
        .await
        .unwrap();
    let inv_a = idx_a.as_any().downcast_ref::<InvertedIndex>().unwrap();
    inv_a.prewarm().await.unwrap();
    assert!(inv_a.prewarm_residency_result(false).await.fully_resident);

    // Open a brand-new mapping B directly via `load_index` against the same Moka cache.
    // Async RAM-only prebind must attach resident V2 posting metadata, doc lengths,
    // and doc row IDs on open so the first query issues ZERO storage reads.
    reads.store(0, Ordering::Relaxed);
    let idx_b = InvertedIndexPlugin
        .load_index(
            store.clone(),
            &details,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &cache,
        )
        .await
        .unwrap();
    let inv_b = idx_b.as_any().downcast_ref::<InvertedIndex>().unwrap();
    assert!(
        inv_b.partitions[0]
            .inverted_list
            .loaded_v2_metadata()
            .is_some()
    );
    assert!(
        inv_b.partitions[0]
            .docs
            .modern()
            .unwrap()
            .cached_lengths()
            .is_some()
    );
    assert_eq!(search_term(inv_b, "beta").await, vec![10, 20]);
    assert_eq!(
        reads.load(Ordering::Relaxed),
        0,
        "fresh mapping on Moka must prebind resident physical metadata and search with 0 source reads"
    );

    // Verify idle `FtsMappingSnapshot` fails closed on `statistics()`,
    // `to_builder()`, `merge_segments()`, and `merge_source_stream()`.
    let snapshot_dyn = InvertedIndexPlugin
        .cache_snapshot(inv_a)
        .unwrap()
        .expect("verified handle produces FtsMappingSnapshot");
    let snapshot = Arc::new(
        snapshot_dyn
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .unwrap()
            .clone(),
    );
    assert_eq!(snapshot.partition_count(), 1);
    assert_eq!(snapshot.partition_ids(), vec![0]);
    assert!(!snapshot.supports_wand_exactness_certificate());
    assert!(snapshot.statistics().is_err());
    assert!(snapshot.to_builder().is_err());
    assert!(
        inv_a.prewarmed_query_state_ready(false),
        "live handle must remain query-ready before idle snapshot prewarm check"
    );
    assert!(
        snapshot.prewarm().await.is_err(),
        "idle FtsMappingSnapshot must fail closed on prewarm()"
    );
    assert!(
        inv_a.prewarmed_query_state_ready(false),
        "rejected snapshot.prewarm() must not clear live handle shared readiness flags"
    );

    // Idle snapshot must fail closed on fuzzy expansion and combined-field search/stats
    // instead of silently returning empty results over its empty `partitions` vec.
    let probe_tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let fuzzy_params = FtsSearchParams::new().with_fuzziness(Some(1));
    assert!(
        snapshot
            .expand_fuzzy_tokens(&probe_tokens, &fuzzy_params)
            .is_err(),
        "expand_fuzzy_tokens must reject idle FtsMappingSnapshot"
    );
    let live_col = crate::scalar::inverted::CombinedFieldColumn {
        column: "doc".to_owned(),
        weight: 1.0,
        indices: vec![Arc::new(inv_a.clone())],
        stale_rows: None,
    };
    let live_scorer = crate::scalar::inverted::build_combined_bm25_scorer(
        &[live_col],
        &probe_tokens,
        crate::scalar::inverted::CombinedCorpusStats::IndexOnly,
        None,
    )
    .await
    .unwrap();
    let snap_col = crate::scalar::inverted::CombinedFieldColumn {
        column: "doc".to_owned(),
        weight: 1.0,
        indices: vec![snapshot.clone()],
        stale_rows: None,
    };
    assert!(
        crate::scalar::inverted::build_combined_bm25_scorer(
            std::slice::from_ref(&snap_col),
            &probe_tokens,
            crate::scalar::inverted::CombinedCorpusStats::IndexOnly,
            None,
        )
        .await
        .is_err(),
        "build_combined_bm25_scorer must reject idle FtsMappingSnapshot"
    );
    assert!(
        crate::scalar::inverted::combined_fields_search(
            &[snap_col],
            &probe_tokens,
            &FtsSearchParams::new().with_limit(Some(10)),
            Operator::Or,
            &live_scorer,
            Arc::new(NoFilter),
            &NoOpMetricsCollector,
        )
        .await
        .is_err(),
        "combined_fields_search must reject idle FtsMappingSnapshot"
    );

    // Mixed live + idle snapshot inputs on a non-foldable prepared compound
    // query must also fail closed instead of silently skipping the snapshot.
    let live_arc = Arc::new(inv_a.clone());
    let prep_alpha = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&live_arc),
            Tokens::new(vec!["alpha".to_owned()], DocType::Text),
            &FtsSearchParams::new(),
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let prep_gamma = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&live_arc),
            Tokens::new(vec!["gamma".to_owned()], DocType::Text),
            &FtsSearchParams::new(),
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let boost_query = crate::scalar::inverted::query::FtsQuery::Boost(
        crate::scalar::inverted::query::BoostQuery::new(
            crate::scalar::inverted::query::FtsQuery::Match(
                crate::scalar::inverted::query::MatchQuery::new("alpha".to_owned()),
            ),
            crate::scalar::inverted::query::FtsQuery::Match(
                crate::scalar::inverted::query::MatchQuery::new("gamma".to_owned()),
            ),
            Some(0.5),
        ),
    );
    assert!(
        crate::scalar::inverted::compound_search_prepared_leaves(
            &[live_arc, snapshot.clone()],
            &boost_query,
            &FtsSearchParams::new().with_limit(Some(10)),
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            &[prep_alpha, prep_gamma],
        )
        .await
        .is_err(),
        "compound_search_prepared_leaves must reject mixed live/snapshot inputs"
    );

    // Active readiness must rebind a dead `PartitionPostingMetadataKey` weak
    // pointer even when every posting entry is already RAM-resident (all-resident
    // fast path), preventing subsequent per-token source reads.
    let isolated_meta_cache = LanceCache::with_capacity(8 * 1024 * 1024);
    let idx_repop = InvertedIndexPlugin
        .load_index(
            store.clone(),
            &details,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &isolated_meta_cache,
        )
        .await
        .unwrap();
    let inv_repop = idx_repop.as_any().downcast_ref::<InvertedIndex>().unwrap();
    inv_repop.partitions[0]
        .inverted_list
        .ensure_metadata_loaded()
        .await
        .unwrap();
    let replacement_v2_meta = inv_repop.partitions[0]
        .inverted_list
        .loaded_v2_metadata()
        .expect("isolated handle loaded replacement v2 metadata");
    let part0_cache = inv_a.payload_cache_ref().with_key_prefix("part-0");
    assert!(
        part0_cache
            .insert_with_key(
                &PartitionPostingMetadataKey { partition_id: 0 },
                replacement_v2_meta.clone(),
            )
            .await
    );
    async fn wait_v2_meta_retired(cache: &LanceCache, inv: &InvertedIndex) {
        for _ in 0..50 {
            let _ = cache.size_bytes().await;
            if inv.partitions[0]
                .inverted_list
                .loaded_v2_metadata()
                .is_none()
            {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    // Drain Moka's pending read/write logs so the replaced entry is retired.
    wait_v2_meta_retired(&cache, inv_a).await;
    // Old Arc was replaced and dropped, so `inv_a`'s weak metadata pointer is dead
    // even though every cache key (metadata, boundaries, posting groups) is in RAM.
    assert!(
        inv_a.partitions[0]
            .inverted_list
            .loaded_v2_metadata()
            .is_none(),
        "replacing cached PartitionPostingMetadataKey must leave old handle weak pointer dead"
    );
    assert!(
        inv_a.prewarm_residency_result(false).await.fully_resident,
        "active readiness must succeed when repopulated metadata and postings are resident"
    );
    let rebound_v2_meta = inv_a.partitions[0]
        .inverted_list
        .loaded_v2_metadata()
        .expect("active readiness must rebind dead PartitionPostingMetadataKey weak pointer in all-resident case");
    assert!(Arc::ptr_eq(&rebound_v2_meta, &replacement_v2_meta));
    reads.store(0, Ordering::Relaxed);
    assert_eq!(search_term(inv_a, "beta").await, vec![10, 20]);
    assert_eq!(
        reads.load(Ordering::Relaxed),
        0,
        "query after active readiness rebind must perform 0 source storage reads"
    );
    // Snapshot active readiness must likewise independently heal a dead shared
    // weak metadata binding in the all-resident case.
    let isolated_meta_cache_2 = LanceCache::with_capacity(8 * 1024 * 1024);
    let idx_repop_2 = InvertedIndexPlugin
        .load_index(
            store.clone(),
            &details,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &isolated_meta_cache_2,
        )
        .await
        .unwrap();
    let inv_repop_2 = idx_repop_2
        .as_any()
        .downcast_ref::<InvertedIndex>()
        .unwrap();
    inv_repop_2.partitions[0]
        .inverted_list
        .ensure_metadata_loaded()
        .await
        .unwrap();
    let replacement_v2_meta_2 = inv_repop_2.partitions[0]
        .inverted_list
        .loaded_v2_metadata()
        .expect("second isolated handle loaded replacement v2 metadata");
    isolated_meta_cache.clear().await;
    drop((
        rebound_v2_meta,
        replacement_v2_meta,
        idx_repop,
        isolated_meta_cache,
    ));
    assert!(
        part0_cache
            .insert_with_key(
                &PartitionPostingMetadataKey { partition_id: 0 },
                replacement_v2_meta_2.clone(),
            )
            .await
    );
    wait_v2_meta_retired(&cache, inv_a).await;
    assert!(
        inv_a.partitions[0]
            .inverted_list
            .loaded_v2_metadata()
            .is_none(),
        "second replacement must leave shared weak pointer dead before snapshot active readiness"
    );
    assert!(
        snapshot
            .prewarm_residency_result(false)
            .await
            .fully_resident
    );
    let rebound_from_snap = InvertedIndexPlugin
        .rebind_with_remapping(snapshot.as_ref(), store.clone(), None)
        .unwrap()
        .expect("snapshot rebinds cleanly");
    let rebound_from_snap_inv = rebound_from_snap
        .as_any()
        .downcast_ref::<InvertedIndex>()
        .unwrap();
    assert!(Arc::ptr_eq(
        &rebound_from_snap_inv.partitions[0]
            .inverted_list
            .loaded_v2_metadata()
            .expect("snapshot active readiness healed shared v2 metadata binding"),
        &replacement_v2_meta_2
    ));

    let empty_schema = Arc::new(Schema::new(vec![
        Field::new("doc", DataType::Utf8, false),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let empty_stream = || {
        Box::pin(RecordBatchStreamAdapter::new(
            empty_schema.clone(),
            futures::stream::empty(),
        ))
    };
    let dest_dir = TempObjDir::default();
    let dest_store = LanceIndexStore::new(
        Storage::local().into(),
        dest_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    );
    assert!(
        InvertedIndex::merge_segments(
            std::slice::from_ref(&snapshot),
            empty_stream(),
            &dest_store,
            &[None],
            crate::progress::noop_progress(),
        )
        .await
        .is_err(),
        "merge_segments must reject idle FtsMappingSnapshot"
    );
    let stream_sources = futures::stream::iter(vec![Ok((snapshot, None))]).boxed();
    assert!(
        InvertedIndex::merge_source_stream(
            stream_sources,
            None,
            empty_stream(),
            &dest_store,
            crate::progress::noop_progress(),
        )
        .await
        .is_err(),
        "merge_source_stream must reject idle FtsMappingSnapshot"
    );
}

/// Pin-proof replacement races & ordered-validation preservation across rebind:
/// 1. Rebinding an idle snapshot preserves `ordered_validation` so a rebound
///    handle does not rescan row addresses (`ordered_validation_visited_docs() == 0`).
/// 2. Pin-proof recovery handles evicted `DocLengthsKey` (including replacement
///    with an unnormalized `DocLengths`), `PartitionPostingMetadataKey`, and
///    `FtsPhysicalIndexCacheKey` while a live handle still pins the old `Arc`.
#[tokio::test]
async fn test_pin_proof_replacement_races_and_ordered_validation_rebind() {
    let dir = TempObjDir::default();
    let writer_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let details = write_v2_fts_docs(
        &writer_store,
        &[("alpha", 10), ("beta", 20), ("gamma", 30), ("delta", 40)],
    )
    .await;
    let store: Arc<dyn IndexStore> = writer_store.clone();

    let cache = LanceCache::with_capacity(16 * 1024 * 1024);
    let load_store = store.clone();
    let load_details = details.clone();
    let load_cache = cache.clone();
    let idx_a = InvertedIndexPlugin
        .get_or_insert_in_cache(
            store.clone(),
            None,
            &cache,
            async move {
                InvertedIndexPlugin
                    .load_index(
                        load_store,
                        &load_details,
                        crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
                        None,
                        &load_cache,
                    )
                    .await
            }
            .boxed(),
        )
        .await
        .unwrap();
    let inv_a = idx_a.as_any().downcast_ref::<InvertedIndex>().unwrap();
    inv_a.prewarm().await.unwrap();
    assert!(
        inv_a.partitions[0]
            .docs
            .modern()
            .unwrap()
            .has_resident_ordered_unremapped_addresses()
    );

    // Pin live Arcs from handle A, then clear the cache to simulate eviction
    // while in-flight queries still hold `Arc` references.
    let pinned_v2 = inv_a.partitions[0]
        .inverted_list
        .loaded_v2_metadata()
        .expect("v2 metadata resident");
    let pinned_lengths = inv_a.partitions[0]
        .docs
        .modern()
        .unwrap()
        .cached_lengths()
        .expect("doc lengths resident");
    let pinned_phys = inv_a
        .physical_handle_ref()
        .expect("physical handle attached")
        .clone();

    cache.clear().await;
    // Pin-proof readiness detects eviction even though local weak pointers still upgrade.
    assert!(
        !inv_a.prewarm_residency_result(false).await.fully_resident,
        "evicted cache must report non-resident even while caller pins Arcs"
    );
    // Re-prewarming must re-admit every evicted key cleanly.
    inv_a.prewarm().await.unwrap();
    assert!(inv_a.prewarm_residency_result(false).await.fully_resident);

    // Explicit replacement race A -> B on `DocLengthsKey`: replace the cached
    // entry with an unnormalized `DocLengths` (`scoring_ready() == false`) while
    // `pinned_lengths` (`A`) stays pinned by a concurrent reader.
    let unnorm_b = Arc::new(
        crate::scalar::inverted::documents::DocLengths::try_new_for_test(
            arrow::buffer::ScalarBuffer::from(vec![1_u32, 1, 1, 1]),
            4,
            None,
            true,
            "part_0_docs.lance",
        )
        .unwrap(),
    );
    assert!(!unnorm_b.scoring_ready());
    let part0_cache = inv_a.payload_cache_ref().with_key_prefix("part-0");
    assert!(
        part0_cache
            .insert_with_key(&DocLengthsKey { partition_id: 0 }, unnorm_b.clone())
            .await
    );
    assert!(
        !inv_a.prewarm_residency_result(false).await.fully_resident,
        "unnormalized replacement DocLengths in cache must report non-resident even while old normalized Arc is pinned"
    );
    inv_a.prewarm().await.unwrap();
    assert!(
        unnorm_b.scoring_ready(),
        "prewarm must initialize quantized norms on replacement DocLengths B"
    );
    assert!(
        Arc::ptr_eq(
            &inv_a.partitions[0]
                .docs
                .modern()
                .unwrap()
                .cached_lengths()
                .unwrap(),
            &unnorm_b
        ),
        "live handle must rebind its shared_lengths weak pointer to replacement B"
    );
    assert!(inv_a.prewarm_residency_result(false).await.fully_resident);

    // Explicit replacement race P1 -> P2 on `FtsPhysicalIndexCacheKey`: overwrite
    // the cache key with a distinct `Arc<PhysicalInvertedIndex>` (`P2`) while
    // handle A still pins `P1`.
    let isolated_cache = LanceCache::with_capacity(8 * 1024 * 1024);
    let idx_p2 = InvertedIndexPlugin
        .load_index(
            store.clone(),
            &details,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &isolated_cache,
        )
        .await
        .unwrap();
    let inv_p2 = idx_p2.as_any().downcast_ref::<InvertedIndex>().unwrap();
    let phys_p2 = inv_p2.physical_handle_ref().unwrap().clone();
    assert!(!Arc::ptr_eq(&pinned_phys, &phys_p2));
    let phys_key = inv_a.physical_key_ref().unwrap();
    assert!(
        inv_a
            .payload_cache_ref()
            .insert_with_key(phys_key, phys_p2)
            .await
    );
    assert!(
        !inv_a.prewarm_residency_result(false).await.fully_resident,
        "replaced FtsPhysicalIndexCacheKey (P1 -> P2) must report non-resident for handle holding P1"
    );
    inv_a.prewarm().await.unwrap();
    assert!(inv_a.prewarm_residency_result(false).await.fully_resident);
    let restored_phys = inv_a
        .payload_cache_ref()
        .get_resident_with_key(phys_key)
        .await
        .expect("FtsPhysicalIndexCacheKey republished");
    assert!(
        Arc::ptr_eq(&restored_phys, &pinned_phys),
        "prewarm must republish live handle's P1 into FtsPhysicalIndexCacheKey"
    );

    drop((pinned_v2, pinned_lengths, pinned_phys));

    // Rebind from the cached snapshot: `ordered_validation` is preserved across
    // rebind without rescanning row addresses.
    let snapshot_dyn = InvertedIndexPlugin
        .cache_snapshot(inv_a)
        .unwrap()
        .expect("verified snapshot");
    let rebound_dyn = InvertedIndexPlugin
        .rebind_with_remapping(snapshot_dyn.as_ref(), store.clone(), None)
        .unwrap()
        .expect("snapshot rebinds while physical handle is resident");
    let rebound = rebound_dyn
        .as_any()
        .downcast_ref::<InvertedIndex>()
        .unwrap();
    let proj = rebound.partitions[0]
        .docs
        .modern()
        .unwrap()
        .resident_address_projection()
        .expect("resident projection preserved across rebind");
    let visited_before = proj.ordered_validation_visited_docs();
    assert!(proj.dense_and_strictly_ascending());
    assert_eq!(
        proj.ordered_validation_visited_docs(),
        visited_before,
        "rebound handle must reuse shared ordered_validation without rescanning"
    );
}

/// Concurrent legacy opens coalesced inside Moka `get_or_insert_with_key`:
/// 1. Unpartitioned 0.27.0 legacy index (missing `metadata.lance`, present `tokens.lance`);
/// 2. Partitioned V1 non-V2 index (triggers `PHYSICAL_LEGACY_POSTING_SENTINEL`);
/// 3. Concrete I/O error on `metadata.lance` when `tokens.lance` is absent (waiter
///    recovers concrete `Error::IO` rather than returning a sentinel string).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_concurrent_legacy_open_fallback_on_moka() {
    use std::time::Duration;

    // 1. Real 0.27.0 unpartitioned legacy fixture: coalesce leader + waiter on Moka.
    {
        let legacy_fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../test_data/0.27.0/legacy_fts_index/_indices/14e07e1c-324a-4bae-bc3a-753ed66d41fc",
        );
        let legacy_obj_path = lance_io::storage::Path::from_filesystem_path(&legacy_fixture_path)
            .expect("valid legacy fixture path");

        let leader_entered = Arc::new(tokio::sync::Notify::new());
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(Some(release_rx)));
        let metadata_calls = Arc::new(AtomicUsize::new(0));

        let wrapper = VerifiedRequestWrapper::default();
        let entered_clone = leader_entered.clone();
        let rx_clone = release_rx.clone();
        let calls_clone = metadata_calls.clone();
        wrapper.policy.lock().unwrap().set_before_policy(
            "pause_legacy_metadata",
            Arc::new(move |_, path| {
                if path.filename() == Some(crate::scalar::inverted::METADATA_FILE)
                    && calls_clone.fetch_add(1, Ordering::SeqCst) == 0
                {
                    entered_clone.notify_one();
                    if let Some(rx) = rx_clone.lock().unwrap().take() {
                        let _ = rx.recv_timeout(Duration::from_secs(5));
                    }
                }
                Ok(())
            }),
        );
        let mut storage = Storage::local();
        storage.apply_wrapper(&wrapper);
        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            Arc::new(storage),
            legacy_obj_path,
            Arc::new(LanceCache::no_cache()),
        ));
        let details =
            prost_types::Any::from_msg(&crate::pbold::InvertedIndexDetails::default()).unwrap();
        let cache = LanceCache::with_capacity(8 * 1024 * 1024);

        let t1 = tokio::spawn({
            let store = store.clone();
            let details = details.clone();
            let cache = cache.clone();
            async move {
                InvertedIndexPlugin
                    .load_index(store, &details, 0, None, &cache)
                    .await
            }
        });
        leader_entered.notified().await;

        let t2 = tokio::spawn({
            let store = store.clone();
            let details = details.clone();
            let cache = cache.clone();
            async move {
                InvertedIndexPlugin
                    .load_index(store, &details, 0, None, &cache)
                    .await
            }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            metadata_calls.load(Ordering::SeqCst),
            1,
            "second caller must coalesce behind leader in Moka single-flight"
        );
        release_tx.send(()).unwrap();

        let idx1 = t1.await.unwrap().expect("leader legacy open must succeed");
        let idx2 = t2
            .await
            .unwrap()
            .expect("coalesced waiter legacy open must succeed");
        for idx in [idx1, idx2] {
            let inv = idx.as_any().downcast_ref::<InvertedIndex>().unwrap();
            assert!(inv.is_legacy());
            let tokens = Arc::new(Tokens::new(vec!["happy".to_owned()], DocType::Text));
            let params = Arc::new(FtsSearchParams::default().with_limit(Some(10)));
            let hits = inv
                .bm25_search_documents(
                    tokens,
                    params,
                    Operator::Or,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                )
                .await
                .unwrap();
            assert_eq!(hits.len(), 1);
        }
    }

    // 2. Partitioned legacy non-`POSTING_COL` layout (triggers
    // `PHYSICAL_LEGACY_POSTING_SENTINEL` -> `load_direct_partitioned`):
    // copy the real 0.27.0 legacy `tokens/invert/docs` files into partition 0
    // with `metadata.lance` (`TokenSetFormat::Arrow`) and coalesce leader +
    // waiter on Moka.
    {
        let legacy_src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../test_data/0.27.0/legacy_fts_index/_indices/14e07e1c-324a-4bae-bc3a-753ed66d41fc",
        );
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let dir_path = std::path::Path::new(dir.as_str());
        std::fs::copy(
            legacy_src.join("tokens.lance"),
            dir_path.join("part_0_tokens.lance"),
        )
        .unwrap();
        std::fs::copy(
            legacy_src.join("invert.lance"),
            dir_path.join("part_0_invert.lance"),
        )
        .unwrap();
        std::fs::copy(
            legacy_src.join("docs.lance"),
            dir_path.join("part_0_docs.lance"),
        )
        .unwrap();

        let obj_path = lance_io::storage::Path::from_filesystem_path(dir_path).unwrap();
        let writer_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            obj_path.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let mut meta_writer = writer_store
            .new_index_file(
                crate::scalar::inverted::METADATA_FILE,
                Arc::new(Schema::empty()),
            )
            .await
            .unwrap();
        let metadata = HashMap::from([
            (
                "partitions".to_owned(),
                serde_json::to_string(&vec![0_u64]).unwrap(),
            ),
            (
                "params".to_owned(),
                serde_json::to_string(&InvertedIndexParams::default()).unwrap(),
            ),
            (
                TOKEN_SET_FORMAT_KEY.to_owned(),
                TokenSetFormat::Arrow.to_string(),
            ),
        ]);
        meta_writer.finish_with_metadata(metadata).await.unwrap();

        let details =
            prost_types::Any::from_msg(&crate::pbold::InvertedIndexDetails::default()).unwrap();

        let leader_entered = Arc::new(tokio::sync::Notify::new());
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(Some(release_rx)));
        let invert_calls = Arc::new(AtomicUsize::new(0));

        let wrapper = VerifiedRequestWrapper::default();
        let entered_clone = leader_entered.clone();
        let rx_clone = release_rx.clone();
        let calls_clone = invert_calls.clone();
        wrapper.policy.lock().unwrap().set_before_policy(
            "pause_legacy_v1_posting",
            Arc::new(move |_, path| {
                if path.filename() == Some("part_0_invert.lance")
                    && calls_clone.fetch_add(1, Ordering::SeqCst) == 0
                {
                    entered_clone.notify_one();
                    if let Some(rx) = rx_clone.lock().unwrap().take() {
                        let _ = rx.recv_timeout(Duration::from_secs(5));
                    }
                }
                Ok(())
            }),
        );
        let mut storage = Storage::local();
        storage.apply_wrapper(&wrapper);
        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            Arc::new(storage),
            obj_path,
            Arc::new(LanceCache::no_cache()),
        ));
        let cache = LanceCache::with_capacity(8 * 1024 * 1024);

        let t1 = tokio::spawn({
            let store = store.clone();
            let details = details.clone();
            let cache = cache.clone();
            async move {
                InvertedIndexPlugin
                    .load_index(store, &details, 0, None, &cache)
                    .await
            }
        });
        leader_entered.notified().await;

        let t2 = tokio::spawn({
            let store = store.clone();
            let details = details.clone();
            let cache = cache.clone();
            async move {
                InvertedIndexPlugin
                    .load_index(store, &details, 0, None, &cache)
                    .await
            }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            invert_calls.load(Ordering::SeqCst),
            1,
            "second caller must coalesce behind leader on partitioned LegacyV1 open"
        );
        release_tx.send(()).unwrap();

        let idx1 = t1
            .await
            .unwrap()
            .expect("leader partitioned LegacyV1 open must succeed");
        let idx2 = t2
            .await
            .unwrap()
            .expect("coalesced waiter partitioned LegacyV1 open must succeed");
        for idx in [idx1, idx2] {
            let inv = idx.as_any().downcast_ref::<InvertedIndex>().unwrap();
            assert!(
                inv.physical_handle_ref().is_none(),
                "LegacyV1 non-POSTING_COL partition must fall back to load_direct_partitioned"
            );
            assert!(
                inv.partitions[0].inverted_list.is_legacy_layout(),
                "fixture must exercise the real LegacyV1 (no POSTING_COL) layout"
            );
            let token_id = inv.partitions[0]
                .tokens
                .get("happy")
                .expect("legacy partition dictionary contains 'happy'");
            let posting_list = inv.partitions[0]
                .inverted_list
                .posting_list(token_id, false, &NoOpMetricsCollector)
                .await
                .expect("fallback direct reader can serve LegacyV1 posting list");
            assert_eq!(posting_list.len(), 1);
        }
    }

    // 3. One-shot transient `metadata.lance` I/O failure on a real V2 index
    // (no `tokens.lance`; any retry of `metadata.lance` would succeed): both
    // leader and coalesced waiter must preserve the exact original `Error::IO`
    // without retrying `metadata.lance` or returning an internal sentinel.
    {
        let dir = TempObjDir::default();
        let writer_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let details = write_v2_fts_docs(&writer_store, &[("alpha", 1), ("beta", 2)]).await;

        let leader_entered = Arc::new(tokio::sync::Notify::new());
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(Some(release_rx)));
        let metadata_calls = Arc::new(AtomicUsize::new(0));

        let wrapper = VerifiedRequestWrapper::default();
        let entered_clone = leader_entered.clone();
        let rx_clone = release_rx.clone();
        let calls_clone = metadata_calls.clone();
        wrapper.policy.lock().unwrap().set_before_policy(
            "fail_metadata_io_once",
            Arc::new(move |_, path| {
                if path.filename() == Some(crate::scalar::inverted::METADATA_FILE)
                    && calls_clone.fetch_add(1, Ordering::SeqCst) == 0
                {
                    entered_clone.notify_one();
                    if let Some(rx) = rx_clone.lock().unwrap().take() {
                        let _ = rx.recv_timeout(Duration::from_secs(5));
                    }
                    return Err(Error::io("simulated one-shot metadata.lance I/O failure"));
                }
                Ok(())
            }),
        );
        let mut storage = Storage::local();
        storage.apply_wrapper(&wrapper);
        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            Arc::new(storage),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let cache = LanceCache::with_capacity(8 * 1024 * 1024);

        let t1 = tokio::spawn({
            let store = store.clone();
            let details = details.clone();
            let cache = cache.clone();
            async move {
                InvertedIndexPlugin
                    .load_index(
                        store,
                        &details,
                        crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
                        None,
                        &cache,
                    )
                    .await
            }
        });
        leader_entered.notified().await;

        let t2 = tokio::spawn({
            let store = store.clone();
            let details = details.clone();
            let cache = cache.clone();
            async move {
                InvertedIndexPlugin
                    .load_index(
                        store,
                        &details,
                        crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
                        None,
                        &cache,
                    )
                    .await
            }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(metadata_calls.load(Ordering::SeqCst), 1);
        release_tx.send(()).unwrap();

        for err in [
            t1.await.unwrap().unwrap_err(),
            t2.await.unwrap().unwrap_err(),
        ] {
            assert!(
                matches!(err.find_root(), Error::IO { .. }),
                "expected concrete Error::IO root, got {err:?}"
            );
            assert!(
                err.to_string()
                    .contains("simulated one-shot metadata.lance I/O failure"),
                "expected original I/O failure message, got {err}"
            );
        }
        assert_eq!(
            metadata_calls.load(Ordering::SeqCst),
            1,
            "coalesced waiter must receive leader's original Error::IO without re-opening metadata.lance"
        );
    }
}

/// Verified `FtsMappingSnapshot` DeepSizeOf accounting: snapshot entries must
/// report positive child weight that scales with partition count while staying
/// strictly lightweight (excluding `PhysicalInvertedIndex` payload weight).
#[tokio::test]
async fn test_mapping_snapshot_deep_size_accounting() {
    let dir_one = TempObjDir::default();
    let store_one = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_one.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let details_one = write_v2_fts_docs(&store_one, &[("alpha", 1), ("beta", 2)]).await;

    let dir_two = TempObjDir::default();
    let store_two = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_two.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let params = InvertedIndexParams::default()
        .stem(false)
        .remove_stop_words(false)
        .format_version(InvertedListFormatVersion::V2);
    let format_version = params.resolved_format_version();
    for (part_id, term, row_id) in [(0_u64, "alpha", 10_u64), (1_u64, "beta", 20_u64)] {
        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            part_id,
            false,
            TokenSetFormat::default(),
            format_version,
            params.posting_block_size(),
        )
        .with_identity_column(ROW_ADDR);
        builder.tokens.get_or_add(term);
        let mut posting = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false,
            format_version.posting_tail_codec(),
            params.posting_block_size(),
        );
        posting.add(0, PositionRecorder::Count(1));
        builder.posting_lists.push(posting);
        builder.docs.append(row_id, 3);
        builder.write(store_two.as_ref()).await.unwrap();
    }
    write_test_metadata(&store_two, vec![0, 1], params).await;
    let details_two = prost_types::Any::from_msg(&crate::pbold::InvertedIndexDetails {
        document_granularity: crate::pbold::inverted_index_details::DocumentGranularity::Row as i32,
        ..Default::default()
    })
    .unwrap();

    let cache = LanceCache::with_capacity(8 * 1024 * 1024);
    let idx_one = InvertedIndexPlugin
        .load_index(
            store_one,
            &details_one,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &cache,
        )
        .await
        .unwrap();
    let inv_one = idx_one.as_any().downcast_ref::<InvertedIndex>().unwrap();
    let snap_one_dyn = InvertedIndexPlugin
        .cache_snapshot(inv_one)
        .unwrap()
        .expect("1-partition verified snapshot");
    let snap_one = snap_one_dyn
        .as_any()
        .downcast_ref::<InvertedIndex>()
        .unwrap();

    let idx_two = InvertedIndexPlugin
        .load_index(
            store_two,
            &details_two,
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            &cache,
        )
        .await
        .unwrap();
    let inv_two = idx_two.as_any().downcast_ref::<InvertedIndex>().unwrap();
    let snap_two_dyn = InvertedIndexPlugin
        .cache_snapshot(inv_two)
        .unwrap()
        .expect("2-partition verified snapshot");
    let snap_two = snap_two_dyn
        .as_any()
        .downcast_ref::<InvertedIndex>()
        .unwrap();

    let mut ctx = lance_core::deepsize::Context::default();
    let snap_one_children = snap_one.deep_size_of_children(&mut ctx);
    let mut ctx2 = lance_core::deepsize::Context::default();
    let snap_two_children = snap_two.deep_size_of_children(&mut ctx2);
    assert!(
        snap_one_children > 0,
        "FtsMappingSnapshot must report non-zero DeepSizeOf child memory"
    );
    assert!(
        snap_two_children > snap_one_children,
        "FtsMappingSnapshot DeepSizeOf ({snap_two_children}) must scale with partition count (> {snap_one_children})"
    );
}
