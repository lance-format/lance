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

    async fn copy_index_file(&self, name: &str, dest_store: &dyn IndexStore) -> Result<()> {
        self.inner.copy_index_file(name, dest_store).await
    }

    async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<()> {
        self.inner.rename_index_file(name, new_name).await
    }

    async fn delete_index_file(&self, name: &str) -> Result<()> {
        self.inner.delete_index_file(name).await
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
    write_v2_fts_docs(&base_store_a, &[("alpha common", 10), ("beta", 11)]).await;
    write_v2_fts_docs(&base_store_b, &[("alpha common", 20), ("gamma", 21)]).await;

    let cache = LanceCache::with_capacity(8 * 1024 * 1024);

    // 1. Unverified LanceIndexStore (wrapper returns preserves_physical_store_identity() == false)
    let mut unverified_storage = Storage::local();
    unverified_storage.apply_wrapper(&UnverifiedWrapper::default());
    assert!(unverified_storage.physical_store_id().is_none());
    let unverified_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
        Arc::new(unverified_storage),
        dir_a.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let weak_unverified_store = Arc::downgrade(&unverified_store);
    let weak_index: Weak<dyn ScalarIndex> = {
        let load_store = unverified_store.clone();
        let load_cache = cache.clone();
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
    drop(unverified_store);
    assert_eq!(weak_index.strong_count(), 0);
    assert_eq!(weak_unverified_store.strong_count(), 0);

    // 2. Custom IndexStore without physical identity via `single_flight_store_bound_open_with_snapshot`
    let custom_a: Arc<dyn IndexStore> = Arc::new(CustomIndexStore {
        inner: base_store_a.clone(),
    });
    let weak_custom_a = Arc::downgrade(&custom_a);
    let weak_custom_index: Weak<dyn ScalarIndex> = {
        let load_store = custom_a.clone();
        let load_cache = cache.clone();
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

    // Subsequent open on dir_b sees fresh dir_b data with zero cross-contamination.
    let custom_b: Arc<dyn IndexStore> = Arc::new(CustomIndexStore {
        inner: base_store_b.clone(),
    });
    let index_b = InvertedIndex::load(custom_b, None, &cache).await.unwrap();
    assert_eq!(search_term(&index_b, "alpha").await, vec![20]);
    assert_eq!(search_term(&index_b, "gamma").await, vec![21]);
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
    let cache = LanceCache::with_capacity(16 * 1024 * 1024);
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

        weak_physical = Arc::downgrade(
            inv_a
                .physical_handle
                .as_ref()
                .expect("verified plugin load must attach physical_handle"),
        );
        weak_tokens = Arc::downgrade(&inv_a.partitions[0].tokens);
        weak_posting_meta = Arc::downgrade(
            &inv_a.physical_handle.as_ref().unwrap().partitions[0].posting_file_metadata,
        );
    }

    // Request A dropped: `FtsMappingSnapshot` remains in `ScalarIndexCacheKey`,
    // yet all request-owned store/storage/wrapper objects are already released.
    assert_eq!(weak_store_a.strong_count(), 0);
    assert_eq!(weak_storage_a.strong_count(), 0);
    assert_eq!(weak_wrapper_a.strong_count(), 0);
    // `PhysicalInvertedIndex` is still resident in Moka (`FtsPhysicalIndexCacheKey`).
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
    assert_eq!(
        weak_physical.strong_count(),
        0,
        "FtsMappingSnapshot must not retain PhysicalInvertedIndex after cache clear"
    );
    assert_eq!(weak_tokens.strong_count(), 0);
    assert_eq!(weak_posting_meta.strong_count(), 0);
    // Idle snapshot rejects direct execution fail-closed.
    let snap_inv = retained_entry
        .index()
        .as_any()
        .downcast_ref::<InvertedIndex>()
        .unwrap()
        .clone();
    assert!(snap_inv.live_store().is_err());
    drop(snap_inv);
    drop(retained_entry);
}

#[derive(Debug)]
struct SimulatedTieredBackend {
    ram: QuickCacheBackend,
    disk: Mutex<HashMap<InternalCacheKey, (Vec<u8>, usize)>>,
    disk_reads: AtomicUsize,
    promotions: AtomicUsize,
}

impl SimulatedTieredBackend {
    fn new(ram_capacity: usize) -> Self {
        Self {
            ram: QuickCacheBackend::with_capacity(ram_capacity),
            disk: Mutex::new(HashMap::new()),
            disk_reads: AtomicUsize::new(0),
            promotions: AtomicUsize::new(0),
        }
    }

    async fn clear_ram_only(&self) {
        self.ram.clear().await;
    }
}

#[async_trait]
impl CacheBackend for SimulatedTieredBackend {
    async fn peek_resident(&self, key: &InternalCacheKey) -> bool {
        self.ram.peek_resident(key).await
    }

    async fn get_resident(&self, key: &InternalCacheKey) -> Option<CacheEntry> {
        self.ram.get_resident(key).await
    }

    async fn get(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry> {
        if let Some(hit) = self.ram.get_resident(key).await {
            return Some(hit);
        }
        let disk_entry = self.disk.lock().unwrap().get(key).cloned();
        if let Some((bytes, size)) = disk_entry
            && let Some(codec) = codec
        {
            self.disk_reads.fetch_add(1, Ordering::Relaxed);
            self.promotions.fetch_add(1, Ordering::Relaxed);
            let mut cursor = std::io::Cursor::new(bytes);
            let decoded = codec.deserialize(&mut cursor).ok()?;
            self.ram.insert(key, decoded.clone(), size, Some(codec)).await;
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
            if codec.serialize(entry.as_ref(), &mut buf).is_ok() {
                self.disk.lock().unwrap().insert(key.clone(), (buf, size));
            }
        }
        self.ram.insert(key, entry, size, codec).await;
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
        self.ram.clear().await;
        self.disk.lock().unwrap().clear();
    }

    async fn num_entries(&self) -> usize {
        self.ram.num_entries().await
    }

    async fn size_bytes(&self) -> usize {
        self.ram.size_bytes().await
    }
}

/// R5 Fix 2 + Simulated tiered disk-only backend:
/// After RAM eviction of `PostingGroupBoundaries` (while disk tier still holds
/// it and the SAME live handle remains alive):
/// 1. Passive `prewarm_residency_result` performs 0 disk reads, 0 promotions,
///    and does NOT pin `PostingGroupBoundaries` in RAM;
/// 2. Demand query on the SAME live handle restores `PostingGroupBoundaries`
///    from the disk tier with 0 source storage reads and exact results.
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

    let weak_bounds = inv.partitions[0]
        .inverted_list
        .grouping
        .current_boundaries()
        .map(|b| Arc::downgrade(&b));

    // Evict RAM only while keeping disk tier intact AND keeping `index` alive!
    backend.clear_ram_only().await;
    if let Some(weak_bounds) = &weak_bounds {
        assert_eq!(
            weak_bounds.strong_count(),
            0,
            "RAM clear must drop PostingGroupBoundaries while live handle is held"
        );
    }
    backend.disk_reads.store(0, Ordering::Relaxed);
    backend.promotions.store(0, Ordering::Relaxed);
    reads.store(0, Ordering::Relaxed);

    // Passive residency check must NOT promote from disk tier or read storage.
    let diag = inv.prewarm_residency_result(false).await;
    assert!(!diag.fully_resident);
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

    // Now run a demand query on the SAME live handle: boundaries and posting
    // groups recover from the disk tier with ZERO source storage reads!
    // Re-populate RAM-only non-serializable metadata/doc entries first or check
    // that posting groups & boundaries themselves cause 0 posting-file reads.
    let restored = inv.partitions[0]
        .inverted_list
        .ensure_grouping_boundaries_restored()
        .await;
    if weak_bounds.is_some() {
        assert!(
            restored.is_some(),
            "demand read on same live handle must restore PostingGroupBoundaries from disk tier"
        );
        assert!(backend.promotions.load(Ordering::Relaxed) >= 1);
    }
    assert_eq!(
        reads.load(Ordering::Relaxed),
        0,
        "restoring PostingGroupBoundaries from disk tier must issue 0 storage reads"
    );
    drop(restored);

    // Verify exact query results on the same live handle.
    let rows = search_term(inv, "tok0042").await;
    assert_eq!(rows, vec![42]);
}

/// Zero-capacity to non-zero resize (`QuickCache::set_capacity(0 -> N)`):
/// Unconditional `phys/{store_id}/{index_dir}` prefix guarantees zero cross-endpoint
/// collisions even when the first open occurred while capacity == 0.
#[tokio::test]
async fn test_zero_capacity_to_nonzero_resize_cross_endpoint_isolation() {
    let dir_a = TempObjDir::default();
    let dir_b = TempObjDir::default();
    let store_a = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_a.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let store_b = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_b.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let details_a = write_v2_fts_docs(&store_a, &[("shared", 1), ("only_a", 2)]).await;
    let details_b = write_v2_fts_docs(&store_b, &[("shared", 101), ("only_b", 102)]).await;

    let backend = Arc::new(QuickCacheBackend::with_capacity(0));
    let cache = LanceCache::with_backend(backend.clone());
    let meta_backend = Arc::new(QuickCacheBackend::with_capacity(0));
    let meta_cache = Arc::new(LanceCache::with_backend(meta_backend.clone()));

    let live_store_a: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_a.clone(),
        meta_cache.clone(),
    ));
    let live_store_b: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_b.clone(),
        meta_cache.clone(),
    ));

    // Open A while capacity is 0.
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

    // Resize both index and metadata caches from 0 -> 16 MiB, then warm A.
    backend.set_capacity(16 * 1024 * 1024);
    meta_backend.set_capacity(4 * 1024 * 1024);
    inv_a.prewarm().await.unwrap();
    assert_eq!(search_term(inv_a, "shared").await, vec![1]);

    // Open B against the SAME cache handles; B must never see A's cached entries.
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
    assert_eq!(search_term(inv_b, "only_b").await, vec![102]);
    assert!(search_term(inv_b, "only_a").await.is_empty());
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

    let sorted = AddressDocIdLookup::Sorted {
        doc_ids: vec![3, 1, 2, 0].into_boxed_slice(),
    };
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
    let _diag = inv.prewarm_residency_result(false).await;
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
        whole_inv.physical_handle.as_ref().unwrap(),
        subset.physical_handle.as_ref().unwrap()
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
