// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::record_batch;
use futures::stream::BoxStream;
use lance_core::cache::{
    CacheBackend, CacheCodec, CacheEntry, CacheLoader, CacheMetricsKind, InternalCacheKey,
    LanceCache, MokaCacheBackend, QuickCacheBackend,
};
use lance_core::datatypes::{FieldId, Schema};
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_file::version::ConcreteFileVersion;
use lance_io::storage::StorageParams;
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as StorageResult,
    StorageBackend,
};
use lance_table::format::{DataStorageFormat, IndexMetadata, Manifest};
use lance_table::io::commit::external_manifest::{
    ExternalManifestCommitHandler, ExternalManifestStore,
};
use lance_table::io::commit::{
    ManifestLocation, ManifestNamingScheme, write_manifest_file_to_path,
};
use prost_types::Any;
use uuid::Uuid;

use crate::{TableBuilder, TableSession};

#[derive(Default, Debug)]
struct RequestCounters {
    head_count: AtomicUsize,
    get_count: AtomicUsize,
    suffix_get_count: AtomicUsize,
    get_bytes: AtomicUsize,
    manifest_get_count: AtomicUsize,
    manifest_get_bytes: AtomicUsize,
    if_match_count: AtomicUsize,
    reject_suffix: AtomicBool,
    reject_if_match: AtomicBool,
    strip_etag: AtomicBool,
    replace_on_first_if_match: Mutex<Option<(Path, Vec<u8>)>>,
    replace_on_if_match_call: Mutex<Option<(usize, Path, Vec<u8>)>>,
    replace_on_rejected_if_match: Mutex<Option<(Path, Vec<u8>)>>,
    clear_after_manifest_get: Mutex<Option<LanceCache>>,
    replace_after_manifest_get: Mutex<Option<(Path, Vec<u8>)>>,
}

impl RequestCounters {
    fn reset(&self) {
        self.head_count.store(0, Ordering::SeqCst);
        self.get_count.store(0, Ordering::SeqCst);
        self.suffix_get_count.store(0, Ordering::SeqCst);
        self.get_bytes.store(0, Ordering::SeqCst);
        self.manifest_get_count.store(0, Ordering::SeqCst);
        self.manifest_get_bytes.store(0, Ordering::SeqCst);
        self.if_match_count.store(0, Ordering::SeqCst);
    }

    fn heads(&self) -> usize {
        self.head_count.load(Ordering::SeqCst)
    }

    fn gets(&self) -> usize {
        self.get_count.load(Ordering::SeqCst)
    }

    fn suffix_gets(&self) -> usize {
        self.suffix_get_count.load(Ordering::SeqCst)
    }

    fn bytes(&self) -> usize {
        self.get_bytes.load(Ordering::SeqCst)
    }

    fn manifest_gets(&self) -> usize {
        self.manifest_get_count.load(Ordering::SeqCst)
    }

    fn manifest_bytes(&self) -> usize {
        self.manifest_get_bytes.load(Ordering::SeqCst)
    }

    fn if_matches(&self) -> usize {
        self.if_match_count.load(Ordering::SeqCst)
    }
}

#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn StorageBackend>,
    counters: Arc<RequestCounters>,
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore({})", self.inner)
    }
}

#[async_trait]
impl StorageBackend for CountingStore {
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
        if options.head {
            self.counters.head_count.fetch_add(1, Ordering::SeqCst);
            let mut res = self.inner.get_opts(location, options).await?;
            if self.counters.strip_etag.load(Ordering::SeqCst) {
                res.meta.e_tag = None;
            }
            return Ok(res);
        }
        if options.range.is_none() && options.suffix.is_some() {
            if self.counters.reject_suffix.load(Ordering::SeqCst) {
                return Err(StorageError::NotSupported {
                    source: "suffix range disabled in test".into(),
                });
            }
            self.counters
                .suffix_get_count
                .fetch_add(1, Ordering::SeqCst);
        }
        if options.if_match.is_some() {
            let call_num = self.counters.if_match_count.fetch_add(1, Ordering::SeqCst) + 1;
            let replacement = self
                .counters
                .replace_on_first_if_match
                .lock()
                .unwrap()
                .take();
            if let Some((replace_path, payload)) = replacement {
                self.inner
                    .put_opts(&replace_path, payload.into(), PutOptions::default())
                    .await?;
                return Err(StorageError::Precondition {
                    path: location.to_string(),
                    source: "manifest replaced before conditional read".into(),
                });
            }
            let nth_replacement = {
                let mut guard = self.counters.replace_on_if_match_call.lock().unwrap();
                if guard.as_ref().is_some_and(|(n, _, _)| *n == call_num) {
                    guard.take().map(|(_, p, b)| (p, b))
                } else {
                    None
                }
            };
            if let Some((replace_path, payload)) = nth_replacement {
                self.inner
                    .put_opts(&replace_path, payload.into(), PutOptions::default())
                    .await?;
                return Err(StorageError::Precondition {
                    path: location.to_string(),
                    source: format!("manifest replaced on conditional read #{call_num}").into(),
                });
            }
            if self.counters.reject_if_match.load(Ordering::SeqCst) {
                let rejected_replacement = self
                    .counters
                    .replace_on_rejected_if_match
                    .lock()
                    .unwrap()
                    .take();
                if let Some((replace_path, payload)) = rejected_replacement {
                    self.inner
                        .put_opts(&replace_path, payload.into(), PutOptions::default())
                        .await?;
                }
                return Err(StorageError::NotSupported {
                    source: "if_match disabled in test".into(),
                });
            }
        }
        self.counters.get_count.fetch_add(1, Ordering::SeqCst);
        let mut res = self.inner.get_opts(location, options).await?;
        let len = res.range.end.saturating_sub(res.range.start) as usize;
        self.counters.get_bytes.fetch_add(len, Ordering::SeqCst);
        if location.as_ref().ends_with(".manifest") {
            self.counters
                .manifest_get_count
                .fetch_add(1, Ordering::SeqCst);
            self.counters
                .manifest_get_bytes
                .fetch_add(len, Ordering::SeqCst);
            let replacement = self
                .counters
                .replace_after_manifest_get
                .lock()
                .unwrap()
                .take();
            if let Some((replace_path, payload)) = replacement {
                self.inner
                    .put_opts(&replace_path, payload.into(), PutOptions::default())
                    .await?;
            }
            let cache_to_clear = self
                .counters
                .clear_after_manifest_get
                .lock()
                .unwrap()
                .take();
            if let Some(cache) = cache_to_clear {
                cache.clear().await;
            }
        }
        if self.counters.strip_etag.load(Ordering::SeqCst) {
            res.meta.e_tag = None;
        }
        Ok(res)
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
        locations: BoxStream<'static, StorageResult<Path>>,
    ) -> BoxStream<'static, StorageResult<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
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

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StorageResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> StorageResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[derive(Debug)]
struct CountingWrapper(Arc<RequestCounters>);

impl BackendWrapper for CountingWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(CountingStore {
            inner: original,
            counters: self.0.clone(),
        })
    }
}

fn private_session(index_cap: usize, meta_cap: usize) -> Arc<TableSession> {
    Arc::new(
        TableSession::with_caches(
            LanceCache::with_backend_and_metrics_kind(
                Arc::new(QuickCacheBackend::with_capacity(index_cap)),
                CacheMetricsKind::Index,
            ),
            LanceCache::with_backend_and_metrics_kind(
                Arc::new(QuickCacheBackend::with_capacity(meta_cap)),
                CacheMetricsKind::Metadata,
            ),
            Default::default(),
        )
        .with_private_metadata_cache(),
    )
}

async fn write_table_with_index(
    uri: &str,
    extra_config_bytes: usize,
) -> (Path, u64, IndexMetadata) {
    let builder = TableBuilder::from_uri(uri);
    let (store, base, _) = builder.build_storage().await.unwrap();
    let batch = record_batch!(("id", Int32, [1, 2, 3])).unwrap();
    let schema = Schema::try_from(batch.schema().as_ref()).unwrap();
    let mut manifest = Manifest::new(
        schema,
        Arc::new(vec![]),
        DataStorageFormat::new(ConcreteFileVersion::V2_1),
        HashMap::new(),
    );
    if extra_config_bytes > 0 {
        manifest
            .config
            .insert("pad".to_string(), "x".repeat(extra_config_bytes));
    }
    let index = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "vec_idx".into(),
        fields: vec![FieldId::from(0)],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: None,
        index_details: Some(Arc::new(Any {
            type_url: "type.googleapis.com/example.TestIndex".into(),
            value: vec![1, 2, 3, 4],
        })),
        index_version: 1,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: HashMap::new(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let manifest_path = ManifestNamingScheme::V2.manifest_path(&base, 1);
    let write_res = write_manifest_file_to_path(
        &store,
        &mut manifest,
        Some(vec![index.clone()]),
        &manifest_path,
        None,
    )
    .await
    .unwrap();
    (manifest_path, write_res.size as u64, index)
}

fn builder_with_counter(
    uri: &str,
    counters: &Arc<RequestCounters>,
    session: Arc<TableSession>,
    block_size: Option<usize>,
) -> TableBuilder {
    let params = StorageParams {
        backend_wrappers: vec![Arc::new(CountingWrapper(counters.clone()))],
        block_size,
        ..Default::default()
    };
    TableBuilder::from_uri(uri)
        .with_store_params(params)
        .with_session(session)
}

#[tokio::test]
async fn test_a1_explicit_cold_open_single_suffix_get_and_warm_zero_body_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    write_table_with_index(uri, 0).await;

    // 1. Private zero-cap session: explicit version open = 1 suffix GET, 0 HEADs.
    let counters = Arc::new(RequestCounters::default());
    let zero_session = private_session(0, 0);
    let table = builder_with_counter(uri, &counters, zero_session, None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(table.version_id(), 1);
    assert_eq!(counters.heads(), 0);
    assert_eq!(counters.suffix_gets(), 1);
    assert_eq!(counters.gets(), 1);

    // 2. Private cached session: cold open = 1 suffix GET, 0 HEADs; warm reopen = 1 HEAD, 0 GETs, 0 body bytes.
    let counters = Arc::new(RequestCounters::default());
    let cached_session = private_session(16 << 20, 16 << 20);
    let _cold = builder_with_counter(uri, &counters, cached_session.clone(), None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(counters.heads(), 0);
    assert_eq!(counters.suffix_gets(), 1);
    assert_eq!(counters.gets(), 1);

    counters.reset();
    let warm = builder_with_counter(uri, &counters, cached_session, None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(warm.version_id(), 1);
    assert_eq!(counters.heads(), 1);
    assert_eq!(counters.gets(), 0);
    assert_eq!(counters.bytes(), 0);

    // 3. latest_version_id() downloads 0 manifest bytes (only hint/HEAD/list).
    counters.reset();
    assert_eq!(warm.latest_version_id().await.unwrap(), 1);
    assert_eq!(counters.suffix_gets(), 0);
    assert_eq!(counters.manifest_gets(), 0);
    assert_eq!(counters.manifest_bytes(), 0);
}

#[tokio::test]
async fn pinned_open_can_reload_over_budget_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    write_table_with_index(uri, 128 << 10).await;

    let counters = Arc::new(RequestCounters::default());
    // A shared backend takes the HEAD path and cannot retain the decoded manifest.
    let session = Arc::new(TableSession::with_caches(
        LanceCache::no_cache(),
        LanceCache::no_cache(),
        Default::default(),
    ));
    let params = StorageParams {
        backend_wrappers: vec![Arc::new(CountingWrapper(counters.clone()))],
        block_size: Some(4096),
        ..Default::default()
    };
    let open = || {
        TableBuilder::from_uri(uri)
            .with_session(session.clone())
            .with_store_params(params.clone())
            .with_version(1)
            .load()
    };

    let first = open().await.unwrap();
    let first_read = counters.manifest_bytes();
    assert!(first_read > 0);

    counters.reset();
    let later = open().await.unwrap();
    assert!(!std::ptr::eq(first.manifest(), later.manifest()));
    assert_eq!(counters.manifest_bytes(), first_read);
}

#[tokio::test]
async fn test_a1_shared_zero_cap_and_shared_moka_always_use_head_cache_lookup() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    write_table_with_index(uri, 0).await;

    // Externally shared zero-capacity metadata backend (`metadata_cache_is_shared == true`).
    let shared_zero = Arc::new(TableSession::with_caches(
        LanceCache::no_cache(),
        LanceCache::with_backend_and_metrics_kind(
            Arc::new(QuickCacheBackend::with_capacity(0)),
            CacheMetricsKind::Metadata,
        ),
        Default::default(),
    ));
    let counters = Arc::new(RequestCounters::default());
    let _t = builder_with_counter(uri, &counters, shared_zero, None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(
        counters.heads(),
        1,
        "shared zero-cap backend must still HEAD + cache lookup"
    );
    assert_eq!(counters.suffix_gets(), 0);

    // Two independent sessions sharing one MokaCacheBackend:
    // Session B reopens immediately after Session A inserts (without flushing Moka stats!).
    let moka_backend: Arc<dyn CacheBackend> = Arc::new(MokaCacheBackend::with_capacity(16 << 20));
    let session_a = Arc::new(TableSession::with_caches(
        LanceCache::no_cache(),
        LanceCache::with_backend_and_metrics_kind(moka_backend.clone(), CacheMetricsKind::Metadata),
        Default::default(),
    ));
    let session_b = Arc::new(TableSession::with_caches(
        LanceCache::no_cache(),
        LanceCache::with_backend_and_metrics_kind(moka_backend, CacheMetricsKind::Metadata),
        Default::default(),
    ));

    let counters_a = Arc::new(RequestCounters::default());
    let _a = builder_with_counter(uri, &counters_a, session_a, None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(counters_a.heads(), 1);
    assert_eq!(counters_a.suffix_gets(), 0);

    let counters_b = Arc::new(RequestCounters::default());
    let _b = builder_with_counter(uri, &counters_b, session_b, None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(counters_b.heads(), 1);
    assert_eq!(counters_b.gets(), 0);
    assert_eq!(counters_b.bytes(), 0);
}

#[tokio::test]
async fn test_a1_recent_manifest_saturation_and_clear_reset() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    write_table_with_index(uri, 0).await;

    let session = private_session(16 << 20, 64 << 20);
    let counters = Arc::new(RequestCounters::default());
    // Cache version 1 first.
    let _ = builder_with_counter(uri, &counters, session.clone(), None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(counters.suffix_gets(), 1);

    // Record 1,024 more distinct versions (1,025 total -> saturates tracker).
    for v in 2..=1025u64 {
        session.record_cached_manifest_version(uri, v);
    }

    // Reopening cached version 1 while saturated must HEAD + 0 body bytes.
    counters.reset();
    let _ = builder_with_counter(uri, &counters, session.clone(), None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(counters.heads(), 1);
    assert_eq!(counters.gets(), 0);
    assert_eq!(counters.bytes(), 0);

    // Clearing metadata_cache resets saturation and restores 1-RTT suffix GET.
    session.metadata_cache().cache().clear().await;
    counters.reset();
    let _ = builder_with_counter(uri, &counters, session, None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(counters.heads(), 0);
    assert_eq!(counters.suffix_gets(), 1);
}

#[tokio::test]
async fn test_a1_suffix_not_supported_and_large_manifest_consistency() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    // Make manifest larger than a 256-byte tail block.
    write_table_with_index(uri, 2048).await;

    // 1. Suffix NotSupported falls back cleanly to HEAD + GET.
    let counters = Arc::new(RequestCounters::default());
    counters.reject_suffix.store(true, Ordering::SeqCst);
    let t = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(t.version_id(), 1);
    assert!(counters.heads() >= 1);
    assert_eq!(counters.suffix_gets(), 0);

    counters.reset();
    let page = t.transaction_history(1, None, &[]).await.unwrap();
    assert_eq!(page.entries.len(), 1);
    assert_eq!(page.entries[0].version, 1);
    assert!(page.entries[0].operation.is_none());
    assert_eq!(counters.heads(), 0);
    assert_eq!(counters.manifest_gets(), 2);

    let mut location = t.state.manifest_location.clone();
    location.size = None;
    counters.reset();
    let record = crate::manifest::read_record_at(&t.state, &location, |_, _| Ok(()))
        .await
        .unwrap();
    assert_eq!(record.timestamp, page.entries[0].timestamp);
    assert_eq!(counters.heads(), 1);
    assert_eq!(counters.manifest_gets(), 2);

    // 2. Large manifest with ETag binds if_match on follow-up range read.
    let counters = Arc::new(RequestCounters::default());
    let t = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(t.version_id(), 1);
    assert_eq!(counters.heads(), 0);
    assert_eq!(counters.suffix_gets(), 1);
    assert!(counters.if_matches() >= 1);

    // 3. Large manifest when if_match returns NotSupported: discards tail and re-reads consistently.
    let counters = Arc::new(RequestCounters::default());
    counters.reject_if_match.store(true, Ordering::SeqCst);
    let t = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(t.version_id(), 1);
    assert_eq!(counters.heads(), 0);
    assert_eq!(counters.suffix_gets(), 1);
    assert!(counters.if_matches() >= 1);

    // 4. Large manifest when ETag is absent: discards tail and re-reads consistently without if_match.
    let counters = Arc::new(RequestCounters::default());
    counters.strip_etag.store(true, Ordering::SeqCst);
    let t = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(t.version_id(), 1);
    assert_eq!(counters.heads(), 0);
    assert_eq!(counters.suffix_gets(), 1);
    assert_eq!(counters.if_matches(), 0);
}

#[derive(Debug)]
struct StaticExternalStore {
    location: ManifestLocation,
}

#[async_trait]
impl ExternalManifestStore for StaticExternalStore {
    async fn get(&self, _base_uri: &str, _version: u64) -> Result<String> {
        Ok(self.location.path.to_string())
    }

    async fn get_manifest_location(
        &self,
        _base_uri: &str,
        _version: u64,
    ) -> Result<ManifestLocation> {
        Ok(self.location.clone())
    }

    async fn get_latest_version(&self, _base_uri: &str) -> Result<Option<(u64, String)>> {
        Ok(Some((
            self.location.version,
            self.location.path.to_string(),
        )))
    }

    async fn get_latest_manifest_location(
        &self,
        _base_uri: &str,
    ) -> Result<Option<ManifestLocation>> {
        Ok(Some(self.location.clone()))
    }

    async fn put_if_not_exists(
        &self,
        _base_uri: &str,
        _version: u64,
        _path: &str,
        _size: u64,
        _e_tag: Option<String>,
    ) -> Result<()> {
        Ok(())
    }

    async fn put_if_exists(
        &self,
        _base_uri: &str,
        _version: u64,
        _path: &str,
        _size: u64,
        _e_tag: Option<String>,
    ) -> Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn test_a1_external_manifest_finalized_zero_head_and_size_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (manifest_path, actual_size, _) = write_table_with_index(uri, 0).await;

    let handler = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: Arc::new(StaticExternalStore {
            location: ManifestLocation {
                version: 1,
                path: manifest_path.clone(),
                size: Some(actual_size),
                naming_scheme: ManifestNamingScheme::V2,
                e_tag: None,
                identity: None,
                last_modified: None,
            },
        }),
    });

    // Latest open on finalized external manifest: 0 HEADs, 1 suffix GET.
    let counters = Arc::new(RequestCounters::default());
    let session = private_session(16 << 20, 16 << 20);
    let t = builder_with_counter(uri, &counters, session.clone(), None)
        .with_commit_handler(handler.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(t.version_id(), 1);
    assert_eq!(counters.heads(), 0);
    assert_eq!(counters.suffix_gets(), 1);

    // Warm reopen in same session: HEAD + 0 GETs + 0 body bytes.
    counters.reset();
    let _warm = builder_with_counter(uri, &counters, session, None)
        .with_commit_handler(handler.clone())
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(counters.heads(), 1);
    assert_eq!(counters.gets(), 0);
    assert_eq!(counters.bytes(), 0);

    // Explicit cold open on fresh session: 0 HEADs, 1 suffix GET.
    counters.reset();
    let _explicit = builder_with_counter(uri, &counters, private_session(0, 0), None)
        .with_commit_handler(handler)
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(counters.heads(), 0);
    assert_eq!(counters.suffix_gets(), 1);

    // Size mismatch returns Error::CorruptFile.
    let bad_handler = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: Arc::new(StaticExternalStore {
            location: ManifestLocation {
                version: 1,
                path: manifest_path,
                size: Some(actual_size + 7),
                naming_scheme: ManifestNamingScheme::V2,
                e_tag: None,
                identity: None,
                last_modified: None,
            },
        }),
    });
    let err = builder_with_counter(uri, &counters, private_session(0, 0), None)
        .with_commit_handler(bad_handler)
        .with_version(1)
        .load()
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::CorruptFile { .. }),
        "expected CorruptFile on external size mismatch, got {err:?}"
    );
}

#[derive(Debug, Default)]
struct ZeroCapExternalBackend {
    inner: Mutex<HashMap<InternalCacheKey, CacheEntry>>,
}

#[async_trait]
impl CacheBackend for ZeroCapExternalBackend {
    async fn get(&self, key: &InternalCacheKey, _codec: Option<CacheCodec>) -> Option<CacheEntry> {
        self.inner.lock().unwrap().get(key).cloned()
    }

    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        _size_bytes: usize,
        _codec: Option<CacheCodec>,
    ) {
        self.inner.lock().unwrap().insert(*key, entry);
    }

    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        _codec: Option<CacheCodec>,
    ) -> Result<(CacheEntry, bool)> {
        if let Some(entry) = self.inner.lock().unwrap().get(key).cloned() {
            return Ok((entry, true));
        }
        let (entry, _) = loader.await?;
        self.inner.lock().unwrap().insert(*key, entry.clone());
        Ok((entry, false))
    }

    async fn clear(&self) {
        self.inner.lock().unwrap().clear();
    }

    async fn num_entries(&self) -> usize {
        self.inner.lock().unwrap().len()
    }

    async fn size_bytes(&self) -> usize {
        0
    }

    fn capacity_bytes(&self) -> Option<usize> {
        Some(0)
    }
}

#[tokio::test]
async fn test_opt_b_snapshot_index_metadata_zero_io_and_invalidation() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (_, _, expected_index) = write_table_with_index(uri, 0).await;

    // 1. cache=0 built-in QuickCacheBackend: load_index_metadata does 0 IOPS;
    //    index_cache.clear() invalidates it and forces a storage read.
    let counters = Arc::new(RequestCounters::default());
    let zero_session = private_session(0, 0);
    let table = builder_with_counter(uri, &counters, zero_session.clone(), None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    counters.reset();
    let loaded = table.load_index_metadata().await.unwrap();
    assert_eq!(loaded.as_slice(), std::slice::from_ref(&expected_index));
    assert_eq!(
        counters.gets() + counters.heads(),
        0,
        "cache=0 snapshot-retained index metadata should serve with 0 IOPS"
    );

    // Clear invalidates snapshot-retained listing.
    zero_session.index_cache().clear().await;
    counters.reset();
    let reloaded = table.load_index_metadata().await.unwrap();
    assert_eq!(reloaded.as_slice(), std::slice::from_ref(&expected_index));
    assert!(
        counters.gets() > 0,
        "index_cache.clear() must invalidate snapshot-retained listing"
    );

    // 2. Two sessions sharing a built-in MokaCacheBackend:
    //    Session B calling clear() invalidates Session A's snapshot-retained listing.
    let shared_moka: Arc<dyn CacheBackend> = Arc::new(MokaCacheBackend::no_cache());
    let session_a = Arc::new(TableSession::with_caches(
        LanceCache::with_backend_and_metrics_kind(shared_moka.clone(), CacheMetricsKind::Index),
        LanceCache::no_cache(),
        Default::default(),
    ));
    let session_b = Arc::new(TableSession::with_caches(
        LanceCache::with_backend_and_metrics_kind(shared_moka, CacheMetricsKind::Index),
        LanceCache::no_cache(),
        Default::default(),
    ));
    let counters = Arc::new(RequestCounters::default());
    let table_a = builder_with_counter(uri, &counters, session_a, None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    counters.reset();
    let _ = table_a.load_index_metadata().await.unwrap();
    assert_eq!(counters.gets(), 0);
    session_b.index_cache().clear().await;
    counters.reset();
    let _ = table_a.load_index_metadata().await.unwrap();
    assert!(
        counters.gets() > 0,
        "Session B clear() on shared built-in backend must invalidate Session A snapshot"
    );

    // 3. Zero-capacity external CacheBackend wrapper (clear_epoch() == None):
    //    skips snapshot retention so Session B clear() forces Session A to re-read storage.
    let ext_backend: Arc<dyn CacheBackend> = Arc::new(ZeroCapExternalBackend::default());
    let ext_a = Arc::new(TableSession::with_caches(
        LanceCache::with_backend_and_metrics_kind(ext_backend.clone(), CacheMetricsKind::Index),
        LanceCache::no_cache(),
        Default::default(),
    ));
    let ext_b = Arc::new(TableSession::with_caches(
        LanceCache::with_backend_and_metrics_kind(ext_backend, CacheMetricsKind::Index),
        LanceCache::no_cache(),
        Default::default(),
    ));
    let counters = Arc::new(RequestCounters::default());
    let table_ext = builder_with_counter(uri, &counters, ext_a, None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    ext_b.index_cache().clear().await;
    counters.reset();
    let _ = table_ext.load_index_metadata().await.unwrap();
    assert!(
        counters.gets() > 0,
        "external backend without clear_epoch must skip snapshot retention"
    );

    // 4. Rebinding object store wrappers resets snapshot-retained listing.
    let counters = Arc::new(RequestCounters::default());
    let table = builder_with_counter(uri, &counters, private_session(0, 0), None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    let wrapped_counters = Arc::new(RequestCounters::default());
    let wrapped = table.with_backend_wrappers([
        Arc::new(CountingWrapper(wrapped_counters.clone())) as Arc<dyn BackendWrapper>,
    ]);
    let _ = wrapped.load_index_metadata().await.unwrap();
    assert!(
        wrapped_counters.gets() > 0,
        "with_backend_wrappers must clear old store's snapshot-retained listing"
    );
}

#[tokio::test]
async fn test_opt_b_cache_zero_out_of_tail_requires_if_match_to_retain() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    // Large manifest with `offset > block_size` (64 bytes) so `index_section` sits
    // outside both the tail block and the leading prefix coalesce window.
    write_table_with_index(uri, 2048).await;

    // 1. With if_match supported: 1st load reads with if_match and retains; 2nd load is 0 IOPS.
    let counters = Arc::new(RequestCounters::default());
    let table = builder_with_counter(uri, &counters, private_session(0, 0), Some(64))
        .with_version(1)
        .load()
        .await
        .unwrap();
    counters.reset();
    let first = table.load_index_metadata().await.unwrap();
    assert_eq!(first.len(), 1);
    assert!(counters.if_matches() >= 1);
    counters.reset();
    let second = table.load_index_metadata().await.unwrap();
    assert_eq!(second.len(), 1);
    assert_eq!(counters.gets(), 0);

    // 2. With if_match NotSupported: falls back to plain read and does NOT retain on TableState.
    let counters = Arc::new(RequestCounters::default());
    counters.reject_if_match.store(true, Ordering::SeqCst);
    let table = builder_with_counter(uri, &counters, private_session(0, 0), Some(64))
        .with_version(1)
        .load()
        .await
        .unwrap();
    counters.reset();
    let _ = table.load_index_metadata().await.unwrap();
    assert!(counters.gets() > 0);
    counters.reset();
    let _ = table.load_index_metadata().await.unwrap();
    assert!(
        counters.gets() > 0,
        "unverified out-of-tail read must not retain on TableState"
    );
}

#[tokio::test]
async fn test_opt_b_cache_zero_out_of_tail_precondition_propagates_conflict() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (manifest_path, _, _) = write_table_with_index(uri, 2048).await;

    // Open with cache=0 and a 64-byte block_size so index_section is out of both tail and prefix.
    let counters = Arc::new(RequestCounters::default());
    let table = builder_with_counter(uri, &counters, private_session(0, 0), Some(64))
        .with_version(1)
        .load()
        .await
        .unwrap();

    // Simulate drop/recreate of the same URI+version with a new manifest generation (new ETag
    // and different index UUID at the same section offset).
    let (store, _) = lance_io::storage::Storage::from_uri(uri).await.unwrap();
    let mut manifest2 = table.manifest().clone();
    manifest2
        .config
        .insert("gen".to_string(), "second".to_string());
    let new_idx = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "idx_new_gen".to_string(),
        fields: vec![FieldId::from(0)],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: None,
        index_details: Some(Arc::new(Any::default())),
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: HashMap::new(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    write_manifest_file_to_path(
        &store,
        &mut manifest2,
        Some(vec![new_idx]),
        &manifest_path,
        None,
    )
    .await
    .unwrap();

    // Out-of-tail conditional read must propagate RefConflict rather than silently
    // falling back to an unconditional read of the newer generation's index UUID.
    let err = table.load_index_metadata().await.unwrap_err();
    assert!(
        matches!(err, Error::RefConflict { .. }),
        "Precondition on out-of-tail index read must return RefConflict, got {err:?}"
    );
}

#[tokio::test]
async fn test_a1_ddb_large_manifest_precondition_retry_enforces_expected_size() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (manifest_path, expected_size, _) = write_table_with_index(uri, 2048).await;

    // Build a second valid manifest with a DIFFERENT byte length for replacement.
    let alt_dir = tempfile::tempdir().unwrap();
    let alt_uri = alt_dir.path().to_str().unwrap();
    let (alt_path, alt_size, _) = write_table_with_index(alt_uri, 3072).await;
    assert_ne!(expected_size, alt_size);
    let (alt_store, _) = lance_io::storage::Storage::from_uri(alt_uri).await.unwrap();
    let alt_bytes = alt_store.read_one_all(&alt_path).await.unwrap().to_vec();

    let ext_store = Arc::new(StaticExternalStore {
        location: ManifestLocation {
            version: 1,
            path: manifest_path.clone(),
            size: Some(expected_size),
            naming_scheme: ManifestNamingScheme::V2,
            e_tag: None,
            identity: None,
            last_modified: None,
        },
    });
    let handler = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: ext_store,
    });

    // Replace the manifest with the different-sized payload when the large-manifest
    // conditional chunk read runs: retry must enforce DDB's expected_size -> CorruptFile.
    let counters = Arc::new(RequestCounters::default());
    *counters.replace_on_first_if_match.lock().unwrap() = Some((manifest_path.clone(), alt_bytes));
    let err = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
        .with_commit_handler(handler)
        .with_version(1)
        .load()
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::CorruptFile { .. }),
        "large-manifest Precondition retry must still enforce DDB expected_size, got {err:?}"
    );
}

#[tokio::test]
async fn test_a1_commit_create_and_append_then_reopen_uses_head_zero_body_bytes() {
    use crate::commit::CommitBuilder;
    use lance_table::transaction::{Operation, Transaction};

    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let counters = Arc::new(RequestCounters::default());
    let session = private_session(16 << 20, 16 << 20);
    let store_params = StorageParams {
        backend_wrappers: vec![Arc::new(CountingWrapper(counters.clone()))],
        ..Default::default()
    };

    let batch = record_batch!(("id", Int32, [1, 2])).unwrap();
    let schema = Schema::try_from(batch.schema().as_ref()).unwrap();
    let tx_create = Transaction::new(
        0,
        Operation::Overwrite {
            fragments: vec![],
            schema: schema.clone(),
            config_upsert_values: None,
            initial_bases: None,
        },
        None,
    );
    let created = CommitBuilder::new(uri)
        .with_session(session.clone())
        .with_store_params(store_params.clone())
        .execute(tx_create)
        .await
        .unwrap();
    assert_eq!(created.version_id(), 1);

    // Reopening the freshly created v1 on the same session must hit cache via HEAD (0 body bytes).
    counters.reset();
    let reopened_v1 = builder_with_counter(uri, &counters, session.clone(), None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(reopened_v1.version_id(), 1);
    assert_eq!(counters.heads(), 1);
    assert_eq!(counters.manifest_gets(), 0);
    assert_eq!(counters.manifest_bytes(), 0);

    // Append v2 on the same session, then immediately reopen explicit v2 -> HEAD + 0 body bytes.
    let tx_append = Transaction::new(1, Operation::Append { fragments: vec![] }, None);
    let appended = CommitBuilder::new(Arc::new(created))
        .with_session(session.clone())
        .with_store_params(store_params)
        .execute(tx_append)
        .await
        .unwrap();
    assert_eq!(appended.version_id(), 2);

    counters.reset();
    let reopened_v2 = builder_with_counter(uri, &counters, session, None)
        .with_version(2)
        .load()
        .await
        .unwrap();
    assert_eq!(reopened_v2.version_id(), 2);
    assert_eq!(counters.heads(), 1);
    assert_eq!(counters.manifest_gets(), 0);
    assert_eq!(counters.manifest_bytes(), 0);
}

#[tokio::test]
async fn test_opt_b_concurrent_clear_during_inflight_read_does_not_tag_new_epoch() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (_, _, expected_index) = write_table_with_index(uri, 0).await;
    let manifest_rel_path = ManifestNamingScheme::V2.manifest_path(&Path::from(""), 1);

    // 1. Builder tail prefetch path: clear() completes while manifest GET is in flight.
    // The prefetched listing must NOT be tagged with the post-clear epoch, so the first
    // load_index_metadata() re-reads from storage instead of returning pre-clear bytes.
    let session = private_session(0, 0);
    let counters = Arc::new(RequestCounters::default());
    *counters.clear_after_manifest_get.lock().unwrap() = Some(session.index_cache().clone());
    let t = builder_with_counter(uri, &counters, session.clone(), None)
        .with_version(1)
        .load()
        .await
        .unwrap();
    counters.reset();
    let loaded = t.load_index_metadata().await.unwrap();
    assert_eq!(loaded.as_ref(), std::slice::from_ref(&expected_index));
    assert!(
        counters.gets() >= 1 && counters.if_matches() >= 1,
        "post-clear load must re-read with if_match instead of using pre-clear retained listing"
    );

    // 2. Out-of-tail cache=0 path (where an inline transaction pushes `manifest_offset`
    // past `block_size` so `index_section` is neither in the tail nor in the leading
    // coalesced prefix, while `index_section` itself still fits in one `block_size` GET):
    // manifest is replaced and clear() completes after the conditional read returns
    // generation A's bytes. Current call returns A, must NOT retain A under the new
    // epoch, and the next call must issue if_match and fail with RefConflict upon seeing
    // the replaced manifest.
    let dir2 = tempfile::tempdir().unwrap();
    let uri2 = dir2.path().to_str().unwrap();
    let (manifest_path2, _, expected_index2) = write_table_with_index(uri2, 2048).await;
    {
        // Rewrite v1 with a padded inline transaction so `manifest_offset > 256` while
        // `index_section` remains `< 256` bytes.
        let (store2, _) = lance_io::storage::Storage::from_uri(uri2).await.unwrap();
        let table_tmp = TableBuilder::from_uri(uri2)
            .with_version(1)
            .load()
            .await
            .unwrap();
        let mut manifest2 = table_tmp.manifest().clone();
        let mut tx = lance_table::transaction::Transaction::new(
            0,
            lance_table::transaction::Operation::Append { fragments: vec![] },
            None,
        );
        tx.uuid = "t".repeat(300);
        write_manifest_file_to_path(
            &store2,
            &mut manifest2,
            Some(vec![expected_index2.clone()]),
            &manifest_path2,
            Some(lance_table::format::Transaction {
                inner: lance_table::format::pb::Transaction::try_from(&tx).unwrap(),
            }),
        )
        .await
        .unwrap();
    }
    let manifest_disk_path2 = dir2.path().join(manifest_rel_path.as_ref());
    let mut replaced_bytes2 = std::fs::read(&manifest_disk_path2).unwrap();
    replaced_bytes2.push(0);

    let session2 = private_session(0, 0);
    let counters2 = Arc::new(RequestCounters::default());
    let t2 = builder_with_counter(uri2, &counters2, session2.clone(), Some(256))
        .with_version(1)
        .load()
        .await
        .unwrap();
    let manifest_store_path = t2.manifest_location().path.clone();
    counters2.reset();
    *counters2.replace_after_manifest_get.lock().unwrap() =
        Some((manifest_store_path, replaced_bytes2));
    *counters2.clear_after_manifest_get.lock().unwrap() = Some(session2.index_cache().clone());

    let first = t2.load_index_metadata().await.unwrap();
    assert_eq!(first.as_ref(), std::slice::from_ref(&expected_index2));

    counters2.reset();
    let err = t2.load_index_metadata().await.unwrap_err();
    assert!(
        matches!(err, Error::RefConflict { .. }),
        "second load after concurrent replace+clear must re-read via if_match and detect replacement, got {err:?}"
    );
    assert!(counters2.if_matches() >= 1);
}

#[tokio::test]
async fn test_r1_large_manifest_prefetches_index_section_zero_extra_gets_and_etag_retry() {
    // 1. Large manifest (> block_size=256) with small leading index_section (offset <= 256):
    //    `load()` coalesces the prefix into the manifest read so `load_index_metadata()`
    //    costs 0 extra GETs even under `private_session(0, 0)`.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (manifest_path, _, expected_index) = write_table_with_index(uri, 2048).await;

    let counters = Arc::new(RequestCounters::default());
    let table = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
        .with_version(1)
        .load()
        .await
        .unwrap();
    counters.reset();
    let loaded = table.load_index_metadata().await.unwrap();
    assert_eq!(loaded.as_ref(), std::slice::from_ref(&expected_index));
    assert_eq!(
        counters.gets(),
        0,
        "large manifest with offset <= block_size must prefetch index_section with 0 extra GETs"
    );

    // 2. Same large manifest when `if_match` is NotSupported: falls back to consistent
    //    full-object reread (`hint_offset = 0`) and still yields 0 extra GETs for indices.
    let counters = Arc::new(RequestCounters::default());
    counters.reject_if_match.store(true, Ordering::SeqCst);
    let table = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
        .with_version(1)
        .load()
        .await
        .unwrap();
    counters.reset();
    let loaded = table.load_index_metadata().await.unwrap();
    assert_eq!(loaded.as_ref(), std::slice::from_ref(&expected_index));
    assert_eq!(
        counters.gets(),
        0,
        "consistent reread from hint_offset=0 must prefetch index_section with 0 extra GETs"
    );

    // 3. ETag Precondition replacement AFTER initial prefix GET succeeds (on the
    //    2nd conditional GET reading the manifest remainder), with a replacement
    //    fixture whose footer `manifest_offset` demonstrably differs and carries a
    //    different index UUID: stale prefix from call #1 must be discarded and the
    //    winning retry must expose the replacement generation's index with 0 extra GETs.
    let alt_dir = tempfile::tempdir().unwrap();
    let alt_uri = alt_dir.path().to_str().unwrap();
    let alt_builder = TableBuilder::from_uri(alt_uri);
    let (alt_store, alt_base, _) = alt_builder.build_storage().await.unwrap();
    let alt_batch = record_batch!(("id", Int32, [1, 2, 3])).unwrap();
    let alt_schema = Schema::try_from(alt_batch.schema().as_ref()).unwrap();
    let mut alt_manifest = Manifest::new(
        alt_schema,
        Arc::new(vec![]),
        DataStorageFormat::new(ConcreteFileVersion::V2_1),
        HashMap::new(),
    );
    alt_manifest
        .config
        .insert("pad".to_string(), "y".repeat(3072));
    let mut alt_index = expected_index.clone();
    alt_index.uuid = Uuid::new_v4();
    alt_index.name = "vec_idx_replacement_with_distinct_offset".into();
    let alt_path = ManifestNamingScheme::V2.manifest_path(&alt_base, 1);
    write_manifest_file_to_path(
        &alt_store,
        &mut alt_manifest,
        Some(vec![alt_index.clone()]),
        &alt_path,
        None,
    )
    .await
    .unwrap();
    assert_ne!(alt_index.uuid, expected_index.uuid);
    let (orig_store, _) = lance_io::storage::Storage::from_uri(uri).await.unwrap();
    let orig_bytes = orig_store.read_one_all(&manifest_path).await.unwrap();
    let alt_bytes = alt_store.read_one_all(&alt_path).await.unwrap().to_vec();
    let read_footer_offset = |bytes: &[u8]| -> u64 {
        u64::from_le_bytes(bytes[bytes.len() - 16..bytes.len() - 8].try_into().unwrap())
    };
    let orig_offset = read_footer_offset(&orig_bytes);
    let alt_offset = read_footer_offset(&alt_bytes);
    assert_ne!(
        orig_offset, alt_offset,
        "replacement fixture must have a distinct manifest_offset"
    );

    let counters = Arc::new(RequestCounters::default());
    // Call #1 reads `0..(orig_offset + block_size)` (delivering generation 1's prefix);
    // call #2 reads the remainder and trips `Precondition` with the replacement.
    *counters.replace_on_if_match_call.lock().unwrap() =
        Some((2, manifest_path.clone(), alt_bytes));
    let table = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert!(
        counters.if_matches() >= 3,
        "expected prefix GET (#1), failing remainder GET (#2), and retry GETs (>= #3), got {}",
        counters.if_matches()
    );
    counters.reset();
    let loaded = table.load_index_metadata().await.unwrap();
    assert_eq!(
        loaded.as_ref(),
        std::slice::from_ref(&alt_index),
        "Precondition retry after partial prefix read must discard stale prefix and expose the winning generation's index"
    );
    assert_eq!(counters.gets(), 0);
}

#[tokio::test]
async fn test_r1_suffix_unsupported_same_size_replacement_consistency_and_unconditional_guard() {
    // 1. Suffix-unsupported store that supports `If-Match`: `Ordinary(Storage)`
    // binds both tail and body reads to the resolved strong ETag, detects a
    // same-size replacement between the footer GET and body GET via
    // `Precondition`, and falls back to a single consistent GET exposing the
    // replacement generation's ETag and index metadata with zero torn state.
    let dir1 = tempfile::tempdir().unwrap();
    let uri1 = dir1.path().to_str().unwrap();
    let (manifest_path, size1, index1) = write_table_with_index(uri1, 2048).await;

    let dir2 = tempfile::tempdir().unwrap();
    let uri2 = dir2.path().to_str().unwrap();
    let (alt_path, size2, index2) = write_table_with_index(uri2, 2048).await;
    assert_eq!(size1, size2, "fixtures must be same-size replacements");
    assert_ne!(index1.uuid, index2.uuid);
    let (alt_store, _) = lance_io::storage::Storage::from_uri(uri2).await.unwrap();
    let alt_bytes = alt_store.read_one_all(&alt_path).await.unwrap().to_vec();

    let counters = Arc::new(RequestCounters::default());
    counters.reject_suffix.store(true, Ordering::SeqCst);
    // Replace manifest immediately after the conditional footer GET (first manifest GET).
    *counters.replace_after_manifest_get.lock().unwrap() =
        Some((manifest_path.clone(), alt_bytes.clone()));

    let table = builder_with_counter(uri1, &counters, private_session(0, 0), Some(256))
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert!(counters.if_matches() >= 2);
    counters.reset();
    let loaded = table.load_index_metadata().await.unwrap();
    assert_eq!(
        loaded.as_ref(),
        std::slice::from_ref(&index2),
        "conditional Ordinary(Storage) reread must publish generation B's index with generation B's ETag"
    );
    assert_eq!(counters.gets(), 0);

    // 2. Store supporting neither suffix GET nor `If-Match`: `NotSupported` on
    // the conditional tail GET falls back to a single consistent full-object GET
    // (`read_consistent_manifest_from_offset(0, None)`), so `manifest`, `e_tag`,
    // and `index_metadata` all come from the same generation-1 snapshot before
    // the subsequent replacement occurs (zero cross-generation torn state).
    let dir3 = tempfile::tempdir().unwrap();
    let uri3 = dir3.path().to_str().unwrap();
    let (manifest_path3, size3, index3) = write_table_with_index(uri3, 2048).await;
    assert_eq!(size3, size2);
    let counters3 = Arc::new(RequestCounters::default());
    counters3.reject_suffix.store(true, Ordering::SeqCst);
    counters3.reject_if_match.store(true, Ordering::SeqCst);
    *counters3.replace_after_manifest_get.lock().unwrap() =
        Some((manifest_path3, alt_bytes.clone()));

    let table3 = builder_with_counter(uri3, &counters3, private_session(0, 0), Some(256))
        .with_version(1)
        .load()
        .await
        .unwrap();
    counters3.reset();
    let loaded3 = table3.load_index_metadata().await.unwrap();
    assert_eq!(
        loaded3.as_ref(),
        std::slice::from_ref(&index3),
        "single-GET fallback on NotSupported must expose the exact generation read in that GET"
    );
    assert_eq!(counters3.gets(), 0);

    // 3. True unconditional multi-GET fallback (no ETag on store + no suffix
    // GET): `Ordinary(Storage)` disables prefix coalescing so
    // `load_index_metadata()` never retains an unverified cross-generation index.
    let dir4 = tempfile::tempdir().unwrap();
    let uri4 = dir4.path().to_str().unwrap();
    let (manifest_path4, size4, _) = write_table_with_index(uri4, 2048).await;
    assert_eq!(size4, size2);
    let counters4 = Arc::new(RequestCounters::default());
    counters4.reject_suffix.store(true, Ordering::SeqCst);
    counters4.strip_etag.store(true, Ordering::SeqCst);
    *counters4.replace_after_manifest_get.lock().unwrap() = Some((manifest_path4, alt_bytes));

    let table4 = builder_with_counter(uri4, &counters4, private_session(0, 0), Some(256))
        .with_version(1)
        .load()
        .await
        .unwrap();
    counters4.reset();
    let loaded4 = table4.load_index_metadata().await.unwrap();
    assert_eq!(loaded4.as_ref(), std::slice::from_ref(&index2));
    assert!(
        counters4.gets() > 0,
        "unconditional Ordinary(Storage) must not coalesce or retain index metadata without generation verification"
    );
}

#[tokio::test]
async fn test_r1_unsupported_if_match_with_suffix_and_v1_dictionary_stays_consistent() {
    use arrow_array::{ArrayRef, StringArray};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

    // 1. Suffix support ENABLED + `If-Match` unsupported: a partial suffix GET
    // cannot be bound to a follow-up conditional body GET, so `NotSupported`
    // promotes to a single consistent full-object GET. A same-size replacement
    // after the suffix GET must therefore expose generation B's manifest, ETag,
    // and index metadata together (zero mixed-generation body/index reads).
    let dir1 = tempfile::tempdir().unwrap();
    let uri1 = dir1.path().to_str().unwrap();
    let (manifest_path1, size1, index1) = write_table_with_index(uri1, 2048).await;

    let dir2 = tempfile::tempdir().unwrap();
    let uri2 = dir2.path().to_str().unwrap();
    let (manifest_path2, size2, index2) = write_table_with_index(uri2, 2048).await;
    assert_eq!(size1, size2);
    assert_ne!(index1.uuid, index2.uuid);
    let (store2, _) = lance_io::storage::Storage::from_uri(uri2).await.unwrap();
    let gen2_bytes = store2.read_one_all(&manifest_path2).await.unwrap().to_vec();

    let (store1, _) = lance_io::storage::Storage::from_uri(uri1).await.unwrap();
    let gen1_etag = store1
        .stat(&manifest_path1)
        .await
        .unwrap()
        .e_tag
        .expect("gen1 manifest ETag");

    let counters = Arc::new(RequestCounters::default());
    // Suffix GET enabled (`reject_suffix = false`), `If-Match` unsupported.
    counters.reject_if_match.store(true, Ordering::SeqCst);
    *counters.replace_after_manifest_get.lock().unwrap() =
        Some((manifest_path1.clone(), gen2_bytes));

    // Use latest-version resolution (no `.with_version()`) so the open path uses
    // `Ordinary(Storage)` with the listed ETag and enters `read_conditional_manifest_tail`
    // -> `StorageError::NotSupported` -> partial `read_manifest_suffix` -> consistent
    // full-object reread (rather than suffix-fused `PrefetchedTail`).
    let table = builder_with_counter(uri1, &counters, private_session(0, 0), Some(256))
        .load()
        .await
        .unwrap();
    let gen2_etag = store1
        .stat(&manifest_path1)
        .await
        .unwrap()
        .e_tag
        .expect("gen2 manifest ETag");
    assert_ne!(
        gen2_etag, gen1_etag,
        "same-size replacement must advance the storage ETag"
    );
    assert_eq!(
        counters.if_matches(),
        1,
        "latest-version open must attempt conditional read_conditional_manifest_tail before hitting NotSupported"
    );
    assert_eq!(
        counters.suffix_gets(),
        1,
        "NotSupported fallback must attempt the partial suffix read before promoting to a full-object snapshot"
    );
    assert_eq!(
        counters.manifest_gets(),
        2,
        "expected 1 partial suffix GET + 1 complete full-object reread, with zero extra body GETs"
    );
    assert_eq!(
        table.state.manifest_location.e_tag.as_deref(),
        Some(gen2_etag.as_str()),
        "table state must carry generation B's ETag, never generation A's ETag paired with generation B's manifest"
    );
    counters.reset();
    let loaded = table.load_index_metadata().await.unwrap();
    assert_eq!(
        loaded.as_ref(),
        std::slice::from_ref(&index2),
        "partial suffix fallback under unsupported If-Match must reread a consistent generation-B snapshot"
    );
    assert_eq!(counters.gets(), 0);

    // 2. V1 dictionary manifest + `If-Match` unsupported (`reject_suffix = true`):
    // the complete full-object fallback snapshot is generation-bound, so V1
    // dictionary decoding reads directly from that buffer instead of issuing a
    // second storage GET that could mix generation B's dictionary values into
    // generation A's manifest.
    async fn write_v1_dict_manifest(uri: &str, dict_val: &str, pad: &str) -> (Path, u64) {
        let builder = TableBuilder::from_uri(uri);
        let (store, base, _) = builder.build_storage().await.unwrap();
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "cat",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            false,
        )]);
        let mut schema = Schema::try_from(&arrow_schema).unwrap();
        let dict_arr: ArrayRef = Arc::new(StringArray::from(vec![dict_val]));
        schema.fields[0].set_dictionary_values(&dict_arr);
        let mut manifest = Manifest::new(
            schema,
            Arc::new(vec![]),
            DataStorageFormat::new(ConcreteFileVersion::V1),
            HashMap::new(),
        );
        manifest.config.insert("gen".to_string(), pad.to_string());
        let manifest_path = ManifestNamingScheme::V2.manifest_path(&base, 1);
        let write_res =
            write_manifest_file_to_path(&store, &mut manifest, None, &manifest_path, None)
                .await
                .unwrap();
        (manifest_path, write_res.size as u64)
    }

    let d_dir1 = tempfile::tempdir().unwrap();
    let d_uri1 = d_dir1.path().to_str().unwrap();
    let (d_path1, d_size1) = write_v1_dict_manifest(d_uri1, "gen1_dict", &"a".repeat(1024)).await;

    let d_dir2 = tempfile::tempdir().unwrap();
    let d_uri2 = d_dir2.path().to_str().unwrap();
    let (d_path2, d_size2) = write_v1_dict_manifest(d_uri2, "gen2_dict", &"b".repeat(1024)).await;
    assert_eq!(d_size1, d_size2);
    let (d_store2, _) = lance_io::storage::Storage::from_uri(d_uri2).await.unwrap();
    let d_gen2_bytes = d_store2.read_one_all(&d_path2).await.unwrap().to_vec();

    let (d_store1, _) = lance_io::storage::Storage::from_uri(d_uri1).await.unwrap();
    let d_gen1_etag = d_store1
        .stat(&d_path1)
        .await
        .unwrap()
        .e_tag
        .expect("gen1 v1-dict manifest ETag");

    let d_counters = Arc::new(RequestCounters::default());
    d_counters.reject_suffix.store(true, Ordering::SeqCst);
    d_counters.reject_if_match.store(true, Ordering::SeqCst);
    // Replace the file immediately after the single complete fallback GET.
    *d_counters.replace_after_manifest_get.lock().unwrap() = Some((d_path1, d_gen2_bytes));

    let d_table = builder_with_counter(d_uri1, &d_counters, private_session(0, 0), Some(256))
        .load()
        .await
        .unwrap();
    assert_eq!(
        d_counters.if_matches(),
        1,
        "V1 dictionary open must enter read_conditional_manifest_tail before hitting NotSupported"
    );
    assert_eq!(
        d_table.state.manifest_location.e_tag.as_deref(),
        Some(d_gen1_etag.as_str()),
        "complete single-GET snapshot must preserve generation-1 ETag"
    );
    assert_eq!(
        d_table.manifest().config.get("gen").map(String::as_str),
        Some("a".repeat(1024).as_str()),
        "manifest must reflect the generation-1 snapshot"
    );
    let dict_values = d_table.manifest().schema.fields[0]
        .dictionary
        .as_ref()
        .and_then(|d| d.values.as_ref())
        .expect("V1 dictionary values must be populated")
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(
        dict_values.value(0),
        "gen1_dict",
        "V1 dictionary values must decode from the same single-GET snapshot as the manifest, never from a post-replacement storage GET"
    );
    assert_eq!(
        d_counters.manifest_gets(),
        1,
        "V1 dictionary decoding must not issue an extra manifest GET after a complete fallback snapshot"
    );
}

#[tokio::test]
async fn test_r1_latest_version_open_without_with_version_coalesces_prefix_and_handles_retry() {
    // Regression test for default S3-style latest-version open (WITHOUT `.with_version()`),
    // which resolves via listing (`resolve_latest_location_with_tail` -> `Ordinary(Storage)`
    // with `prefetched_tail: None` and strong ETag from listing).
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (manifest_path, orig_size, index1) = write_table_with_index(uri, 2048).await;
    assert!(orig_size > 256);

    // 1. Default latest-version cold open under zero cache capacity coalesces the
    // leading index prefix conditionally and serves `load_index_metadata()` in 0 GETs.
    let counters = Arc::new(RequestCounters::default());
    let table = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
        .load()
        .await
        .unwrap();
    assert_eq!(table.version_id(), 1);
    assert!(table.state.manifest_location.e_tag.is_some());
    assert_eq!(counters.suffix_gets(), 0);
    assert!(
        counters.if_matches() >= 2,
        "latest-version open must bind both tail and body GETs to the listed ETag, got {}",
        counters.if_matches()
    );
    counters.reset();
    let loaded = table.load_index_metadata().await.unwrap();
    assert_eq!(loaded.as_ref(), std::slice::from_ref(&index1));
    assert_eq!(
        counters.gets(),
        0,
        "latest-version open without .with_version() must avoid extra index GET"
    );

    // 2. Same-size replacement between prefix delivery (#2) and remainder read (#3) on
    // latest-version open (with distinct manifest_offset) discards the stale prefix,
    // refreshes cleanly, and serves the winning generation's index in 0 GETs.
    let (orig_store, _, _) = TableBuilder::from_uri(uri).build_storage().await.unwrap();
    let orig_bytes = orig_store.read_one_all(&manifest_path).await.unwrap();
    let orig_offset = lance_io::utils::read_metadata_offset(&orig_bytes).unwrap();

    let alt_index = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "vec_idx_latest_replacement_longer_name".into(),
        fields: vec![FieldId::from(0)],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: None,
        index_details: Some(Arc::new(Any {
            type_url: "type.googleapis.com/example.ReplacementLatestIndex".into(),
            value: vec![7; 48],
        })),
        index_version: 1,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: HashMap::new(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };

    // Match the exact byte length of `orig_bytes` while shifting `manifest_offset`
    // via a larger index section and correspondingly shorter config padding.
    let build_alt_with_pad = |pad_len: usize| {
        let alt_index = alt_index.clone();
        async move {
            let alt_dir = tempfile::tempdir().unwrap();
            let alt_uri = alt_dir.path().to_str().unwrap();
            let (alt_store, alt_base, _) = TableBuilder::from_uri(alt_uri)
                .build_storage()
                .await
                .unwrap();
            let batch = record_batch!(("id", Int32, [1, 2, 3])).unwrap();
            let schema = Schema::try_from(batch.schema().as_ref()).unwrap();
            let mut alt_manifest = Manifest::new(
                schema,
                Arc::new(vec![]),
                DataStorageFormat::new(ConcreteFileVersion::V2_1),
                HashMap::new(),
            );
            alt_manifest
                .config
                .insert("pad".to_string(), "y".repeat(pad_len));
            let alt_path = ManifestNamingScheme::V2.manifest_path(&alt_base, 1);
            write_manifest_file_to_path(
                &alt_store,
                &mut alt_manifest,
                Some(vec![alt_index]),
                &alt_path,
                None,
            )
            .await
            .unwrap();
            alt_store.read_one_all(&alt_path).await.unwrap()
        }
    };
    let probe_bytes = build_alt_with_pad(2048).await;
    let delta = probe_bytes.len().checked_sub(orig_bytes.len()).unwrap();
    let alt_bytes = build_alt_with_pad(2048 - delta).await;
    assert_eq!(alt_bytes.len(), orig_bytes.len());
    let alt_offset = lance_io::utils::read_metadata_offset(&alt_bytes).unwrap();
    assert_ne!(orig_offset, alt_offset);

    let counters2 = Arc::new(RequestCounters::default());
    // Call #1: conditional tail GET. Call #2: conditional prefix GET (generation 1).
    // Call #3: conditional remainder GET -> trips Precondition with generation 2.
    *counters2.replace_on_if_match_call.lock().unwrap() =
        Some((3, manifest_path.clone(), alt_bytes.to_vec()));
    let table2 = builder_with_counter(uri, &counters2, private_session(0, 0), Some(256))
        .load()
        .await
        .unwrap();
    assert!(counters2.if_matches() >= 4);
    counters2.reset();
    let loaded2 = table2.load_index_metadata().await.unwrap();
    assert_eq!(loaded2.as_ref(), std::slice::from_ref(&alt_index));
    assert_eq!(counters2.gets(), 0);
}

#[tokio::test]
async fn test_r1_ddb_shared_cache_and_suffix_unsupported_enforces_expected_size_on_retry() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (manifest_path, expected_size, _) = write_table_with_index(uri, 2048).await;

    let alt_dir = tempfile::tempdir().unwrap();
    let alt_uri = alt_dir.path().to_str().unwrap();
    let (alt_path, alt_size, _) = write_table_with_index(alt_uri, 3072).await;
    assert!(alt_size > expected_size);
    let (alt_store, _) = lance_io::storage::Storage::from_uri(alt_uri).await.unwrap();
    let alt_bytes = alt_store.read_one_all(&alt_path).await.unwrap().to_vec();
    let (orig_store, _) = lance_io::storage::Storage::from_uri(uri).await.unwrap();
    let orig_bytes = orig_store
        .read_one_all(&manifest_path)
        .await
        .unwrap()
        .to_vec();

    let ext_store = Arc::new(StaticExternalStore {
        location: ManifestLocation {
            version: 1,
            path: manifest_path.clone(),
            size: Some(expected_size),
            naming_scheme: ManifestNamingScheme::V2,
            e_tag: None,
            identity: None,
            last_modified: None,
        },
    });
    let handler = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: ext_store,
    });

    // Shared metadata cache (default TableSession::with_caches without with_private_metadata_cache)
    // disables suffix fusion so ExternalManifestCommitHandler resolves via HEAD with no tail.
    // Exercise:
    //  1. Precondition on footer GET (#1) and body GET (#2) with both suffix-supported and
    //     suffix-unsupported stores.
    //  2. Unsupported `If-Match` (`reject_if_match = true`) combined with a larger replacement
    //     after external-store HEAD across both suffix-supported and suffix-unsupported stores.
    for reject_suffix in [false, true] {
        for replace_at_call in [1usize, 2usize] {
            orig_store.put(&manifest_path, &orig_bytes).await.unwrap();
            let counters = Arc::new(RequestCounters::default());
            counters
                .reject_suffix
                .store(reject_suffix, Ordering::SeqCst);
            *counters.replace_on_if_match_call.lock().unwrap() =
                Some((replace_at_call, manifest_path.clone(), alt_bytes.clone()));

            let shared_session = Arc::new(TableSession::with_caches(
                LanceCache::with_capacity(0),
                LanceCache::with_capacity(0),
                Arc::new(lance_io::storage::StorageRegistry::default()),
            ));
            let err = builder_with_counter(uri, &counters, shared_session, Some(256))
                .with_commit_handler(handler.clone())
                .with_version(1)
                .load()
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::CorruptFile { .. }),
                "DDB expected_size must be enforced (reject_suffix={reject_suffix}, replace_at_call={replace_at_call}), got {err:?}"
            );
        }

        // Unsupported If-Match combined with larger replacement after external-store HEAD.
        orig_store.put(&manifest_path, &orig_bytes).await.unwrap();
        let counters = Arc::new(RequestCounters::default());
        counters
            .reject_suffix
            .store(reject_suffix, Ordering::SeqCst);
        counters.reject_if_match.store(true, Ordering::SeqCst);
        *counters.replace_on_rejected_if_match.lock().unwrap() =
            Some((manifest_path.clone(), alt_bytes.clone()));

        let shared_session = Arc::new(TableSession::with_caches(
            LanceCache::with_capacity(0),
            LanceCache::with_capacity(0),
            Arc::new(lance_io::storage::StorageRegistry::default()),
        ));
        let err = builder_with_counter(uri, &counters, shared_session, Some(256))
            .with_commit_handler(handler.clone())
            .with_version(1)
            .load()
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::CorruptFile { .. }),
            "DDB expected_size must be enforced when If-Match is unsupported (reject_suffix={reject_suffix}), got {err:?}"
        );
    }

    // Stale size hint (`size - 1`) for the exact same physical generation (matching strong ETag)
    // must still recover across both If-Match-supported and If-Match-unsupported stores.
    orig_store.put(&manifest_path, &orig_bytes).await.unwrap();
    let real_meta = orig_store.stat(&manifest_path).await.unwrap();
    let short_location = ManifestLocation {
        version: 1,
        path: manifest_path.clone(),
        size: Some(real_meta.size - 1),
        naming_scheme: ManifestNamingScheme::V2,
        e_tag: real_meta.e_tag.clone(),
        identity: None,
        last_modified: Some(real_meta.last_modified),
    };
    for (reject_if_match, reject_suffix) in [(false, false), (true, false), (true, true)] {
        let counters = Arc::new(RequestCounters::default());
        counters
            .reject_if_match
            .store(reject_if_match, Ordering::SeqCst);
        counters
            .reject_suffix
            .store(reject_suffix, Ordering::SeqCst);
        let store_params = StorageParams {
            block_size: Some(256),
            backend_wrappers: vec![Arc::new(CountingWrapper(counters))],
            ..Default::default()
        };
        let (wrapped_store, _) = lance_io::storage::Storage::from_uri_and_params(
            Arc::new(lance_io::storage::StorageRegistry::default()),
            uri,
            &store_params,
        )
        .await
        .unwrap();
        let manifest = crate::Table::get_manifest(
            &wrapped_store,
            &short_location,
            uri,
            &private_session(0, 0),
        )
        .await
        .unwrap_or_else(|e| {
            panic!(
                "stale size hint (size - 1) must recover (reject_if_match={reject_if_match}, reject_suffix={reject_suffix}): {e:?}"
            )
        });
        assert_eq!(manifest.version, 1);
    }
}

#[tokio::test]
async fn test_r1_checkout_latest_and_main_tag_propagate_refreshed_etag_on_replacement() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (manifest_v1_path, _, _) = write_table_with_index(uri, 2048).await;

    // Build version 2 with index_a and a same-size replacement with index_b
    // (distinct index metadata and distinct manifest_offset).
    let (store, base, _) = TableBuilder::from_uri(uri).build_storage().await.unwrap();
    let batch = record_batch!(("id", Int32, [1, 2, 3])).unwrap();
    let schema = Schema::try_from(batch.schema().as_ref()).unwrap();
    let index_a = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "idx_gen_a".into(),
        fields: vec![FieldId::from(0)],
        covering_fields: vec![],
        dataset_version: 2,
        fragment_bitmap: None,
        index_details: None,
        index_version: 1,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: HashMap::new(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let index_b = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "idx_gen_b_replacement_name".into(),
        fields: vec![FieldId::from(0)],
        covering_fields: vec![],
        dataset_version: 2,
        fragment_bitmap: None,
        index_details: Some(Arc::new(Any {
            type_url: "type.googleapis.com/example.ReplacementIndexB".into(),
            value: vec![9; 32],
        })),
        index_version: 1,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: HashMap::new(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };

    let build_v2 = |idx: IndexMetadata, pad_len: usize| {
        let schema = schema.clone();
        async move {
            let tmp = tempfile::tempdir().unwrap();
            let tmp_uri = tmp.path().to_str().unwrap();
            let (s, b, _) = TableBuilder::from_uri(tmp_uri)
                .build_storage()
                .await
                .unwrap();
            let mut m = Manifest::new(
                schema,
                Arc::new(vec![]),
                DataStorageFormat::new(ConcreteFileVersion::V2_1),
                HashMap::new(),
            );
            m.version = 2;
            m.config.insert("pad".to_string(), "z".repeat(pad_len));
            let p = ManifestNamingScheme::V2.manifest_path(&b, 2);
            write_manifest_file_to_path(&s, &mut m, Some(vec![idx]), &p, None)
                .await
                .unwrap();
            s.read_one_all(&p).await.unwrap()
        }
    };
    let v2_a_bytes = build_v2(index_a.clone(), 2048).await;
    let probe_b_bytes = build_v2(index_b.clone(), 2048).await;
    let delta = probe_b_bytes.len().checked_sub(v2_a_bytes.len()).unwrap();
    let v2_b_bytes = build_v2(index_b.clone(), 2048 - delta).await;
    assert_eq!(v2_a_bytes.len(), v2_b_bytes.len());
    assert_ne!(
        lance_io::utils::read_metadata_offset(&v2_a_bytes).unwrap(),
        lance_io::utils::read_metadata_offset(&v2_b_bytes).unwrap(),
    );

    let manifest_v2_path = ManifestNamingScheme::V2.manifest_path(&base, 2);
    assert_ne!(manifest_v1_path, manifest_v2_path);

    // 1. checkout_latest() on a zero-cache session: v2 is replaced mid-read during
    // checkout_latest(); the table must adopt the winning ETag so a subsequent
    // zero-cache load_index_metadata() succeeds without RefConflict and sees index_b.
    let counters = Arc::new(RequestCounters::default());
    let mut table = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
        .load()
        .await
        .unwrap();
    assert_eq!(table.manifest().version, 1);

    store.put(&manifest_v2_path, &v2_a_bytes).await.unwrap();
    counters.reset();
    *counters.replace_on_if_match_call.lock().unwrap() =
        Some((2, manifest_v2_path.clone(), v2_b_bytes.to_vec()));
    table.checkout_latest().await.unwrap();
    assert_eq!(table.manifest().version, 2);
    let winning_etag = store.stat(&manifest_v2_path).await.unwrap().e_tag;
    assert_eq!(table.manifest_location().e_tag, winning_etag);
    let loaded_latest = table.load_index_metadata().await.unwrap();
    assert_eq!(loaded_latest.as_ref(), std::slice::from_ref(&index_b));

    // 2. Main-branch tag open (builder.rs::load_tag): create a tag on v2, reset v2
    // to generation A, and replace with generation B mid-read during tagged open.
    table.tags().create("v2_tag", 2).await.unwrap();
    store.put(&manifest_v2_path, &v2_a_bytes).await.unwrap();

    let tag_counters = Arc::new(RequestCounters::default());
    *tag_counters.replace_on_if_match_call.lock().unwrap() =
        Some((2, manifest_v2_path.clone(), v2_b_bytes.to_vec()));
    let tagged_table = builder_with_counter(uri, &tag_counters, private_session(0, 0), Some(256))
        .with_tag("v2_tag")
        .load()
        .await
        .unwrap();
    assert_eq!(tagged_table.manifest().version, 2);
    let winning_tag_etag = store.stat(&manifest_v2_path).await.unwrap().e_tag;
    assert_eq!(tagged_table.manifest_location().e_tag, winning_tag_etag);
    let loaded_tag = tagged_table.load_index_metadata().await.unwrap();
    assert_eq!(loaded_tag.as_ref(), std::slice::from_ref(&index_b));
}
