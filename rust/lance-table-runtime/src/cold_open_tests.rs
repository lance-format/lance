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
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_file::version::ConcreteFileVersion;
use lance_io::object_store::{ObjectStoreParams, WrappingObjectStore};
use lance_table::format::{DataStorageFormat, IndexMetadata, Manifest};
use lance_table::io::commit::external_manifest::{
    ExternalManifestCommitHandler, ExternalManifestStore,
};
use lance_table::io::commit::{
    ManifestLocation, ManifestNamingScheme, write_manifest_file_to_path,
};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore as OSObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    RenameOptions,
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
    inner: Arc<dyn OSObjectStore>,
    counters: Arc<RequestCounters>,
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore({})", self.inner)
    }
}

#[async_trait]
impl OSObjectStore for CountingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        if options.head {
            self.counters.head_count.fetch_add(1, Ordering::SeqCst);
            let mut res = self.inner.get_opts(location, options).await?;
            if self.counters.strip_etag.load(Ordering::SeqCst) {
                res.meta.e_tag = None;
            }
            return Ok(res);
        }
        if matches!(options.range, Some(GetRange::Suffix(_))) {
            if self.counters.reject_suffix.load(Ordering::SeqCst) {
                return Err(object_store::Error::NotSupported {
                    source: "suffix range disabled in test".into(),
                });
            }
            self.counters
                .suffix_get_count
                .fetch_add(1, Ordering::SeqCst);
        }
        if options.if_match.is_some() {
            self.counters.if_match_count.fetch_add(1, Ordering::SeqCst);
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
                return Err(object_store::Error::Precondition {
                    path: location.to_string(),
                    source: "manifest replaced before conditional read".into(),
                });
            }
            if self.counters.reject_if_match.load(Ordering::SeqCst) {
                return Err(object_store::Error::NotSupported {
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

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> object_store::Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[derive(Debug)]
struct CountingWrapper(Arc<RequestCounters>);

impl WrappingObjectStore for CountingWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn OSObjectStore>,
    ) -> Arc<dyn OSObjectStore> {
        Arc::new(CountingStore {
            inner: original,
            counters: self.0.clone(),
        })
    }

    fn wrap_paginated(
        &self,
        _store_prefix: &str,
        _original: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        None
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
    let (store, base, _) = builder.build_object_store().await.unwrap();
    write_indexed_manifest(&store, &base, extra_config_bytes, "id").await
}

#[tokio::test]
async fn maintenance_checks_the_selected_base_grant() {
    use crate::base::read_params_for_registered_write_base;
    use lance_io::object_store::{ObjectStoreRegistry, storage_options::BaseGrantOrigin};
    use lance_table::format::BasePath;
    use lance_table::io::commit::RetentionStorageChanges;
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    write_table_with_index(uri, 0).await;
    let table = TableBuilder::from_uri(uri)
        .with_base_store_params(
            "memory://secondary/",
            read_params_for_registered_write_base(None, 1),
        )
        .with_base_store_params(
            "memory://secondary/independent",
            ObjectStoreParams::default(),
        )
        .load()
        .await
        .unwrap();
    let changes = RetentionStorageChanges::new(
        HashMap::new(),
        HashMap::from([("base_1.test_route".into(), "changed".into())]),
    );
    let registry = ObjectStoreRegistry::default();
    for (path, origin) in [
        (format!("{uri}/nested"), BaseGrantOrigin::Explicit),
        (
            "memory://secondary/independent/data".into(),
            BaseGrantOrigin::Explicit,
        ),
        (
            "memory://secondary/writer/data".into(),
            BaseGrantOrigin::Registered(1),
        ),
    ] {
        let base = BasePath::new(7, path, None, false);
        let selected = table.view().retention_base_grant(&base).unwrap();
        assert_eq!(selected, origin);
        assert_eq!(
            changes.verify_base(&registry, &base, selected).is_ok(),
            origin == BaseGrantOrigin::Explicit
        );
    }
}

async fn write_indexed_manifest(
    store: &lance_io::object_store::ObjectStore,
    base: &Path,
    extra_config_bytes: usize,
    column: &str,
) -> (Path, u64, IndexMetadata) {
    let batch = record_batch!((column, Int32, [1, 2, 3])).unwrap();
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
        fields: vec![0],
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
    let manifest_path = ManifestNamingScheme::V2.manifest_path(base, 1);
    let write_res = write_manifest_file_to_path(
        store,
        &mut manifest,
        Some(vec![index.clone()]),
        &manifest_path,
        None,
    )
    .await
    .unwrap();
    (manifest_path, write_res.size as u64, index)
}

#[rstest::rstest]
#[case::route("route", ["aa", "bb"])]
#[case::expiration("expires_at_millis", ["2000000000000", "2100000000000"])]
#[tokio::test]
async fn shared_session_reads_the_manifest_and_indices_of_each_route(
    #[case] option: &str,
    #[case] values: [&str; 2],
    #[values(false, true)] strip_etag: bool,
) {
    let uri = "memory:///tables/one";
    let counters = Arc::new(RequestCounters::default());
    counters.strip_etag.store(strip_etag, Ordering::SeqCst);
    let session = private_session(1 << 20, 1 << 20);
    let builder = builder_with_counter(uri, &counters, session, None).with_version(1);
    let mut fixtures = Vec::new();
    for (route, value) in ["aa", "bb"].into_iter().zip(values) {
        let builder = builder
            .clone()
            .with_storage_options(HashMap::from([(option.into(), value.into())]));
        let (store, base, _) = builder.clone().build_object_store().await.unwrap();
        let (_, _, index) = write_indexed_manifest(&store, &base, 0, route).await;
        fixtures.push((builder, store, route, index));
    }
    for i in [0, 1, 0] {
        let (builder, _, route, index) = &fixtures[i];
        let table = builder.clone().load().await.unwrap();
        assert_eq!(&table.schema().fields[0].name, route);
        assert_eq!(
            table.load_index_metadata().await.unwrap().as_slice(),
            std::slice::from_ref(index)
        );
        counters.reset();
    }
    fixtures[0].0.clone().load().await.unwrap();
    assert_eq!(counters.manifest_bytes(), 0);
}

fn builder_with_counter(
    uri: &str,
    counters: &Arc<RequestCounters>,
    session: Arc<TableSession>,
    block_size: Option<usize>,
) -> TableBuilder {
    let params = ObjectStoreParams {
        object_store_wrapper: Some(Arc::new(CountingWrapper(counters.clone()))),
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
    let wrapped =
        table.with_object_store_wrappers([
            Arc::new(CountingWrapper(wrapped_counters.clone())) as Arc<dyn WrappingObjectStore>
        ]);
    let _ = wrapped.load_index_metadata().await.unwrap();
    assert!(
        wrapped_counters.gets() > 0,
        "with_object_store_wrappers must clear old store's snapshot-retained listing"
    );
}

#[tokio::test]
async fn test_opt_b_cache_zero_out_of_tail_requires_if_match_to_retain() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    // Large manifest so index_section sits before the 256-byte tail.
    write_table_with_index(uri, 2048).await;

    // 1. With if_match supported: 1st load reads with if_match and retains; 2nd load is 0 IOPS.
    let counters = Arc::new(RequestCounters::default());
    let table = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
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
    let table = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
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

    // Open with cache=0 and a 256-byte tail so index_section is out of tail.
    let counters = Arc::new(RequestCounters::default());
    let table = builder_with_counter(uri, &counters, private_session(0, 0), Some(256))
        .with_version(1)
        .load()
        .await
        .unwrap();

    // Simulate drop/recreate of the same URI+version with a new manifest generation (new ETag
    // and different index UUID at the same section offset).
    let (store, _) = lance_io::object_store::ObjectStore::from_uri(uri)
        .await
        .unwrap();
    let mut manifest2 = table.manifest().clone();
    manifest2
        .config
        .insert("gen".to_string(), "second".to_string());
    let new_idx = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "idx_new_gen".to_string(),
        fields: vec![0],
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
    let (alt_store, _) = lance_io::object_store::ObjectStore::from_uri(alt_uri)
        .await
        .unwrap();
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
    let store_params = ObjectStoreParams {
        object_store_wrapper: Some(Arc::new(CountingWrapper(counters.clone()))),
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

    // 2. Out-of-tail cache=0 path: manifest is replaced and clear() completes after the
    // conditional read returns generation A's bytes. Current call returns A, must NOT
    // retain A under the new epoch, and the next call must issue if_match and fail with
    // RefConflict upon seeing the replaced manifest.
    let dir2 = tempfile::tempdir().unwrap();
    let uri2 = dir2.path().to_str().unwrap();
    let (_, _, expected_index2) = write_table_with_index(uri2, 2048).await;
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
