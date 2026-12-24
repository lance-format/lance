// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::blob::{BlobArrayBuilder, blob_field};
use crate::dataset::blob::test_util::create_multi_base_blob_v2_fixture;
use crate::dataset::{DatasetBuilder, ReadParams, WriteParams};
use crate::session::{Session, UnregisteredExternalBlobPolicy};
use arrow_array::{RecordBatch, RecordBatchIterator};
use arrow_schema::Schema;

use lance_core::utils::tempfile::TempStdDir;
use lance_derive::async_trait;
use lance_file::version::LanceFileVersion;
use lance_io::storage::{
    BackendConfig, BackendWrapper, Metadata, ReadOptions, ReadResponse, Result as StorageResult,
    StatOptions, StorageBackend, StorageWriter, WriteCondition, WritePayload,
};
use lance_io::storage::{StorageParams, StorageProvider, StorageRegistry};
use lance_io::utils::testing::memory_backend;
use lance_io::utils::tracking_store::IOTracker;
#[cfg(feature = "huggingface")]
use lance_table::io::commit::ConditionalPutCommitHandler;
use lance_table_runtime::blob::execution::{
    BlobEntry, ReadBlobsExecution, execute_blob_entries_with_execution,
};
use rstest::rstest;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
use url::Url;

#[derive(Debug)]
struct BlobProvider {
    origin: Arc<dyn StorageBackend>,
    tracker: IOTracker,
    calls: AtomicUsize,
    params: Mutex<Vec<StorageParams>>,
}

impl Default for BlobProvider {
    fn default() -> Self {
        Self {
            origin: memory_backend(),
            tracker: IOTracker::default(),
            calls: AtomicUsize::new(0),
            params: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl StorageProvider for BlobProvider {
    async fn new_backend(&self, _uri: Url, params: &StorageParams) -> Result<BackendConfig> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.params.lock().unwrap().push(params.clone());
        let mut config = BackendConfig::new(self.tracker.wrap("", self.origin.clone()), "memory");
        config.store_prefix = Some("probe".to_string());
        if let Some(block_size) = params.block_size {
            config = config.with_block_size(block_size);
        }
        config.use_constant_size_upload_parts = false;
        config.io_parallelism = 4;
        config.is_local = false;
        config.is_remote = false;
        Ok(config)
    }

    fn extract_path(&self, uri: &Url) -> Result<Path> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Path::from_url_path(uri.path())
            .map_err(|error| Error::invalid_input(format!("Invalid source path: {error}")))
    }

    fn calculate_storage_prefix(
        &self,
        _uri: &Url,
        _options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok("probe".to_string())
    }
}

#[derive(Debug)]
struct ReadThroughCache {
    uncached_reads: Arc<AtomicUsize>,
    cache: Arc<dyn StorageBackend>,
    original: Arc<dyn StorageBackend>,
}

impl std::fmt::Display for ReadThroughCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ReadThroughCache")
    }
}

#[async_trait]
impl StorageBackend for ReadThroughCache {
    fn capabilities(&self) -> lance_io::storage::Capabilities {
        self.original.capabilities()
    }
    async fn stat(&self, path: &Path, options: StatOptions) -> StorageResult<Metadata> {
        if !options.cacheable {
            return self.original.stat(path, options).await;
        }
        if self.cache.stat(path, Default::default()).await.is_err() {
            let bytes = self
                .original
                .read(path, Default::default())
                .await?
                .bytes()
                .await?;
            self.cache
                .write(path, bytes.into(), WriteCondition::Overwrite)
                .await?;
        }
        self.cache.stat(path, options).await
    }
    async fn read(&self, path: &Path, options: ReadOptions) -> StorageResult<ReadResponse> {
        if !options.cacheable {
            self.uncached_reads.fetch_add(1, Ordering::Relaxed);
            return self.original.read(path, options).await;
        }
        if self.cache.stat(path, Default::default()).await.is_err() {
            let bytes = self
                .original
                .read(path, Default::default())
                .await?
                .bytes()
                .await?;
            self.cache
                .write(path, bytes.into(), WriteCondition::Overwrite)
                .await?;
        }
        self.cache.read(path, options).await
    }
    async fn write(
        &self,
        path: &Path,
        bytes: WritePayload,
        options: WriteCondition,
    ) -> StorageResult<Option<String>> {
        self.original.write(path, bytes, options).await
    }
    async fn writer(
        &self,
        path: &Path,
        options: WriteCondition,
    ) -> StorageResult<Box<dyn StorageWriter>> {
        self.original.writer(path, options).await
    }
    async fn delete(
        &self,
        targets: &[lance_io::storage::DeleteTarget],
    ) -> lance_io::storage::Result<lance_io::storage::DeleteReport> {
        self.original.delete(targets).await
    }
    fn list(
        &self,
        req: lance_io::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ListPage>>
    {
        self.original.list(req)
    }
    async fn copy(&self, from: &Path, to: &Path, options: WriteCondition) -> StorageResult<()> {
        self.original.copy(from, to, options).await
    }
    async fn rename(&self, from: &Path, to: &Path, options: WriteCondition) -> StorageResult<()> {
        self.original.rename(from, to, options).await
    }
}

/// A read-through cache with the server page cache's immutable-object assumption.
/// Its state survives opening another wrapped store.
#[derive(Debug)]
struct ImmutableCache {
    cache: Arc<dyn StorageBackend>,
    uncached_reads: Arc<AtomicUsize>,
}

impl Default for ImmutableCache {
    fn default() -> Self {
        Self {
            cache: memory_backend(),
            uncached_reads: Arc::default(),
        }
    }
}

impl BackendWrapper for ImmutableCache {
    fn wrap(&self, _prefix: &str, original: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(ReadThroughCache {
            uncached_reads: self.uncached_reads.clone(),
            cache: self.cache.clone(),
            original,
        })
    }
}

#[rstest]
#[case::local_reject(false, false)]
#[case::local_opt_in(false, true)]
#[case::controlled_reject(true, false)]
#[case::controlled_overrides_local_opt_in(true, true)]
#[tokio::test]
async fn test_external_write_policy_and_error(
    #[case] is_controlled: bool,
    #[case] allow_outside: bool,
    #[values(false, true)] is_append: bool,
) {
    let dir = TempStdDir::default();
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(StorageRegistry::default());
    registry.insert("probe", provider.clone());
    let policy = if is_controlled {
        UnregisteredExternalBlobPolicy::Deny
    } else {
        UnregisteredExternalBlobPolicy::Allow
    };
    let session =
        Arc::new(Session::new(0, 0, registry).with_unregistered_external_blob_policy(policy));
    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let mut blobs = BlobArrayBuilder::new(2);
    blobs.push_uri("probe://bucket/unregistered").unwrap();
    blobs.push_uri("probe://bucket/unregistered").unwrap();
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let mut params = WriteParams {
        session: Some(session.clone()),
        allow_external_blob_outside_bases: allow_outside,
        data_storage_version: Some(LanceFileVersion::V2_2),
        max_rows_per_file: 1,
        ..Default::default()
    };
    let result = if is_append {
        let mut initial = BlobArrayBuilder::new(2);
        initial.push_bytes(b"a").unwrap();
        initial.push_bytes(b"b").unwrap();
        let initial =
            RecordBatch::try_new(schema.clone(), vec![initial.finish().unwrap()]).unwrap();
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(initial)], schema),
            dir.to_str().unwrap(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut dataset = DatasetBuilder::from_uri(dir.to_str().unwrap())
            .with_session(session)
            .load()
            .await
            .unwrap();
        // Appends inherit the dataset's session policy even without a write override.
        params.session = None;
        dataset.append(reader, Some(params)).await.map(|_| dataset)
    } else {
        Dataset::write(reader, dir.to_str().unwrap(), Some(params)).await
    };
    if !is_controlled && allow_outside {
        let dataset = result.unwrap();
        assert_eq!(dataset.fragments().len(), if is_append { 4 } else { 2 });
        let session = dataset
            .session()
            .as_ref()
            .clone()
            .with_unregistered_external_blob_policy(UnregisteredExternalBlobPolicy::Deny);
        let guarded = Arc::new(
            DatasetBuilder::from_uri(dataset.uri())
                .with_session(Arc::new(session))
                .load()
                .await
                .unwrap(),
        );
        provider.calls.store(0, Ordering::Relaxed);
        let indices = if is_append { vec![2, 3] } else { vec![0, 1] };
        let error = guarded
            .take_blobs_by_indices(&indices, "blob")
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("base_id=0"), "{error}");
        let error = guarded
            .read_blobs("blob")
            .unwrap()
            .with_row_indices(indices)
            .execute()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("base_id=0"), "{error}");
        assert_eq!(provider.calls.load(Ordering::Relaxed), 0);
    } else {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        if is_controlled {
            assert!(
                error.to_string().contains(
                    "Remote tables only support external blobs under registered storage bases"
                ),
                "{error}"
            );
            assert!(
                !error
                    .to_string()
                    .contains("allow_external_blob_outside_bases"),
                "{error}"
            );
        } else {
            assert!(
                error
                    .to_string()
                    .contains("Set allow_external_blob_outside_bases=true"),
                "{error}"
            );
        }
    }
    assert_eq!(provider.tracker.stats().read_iops, 0);
    assert!(provider.params.lock().unwrap().is_empty());
}

#[rstest]
#[case::file("file:///etc/passwd")]
#[case::storage("file-object-store:///etc/passwd")]
#[case::uring("file+uring:///etc/passwd")]
#[case::bare("/etc/passwd")]
#[case::relative("relative/payload")]
#[tokio::test]
async fn test_external_write_denies_filtered_providers(
    #[case] uri: &str,
    #[values(false, true)] allow_outside: bool,
) {
    let registry = StorageRegistry::default();
    let source = Arc::new(BlobProvider::default());
    for scheme in ["file", "file-object-store", "file+uring"] {
        registry.insert(scheme, source.clone());
    }
    let registry = Arc::new(
        registry
            .without_providers(["file", "file-object-store", "file+uring"])
            .unwrap(),
    );
    let session = Arc::new(
        Session::new(0, 0, registry)
            .with_unregistered_external_blob_policy(UnregisteredExternalBlobPolicy::Deny),
    );
    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_uri(uri).unwrap();
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let error = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://table",
        Some(WriteParams {
            session: Some(session),
            allow_external_blob_outside_bases: allow_outside,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("Remote tables only support external blobs under registered storage bases"),
        "{error}"
    );
    assert!(
        !error
            .to_string()
            .contains("allow_external_blob_outside_bases"),
        "{error}"
    );
    assert_eq!(source.calls.load(Ordering::Relaxed), 0);
    assert!(source.params.lock().unwrap().is_empty());
    assert_eq!(source.tracker.stats().read_iops, 0);
}

#[tokio::test]
async fn test_explicit_ingest_keeps_its_source_access_under_deny() {
    let dir = TempStdDir::default();
    let source_path = dir.join("payload");
    std::fs::write(&source_path, b"ingested").unwrap();
    let source_uri = Url::from_file_path(&source_path).unwrap();
    let session = Arc::new(
        Session::default()
            .with_unregistered_external_blob_policy(UnregisteredExternalBlobPolicy::Deny),
    );
    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_uri(source_uri.as_str()).unwrap();
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://table",
            Some(WriteParams {
                session: Some(session),
                external_blob_mode: crate::dataset::write::ExternalBlobMode::Ingest,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let blobs = dataset.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"ingested"
    );
}

#[rstest]
#[case::unknown_size(0, false)]
#[case::known_size(3, false)]
#[case::prefetched_unknown_size(0, true)]
#[tokio::test]
async fn test_unregistered_external_blob_policy(#[case] size: u64, #[case] prefetch: bool) {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(StorageRegistry::default());
    registry.insert("probe", provider.clone());
    let session = Session::new(0, 0, registry)
        .with_unregistered_external_blob_policy(UnregisteredExternalBlobPolicy::Deny);
    let dataset = DatasetBuilder::from_uri(fixture.dataset.uri())
        .with_read_params(ReadParams {
            session: Some(Arc::new(session)),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let field_id = dataset.schema().field("blob").unwrap().id as u32;
    let table = dataset.table_view().to_table();
    let mut locator = BlobLocator::new(&table, field_id);
    for uri in [
        "probe://bucket/secret",
        "file:///etc/passwd",
        "s3://unregistered-bucket/secret",
        "invalid://[bad",
    ] {
        let err = if prefetch {
            locator
                .prefetch_external_sizes(&super::descriptor(
                    Some(BlobKind::External),
                    0,
                    size,
                    0,
                    uri,
                    true,
                ))
                .await
                .unwrap_err()
        } else {
            locator
                .locate(
                    &StoredBlob::External {
                        base_id: 0,
                        uri,
                        position: 0,
                        size,
                    },
                    0,
                )
                .await
                .unwrap_err()
        };
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("base_id=0"), "{err}");
        assert!(err.to_string().contains("registered storage base"), "{err}");
    }
    assert_eq!(provider.calls.load(Ordering::Relaxed), 0);
    assert_eq!(provider.tracker.stats().read_iops, 0);
    assert!(provider.params.lock().unwrap().is_empty());
}

#[rstest]
#[case::plain(false)]
#[case::wrapped(true)]
#[tokio::test]
async fn test_unregistered_external_blob_denied_by_default_and_opt_in_works(
    #[case] is_wrapped: bool,
) {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    let provider = Arc::new(BlobProvider::default());
    provider
        .origin
        .write(
            &Path::from("payload"),
            b"old".as_slice().into(),
            Default::default(),
        )
        .await
        .unwrap();
    let registry = Arc::new(StorageRegistry::default());
    registry.insert("probe", provider.clone());
    let session = Arc::new(Session::new(0, 0, registry));
    assert_eq!(
        session.unregistered_external_blob_policy(),
        UnregisteredExternalBlobPolicy::Allow
    );
    let cache = Arc::new(ImmutableCache::default());
    let params = StorageParams {
        backend_wrappers: is_wrapped
            .then(|| cache.clone() as Arc<dyn BackendWrapper>)
            .into_iter()
            .collect(),
        storage_options_accessor: Some(Arc::new(
            lance_io::storage::StorageOptionsAccessor::with_static_options(HashMap::from([(
                "primary_secret".to_string(),
                "must-not-leak".to_string(),
            )])),
        )),
        ..Default::default()
    };

    // Denied by default before any provider call or size discovery.
    let default_dataset = DatasetBuilder::from_uri(fixture.dataset.uri())
        .with_session(session.clone())
        .with_store_params(params.clone())
        .load()
        .await
        .unwrap();
    let field_id = default_dataset.schema().field("blob").unwrap().id as u32;
    let default_table = default_dataset.table_view().to_table();
    let err = BlobLocator::new(&default_table, field_id)
        .locate(
            &StoredBlob::External {
                base_id: 0,
                uri: "probe://bucket/payload",
                position: 0,
                size: 0,
            },
            0,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string()
            .contains("allow_external_blob_outside_bases"),
        "{err}"
    );
    assert_eq!(provider.calls.load(Ordering::Relaxed), 0);

    // Session Deny overrides explicit read-side opt-in.
    let deny_session = Arc::new(
        session
            .as_ref()
            .clone()
            .with_unregistered_external_blob_policy(UnregisteredExternalBlobPolicy::Deny),
    );
    let denied_dataset = DatasetBuilder::from_uri(fixture.dataset.uri())
        .with_session(deny_session)
        .with_store_params(params.clone())
        .with_allow_external_blob_outside_bases(true)
        .load()
        .await
        .unwrap();
    let denied_table = denied_dataset.table_view().to_table();
    let err = BlobLocator::new(&denied_table, field_id)
        .locate(
            &StoredBlob::External {
                base_id: 0,
                uri: "probe://bucket/payload",
                position: 0,
                size: 0,
            },
            0,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("base_id=0"), "{err}");
    assert_eq!(provider.calls.load(Ordering::Relaxed), 0);

    // Explicit read-side opt-in allows reading, preserves wrappers, and never
    // inherits primary credentials for cross-store targets.
    let dataset = DatasetBuilder::from_uri(fixture.dataset.uri())
        .with_session(session)
        .with_store_params(params)
        .with_allow_external_blob_outside_bases(true)
        .load()
        .await
        .unwrap();
    let table = dataset.table_view().to_table();
    let file = BlobLocator::new(&table, field_id)
        .locate(
            &StoredBlob::External {
                base_id: 0,
                uri: "probe://bucket/payload",
                position: 0,
                size: 0,
            },
            0,
        )
        .await
        .unwrap();
    assert_eq!(file.read().await.unwrap().as_ref(), b"old");
    assert!(provider.calls.load(Ordering::Relaxed) > 0);
    assert!(provider.tracker.stats().read_iops > 0);
    assert_eq!(cache.uncached_reads.load(Ordering::Relaxed) > 0, is_wrapped);
    for seen in provider.params.lock().unwrap().iter() {
        assert!(seen.storage_options().is_none(), "{seen:?}");
    }
}

#[rstest]
#[tokio::test]
async fn test_external_preserves_runtime_base_store(#[values(false, true)] is_wrapped: bool) {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    fixture
        .dataset
        .add_bases(
            vec![lance_table::format::BasePath::new(
                2,
                "memory://".to_string(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();
    let base_params = StorageParams {
        backend_wrappers: is_wrapped
            .then(|| Arc::new(IOTracker::default()) as Arc<dyn BackendWrapper>)
            .into_iter()
            .collect(),
        ..Default::default()
    };
    let dataset = DatasetBuilder::from_uri(fixture.dataset.uri())
        .with_base_store_params("memory://", base_params)
        .load()
        .await
        .unwrap();
    let store = dataset.storage(Some(2)).await.unwrap();
    let root = dataset.table_view().blob_base_path(Some(2)).unwrap();
    store
        .put(&root.clone().join("payload"), b"old")
        .await
        .unwrap();
    let field_id = dataset.schema().field("blob").unwrap().id as u32;
    let table = dataset.table_view().to_table();
    let file = BlobLocator::new(&table, field_id)
        .locate(
            &StoredBlob::External {
                base_id: 2,
                uri: "payload",
                position: 0,
                size: 3,
            },
            0,
        )
        .await
        .unwrap();
    if !is_wrapped {
        assert!(Arc::ptr_eq(file.storage(), &store));
    }
    assert_eq!(file.read().await.unwrap().as_ref(), b"old");
    store.put(&root.join("payload"), b"new").await.unwrap();
    assert_eq!(file.read_range(0..3).await.unwrap().as_ref(), b"new");
}

#[rstest]
#[case::exact_binding(true)]
#[case::absolute_uri(false)]
#[tokio::test]
async fn test_external_bypasses_cache_and_managed_keeps_cache(
    #[case] is_registered: bool,
    #[values(false, true)] prefetch: bool,
) {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    let base =
        lance_table::format::BasePath::new(2, "probe://bucket/base".to_string(), None, false);
    fixture
        .dataset
        .add_bases(vec![base.clone()], None)
        .await
        .unwrap();
    let provider = Arc::new(BlobProvider::default());
    let payload_path = Path::from("base/payload");
    provider
        .origin
        .write(&payload_path, b"old".as_slice().into(), Default::default())
        .await
        .unwrap();
    let registry = Arc::new(StorageRegistry::default());
    registry.insert("probe", provider.clone());
    let session = Arc::new(
        Session::new(0, 0, registry).with_unregistered_external_blob_policy(if is_registered {
            UnregisteredExternalBlobPolicy::Deny
        } else {
            UnregisteredExternalBlobPolicy::Allow
        }),
    );
    let cache = Arc::new(ImmutableCache::default());
    let observer = Arc::new(IOTracker::default());
    let options = HashMap::from([
        ("credential".to_string(), "base-secret".to_string()),
        ("endpoint".to_string(), "base-endpoint".to_string()),
    ]);
    let base_params = StorageParams {
        backend_wrappers: vec![cache.clone(), observer.clone()],
        block_size: Some(4096),
        storage_options_accessor: Some(Arc::new(
            lance_io::storage::StorageOptionsAccessor::with_static_options(options.clone()),
        )),
        ..Default::default()
    };
    let mut builder = DatasetBuilder::from_uri(fixture.dataset.uri())
        .with_session(session)
        .with_base_store_params(&base.path, base_params);
    if !is_registered {
        builder = builder.with_allow_external_blob_outside_bases(true);
    }
    let dataset = builder.load().await.unwrap();
    let field_id = dataset.schema().field("blob").unwrap().id as u32;
    let external_uri = if is_registered {
        "payload"
    } else {
        "probe://bucket/base/payload"
    };
    let external = StoredBlob::External {
        base_id: if is_registered { 2 } else { 0 },
        uri: external_uri,
        position: 0,
        size: if prefetch { 0 } else { 3 },
    };
    let descriptions = super::descriptor(
        Some(BlobKind::External),
        0,
        0,
        if is_registered { 2 } else { 0 },
        external_uri,
        true,
    );
    let managed = StoredBlob::Managed {
        base_id: Some(2),
        uri: "payload",
        position: 0,
        size: 3,
    };
    let table = dataset.table_view().to_table();
    let mut locator = BlobLocator::new(&table, field_id);
    let managed_file = locator.locate(&managed, 0).await.unwrap();
    assert_eq!(managed_file.read().await.unwrap().as_ref(), b"old");
    assert!(provider.tracker.incremental_stats().read_iops > 0);
    assert_eq!(
        managed_file.read_range(0..3).await.unwrap().as_ref(),
        b"old"
    );
    assert_eq!(provider.tracker.incremental_stats().read_iops, 0);

    if prefetch {
        locator
            .prefetch_external_sizes(&descriptions)
            .await
            .unwrap();
    }
    let external_file = locator.locate(&external, 0).await.unwrap();
    assert_eq!(
        Arc::ptr_eq(managed_file.storage(), external_file.storage()),
        is_registered
    );
    observer.incremental_stats();
    assert_eq!(external_file.read().await.unwrap().as_ref(), b"old");
    assert!(observer.incremental_stats().read_iops > 0);
    assert!(provider.tracker.incremental_stats().read_iops > 0);
    let next_payload: &[u8] = if prefetch { b"new-size" } else { b"new" };
    provider
        .origin
        .write(&payload_path, next_payload.into(), Default::default())
        .await
        .unwrap();
    // A caller may resolve an external URI to the same binding and path as
    // a managed blob. A coalesced read must keep the two cache policies apart.
    let direct = lance_table_runtime::blob::BlobFile::new_external(
        managed_file.storage().clone(),
        payload_path.clone(),
        external_uri.to_owned(),
        0,
        3,
    );
    let reads = lance_table_runtime::blob::read_blob_files([Some(&managed_file), Some(&direct)])
        .execute()
        .await
        .unwrap();
    assert_eq!(reads[0].data.as_deref(), Some(b"old".as_slice()));
    assert_eq!(reads[1].data.as_deref(), Some(b"new".as_slice()));
    assert!(provider.tracker.incremental_stats().read_iops > 0);
    let mut next_locator = BlobLocator::new(&table, field_id);
    if prefetch {
        next_locator
            .prefetch_external_sizes(&descriptions)
            .await
            .unwrap();
    }
    let external_file = next_locator.locate(&external, 0).await.unwrap();
    assert_eq!(external_file.size(), next_payload.len() as u64);
    assert_eq!(external_file.read().await.unwrap().as_ref(), next_payload);
    assert!(provider.tracker.incremental_stats().read_iops > 0);
    assert_eq!(
        next_locator
            .locate(&managed, 0)
            .await
            .unwrap()
            .read()
            .await
            .unwrap()
            .as_ref(),
        b"old"
    );
    assert_eq!(provider.tracker.incremental_stats().read_iops, 0);

    // Wrapped registered bases intentionally have a dataset-scoped binding;
    // absolute URIs use a separate registry binding. Neither may reopen per batch.
    let expected_bindings = if is_registered { 1 } else { 2 };
    assert_eq!(provider.params.lock().unwrap().len(), expected_bindings);
    // A scan shares this execution across batches, but creates a new locator per batch.
    let execution = Arc::new(ReadBlobsExecution::new(None));
    let external_store = external_file.storage();
    let managed_store = managed_file.storage();
    for batch in 0..4 {
        let payload: &[u8] = if batch % 2 == 0 { b"new" } else { b"now" };
        provider
            .origin
            .write(&payload_path, payload.into(), Default::default())
            .await
            .unwrap();
        let mut locator = BlobLocator::new(&table, field_id);
        let mut entries: Vec<BlobEntry> = Vec::new();
        for (selection_index, (position, size)) in [(0, 2), (1, 2), (0, 2)].into_iter().enumerate()
        {
            let file = locator
                .locate(
                    &StoredBlob::External {
                        base_id: if is_registered { 2 } else { 0 },
                        uri: external_uri,
                        position,
                        size,
                    },
                    0,
                )
                .await
                .unwrap();
            assert!(Arc::ptr_eq(file.storage(), external_store));
            entries.push(BlobEntry {
                selection_index,
                file,
                requested_range: None,
            });
        }
        provider.tracker.incremental_stats();
        let mut blobs = execute_blob_entries_with_execution(entries, 2, execution.clone())
            .await
            .unwrap();
        blobs.sort_by_key(|blob| blob.selection_index);
        assert_eq!(blobs[0].data.as_ref(), &payload[..2]);
        assert_eq!(blobs[1].data.as_ref(), &payload[1..]);
        assert_eq!(blobs[2].data.as_ref(), &payload[..2]);
        let stats = provider.tracker.incremental_stats();
        assert_eq!(stats.read_iops, 1, "{stats:?}");
        assert_eq!(stats.requests.len(), 1);
        assert_eq!(stats.requests[0].range, Some(0..3));

        let managed_file = locator.locate(&managed, 0).await.unwrap();
        assert!(Arc::ptr_eq(managed_file.storage(), managed_store));
        let blobs = execute_blob_entries_with_execution(
            vec![BlobEntry {
                selection_index: 0,
                file: managed_file,
                requested_range: None,
            }],
            2,
            execution.clone(),
        )
        .await
        .unwrap();
        assert_eq!(blobs[0].data.as_ref(), b"old");
        assert_eq!(provider.tracker.incremental_stats().read_iops, 0);
        assert_eq!(provider.params.lock().unwrap().len(), expected_bindings);
    }
    assert!(observer.stats().read_iops > 0);
    assert!(cache.uncached_reads.load(Ordering::Relaxed) > 0);
    assert_eq!(provider.params.lock().unwrap().len(), expected_bindings);
    for params in provider.params.lock().unwrap().iter() {
        assert_eq!(params.storage_options().unwrap(), &options);
        assert_eq!(params.block_size, Some(4096));
    }
}

#[tokio::test]
async fn test_remote_dataset_rejects_local_base_and_external_blob_unconditionally() {
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(StorageRegistry::default());
    registry.insert("probe", provider);
    let session = Arc::new(Session::new(0, 0, registry));

    let local_dir = TempStdDir::default();
    let local_file = local_dir.join("secret.bin");
    std::fs::write(&local_file, b"secret").unwrap();
    let local_dir_uri = Url::from_directory_path(&local_dir).unwrap().to_string();
    let local_file_uri = Url::from_file_path(&local_file).unwrap().to_string();

    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_bytes(b"ok").unwrap();
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "probe://bucket-a/table",
            Some(WriteParams {
                session: Some(session.clone()),
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    // Unregistered local external blob is rejected even with read opt-in and
    // an explicit base_store_params grant.
    let opted_in = DatasetBuilder::from_uri(dataset.uri())
        .with_session(session.clone())
        .with_base_store_params(&local_dir_uri, StorageParams::default())
        .with_allow_external_blob_outside_bases(true)
        .load()
        .await
        .unwrap();
    let field_id = opted_in.schema().field("blob").unwrap().id as u32;
    let table = opted_in.table_view().to_table();
    let err = BlobLocator::new(&table, field_id)
        .locate(
            &StoredBlob::External {
                base_id: 0,
                uri: &local_file_uri,
                position: 0,
                size: 6,
            },
            0,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("local external blob"), "{err}");

    // Registered local base is rejected at open even with base_store_params and
    // allow_external_blob_outside_bases=true.
    dataset
        .add_bases(
            vec![lance_table::format::BasePath::new(
                1,
                local_dir_uri.clone(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();
    let err = DatasetBuilder::from_uri(dataset.uri())
        .with_session(session)
        .with_base_store_params(&local_dir_uri, StorageParams::default())
        .with_allow_external_blob_outside_bases(true)
        .load()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("local storage base"), "{err}");
}

#[tokio::test]
async fn test_same_store_shallow_clone_chained_clone_and_branch_work_without_grants() {
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(StorageRegistry::default());
    registry.insert("probe", provider);
    let session = Arc::new(Session::new(0, 0, registry));

    let batch1 = arrow_array::record_batch!(("id", Int32, [1, 2])).unwrap();
    let batch2 = arrow_array::record_batch!(("id", Int32, [3, 4])).unwrap();

    let mut source = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(batch1)],
            arrow_array::record_batch!(("id", Int32, [1]))
                .unwrap()
                .schema(),
        ),
        "probe://bucket-a/source",
        Some(WriteParams {
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut first_clone = source
        .shallow_clone("probe://bucket-a/clone1", source.version_id(), None)
        .await
        .unwrap();
    let schema = batch2.schema();
    first_clone
        .append(RecordBatchIterator::new(vec![Ok(batch2)], schema), None)
        .await
        .unwrap();

    let chained_clone = first_clone
        .shallow_clone("probe://bucket-a/clone2", first_clone.version_id(), None)
        .await
        .unwrap();

    // Reopen clone and chained clone in the same bucket without base_store_params.
    let reopened_chained = DatasetBuilder::from_uri(chained_clone.uri())
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(reopened_chained.count_rows(None).await.unwrap(), 4);
    for &base_id in reopened_chained.manifest.base_paths.keys() {
        let base_store = reopened_chained.storage(Some(base_id)).await.unwrap();
        assert!(Arc::ptr_eq(
            &base_store,
            &reopened_chained.table_state.storage
        ));
    }

    // Physical branch URI opens directly in the same bucket without base_store_params.
    let branch = source
        .create_branch("feature", source.version_id(), None)
        .await
        .unwrap();
    let reopened_branch = DatasetBuilder::from_uri(branch.uri())
        .with_session(session)
        .load()
        .await
        .unwrap();
    assert_eq!(reopened_branch.count_rows(None).await.unwrap(), 2);
}

#[tokio::test]
async fn test_cross_store_base_denied_by_default_and_never_inherits_primary_credentials() {
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(StorageRegistry::default());
    registry.insert("probe", provider.clone());
    let session = Arc::new(Session::new(0, 0, registry));

    let batch = arrow_array::record_batch!(("id", Int32, [1, 2])).unwrap();
    let primary_options = HashMap::from([("secret_key".to_string(), "primary-secret".to_string())]);
    let primary_params = StorageParams {
        storage_options_accessor: Some(Arc::new(
            lance_io::storage::StorageOptionsAccessor::with_static_options(primary_options),
        )),
        ..Default::default()
    };
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(
                vec![Ok(batch)],
                arrow_array::record_batch!(("id", Int32, [1]))
                    .unwrap()
                    .schema(),
            ),
            "probe://bucket-a/table",
            Some(WriteParams {
                session: Some(session.clone()),
                store_params: Some(primary_params.clone()),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    // Open handle before adding a cross-store base so we can also test checkout_latest.
    let mut reader_before_base = DatasetBuilder::from_uri(dataset.uri())
        .with_session(session.clone())
        .with_store_params(primary_params.clone())
        .load()
        .await
        .unwrap();

    dataset
        .add_bases(
            vec![lance_table::format::BasePath::new(
                1,
                "probe://bucket-b/external".to_string(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();

    // Open without base_store_params fails eagerly before contacting bucket-b.
    provider.params.lock().unwrap().clear();
    let err = DatasetBuilder::from_uri(dataset.uri())
        .with_session(session.clone())
        .with_store_params(primary_params.clone())
        .load()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("base_store_params"), "{err}");

    // checkout_latest also rejects newly introduced unauthorized cross-store bases.
    let err = reader_before_base.checkout_latest().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("base_store_params"), "{err}");

    // Explicit prefix grant uses only its independent options (never primary credentials).
    let base_options = HashMap::from([("secret_key".to_string(), "base-b-secret".to_string())]);
    let base_params = StorageParams {
        storage_options_accessor: Some(Arc::new(
            lance_io::storage::StorageOptionsAccessor::with_static_options(base_options.clone()),
        )),
        ..Default::default()
    };
    provider.params.lock().unwrap().clear();
    let granted = DatasetBuilder::from_uri(dataset.uri())
        .with_session(session.clone())
        .with_store_params(primary_params.clone())
        .with_base_store_params("probe://bucket-b", base_params)
        .load()
        .await
        .unwrap();
    let _ = granted.storage(Some(1)).await.unwrap();
    let recorded = provider.params.lock().unwrap().clone();
    assert!(
        recorded
            .iter()
            .any(|p| p.storage_options() == Some(&base_options)),
        "{recorded:?}"
    );
    assert!(
        !recorded.iter().any(|p| {
            p.storage_options()
                .and_then(|o| o.get("secret_key"))
                .is_some_and(|v| v == "primary-secret")
        }),
        "primary secret leaked into cross-store base: {recorded:?}"
    );

    // Legacy read opt-in opens cross-store base with independent default params
    // (never primary credentials).
    provider.params.lock().unwrap().clear();
    let legacy = DatasetBuilder::from_uri(dataset.uri())
        .with_session(session)
        .with_store_params(primary_params)
        .with_allow_external_blob_outside_bases(true)
        .load()
        .await
        .unwrap();
    let _ = legacy.storage(Some(1)).await.unwrap();
    let recorded = provider.params.lock().unwrap().clone();
    assert!(
        recorded.iter().any(|p| p.storage_options().is_none()),
        "{recorded:?}"
    );
    assert!(
        !recorded.iter().any(|p| {
            p.storage_options()
                .and_then(|o| o.get("secret_key"))
                .is_some_and(|v| v == "primary-secret")
        }),
        "primary secret leaked into legacy cross-store base: {recorded:?}"
    );
}

#[cfg(feature = "huggingface")]
#[tokio::test]
async fn test_loaded_hf_base_inherits_primary_revision() {
    use lance_io::storage::providers::huggingface::HuggingfaceStoreProvider;

    #[derive(Debug)]
    struct FakeHfProvider(Arc<dyn StorageBackend>);

    #[async_trait]
    impl StorageProvider for FakeHfProvider {
        async fn new_backend(&self, uri: Url, params: &StorageParams) -> Result<BackendConfig> {
            let mut config = BackendConfig::new(self.0.clone(), "hf");
            config.store_prefix = Some(
                HuggingfaceStoreProvider
                    .calculate_storage_prefix(&uri, params.storage_options())?,
            );
            config.is_local = false;
            config.is_remote = true;
            Ok(config)
        }

        fn extract_path(&self, uri: &Url) -> Result<Path> {
            HuggingfaceStoreProvider.extract_path(uri)
        }

        fn calculate_storage_prefix(
            &self,
            uri: &Url,
            storage_options: Option<&HashMap<String, String>>,
        ) -> Result<String> {
            HuggingfaceStoreProvider.calculate_storage_prefix(uri, storage_options)
        }
    }

    let backing = memory_backend();
    let session = Arc::new(Session::default());
    session
        .store_registry()
        .insert("hf", Arc::new(FakeHfProvider(backing.clone())));
    let primary_uri = "hf://datasets/fixture/repo/table";
    let base_uri = "hf://datasets/fixture/repo/external";
    let options = HashMap::from([("hf_revision".to_owned(), "pinned".to_owned())]);
    let params = StorageParams {
        storage_options_accessor: Some(Arc::new(
            lance_io::storage::StorageOptionsAccessor::with_static_options(options),
        )),
        ..Default::default()
    };
    let commit_handler = Arc::new(ConditionalPutCommitHandler);
    let batch = arrow_array::record_batch!(("id", Int32, [1])).unwrap();
    let source = Arc::new(
        Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            primary_uri,
            Some(WriteParams {
                session: Some(session.clone()),
                store_params: Some(params.clone()),
                commit_handler: Some(commit_handler.clone()),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    source
        .add_bases(
            vec![lance_table::format::BasePath::new(
                1,
                base_uri.to_owned(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();
    let path = Path::from("external/payload");
    backing
        .write(
            &path,
            bytes::Bytes::from_static(b"fixture").into(),
            Default::default(),
        )
        .await
        .unwrap();

    let opened = DatasetBuilder::from_uri(primary_uri)
        .with_session(session)
        .with_store_params(params)
        .with_commit_handler(commit_handler)
        .load()
        .await
        .unwrap();
    let store = opened.storage(Some(1)).await.unwrap();
    assert!(
        store.store_prefix.ends_with("@pinned"),
        "{}",
        store.store_prefix
    );
    assert_eq!(
        store.read_one_all(&path).await.unwrap().as_ref(),
        b"fixture"
    );
}

#[tokio::test]
async fn test_explicit_base_store_params_override_same_store_and_pick_longest_prefix() {
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(StorageRegistry::default());
    registry.insert("probe", provider.clone());
    let session = Arc::new(Session::new(0, 0, registry));

    let batch = arrow_array::record_batch!(("id", Int32, [1])).unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(
                vec![Ok(batch)],
                arrow_array::record_batch!(("id", Int32, [1]))
                    .unwrap()
                    .schema(),
            ),
            "probe://container/table",
            Some(WriteParams {
                session: Some(session.clone()),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    dataset
        .add_bases(
            vec![lance_table::format::BasePath::new(
                1,
                "probe://container/dir/sub/base".to_string(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();

    let broad_opts = HashMap::from([("account".to_string(), "broad".to_string())]);
    let specific_opts = HashMap::from([("account".to_string(), "specific".to_string())]);
    provider.params.lock().unwrap().clear();
    let opened = DatasetBuilder::from_uri(dataset.uri())
        .with_session(session)
        .with_base_store_params(
            "probe://container/dir",
            StorageParams {
                storage_options_accessor: Some(Arc::new(
                    lance_io::storage::StorageOptionsAccessor::with_static_options(broad_opts),
                )),
                ..Default::default()
            },
        )
        .with_base_store_params(
            "probe://container/dir/sub",
            StorageParams {
                storage_options_accessor: Some(Arc::new(
                    lance_io::storage::StorageOptionsAccessor::with_static_options(
                        specific_opts.clone(),
                    ),
                )),
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    let base_store = opened.storage(Some(1)).await.unwrap();
    assert!(!Arc::ptr_eq(&base_store, &opened.table_state.storage));
    let recorded = provider.params.lock().unwrap().clone();
    assert!(
        recorded
            .iter()
            .any(|p| p.storage_options() == Some(&specific_opts)),
        "{recorded:?}"
    );
}
