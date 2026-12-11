// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::blob::{BlobArrayBuilder, blob_field};
use crate::dataset::blob::test_util::create_multi_base_blob_v2_fixture;
use crate::dataset::{DatasetBuilder, ReadParams, WriteParams};
use crate::session::{Session, UnregisteredExternalBlobPolicy};
use arrow_array::{RecordBatch, RecordBatchIterator};
use arrow_schema::Schema;
use futures::stream::BoxStream;
use lance_core::utils::tempfile::TempStdDir;
use lance_derive::async_trait;
use lance_file::version::LanceFileVersion;
use lance_io::object_store::{
    ChainedWrappingObjectStore, ObjectStoreParams, ObjectStoreProvider, ObjectStoreRegistry,
    WrappingObjectStore,
};
use lance_io::utils::tracking_store::IOTracker;
use lance_table_runtime::blob::execution::{
    BlobEntry, ReadBlobsExecution, execute_blob_entries_with_execution,
};
use object_store::list::PaginatedListStore;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStoreExt as _, PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory,
};
use rstest::rstest;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
use url::Url;

#[derive(Debug, Default)]
struct BlobProvider {
    origin: Arc<InMemory>,
    tracker: IOTracker,
    calls: AtomicUsize,
    params: Mutex<Vec<ObjectStoreParams>>,
}

#[async_trait]
impl ObjectStoreProvider for BlobProvider {
    async fn new_store(&self, _uri: Url, params: &ObjectStoreParams) -> Result<ObjectStore> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.params.lock().unwrap().push(params.clone());
        let mut store = ObjectStore::new(
            self.tracker.wrap("", self.origin.clone()),
            Url::parse("memory://").unwrap(),
            params.block_size,
            None,
            false,
            true,
            4,
            0,
            params.storage_options(),
        );
        store.store_prefix = "probe".to_owned();
        Ok(store)
    }

    fn extract_path(&self, uri: &Url) -> Result<Path> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Path::from_url_path(uri.path())
            .map_err(|error| Error::invalid_input(format!("Invalid source path: {error}")))
    }

    fn calculate_object_store_prefix(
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
    cache: Arc<InMemory>,
    original: Arc<dyn object_store::ObjectStore>,
}

impl std::fmt::Display for ReadThroughCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ReadThroughCache")
    }
}

#[async_trait]
impl object_store::ObjectStore for ReadThroughCache {
    async fn get_opts(&self, path: &Path, options: GetOptions) -> object_store::Result<GetResult> {
        if self.cache.head(path).await.is_err() {
            let bytes = self.original.get(path).await?.bytes().await?;
            self.cache.put(path, bytes.into()).await?;
        }
        self.cache.get_opts(path, options).await
    }

    async fn put_opts(
        &self,
        path: &Path,
        bytes: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.original.put_opts(path, bytes, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.original.put_multipart_opts(path, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.original.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.original.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.original.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.original.copy_opts(from, to, options).await
    }
}

/// A read-through cache with the server page cache's immutable-object assumption.
/// Its state survives opening another wrapped store.
#[derive(Debug, Default)]
struct ImmutableCache {
    cache: Arc<InMemory>,
    external_wraps: AtomicUsize,
}

impl WrappingObjectStore for ImmutableCache {
    fn wrap(
        &self,
        _prefix: &str,
        original: Arc<dyn object_store::ObjectStore>,
    ) -> Arc<dyn object_store::ObjectStore> {
        Arc::new(ReadThroughCache {
            cache: self.cache.clone(),
            original,
        })
    }

    fn wrap_external_blob(
        &self,
        _prefix: &str,
        original: Arc<dyn object_store::ObjectStore>,
        _wrapped: Arc<dyn object_store::ObjectStore>,
    ) -> Arc<dyn object_store::ObjectStore> {
        self.external_wraps.fetch_add(1, Ordering::Relaxed);
        original
    }

    fn wrap_paginated(
        &self,
        _prefix: &str,
        _original: Arc<dyn PaginatedListStore>,
    ) -> Option<Arc<dyn PaginatedListStore>> {
        None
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
    let registry = Arc::new(ObjectStoreRegistry::default());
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
#[case::object_store("file-object-store:///etc/passwd")]
#[case::uring("file+uring:///etc/passwd")]
#[case::bare("/etc/passwd")]
#[case::relative("relative/payload")]
#[tokio::test]
async fn test_external_write_denies_filtered_providers(
    #[case] uri: &str,
    #[values(false, true)] allow_outside: bool,
) {
    let registry = ObjectStoreRegistry::default();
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
async fn test_unregistered_external_blob_policy(
    #[case] size: u64,
    #[case] prefetch: bool,
    #[values(false, true)] service_deny: bool,
) {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert("probe", provider.clone());
    let policy = if service_deny {
        UnregisteredExternalBlobPolicy::Deny
    } else {
        UnregisteredExternalBlobPolicy::Allow
    };
    let session = Session::new(0, 0, registry).with_unregistered_external_blob_policy(policy);
    let dataset = DatasetBuilder::from_uri(fixture.dataset.uri())
        .with_read_params(ReadParams {
            session: Some(Arc::new(session)),
            allow_external_blob_outside_bases: service_deny,
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let dataset = dataset
        .reconfigure(crate::dataset::DatasetRuntimeConfig {
            metadata_cache_size_bytes: Some(4096),
            ..Default::default()
        })
        .await
        .unwrap();
    let field_id = dataset.schema().field("blob").unwrap().id as u32;
    let table = dataset.table_view().to_table();
    let mut locator = BlobLocator::new(&table, field_id);
    let local_fixture = TempStdDir::default();
    let local_file = local_fixture.join("sample.bin");
    std::fs::write(&local_file, b"sample").unwrap();
    let local_uri = Url::from_file_path(local_file).unwrap();
    for uri in ["probe://bucket/asset", local_uri.as_str()] {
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
        let message = err.to_string();
        assert!(
            message.contains("External blob with base_id=0 is not allowed"),
            "{err}"
        );
        assert!(message.contains("registered storage base"), "{err}");
        if service_deny {
            assert!(message.contains("not allowed by this session"), "{err}");
            assert!(
                !message.contains("allow_external_blob_outside_bases"),
                "{err}"
            );
        } else {
            for hint in [
                "by default starting in Lance v16",
                "authorize its prefix with base_store_params",
                "For trusted legacy tables, set allow_external_blob_outside_bases in the read parameters",
            ] {
                assert!(message.contains(hint), "missing {hint:?} in {err}");
            }
        }
    }
    assert_eq!(provider.calls.load(Ordering::Relaxed), 0);
    assert_eq!(provider.tracker.stats().read_iops, 0);
    assert!(provider.params.lock().unwrap().is_empty());
}

#[tokio::test]
async fn test_registered_bases_require_a_matching_prefix_on_open_and_checkout() {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert("probe", provider.clone());
    let session = Arc::new(Session::new(0, 1024 * 1024, registry));
    let base = lance_table::format::BasePath::new(
        2,
        "probe://bucket/assets/media".to_owned(),
        None,
        false,
    );
    let registered = fixture.dataset.add_bases(vec![base], None).await.unwrap();
    let builder = DatasetBuilder::from_uri(fixture.dataset.uri()).with_session(session);
    let mut historical = builder.clone().with_version(1).load().await.unwrap();

    for prefix in [
        "probe://bucket/asset",
        "probe://other/assets",
        "shared-memory://bucket/assets",
    ] {
        let error = builder
            .clone()
            .with_base_store_params(prefix, Default::default())
            .load()
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("base_store_params"), "{error}");
    }
    let error = historical.checkout_latest().await.unwrap_err();
    assert!(error.to_string().contains("base_store_params"), "{error}");
    assert_eq!(historical.version_id(), 1);
    let error = historical
        .checkout_version(registered.version_id())
        .await
        .unwrap_err();
    assert!(error.to_string().contains("base_store_params"), "{error}");
    let error = historical
        .with_manifest_view(registered.manifest.clone())
        .unwrap_err();
    assert!(error.to_string().contains("base_store_params"), "{error}");
    assert_eq!(provider.calls.load(Ordering::Relaxed), 0);
    assert_eq!(provider.tracker.stats().read_iops, 0);

    let allowed = builder
        .clone()
        .with_storage_option("read_context", "primary")
        .with_base_store_params("probe://bucket/", Default::default())
        .with_base_store_params(
            "probe://bucket/assets/",
            ObjectStoreParams {
                block_size: Some(8192),
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    assert_eq!(
        allowed.object_store(Some(2)).await.unwrap().block_size(),
        8192
    );
    {
        let observed = provider.params.lock().unwrap();
        assert_eq!(observed.len(), 1);
        assert!(observed[0].storage_options().is_none());
    }

    let error = builder.load().await.unwrap_err();
    assert!(error.to_string().contains("base_store_params"), "{error}");
    assert_eq!(provider.params.lock().unwrap().len(), 1);
}

#[rstest]
#[case::scoped_write_options(false)]
#[case::explicit_base_binding(true)]
#[tokio::test]
async fn test_write_returns_independent_base_binding(#[case] explicit: bool) {
    let directory = TempStdDir::default();
    let uri = directory.to_str().unwrap();
    let base = "probe://bucket/assets";
    let blob_uri = "probe://bucket/assets/sample.bin";
    let provider = Arc::new(BlobProvider::default());
    provider
        .origin
        .put(
            &Path::from("assets/sample.bin"),
            b"sample".as_slice().into(),
        )
        .await
        .unwrap();
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert("probe", provider.clone());
    let session = Arc::new(Session::new(0, 1024 * 1024, registry));
    let store_params = |options| ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(
            lance_io::object_store::StorageOptionsAccessor::with_static_options(options),
        )),
        ..Default::default()
    };
    let mut primary = HashMap::from([("primary_marker".to_owned(), "primary".to_owned())]);
    let expected = HashMap::from([("binding_marker".to_owned(), "registered".to_owned())]);
    if !explicit {
        primary.insert("base_1.binding_marker".to_owned(), "registered".to_owned());
    }
    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_uri(blob_uri).unwrap();
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let reader = || RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone());
    let mut dataset = Dataset::write(
        reader(),
        uri,
        Some(WriteParams {
            initial_bases: Some(vec![lance_table::format::BasePath::new(
                1,
                base.to_owned(),
                None,
                false,
            )]),
            data_storage_version: Some(LanceFileVersion::V2_2),
            store_params: Some(store_params(primary)),
            base_store_params: explicit
                .then(|| HashMap::from([(base.to_owned(), store_params(expected.clone()))])),
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    provider.params.lock().unwrap().clear();
    dataset.append(reader(), None).await.unwrap();
    {
        let observed = provider.params.lock().unwrap();
        assert_eq!(observed.len(), 1);
        assert_eq!(observed[0].storage_options(), Some(&expected));
    }
    let dataset = Arc::new(dataset);
    for blob in dataset
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap()
    {
        let blob = blob.unwrap();
        assert_eq!(blob.base_id(), Some(1));
        assert_eq!(blob.read().await.unwrap().as_ref(), b"sample");
    }
    let builder = DatasetBuilder::from_uri(uri).with_session(session);
    let error = builder.clone().load().await.unwrap_err();
    assert!(error.to_string().contains("base_store_params"), "{error}");
    let reopened = builder
        .with_base_store_params(base, store_params(expected))
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.count_rows(None).await.unwrap(), 2);
}

#[cfg(feature = "huggingface")]
#[tokio::test]
async fn test_hf_base_authorization_validates_the_matching_revision_before_open() {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert("hf", provider.clone());
    let session = Arc::new(Session::new(0, 1024 * 1024, registry));
    fixture
        .dataset
        .add_bases(
            vec![lance_table::format::BasePath::new(
                2,
                "hf://datasets/example/media@fixture-rev/assets/video".to_owned(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();
    let builder = DatasetBuilder::from_uri(fixture.dataset.uri()).with_session(session);
    let conflicting = ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(
            lance_io::object_store::StorageOptionsAccessor::with_static_options(HashMap::from([(
                "hf_revision".to_owned(),
                "other-rev".to_owned(),
            )])),
        )),
        ..Default::default()
    };
    for (prefix, error_text) in [
        (
            "hf://datasets/example/media@other-rev/assets",
            "base_store_params",
        ),
        ("hf://datasets/example/another/assets", "base_store_params"),
        ("hf://datasets/example/media/asset", "base_store_params"),
        (
            "hf://datasets/example/media/assets",
            "conflicts with revision",
        ),
        (
            "hf://datasets/example/media@fixture-rev/assets",
            "conflicts with revision",
        ),
    ] {
        let error = builder
            .clone()
            .with_base_store_params(prefix, conflicting.clone())
            .load()
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(error_text), "{error}");
    }
    assert_eq!(provider.calls.load(Ordering::Relaxed), 0);
    assert_eq!(provider.tracker.stats().read_iops, 0);

    let dataset = builder
        .with_base_store_params("hf://datasets/example/media/assets", conflicting)
        .with_base_store_params(
            "hf://dataset/example/media@fixture-rev/assets/",
            Default::default(),
        )
        .load()
        .await
        .unwrap();
    let base = dataset.table_view().blob_base_path(Some(2)).unwrap();
    let path = base.join("sample.bin");
    provider
        .origin
        .put(&path, b"sample".as_slice().into())
        .await
        .unwrap();
    let store = dataset.object_store(Some(2)).await.unwrap();
    assert_eq!(
        store
            .inner
            .get(&path)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap()
            .as_ref(),
        b"sample"
    );
}

#[tokio::test]
async fn test_remote_table_rejects_local_base_even_with_legacy_opt_in() {
    let registry = Arc::new(ObjectStoreRegistry::default());
    let local = Arc::new(BlobProvider::default());
    registry.insert("file-object-store", local.clone());
    let session = Arc::new(Session::new(0, 0, registry));
    let uri = "shared-memory://read-boundary/table";
    let batch = arrow_array::record_batch!(("id", Int32, [1])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        uri,
        Some(WriteParams {
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fixture = TempStdDir::default();
    let base_uri = format!(
        "file-object-store://{}",
        Url::from_directory_path(fixture.to_str().unwrap())
            .unwrap()
            .path()
    );
    Arc::new(dataset)
        .add_bases(
            vec![lance_table::format::BasePath::new(
                1,
                base_uri.clone(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();
    let error = DatasetBuilder::from_uri(uri)
        .with_session(session)
        .with_base_store_params(base_uri, Default::default())
        .with_allow_external_blob_outside_bases(true)
        .load()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("cannot read local storage"),
        "{error}"
    );
    assert_eq!(local.calls.load(Ordering::Relaxed), 0);
}

#[rstest]
#[case::plain(false)]
#[case::wrapped(true)]
#[tokio::test]
async fn test_unregistered_external_blob_read_opt_in(#[case] is_wrapped: bool) {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    let provider = Arc::new(BlobProvider::default());
    provider
        .origin
        .put(&Path::from("payload"), b"old".as_slice().into())
        .await
        .unwrap();
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert("probe", provider.clone());
    let session = Arc::new(Session::new(0, 0, registry));
    assert_eq!(
        session.unregistered_external_blob_policy(),
        UnregisteredExternalBlobPolicy::Allow
    );
    let cache = Arc::new(ImmutableCache::default());
    let params = ObjectStoreParams {
        object_store_wrapper: is_wrapped.then(|| cache.clone() as Arc<dyn WrappingObjectStore>),
        ..Default::default()
    };
    let dataset = DatasetBuilder::from_uri(fixture.dataset.uri())
        .with_session(session)
        .with_allow_external_blob_outside_bases(true)
        .with_base_store_params("probe://bucket/", params)
        .load()
        .await
        .unwrap();
    let dataset = dataset.reconfigure(Default::default()).await.unwrap();
    let dataset = dataset
        .checkout_version(dataset.version_id())
        .await
        .unwrap();
    let field_id = dataset.schema().field("blob").unwrap().id as u32;
    let table = dataset.table_view().to_table();
    let blob = StoredBlob::External {
        base_id: 0,
        uri: "probe://bucket/payload",
        position: 0,
        size: 0,
    };
    let mut locator = BlobLocator::new(&table, field_id);
    locator
        .prefetch_external_sizes(&super::descriptor(
            Some(BlobKind::External),
            0,
            0,
            0,
            "probe://bucket/payload",
            true,
        ))
        .await
        .unwrap();
    let file = locator.locate(&blob, 0).await.unwrap();
    assert_eq!(
        provider.params.lock().unwrap().len(),
        1,
        "size and payload share a store"
    );
    let next = BlobLocator::new(&table, field_id)
        .locate(&blob, 0)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(file.object_store(), next.object_store()));
    assert_eq!(file.read().await.unwrap().as_ref(), b"old");
    provider
        .origin
        .put(&Path::from("payload"), b"new".as_slice().into())
        .await
        .unwrap();
    assert_eq!(next.read().await.unwrap().as_ref(), b"new");
    assert!(provider.calls.load(Ordering::Relaxed) > 0);
    assert!(provider.tracker.stats().read_iops > 0);
    assert_eq!(cache.external_wraps.load(Ordering::Relaxed) > 0, is_wrapped);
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
    let dataset = DatasetBuilder::from_uri(fixture.dataset.uri())
        .with_base_store_params(
            "memory://",
            ObjectStoreParams {
                object_store_wrapper: is_wrapped
                    .then(|| Arc::new(IOTracker::default()) as Arc<dyn WrappingObjectStore>),
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    let store = dataset.object_store(Some(2)).await.unwrap();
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
        assert!(Arc::ptr_eq(file.object_store(), &store));
    }
    assert_eq!(file.read().await.unwrap().as_ref(), b"old");
    store.put(&root.join("payload"), b"new").await.unwrap();
    assert_eq!(file.read_range(0..3).await.unwrap().as_ref(), b"new");
}

#[rstest]
#[case::exact_binding(true, true)]
#[case::prefix_binding(true, false)]
#[case::absolute_uri(false, false)]
#[tokio::test]
async fn test_external_bypasses_cache_and_managed_keeps_cache(
    #[case] is_registered: bool,
    #[case] exact_binding: bool,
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
        .put(&payload_path, b"old".as_slice().into())
        .await
        .unwrap();
    let registry = Arc::new(ObjectStoreRegistry::default());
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
    let wrapper = Arc::new(ChainedWrappingObjectStore::new(vec![
        cache.clone(),
        observer.clone(),
    ]));
    let options = HashMap::from([
        ("credential".to_string(), "base-secret".to_string()),
        ("endpoint".to_string(), "base-endpoint".to_string()),
    ]);
    let params = ObjectStoreParams {
        object_store_wrapper: Some(wrapper.clone()),
        block_size: Some(4096),
        ..Default::default()
    };
    let builder = DatasetBuilder::from_uri(fixture.dataset.uri()).with_session(session);
    let dataset = if !is_registered {
        builder.with_allow_external_blob_outside_bases(true)
    } else {
        builder
    };
    let params = ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(
            lance_io::object_store::StorageOptionsAccessor::with_static_options(options.clone()),
        )),
        ..params
    };
    let prefix = if exact_binding {
        base.path.as_str()
    } else {
        "probe://bucket/"
    };
    let dataset = dataset
        .with_base_store_params(prefix, params)
        .load()
        .await
        .unwrap();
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
    assert!(!Arc::ptr_eq(
        managed_file.object_store(),
        external_file.object_store()
    ));
    observer.incremental_stats();
    assert_eq!(external_file.read().await.unwrap().as_ref(), b"old");
    assert!(observer.incremental_stats().read_iops > 0);
    assert!(provider.tracker.incremental_stats().read_iops > 0);
    let next_payload: &[u8] = if prefetch { b"new-size" } else { b"new" };
    provider
        .origin
        .put(&payload_path, next_payload.into())
        .await
        .unwrap();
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
    let external_store = external_file.object_store();
    let managed_store = managed_file.object_store();
    for batch in 0..4 {
        let payload: &[u8] = if batch % 2 == 0 { b"new" } else { b"now" };
        provider
            .origin
            .put(&payload_path, payload.into())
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
            assert!(Arc::ptr_eq(file.object_store(), external_store));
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
        assert!(Arc::ptr_eq(managed_file.object_store(), managed_store));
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
    assert!(cache.external_wraps.load(Ordering::Relaxed) > 0);
    assert_eq!(provider.params.lock().unwrap().len(), expected_bindings);
    for params in provider.params.lock().unwrap().iter() {
        assert_eq!(params.storage_options().unwrap(), &options);
        assert_eq!(params.block_size, Some(4096));
    }
}

#[tokio::test]
async fn test_same_remote_store_bases_reuse_primary_store_and_reject_cross_store() {
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert("probe", provider.clone());
    let session = Arc::new(Session::new(0, 1024 * 1024, registry));

    let primary_uri = "probe://bucket-a/db/table.lance";
    let same_bucket_base = "probe://bucket-a/other-db/assets";
    let other_bucket_base = "probe://bucket-b/other-db/assets";
    let batch = arrow_array::record_batch!(("id", Int32, [1, 2])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        primary_uri,
        Some(WriteParams {
            session: Some(session.clone()),
            store_params: Some(ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    lance_io::object_store::StorageOptionsAccessor::with_static_options(
                        HashMap::from([("primary_cred".to_owned(), "secret-a".to_owned())]),
                    ),
                )),
                ..Default::default()
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Register a base in the exact same remote store/authority (bucket-a).
    let with_same_bucket = Arc::new(dataset)
        .add_bases(
            vec![lance_table::format::BasePath::new(
                1,
                same_bucket_base.to_owned(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();
    provider.params.lock().unwrap().clear();
    let reopened = DatasetBuilder::from_uri(primary_uri)
        .with_session(session.clone())
        .with_storage_option("primary_cred", "secret-a")
        .load()
        .await
        .unwrap();
    let base_store = reopened.object_store(Some(1)).await.unwrap();
    assert!(Arc::ptr_eq(&reopened.table_state.object_store, &base_store));
    assert!(provider.params.lock().unwrap().is_empty());

    // Explicit base_store_params for a same-authority base outside the table root
    // still takes precedence over same-store reuse.
    let overridden = DatasetBuilder::from_uri(primary_uri)
        .with_session(session.clone())
        .with_storage_option("primary_cred", "secret-a")
        .with_base_store_params(
            same_bucket_base,
            ObjectStoreParams {
                block_size: Some(16384),
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    let overridden_store = overridden.object_store(Some(1)).await.unwrap();
    assert!(!Arc::ptr_eq(
        &overridden.table_state.object_store,
        &overridden_store
    ));
    assert_eq!(overridden_store.block_size(), 16384);

    // Register a base in a different remote bucket (bucket-b): rejected by default
    // and never receives primary credentials.
    Arc::new(with_same_bucket)
        .add_bases(
            vec![lance_table::format::BasePath::new(
                2,
                other_bucket_base.to_owned(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();
    provider.params.lock().unwrap().clear();
    let error = DatasetBuilder::from_uri(primary_uri)
        .with_session(session.clone())
        .with_storage_option("primary_cred", "secret-a")
        .load()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("base_store_params"), "{error}");
    assert!(provider.params.lock().unwrap().is_empty());

    // Granting only bucket-b succeeds without leaking bucket-a's credentials.
    let granted = DatasetBuilder::from_uri(primary_uri)
        .with_session(session)
        .with_storage_option("primary_cred", "secret-a")
        .with_base_store_params(other_bucket_base, Default::default())
        .load()
        .await
        .unwrap();
    provider.params.lock().unwrap().clear();
    let other_store = granted.object_store(Some(2)).await.unwrap();
    assert!(!Arc::ptr_eq(
        &granted.table_state.object_store,
        &other_store
    ));
    let observed = provider.params.lock().unwrap();
    assert_eq!(observed.len(), 1);
    assert!(observed[0].storage_options().is_none());
}

#[tokio::test]
async fn test_explicitly_scoped_remote_store_enforces_prefix_boundary() {
    let registry = Arc::new(ObjectStoreRegistry::default());
    let session = Arc::new(Session::new(0, 1024 * 1024, registry.clone()));
    let bucket = "shared-memory://explicit-remote-scope";
    let table_uri = format!("{bucket}/tenant-a/table.lance");
    let same_tenant_base = format!("{bucket}/tenant-a/source.lance");
    let other_tenant_base = format!("{bucket}/tenant-b/secret.lance");

    let batch = arrow_array::record_batch!(("id", Int32, [1])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &table_uri,
        Some(WriteParams {
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let v2 = Arc::new(dataset)
        .add_bases(
            vec![lance_table::format::BasePath::new(
                1,
                same_tenant_base.clone(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();
    let v3 = Arc::new(v2.clone())
        .add_bases(
            vec![lance_table::format::BasePath::new(
                2,
                other_tenant_base.clone(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();

    // Open with a caller-supplied ObjectStore explicitly scoped to `tenant-a`.
    let (raw_store, _) =
        ObjectStore::from_uri_and_params(registry, &table_uri, &ObjectStoreParams::default())
            .await
            .unwrap();
    let tenant_store = raw_store.scoped_to(&Path::from("tenant-a")).unwrap();
    let commit_handler = lance_table::io::commit::commit_handler_from_url_and_store(
        &table_uri,
        &None,
        &tenant_store,
    )
    .await
    .unwrap();

    // Version 2 references `tenant-a/source.lance`: allowed under `tenant-a` scope.
    let ok = lance_table_runtime::TableBuilder::load_by_uri(
        session.table_session.clone(),
        None,
        None,
        table_uri.clone(),
        Some(v2.version_id()),
        tenant_store.clone(),
        Path::from("tenant-a/table.lance"),
        commit_handler.clone(),
        None,
        None,
    )
    .await
    .unwrap();
    let same_tenant_store = ok.object_store(Some(1)).await.unwrap();
    assert!(Arc::ptr_eq(&tenant_store, &same_tenant_store));

    // Version 3 references `tenant-b/secret.lance`: rejected because it is outside `tenant-a`.
    let err = lance_table_runtime::TableBuilder::load_by_uri(
        session.table_session.clone(),
        None,
        None,
        table_uri,
        Some(v3.version_id()),
        tenant_store,
        Path::from("tenant-a/table.lance"),
        commit_handler,
        None,
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("base_store_params"), "{err}");
}

#[tokio::test]
async fn test_unregistered_external_blob_still_denied_in_same_remote_store() {
    let registry = Arc::new(ObjectStoreRegistry::default());
    let session = Arc::new(Session::new(0, 1024 * 1024, registry.clone()));
    let bucket = "shared-memory://same-store-unreg-blob";
    let table_uri = format!("{bucket}/table.lance");
    let blob_uri = format!("{bucket}/other/sample.bin");

    let (store, path) =
        ObjectStore::from_uri_and_params(registry, &blob_uri, &ObjectStoreParams::default())
            .await
            .unwrap();
    store.put(&path, b"payload").await.unwrap();

    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_uri(&blob_uri).unwrap();
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &table_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            allow_external_blob_outside_bases: true,
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let dataset = Arc::new(
        DatasetBuilder::from_uri(&table_uri)
            .with_session(session.clone())
            .load()
            .await
            .unwrap(),
    );
    let error = dataset
        .take_blobs_by_indices(&[0], "blob")
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("base_id=0"), "{error}");

    let opted_in = Arc::new(
        DatasetBuilder::from_uri(&table_uri)
            .with_session(session)
            .with_allow_external_blob_outside_bases(true)
            .load()
            .await
            .unwrap(),
    );
    let blobs = opted_in.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"payload"
    );
}

#[cfg(feature = "huggingface")]
#[tokio::test]
async fn test_hf_same_repo_revision_allowed_and_cross_repo_or_revision_denied() {
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert("hf", provider.clone());
    let session = Arc::new(Session::new(0, 1024 * 1024, registry));

    let table_uri = "hf://datasets/example/media@rev1/table.lance";
    let same_repo_base = "hf://datasets/example/media@rev1/assets/video";
    let other_rev_base = "hf://datasets/example/media@rev2/assets/video";
    let other_repo_base = "hf://datasets/example/other@rev1/assets/video";

    let batch = arrow_array::record_batch!(("id", Int32, [1])).unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        table_uri,
        Some(WriteParams {
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Same HF repo + same revision: allowed via primary store without base_store_params.
    let v2 = Arc::new(dataset)
        .add_bases(
            vec![lance_table::format::BasePath::new(
                1,
                same_repo_base.to_owned(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();
    let opened = DatasetBuilder::from_uri(table_uri)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    assert!(Arc::ptr_eq(
        &opened.table_state.object_store,
        &opened.object_store(Some(1)).await.unwrap(),
    ));

    // Different revision or different repo: rejected without explicit base_store_params.
    for (id, denied_base) in [(2, other_rev_base), (3, other_repo_base)] {
        let with_denied = Arc::new(v2.clone())
            .add_bases(
                vec![lance_table::format::BasePath::new(
                    id,
                    denied_base.to_owned(),
                    None,
                    false,
                )],
                None,
            )
            .await
            .unwrap();
        let error = DatasetBuilder::from_uri(table_uri)
            .with_session(session.clone())
            .with_version(with_denied.version_id())
            .load()
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("base_store_params"), "{error}");
    }
}
