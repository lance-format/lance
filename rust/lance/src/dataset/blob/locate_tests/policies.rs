// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::blob::{BlobArrayBuilder, blob_field};
use crate::dataset::blob::test_util::create_multi_base_blob_v2_fixture;
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::{CommitBuilder, DatasetBuilder, ReadParams, WriteParams};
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
use lance_namespace::LanceNamespace;
use lance_namespace::models::{DescribeTableRequest, DescribeTableResponse};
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
#[cfg(feature = "huggingface")]
use {
    lance_io::object_store::StorageOptionsAccessor,
    lance_table::{format::BasePath, io::commit::ConditionalPutCommitHandler},
};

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
        Ok(ObjectStore::new(
            self.tracker.wrap("", self.origin.clone()),
            Url::parse("memory://").unwrap(),
            params.block_size,
            None,
            false,
            true,
            4,
            0,
            params.storage_options(),
        ))
    }

    fn extract_path(&self, uri: &Url) -> Result<Path> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Path::from_url_path(uri.path())
            .map_err(|error| Error::invalid_input(format!("Invalid source path: {error}")))
    }

    fn calculate_object_store_prefix(
        &self,
        _uri: &Url,
        options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(options
            .and_then(|options| options.get("account"))
            .cloned()
            .unwrap_or_else(|| "probe".to_string()))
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
async fn test_unregistered_external_blob_policy(#[case] size: u64, #[case] prefetch: bool) {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(ObjectStoreRegistry::default());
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
        storage_options_accessor: Some(Arc::new(
            lance_io::object_store::StorageOptionsAccessor::with_static_options(HashMap::from([(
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
    assert_eq!(cache.external_wraps.load(Ordering::Relaxed) > 0, is_wrapped);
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
    let base_params = ObjectStoreParams {
        object_store_wrapper: is_wrapped
            .then(|| Arc::new(IOTracker::default()) as Arc<dyn WrappingObjectStore>),
        ..Default::default()
    };
    let dataset = DatasetBuilder::from_uri(fixture.dataset.uri())
        .with_base_store_params("memory://", base_params)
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
    let base_params = ObjectStoreParams {
        object_store_wrapper: Some(wrapper),
        block_size: Some(4096),
        storage_options_accessor: Some(Arc::new(
            lance_io::object_store::StorageOptionsAccessor::with_static_options(options.clone()),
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
async fn test_remote_dataset_rejects_local_base_and_external_blob_unconditionally() {
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(ObjectStoreRegistry::default());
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
        .with_base_store_params(&local_dir_uri, ObjectStoreParams::default())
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
        .with_base_store_params(&local_dir_uri, ObjectStoreParams::default())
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
    let registry = Arc::new(ObjectStoreRegistry::default());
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
        let base_store = reopened_chained.object_store(Some(base_id)).await.unwrap();
        assert!(Arc::ptr_eq(
            &base_store,
            &reopened_chained.table_state.object_store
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
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert("probe", provider.clone());
    let session = Arc::new(Session::new(0, 0, registry));

    let batch = arrow_array::record_batch!(("id", Int32, [1, 2])).unwrap();
    let primary_options = HashMap::from([("secret_key".to_string(), "primary-secret".to_string())]);
    let primary_params = ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(
            lance_io::object_store::StorageOptionsAccessor::with_static_options(primary_options),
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
    let base_params = ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(
            lance_io::object_store::StorageOptionsAccessor::with_static_options(
                base_options.clone(),
            ),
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
    let _ = granted.object_store(Some(1)).await.unwrap();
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
    let _ = legacy.object_store(Some(1)).await.unwrap();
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

#[rstest]
#[tokio::test]
async fn test_raw_clone_rejects_ungranted_source_base_before_publication(
    #[values(false, true)] explicit_store: bool,
) {
    let registry = Arc::new(ObjectStoreRegistry::default());
    let foreign = Arc::new(BlobProvider::default());
    registry.insert("probe", Arc::new(BlobProvider::default()));
    registry.insert("probe-external", foreign.clone());
    let session = Arc::new(Session::new(0, 0, registry));
    let batch = arrow_array::record_batch!(("id", Int32, [1])).unwrap();
    let source = Arc::new(
        Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "probe://container/table",
            Some(WriteParams {
                session: Some(session.clone()),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let source_with_base = source
        .add_bases(
            vec![lance_table::format::BasePath::new(
                1,
                "probe-external://other/base".to_string(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();
    let source_version = source_with_base.version_id();
    let calls = foreign.calls.load(Ordering::Relaxed);

    let directory = TempStdDir::default();
    let target = directory.join("clone");
    let mut builder = CommitBuilder::new(target.to_str().unwrap()).with_session(session);
    if explicit_store {
        builder = builder.with_source_store(source.table_state.object_store.clone());
    }
    let error = builder
        .execute(Transaction::new(
            source_version,
            Operation::Clone {
                is_shallow: true,
                ref_name: None,
                ref_version: source_version,
                ref_path: source.uri().to_owned(),
                branch_name: None,
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("outside the dataset's storage authority"),
        "{error}"
    );
    assert_eq!(foreign.calls.load(Ordering::Relaxed), calls);
    assert!(!target.join("_versions").exists());
    assert!(!target.join("_transactions").exists());
}

#[rstest]
#[case::missing_destination_grant(false)]
#[case::explicit_source_and_destination_grant(true)]
#[tokio::test]
async fn test_raw_shallow_clone_validates_destination_bases(#[case] grant_source: bool) {
    let source_uri = format!(
        "shared-memory://clone-source-{}/table",
        uuid::Uuid::new_v4()
    );
    let target_uri = format!(
        "shared-memory://clone-target-{}/table",
        uuid::Uuid::new_v4()
    );
    let batch = arrow_array::record_batch!(("id", Int32, [17])).unwrap();
    let source = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &source_uri,
        None,
    )
    .await
    .unwrap();
    let version = source.version_id();
    let mut builder = CommitBuilder::new(target_uri.as_str());
    if grant_source {
        builder = builder
            .with_source_store(source.table_state.object_store.clone())
            .with_base_store_params(Some(HashMap::from([(
                source_uri.clone(),
                ObjectStoreParams::default(),
            )])));
    }
    let result = builder
        .execute(Transaction::new(
            version,
            Operation::Clone {
                is_shallow: true,
                ref_name: None,
                ref_version: version,
                ref_path: source_uri.clone(),
                branch_name: None,
            },
            None,
        ))
        .await;
    if grant_source {
        let clone = result.unwrap();
        assert_eq!(clone.scan().try_into_batch().await.unwrap(), batch);
        let reopened = DatasetBuilder::from_uri(target_uri.as_str())
            .with_base_store_params(source_uri, ObjectStoreParams::default())
            .load()
            .await
            .unwrap();
        assert_eq!(reopened.scan().try_into_batch().await.unwrap(), batch);
    } else {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("outside the dataset's storage authority"),
            "{error}"
        );
        let (store, base) = ObjectStore::from_uri(&target_uri).await.unwrap();
        for directory in ["_versions", "_transactions"] {
            assert!(
                store
                    .read_dir(base.clone().join(directory))
                    .await
                    .unwrap()
                    .is_empty()
            );
        }
    }
}

#[tokio::test]
async fn test_raw_clone_with_default_ref_requires_main() {
    let directory = TempStdDir::default();
    let batch = arrow_array::record_batch!(("id", Int32, [1])).unwrap();
    let mut source = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        directory.join("source").to_str().unwrap(),
        None,
    )
    .await
    .unwrap();
    let branch = source
        .create_branch("branch", source.version_id(), None)
        .await
        .unwrap();
    let version = branch.version_id();
    let target = directory.join("clone");
    let error = CommitBuilder::new(target.to_str().unwrap())
        .execute(Transaction::new(
            version,
            Operation::Clone {
                is_shallow: true,
                ref_name: None,
                ref_version: version,
                ref_path: branch.uri().to_string(),
                branch_name: None,
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("requested branch and version"),
        "{error}"
    );
    assert!(!target.join("_versions").exists());
}

#[cfg(feature = "huggingface")]
#[rstest]
#[case::hf_revision("hf_revision", None, None, true)]
#[case::revision("revision", None, None, true)]
#[case::different_uri_revision("hf_revision", Some("other"), None, false)]
#[case::different_scoped_revision("hf_revision", None, Some("other"), false)]
#[tokio::test]
async fn test_loaded_hf_base_inherits_primary_revision(
    #[case] revision_key: &str,
    #[case] uri_revision: Option<&str>,
    #[case] scoped_revision: Option<&str>,
    #[case] inherited: bool,
) {
    // Keep real Hugging Face URI and option resolution with an in-memory backend.
    let backing = Arc::new(InMemory::new());
    let primary_uri = "hf://datasets/fixture/repo/table";
    let base_uri = format!(
        "hf://datasets/fixture/repo{}/external",
        uri_revision.map_or_else(String::new, |revision| format!("@{revision}"))
    );
    let batch = arrow_array::record_batch!(("id", Int32, [1])).unwrap();
    let params_with_revision = |revision: &str, scoped: Option<&str>| {
        let mut options = HashMap::from([(revision_key.to_string(), revision.to_string())]);
        if let Some(scoped) = scoped {
            options.insert(format!("base_1.{revision_key}"), scoped.to_owned());
        }
        #[allow(deprecated)]
        ObjectStoreParams {
            object_store: Some((backing.clone(), Url::parse("memory:///table").unwrap())),
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            ..Default::default()
        }
    };
    let source = Arc::new(
        Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            primary_uri,
            Some(WriteParams {
                store_params: Some(params_with_revision("pinned", None)),
                commit_handler: Some(Arc::new(ConditionalPutCommitHandler)),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    source
        .add_bases(vec![BasePath::new(1, base_uri.clone(), None, false)], None)
        .await
        .unwrap();
    let path = Path::from("external/payload");
    backing
        .put(&path, bytes::Bytes::from_static(b"fixture").into())
        .await
        .unwrap();
    let builder = || {
        DatasetBuilder::from_uri(primary_uri)
            .with_store_params(params_with_revision("pinned", scoped_revision))
            .with_commit_handler(Arc::new(ConditionalPutCommitHandler))
    };
    let opened = if inherited {
        builder().load().await.unwrap()
    } else {
        let error = builder().load().await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let reason = if scoped_revision.is_some() {
            "change its storage authority"
        } else {
            "outside the dataset's storage authority"
        };
        assert!(error.to_string().contains(reason), "{error}");
        builder()
            .with_base_store_params(&base_uri, params_with_revision("other", None))
            .load()
            .await
            .unwrap()
    };
    let store = opened.object_store(Some(1)).await.unwrap();
    let expected_revision = if inherited { "pinned" } else { "other" };
    assert!(
        store
            .store_prefix
            .ends_with(&format!("@{expected_revision}")),
        "{}",
        store.store_prefix
    );
    assert_eq!(
        store.read_one_all(&path).await.unwrap().as_ref(),
        b"fixture"
    );
}

#[derive(Debug)]
struct BaseOptionsNamespace {
    uri: String,
    options: HashMap<String, String>,
}

#[async_trait]
impl LanceNamespace for BaseOptionsNamespace {
    fn namespace_id(&self) -> String {
        "fixture-base-options".to_string()
    }

    async fn describe_table(
        &self,
        request: DescribeTableRequest,
    ) -> lance_namespace::Result<DescribeTableResponse> {
        assert_eq!(request.vend_credentials, Some(true));
        Ok(DescribeTableResponse {
            location: Some(self.uri.clone()),
            storage_options: Some(self.options.clone()),
            ..Default::default()
        })
    }
}

#[rstest]
#[case::same_storage_authority("primary")]
#[case::changed_storage_authority("other")]
#[tokio::test]
async fn test_namespace_base_options_cannot_change_authority_without_a_grant(
    #[case] account: &str,
) {
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert("probe", provider.clone());
    let session = Arc::new(Session::new(0, 0, registry));
    let batch = arrow_array::record_batch!(("id", Int32, [1])).unwrap();
    let uri = "probe://container/table";
    let base_uri = "probe://container/external";
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri,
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
                base_uri.to_owned(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();

    let namespace = Arc::new(BaseOptionsNamespace {
        uri: uri.to_owned(),
        options: HashMap::from([
            ("account".into(), "primary".into()),
            ("credential".into(), "fixture-primary".into()),
            ("base_1.account".into(), account.into()),
            ("base_1.credential".into(), "fixture-base".into()),
        ]),
    });
    let builder = DatasetBuilder::from_namespace(namespace.clone(), vec!["table".to_owned()])
        .await
        .unwrap()
        .with_session(session.clone());
    if account == "primary" {
        let opened = builder.load().await.unwrap();
        opened.object_store(Some(1)).await.unwrap();
    } else {
        let error = builder
            .with_allow_external_blob_outside_bases(true)
            .load()
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("change its storage authority"),
            "{error}"
        );
        assert!(error.to_string().contains("base_store_params"), "{error}");
        let independent = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(
                lance_io::object_store::StorageOptionsAccessor::with_static_options(HashMap::from(
                    [
                        ("account".into(), account.into()),
                        ("credential".into(), "fixture-base".into()),
                    ],
                )),
            )),
            ..Default::default()
        };
        let opened = DatasetBuilder::from_namespace(namespace, vec!["table".to_owned()])
            .await
            .unwrap()
            .with_session(session)
            .with_base_store_params(base_uri, independent)
            .load()
            .await
            .unwrap();
        opened.object_store(Some(1)).await.unwrap();
    }
    let recorded = provider.params.lock().unwrap();
    let base_calls: Vec<_> = recorded
        .iter()
        .filter_map(|params| params.storage_options())
        .filter(|options| {
            options
                .get("credential")
                .is_some_and(|credential| credential == "fixture-base")
        })
        .collect();
    assert_eq!(
        base_calls,
        [&HashMap::from([
            ("account".to_owned(), account.to_owned()),
            ("credential".to_owned(), "fixture-base".to_owned()),
        ])]
    );
}

#[rstest]
#[case::longest_prefix(false, "specific")]
#[case::exact_uri(true, "exact")]
#[tokio::test]
async fn test_explicit_base_store_params_override_same_store(
    #[case] exact_grant: bool,
    #[case] expected_account: &str,
) {
    let provider = Arc::new(BlobProvider::default());
    let registry = Arc::new(ObjectStoreRegistry::default());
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
    let base_uri = "probe://container/dir/sub/base";
    dataset
        .add_bases(
            vec![lance_table::format::BasePath::new(
                1,
                base_uri.to_string(),
                None,
                false,
            )],
            None,
        )
        .await
        .unwrap();

    let params_for_account = |account: &str| ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(
            lance_io::object_store::StorageOptionsAccessor::with_static_options(HashMap::from([(
                "account".to_string(),
                account.to_string(),
            )])),
        )),
        ..Default::default()
    };
    provider.params.lock().unwrap().clear();
    let mut builder = DatasetBuilder::from_uri(dataset.uri())
        .with_session(session)
        .with_base_store_params("probe://container/dir", params_for_account("broad"))
        .with_base_store_params("probe://container/dir/sub", params_for_account("specific"));
    if exact_grant {
        builder = builder
            .with_base_store_params(format!("{base_uri}/"), params_for_account("same-prefix"))
            .with_base_store_params(base_uri, params_for_account("exact"));
    }
    let opened = builder.load().await.unwrap();
    let base_store = opened.object_store(Some(1)).await.unwrap();
    assert!(!Arc::ptr_eq(&base_store, &opened.table_state.object_store));
    let recorded = provider.params.lock().unwrap();
    assert!(
        recorded.iter().any(|params| {
            params
                .storage_options()
                .and_then(|options| options.get("account"))
                .is_some_and(|account| account == expected_account)
        }),
        "{recorded:?}"
    );
}
