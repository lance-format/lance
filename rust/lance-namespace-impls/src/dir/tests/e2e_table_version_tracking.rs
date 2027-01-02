// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

use arrow::array::{ArrayRef, FixedSizeListArray, Int32Array, record_batch};
use arrow::datatypes::Float32Type;
use arrow::record_batch::RecordBatch;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::cleanup::CleanupPolicyBuilder;
use lance::dataset::expire::{
    ExpireVersionsPolicyBuilder, expire_versions, explain_expire_versions,
};
use lance::io::commit::namespace_manifest::LanceNamespaceExternalManifestStore;
use lance_index::scalar::ScalarIndexParams;
use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;
use lance_io::storage::Storage;
use lance_io::storage::{BackendWrapper, ObjectMeta, Path, StorageBackend};
use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy, TestBackendWrapper};
use lance_namespace::models::{
    AnalyzeTableQueryPlanRequest, ExplainTableQueryPlanRequest, FtsQuery as NamespaceFtsQuery,
    ListTableTagsResponse, MatchQuery, QueryTableRequestFullTextQuery, QueryTableRequestVector,
    StringFtsQuery, StructuredFtsQuery,
};
use lance_table::io::commit::CommitHandler;
use lance_table::io::commit::external_manifest::{
    ExternalManifestCommitHandler, ExternalManifestStore,
};
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Tracking wrapper around a namespace that counts method invocations.
struct TrackingNamespace {
    inner: DirectoryNamespace,
    storage_derived_versions: bool,
    create_table_version_count: AtomicUsize,
    describe_table_version_count: AtomicUsize,
    list_table_versions_count: AtomicUsize,
    /// While set, `create_table_version` fails without reaching `inner`.
    fail_create_table_version: AtomicBool,
    deny_list_table_versions: AtomicBool,
    prune_v2: AtomicBool,
    /// Optional sequence of catalog responses, independent of storage tags.
    tag_responses: Mutex<Option<VecDeque<Result<ListTableTagsResponse>>>>,
    registered_record: Mutex<Option<(DescribeTableVersionRequest, DescribeTableVersionResponse)>>,
}

impl TrackingNamespace {
    fn new(inner: DirectoryNamespace) -> Self {
        Self {
            inner,
            storage_derived_versions: false,
            create_table_version_count: AtomicUsize::new(0),
            describe_table_version_count: AtomicUsize::new(0),
            list_table_versions_count: AtomicUsize::new(0),
            fail_create_table_version: AtomicBool::new(false),
            deny_list_table_versions: AtomicBool::new(false),
            prune_v2: AtomicBool::new(false),
            tag_responses: Mutex::new(None),
            registered_record: Mutex::new(None),
        }
    }

    fn create_table_version_calls(&self) -> usize {
        self.create_table_version_count.load(Ordering::SeqCst)
    }

    fn describe_table_version_calls(&self) -> usize {
        self.describe_table_version_count.load(Ordering::SeqCst)
    }

    fn list_table_versions_calls(&self) -> usize {
        self.list_table_versions_count.load(Ordering::SeqCst)
    }
}

impl std::fmt::Debug for TrackingNamespace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrackingNamespace")
            .field(
                "create_table_version_calls",
                &self.create_table_version_calls(),
            )
            .finish()
    }
}

#[async_trait]
impl LanceNamespace for TrackingNamespace {
    fn versions_derived_from_storage(&self) -> bool {
        self.storage_derived_versions
    }

    async fn create_namespace(
        &self,
        request: CreateNamespaceRequest,
    ) -> Result<CreateNamespaceResponse> {
        self.inner.create_namespace(request).await
    }

    async fn describe_namespace(
        &self,
        request: DescribeNamespaceRequest,
    ) -> Result<DescribeNamespaceResponse> {
        self.inner.describe_namespace(request).await
    }

    async fn namespace_exists(&self, request: NamespaceExistsRequest) -> Result<()> {
        self.inner.namespace_exists(request).await
    }

    async fn list_namespaces(
        &self,
        request: ListNamespacesRequest,
    ) -> Result<ListNamespacesResponse> {
        self.inner.list_namespaces(request).await
    }

    async fn drop_namespace(&self, request: DropNamespaceRequest) -> Result<DropNamespaceResponse> {
        self.inner.drop_namespace(request).await
    }

    async fn list_tables(&self, request: ListTablesRequest) -> Result<ListTablesResponse> {
        self.inner.list_tables(request).await
    }

    async fn describe_table(&self, request: DescribeTableRequest) -> Result<DescribeTableResponse> {
        self.inner.describe_table(request).await
    }

    async fn table_exists(&self, request: TableExistsRequest) -> Result<()> {
        self.inner.table_exists(request).await
    }

    async fn drop_table(&self, request: DropTableRequest) -> Result<DropTableResponse> {
        self.inner.drop_table(request).await
    }

    async fn create_table(
        &self,
        request: CreateTableRequest,
        request_data: Bytes,
    ) -> Result<CreateTableResponse> {
        self.inner.create_table(request, request_data).await
    }

    async fn declare_table(&self, request: DeclareTableRequest) -> Result<DeclareTableResponse> {
        self.inner.declare_table(request).await
    }

    async fn list_table_versions(
        &self,
        request: ListTableVersionsRequest,
    ) -> Result<ListTableVersionsResponse> {
        self.list_table_versions_count
            .fetch_add(1, Ordering::SeqCst);
        if self.deny_list_table_versions.load(Ordering::SeqCst) {
            return Err(NamespaceError::PermissionDenied {
                message: "version listing denied".into(),
            }
            .into());
        }
        let mut page = self.inner.list_table_versions(request.clone()).await?;
        if self.prune_v2.load(Ordering::SeqCst) {
            page.versions.retain(|v| v.version != 2);
        }
        if let Some((target, record)) = self.registered_record.lock().unwrap().as_ref()
            && request.id == target.id
            && request.branch == target.branch
            && let Some(entry) = page
                .versions
                .iter_mut()
                .find(|v| Some(v.version) == target.version)
        {
            *entry = *record.version.clone();
        }
        Ok(page)
    }

    async fn create_table_version(
        &self,
        request: CreateTableVersionRequest,
    ) -> Result<CreateTableVersionResponse> {
        self.create_table_version_count
            .fetch_add(1, Ordering::SeqCst);
        if self.fail_create_table_version.load(Ordering::SeqCst) {
            return Err(NamespaceError::Internal {
                message: "injected create_table_version failure".to_string(),
            }
            .into());
        }
        self.inner.create_table_version(request).await
    }

    async fn describe_table_version(
        &self,
        request: DescribeTableVersionRequest,
    ) -> Result<DescribeTableVersionResponse> {
        self.describe_table_version_count
            .fetch_add(1, Ordering::SeqCst);
        if let Some((target, record)) = self.registered_record.lock().unwrap().as_ref()
            && request.id == target.id
            && request.branch == target.branch
            && request.version == target.version
        {
            return Ok(record.clone());
        }
        self.inner.describe_table_version(request).await
    }

    async fn batch_delete_table_versions(
        &self,
        request: BatchDeleteTableVersionsRequest,
    ) -> Result<BatchDeleteTableVersionsResponse> {
        self.inner.batch_delete_table_versions(request).await
    }

    fn namespace_id(&self) -> String {
        self.inner.namespace_id()
    }

    async fn list_table_tags(
        &self,
        request: ListTableTagsRequest,
    ) -> Result<ListTableTagsResponse> {
        if let Some(responses) = self.tag_responses.lock().unwrap().as_mut() {
            return responses.pop_front().expect("unexpected extra tag listing");
        }
        self.inner.list_table_tags(request).await
    }
}

#[tokio::test]
async fn test_describe_table_returns_managed_versioning() {
    use lance_namespace::models::{CreateNamespaceRequest, DescribeTableRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    // Create namespace with table_version_tracking_enabled and manifest_enabled
    let ns = DirectoryNamespaceBuilder::new(temp_path)
        .table_version_tracking_enabled(true)
        .manifest_enabled(true)
        .build()
        .await
        .unwrap();

    // Create parent namespace
    let mut create_ns_req = CreateNamespaceRequest::new();
    create_ns_req.id = Some(vec!["workspace".to_string()]);
    ns.create_namespace(create_ns_req).await.unwrap();

    // Create a table with multi-level ID (namespace + table)
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["workspace".to_string(), "test_table".to_string()]);
    ns.create_table(create_req, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Describe table should return managed_versioning=true
    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["workspace".to_string(), "test_table".to_string()]);
    let describe_resp = ns.describe_table(describe_req).await.unwrap();

    // managed_versioning should be true
    assert_eq!(
        describe_resp.managed_versioning,
        Some(true),
        "managed_versioning should be true when table_version_tracking_enabled=true"
    );
}

#[tokio::test]
async fn test_external_manifest_store_invokes_namespace_apis() {
    use arrow::array::{Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
    use arrow::record_batch::RecordBatch;
    use futures::TryStreamExt;
    use lance::Dataset;
    use lance::dataset::builder::DatasetBuilder;
    use lance::dataset::transaction::Operation;
    use lance::dataset::{DatasetRuntimeConfig, WriteMode, WriteParams};
    use lance_namespace::models::CreateNamespaceRequest;
    use lance_table::io::commit::RenameCommitHandler;
    use std::collections::BTreeSet;

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    // Create namespace with table_version_tracking_enabled and manifest_enabled
    let inner_ns = DirectoryNamespaceBuilder::new(temp_path)
        .table_version_tracking_enabled(true)
        .manifest_enabled(true)
        .build()
        .await
        .unwrap();

    let tracking_ns = Arc::new(TrackingNamespace::new(inner_ns));
    let ns: Arc<dyn LanceNamespace> = tracking_ns.clone();

    // Create parent namespace
    let mut create_ns_req = CreateNamespaceRequest::new();
    create_ns_req.id = Some(vec!["workspace".to_string()]);
    ns.create_namespace(create_ns_req).await.unwrap();

    // Create a table with multi-level ID (namespace + table)
    let table_id = vec!["workspace".to_string(), "test_table".to_string()];

    // Create some initial data
    let arrow_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
        ],
    )
    .unwrap();

    // Create a table using write_into_namespace
    let batches = RecordBatchIterator::new(vec![Ok(batch.clone())], arrow_schema.clone());
    let write_params = WriteParams {
        mode: WriteMode::Create,
        ..Default::default()
    };
    let mut dataset =
        Dataset::write_into_namespace(batches, ns.clone(), table_id.clone(), Some(write_params))
            .await
            .unwrap();
    assert_eq!(dataset.version().version, 1);

    // Verify create_table_version was called once during initial write_into_namespace
    assert_eq!(
        tracking_ns.create_table_version_calls(),
        1,
        "create_table_version should have been called once during initial write_into_namespace"
    );

    // A storage-only handler would publish v2 without registering it in the catalog.
    let store = dataset.storage(None).await.unwrap();
    let root = dataset.branch_location().path;
    let files = || {
        store
            .list(Some(&root))
            .map_ok(|file| file.location)
            .try_collect::<BTreeSet<_>>()
    };
    let before = files().await.unwrap();
    let storage: Option<Arc<dyn CommitHandler>> = Some(Arc::new(RenameCommitHandler));
    let direct = Dataset::commit(
        Arc::new(dataset.clone()),
        Operation::Append { fragments: vec![] },
        Some(1),
        None,
        storage.clone(),
        dataset.session(),
        true,
    )
    .await;
    let insert = dataset
        .append(
            RecordBatchIterator::new([Ok(batch)], arrow_schema.clone()),
            Some(WriteParams {
                commit_handler: storage.clone(),
                ..Default::default()
            }),
        )
        .await;
    let reconfigure = |commit_handler| {
        dataset.reconfigure(DatasetRuntimeConfig {
            commit_handler,
            ..Default::default()
        })
    };
    let managed = |id| -> Option<Arc<dyn CommitHandler>> {
        Some(Arc::new(ExternalManifestCommitHandler {
            external_manifest_store: Arc::new(LanceNamespaceExternalManifestStore::new(
                ns.clone(),
                id,
                root.clone(),
            )),
        }))
    };
    for error in [
        DatasetBuilder::from_namespace(ns.clone(), table_id.clone())
            .await
            .unwrap()
            .with_commit_handler(Arc::new(RenameCommitHandler))
            .load()
            .await
            .unwrap_err(),
        direct.unwrap_err(),
        insert.unwrap_err(),
        reconfigure(storage).await.unwrap_err(),
        reconfigure(managed(vec!["other".into()]))
            .await
            .unwrap_err(),
    ] {
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("commit_handler"), "{error}");
    }
    assert_eq!(files().await.unwrap(), before);
    assert_eq!(tracking_ns.create_table_version_calls(), 1);
    dataset = reconfigure(managed(table_id.clone())).await.unwrap();

    // Append data - this should call create_table_version again
    let append_batch = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![4, 5, 6])),
            Arc::new(StringArray::from(vec!["d", "e", "f"])),
        ],
    )
    .unwrap();
    let append_batches = RecordBatchIterator::new(vec![Ok(append_batch)], arrow_schema);
    dataset.append(append_batches, None).await.unwrap();

    assert_eq!(
        tracking_ns.create_table_version_calls(),
        2,
        "create_table_version should have been called twice (once for create, once for append)"
    );

    // checkout_latest should call list_table_versions exactly once
    let initial_list_calls = tracking_ns.list_table_versions_calls();
    let latest_dataset = DatasetBuilder::from_namespace(ns.clone(), table_id.clone())
        .await
        .unwrap()
        .load()
        .await
        .unwrap();
    assert_eq!(latest_dataset.version().version, 2);
    assert_eq!(
        tracking_ns.list_table_versions_calls(),
        initial_list_calls + 1,
        "list_table_versions should have been called exactly once during checkout_latest"
    );

    // checkout to specific version should call describe_table_version exactly once
    let initial_describe_calls = tracking_ns.describe_table_version_calls();
    let v1_dataset = DatasetBuilder::from_namespace(ns.clone(), table_id.clone())
        .await
        .unwrap()
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(v1_dataset.version().version, 1);
    assert_eq!(
        tracking_ns.describe_table_version_calls(),
        initial_describe_calls + 1,
        "describe_table_version should have been called exactly once during checkout to version 1"
    );
}

/// A namespace with an independently recorded location and optional byte size.
#[derive(Debug)]
struct RegisteredVersion {
    table_uri: String,
    record: TableVersion,
    listed_path: Option<String>,
}

#[async_trait]
impl LanceNamespace for RegisteredVersion {
    fn namespace_id(&self) -> String {
        "registered-version".to_string()
    }

    async fn create_table_version(
        &self,
        _: CreateTableVersionRequest,
    ) -> Result<CreateTableVersionResponse> {
        panic!("a registered snapshot must not be published over")
    }

    async fn describe_table(&self, _: DescribeTableRequest) -> Result<DescribeTableResponse> {
        Ok(DescribeTableResponse {
            location: Some(self.table_uri.clone()),
            managed_versioning: Some(true),
            ..Default::default()
        })
    }

    async fn describe_table_version(
        &self,
        request: DescribeTableVersionRequest,
    ) -> Result<DescribeTableVersionResponse> {
        assert_eq!(request.version, Some(self.record.version));
        Ok(DescribeTableVersionResponse::new(self.record.clone()))
    }

    async fn list_table_versions(
        &self,
        _: ListTableVersionsRequest,
    ) -> Result<ListTableVersionsResponse> {
        let mut record = self.record.clone();
        if let Some(path) = &self.listed_path {
            record.manifest_path.clone_from(path);
        }
        Ok(ListTableVersionsResponse::new(vec![record]))
    }
}

#[rstest]
#[case::pinned(Some(2))]
#[case::latest(None)]
#[tokio::test]
async fn test_managed_branch_requires_storage_ref(#[case] version: Option<u64>) {
    let temp = TempStdDir::default();
    let uri = temp.to_str().unwrap();
    let batch = |value| {
        let rows = record_batch!(("id", Int32, [value])).unwrap();
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema())
    };
    let mut main = Dataset::write(batch(1), uri, None).await.unwrap();
    let mut dev = main.create_branch("dev", 1, None).await.unwrap();
    dev.append(batch(7), None).await.unwrap();
    let location = &dev.manifest_location().path;
    let namespace = Arc::new(RegisteredVersion {
        table_uri: uri.to_string(),
        record: TableVersion::new(2, location.to_string()),
        listed_path: None,
    });
    let open = async || {
        DatasetBuilder::from_namespace(namespace.clone(), vec!["t".into()])
            .await
            .unwrap()
            .with_branch("dev", version)
            .load()
            .await
    };

    let expected = record_batch!(("id", Int32, [1, 7])).unwrap();
    let opened = open().await.unwrap();
    assert_eq!(opened.manifest_location().path, *location);
    assert_eq!(opened.manifest.branch.as_deref(), Some("dev"));
    assert_eq!(opened.version_id(), 2);
    assert_eq!(opened.get_fragments().len(), 2);
    assert_eq!(opened.scan().try_into_batch().await.unwrap(), expected);

    // Keep the same catalog record and manifest, hiding only the branch identity.
    let store = main.storage(None).await.unwrap();
    let root = main.branch_location().path;
    let reference = lance::dataset::refs::branch_contents_path(&root, "dev");
    let saved = root.join("saved-dev.json");
    store.rename(&reference, &saved).await.unwrap();
    assert!(store.exists(location).await.unwrap());
    let error = open().await.unwrap_err();
    assert!(
        matches!(error.find_root(), lance_core::Error::RefNotFound { .. }),
        "{error}"
    );
    assert!(
        error.to_string().contains("branch dev does not exist"),
        "{error}"
    );

    store.rename(&saved, &reference).await.unwrap();
    let restored = open().await.unwrap();
    assert_eq!(
        restored.branch_identifier().await.unwrap(),
        dev.branch_identifier().await.unwrap()
    );
    assert_eq!(restored.scan().try_into_batch().await.unwrap(), expected);
}

#[derive(Clone, Copy, Debug)]
enum RegisteredSize {
    Omitted,
    Matching,
    Mismatched,
    Negative,
}

#[rstest]
#[case::registered_path(ManifestNamingScheme::V2, ManifestNamingScheme::V2, false)]
#[case::v1_to_v2(ManifestNamingScheme::V1, ManifestNamingScheme::V2, false)]
#[case::v2_to_v1(ManifestNamingScheme::V2, ManifestNamingScheme::V1, false)]
#[case::finalized_after_list(ManifestNamingScheme::V2, ManifestNamingScheme::V2, true)]
#[tokio::test]
async fn test_registered_manifest_size(
    #[case] registered_scheme: ManifestNamingScheme,
    #[case] current_scheme: ManifestNamingScheme,
    #[case] listed_staging: bool,
    #[values(
        RegisteredSize::Omitted,
        RegisteredSize::Matching,
        RegisteredSize::Mismatched,
        RegisteredSize::Negative
    )]
    registered_size: RegisteredSize,
) {
    let temp_dir = TempStdDir::default();
    let uri = temp_dir.to_str().unwrap();
    let batch =
        RecordBatch::try_from_iter([("id", Arc::new(Int32Array::from(vec![7, 8])) as ArrayRef)])
            .unwrap();
    let schema = batch.schema();
    let data = RecordBatchIterator::new([Ok(batch)], schema);
    let params = WriteParams {
        enable_v2_manifest_paths: current_scheme == ManifestNamingScheme::V2,
        max_rows_per_file: 1,
        max_rows_per_group: 1,
        ..Default::default()
    };
    let written = Dataset::write(data, uri, Some(params)).await.unwrap();
    let size = written.manifest_location().size.unwrap() as i64;
    let path = registered_scheme.manifest_path(&written.branch_location().path, 1);
    let namespace = Arc::new(RegisteredVersion {
        table_uri: uri.to_string(),
        listed_path: listed_staging.then(|| format!("{path}-staged")),
        record: TableVersion {
            manifest_size: match registered_size {
                RegisteredSize::Omitted => None,
                RegisteredSize::Matching => Some(size),
                RegisteredSize::Mismatched => Some(size + 1),
                RegisteredSize::Negative => Some(-1),
            },
            ..TableVersion::new(1, path.to_string())
        },
    });

    for version in [Some(1), None] {
        let builder = DatasetBuilder::from_namespace(namespace.clone(), vec!["t".to_string()])
            .await
            .unwrap();
        let opened = match version {
            Some(version) => builder.with_version(version).load().await,
            None => builder.load().await,
        };
        match registered_size {
            RegisteredSize::Mismatched => {
                let err = opened.expect_err("the registered size contradicts the recovered object");
                assert!(
                    matches!(err.find_root(), lance_core::Error::CorruptFile { .. }),
                    "{err}"
                );
                assert!(
                    err.to_string().contains(&format!(
                        "external store expected {}, object store returned {size}",
                        size + 1
                    )),
                    "{err}"
                );
            }
            RegisteredSize::Negative => {
                let err = opened.expect_err("a finalized manifest cannot have a negative size");
                assert!(
                    matches!(err.find_root(), lance_core::Error::InvalidInput { .. }),
                    "{err}"
                );
                assert!(
                    err.to_string().contains("negative manifest size -1"),
                    "{err}"
                );
            }
            RegisteredSize::Matching | RegisteredSize::Omitted => {
                let opened = opened.unwrap();
                assert_eq!(
                    opened.manifest_location().path,
                    written.manifest_location().path
                );
                if registered_scheme != current_scheme && current_scheme == ManifestNamingScheme::V1
                {
                    assert_eq!(opened.manifest_location().size, None);
                }
                assert_eq!(opened.count_rows(None).await.unwrap(), 2);
            }
        }
    }
}

#[tokio::test]
async fn test_registered_manifest_missing_before_append() {
    use arrow::array::record_batch;

    let temp = TempStdDir::default();
    let uri = temp.to_str().unwrap();
    let batches = || {
        let rows = record_batch!(("id", Int32, [3, 6])).unwrap();
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema())
    };
    let params = WriteParams {
        max_rows_per_file: 1,
        max_rows_per_group: 1,
        ..Default::default()
    };
    let written = Dataset::write(batches(), uri, Some(params)).await.unwrap();
    let canonical = written.manifest_location();
    let registered = written.branch_location().path.join("catalog.manifest");
    let namespace = Arc::new(RegisteredVersion {
        table_uri: uri.to_string(),
        record: TableVersion {
            manifest_size: Some(canonical.size.unwrap() as i64),
            ..TableVersion::new(1, registered.to_string())
        },
        listed_path: None,
    });
    let id = vec!["t".to_string()];
    let append = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    let err = Dataset::write_into_namespace(batches(), namespace.clone(), id.clone(), Some(append))
        .await
        .unwrap_err();
    assert!(
        matches!(err.find_root(), lance_core::Error::CorruptFile { path, .. } if path == &registered),
        "{err}"
    );

    written
        .storage(None)
        .await
        .unwrap()
        .copy(&canonical.path, &registered)
        .await
        .unwrap();
    let opened = DatasetBuilder::from_namespace(namespace, id)
        .await
        .unwrap()
        .load()
        .await
        .unwrap();
    assert_eq!(opened.manifest_location().path, registered);
    assert_eq!(opened.count_rows(None).await.unwrap(), 2);
}

#[tokio::test]
async fn test_registered_manifest_size_when_both_canonical_paths_are_missing() {
    let base = Path::from("t");
    let namespace = Arc::new(RegisteredVersion {
        table_uri: "memory://t".to_string(),
        record: TableVersion {
            manifest_size: Some(100),
            ..TableVersion::new(
                1,
                ManifestNamingScheme::V2.manifest_path(&base, 1).to_string(),
            )
        },
        listed_path: None,
    });
    let table_id = vec!["t".to_string()];
    let handler = ExternalManifestCommitHandler {
        external_manifest_store: Arc::new(LanceNamespaceExternalManifestStore::new(
            namespace.clone(),
            table_id.clone(),
            base.clone(),
        )),
    };
    // A registered destination still prevents a clone from starting here.
    let latest = handler
        .resolve_latest_location(&base, &Storage::memory())
        .await
        .unwrap();
    assert_eq!(
        latest.path,
        ManifestNamingScheme::V1.manifest_path(&base, 1)
    );
    let err = DatasetBuilder::from_namespace(namespace, table_id)
        .await
        .unwrap()
        .with_version(1)
        .load()
        .await
        .unwrap_err();
    assert!(
        matches!(err, lance_core::Error::DatasetNotFound { .. }),
        "{err}"
    );
    assert!(err.to_string().contains("1.manifest"), "{err}");
}

#[rstest]
#[case::without_etag(None)]
#[case::same_etag_at_different_keys(Some("1"))]
#[tokio::test]
async fn test_registered_manifest_size_on_refreshed_external_path(
    #[case] store_etag: Option<&'static str>,
) {
    let base = Path::from("t");
    let refreshed = base.clone().join("catalog-v1.manifest");
    let canonical = ManifestNamingScheme::V2.manifest_path(&base, 1);
    let namespace = RegisteredVersion {
        table_uri: "memory://t".to_string(),
        record: TableVersion {
            manifest_size: Some(4),
            ..TableVersion::new(1, refreshed.to_string())
        },
        listed_path: Some(format!("{canonical}-staged")),
    };
    let handler = ExternalManifestCommitHandler {
        external_manifest_store: Arc::new(LanceNamespaceExternalManifestStore::new(
            Arc::new(namespace),
            vec!["t".to_string()],
            base.clone(),
        )),
    };
    let mut objects = Storage::memory();
    let mut policy = ProxyBackendPolicy::new();
    policy.set_obj_meta_policy(
        "key-scoped-etag",
        Arc::new(move |_: &str, mut meta: ObjectMeta| {
            meta.e_tag = store_etag.map(str::to_string);
            Ok(meta)
        }),
    );
    let policy = Arc::new(Mutex::new(policy));
    objects.apply_wrapper(&TestBackendWrapper::new(move |backend| {
        Arc::new(ProxyBackend::new(backend, policy.clone()))
    }));
    objects
        .put_payload(&canonical, b"old!".as_slice().into())
        .await
        .unwrap();
    assert_eq!(
        objects.stat(&canonical).await.unwrap().e_tag.as_deref(),
        store_etag
    );

    // A same-size canonical file cannot stand in for the refreshed registry key.
    let missing = handler
        .resolve_latest_location(&base, &objects)
        .await
        .unwrap();
    assert_eq!(missing.path, refreshed);
    assert_eq!(missing.size, None);

    objects
        .put_payload(&refreshed, b"new!".as_slice().into())
        .await
        .unwrap();
    assert_eq!(
        objects.stat(&refreshed).await.unwrap().e_tag.as_deref(),
        store_etag
    );
    let present = handler
        .resolve_latest_location(&base, &objects)
        .await
        .unwrap();
    assert_eq!(present.path, refreshed);
    // Neither the existing handle nor the manifest cache can identify the new key.
    assert_eq!(present.e_tag, None);
    assert_eq!(present.size, None);
}

#[tokio::test]
async fn test_dataset_commit_with_external_manifest_store() {
    use arrow::array::{Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
    use arrow::record_batch::RecordBatch;
    use futures::TryStreamExt;
    use lance::dataset::{Dataset, WriteMode, WriteParams};
    use lance_namespace::models::CreateNamespaceRequest;
    use lance_table::io::commit::ManifestNamingScheme;

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    // Create namespace with table_version_tracking_enabled and manifest_enabled
    let inner_ns = DirectoryNamespaceBuilder::new(temp_path)
        .table_version_tracking_enabled(true)
        .manifest_enabled(true)
        .build()
        .await
        .unwrap();

    let tracking_ns: Arc<dyn LanceNamespace> = Arc::new(TrackingNamespace::new(inner_ns));

    // Create parent namespace
    let mut create_ns_req = CreateNamespaceRequest::new();
    create_ns_req.id = Some(vec!["workspace".to_string()]);
    tracking_ns.create_namespace(create_ns_req).await.unwrap();

    // Create a table using write_into_namespace
    let table_id = vec!["workspace".to_string(), "test_table".to_string()];
    let arrow_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
        ],
    )
    .unwrap();
    let batches = RecordBatchIterator::new(vec![Ok(batch)], arrow_schema.clone());
    let write_params = WriteParams {
        mode: WriteMode::Create,
        ..Default::default()
    };
    let dataset = Dataset::write_into_namespace(
        batches,
        tracking_ns.clone(),
        table_id.clone(),
        Some(write_params),
    )
    .await
    .unwrap();
    assert_eq!(dataset.version().version, 1);

    // Append data using write_into_namespace (APPEND mode)
    let batch2 = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![4, 5, 6])),
            Arc::new(StringArray::from(vec!["d", "e", "f"])),
        ],
    )
    .unwrap();
    let batches = RecordBatchIterator::new(vec![Ok(batch2)], arrow_schema);
    let write_params = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    Dataset::write_into_namespace(
        batches,
        tracking_ns.clone(),
        table_id.clone(),
        Some(write_params),
    )
    .await
    .unwrap();

    // Verify version 2 was created using the dataset's object_store
    // List manifests in the versions directory to find the V2 named manifest
    let manifest_metas: Vec<_> = dataset
        .storage(None)
        .await
        .unwrap()
        .list(Some(&dataset.versions_dir()))
        .try_collect()
        .await
        .unwrap();
    let version_2_found = manifest_metas.iter().any(|m| {
        m.location
            .filename()
            .map(|f| {
                f.ends_with(".manifest") && ManifestNamingScheme::V2.parse_version(f) == Some(2)
            })
            .unwrap_or(false)
    });
    assert!(
        version_2_found,
        "Version 2 manifest should exist in versions directory"
    );
}

// A one-commit decorator forwards the documented catalog identity and
// publication methods. It does not implement its own history listing.
#[derive(Debug)]
struct ForwardCommit(Arc<dyn CommitHandler>);

#[async_trait]
impl CommitHandler for ForwardCommit {
    fn version_tag_resolver(&self) -> Option<&dyn lance_table::io::commit::VersionTagResolver> {
        self.0.version_tag_resolver()
    }

    async fn commit(
        &self,
        manifest: &mut lance_table::format::Manifest,
        indices: Option<Vec<lance_table::format::IndexMetadata>>,
        base_path: &Path,
        store: &Storage,
        writer: lance_table::io::commit::ManifestWriter,
        scheme: ManifestNamingScheme,
        transaction: Option<lance_table::format::Transaction>,
    ) -> std::result::Result<
        lance_table::io::commit::ManifestLocation,
        lance_table::io::commit::CommitError,
    > {
        self.0
            .commit(
                manifest,
                indices,
                base_path,
                store,
                writer,
                scheme,
                transaction,
            )
            .await
    }
}

// A catalog adapter can delegate individual lookups but inherit the store's
// default list_versions implementation.
#[derive(Debug)]
struct NoHistory(LanceNamespaceExternalManifestStore);

#[async_trait]
impl ExternalManifestStore for NoHistory {
    fn version_tag_resolver(&self) -> Option<&dyn lance_table::io::commit::VersionTagResolver> {
        self.0.version_tag_resolver()
    }
    async fn get(&self, base: &str, version: u64) -> Result<String> {
        self.0.get(base, version).await
    }
    async fn get_latest_version(&self, base: &str) -> Result<Option<(u64, String)>> {
        self.0.get_latest_version(base).await
    }
    async fn put_if_exists(
        &self,
        base: &str,
        version: u64,
        path: &str,
        size: u64,
        tag: Option<String>,
    ) -> Result<()> {
        self.0.put_if_exists(base, version, path, size, tag).await
    }
    async fn put_if_not_exists(
        &self,
        base: &str,
        version: u64,
        path: &str,
        size: u64,
        tag: Option<String>,
    ) -> Result<()> {
        self.0
            .put_if_not_exists(base, version, path, size, tag)
            .await
    }
}

#[derive(Debug)]
struct CommitStore(Arc<Mutex<ProxyBackendPolicy>>);

impl BackendWrapper for CommitStore {
    fn wrap(&self, _: &str, store: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(ProxyBackend::new(store, self.0.clone()))
    }
}

/// Maps one object's ETag to a caller-chosen token consistently across `HEAD`,
/// conditional `GET`s (`If-Match` / `If-None-Match`), suffix/range `GET`s, and
/// listings, modeling a key-scoped ETag collision between two distinct keys.
#[derive(Debug)]
struct KeyScopedEtagWrapper {
    target_path: Path,
    real_etag: String,
    spoofed_etag: String,
}

impl BackendWrapper for KeyScopedEtagWrapper {
    fn wrap(&self, _: &str, store: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(KeyScopedEtagBackend {
            target: store,
            target_path: self.target_path.clone(),
            real_etag: self.real_etag.clone(),
            spoofed_etag: self.spoofed_etag.clone(),
        })
    }
}

#[derive(Debug)]
struct KeyScopedEtagBackend {
    target: Arc<dyn StorageBackend>,
    target_path: Path,
    real_etag: String,
    spoofed_etag: String,
}

impl KeyScopedEtagBackend {
    fn map_meta(&self, mut meta: ObjectMeta) -> ObjectMeta {
        if meta.location == self.target_path && meta.e_tag.as_deref() == Some(&self.real_etag) {
            meta.e_tag = Some(self.spoofed_etag.clone());
        }
        meta
    }
}

impl std::fmt::Display for KeyScopedEtagBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KeyScopedEtagBackend({})", self.target)
    }
}

#[async_trait]
impl StorageBackend for KeyScopedEtagBackend {
    async fn put_opts(
        &self,
        location: &Path,
        payload: lance_io::storage::PutPayload,
        opts: lance_io::storage::PutOptions,
    ) -> lance_io::storage::Result<lance_io::storage::PutResult> {
        self.target.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: lance_io::storage::PutMultipartOptions,
    ) -> lance_io::storage::Result<Box<dyn lance_io::storage::MultipartUpload>> {
        self.target.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        mut options: lance_io::storage::GetOptions,
    ) -> lance_io::storage::Result<lance_io::storage::GetResult> {
        if location == &self.target_path {
            if let Some(tag) = options.if_match.as_deref() {
                if tag == self.spoofed_etag {
                    options.if_match = Some(self.real_etag.clone());
                } else if tag == self.real_etag {
                    return Err(lance_io::storage::Error::Precondition {
                        path: location.to_string(),
                        source: "etag mismatch".into(),
                    });
                }
            }
            if let Some(tag) = options.if_none_match.as_deref() {
                if tag == self.spoofed_etag {
                    options.if_none_match = Some(self.real_etag.clone());
                } else if tag == self.real_etag {
                    options.if_none_match = None;
                }
            }
            let mut result = self.target.get_opts(location, options).await?;
            result.meta = self.map_meta(result.meta);
            return Ok(result);
        }
        self.target.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> lance_io::storage::Result<Vec<bytes::Bytes>> {
        self.target.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, lance_io::storage::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<Path>> {
        self.target.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<ObjectMeta>> {
        let target_path = self.target_path.clone();
        let real_etag = self.real_etag.clone();
        let spoofed_etag = self.spoofed_etag.clone();
        futures::StreamExt::boxed(futures::TryStreamExt::map_ok(
            self.target.list(prefix),
            move |mut meta| {
                if meta.location == target_path && meta.e_tag.as_deref() == Some(&real_etag) {
                    meta.e_tag = Some(spoofed_etag.clone());
                }
                meta
            },
        ))
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<ObjectMeta>> {
        let target_path = self.target_path.clone();
        let real_etag = self.real_etag.clone();
        let spoofed_etag = self.spoofed_etag.clone();
        futures::StreamExt::boxed(futures::TryStreamExt::map_ok(
            self.target.list_with_offset(prefix, offset),
            move |mut meta| {
                if meta.location == target_path && meta.e_tag.as_deref() == Some(&real_etag) {
                    meta.e_tag = Some(spoofed_etag.clone());
                }
                meta
            },
        ))
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&Path>,
    ) -> lance_io::storage::Result<lance_io::storage::ListResult> {
        let mut res = self.target.list_with_delimiter(prefix).await?;
        for meta in &mut res.objects {
            if meta.location == self.target_path && meta.e_tag.as_deref() == Some(&self.real_etag) {
                meta.e_tag = Some(self.spoofed_etag.clone());
            }
        }
        Ok(res)
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: lance_io::storage::PaginatedListOptions,
    ) -> lance_io::storage::Result<lance_io::storage::PaginatedListResult> {
        let mut res = self.target.list_paginated(prefix, options).await?;
        for meta in &mut res.result.objects {
            if meta.location == self.target_path && meta.e_tag.as_deref() == Some(&self.real_etag) {
                meta.e_tag = Some(self.spoofed_etag.clone());
            }
        }
        Ok(res)
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: lance_io::storage::CopyOptions,
    ) -> lance_io::storage::Result<()> {
        self.target.copy_opts(from, to, opts).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: lance_io::storage::RenameOptions,
    ) -> lance_io::storage::Result<()> {
        self.target.rename_opts(from, to, opts).await
    }
}

#[tokio::test]
async fn managed_append_on_dictionary_writer() {
    use arrow::array::{Int8Array, Int8DictionaryArray, StringArray};

    let temp = TempStdDir::default();
    let catalog = Arc::new(
        DirectoryNamespaceBuilder::new(temp.to_str().unwrap())
            .manifest_enabled(true)
            .table_version_tracking_enabled(true)
            .build()
            .await
            .unwrap(),
    );
    let id = vec!["t".to_string()];
    let rows = |keys: Vec<i8>| {
        let values = Arc::new(StringArray::from(vec!["a", "b"]));
        let column = Int8DictionaryArray::try_new(Int8Array::from(keys), values).unwrap();
        RecordBatch::try_from_iter([("label", Arc::new(column) as ArrayRef)]).unwrap()
    };
    let input = |batch: RecordBatch| RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut writer =
        Dataset::write_into_namespace(input(rows(vec![0, 1])), catalog.clone(), id.clone(), None)
            .await
            .unwrap();
    writer.append(input(rows(vec![1, 0])), None).await.unwrap();
    let fresh = DatasetBuilder::from_namespace(catalog, id)
        .await
        .unwrap()
        .load()
        .await
        .unwrap();
    assert_eq!(
        fresh.scan().try_into_batch().await.unwrap(),
        rows(vec![0, 1, 1, 0])
    );
}

// The registered base is required to bind indices. Its transaction is only
// needed when an older writer rebases through that version.
#[rstest]
#[case::learned_size(2, false)]
#[case::external_base(2, true)]
#[case::external_successor(1, true)]
#[tokio::test]
async fn managed_append_after_read(#[case] version: u64, #[case] deny_transaction: bool) {
    use arrow::array::record_batch;

    let temp = TempStdDir::default();
    let catalog = Arc::new(
        DirectoryNamespaceBuilder::new(temp.to_str().unwrap())
            .manifest_enabled(true)
            .table_version_tracking_enabled(true)
            .build()
            .await
            .unwrap(),
    );
    let batch = |value| {
        let rows = record_batch!(("id", Int32, [value])).unwrap();
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema())
    };
    let mut writer = Dataset::write_into_namespace(batch(3), catalog, vec!["t".into()], None)
        .await
        .unwrap();
    writer.append(batch(6), None).await.unwrap();
    let mut manifest = writer.manifest().clone();
    let transaction = manifest.transaction_file.clone().unwrap();
    Arc::make_mut(&mut manifest.fragments)[0].files[0].file_size_bytes = Default::default();
    let store = writer.storage(None).await.unwrap();
    lance_table::io::commit::write_manifest_file_to_path(
        &store,
        &mut manifest,
        None,
        &writer.manifest_location().path,
        None,
    )
    .await
    .unwrap();
    let reads = Arc::new(AtomicUsize::new(0));
    let mut policy = ProxyBackendPolicy::new();
    let count = reads.clone();
    policy.set_before_policy(
        "transaction",
        Arc::new(move |_: &str, path: &Path| {
            if path.filename() == Some(transaction.as_str()) {
                count.fetch_add(1, Ordering::SeqCst);
                if deny_transaction {
                    return Err(lance_core::Error::internal(
                        "transaction denied".to_string(),
                    ));
                }
            }
            Ok(())
        }),
    );
    let mut reader = DatasetBuilder::from_uri(writer.uri())
        .with_commit_handler(writer.commit_handler())
        .with_store_params(lance_io::storage::StorageParams {
            backend_wrappers: vec![Arc::new(CommitStore(Arc::new(Mutex::new(policy))))],
            ..Default::default()
        })
        .with_version(version)
        .load()
        .await
        .unwrap();
    if !deny_transaction {
        assert!(
            reader.manifest().fragments[0].files[0]
                .file_size_bytes
                .get()
                .is_none()
        );
        reader
            .take_rows(&[0], reader.schema().clone())
            .await
            .unwrap();
        assert!(
            reader.manifest().fragments[0].files[0]
                .file_size_bytes
                .get()
                .is_some()
        );
    }
    let base = reader.clone();
    let result = reader.append(batch(4), None).await;
    if version == 1 {
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("transaction denied")
        );
        assert!(reads.load(Ordering::SeqCst) > 0);
    } else {
        result.unwrap();
        assert_eq!(reads.load(Ordering::SeqCst), 0);
        // An explicit request in a callback must still read the bound sidecar.
        use lance::dataset::write::{CommitBuilder, CommitDecision};
        let current = CommitBuilder::new(Arc::new(base))
            .execute_with_decision(|_| async { Ok(CommitDecision::NoOp) })
            .await
            .unwrap();
        let tx = current.read_transaction().await;
        if deny_transaction {
            assert!(tx.unwrap_err().to_string().contains("transaction denied"));
        } else {
            assert!(tx.unwrap().is_some());
        }
        assert_eq!(reads.load(Ordering::SeqCst), 1);
        assert_eq!(
            reader.scan().try_into_batch().await.unwrap(),
            record_batch!(("id", Int32, [3, 6, 4])).unwrap()
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum CommitHistory {
    Managed,
    Explicit,
    Missing,
    Denied,
    Unregistered,
    Reconfigured,
    Unkeyed,
    Republished,
    Serialized,
    Refreshed,
    Pruned,
    Warm,
    Pinned,
    Decorator,
    NoReader,
    SchemaMetadata,
    Indexed,
    Retry,
    OlderHandle,
    RowIds,
    RetryRowIds,
    StrictOverwrite,
}

#[rstest]
#[tokio::test]
async fn managed_commit_uses_registered_history(
    #[values(
        CommitHistory::Managed,
        CommitHistory::Explicit,
        CommitHistory::Missing,
        CommitHistory::Denied,
        CommitHistory::Unregistered,
        CommitHistory::Reconfigured,
        CommitHistory::Unkeyed,
        CommitHistory::Republished,
        CommitHistory::Serialized,
        CommitHistory::Refreshed,
        CommitHistory::Pruned,
        CommitHistory::Warm,
        CommitHistory::Pinned,
        CommitHistory::Decorator,
        CommitHistory::NoReader,
        CommitHistory::SchemaMetadata,
        CommitHistory::Indexed,
        CommitHistory::Retry,
        CommitHistory::OlderHandle,
        CommitHistory::RowIds,
        CommitHistory::RetryRowIds,
        CommitHistory::StrictOverwrite
    )]
    history: CommitHistory,
) {
    use arrow::array::record_batch;
    use lance::dataset::write::{CommitBuilder, CommitDecision, InsertBuilder, PreparedCommit};
    use lance::dataset::{DatasetRuntimeConfig, WriteDestination};

    let temp = TempStdDir::default();
    let inner = DirectoryNamespaceBuilder::new(temp.to_str().unwrap())
        .manifest_enabled(true)
        .table_version_tracking_enabled(true)
        .build()
        .await
        .unwrap();
    let catalog = Arc::new(TrackingNamespace::new(inner));
    let id = vec!["t".to_string()];
    let batch = |value| {
        let rows = record_batch!(("id", Int32, [value])).unwrap();
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema())
    };
    let row_ids = matches!(
        history,
        CommitHistory::RowIds | CommitHistory::RetryRowIds | CommitHistory::StrictOverwrite
    );
    let params = row_ids.then(|| WriteParams {
        enable_stable_row_ids: true,
        ..Default::default()
    });
    let mut writer = Dataset::write_into_namespace(batch(3), catalog.clone(), id.clone(), params)
        .await
        .unwrap();
    let managed = !matches!(
        history,
        CommitHistory::Explicit | CommitHistory::Retry | CommitHistory::OlderHandle
    );
    let base = if managed {
        writer.clone()
    } else {
        Dataset::open(writer.uri()).await.unwrap()
    };
    let append = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    let stage = async |base| {
        let dest = WriteDestination::Dataset(Arc::new(base));
        let staged = InsertBuilder::new(dest.clone())
            .with_params(&append)
            .execute_uncommitted(vec![record_batch!(("id", Int32, [4])).unwrap()])
            .await
            .unwrap();
        (CommitBuilder::new(dest), staged)
    };
    let (mut commit, mut staged) = stage(base).await;
    if !managed {
        commit = commit.with_commit_handler(writer.commit_handler());
    }

    // Publish [3, 6] at a registered path and leave a different v2 under _versions.
    let index = async |dataset: &mut Dataset| {
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("idx".into()),
                &lance_index::scalar::ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    };
    if matches!(history, CommitHistory::Indexed) {
        index(&mut writer).await;
    } else if row_ids {
        let rows = record_batch!(("id", Int32, [6, 7])).unwrap();
        writer
            .append(
                RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
                None,
            )
            .await
            .unwrap();
    } else {
        writer.append(batch(6), None).await.unwrap();
    }
    let target = DescribeTableVersionRequest {
        id: Some(id.clone()),
        version: Some(2),
        ..Default::default()
    };
    let mut record = catalog
        .describe_table_version(target.clone())
        .await
        .unwrap();
    let original = Path::parse(&record.version.manifest_path).unwrap();
    let registered = writer
        .branch_location()
        .path
        .join("registered")
        .join(original.filename().unwrap());
    let store = writer.storage(None).await.unwrap();
    store.rename(&original, &registered).await.unwrap();
    record.version.manifest_path = registered.to_string();
    if !matches!(history, CommitHistory::Republished) {
        *catalog.registered_record.lock().unwrap() = Some((target, record));
    }
    let competing = if matches!(history, CommitHistory::Indexed) {
        let mut other = Dataset::open(writer.uri()).await.unwrap();
        index(&mut other).await;
        other
    } else {
        Dataset::write(batch(99), writer.uri(), Some(append.clone()))
            .await
            .unwrap()
    };
    assert_eq!(competing.version().version, 2);

    let assert_stale_base = |err: lance_core::Error| {
        assert!(
            matches!(
                err.find_root(),
                lance_core::Error::IncompatibleTransaction { .. }
            ),
            "{err}"
        );
        let message = err.to_string();
        assert!(message.contains("registered version 2"), "{err}");
        assert!(message.contains("rebuild the transaction"), "{err}");
    };
    let before = catalog.create_table_version_calls();
    let supplied = async || {
        DatasetBuilder::from_namespace(catalog.clone(), id.clone())
            .await
            .unwrap()
            .with_serialized_manifest(&competing.manifest().serialized())
            .unwrap()
            .load()
            .await
            .unwrap()
    };
    match history {
        CommitHistory::Refreshed => {
            let mut parent = supplied().await;
            assert_eq!(
                parent.scan().try_into_batch().await.unwrap(),
                record_batch!(("id", Int32, [3, 99])).unwrap()
            );
            let (stale, wrong) = stage(parent.clone()).await;
            parent.checkout_latest().await.unwrap();
            assert_eq!(
                parent.scan().try_into_batch().await.unwrap(),
                record_batch!(("id", Int32, [3, 6])).unwrap()
            );
            // Refreshing one handle must not rebind a previously staged write.
            assert_stale_base(stale.execute(wrong).await.unwrap_err());
            assert_eq!(catalog.create_table_version_calls(), before);
            (commit, staged) = stage(parent).await;
        }
        CommitHistory::Unregistered
        | CommitHistory::Reconfigured
        | CommitHistory::Unkeyed
        | CommitHistory::Serialized
        | CommitHistory::Republished => {
            let parent = match history {
                CommitHistory::Reconfigured => competing
                    .reconfigure(DatasetRuntimeConfig {
                        commit_handler: Some(writer.commit_handler()),
                        ..Default::default()
                    })
                    .await
                    .unwrap(),
                // The registration still points at the original key, now containing [3, 99].
                CommitHistory::Republished => writer.clone(),
                CommitHistory::Serialized => supplied().await,
                _ => competing,
            };
            let (mut commit, mut wrong) = stage(parent).await;
            if matches!(
                history,
                CommitHistory::Unkeyed | CommitHistory::Unregistered
            ) {
                commit = commit.with_commit_handler(writer.commit_handler());
            }
            if matches!(history, CommitHistory::Unkeyed) {
                wrong.read_version = 0;
            }
            let err = commit.execute(wrong).await.unwrap_err();
            assert_stale_base(err);
            assert_eq!(catalog.create_table_version_calls(), before);
            return;
        }
        CommitHistory::StrictOverwrite => {
            assert_eq!(competing.manifest().next_row_id, 2);
            assert_eq!(writer.manifest().next_row_id, 3);
            let dest = WriteDestination::Dataset(Arc::new(competing));
            let mut overwrite = InsertBuilder::new(dest.clone())
                .with_params(&WriteParams {
                    mode: WriteMode::Overwrite,
                    ..Default::default()
                })
                .execute_uncommitted(vec![record_batch!(("id", Int32, [8])).unwrap()])
                .await
                .unwrap();
            overwrite.read_version = 2;
            let err = CommitBuilder::new(dest)
                .with_commit_handler(writer.commit_handler())
                .with_max_retries(0)
                .execute(overwrite.clone())
                .await
                .unwrap_err();
            assert_stale_base(err);
            assert_eq!(catalog.create_table_version_calls(), before);
            let result = CommitBuilder::new(Arc::new(writer))
                .with_max_retries(0)
                .execute(overwrite)
                .await
                .unwrap();
            assert_eq!(result.manifest().next_row_id, 4);
            assert_eq!(catalog.create_table_version_calls(), before + 1);
            return;
        }
        CommitHistory::NoReader => {
            let external = ExternalManifestCommitHandler {
                external_manifest_store: Arc::new(NoHistory(
                    LanceNamespaceExternalManifestStore::new(
                        catalog.clone(),
                        id,
                        writer.branch_location().path,
                    ),
                )),
            };
            let handlers: [Arc<dyn CommitHandler>; 2] = [
                Arc::new(ForwardCommit(writer.commit_handler())),
                Arc::new(external),
            ];
            for handler in handlers {
                let err = CommitBuilder::new(Arc::new(competing.clone()))
                    .with_commit_handler(handler)
                    .execute_with_decision(|_| async { Ok(CommitDecision::NoOp) })
                    .await
                    .unwrap_err();
                assert!(err.to_string().contains("must list registered"), "{err}");
            }
            assert_eq!(catalog.create_table_version_calls(), before);
            return;
        }
        CommitHistory::SchemaMetadata => {
            let mut supplied = writer.manifest().clone();
            supplied
                .schema
                .metadata
                .insert("stale".into(), "value".into());
            let parent = DatasetBuilder::from_namespace(catalog.clone(), id.clone())
                .await
                .unwrap()
                .with_serialized_manifest(&supplied.serialized())
                .unwrap()
                .load()
                .await
                .unwrap();
            let (commit, staged) = stage(parent).await;
            let err = commit.execute(staged).await.unwrap_err();
            assert_stale_base(err);
            assert_eq!(catalog.create_table_version_calls(), before);
            return;
        }
        CommitHistory::Pruned | CommitHistory::OlderHandle => {
            let competing = Arc::new(competing);
            let deletion = lance::dataset::DeleteBuilder::new(competing.clone(), "id = 99")
                .execute_uncommitted()
                .await
                .unwrap();
            assert_eq!(deletion.num_deleted_rows, 1);
            if matches!(history, CommitHistory::OlderHandle) {
                // The unmanaged destination holds v1, but the delete read physical v2.
                let err = commit.execute(deletion.transaction).await.unwrap_err();
                assert_stale_base(err);
                assert_eq!(catalog.create_table_version_calls(), before);
                return;
            }
            // The successor is complete, but fragment 1 means a different row on each v2.
            commit.execute(staged).await.unwrap();
            catalog.prune_v2.store(true, Ordering::SeqCst);
            let err = CommitBuilder::new(competing)
                .with_commit_handler(writer.commit_handler())
                .execute(deletion.transaction)
                .await
                .unwrap_err();
            assert_stale_base(err);
            assert_eq!(catalog.create_table_version_calls(), before + 1);
            return;
        }
        CommitHistory::Warm
        | CommitHistory::Pinned
        | CommitHistory::Indexed
        | CommitHistory::RowIds
        | CommitHistory::RetryRowIds => {
            // ETags identify generations within one key. Both v2 keys return the same token
            // consistently across HEAD, conditional GETs, suffix GETs, and listings.
            let token = store.stat(&registered).await.unwrap().e_tag.unwrap();
            let real_original_etag = store.stat(&original).await.unwrap().e_tag.unwrap();
            let wrapper = Arc::new(KeyScopedEtagWrapper {
                target_path: original.clone(),
                real_etag: real_original_etag,
                spoofed_etag: token,
            });
            let open = || {
                DatasetBuilder::from_uri(writer.uri())
                    .with_commit_handler(writer.commit_handler())
                    .with_store_params(lance_io::storage::StorageParams {
                        backend_wrappers: vec![wrapper.clone()],
                        ..Default::default()
                    })
                    .with_version(2)
            };
            let saved = catalog.registered_record.lock().unwrap().take();
            // The initial lookup may fuse the manifest tail. A reopen in the
            // same session does a HEAD and uses the key-scoped ETag.
            let first = open().load().await.unwrap();
            let mut prior = open().with_session(first.session()).load().await.unwrap();
            *catalog.registered_record.lock().unwrap() = saved;
            if row_ids {
                let index = lance::dataset::rowids::get_row_id_index(&prior)
                    .await
                    .unwrap()
                    .unwrap();
                assert!(index.get(2).unwrap().is_none());
                let start = open().with_session(prior.session());
                let start = if matches!(history, CommitHistory::RowIds) {
                    start
                        .with_serialized_manifest(&writer.manifest().serialized())
                        .unwrap()
                } else {
                    start.with_version(1)
                };
                let expected = writer
                    .take_rows(&[2], writer.schema().clone())
                    .await
                    .unwrap();
                assert_eq!(expected.num_rows(), 1);
                let result = CommitBuilder::new(Arc::new(start.load().await.unwrap()))
                    .execute_with_decision(|current| {
                        let staged = staged.clone();
                        let expected = expected.clone();
                        async move {
                            if current.version().version == 1 {
                                return Ok(CommitDecision::PinnedToReadVersion(
                                    PreparedCommit::new(staged),
                                ));
                            }
                            let actual = current.take_rows(&[2], current.schema().clone()).await?;
                            assert_eq!(actual, expected);
                            Ok(CommitDecision::NoOp)
                        }
                    })
                    .await
                    .unwrap();
                assert_eq!(result.version().version, 2);
                assert_eq!(catalog.create_table_version_calls(), before);
                return;
            }
            if matches!(history, CommitHistory::Indexed) {
                let expected = writer.load_indices().await.unwrap();
                let other = prior.load_indices().await.unwrap();
                assert_ne!(other[0].uuid, expected[0].uuid);
                let ipc = open()
                    .with_session(prior.session())
                    .with_serialized_manifest(&writer.manifest().serialized())
                    .unwrap()
                    .load()
                    .await
                    .unwrap();
                let (commit, staged) = stage(ipc).await;
                commit.execute(staged).await.unwrap();
                let fresh = DatasetBuilder::from_namespace(catalog, id)
                    .await
                    .unwrap()
                    .load()
                    .await
                    .unwrap();
                let actual = fresh.load_indices().await.unwrap();
                assert_eq!(actual[0].uuid, expected[0].uuid);
                assert_eq!(actual[0].fragment_bitmap, expected[0].fragment_bitmap);
                return;
            }
            assert_eq!(
                prior.scan().try_into_batch().await.unwrap(),
                record_batch!(("id", Int32, [3, 99])).unwrap()
            );
            let err = if matches!(history, CommitHistory::Warm) {
                let warm = open().with_session(prior.session()).load().await.unwrap();
                assert_eq!(
                    warm.scan().try_into_batch().await.unwrap(),
                    record_batch!(("id", Int32, [3, 99])).unwrap()
                );
                let (commit, staged) = stage(warm).await;
                commit.execute(staged).await.unwrap_err()
            } else {
                prior
                    .update_field_metadata()
                    .update("id", [("key", "value")])
                    .unwrap()
                    .await
                    .unwrap_err()
            };
            assert_stale_base(err);
            assert_eq!(catalog.create_table_version_calls(), before);
            return;
        }
        CommitHistory::Decorator => {
            commit = commit.with_commit_handler(Arc::new(ForwardCommit(writer.commit_handler())));
        }
        CommitHistory::Retry => {
            let result = commit
                .execute_with_decision(|current| {
                    let staged = staged.clone();
                    async move {
                        if current.version().version == 1 {
                            return Ok(CommitDecision::PinnedToReadVersion(PreparedCommit::new(
                                staged,
                            )));
                        }
                        assert_eq!(
                            current.scan().try_into_batch().await?,
                            record_batch!(("id", Int32, [3, 6])).unwrap()
                        );
                        Ok(CommitDecision::NoOp)
                    }
                })
                .await
                .unwrap();
            assert_eq!(result.version().version, 2);
            assert_eq!(catalog.create_table_version_calls(), before);
            return;
        }
        CommitHistory::Denied => {
            catalog
                .deny_list_table_versions
                .store(true, Ordering::SeqCst);
            let err = commit.execute(staged).await.unwrap_err();
            assert!(
                matches!(err.find_root(), lance_core::Error::Namespace { .. }),
                "{err}"
            );
            assert!(err.to_string().contains("version listing denied"), "{err}");
            assert_eq!(catalog.create_table_version_calls(), before);
            return;
        }
        CommitHistory::Missing => {
            store.delete(&registered).await.unwrap();
            let err = commit.execute(staged).await.unwrap_err();
            assert!(
                matches!(err.find_root(), lance_core::Error::CorruptFile { path, .. } if path == &registered),
                "{err}"
            );
            assert_eq!(catalog.create_table_version_calls(), before);
            return;
        }
        CommitHistory::Managed | CommitHistory::Explicit => {}
    }
    let committed = commit.execute(staged).await.unwrap();
    assert_eq!(committed.version().version, 3);
    assert_eq!(catalog.create_table_version_calls(), before + 1);
    let fresh = DatasetBuilder::from_namespace(catalog, id)
        .await
        .unwrap()
        .load()
        .await
        .unwrap();
    assert_eq!(
        fresh.scan().try_into_batch().await.unwrap(),
        record_batch!(("id", Int32, [3, 6, 4])).unwrap()
    );
}

#[tokio::test]
async fn managed_cleanup_preserves_independent_version_records() -> Result<()> {
    let temp = TempStdDir::default();
    let builder = DirectoryNamespaceBuilder::new(temp.to_str().unwrap())
        .manifest_enabled(true)
        .table_version_tracking_enabled(true);
    let catalog = Arc::new(TrackingNamespace::new(builder.clone().build().await?));
    let id = vec!["t".to_string()];
    let batch = |value| {
        let rows = record_batch!(("id", Int32, [value])).unwrap();
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema())
    };
    let mut dataset =
        Dataset::write_into_namespace(batch(1), catalog.clone(), id.clone(), None).await?;
    let target = DescribeTableVersionRequest {
        id: Some(id.clone()),
        version: Some(1),
        ..Default::default()
    };
    // A catalog record survives storage deletion independently of its manifest.
    let record = catalog.describe_table_version(target.clone()).await?;
    *catalog.registered_record.lock().unwrap() = Some((target, record));

    let cleanup = CleanupPolicyBuilder::default().versions(vec![1])?.build();
    let expiry = ExpireVersionsPolicyBuilder::default()
        .before_version(2)
        .build();
    assert_eq!(
        dataset
            .cleanup_with_policy(cleanup.clone())
            .await?
            .old_versions,
        0
    );
    assert_eq!(
        expire_versions(&dataset, expiry.clone())
            .await?
            .versions_removed,
        0
    );

    dataset
        .update_config([
            ("lance.auto_cleanup.interval", "3"),
            ("lance.auto_cleanup.retain_versions", "1"),
        ])
        .await?;
    dataset.append(batch(2), None).await?;
    assert_eq!(dataset.version().version, 3);
    assert_eq!(list_versions(&catalog.inner, "t", None).await?.len(), 3);
    assert_eq!(
        dataset
            .cleanup(cleanup.clone())
            .explain()
            .await?
            .stats
            .old_versions,
        1
    );
    assert_eq!(
        explain_expire_versions(&dataset, &expiry).await?.versions,
        [1]
    );

    for _ in 0..2 {
        for error in [
            dataset
                .cleanup_with_policy(cleanup.clone())
                .await
                .unwrap_err(),
            expire_versions(&dataset, expiry.clone()).await.unwrap_err(),
        ] {
            assert!(
                matches!(error, lance_core::Error::NotSupported { .. }),
                "{error}"
            );
            assert!(
                error.to_string().contains("independent version records"),
                "{error}"
            );
        }
    }
    for (version, rows) in [(1, 1), (2, 1), (3, 2)] {
        let fresh = DatasetBuilder::from_namespace(catalog.clone(), id.clone())
            .await?
            .with_version(version)
            .load()
            .await?;
        assert_eq!(fresh.count_rows(None).await?, rows);
    }

    // The tracking client and its backing directory share a namespace id.
    let directory = Arc::new(builder.build().await?);
    let native = DatasetBuilder::from_namespace(directory.clone(), id.clone())
        .await?
        .load()
        .await?;
    let error = DatasetBuilder::from_namespace(catalog, id)
        .await?
        .with_commit_handler(native.commit_handler())
        .load()
        .await
        .unwrap_err();
    assert!(error.to_string().contains("commit_handler"), "{error}");
    assert_eq!(expire_versions(&native, expiry).await?.versions_removed, 1);
    assert_eq!(list_versions(&directory, "t", None).await?.len(), 2);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn managed_cleanup_reads_tags_before_cascading(
    #[values(false, true)] storage_derived_versions: bool,
) {
    use lance_namespace::models::TagContents;

    let temp = TempStdDir::default();
    let inner = DirectoryNamespaceBuilder::new(temp.to_str().unwrap())
        .manifest_enabled(true)
        .table_version_tracking_enabled(true)
        .build()
        .await
        .unwrap();
    let catalog = Arc::new(TrackingNamespace {
        storage_derived_versions,
        ..TrackingNamespace::new(inner)
    });
    let id = vec!["t".to_string()];
    let batch = |value| {
        let rows = record_batch!(("id", Int32, [value])).unwrap();
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema())
    };
    let mut main = Dataset::write_into_namespace(batch(1), catalog.clone(), id.clone(), None)
        .await
        .unwrap();
    main.append(batch(2), None).await.unwrap();
    let mut dev = main.create_branch("dev", 1, None).await.unwrap();
    dev.append(batch(7), None).await.unwrap();
    dev.update_config([
        ("lance.auto_cleanup.interval", "4"),
        ("lance.auto_cleanup.retain_versions", "1"),
    ])
    .await
    .unwrap();
    // Make v4 eligible for cascade cleanup without running it during setup.
    dev.append(
        batch(8),
        Some(WriteParams {
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    main.append(batch(3), None).await.unwrap();

    let main = DatasetBuilder::from_namespace(catalog.clone(), id.clone())
        .await
        .unwrap()
        .with_block_size(8192)
        .with_commit_handler(main.commit_handler())
        .load()
        .await
        .unwrap();
    assert_eq!(main.storage(None).await.unwrap().block_size(), 8192);

    let mut tag = TagContents::new(2, 0);
    tag.branch = Some("dev".into());
    let page = ListTableTagsResponse::new(HashMap::from([("pin".into(), tag)]));
    *catalog.tag_responses.lock().unwrap() = Some(VecDeque::from([
        Err(lance_core::Error::not_supported("not implemented")),
        Err(NamespaceError::Internal {
            message: "tag inventory unavailable".into(),
        }
        .into()),
        Ok(page.clone()),
        Ok(page),
    ]));
    let cleanup = main.cleanup(
        CleanupPolicyBuilder::default()
            .clean_referenced_branches(true)
            .delete_unverified(true)
            .error_if_tagged_old_versions(false)
            .build(),
    );
    let unsupported = cleanup.execute().await.unwrap_err();
    assert!(matches!(
        unsupported,
        lance_core::Error::NotSupported { .. }
    ));
    assert!(unsupported.to_string().contains("list_table_tags"));
    assert!(unsupported.to_string().contains(r#"["t"]"#));
    let error = cleanup.execute().await.unwrap_err();
    assert!(
        matches!(error, lance_core::Error::Namespace { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("tag inventory unavailable"));
    let versions = |branch| list_versions(&catalog.inner, "t", branch);
    assert_eq!(versions(Some("dev")).await.unwrap().len(), 4);
    assert_eq!(versions(None).await.unwrap().len(), 3);

    if !storage_derived_versions {
        let preview = cleanup.explain().await.unwrap();
        assert!(preview.stats.old_versions > 0);
        let error = cleanup.execute().await.unwrap_err();
        assert!(
            error.to_string().contains("independent version records"),
            "{error}"
        );
        assert_eq!(versions(Some("dev")).await.unwrap().len(), 4);
        assert_eq!(versions(None).await.unwrap().len(), 3);
        return;
    }

    // The pinned child snapshot is registered outside its versions directory.
    // Parent cleanup also visits the index directory that holds the manifest.
    let target = DescribeTableVersionRequest {
        id: Some(id.clone()),
        branch: Some("dev".into()),
        version: Some(2),
        ..Default::default()
    };
    let mut record = catalog
        .describe_table_version(target.clone())
        .await
        .unwrap();
    let original = Path::parse(&record.version.manifest_path).unwrap();
    let registered = main
        .indices_dir()
        .join("tagged-snapshots")
        .join(original.filename().unwrap());
    main.storage(None)
        .await
        .unwrap()
        .rename(&original, &registered)
        .await
        .unwrap();
    record.version.manifest_path = registered.to_string();
    *catalog.registered_record.lock().unwrap() = Some((target, record));

    let preview = cleanup.explain().await.unwrap();
    assert_eq!(preview.stats, cleanup.execute().await.unwrap());
    let responses = catalog.tag_responses.lock().unwrap().take().unwrap();
    assert!(responses.is_empty());
    let child = versions(Some("dev")).await.unwrap();
    let parent = versions(None).await.unwrap();
    assert!(!child.iter().any(|v| v.version == 3));
    assert!(!parent.iter().any(|v| v.version == 2));
    let kept = DatasetBuilder::from_namespace(catalog, id)
        .await
        .unwrap()
        .with_branch("dev", Some(2))
        .load()
        .await
        .unwrap();
    assert_eq!(
        kept.scan().try_into_batch().await.unwrap(),
        record_batch!(("id", Int32, [1, 7])).unwrap()
    );
}

/// A failed `create_table_version` leaves the commit's staging manifest behind
/// with no namespace record for its version. Cleanup asks the namespace whether
/// that staging file is the version's manifest, and must treat the missing
/// record as "no". Only a storage-derived namespace can discard it directly.
#[rstest]
#[tokio::test]
async fn test_cleanup_staging_manifest_without_version_record(
    #[values(false, true)] storage_derived_versions: bool,
) {
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
    use arrow::record_batch::RecordBatch;
    use futures::TryStreamExt;

    let temp_dir = TempStdDir::default();
    let inner_ns = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .table_version_tracking_enabled(true)
        .manifest_enabled(true)
        .build()
        .await
        .unwrap();
    let tracking_ns = Arc::new(TrackingNamespace {
        storage_derived_versions,
        ..TrackingNamespace::new(inner_ns)
    });
    let ns: Arc<dyn LanceNamespace> = tracking_ns.clone();

    let mut create_ns_req = CreateNamespaceRequest::new();
    create_ns_req.id = Some(vec!["workspace".to_string()]);
    ns.create_namespace(create_ns_req).await.unwrap();

    let table_id = vec!["workspace".to_string(), "test_table".to_string()];
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let batch = |values: Vec<i32>| {
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(values))]).unwrap()
    };
    Dataset::write_into_namespace(
        RecordBatchIterator::new(vec![Ok(batch(vec![1, 2, 3]))], schema.clone()),
        ns.clone(),
        table_id.clone(),
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut dataset = DatasetBuilder::from_namespace(ns.clone(), table_id.clone())
        .await
        .unwrap()
        .load()
        .await
        .unwrap();
    let staging_manifests = |dataset: &Dataset| {
        let dataset = dataset.clone();
        async move {
            dataset
                .storage(None)
                .await
                .unwrap()
                .list(Some(&dataset.versions_dir()))
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
                .into_iter()
                .filter(|meta| {
                    meta.location
                        .filename()
                        .is_some_and(|name| name.contains(".manifest-"))
                })
                .count()
        }
    };

    tracking_ns
        .fail_create_table_version
        .store(true, Ordering::SeqCst);
    let error = dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch(vec![4]))], schema.clone()),
            None,
        )
        .await
        .unwrap_err();
    tracking_ns
        .fail_create_table_version
        .store(false, Ordering::SeqCst);
    assert!(error.is_commit_status_unknown(), "{error:?}");
    assert_eq!(dataset.version().version, 1);
    assert_eq!(
        staging_manifests(&dataset).await,
        1,
        "the failed commit must leave its staging manifest behind"
    );
    assert!(!dataset.has_successor_version().await.unwrap());

    // `delete_unverified` so the fresh staging file is not skipped as a
    // possibly in-progress commit.
    let result = dataset
        .cleanup_with_policy(
            CleanupPolicyBuilder::default()
                .delete_unverified(true)
                .build(),
        )
        .await;
    if storage_derived_versions {
        result.unwrap();
        assert_eq!(staging_manifests(&dataset).await, 0);
    } else {
        assert!(matches!(
            result,
            Err(lance_core::Error::NotSupported { .. })
        ));
        assert_eq!(staging_manifests(&dataset).await, 1);
    }
    assert_eq!(dataset.count_rows(None).await.unwrap(), 3);
}

/// Helper: create a namespace and a table with some rows, returning (namespace, table_id)
async fn create_ns_with_table() -> (DirectoryNamespace, TempStdDir, Vec<String>) {
    use arrow::array::{Int32Array, StringArray};
    use arrow::ipc::writer::StreamWriter;

    let (namespace, temp_dir) = create_test_namespace().await;

    let schema = create_test_schema();
    let arrow_schema = convert_json_arrow_schema(&schema).unwrap();
    let arrow_schema = Arc::new(arrow_schema);

    let id_array = Int32Array::from(vec![1, 2, 3]);
    let name_array = StringArray::from(vec!["Alice", "Bob", "Charlie"]);
    let batch = arrow::record_batch::RecordBatch::try_new(
        arrow_schema.clone(),
        vec![Arc::new(id_array), Arc::new(name_array)],
    )
    .unwrap();

    let mut buffer = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buffer, &arrow_schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    let mut request = CreateTableRequest::new();
    let table_id = vec!["test_ops_table".to_string()];
    request.id = Some(table_id.clone());

    namespace
        .create_table(request, Bytes::from(buffer))
        .await
        .unwrap();

    (namespace, temp_dir, table_id)
}

#[tokio::test]
async fn test_count_table_rows_basic() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let request = CountTableRowsRequest {
        id: Some(table_id),
        version: None,
        predicate: None,
        ..Default::default()
    };

    let count = namespace.count_table_rows(request).await.unwrap();
    assert_eq!(count, 3);
}

#[tokio::test]
async fn test_count_table_rows_with_predicate() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let request = CountTableRowsRequest {
        id: Some(table_id),
        version: None,
        predicate: Some("id > 1".to_string()),
        ..Default::default()
    };

    let count = namespace.count_table_rows(request).await.unwrap();
    assert_eq!(count, 2);
}

#[tokio::test]
async fn test_query_table_invalid_distance_type() {
    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;

    let vector = Box::new(lance_namespace::models::QueryTableRequestVector {
        single_vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        multi_vector: None,
    });

    let request = QueryTableRequest {
        id: Some(table_id),
        k: 2,
        vector,
        vector_column: Some("vector".to_string()),
        distance_type: Some("invalid_metric".to_string()),
        filter: None,
        offset: None,
        version: None,
        ..Default::default()
    };

    let result = namespace.query_table(request).await;
    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("Unknown distance type"),
        "Expected error about unknown distance type, got: {}",
        err_msg
    );
}

#[tokio::test]
async fn test_insert_into_table_append() {
    use arrow::array::{Int32Array, StringArray};
    use arrow::ipc::writer::StreamWriter;

    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    // Prepare new data to insert
    let schema = create_test_schema();
    let arrow_schema = convert_json_arrow_schema(&schema).unwrap();
    let arrow_schema = Arc::new(arrow_schema);

    let id_array = Int32Array::from(vec![4, 5]);
    let name_array = StringArray::from(vec!["Dave", "Eve"]);
    let batch = arrow::record_batch::RecordBatch::try_new(
        arrow_schema.clone(),
        vec![Arc::new(id_array), Arc::new(name_array)],
    )
    .unwrap();

    let mut buffer = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buffer, &arrow_schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    let request = InsertIntoTableRequest {
        id: Some(table_id.clone()),
        mode: Some("append".to_string()),
        ..Default::default()
    };

    let response = namespace
        .insert_into_table(request, Bytes::from(buffer))
        .await
        .unwrap();
    assert!(response.transaction_id.is_none());
    assert_eq!(response.num_inserted_rows, Some(2));
    assert_eq!(response.version, Some(2));

    // Verify total rows
    let count_req = CountTableRowsRequest {
        id: Some(table_id),
        version: None,
        predicate: None,
        ..Default::default()
    };
    let count = namespace.count_table_rows(count_req).await.unwrap();
    assert_eq!(count, 5);
}

#[tokio::test]
async fn test_insert_into_table_overwrite() {
    use arrow::array::{Int32Array, StringArray};
    use arrow::ipc::writer::StreamWriter;

    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let schema = create_test_schema();
    let arrow_schema = convert_json_arrow_schema(&schema).unwrap();
    let arrow_schema = Arc::new(arrow_schema);

    let id_array = Int32Array::from(vec![10, 20]);
    let name_array = StringArray::from(vec!["X", "Y"]);
    let batch = arrow::record_batch::RecordBatch::try_new(
        arrow_schema.clone(),
        vec![Arc::new(id_array), Arc::new(name_array)],
    )
    .unwrap();

    let mut buffer = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buffer, &arrow_schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    let request = InsertIntoTableRequest {
        id: Some(table_id.clone()),
        mode: Some("overwrite".to_string()),
        ..Default::default()
    };

    let response = namespace
        .insert_into_table(request, Bytes::from(buffer))
        .await
        .unwrap();
    assert_eq!(response.num_inserted_rows, Some(2));
    assert_eq!(response.version, Some(2));

    // Verify overwrite: only 2 rows remain
    let count_req = CountTableRowsRequest {
        id: Some(table_id),
        version: None,
        predicate: None,
        ..Default::default()
    };
    let count = namespace.count_table_rows(count_req).await.unwrap();
    assert_eq!(count, 2);
}

#[tokio::test]
async fn test_insert_into_table_empty_data() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let request = InsertIntoTableRequest {
        id: Some(table_id),
        mode: None,
        ..Default::default()
    };

    let result = namespace.insert_into_table(request, Bytes::new()).await;
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("Arrow IPC stream) is required")
    );
}

#[tokio::test]
async fn test_insert_into_table_with_storage_options() {
    use arrow::array::{Int32Array, StringArray};
    use arrow::ipc::writer::StreamWriter;

    let temp_dir = TempStdDir::default();

    // Build namespace with a (no-op) storage option so self.storage_options is Some
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .storage_option("allow_http", "true")
        .build()
        .await
        .unwrap();

    // Create a table first
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut create_req = CreateTableRequest::new();
    let table_id = vec!["so_table".to_string()];
    create_req.id = Some(table_id.clone());
    namespace
        .create_table(create_req, Bytes::from(ipc_data))
        .await
        .unwrap();

    // Insert with storage_options present — covers store_params closure
    let arrow_schema = convert_json_arrow_schema(&schema).unwrap();
    let arrow_schema = Arc::new(arrow_schema);

    let id_array = Int32Array::from(vec![10, 20]);
    let name_array = StringArray::from(vec!["X", "Y"]);
    let batch = arrow::record_batch::RecordBatch::try_new(
        arrow_schema.clone(),
        vec![Arc::new(id_array), Arc::new(name_array)],
    )
    .unwrap();

    let mut buffer = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buffer, &arrow_schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    let request = InsertIntoTableRequest {
        id: Some(table_id.clone()),
        mode: Some("append".to_string()),
        ..Default::default()
    };

    let response = namespace
        .insert_into_table(request, Bytes::from(buffer))
        .await
        .unwrap();
    assert!(response.transaction_id.is_none());
    assert_eq!(response.num_inserted_rows, Some(2));
    assert_eq!(response.version, Some(2));

    // Verify rows were inserted
    let count_req = CountTableRowsRequest {
        id: Some(table_id),
        version: None,
        predicate: None,
        ..Default::default()
    };
    let count = namespace.count_table_rows(count_req).await.unwrap();
    assert_eq!(count, 2);
}

#[tokio::test]
async fn test_query_table_basic() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let request = QueryTableRequest {
        id: Some(table_id),
        k: 10,
        filter: None,
        offset: None,
        version: None,
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();

    // Decode IPC and verify
    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 3);
}

#[tokio::test]
async fn test_query_table_with_filter() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let request = QueryTableRequest {
        id: Some(table_id),
        k: 10,
        filter: Some("id <= 2".to_string()),
        offset: None,
        version: None,
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();

    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 2);
}

#[tokio::test]
async fn test_query_table_with_limit_and_offset() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let request = QueryTableRequest {
        id: Some(table_id),
        k: 2,
        filter: None,
        offset: Some(1),
        version: None,
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();

    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 2);
}

#[tokio::test]
async fn test_query_table_no_limit() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    // k=0 means no limit
    let request = QueryTableRequest {
        id: Some(table_id),
        k: 0,
        filter: None,
        offset: None,
        version: None,
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();

    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 3);
}

#[tokio::test]
async fn test_query_table_offset_without_limit() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    // k=0 means no limit, but the offset must still skip rows.
    let request = QueryTableRequest {
        id: Some(table_id.clone()),
        k: 0,
        offset: Some(1),
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();
    let reader = FileReader::try_new(Cursor::new(bytes), None).unwrap();
    let total_rows: usize = reader.map(|batch| batch.unwrap().num_rows()).sum();
    assert_eq!(total_rows, 2);

    let analysis = namespace
        .analyze_table_query_plan(AnalyzeTableQueryPlanRequest {
            id: Some(table_id),
            k: 0,
            offset: Some(1),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_analysis_output_rows(&analysis, 2);
}

fn assert_analysis_output_rows(analysis: &str, expected: usize) {
    // AnalyzeExec wraps the query plan in TracedExec.
    let output_metrics = analysis.lines().nth(2).unwrap_or_default();
    let (_, metrics) = output_metrics.split_once("metrics=[").unwrap_or_default();
    let expected_metric = format!("output_rows={expected}");
    assert!(
        metrics
            .trim_end_matches(']')
            .split(", ")
            .any(|metric| metric == expected_metric),
        "{analysis}"
    );
}

#[rstest]
#[case::string(false)]
#[case::structured(true)]
#[tokio::test]
async fn test_query_plan_full_text(#[case] structured: bool) {
    let (namespace, temp_dir) = create_test_namespace().await;
    let table_id = vec!["documents".to_string()];
    let batch = record_batch!(
        ("id", Int32, [1, 2, 3]),
        ("title", Utf8, ["lance", "other", "other"]),
        ("body", Utf8, ["other", "lance", "other"])
    )
    .unwrap();
    let params = WriteParams {
        max_rows_per_file: 2,
        max_rows_per_group: 2,
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        format!("{}/documents.lance", temp_dir.to_str().unwrap()).as_str(),
        Some(params),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    for column in ["title", "body"] {
        dataset
            .create_index(
                &[column],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }

    let full_text_query = if structured {
        QueryTableRequestFullTextQuery {
            structured_query: Some(Box::new(StructuredFtsQuery::new(NamespaceFtsQuery {
                r#match: Some(Box::new(MatchQuery {
                    column: Some("title".to_string()),
                    ..MatchQuery::new("lance".to_string())
                })),
                ..Default::default()
            }))),
            ..Default::default()
        }
    } else {
        QueryTableRequestFullTextQuery {
            string_query: Some(Box::new(StringFtsQuery {
                columns: Some(vec!["title".to_string()]),
                ..StringFtsQuery::new("lance".to_string())
            })),
            ..Default::default()
        }
    };
    let query = QueryTableRequest {
        id: Some(table_id.clone()),
        full_text_query: Some(Box::new(full_text_query.clone())),
        ..Default::default()
    };

    let bytes = namespace.query_table(query.clone()).await.unwrap();
    let mut reader = FileReader::try_new(Cursor::new(bytes), None).unwrap();
    let results = reader.next().unwrap().unwrap();
    assert_eq!(results.num_rows(), 1);
    let ids = results["id"].as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(ids.value(0), 1);

    let mut explain = ExplainTableQueryPlanRequest::new(query);
    explain.id = Some(table_id.clone());
    let plan = namespace.explain_table_query_plan(explain).await.unwrap();
    assert!(
        plan.contains("MatchQuery: column=title, query=[lance]"),
        "{plan}"
    );

    let analysis = namespace
        .analyze_table_query_plan(AnalyzeTableQueryPlanRequest {
            id: Some(table_id),
            full_text_query: Some(Box::new(full_text_query)),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_analysis_output_rows(&analysis, 1);
}

fn read_result_ids(bytes: bytes::Bytes) -> Vec<i32> {
    let reader = FileReader::try_new(Cursor::new(bytes), None).unwrap();
    let mut ids: Vec<i32> = reader
        .flat_map(|batch| {
            let batch = batch.unwrap();
            batch["id"]
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect();
    ids.sort_unstable();
    ids
}

#[rstest]
#[case::string(false)]
#[case::structured(true)]
#[tokio::test]
async fn test_query_table_full_text_fast_search(#[case] structured: bool) {
    let (namespace, temp_dir) = create_test_namespace().await;
    let table_id = vec!["documents".to_string()];
    let table_uri = format!("{}/documents.lance", temp_dir.to_str().unwrap());

    let indexed_batch =
        record_batch!(("id", Int32, [1, 2]), ("title", Utf8, ["lance", "other"])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(indexed_batch.clone())], indexed_batch.schema()),
        &table_uri,
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["title"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let unindexed_batch =
        record_batch!(("id", Int32, [3, 4]), ("title", Utf8, ["lance", "other"])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(unindexed_batch.clone())], unindexed_batch.schema()),
        &table_uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    let full_text_query = if structured {
        QueryTableRequestFullTextQuery {
            structured_query: Some(Box::new(StructuredFtsQuery::new(NamespaceFtsQuery {
                r#match: Some(Box::new(MatchQuery {
                    column: Some("title".to_string()),
                    ..MatchQuery::new("lance".to_string())
                })),
                ..Default::default()
            }))),
            ..Default::default()
        }
    } else {
        QueryTableRequestFullTextQuery {
            string_query: Some(Box::new(StringFtsQuery {
                columns: Some(vec!["title".to_string()]),
                ..StringFtsQuery::new("lance".to_string())
            })),
            ..Default::default()
        }
    };

    // Without fast_search, both indexed and appended unindexed fragments are scanned.
    let full_query = QueryTableRequest {
        id: Some(table_id.clone()),
        k: 10,
        full_text_query: Some(Box::new(full_text_query.clone())),
        fast_search: Some(false),
        ..Default::default()
    };
    let bytes = namespace.query_table(full_query).await.unwrap();
    assert_eq!(read_result_ids(bytes), vec![1, 3]);

    let full_analysis = namespace
        .analyze_table_query_plan(AnalyzeTableQueryPlanRequest {
            id: Some(table_id.clone()),
            k: 10,
            full_text_query: Some(Box::new(full_text_query.clone())),
            fast_search: Some(false),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_analysis_output_rows(&full_analysis, 2);

    // With fast_search=true, unindexed fragments are skipped for pure FTS queries.
    let fast_query = QueryTableRequest {
        id: Some(table_id.clone()),
        k: 10,
        full_text_query: Some(Box::new(full_text_query.clone())),
        fast_search: Some(true),
        ..Default::default()
    };
    let bytes = namespace.query_table(fast_query.clone()).await.unwrap();
    assert_eq!(read_result_ids(bytes), vec![1]);

    let mut explain = ExplainTableQueryPlanRequest::new(fast_query);
    explain.id = Some(table_id.clone());
    let plan = namespace.explain_table_query_plan(explain).await.unwrap();
    assert!(
        plan.contains("MatchQuery: column=title, query=[lance]"),
        "{plan}"
    );
    assert!(!plan.contains("FlatMatchQuery"), "{plan}");

    let fast_analysis = namespace
        .analyze_table_query_plan(AnalyzeTableQueryPlanRequest {
            id: Some(table_id),
            k: 10,
            full_text_query: Some(Box::new(full_text_query)),
            fast_search: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_analysis_output_rows(&fast_analysis, 1);
}

#[tokio::test]
async fn test_query_table_scalar_filter_fast_search() {
    let (namespace, temp_dir) = create_test_namespace().await;
    let table_id = vec!["items".to_string()];
    let table_uri = format!("{}/items.lance", temp_dir.to_str().unwrap());

    let indexed_batch =
        record_batch!(("id", Int32, [1, 2]), ("category", Utf8, ["a", "b"])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(indexed_batch.clone())], indexed_batch.schema()),
        &table_uri,
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["category"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let unindexed_batch =
        record_batch!(("id", Int32, [3, 4]), ("category", Utf8, ["a", "b"])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(unindexed_batch.clone())], unindexed_batch.schema()),
        &table_uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    let filter = Some("category = 'a'".to_string());

    let full_query = QueryTableRequest {
        id: Some(table_id.clone()),
        k: 10,
        filter: filter.clone(),
        fast_search: Some(false),
        ..Default::default()
    };
    let bytes = namespace.query_table(full_query).await.unwrap();
    assert_eq!(read_result_ids(bytes), vec![1, 3]);

    let fast_query = QueryTableRequest {
        id: Some(table_id.clone()),
        k: 10,
        filter: filter.clone(),
        fast_search: Some(true),
        ..Default::default()
    };
    let bytes = namespace.query_table(fast_query).await.unwrap();
    assert_eq!(read_result_ids(bytes), vec![1]);

    let fast_analysis = namespace
        .analyze_table_query_plan(AnalyzeTableQueryPlanRequest {
            id: Some(table_id),
            k: 10,
            filter,
            fast_search: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_analysis_output_rows(&fast_analysis, 1);
}

#[rstest]
#[case::default_k(0, 10)]
#[case::explicit_k(4, 4)]
#[tokio::test]
async fn test_query_plan_vector_limit(#[case] k: i32, #[case] expected_rows: usize) {
    let (namespace, temp_dir) = create_test_namespace().await;
    let table_id = vec!["vectors".to_string()];
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        (1..=12).map(|id| Some([Some(id as f32), Some(0.0)])),
        2,
    );
    let batch = RecordBatch::try_from_iter([("vector", Arc::new(vectors) as ArrayRef)]).unwrap();
    let params = WriteParams {
        max_rows_per_file: 6,
        max_rows_per_group: 6,
        ..Default::default()
    };
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        format!("{}/vectors.lance", temp_dir.to_str().unwrap()).as_str(),
        Some(params),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    let vector = Box::new(QueryTableRequestVector {
        single_vector: Some(vec![1.0, 0.0]),
        multi_vector: None,
    });
    let query = QueryTableRequest {
        id: Some(table_id.clone()),
        k,
        vector: vector.clone(),
        distance_type: Some("INNER_PRODUCT".to_string()),
        ..Default::default()
    };

    let bytes = namespace.query_table(query.clone()).await.unwrap();
    let reader = FileReader::try_new(Cursor::new(bytes), None).unwrap();
    let total_rows: usize = reader.map(|batch| batch.unwrap().num_rows()).sum();
    assert_eq!(total_rows, expected_rows);

    let mut explain = ExplainTableQueryPlanRequest::new(query);
    explain.id = Some(table_id.clone());
    let plan = namespace.explain_table_query_plan(explain).await.unwrap();
    let top_k = format!("TopK(fetch={expected_rows})");
    assert!(plan.contains(&top_k), "{plan}");

    let analysis = namespace
        .analyze_table_query_plan(AnalyzeTableQueryPlanRequest {
            id: Some(table_id),
            k,
            vector,
            distance_type: Some("INNER_PRODUCT".to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(analysis.contains(&top_k), "{analysis}");
    assert_analysis_output_rows(&analysis, expected_rows);
}

#[tokio::test]
async fn test_query_table_with_columns() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let columns = Box::new(lance_namespace::models::QueryTableRequestColumns {
        column_names: Some(vec!["id".to_string()]),
        column_aliases: None,
    });

    let request = QueryTableRequest {
        id: Some(table_id),
        k: 10,
        filter: None,
        offset: None,
        version: None,
        columns: Some(columns),
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();

    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let schema = reader.schema();
    assert_eq!(schema.fields().len(), 1);
    assert_eq!(schema.field(0).name(), "id");
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 3);
}

#[tokio::test]
async fn test_count_table_rows_with_version() {
    use arrow::array::{Int32Array, StringArray};
    use arrow::ipc::writer::StreamWriter;

    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    // Insert more data to create version 2
    let schema = create_test_schema();
    let arrow_schema = convert_json_arrow_schema(&schema).unwrap();
    let arrow_schema = Arc::new(arrow_schema);

    let id_array = Int32Array::from(vec![4, 5]);
    let name_array = StringArray::from(vec!["Dave", "Eve"]);
    let batch = arrow::record_batch::RecordBatch::try_new(
        arrow_schema.clone(),
        vec![Arc::new(id_array), Arc::new(name_array)],
    )
    .unwrap();

    let mut buffer = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buffer, &arrow_schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    let request = InsertIntoTableRequest {
        id: Some(table_id.clone()),
        mode: None,
        ..Default::default()
    };
    namespace
        .insert_into_table(request, Bytes::from(buffer))
        .await
        .unwrap();

    // Version 1 should have 3 rows
    let count_req = CountTableRowsRequest {
        id: Some(table_id.clone()),
        version: Some(1),
        predicate: None,
        ..Default::default()
    };
    let count = namespace.count_table_rows(count_req).await.unwrap();
    assert_eq!(count, 3);

    // Latest version should have 5 rows
    let count_req = CountTableRowsRequest {
        id: Some(table_id),
        version: None,
        predicate: None,
        ..Default::default()
    };
    let count = namespace.count_table_rows(count_req).await.unwrap();
    assert_eq!(count, 5);
}

#[tokio::test]
async fn test_query_table_with_version() {
    use arrow::array::{Int32Array, StringArray};
    use arrow::ipc::writer::StreamWriter;

    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    // Insert more data to create version 2
    let schema = create_test_schema();
    let arrow_schema = convert_json_arrow_schema(&schema).unwrap();
    let arrow_schema = Arc::new(arrow_schema);

    let id_array = Int32Array::from(vec![4, 5]);
    let name_array = StringArray::from(vec!["Dave", "Eve"]);
    let batch = arrow::record_batch::RecordBatch::try_new(
        arrow_schema.clone(),
        vec![Arc::new(id_array), Arc::new(name_array)],
    )
    .unwrap();

    let mut buffer = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buffer, &arrow_schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    let request = InsertIntoTableRequest {
        id: Some(table_id.clone()),
        mode: None,
        ..Default::default()
    };
    namespace
        .insert_into_table(request, Bytes::from(buffer))
        .await
        .unwrap();

    // Query version 1 should return 3 rows
    let request = QueryTableRequest {
        id: Some(table_id.clone()),
        k: 100,
        filter: None,
        offset: None,
        version: Some(1),
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();
    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 3);

    // Query latest version should return 5 rows
    let request = QueryTableRequest {
        id: Some(table_id),
        k: 100,
        filter: None,
        offset: None,
        version: None,
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();
    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 5);
}

/// Helper to create a namespace with a table that has a vector column for
/// vector search tests.
async fn create_ns_with_vector_table() -> (DirectoryNamespace, TempStdDir, Vec<String>) {
    use arrow::array::{FixedSizeListArray, Float32Array, Int32Array};
    use arrow::ipc::writer::StreamWriter;

    let (namespace, temp_dir) = create_test_namespace().await;

    // Build schema: id (int32), vector (fixed_size_list<float32>[4])
    let arrow_schema = Arc::new(arrow::datatypes::Schema::new(vec![
        arrow::datatypes::Field::new("id", arrow::datatypes::DataType::Int32, false),
        arrow::datatypes::Field::new(
            "vector",
            arrow::datatypes::DataType::FixedSizeList(
                Arc::new(arrow::datatypes::Field::new(
                    "item",
                    arrow::datatypes::DataType::Float32,
                    true,
                )),
                4,
            ),
            true,
        ),
    ]));

    let id_array = Int32Array::from(vec![1, 2, 3]);
    let values = Float32Array::from(vec![
        1.0, 0.0, 0.0, 0.0, // vector for id=1
        0.0, 1.0, 0.0, 0.0, // vector for id=2
        0.0, 0.0, 1.0, 0.0, // vector for id=3
    ]);
    let vector_array = FixedSizeListArray::try_new(
        Arc::new(arrow::datatypes::Field::new(
            "item",
            arrow::datatypes::DataType::Float32,
            true,
        )),
        4,
        Arc::new(values),
        None,
    )
    .unwrap();

    let batch = arrow::record_batch::RecordBatch::try_new(
        arrow_schema.clone(),
        vec![Arc::new(id_array), Arc::new(vector_array)],
    )
    .unwrap();

    let mut buffer = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buffer, &arrow_schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    // Write as a Lance dataset directly
    let table_name = "vector_table";
    let table_uri = format!("{}/{}.lance", temp_dir.to_str().unwrap(), table_name);
    let reader =
        arrow::record_batch::RecordBatchIterator::new(vec![Ok(batch)], arrow_schema.clone());
    Dataset::write(reader, &table_uri, None).await.unwrap();

    let table_id = vec![table_name.to_string()];
    (namespace, temp_dir, table_id)
}

#[tokio::test]
async fn test_query_table_vector_search() {
    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;

    let vector = Box::new(lance_namespace::models::QueryTableRequestVector {
        single_vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        multi_vector: None,
    });

    let request = QueryTableRequest {
        id: Some(table_id),
        k: 2,
        vector,
        filter: None,
        offset: None,
        version: None,
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();

    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 2);
    assert!(batches[0].column_by_name("query_index").is_none());
}

/// `k` counts the rows to return after the offset, so consecutive pages of a vector
/// search list every neighbor once, nearest first.
#[rstest]
#[case::no_offset(2, None, &[1, 2])]
#[case::overlapping_page(2, Some(1), &[2, 3])]
#[case::second_page(1, Some(1), &[2])]
#[case::third_page(1, Some(2), &[3])]
#[case::last_page_is_short(2, Some(2), &[3])]
#[case::past_the_end(2, Some(3), &[])]
#[case::default_k(0, Some(1), &[2, 3])]
#[tokio::test]
async fn test_query_table_vector_search_with_offset(
    #[case] k: i32,
    #[case] offset: Option<i32>,
    #[case] expected: &[i32],
) {
    use arrow::array::AsArray;
    use arrow::datatypes::Int32Type;

    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;
    // The rows hold the first three unit vectors, so this query is nearest to id 1, then
    // to 2 and 3.
    let request = QueryTableRequest {
        id: Some(table_id),
        k,
        vector: Box::new(QueryTableRequestVector {
            single_vector: Some(vec![3.0, 2.0, 1.0, 0.0]),
            multi_vector: None,
        }),
        offset,
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();
    let reader = FileReader::try_new(Cursor::new(bytes.to_vec()), None).unwrap();
    let ids = reader
        .flat_map(|batch| {
            let batch = batch.unwrap();
            batch["id"].as_primitive::<Int32Type>().values().to_vec()
        })
        .collect::<Vec<_>>();
    assert_eq!(ids, expected);
}

#[tokio::test]
async fn test_query_table_multi_vector_batch_search() {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::Int32Type;

    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;
    let request = QueryTableRequest {
        id: Some(table_id),
        k: 2,
        vector: Box::new(lance_namespace::models::QueryTableRequestVector {
            single_vector: None,
            multi_vector: Some(vec![
                vec![1.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, 1.0, 0.0],
                vec![0.0, 1.0, 0.0, 0.0],
            ]),
        }),
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();
    let reader = FileReader::try_new(Cursor::new(bytes.to_vec()), None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let batch = arrow::compute::concat_batches(&batches[0].schema(), batches.iter()).unwrap();

    assert_eq!(batch.num_rows(), 6);
    let schema = batch.schema();
    let query_index_field = schema.field(0);
    assert_eq!(query_index_field.name(), "query_index");
    assert!(!query_index_field.is_nullable());
    let query_index = batch["query_index"].as_primitive::<Int32Type>();
    assert_eq!(query_index.null_count(), 0);
    assert_eq!(query_index.values().as_ref(), &[0, 0, 1, 1, 2, 2]);

    let ids = batch["id"].as_primitive::<Int32Type>();
    assert_eq!(ids.value(0), 1);
    assert_eq!(ids.value(2), 3);
    assert_eq!(ids.value(4), 2);
}

#[tokio::test]
async fn test_query_table_multi_vector_offset_boundary() {
    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;
    let vector = || {
        Box::new(lance_namespace::models::QueryTableRequestVector {
            single_vector: None,
            multi_vector: Some(vec![
                vec![1.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, 1.0, 0.0],
                vec![0.0, 1.0, 0.0, 0.0],
            ]),
        })
    };

    let request = QueryTableRequest {
        id: Some(table_id.clone()),
        k: 2,
        vector: vector(),
        offset: Some(0),
        ..Default::default()
    };
    let bytes = namespace.query_table(request).await.unwrap();
    let reader = FileReader::try_new(Cursor::new(bytes.to_vec()), None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let batch = arrow::compute::concat_batches(&batches[0].schema(), batches.iter()).unwrap();
    assert_eq!(batch.num_rows(), 6);

    let request = QueryTableRequest {
        id: Some(table_id.clone()),
        k: 2,
        vector: vector(),
        offset: Some(1),
        ..Default::default()
    };
    let query_error = namespace.query_table(request).await.unwrap_err();
    let analyze_error = namespace
        .analyze_table_query_plan(AnalyzeTableQueryPlanRequest {
            id: Some(table_id),
            k: 2,
            vector: vector(),
            offset: Some(1),
            ..Default::default()
        })
        .await
        .unwrap_err();
    for error in [query_error, analyze_error] {
        assert!(
            error
                .to_string()
                .contains("multi_vector batch search does not support offset > 0"),
            "{error}"
        );
        assert_eq!(mutation_error_code(error), ErrorCode::InvalidInput);
    }
}

#[tokio::test]
async fn test_query_table_multi_vector_batch_search_with_filter_and_prefilter() {
    use arrow::array::AsArray;
    use arrow::datatypes::Int32Type;

    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;
    let request = QueryTableRequest {
        id: Some(table_id),
        k: 1,
        vector: Box::new(lance_namespace::models::QueryTableRequestVector {
            single_vector: None,
            multi_vector: Some(vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]]),
        }),
        filter: Some("id = 3".to_string()),
        prefilter: Some(true),
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();
    let reader = FileReader::try_new(Cursor::new(bytes.to_vec()), None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let batch = arrow::compute::concat_batches(&batches[0].schema(), batches.iter()).unwrap();

    assert_eq!(batch.num_rows(), 2);
    let ids = batch["id"].as_primitive::<Int32Type>();
    assert_eq!(ids.values().as_ref(), &[3, 3]);
    let query_index = batch["query_index"].as_primitive::<Int32Type>();
    assert_eq!(query_index.values().as_ref(), &[0, 1]);
}

#[tokio::test]
async fn test_query_table_multi_vector_empty_result_keeps_query_index_schema() {
    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;
    let request = QueryTableRequest {
        id: Some(table_id),
        k: 2,
        vector: Box::new(lance_namespace::models::QueryTableRequestVector {
            single_vector: None,
            multi_vector: Some(vec![vec![1.0, 0.0, 0.0, 0.0]]),
        }),
        filter: Some("id > 99".to_string()),
        prefilter: Some(true),
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();
    let reader = FileReader::try_new(Cursor::new(bytes.to_vec()), None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let batch = arrow::compute::concat_batches(&batches[0].schema(), batches.iter()).unwrap();

    assert_eq!(batch.num_rows(), 0);
    let schema = batch.schema();
    let query_index_field = schema.field(0);
    assert_eq!(query_index_field.name(), "query_index");
    assert!(!query_index_field.is_nullable());
}

#[tokio::test]
async fn test_query_table_multi_vector_on_multivector_column() {
    use arrow::array::{Array, FixedSizeListBuilder, Float32Builder, Int32Array, ListBuilder};
    use arrow::datatypes::{DataType, Field, Schema as ArrowSchema};

    let (namespace, temp_dir) = create_test_namespace().await;

    let mut builder = ListBuilder::new(FixedSizeListBuilder::new(Float32Builder::new(), 2));
    for row in [
        vec![[1.0, 0.0], [0.0, 1.0]],
        vec![[5.0, 5.0]],
        vec![[-1.0, 0.0], [0.0, -1.0]],
    ] {
        for vector in row {
            builder.values().values().append_slice(&vector);
            builder.values().append(true);
        }
        builder.append(true);
    }
    let vectors = builder.finish();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("vector", vectors.data_type().clone(), true),
    ]));
    let batch = arrow::record_batch::RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3])), Arc::new(vectors)],
    )
    .unwrap();
    let table_uri = format!("{}/multivec.lance", temp_dir.to_str().unwrap());
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    Dataset::write(reader, &table_uri, None).await.unwrap();

    let request = QueryTableRequest {
        id: Some(vec!["multivec".to_string()]),
        k: 1,
        vector: Box::new(lance_namespace::models::QueryTableRequestVector {
            single_vector: None,
            multi_vector: Some(vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
        }),
        distance_type: Some("cosine".to_string()),
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();
    let reader = FileReader::try_new(Cursor::new(bytes.to_vec()), None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let batch = arrow::compute::concat_batches(&batches[0].schema(), batches.iter()).unwrap();

    assert!(batch.column_by_name("query_index").is_none());
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(
        batch["id"]
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .value(0),
        1
    );
}

/// Request vectors are always `f32`, and uint8 and int8 vector columns are searched with
/// integer queries.
#[rstest]
#[case::uint8(arrow::datatypes::DataType::UInt8, None, vec![255.0, 1.0], vec![(3, 0.0), (1, 8.0)])]
#[case::int8(arrow::datatypes::DataType::Int8, Some("l2"), vec![-3.0, 1.0], vec![(2, 1.0), (1, 9.0)])]
#[tokio::test]
async fn test_query_table_searches_integer_vectors(
    #[case] element_type: arrow::datatypes::DataType,
    #[case] distance_type: Option<&str>,
    #[case] query: Vec<f32>,
    #[case] expected: Vec<(i32, f32)>,
) {
    use arrow::array::{AsArray, Int8Array, UInt8Array};
    use arrow::datatypes::{DataType, Field, Int32Type};

    // uint8 rows: [0, 1], [1, 254], [255, 1]. int8 rows: [0, 1], [-3, 2], [100, -128].
    let values: ArrayRef = match element_type {
        DataType::UInt8 => Arc::new(UInt8Array::from(vec![0, 1, 1, 254, 255, 1])),
        _ => Arc::new(Int8Array::from(vec![0, 1, -3, 2, 100, -128])),
    };
    let vectors = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", element_type, true)),
        2,
        values,
        None,
    )
    .unwrap();
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef),
        ("vector", Arc::new(vectors) as ArrayRef),
    ])
    .unwrap();

    let (namespace, temp_dir) = create_test_namespace().await;
    let table_uri = format!("{}/ints.lance", temp_dir.to_str().unwrap());
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    Dataset::write(reader, &table_uri, None).await.unwrap();

    let request = |single_vector, multi_vector| QueryTableRequest {
        id: Some(vec!["ints".to_string()]),
        k: 2,
        vector: Box::new(QueryTableRequestVector {
            single_vector,
            multi_vector,
        }),
        distance_type: distance_type.map(str::to_string),
        ..Default::default()
    };
    let hits = async |request: QueryTableRequest| {
        let bytes = namespace.query_table(request).await.unwrap();
        let reader = FileReader::try_new(Cursor::new(bytes.to_vec()), None).unwrap();
        let mut hits = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            let ids = batch["id"].as_primitive::<Int32Type>();
            let distances = batch["_distance"].as_primitive::<Float32Type>();
            hits.extend(
                ids.values()
                    .iter()
                    .copied()
                    .zip(distances.values().iter().copied()),
            );
        }
        hits
    };

    assert_eq!(hits(request(Some(query.clone()), None)).await, expected);
    let batch_hits = hits(request(None, Some(vec![query.clone(), query]))).await;
    assert_eq!(batch_hits, [expected.clone(), expected].concat());

    // Rounding or wrapping these would search for a different vector.
    for invalid in [0.5, 256.0, -129.0, f32::NAN] {
        let err = namespace
            .query_table(request(Some(vec![invalid, 1.0]), None))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("query value"), "{err}");
        assert_eq!(mutation_error_code(err), ErrorCode::InvalidInput);
    }
}

#[rstest]
#[case::ragged_rows(
    None,
    Some(vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0]]),
    "row 0 has 4 values but row 1 has 2"
)]
#[case::empty_row(
    None,
    Some(vec![vec![1.0, 0.0, 0.0, 0.0], vec![]]),
    "multi_vector row 1 is empty"
)]
#[case::empty_first_row(
    None,
    Some(vec![vec![], vec![1.0, 0.0, 0.0, 0.0]]),
    "multi_vector row 0 is empty"
)]
#[case::single_and_multi(
    Some(vec![1.0, 0.0, 0.0, 0.0]),
    Some(vec![vec![1.0, 0.0, 0.0, 0.0]]),
    "provide either single_vector or multi_vector, not both"
)]
#[tokio::test]
async fn test_query_table_rejects_invalid_query_vectors(
    #[case] single_vector: Option<Vec<f32>>,
    #[case] multi_vector: Option<Vec<Vec<f32>>>,
    #[case] expected: &str,
) {
    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;
    let request = QueryTableRequest {
        id: Some(table_id),
        k: 2,
        vector: Box::new(lance_namespace::models::QueryTableRequestVector {
            single_vector,
            multi_vector,
        }),
        ..Default::default()
    };

    let err = namespace.query_table(request).await.unwrap_err();
    let lance_core::Error::Namespace { source, .. } = &err else {
        panic!("expected a Namespace error, got: {}", err);
    };
    let ns_err = source
        .downcast_ref::<NamespaceError>()
        .expect("expected a NamespaceError source");
    assert_eq!(ns_err.code(), ErrorCode::InvalidInput);
    assert!(
        err.to_string().contains(expected),
        "unexpected error: {}",
        err
    );
}

#[tokio::test]
async fn test_explain_table_query_plan_multi_vector() {
    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;
    let query = QueryTableRequest {
        k: 2,
        vector: Box::new(lance_namespace::models::QueryTableRequestVector {
            single_vector: None,
            multi_vector: Some(vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]]),
        }),
        ..Default::default()
    };
    let mut request = ExplainTableQueryPlanRequest::new(query);
    request.id = Some(table_id);

    let plan = namespace.explain_table_query_plan(request).await.unwrap();
    assert!(plan.contains("query_index"), "unexpected plan: {}", plan);

    let query = QueryTableRequest {
        k: 2,
        vector: Box::new(lance_namespace::models::QueryTableRequestVector {
            single_vector: None,
            multi_vector: Some(vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]]),
        }),
        offset: Some(1),
        ..Default::default()
    };
    let mut request = ExplainTableQueryPlanRequest::new(query);
    request.id = Some(vec!["vector_table".to_string()]);
    let err = namespace
        .explain_table_query_plan(request)
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("multi_vector batch search does not support offset > 0"),
        "unexpected error: {}",
        err
    );
}

#[tokio::test]
async fn test_query_table_vector_search_with_distance_type() {
    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;

    let vector = Box::new(lance_namespace::models::QueryTableRequestVector {
        single_vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        multi_vector: None,
    });

    let request = QueryTableRequest {
        id: Some(table_id),
        k: 3,
        vector,
        filter: None,
        offset: None,
        version: None,
        distance_type: Some("cosine".to_string()),
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();

    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 3);
}

#[tokio::test]
async fn test_query_table_vector_search_with_filter() {
    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;

    let vector = Box::new(lance_namespace::models::QueryTableRequestVector {
        single_vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        multi_vector: None,
    });

    let request = QueryTableRequest {
        id: Some(table_id),
        k: 10,
        vector,
        filter: Some("id <= 2".to_string()),
        offset: None,
        version: None,
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();

    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert!(total_rows <= 2);
}

#[tokio::test]
async fn test_query_table_vector_search_with_nprobes_and_refine() {
    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;

    let vector = Box::new(lance_namespace::models::QueryTableRequestVector {
        single_vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
        multi_vector: None,
    });

    let request = QueryTableRequest {
        id: Some(table_id),
        k: 2,
        vector,
        filter: None,
        offset: None,
        version: None,
        nprobes: Some(1),
        refine_factor: Some(1),
        prefilter: Some(true),
        ..Default::default()
    };

    let bytes = namespace.query_table(request).await.unwrap();

    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 2);
}

#[rstest]
#[case::ef(Some(-1), None, "ef must be non-negative, got -1")]
#[case::refine_factor(None, Some(-2), "refine_factor must be non-negative, got -2")]
#[tokio::test]
async fn test_query_plan_rejects_negative_vector_search_parameters(
    #[case] ef: Option<i32>,
    #[case] refine_factor: Option<i32>,
    #[case] expected_message: &str,
) {
    let (namespace, _temp_dir, table_id) = create_ns_with_vector_table().await;
    let query = QueryTableRequest {
        id: Some(table_id.clone()),
        vector: Box::new(QueryTableRequestVector {
            single_vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            multi_vector: None,
        }),
        k: 2,
        ef,
        refine_factor,
        ..Default::default()
    };
    let analyze = AnalyzeTableQueryPlanRequest {
        id: query.id.clone(),
        vector: query.vector.clone(),
        k: query.k,
        ef,
        refine_factor,
        ..Default::default()
    };
    let mut explain = ExplainTableQueryPlanRequest::new(query.clone());
    explain.id = Some(table_id);

    for (endpoint, result) in [
        (
            "query_table",
            namespace.query_table(query).await.map(|_| ()),
        ),
        (
            "explain_table_query_plan",
            namespace
                .explain_table_query_plan(explain)
                .await
                .map(|_| ()),
        ),
        (
            "analyze_table_query_plan",
            namespace
                .analyze_table_query_plan(analyze)
                .await
                .map(|_| ()),
        ),
    ] {
        let error = result.expect_err(endpoint);
        assert!(
            error.to_string().contains(expected_message),
            "{endpoint}: {error}"
        );
        assert_eq!(
            mutation_error_code(error),
            ErrorCode::InvalidInput,
            "{endpoint}"
        );
    }
}

#[tokio::test]
async fn test_explain_vector_probe_fields_are_applied_independently() {
    let (namespace, temp_dir, table_id) = create_ns_with_vector_table().await;
    let table_uri = format!("{}/vector_table.lance", temp_dir.to_str().unwrap());
    let mut dataset = Dataset::open(&table_uri).await.unwrap();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".to_string()),
            &VectorIndexParams::ivf_flat(1, MetricType::L2),
            false,
        )
        .await
        .unwrap();
    let vector = || {
        Box::new(lance_namespace::models::QueryTableRequestVector {
            single_vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
            multi_vector: None,
        })
    };

    let query = QueryTableRequest {
        id: None,
        k: 2,
        vector: vector(),
        nprobes: Some(20),
        minimum_nprobes: Some(3),
        maximum_nprobes: Some(10),
        ..Default::default()
    };
    let mut request = ExplainTableQueryPlanRequest::new(query);
    request.id = Some(table_id.clone());

    let plan = namespace.explain_table_query_plan(request).await.unwrap();
    assert!(plan.contains("minimum_nprobes=3"), "{plan}");
    assert!(plan.contains("maximum_nprobes=Some(10)"), "{plan}");

    let query = QueryTableRequest {
        id: None,
        k: 2,
        vector: vector(),
        nprobes: Some(20),
        ..Default::default()
    };
    let mut request = ExplainTableQueryPlanRequest::new(query);
    request.id = Some(table_id.clone());

    let plan = namespace.explain_table_query_plan(request).await.unwrap();
    assert!(plan.contains("minimum_nprobes=20"), "{plan}");
    assert!(plan.contains("maximum_nprobes=Some(20)"), "{plan}");

    let query = QueryTableRequest {
        id: None,
        k: 2,
        vector: vector(),
        nprobes: Some(1),
        maximum_nprobes: Some(0),
        ..Default::default()
    };
    let mut request = ExplainTableQueryPlanRequest::new(query);
    request.id = Some(table_id.clone());

    let plan = namespace.explain_table_query_plan(request).await.unwrap();
    assert!(plan.contains("minimum_nprobes=1"), "{plan}");
    assert!(plan.contains("maximum_nprobes=None"), "{plan}");

    let request = QueryTableRequest {
        id: Some(table_id.clone()),
        k: 2,
        vector: vector(),
        nprobes: Some(1),
        maximum_nprobes: Some(0),
        ..Default::default()
    };
    let bytes = namespace.query_table(request).await.unwrap();
    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let total_rows: usize = reader.map(|batch| batch.unwrap().num_rows()).sum();
    assert_eq!(total_rows, 2);

    let query = QueryTableRequest {
        id: None,
        k: 2,
        vector: vector(),
        nprobes: Some(-1),
        ..Default::default()
    };
    let mut request = ExplainTableQueryPlanRequest::new(query);
    request.id = Some(table_id);

    let err = namespace
        .explain_table_query_plan(request)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("nprobes must be non-negative"));
}

#[tokio::test]
async fn test_namespace_id() {
    let (namespace, _temp_dir) = create_test_namespace().await;
    let id = namespace.namespace_id();
    assert!(id.contains("DirectoryNamespace"));
    assert!(id.contains("root"));
}

#[tokio::test]
async fn test_query_table_empty_table() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    // Create table with empty IPC data (schema only, no rows)
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut create_request = CreateTableRequest::new();
    create_request.id = Some(vec!["empty_table".to_string()]);
    namespace
        .create_table(create_request, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Query the empty table — should hit the "no batches" else branch
    let vector = Box::new(lance_namespace::models::QueryTableRequestVector {
        single_vector: None,
        multi_vector: None,
    });
    let request = QueryTableRequest {
        id: Some(vec!["empty_table".to_string()]),
        k: 10,
        vector,
        ..Default::default()
    };
    let bytes = namespace.query_table(request).await.unwrap();

    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = reader.collect::<std::result::Result<Vec<_>, _>>().unwrap();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 0, "empty table should yield no rows");
}

#[tokio::test]
async fn test_query_table_with_plain_filter_no_vector() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    // Query with filter but no vector (plain scan path + filter)
    let vector = Box::new(lance_namespace::models::QueryTableRequestVector {
        single_vector: None,
        multi_vector: None,
    });
    let request = QueryTableRequest {
        id: Some(table_id),
        k: 0,
        vector,
        filter: Some("id > 1".to_string()),
        ..Default::default()
    };
    let bytes = namespace.query_table(request).await.unwrap();

    let cursor = Cursor::new(bytes.to_vec());
    let reader = FileReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = reader.into_iter().map(|b| b.unwrap()).collect();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert!(total_rows > 0);
    assert!(total_rows < 3);
}

// ---------------------- update_table / delete_from_table ----------------------

#[tokio::test]
async fn test_update_full_table() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    // Capture base version so we can assert the update bumped it.
    let base_version = open_dataset(&namespace, &table_id[0])
        .await
        .version()
        .version;

    let request = UpdateTableRequest {
        id: Some(table_id.clone()),
        updates: vec![vec!["name".to_string(), "'updated'".to_string()]],
        predicate: None,
        ..Default::default()
    };

    let response = namespace.update_table(request).await.unwrap();
    assert_eq!(response.updated_rows, 3);
    assert!(response.version as u64 > base_version);

    // Validate that all rows now carry the new value.
    let count_req = CountTableRowsRequest {
        id: Some(table_id),
        version: None,
        predicate: Some("name = 'updated'".to_string()),
        ..Default::default()
    };
    assert_eq!(namespace.count_table_rows(count_req).await.unwrap(), 3);
}

#[tokio::test]
async fn test_update_with_predicate() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let request = UpdateTableRequest {
        id: Some(table_id.clone()),
        updates: vec![vec!["name".to_string(), "'matched'".to_string()]],
        predicate: Some("id > 1".to_string()),
        ..Default::default()
    };

    let response = namespace.update_table(request).await.unwrap();
    assert_eq!(response.updated_rows, 2);

    // Rows that did not match the predicate must remain unchanged.
    let untouched = CountTableRowsRequest {
        id: Some(table_id.clone()),
        version: None,
        predicate: Some("name = 'Alice'".to_string()),
        ..Default::default()
    };
    assert_eq!(namespace.count_table_rows(untouched).await.unwrap(), 1);

    let touched = CountTableRowsRequest {
        id: Some(table_id),
        version: None,
        predicate: Some("name = 'matched'".to_string()),
        ..Default::default()
    };
    assert_eq!(namespace.count_table_rows(touched).await.unwrap(), 2);
}

#[tokio::test]
async fn test_update_invalid_expression_returns_invalid_input() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let request = UpdateTableRequest {
        id: Some(table_id),
        // Reference an unknown column on the right-hand side.
        updates: vec![vec!["name".to_string(), "no_such_column + 1".to_string()]],
        predicate: None,
        ..Default::default()
    };

    let err = namespace.update_table(request).await.unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Invalid input"),
        "expected Invalid input error, got: {}",
        msg
    );
}

#[tokio::test]
async fn test_update_rejects_duplicate_columns() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let request = UpdateTableRequest {
        id: Some(table_id),
        updates: vec![
            vec!["name".to_string(), "'a'".to_string()],
            vec!["name".to_string(), "'b'".to_string()],
        ],
        predicate: None,
        ..Default::default()
    };

    let err = namespace.update_table(request).await.unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Invalid input") && msg.contains("more than once"),
        "expected duplicate column InvalidInput error, got: {}",
        msg
    );
}

#[tokio::test]
async fn test_delete_with_predicate() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let request = DeleteFromTableRequest {
        id: Some(table_id.clone()),
        predicate: "id > 1".to_string(),
        ..Default::default()
    };

    let response = namespace.delete_from_table(request).await.unwrap();
    assert!(response.version.is_some());

    let count_req = CountTableRowsRequest {
        id: Some(table_id),
        version: None,
        predicate: None,
        ..Default::default()
    };
    // Original rows = 3; after deleting `id > 1` only row id=1 remains.
    assert_eq!(namespace.count_table_rows(count_req).await.unwrap(), 1);
}

#[tokio::test]
async fn test_delete_empty_predicate_returns_invalid_input() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    let request = DeleteFromTableRequest {
        id: Some(table_id),
        predicate: "   ".to_string(),
        ..Default::default()
    };

    let err = namespace.delete_from_table(request).await.unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Invalid input") && msg.contains("non-empty predicate"),
        "expected non-empty predicate InvalidInput error, got: {}",
        msg
    );
}

#[tokio::test]
async fn test_delete_table_not_found() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    let request = DeleteFromTableRequest {
        id: Some(vec!["does_not_exist".to_string()]),
        predicate: "id = 1".to_string(),
        ..Default::default()
    };

    let err = namespace.delete_from_table(request).await.unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Table not found"),
        "expected TableNotFound for missing table, got: {}",
        msg
    );
}

#[tokio::test]
async fn test_delete_invalid_predicate_returns_invalid_input() {
    let (namespace, _temp_dir, table_id) = create_ns_with_table().await;

    // A predicate referencing a column that does not exist reaches `Dataset::delete`
    // and surfaces as `Error::InvalidInput`, which must map to `InvalidInput` rather
    // than a generic `Internal`.
    let request = DeleteFromTableRequest {
        id: Some(table_id),
        predicate: "no_such_column = 1".to_string(),
        ..Default::default()
    };

    let err = namespace.delete_from_table(request).await.unwrap_err();
    let lance_core::Error::Namespace { source, .. } = &err else {
        panic!("expected a Namespace error, got: {}", err);
    };
    let ns_err = source
        .downcast_ref::<NamespaceError>()
        .expect("expected a NamespaceError source");
    assert_eq!(
        ns_err.code(),
        lance_namespace::ErrorCode::InvalidInput,
        "expected InvalidInput for an invalid delete predicate, got: {}",
        err
    );
}
