// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow_array::{Int32Array, record_batch};
use futures::TryStreamExt;
use lance_core::Error;
use lance_io::storage::{
    BackendWrapper, Metadata, Path, ReadOptions, ReadResponse, Result as StorageResult,
    StatOptions, StorageBackend, StorageWriter, WriteCondition, WritePayload,
};
use lance_io::storage::{StorageOptionsAccessor, StorageParams};
use lance_io::utils::testing::{CountingBackend, memory_backend};
use lance_table::io::commit::ManifestNamingScheme;
use tokio::sync::Notify;

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::transaction::Transaction;
use crate::dataset::{CommitBuilder, InsertBuilder, WriteMode, WriteParams};
use crate::session::Session;

const DATASET: &str = "s3://example-bucket/table";

#[derive(Debug, Default)]
struct ListPause {
    first_page_ready: Notify,
    release: Notify,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ListRequest {
    max_keys: Option<usize>,
    continued: bool,
}

const FIRST_PAGE: ListRequest = ListRequest {
    max_keys: Some(2),
    continued: false,
};
const CATCH_UP_PAGE: ListRequest = ListRequest {
    max_keys: Some(32),
    continued: false,
};
const CONTINUATION: ListRequest = ListRequest {
    max_keys: None,
    continued: true,
};

// The native S3 provider owns the pagination capability. Replace both of its
// APIs with an in-memory fixture so the tests use the normal Lance entry points.
#[derive(Debug, Clone)]
struct PaginatedS3 {
    objects: Arc<dyn StorageBackend>,
    requests: Arc<Mutex<Vec<ListRequest>>>,
    ordinary_lists: Arc<AtomicUsize>,
    pause_next: Arc<Mutex<Option<Arc<ListPause>>>>,
    disable_pagination: bool,
    page_cap: usize,
}

impl Default for PaginatedS3 {
    fn default() -> Self {
        Self {
            objects: memory_backend(),
            requests: Arc::new(Mutex::new(Vec::new())),
            ordinary_lists: Arc::new(AtomicUsize::new(0)),
            pause_next: Arc::new(Mutex::new(None)),
            disable_pagination: false,
            // Low enough to exercise more than one continuation.
            page_cap: 3,
        }
    }
}

impl std::fmt::Display for PaginatedS3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PaginatedS3({})", self.objects)
    }
}

impl BackendWrapper for PaginatedS3 {
    fn wrap(
        &self,
        _store_prefix: &str,
        _store: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(self.clone())
    }
}

#[lance_derive::async_trait]
impl StorageBackend for PaginatedS3 {
    fn capabilities(&self) -> lance_io::storage::Capabilities {
        lance_io::storage::Capabilities {
            ordered_list: true,
            pagination: if self.disable_pagination {
                lance_io::storage::Pagination::Stream
            } else {
                lance_io::storage::Pagination::Resizable
            },
            ..Default::default()
        }
    }
    async fn write(
        &self,
        location: &Path,
        payload: WritePayload,
        opts: WriteCondition,
    ) -> StorageResult<Option<String>> {
        self.objects.write(location, payload, opts).await
    }
    async fn writer(
        &self,
        location: &Path,
        opts: WriteCondition,
    ) -> StorageResult<Box<dyn StorageWriter>> {
        self.objects.writer(location, opts).await
    }
    async fn stat(&self, location: &Path, options: StatOptions) -> StorageResult<Metadata> {
        self.objects.stat(location, options).await
    }
    async fn read(&self, location: &Path, options: ReadOptions) -> StorageResult<ReadResponse> {
        self.objects.read(location, options).await
    }
    async fn delete(
        &self,
        targets: &[lance_io::storage::DeleteTarget],
    ) -> lance_io::storage::Result<lance_io::storage::DeleteReport> {
        self.objects.delete(targets).await
    }
    fn list(
        &self,
        req: lance_io::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ListPage>>
    {
        use futures::StreamExt;
        use lance_io::storage::{ListEntry, ListPage};
        if req.limit.is_none() && req.page_token.is_none() {
            return CountingBackend::new(self.objects.clone(), self.ordinary_lists.clone())
                .list(req);
        }
        let store = self.clone();
        futures::stream::once(async move {
            assert_eq!(req.prefix.as_deref(), Some("table/_versions/"));
            assert!(!store.disable_pagination);
            let max_keys = req.limit.map(|v| v.get() as usize);
            store.requests.lock().unwrap().push(ListRequest {
                max_keys,
                continued: req.page_token.is_some(),
            });
            let mut objects = store
                .objects
                .list(lance_io::storage::ListRequest {
                    prefix: Some("table/_versions".into()),
                    ..Default::default()
                })
                .try_fold(Vec::new(), |mut objects, page| async move {
                    objects.extend(page.entries.into_iter().filter_map(|e| match e {
                        ListEntry::Object { meta, .. } => Some(meta),
                        _ => None,
                    }));
                    Ok(objects)
                })
                .await?;
            objects.sort_by(|a, b| a.location.cmp(&b.location));
            if let Some(token) = req.page_token {
                objects.retain(|m| m.location.as_ref() > token.as_str());
            }
            let limit = max_keys.unwrap_or(store.page_cap).min(store.page_cap);
            let next_token =
                (objects.len() > limit).then(|| objects[limit - 1].location.to_string());
            let pause = store.pause_next.lock().unwrap().take();
            if let Some(pause) = pause {
                pause.first_page_ready.notify_one();
                pause.release.notified().await;
            }
            Ok(ListPage {
                entries: objects
                    .into_iter()
                    .take(limit)
                    .map(|meta| ListEntry::Object {
                        meta,
                        raw_key: None,
                    })
                    .collect(),
                next_token,
            })
        })
        .boxed()
    }
    async fn copy(&self, from: &Path, to: &Path, opts: WriteCondition) -> StorageResult<()> {
        self.objects.copy(from, to, opts).await
    }
    async fn rename(&self, from: &Path, to: &Path, opts: WriteCondition) -> StorageResult<()> {
        self.objects.rename(from, to, opts).await
    }
}

impl PaginatedS3 {
    fn params(&self) -> StorageParams {
        let options = [
            ("aws_region", "us-east-1"),
            ("aws_endpoint", "http://127.0.0.1:1"),
            ("aws_allow_http", "true"),
            ("aws_access_key_id", "test"),
            ("aws_secret_access_key", "test"),
            ("use_opendal", "false"),
        ];
        StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options
                    .into_iter()
                    .map(|(key, val)| (key.into(), val.into()))
                    .collect(),
            ))),
            backend_wrappers: vec![Arc::new(self.clone())],
            ..Default::default()
        }
    }

    fn take_requests(&self) -> Vec<ListRequest> {
        std::mem::take(&mut *self.requests.lock().unwrap())
    }
}

async fn create(store: &PaginatedS3, naming: ManifestNamingScheme) -> Dataset {
    let params = WriteParams {
        session: Some(Arc::new(Session::default())),
        store_params: Some(store.params()),
        enable_v2_manifest_paths: naming == ManifestNamingScheme::V2,
        ..Default::default()
    };
    let batch = record_batch!(("value", Int32, [1])).unwrap();
    InsertBuilder::new(DATASET)
        .with_params(&params)
        .execute(vec![batch])
        .await
        .unwrap()
}

async fn write(dataset: &Dataset, value: i32, mode: WriteMode) -> Dataset {
    let params = WriteParams {
        mode,
        ..Default::default()
    };
    let batch = record_batch!(("value", Int32, [value])).unwrap();
    InsertBuilder::new(Arc::new(dataset.clone()))
        .with_params(&params)
        .execute(vec![batch])
        .await
        .unwrap()
}

async fn stage(dataset: Arc<Dataset>, value: i32) -> Transaction {
    let params = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    let batch = record_batch!(("value", Int32, [value])).unwrap();
    InsertBuilder::new(dataset)
        .with_params(&params)
        .execute_uncommitted(vec![batch])
        .await
        .unwrap()
}

async fn reopen(store: &PaginatedS3) -> Dataset {
    DatasetBuilder::from_uri(DATASET)
        .with_store_params(store.params())
        .load()
        .await
        .unwrap()
}

async fn read_values(dataset: &Dataset) -> Vec<i32> {
    let batch = dataset.scan().try_into_batch().await.unwrap();
    batch["value"]
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec()
}

#[rstest::rstest]
#[case::paginated(false)]
#[case::wrapper_without_pagination(true)]
#[tokio::test]
async fn test_ordered_manifest_probes_continue_past_filtered_keys_and_check_history(
    #[case] disable_pagination: bool,
) {
    let store = PaginatedS3 {
        disable_pagination,
        ..Default::default()
    };
    let first = Arc::new(create(&store, ManifestNamingScheme::V2).await);
    let stale = stage(first.clone(), 90).await;
    let second = write(&first, 2, WriteMode::Append).await;
    let third = write(&second, 3, WriteMode::Overwrite).await;
    let mut head = third;
    for value in 4..7 {
        head = write(&head, value, WriteMode::Append).await;
    }
    store.take_requests();
    let head = write(&head, 7, WriteMode::Append).await;
    assert_eq!(head.version_id(), 7);
    let append_requests = store.take_requests();
    let latest = reopen(&store).await;
    assert_eq!(latest.version_id(), 7);
    let open_requests = store.take_requests();
    if disable_pagination {
        assert!(append_requests.is_empty() && open_requests.is_empty());
    } else {
        assert_eq!(append_requests, [CATCH_UP_PAGE]);
        assert_eq!(open_requests, [FIRST_PAGE]);
    }
    let io = head.storage(None).await.unwrap();
    for marker in ["0000-staging", "0001-filtered"] {
        io.put(&head.versions_dir().join(marker), b"ignored".as_slice())
            .await
            .unwrap();
    }

    store.take_requests();
    let latest = reopen(&store).await;
    assert_eq!(latest.version_id(), 7);
    assert_eq!(
        latest.manifest_location().naming_scheme,
        ManifestNamingScheme::V2
    );
    let open_requests = store.take_requests();
    if disable_pagination {
        assert!(open_requests.is_empty());
    } else {
        assert_eq!(open_requests, [FIRST_PAGE, CONTINUATION]);
    }
    assert_eq!(latest.versions().await.unwrap().len(), 7);
    assert!(store.take_requests().is_empty());

    let err = CommitBuilder::new(first).execute(stale).await.unwrap_err();
    assert!(matches!(err, Error::IncompatibleTransaction { .. }));
    assert!(err.to_string().contains("Overwrite at version 3"), "{err}");
    let commit_requests = store.take_requests();
    if disable_pagination {
        assert!(commit_requests.is_empty());
    } else {
        assert_eq!(commit_requests, [CATCH_UP_PAGE, CONTINUATION, CONTINUATION]);
    }
    let latest = reopen(&store).await;
    assert_eq!(latest.version_id(), 7);
    assert_eq!(read_values(&latest).await, [3, 4, 5, 6, 7]);
}

#[tokio::test]
async fn test_commit_lists_the_versions_it_missed_in_one_request() {
    let store = PaginatedS3 {
        page_cap: 1_000,
        ..Default::default()
    };
    let first = Arc::new(create(&store, ManifestNamingScheme::V2).await);
    let stale = stage(first.clone(), 90).await;
    let mut head = first.as_ref().clone();
    for value in 2..=12 {
        head = write(&head, value, WriteMode::Append).await;
    }
    store.take_requests();
    let committed = CommitBuilder::new(first).execute(stale).await.unwrap();
    assert_eq!(committed.version_id(), 13);
    assert_eq!(store.take_requests(), [CATCH_UP_PAGE]);
}

#[tokio::test]
async fn test_v1_discovery_restarts_listing_to_check_intervening_overwrite() {
    let store = PaginatedS3::default();
    let naming = ManifestNamingScheme::V1;
    let mut head = create(&store, naming).await;
    for value in 2..=18 {
        head = write(&head, value, WriteMode::Append).await;
    }
    assert_eq!(head.version_id(), 18);
    assert_eq!(head.manifest_location().naming_scheme, naming);

    // Model a history retained by cleanup with older pinned snapshots.
    let base = Path::from("table");
    for version in 1..18 {
        if !matches!(version, 2 | 3) {
            store
                .objects
                .delete(&[lance_io::storage::DeleteTarget::Object(
                    naming.manifest_path(&base, version).clone(),
                )])
                .await
                .unwrap();
        }
    }

    let head = Arc::new(head);
    let stale = stage(head.clone(), 90).await;
    store.take_requests();
    let pause = Arc::new(ListPause::default());
    *store.pause_next.lock().unwrap() = Some(pause.clone());
    let (stale_result, newer) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(CommitBuilder::new(head.clone()).execute(stale), async {
            pause.first_page_ready.notified().await;
            // v19 sorts before 2.manifest, while v20 sorts after it. An old
            // cursor can thus see v20 while missing the incompatible v19.
            let overwrite = write(&head, 19, WriteMode::Overwrite).await;
            let newer = write(&overwrite, 20, WriteMode::Append).await;
            pause.release.notify_one();
            newer
        })
    })
    .await
    .expect("the newer writer must publish both V1 versions before the stale writer resumes");
    assert_eq!(newer.version_id(), 20);
    let error =
        stale_result.expect_err("the incompatible V1 overwrite must fence the stale append");
    assert!(matches!(error, Error::IncompatibleTransaction { .. }));
    assert!(
        error.to_string().contains("Overwrite at version 19"),
        "{error}"
    );
    let bounded_requests = store.take_requests();
    assert!(!bounded_requests.is_empty());
    assert!(
        bounded_requests
            .iter()
            .all(|request| *request == CATCH_UP_PAGE)
    );

    let ordinary_lists = store.ordinary_lists.load(Ordering::Relaxed);
    let latest = reopen(&store).await;
    assert_eq!(latest.version_id(), 20);
    assert_eq!(read_values(&latest).await, [19, 20]);
    assert_eq!(store.take_requests(), [FIRST_PAGE]);
    assert!(store.ordinary_lists.load(Ordering::Relaxed) > ordinary_lists);
}

#[rstest::rstest]
#[case::compatible(WriteMode::Append)]
#[case::incompatible(WriteMode::Overwrite)]
#[tokio::test]
async fn test_ordered_manifest_commit_rechecks_a_version_published_between_pages(
    #[case] mode: WriteMode,
) {
    let store = PaginatedS3::default();
    let first = Arc::new(create(&store, ManifestNamingScheme::V2).await);
    let stale = stage(first.clone(), 90).await;
    let mut head = first.as_ref().clone();
    for value in 2..=5 {
        head = write(&head, value, WriteMode::Append).await;
    }
    let pause = Arc::new(ListPause::default());
    *store.pause_next.lock().unwrap() = Some(pause.clone());
    let (stale_result, newer) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(CommitBuilder::new(first).execute(stale), async {
            pause.first_page_ready.notified().await;
            let newer = write(&head, 6, mode).await;
            pause.release.notify_one();
            newer
        })
    })
    .await
    .expect("the newer writer must publish while the stale writer is between pages");
    assert_eq!(newer.version_id(), 6);
    let readback = reopen(&store).await;
    if matches!(mode, WriteMode::Overwrite) {
        let err = stale_result.unwrap_err();
        assert!(matches!(err, Error::IncompatibleTransaction { .. }));
        assert!(err.to_string().contains("Overwrite at version 6"), "{err}");
        assert_eq!(readback.version_id(), 6);
        assert_eq!(read_values(&readback).await, [6]);
    } else {
        assert_eq!(stale_result.unwrap().version_id(), 7);
        assert_eq!(readback.version_id(), 7);
        assert_eq!(read_values(&readback).await, [1, 2, 3, 4, 5, 6, 90]);
    }
}
