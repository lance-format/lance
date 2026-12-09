// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::commit::{CommitLifecycleHook, ManifestPublication};
use crate::{InsertBuilder, WriteParams};
use lance_table::format::{BasePath, pb};
use prost::Message;
use std::sync::{Mutex, mpsc};
use tokio::sync::oneshot;

pub(super) struct PauseNewHistory {
    barrier: Mutex<Option<(oneshot::Sender<()>, mpsc::Receiver<()>)>>,
}

impl PauseNewHistory {
    pub(super) fn new() -> (Arc<Self>, oneshot::Receiver<()>, mpsc::Sender<()>) {
        let (reached, wait_for_create) = oneshot::channel();
        let (resume, wait_for_resume) = mpsc::channel();
        (
            Arc::new(Self {
                barrier: Mutex::new(Some((reached, wait_for_resume))),
            }),
            wait_for_create,
            resume,
        )
    }

    pub(super) fn pause(&self) {
        let barrier = self.barrier.lock().unwrap().take();
        if let Some((reached, resume)) = barrier {
            reached.send(()).unwrap();
            resume.recv_timeout(Duration::from_secs(15)).unwrap();
        }
    }
}

#[async_trait::async_trait]
impl CommitLifecycleHook for PauseNewHistory {
    async fn copy_managed_blobs(
        &self,
        _source: Table,
        _destination_store: &ObjectStore,
        _destination_base: &Path,
        _destination_uri: &str,
        _manifest: &mut Manifest,
    ) -> lance_core::Result<()> {
        unreachable!("this fixture does not copy blobs")
    }

    async fn after_commit(&self, _table: &Table, _manifest: &Manifest) {}

    fn timestamp_nanos(&self) -> u128 {
        self.pause();
        1
    }
}

pub(super) fn initial_batch(value: i32) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "value",
        DataType::Int32,
        false,
    )]));
    RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![value]))]).unwrap()
}

pub(super) fn create_local(
    uri: &str,
    use_v2: bool,
    value: i32,
    hook: Arc<PauseNewHistory>,
) -> tokio::task::JoinHandle<lance_core::Result<Table>> {
    let uri = uri.to_owned();
    tokio::spawn(async move {
        InsertBuilder::new(uri.as_str())
            .with_params(&WriteParams {
                enable_v2_manifest_paths: use_v2,
                ..Default::default()
            })
            .with_lifecycle_hook(hook)
            .execute(vec![initial_batch(value)])
            .await
    })
}

#[rstest::rstest]
#[case::mixed_v1_first(false, true)]
#[case::mixed_v2_first(true, false)]
#[case::v1_only(false, false)]
#[case::v2_only(true, true)]
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn local_initial_create_has_one_winner(#[case] winner_v2: bool, #[case] loser_v2: bool) {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let (winner_hook, winner_ready, release_winner) = PauseNewHistory::new();
    let (loser_hook, loser_ready, release_loser) = PauseNewHistory::new();
    let winner = create_local(uri, winner_v2, 10, winner_hook);
    let loser = create_local(uri, loser_v2, 20, loser_hook);

    // Both calls have completed their final destination lookup before we
    // permit either of the native commit handlers to publish.
    tokio::time::timeout(Duration::from_secs(10), async {
        winner_ready.await.unwrap();
        loser_ready.await.unwrap();
    })
    .await
    .unwrap();
    release_winner.send(()).unwrap();
    let winning_table = winner.await.unwrap().unwrap();
    release_loser.send(()).unwrap();
    let losing_result = loser.await.unwrap();
    assert!(
        matches!(losing_result, Err(Error::DatasetAlreadyExists { .. })),
        "expected a create conflict for the second writer, got {losing_result:?}"
    );

    let reopened = Table::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), 1);
    assert_eq!(winning_table.version_id(), 1);
    assert_eq!(reopened.count_rows().await.unwrap(), 1);
    assert_eq!(
        reopened.take(&[0], reopened.schema()).await.unwrap(),
        initial_batch(10)
    );
    assert_eq!(
        std::fs::read_dir(directory.path().join("_versions"))
            .unwrap()
            .filter(|entry| entry
                .as_ref()
                .unwrap()
                .path()
                .extension()
                .is_some_and(|ext| ext == "manifest"))
            .count(),
        1
    );
    assert_eq!(
        std::fs::read_dir(directory.path().join("data"))
            .unwrap()
            .count(),
        1
    );
}

/// A handler whose commit never returns in time.
#[derive(Debug)]
struct SlowCommitHandler;

#[async_trait::async_trait]
impl CommitHandler for SlowCommitHandler {
    async fn commit(
        &self,
        _manifest: &mut Manifest,
        _indices: Option<Vec<IndexMetadata>>,
        _base_path: &Path,
        _object_store: &ObjectStore,
        _manifest_writer: ManifestWriter,
        _naming_scheme: ManifestNamingScheme,
        _transaction: Option<lance_table::format::Transaction>,
    ) -> Result<ManifestLocation, CommitError> {
        tokio::time::sleep(Duration::from_secs(3600)).await;
        unreachable!("every commit here is cut off by its timeout")
    }
}

/// A timeout drops the commit wherever it was, possibly after the manifest
/// landed, so it must report the publication as unknown rather than leave the
/// caller's verdict standing.
#[tokio::test]
async fn commit_timeout_reports_unknown_publication() {
    let table = test_commit_table(2, 1).await;
    let transaction = append_transaction(&table, "commit-timeout.lance", &[1, 2, 3]).await;
    let mut publication = ManifestPublication::NotPublished;
    let error = CommitBuilder::new(Arc::new(table))
        .with_commit_handler(Arc::new(SlowCommitHandler))
        .with_timeout(Some(Duration::from_millis(1)))
        .execute_with_publication(transaction, None, Some(&mut publication))
        .await
        .expect_err("the commit must time out");
    assert!(matches!(error, Error::Timeout { .. }), "{error}");
    assert_eq!(publication, ManifestPublication::Unknown);
}

#[tokio::test]
async fn unknown_operation_blocks_a_stale_base_registration() {
    let initial = test_commit_table(4, 2).await;
    let mut staged = append_transaction(&initial, "rows.lance", &[4]).await;
    // Store a separate transaction so we can simulate a future unknown oneof arm.
    staged.transaction_properties = Some(Arc::new(HashMap::from([(
        "payload".into(),
        "x".repeat(crate::commit::MAX_INLINE_TRANSACTION_BYTES + 1),
    )])));
    let latest = CommitBuilder::new(Arc::new(initial.clone()))
        .execute(staged)
        .await
        .unwrap();
    assert!(latest.manifest.transaction_section.is_none());
    let path = latest
        .transactions_dir()
        .join(latest.manifest.transaction_file.as_deref().unwrap());
    // Prost represents an unrecognized oneof arm as None.
    let record = pb::Transaction {
        read_version: initial.version_id(),
        uuid: Uuid::new_v4().to_string(),
        operation: None,
        ..Default::default()
    };
    latest
        .state
        .object_store
        .put(&path, &record.encode_to_vec())
        .await
        .unwrap();
    latest.state.metadata_cache.clear().await;
    let history = latest.get_transactions(2).await.unwrap();
    assert_eq!(history.len(), 2);
    let unknown = history[0].as_ref().unwrap();
    assert_eq!(unknown.uuid, record.uuid);
    assert_eq!(unknown.read_version, initial.version_id());
    assert!(matches!(unknown.operation, Operation::Unknown { .. }));
    let err = pb::Transaction::try_from(unknown).unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    assert!(err.to_string().contains(&record.uuid), "{err}");
    let add_base = Transaction::new(
        initial.version_id(),
        Operation::UpdateBases {
            new_bases: vec![BasePath {
                id: 1,
                path: "memory://other".into(),
                name: None,
                is_dataset_root: false,
            }],
        },
        None,
    );
    let err = CommitBuilder::new(Arc::new(initial))
        .execute(add_base)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::IncompatibleTransaction { .. }),
        "{err}"
    );
    assert!(err.to_string().contains("Unknown at version 2"), "{err}");
    assert_eq!(
        latest.latest_version_id().await.unwrap(),
        latest.version_id()
    );
    assert_eq!(latest.count_rows().await.unwrap(), 5);
}
