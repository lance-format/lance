// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::commit::{CommitLifecycleHook, ManifestPublication};
use crate::paths::TRANSACTIONS_DIR;
use crate::{InsertBuilder, WriteParams};
use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
use lance_table::io::commit::VERSIONS_DIR;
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

#[lance_derive::async_trait]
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

#[lance_derive::async_trait]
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

struct FailManagedBlobCopy;

#[lance_derive::async_trait]
impl CommitLifecycleHook for FailManagedBlobCopy {
    async fn copy_managed_blobs(
        &self,
        _source: Table,
        destination_store: &ObjectStore,
        destination_base: &Path,
        _destination_uri: &str,
        _manifest: &mut Manifest,
    ) -> lance_core::Result<()> {
        let transactions = destination_base.clone().join(TRANSACTIONS_DIR);
        let files = destination_store
            .inner
            .list(Some(&transactions))
            .try_collect::<Vec<_>>()
            .await?;
        assert_eq!(files.len(), 1, "the transaction file must already exist");
        Err(Error::io("injected managed blob copy failure"))
    }

    async fn after_commit(&self, _table: &Table, _manifest: &Manifest) {}
}

#[tokio::test]
async fn failed_managed_blob_copy_reclaims_clone_transaction() {
    let session = Arc::new(crate::TableSession::default());
    let (store, base) = ObjectStore::from_uri_and_params(
        session.store_registry(),
        "memory:///",
        &Default::default(),
    )
    .await
    .unwrap();
    let arrow_schema = ArrowSchema::new_with_metadata(
        vec![ArrowField::new("a", DataType::Int32, false)],
        HashMap::from([(MANAGED_BLOBS_META_KEY.to_owned(), "true".to_owned())]),
    );
    let source = CommitBuilder::new("memory:///source")
        .with_session(session.clone())
        .with_object_store(store.clone())
        .execute(Transaction::new_from_version(
            0,
            Operation::Overwrite {
                schema: Schema::try_from(&arrow_schema).unwrap(),
                fragments: vec![],
                config_upsert_values: None,
                initial_bases: None,
            },
        ))
        .await
        .unwrap();
    assert!(source.manifest.has_managed_blobs());

    let clone = Transaction::new_from_version(
        source.version_id(),
        Operation::Clone {
            is_shallow: false,
            ref_name: None,
            ref_version: source.version_id(),
            ref_path: source.uri().to_owned(),
            branch_name: None,
        },
    );
    let mut publication = ManifestPublication::NotPublished;
    let error = CommitBuilder::new("memory:///target")
        .with_session(session)
        .with_object_store(store.clone())
        .with_clone_source(source)
        .with_deep_clone_files_copied()
        .execute_with_publication(clone, Some(&FailManagedBlobCopy), Some(&mut publication))
        .await
        .expect_err("the managed blob copy must fail");
    assert!(matches!(error, Error::IO { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("injected managed blob copy failure"),
        "{error}"
    );
    assert_eq!(publication, ManifestPublication::NotPublished);

    let target = base.join("target");
    let versions = target.clone().join(VERSIONS_DIR);
    assert!(
        store
            .inner
            .list(Some(&versions))
            .try_next()
            .await
            .unwrap()
            .is_none()
    );
    let transactions = target.join(TRANSACTIONS_DIR);
    let leaked = store
        .inner
        .list(Some(&transactions))
        .try_next()
        .await
        .unwrap();
    assert!(leaked.is_none(), "unexpected transaction file: {leaked:?}");
}
