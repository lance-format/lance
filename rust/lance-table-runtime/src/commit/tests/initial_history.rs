// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fs::{self, File};
use std::path::{Path as FsPath, PathBuf};
use std::process::{Child, Command};

use lance_table::feature_flags::Feature;
use lance_table::io::commit::InitialManifestPublication;

use super::publication::{PauseNewHistory, create_local, initial_batch};
use super::*;
use crate::{InsertBuilder, WriteMode, WriteParams};

async fn wait_until(mut ready: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while !ready() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("writer did not reach the expected state");
}

fn attached_manifest_count(path: &FsPath) -> usize {
    fs::read_dir(path.join("_versions"))
        .unwrap()
        .filter(|entry| {
            entry
                .as_ref()
                .unwrap()
                .path()
                .extension()
                .is_some_and(|extension| extension == "manifest")
        })
        .count()
}

async fn read_winner(uri: &str, version: u64, expected: &[i32]) -> Table {
    let table = Table::open(uri).await.unwrap();
    assert_eq!(table.version_id(), version);
    assert_eq!(table.count_rows().await.unwrap(), expected.len());
    let indices = (0..expected.len() as u64).collect::<Vec<_>>();
    let rows = table.take(&indices, table.schema()).await.unwrap();
    let column = rows
        .column_by_name("value")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(column.values().as_ref(), expected);
    table
}

#[rstest::rstest]
#[case::same_inline(true, true, false)]
#[case::same_spilled(false, false, true)]
#[case::mixed_inline(true, false, false)]
#[case::mixed_spilled(false, true, true)]
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn local_initial_transaction_retry(
    #[case] first_v2: bool,
    #[case] second_v2: bool,
    #[case] spilled: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let mut transaction = InsertBuilder::new(uri)
        .execute_uncommitted(vec![initial_batch(11)])
        .await
        .unwrap();
    if spilled {
        transaction.transaction_properties = Some(Arc::new(HashMap::from([(
            "payload".to_owned(),
            "x".repeat(crate::commit::MAX_INLINE_TRANSACTION_BYTES),
        )])));
    }
    let transaction_id = transaction.uuid.clone();

    let start = |use_v2, transaction: Transaction| {
        let (hook, ready, release) = PauseNewHistory::new();
        let uri = uri.to_owned();
        let task = tokio::spawn(async move {
            CommitBuilder::new(uri.as_str())
                .enable_table_uuid(true)
                .enable_v2_manifest_paths(use_v2)
                .execute_with_lifecycle(transaction, Some(hook.as_ref()))
                .await
        });
        (task, ready, release)
    };
    let (first, first_ready, release_first) = start(first_v2, transaction.clone());
    let (second, second_ready, release_second) = start(second_v2, transaction);
    first_ready.await.unwrap();
    second_ready.await.unwrap();
    release_first.send(()).unwrap();
    let winner = first.await.unwrap().unwrap();
    release_second.send(()).unwrap();
    let retry = second.await.unwrap().unwrap();
    assert_eq!(
        winner.manifest_location().path,
        retry.manifest_location().path
    );
    assert_eq!(attached_manifest_count(directory.path()), 1);
    let reopened = read_winner(uri, 1, &[11]).await;
    let table_uuid = winner.manifest().table_uuid.unwrap();
    assert_ne!(
        winner.manifest().writer_feature_word() & Feature::TableUuid.test_mask(),
        0
    );
    assert_eq!(retry.manifest().table_uuid, Some(table_uuid));
    assert_eq!(reopened.manifest().table_uuid, Some(table_uuid));
    assert_eq!(reopened.manifest().transaction_section.is_none(), spilled);
    assert_eq!(
        reopened.read_transaction().await.unwrap().unwrap().uuid,
        transaction_id
    );
    assert_eq!(
        fs::read_dir(directory.path().join("_transactions"))
            .unwrap()
            .count(),
        1
    );
    assert_eq!(
        fs::read_dir(directory.path().join("data")).unwrap().count(),
        1
    );
}

#[rstest::rstest]
#[case::create(WriteMode::Create)]
#[case::append(WriteMode::Append)]
#[case::overwrite(WriteMode::Overwrite)]
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn local_initial_insert_reloads_winner(#[case] mode: WriteMode) {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let late_uri = uri.to_owned();
    let (pause, ready, release) = PauseNewHistory::new();
    let late = tokio::spawn(async move {
        InsertBuilder::new(late_uri.as_str())
            .with_params(&WriteParams {
                mode,
                ..Default::default()
            })
            .progress(move |_| pause.pause())
            .execute(vec![initial_batch(22)])
            .await
    });

    ready.await.unwrap();
    InsertBuilder::new(uri)
        .execute(vec![initial_batch(11)])
        .await
        .unwrap();
    release.send(()).unwrap();
    let late = late.await.unwrap();
    match mode {
        WriteMode::Create => {
            assert!(
                matches!(late, Err(Error::DatasetAlreadyExists { .. })),
                "{late:?}"
            );
            read_winner(uri, 1, &[11]).await;
        }
        WriteMode::Append => {
            assert!(
                matches!(late, Err(Error::RetryableCommitConflict { .. })),
                "{late:?}"
            );
            read_winner(uri, 1, &[11]).await;
            InsertBuilder::new(uri)
                .with_params(&WriteParams {
                    mode,
                    ..Default::default()
                })
                .execute(vec![initial_batch(22)])
                .await
                .unwrap();
            read_winner(uri, 2, &[11, 22]).await;
        }
        WriteMode::Overwrite => {
            assert_eq!(late.unwrap().version_id(), 2);
            read_winner(uri, 2, &[22]).await;
        }
    }
}

#[rstest::rstest]
#[case::clone_first(true)]
#[case::create_first(false)]
#[tokio::test]
async fn local_initial_history_can_begin_at_clone_version(#[case] clone_wins: bool) {
    let source = tempfile::tempdir().unwrap();
    let source_uri = source.path().to_str().unwrap();
    InsertBuilder::new(source_uri)
        .execute(vec![initial_batch(11)])
        .await
        .unwrap();
    InsertBuilder::new(source_uri)
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![initial_batch(22)])
        .await
        .unwrap();

    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("clone-target");
    let uri = target.to_str().unwrap();
    let clone_process = InitialWriter::start(
        directory.path().join("clone"),
        uri,
        false,
        InitialOperation::Clone(source_uri),
    );
    let create_process = InitialWriter::start(
        directory.path().join("create"),
        uri,
        true,
        InitialOperation::Create(33),
    );
    wait_until(|| clone_process.is_ready() && create_process.is_ready()).await;

    if clone_wins {
        clone_process.finish("published 2");
        create_process.finish("conflict");
        read_winner(uri, 2, &[11, 22]).await;
    } else {
        create_process.finish("published 1");
        clone_process.finish("conflict");
        read_winner(uri, 1, &[33]).await;
    }
    assert_eq!(attached_manifest_count(&target), 1);
}

#[test]
fn local_initial_cancel_while_waiting_for_lock() {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap()
        .block_on(check_waiting_writer_cancellation());
}

async fn check_waiting_writer_cancellation() {
    let directory = tempfile::tempdir().unwrap();
    let versions = directory.path().join("_versions");
    fs::create_dir(&versions).unwrap();
    let lock = File::create(versions.join(".lancedb_v1.lock")).unwrap();
    lock.lock().unwrap();
    let uri = directory.path().to_str().unwrap();
    let writer_uri = uri.to_owned();
    let writer = tokio::spawn(async move {
        InsertBuilder::new(writer_uri.as_str())
            .execute(vec![initial_batch(22)])
            .await
    });
    wait_until(|| {
        fs::read_dir(&versions).unwrap().any(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".manifest-")
        })
    })
    .await;
    // A parked lock attempt would monopolize the runtime's blocking worker.
    tokio::time::timeout(Duration::from_secs(10), tokio::task::spawn_blocking(|| ()))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(attached_manifest_count(directory.path()), 0);
    writer.abort();
    assert!(writer.await.unwrap_err().is_cancelled());
    drop(lock);

    InsertBuilder::new(uri)
        .execute(vec![initial_batch(11)])
        .await
        .unwrap();
    assert_eq!(attached_manifest_count(directory.path()), 1);
    read_winner(uri, 1, &[11]).await;
}

#[rstest::rstest]
#[case::v1_history(false)]
#[case::v2_history(true)]
#[tokio::test]
async fn local_initial_cannot_reuse_pruned_version(#[case] winner_v2: bool) {
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("pruned");
    let uri = target.to_str().unwrap();
    let late = InitialWriter::start(
        directory.path().join("late"),
        uri,
        !winner_v2,
        InitialOperation::Create(33),
    );
    wait_until(|| late.is_ready()).await;

    let first = InsertBuilder::new(uri)
        .with_params(&WriteParams {
            enable_v2_manifest_paths: winner_v2,
            ..Default::default()
        })
        .execute(vec![initial_batch(11)])
        .await
        .unwrap();
    InsertBuilder::new(uri)
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![initial_batch(22)])
        .await
        .unwrap();
    first
        .state
        .object_store
        .delete(&first.manifest_location().path)
        .await
        .unwrap();

    late.finish("conflict");
    assert_eq!(attached_manifest_count(&target), 1);
    read_winner(uri, 2, &[11, 22]).await;
}

#[derive(Debug)]
struct LandedWithDurabilityError;

#[lance_derive::async_trait]
impl CommitHandler for LandedWithDurabilityError {
    fn propagate_commit_error_after_success(&self) -> bool {
        false
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        store: &ObjectStore,
        writer: ManifestWriter,
        scheme: ManifestNamingScheme,
        transaction: Option<lance_table::format::Transaction>,
    ) -> Result<ManifestLocation, CommitError> {
        ConditionalPutCommitHandler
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

    async fn commit_new_history(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        store: &ObjectStore,
        writer: ManifestWriter,
        scheme: ManifestNamingScheme,
        transaction: Option<lance_table::format::Transaction>,
        _transaction_uuid: &str,
        _read_version: u64,
        publication: &mut InitialManifestPublication,
        _initial_lock: Option<&lance_table::io::commit::InitialHistoryLock>,
    ) -> Result<ManifestLocation, CommitError> {
        self.commit(
            manifest,
            indices,
            base_path,
            store,
            writer,
            scheme,
            transaction,
        )
        .await?;
        *publication = InitialManifestPublication::Published;
        Err(Error::io("injected directory fsync failure").into())
    }
}

#[tokio::test]
async fn local_initial_reports_durability_error_without_reclaiming() {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let err = InsertBuilder::new(uri)
        .with_params(&WriteParams {
            commit_handler: Some(Arc::new(LandedWithDurabilityError)),
            ..Default::default()
        })
        .execute(vec![initial_batch(11)])
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("injected directory fsync failure"),
        "{err}"
    );
    let winner = read_winner(uri, 1, &[11]).await;
    assert!(winner.read_transaction().await.unwrap().is_some());
    assert_eq!(attached_manifest_count(directory.path()), 1);
    assert_eq!(
        fs::read_dir(directory.path().join("_transactions"))
            .unwrap()
            .count(),
        1
    );
}

#[derive(Debug)]
struct AlternateSchemeThenConflict;

#[lance_derive::async_trait]
impl CommitHandler for AlternateSchemeThenConflict {
    fn is_manifest_write_once(&self) -> bool {
        true
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        store: &ObjectStore,
        writer: ManifestWriter,
        scheme: ManifestNamingScheme,
        transaction: Option<lance_table::format::Transaction>,
    ) -> Result<ManifestLocation, CommitError> {
        assert_eq!(scheme, ManifestNamingScheme::V2);
        ConditionalPutCommitHandler
            .commit(
                manifest,
                indices,
                base_path,
                store,
                writer,
                ManifestNamingScheme::V1,
                transaction,
            )
            .await?;
        Err(CommitError::CommitConflict)
    }
}

#[rstest::rstest]
#[case::alternate_scheme(Arc::new(AlternateSchemeThenConflict), false)]
#[case::missing_table_uuid(Arc::new(ConflictHandler {
    conflict: InjectedConflict::MissingTableUuid,
    ..Default::default()
}), true)]
#[tokio::test]
async fn local_initial_custom_conflict_keeps_the_published_files(
    #[case] handler: Arc<dyn CommitHandler>,
    #[case] missing_uuid: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let error = InsertBuilder::new(uri)
        .with_params(&WriteParams {
            commit_handler: Some(handler),
            enable_table_uuid: missing_uuid,
            enable_v2_manifest_paths: true,
            ..Default::default()
        })
        .execute(vec![initial_batch(11)])
        .await
        .unwrap_err();
    assert!(error.is_commit_status_unknown(), "{error}");
    if missing_uuid {
        let error = Table::open(uri).await.unwrap_err();
        assert!(error.to_string().contains("table_uuid"), "{error}");
    } else {
        let reopened = read_winner(uri, 1, &[11]).await;
        assert!(reopened.read_transaction().await.unwrap().is_some());
    }
    assert_eq!(attached_manifest_count(directory.path()), 1);
    assert_eq!(
        fs::read_dir(directory.path().join("_transactions"))
            .unwrap()
            .count(),
        1
    );
}

#[tokio::test]
async fn local_initial_manifest_can_migrate_to_v2() {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let first = InsertBuilder::new(uri)
        .with_params(&WriteParams {
            enable_v2_manifest_paths: false,
            ..Default::default()
        })
        .execute(vec![initial_batch(11)])
        .await
        .unwrap();
    migrate_scheme_to_v2(&first.state.object_store, &first.state.base)
        .await
        .unwrap();
    let migrated = read_winner(uri, 1, &[11]).await;
    assert_eq!(
        migrated.manifest_location().naming_scheme,
        ManifestNamingScheme::V2
    );
    InsertBuilder::new(uri)
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![initial_batch(22)])
        .await
        .unwrap();
    assert_eq!(attached_manifest_count(directory.path()), 2);
    let reopened = read_winner(uri, 2, &[11, 22]).await;
    assert_eq!(
        reopened.manifest_location().naming_scheme,
        ManifestNamingScheme::V2
    );
}

const PROCESS_URI: &str = "LANCE_INITIAL_CREATE_TEST_URI";
const PROCESS_GATE: &str = "LANCE_INITIAL_CREATE_TEST_GATE";
const PROCESS_V2: &str = "LANCE_INITIAL_CREATE_TEST_V2";
const PROCESS_VALUE: &str = "LANCE_INITIAL_CREATE_TEST_VALUE";
const PROCESS_CLONE_SOURCE: &str = "LANCE_INITIAL_CREATE_TEST_SOURCE";
const PROCESS_HOLD_LOCK: &str = "LANCE_INITIAL_CREATE_HOLD_LOCK";

enum InitialOperation<'a> {
    Create(i32),
    Clone(&'a str),
    HoldLock,
}

struct InitialWriter {
    gate: PathBuf,
    child: Child,
}

impl InitialWriter {
    fn start(gate: PathBuf, uri: &str, use_v2: bool, operation: InitialOperation<'_>) -> Self {
        fs::create_dir(&gate).unwrap();
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "commit::tests::initial_history::local_initial_create_process_worker",
            ])
            .env(PROCESS_URI, uri)
            .env(PROCESS_GATE, &gate)
            .env(PROCESS_V2, use_v2.to_string());
        match operation {
            InitialOperation::Create(value) => command.env(PROCESS_VALUE, value.to_string()),
            InitialOperation::Clone(uri) => command.env(PROCESS_CLONE_SOURCE, uri),
            InitialOperation::HoldLock => command.env(PROCESS_HOLD_LOCK, "1"),
        };
        Self {
            gate,
            child: command.spawn().unwrap(),
        }
    }

    fn is_ready(&self) -> bool {
        self.gate.join("ready").exists()
    }

    fn finish(mut self, expected: &str) {
        fs::write(self.gate.join("release"), []).unwrap();
        assert!(self.child.wait().unwrap().success());
        assert_eq!(
            fs::read_to_string(self.gate.join("result")).unwrap(),
            expected
        );
    }

    fn kill(mut self) {
        self.child.kill().unwrap();
        assert!(!self.child.wait().unwrap().success());
    }
}

impl Drop for InitialWriter {
    fn drop(&mut self) {
        if self.child.try_wait().is_ok_and(|status| status.is_none()) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_initial_create_process_worker() {
    let Ok(uri) = std::env::var(PROCESS_URI) else {
        return;
    };
    let gate = PathBuf::from(std::env::var_os(PROCESS_GATE).unwrap());
    if std::env::var_os(PROCESS_HOLD_LOCK).is_some() {
        let lock = File::create(FsPath::new(&uri).join("_versions/.lancedb_v1.lock")).unwrap();
        lock.lock().unwrap();
        fs::write(gate.join("ready"), []).unwrap();
        wait_until(|| gate.join("release").exists()).await;
        return;
    }
    let use_v2 = std::env::var(PROCESS_V2).unwrap() == "true";
    let (hook, ready, release) = PauseNewHistory::new();
    let writer = if let Ok(source_uri) = std::env::var(PROCESS_CLONE_SOURCE) {
        let operation = Operation::Clone {
            is_shallow: true,
            ref_name: None,
            ref_version: 2,
            ref_path: source_uri,
            branch_name: None,
        };
        tokio::spawn(async move {
            CommitBuilder::new(uri.as_str())
                .enable_v2_manifest_paths(use_v2)
                .execute_with_lifecycle(Transaction::new(2, operation, None), Some(hook.as_ref()))
                .await
        })
    } else {
        let value = std::env::var(PROCESS_VALUE).unwrap().parse().unwrap();
        create_local(&uri, use_v2, value, hook)
    };
    ready.await.unwrap();
    fs::write(gate.join("ready"), []).unwrap();
    wait_until(|| gate.join("release").exists()).await;
    release.send(()).unwrap();
    let status = match writer.await.unwrap() {
        Ok(table) => format!("published {}", table.version_id()),
        Err(Error::DatasetAlreadyExists { .. }) => "conflict".to_owned(),
        other => panic!("unexpected first commit result: {other:?}"),
    };
    fs::write(gate.join("result"), status).unwrap();
}

#[tokio::test]
async fn local_initial_killed_lock_holder_can_retry() {
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("retry");
    let uri = target.to_str().unwrap();
    let versions = target.join("_versions");
    fs::create_dir_all(&versions).unwrap();
    let child = InitialWriter::start(
        directory.path().join("holder"),
        uri,
        true,
        InitialOperation::HoldLock,
    );
    wait_until(|| child.is_ready()).await;
    assert_eq!(attached_manifest_count(&target), 0);
    child.kill();
    assert!(versions.join(".lancedb_v1.lock").exists());

    InsertBuilder::new(uri)
        .execute(vec![initial_batch(11)])
        .await
        .unwrap();
    assert_eq!(attached_manifest_count(&target), 1);
    read_winner(uri, 1, &[11]).await;
}

#[rstest::rstest]
#[case::mixed_v1_first(false, true)]
#[case::mixed_v2_first(true, false)]
#[case::v1_only(false, false)]
#[case::v2_only(true, true)]
#[tokio::test]
async fn local_initial_create_across_processes(#[case] first_v2: bool, #[case] second_v2: bool) {
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("with spaces.lance");
    let file_uri = url::Url::from_directory_path(&target).unwrap();
    let plain_uri = target.to_str().unwrap();
    let first = InitialWriter::start(
        directory.path().join("first"),
        plain_uri,
        first_v2,
        InitialOperation::Create(11),
    );
    let second = InitialWriter::start(
        directory.path().join("second"),
        file_uri.as_str(),
        second_v2,
        InitialOperation::Create(22),
    );
    wait_until(|| first.is_ready() && second.is_ready()).await;
    first.finish("published 1");
    second.finish("conflict");
    assert_eq!(attached_manifest_count(&target), 1);
    read_winner(plain_uri, 1, &[11]).await;
}
