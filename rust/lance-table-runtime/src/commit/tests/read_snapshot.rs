// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::atomic::AtomicBool;

use arrow_array::{ArrayRef, Int32DictionaryArray};
use lance_file::version::LanceFileVersion;
use lance_table::format::is_detached_version;
use rstest::rstest;

use super::*;
use crate::TableBuilder;
use crate::commit::{CommitDecision, PreparedCommit, ReadSnapshot};
use crate::test_util::test_commit_table_at_uri;

/// Create a branch from the first version of `source` and commit to it `appends` times.
async fn create_branch(source: &Table, name: &str, appends: usize) -> Table {
    let reservation = source.reserve_branch(name, 1).await.unwrap();
    let location = source.branch_location().find_branch(Some(name)).unwrap();
    let destination = CommitBuilder::new(&location.uri)
        .with_session(source.session())
        .with_storage(source.state.storage.clone());
    let mut branch = source
        .branches()
        .complete_reservation(&reservation, destination, None)
        .await
        .unwrap();
    for _ in 0..appends {
        let transaction = stage(&branch).await;
        let commit = CommitBuilder::new(Arc::new(branch));
        branch = commit.execute(transaction).await.unwrap();
    }
    branch
}

/// Write one row for an append that is not committed yet.
async fn stage(table: &Table) -> Transaction {
    let schema = ArrowSchema::from(table.schema());
    let columns = schema
        .fields()
        .iter()
        .map(|_| Arc::new(Int32Array::from(vec![7])) as ArrayRef)
        .collect();
    let row = RecordBatch::try_new(Arc::new(schema), columns).unwrap();
    InsertBuilder::new(table)
        .with_params(&main_params(false))
        .execute_uncommitted(vec![row])
        .await
        .unwrap()
}

/// Write a main branch with `appends` commits after the first one.
async fn create_main(uri: &str, params: &WriteParams, appends: usize) -> Table {
    let insert = InsertBuilder::new(uri).with_params(params);
    let mut table = insert.execute(vec![initial_batch(0)]).await.unwrap();
    for _ in 0..appends {
        table = insert.execute(vec![initial_batch(1)]).await.unwrap();
    }
    table
}

fn main_params(enable_table_uuid: bool) -> WriteParams {
    WriteParams {
        mode: WriteMode::Append,
        enable_table_uuid,
        ..Default::default()
    }
}

#[rstest]
#[case::read_version_missing(false, 0)]
#[case::at_read_version(false, 1)]
#[case::ahead_of_read_version(false, 2)]
#[case::nested(true, 1)]
#[tokio::test]
async fn read_snapshot_refuses_recreated_branch(#[case] nested: bool, #[case] appends: usize) {
    let directory = tempfile::tempdir().unwrap();
    let main = test_commit_table_at_uri(directory.path().to_str().unwrap(), 2, 1).await;
    let source = if nested {
        create_branch(&main, "parent", 0).await
    } else {
        main.clone()
    };
    let old = create_branch(&source, "x", 1).await;
    let snapshot = old.read_snapshot().await.unwrap();
    assert_eq!((snapshot.version(), snapshot.branch()), (2, Some("x")));
    let transaction = stage(&old).await;

    main.branches().delete("x", false).await.unwrap();
    let recreated = create_branch(&source, "x", appends).await;

    let fresh = main.checkout_branch("x").await.unwrap();
    let error = CommitBuilder::new(Arc::new(fresh))
        .with_read_snapshot(snapshot)
        .execute(transaction)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(error.to_string().contains("recreated"), "{error}");
    let latest = recreated.latest_version_id().await.unwrap();
    assert_eq!(latest, recreated.version_id());
}

/// A branch recreated while it is being opened leaves the old manifest paired
/// with the new branch identifier.
#[tokio::test]
async fn read_snapshot_refuses_manifest_of_previous_branch() {
    let directory = tempfile::tempdir().unwrap();
    let main = test_commit_table_at_uri(directory.path().to_str().unwrap(), 2, 1).await;
    let old = create_branch(&main, "x", 1).await;
    main.branches().delete("x", false).await.unwrap();
    let recreated = create_branch(&main, "x", 1).await;
    let torn = Table::checkout_manifest(
        old.state.storage.clone(),
        old.state.base.clone(),
        old.state.uri.clone(),
        old.manifest.clone(),
        old.manifest_location().clone(),
        old.session(),
        old.state.commit_handler.clone(),
        None,
        None,
        None,
        false,
    )
    .await
    .unwrap();
    assert_eq!(
        torn.state.branch_identifier,
        recreated.state.branch_identifier
    );

    let error = torn.read_snapshot().await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(error.to_string().contains("recreated"), "{error}");

    let restore = Transaction::new_from_version(2, Operation::Restore { version: 2 });
    let error = CommitBuilder::new(Arc::new(torn.clone()))
        .execute(restore)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");

    let snapshot = recreated.read_snapshot().await.unwrap();
    let transaction = stage(&recreated).await;
    let error = CommitBuilder::new(Arc::new(torn))
        .with_read_snapshot(snapshot)
        .execute(transaction)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert_eq!(recreated.latest_version_id().await.unwrap(), 2);
}

#[derive(Debug, PartialEq)]
enum Refusal {
    DatasetNotFound,
    RefConflict,
    RefNotFound,
    VersionNotFound,
}

fn refusal(error: &Error) -> Refusal {
    match error {
        Error::DatasetNotFound { .. } => Refusal::DatasetNotFound,
        Error::RefConflict { .. } => Refusal::RefConflict,
        Error::RefNotFound { .. } => Refusal::RefNotFound,
        Error::VersionNotFound { .. } => Refusal::VersionNotFound,
        error => panic!("unexpected error: {error:?}"),
    }
}

#[rstest]
#[case::uuid_version_missing(true, true, 0, Refusal::DatasetNotFound)]
#[case::uuid(true, true, 1, Refusal::DatasetNotFound)]
#[case::uuid_removed(true, false, 1, Refusal::RefConflict)]
#[case::uuid_added(false, true, 1, Refusal::RefConflict)]
#[case::transaction_file(false, false, 1, Refusal::DatasetNotFound)]
#[case::transaction_file_version_ahead(false, false, 2, Refusal::DatasetNotFound)]
#[case::transaction_file_version_missing(false, false, 0, Refusal::VersionNotFound)]
#[tokio::test]
async fn read_snapshot_refuses_recreated_main(
    #[case] old_uuid: bool,
    #[case] new_uuid: bool,
    #[case] appends: usize,
    #[case] expected: Refusal,
    #[values(false, true)] through_old_handle: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().join("table");
    let uri = uri.to_str().unwrap();
    let old = create_main(uri, &main_params(old_uuid), 1).await;
    let snapshot = old.read_snapshot().await.unwrap();
    assert_eq!((snapshot.version(), snapshot.branch()), (2, None));
    let transaction = stage(&old).await;

    std::fs::remove_dir_all(uri).unwrap();
    let recreated = create_main(uri, &main_params(new_uuid), appends).await;

    let commit = if through_old_handle {
        CommitBuilder::new(Arc::new(old))
    } else {
        CommitBuilder::new(uri)
    };
    let error = commit
        .with_read_snapshot(snapshot)
        .execute(transaction)
        .await
        .unwrap_err();
    assert_eq!(refusal(&error), expected, "{error}");
    let latest = recreated.latest_version_id().await.unwrap();
    assert_eq!(latest, recreated.version_id());
}

#[rstest]
#[case::main(false, false)]
#[case::main_inline(false, true)]
#[case::branch(true, false)]
#[case::branch_inline(true, true)]
#[tokio::test]
async fn read_snapshot_refuses_reused_version(
    #[case] on_branch: bool,
    #[case] disable_transaction_file: bool,
    #[values(false, true)] newer_version: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let main = create_main(directory.path().to_str().unwrap(), &main_params(true), 0).await;
    let first = if on_branch {
        create_branch(&main, "x", 0).await
    } else {
        main
    };
    // Equal timestamps must not hide two different publications of version 2.
    let clock = super::publication::fixed_clock();
    let second = CommitBuilder::new(Arc::new(first.clone()))
        .with_disable_transaction_file(disable_transaction_file)
        .execute_with_lifecycle(stage(&first).await, Some(&clock))
        .await
        .unwrap();
    assert_eq!(second.manifest().fragments.len(), 2);
    assert_eq!(
        second.manifest().transaction_file.is_none(),
        disable_transaction_file
    );
    let snapshot = second.read_snapshot().await.unwrap();
    let snapshot =
        serde_json::from_str::<ReadSnapshot>(&serde_json::to_string(&snapshot).unwrap()).unwrap();
    let transaction = stage(&second).await;

    // batch_delete_table_versions removes the manifest without changing either UUID.
    second
        .state
        .storage
        .delete(&second.manifest_location().path)
        .await
        .unwrap();
    let replacement = CommitBuilder::new(Arc::new(first.clone()))
        .with_disable_transaction_file(disable_transaction_file)
        .execute_with_lifecycle(stage(&first).await, Some(&clock))
        .await
        .unwrap();
    assert_eq!(replacement.version_id(), snapshot.version());
    assert_eq!(
        replacement.manifest().table_uuid,
        second.manifest().table_uuid
    );
    assert_eq!(
        replacement.state.branch_identifier,
        second.state.branch_identifier
    );
    assert_eq!(
        replacement.manifest().timestamp_nanos,
        second.manifest().timestamp_nanos
    );

    if newer_version {
        CommitBuilder::new(Arc::new(replacement.clone()))
            .execute(stage(&replacement).await)
            .await
            .unwrap();
    }
    let fresh = TableBuilder::from_uri(first.uri()).load().await.unwrap();
    let error = CommitBuilder::new(Arc::new(fresh))
        .with_read_snapshot(snapshot)
        .execute(transaction)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");
    assert!(error.to_string().contains("version 2"), "{error}");
    assert!(error.to_string().contains("replaced"), "{error}");
    assert_eq!(
        replacement.latest_version_id().await.unwrap(),
        if newer_version { 3 } else { 2 }
    );
}

/// When a table is recreated while a commit to it runs.
#[derive(Clone, Copy, Debug, PartialEq)]
enum During {
    /// Before the commit looks for newer versions.
    Listing,
    /// Before its first write, which then loses to another writer.
    Write,
    /// When the restore reads its source after validating the predecessor.
    Restore,
}

/// Recreates the table or reuses its latest version once during a commit.
/// Recreated table commits carry the same [`job_id`] as the pending commit.
/// Listings have no ETag, which some stores do not provide, so they cannot show
/// that a manifest was replaced.
#[derive(Clone, Debug)]
struct RecreateTable {
    during: During,
    uri: String,
    enable_table_uuid: bool,
    appends: usize,
    reuse_version: bool,
    done: Arc<AtomicBool>,
}

impl RecreateTable {
    async fn reach(&self, step: During) -> bool {
        let recreate = self.during == step && !self.done.swap(true, Ordering::Relaxed);
        if recreate {
            if self.reuse_version {
                let head = TableBuilder::from_uri(&self.uri).load().await.unwrap();
                let parent = head.checkout_version(head.version_id() - 1).await.unwrap();
                head.state
                    .storage
                    .delete(&head.manifest_location().path)
                    .await
                    .unwrap();
                let mut table = CommitBuilder::new(Arc::new(parent.clone()))
                    .execute(stage(&parent).await)
                    .await
                    .unwrap();
                for _ in 0..self.appends {
                    table = CommitBuilder::new(Arc::new(table.clone()))
                        .execute(stage(&table).await)
                        .await
                        .unwrap();
                }
                return true;
            }
            std::fs::remove_dir_all(&self.uri).unwrap();
            let params = WriteParams {
                transaction_properties: job_id(),
                ..main_params(self.enable_table_uuid)
            };
            create_main(&self.uri, &params, self.appends).await;
        }
        recreate
    }
}

fn job_id() -> Option<Arc<HashMap<String, String>>> {
    Some(Arc::new(HashMap::from([("job_id".into(), "1".into())])))
}

#[lance_derive::async_trait]
impl CommitHandler for RecreateTable {
    fn is_version_not_found_definitive(&self) -> bool {
        true
    }

    async fn resolve_version_location(
        &self,
        base_path: &Path,
        version: u64,
        storage: &Storage,
    ) -> lance_core::Result<ManifestLocation> {
        if version == 1 {
            self.reach(During::Restore).await;
        }
        ConditionalPutCommitHandler
            .resolve_version_location(base_path, version, storage)
            .await
    }

    fn list_manifest_locations_since<'a>(
        &self,
        base_path: &Path,
        storage: &'a Storage,
        since_version: u64,
    ) -> BoxStream<'a, lance_core::Result<ManifestLocation>> {
        let (handler, base_path) = (self.clone(), base_path.clone());
        futures::stream::once(async move {
            handler.reach(During::Listing).await;
            ConditionalPutCommitHandler
                .list_manifest_locations_since(&base_path, storage, since_version)
                .map_ok(|location| ManifestLocation {
                    e_tag: None,
                    ..location
                })
        })
        .flatten()
        .boxed()
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<lance_table::format::Transaction>,
    ) -> Result<ManifestLocation, CommitError> {
        if self.reach(During::Write).await {
            return Err(CommitError::CommitConflict);
        }
        ConditionalPutCommitHandler
            .commit(
                manifest,
                indices,
                base_path,
                storage,
                manifest_writer,
                naming_scheme,
                transaction,
            )
            .await
    }
}

/// The table is recreated after the commit first checked the snapshot. A delete
/// must not remove a fragment of the new table, and an append to the new table must
/// not count as this one.
#[rstest]
#[case::newer_version(During::Listing, 1, false)]
#[case::retry_newer_version(During::Write, 1, false)]
#[case::retry_version_read(During::Write, 0, false)]
#[case::same_job(During::Listing, 1, true)]
#[case::conflict_with_same_job(During::Write, 1, true)]
#[tokio::test]
async fn read_snapshot_refuses_main_recreated_during_commit(
    #[case] during: During,
    #[case] appends: usize,
    #[case] append_job: bool,
    #[values(false, true)] enable_table_uuid: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().join("table");
    let uri = uri.to_str().unwrap();
    let old = create_main(uri, &main_params(enable_table_uuid), 0).await;
    let snapshot = old.read_snapshot().await.unwrap();
    let handler = RecreateTable {
        during,
        uri: uri.into(),
        enable_table_uuid,
        appends,
        reuse_version: false,
        done: Arc::default(),
    };

    let mut commit = CommitBuilder::new(uri)
        .with_commit_handler(Arc::new(handler.clone()))
        .with_read_snapshot(snapshot);
    let transaction = if append_job {
        commit = commit.with_append_idempotency_property("job_id");
        Transaction {
            transaction_properties: job_id(),
            ..stage(&old).await
        }
    } else {
        let delete = Operation::Delete {
            updated_fragments: vec![],
            deleted_fragment_ids: vec![0],
            predicate: "true".into(),
        };
        Transaction::new(1, delete, None)
    };

    let error = commit.execute(transaction).await.unwrap_err();
    assert_eq!(refusal(&error), Refusal::DatasetNotFound, "{error}");
    assert!(handler.done.load(Ordering::Relaxed));
    let latest = TableBuilder::from_uri(uri).load().await.unwrap();
    assert_eq!(latest.version_id(), 1 + appends as u64);
}

#[rstest]
#[case::catch_up(During::Listing, 1)]
#[case::retry(During::Write, 0)]
#[tokio::test]
async fn read_snapshot_rechecks_reused_version_during_commit(
    #[case] during: During,
    #[case] appends: usize,
    #[values(false, true)] on_branch: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let main = create_main(directory.path().to_str().unwrap(), &main_params(true), 1).await;
    let table = if on_branch {
        create_branch(&main, "x", 1).await
    } else {
        main
    };
    let snapshot = table.read_snapshot().await.unwrap();
    let handler = Arc::new(RecreateTable {
        during,
        uri: table.uri().into(),
        enable_table_uuid: true,
        appends,
        reuse_version: true,
        done: Arc::default(),
    });
    let error = CommitBuilder::new(table.uri())
        .with_commit_handler(handler.clone())
        .with_read_snapshot(snapshot)
        .execute(stage(&table).await)
        .await
        .unwrap_err();
    assert_eq!(
        refusal(&error),
        if on_branch {
            Refusal::RefNotFound
        } else {
            Refusal::DatasetNotFound
        },
        "{error}"
    );
    assert!(error.to_string().contains("recreated"), "{error}");
    assert!(handler.done.load(Ordering::Relaxed));
    assert_eq!(table.latest_version_id().await.unwrap(), 2 + appends as u64);
}

#[tokio::test]
async fn restore_rechecks_the_held_source_after_head_validation() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("table");
    let uri = path.to_str().unwrap();
    let head = create_main(uri, &main_params(false), 1).await;
    let source = head.checkout_version(1).await.unwrap();
    let handler = RecreateTable {
        during: During::Restore,
        uri: uri.into(),
        enable_table_uuid: false,
        appends: 1,
        reuse_version: false,
        done: Arc::default(),
    };
    let result = CommitBuilder::new(Arc::new(source))
        .with_commit_handler(Arc::new(handler.clone()))
        .with_expected_latest_version(2)
        .execute(Transaction::new_from_version(
            2,
            Operation::Restore { version: 1 },
        ))
        .await;
    assert!(handler.done.load(Ordering::Relaxed));
    assert!(
        matches!(result, Err(Error::RefConflict { .. })),
        "{result:?}"
    );
    let fresh = TableBuilder::from_uri(uri).load().await.unwrap();
    assert_eq!(fresh.version_id(), 2);
}

/// The destination was opened before the table was recreated, and the snapshot
/// after. The commit must not use anything from the old manifest.
#[rstest]
#[case::uuid(true, false, true)]
#[case::uuid_handle_ahead(true, true, true)]
#[case::same_version(false, false, true)]
#[case::handle_ahead(false, true, false)]
#[tokio::test]
async fn read_snapshot_does_not_build_on_previous_table(
    #[case] enable_table_uuid: bool,
    #[case] handle_is_ahead: bool,
    #[case] refused: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().join("table");
    let uri = uri.to_str().unwrap();
    let params = main_params(enable_table_uuid);
    let old = create_main(uri, &params, 1 + usize::from(handle_is_ahead)).await;
    std::fs::remove_dir_all(uri).unwrap();
    let recreated = create_main(uri, &params, 1).await;
    let snapshot = recreated.read_snapshot().await.unwrap();
    let transaction = stage(&recreated).await;

    let result = CommitBuilder::new(Arc::new(old))
        .with_read_snapshot(snapshot)
        .execute(transaction)
        .await;
    if refused {
        let error = result.unwrap_err();
        assert_eq!(refusal(&error), Refusal::DatasetNotFound, "{error}");
        assert_eq!(recreated.latest_version_id().await.unwrap(), 2);
    } else {
        let committed = result.unwrap();
        assert_eq!(committed.version_id(), 3);
        assert_eq!(committed.fragments()[..2], recreated.fragments()[..]);
    }
}

/// The snapshot is checked in the store that the commit writes to, even if the
/// session opens the destination from the store that was read.
#[rstest]
#[case::main(false, Refusal::DatasetNotFound)]
#[case::branch(true, Refusal::RefNotFound)]
#[tokio::test]
async fn read_snapshot_refuses_another_store(#[case] on_branch: bool, #[case] expected: Refusal) {
    let mut tables = Vec::new();
    for _ in 0..2 {
        let main = test_commit_table(2, 1).await;
        tables.push(if on_branch {
            create_branch(&main, "x", 1).await
        } else {
            main
        });
    }
    let written = tables.pop().unwrap();
    let read = tables.pop().unwrap();
    assert_eq!(read.uri(), written.uri());
    let snapshot = read.read_snapshot().await.unwrap();
    let transaction = stage(&read).await;
    let commit = CommitBuilder::new(Arc::new(read.clone()));
    let latest = commit.execute(stage(&read).await).await.unwrap();

    let error = CommitBuilder::new(read.uri())
        .with_session(read.session())
        .with_storage(written.state.storage.clone())
        .with_read_snapshot(snapshot)
        .execute(transaction)
        .await
        .unwrap_err();
    assert_eq!(refusal(&error), expected, "{error}");
    // Not "no longer exists", which would mean that no table was opened.
    assert!(error.to_string().contains("recreated"), "{error}");
    for table in [&latest, &written] {
        let stored = table.latest_version_id().await.unwrap();
        assert_eq!(stored, table.version_id());
    }
}

/// A deleted branch is not reported as a missing table.
#[tokio::test]
async fn read_snapshot_refuses_deleted_branch() {
    let directory = tempfile::tempdir().unwrap();
    let main = test_commit_table_at_uri(directory.path().to_str().unwrap(), 2, 1).await;
    let branch = create_branch(&main, "x", 1).await;
    let uri = branch.uri().to_string();
    let snapshot = branch.read_snapshot().await.unwrap();
    let transaction = stage(&branch).await;
    main.branches().delete("x", false).await.unwrap();

    for commit in [
        CommitBuilder::new(&uri),
        CommitBuilder::new(Arc::new(branch)),
    ] {
        let error = commit
            .with_read_snapshot(snapshot.clone())
            .execute(transaction.clone())
            .await
            .unwrap_err();
        assert_eq!(refusal(&error), Refusal::RefNotFound, "{error}");
    }
}

/// Only the version that was read is needed, and if it was removed the error
/// does not say that the table was recreated.
#[rstest]
#[tokio::test]
async fn read_snapshot_needs_only_the_version_read(
    #[values(false, true)] read_version_removed: bool,
    #[values(false, true)] enable_table_uuid: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let first = create_main(uri, &main_params(enable_table_uuid), 0).await;
    let commit = CommitBuilder::new(Arc::new(first.clone()));
    let second = commit.execute(stage(&first).await).await.unwrap();
    let snapshot = second.read_snapshot().await.unwrap();
    let transaction = stage(&second).await;
    let commit = CommitBuilder::new(Arc::new(second.clone()));
    commit.execute(stage(&second).await).await.unwrap();

    let removed = if read_version_removed {
        &second
    } else {
        &first
    };
    let store = &first.state.storage;
    let manifest = &removed.manifest_location().path;
    store.delete(manifest).await.unwrap();

    let result = CommitBuilder::new(Arc::new(first))
        .with_read_snapshot(snapshot)
        .execute(transaction)
        .await;
    if read_version_removed {
        let error = result.unwrap_err();
        assert_eq!(refusal(&error), Refusal::VersionNotFound, "{error}");
    } else {
        assert_eq!(result.unwrap().version_id(), 4);
    }
}

#[tokio::test]
async fn read_snapshot_does_not_create_missing_table() {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().join("table");
    let uri = uri.to_str().unwrap();
    let table = create_main(uri, &main_params(true), 0).await;
    let snapshot = table.read_snapshot().await.unwrap();
    std::fs::remove_dir_all(uri).unwrap();

    // Without a snapshot, an overwrite creates the table.
    let overwrite = Operation::Overwrite {
        fragments: vec![],
        schema: table.schema().clone(),
        config_upsert_values: None,
        initial_bases: None,
    };
    let error = CommitBuilder::new(uri)
        .with_read_snapshot(snapshot)
        .execute(Transaction::new(1, overwrite, None))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::DatasetNotFound { .. }), "{error}");
    assert!(error.to_string().contains("no longer exists"), "{error}");
    let error = TableBuilder::from_uri(uri).load().await.unwrap_err();
    assert!(matches!(error, Error::DatasetNotFound { .. }), "{error}");
}

/// The snapshot is sent to another process, another commit lands first, and the
/// first write conflicts.
#[rstest]
#[case::table_uuid(false, true, false)]
#[case::table_uuid_without_transaction_file(false, true, true)]
#[case::transaction_file(false, false, false)]
#[case::branch(true, false, false)]
#[case::branch_without_transaction_file(true, false, true)]
#[tokio::test]
async fn read_snapshot_accepts_unchanged_history(
    #[case] on_branch: bool,
    #[case] enable_table_uuid: bool,
    #[case] disable_transaction_file: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let table = if on_branch {
        let first = create_branch(&test_commit_table_at_uri(uri, 2, 1).await, "x", 0).await;
        CommitBuilder::new(Arc::new(first.clone()))
            .with_disable_transaction_file(disable_transaction_file)
            .execute(stage(&first).await)
            .await
            .unwrap()
    } else {
        let params = WriteParams {
            disable_transaction_file,
            ..main_params(enable_table_uuid)
        };
        create_main(uri, &params, 1).await
    };
    let snapshot = table.read_snapshot().await.unwrap();
    let sent = serde_json::to_string(&snapshot).unwrap();
    let received: ReadSnapshot = serde_json::from_str(&sent).unwrap();
    assert_eq!(received, snapshot);

    let transaction = stage(&table).await;
    let concurrent = stage(&table).await;
    let commit = CommitBuilder::new(Arc::new(table));
    let table = commit.execute(concurrent).await.unwrap();

    let committed = CommitBuilder::new(table.uri())
        .with_commit_handler(Arc::new(ConflictHandler::default()))
        .with_read_snapshot(received)
        .execute(transaction)
        .await
        .unwrap();
    assert_eq!(committed.version_id(), 4);
}

#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::current(LanceFileVersion::V2_2)]
#[tokio::test]
async fn read_snapshot_accepts_inline_dictionary(
    #[case] version: LanceFileVersion,
    #[values(false, true)] reopen: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let dictionary = Int32DictionaryArray::from_iter(["a", "b"]);
    let rows =
        RecordBatch::try_from_iter([("category", Arc::new(dictionary) as ArrayRef)]).unwrap();
    let params = WriteParams {
        mode: WriteMode::Append,
        enable_table_uuid: true,
        disable_transaction_file: true,
        data_storage_version: Some(version),
        ..Default::default()
    };
    let written = InsertBuilder::new(uri)
        .with_params(&params)
        .execute(vec![rows.clone()])
        .await
        .unwrap();
    let table = if reopen {
        TableBuilder::from_uri(uri).load().await.unwrap()
    } else {
        written
    };
    assert!(table.manifest().transaction_file.is_none());
    assert!(table.manifest().transaction_section.is_some());
    let snapshot = table.read_snapshot().await.unwrap();
    let transaction = InsertBuilder::new(&table)
        .with_params(&params)
        .execute_uncommitted(vec![rows])
        .await
        .unwrap();
    let committed = CommitBuilder::new(Arc::new(table))
        .with_disable_transaction_file(true)
        .with_read_snapshot(snapshot)
        .execute(transaction)
        .await
        .unwrap();
    assert_eq!(committed.version_id(), 2);
    assert_eq!(committed.manifest().fragments.len(), 2);
}

#[rstest]
#[case::transaction_file(false)]
#[case::inline(true)]
#[tokio::test]
async fn read_snapshot_accepts_composite_operation(
    #[case] disable_transaction_file: bool,
    #[values(false, true)] reopen: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let table = create_main(uri, &main_params(true), 1).await;
    let operation =
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new("step", vec![])]));
    let transaction = Transaction::new(table.version_id(), operation, None);
    let written = CommitBuilder::new(Arc::new(table))
        .with_experimental_composite_operations(true)
        .with_disable_transaction_file(disable_transaction_file)
        .execute(transaction)
        .await
        .unwrap();
    let table = if reopen {
        TableBuilder::from_uri(uri).load().await.unwrap()
    } else {
        written
    };
    let snapshot = table.read_snapshot().await.unwrap();
    let committed = CommitBuilder::new(uri)
        .with_disable_transaction_file(disable_transaction_file)
        .with_read_snapshot(snapshot)
        .execute(stage(&table).await)
        .await
        .unwrap();
    assert_eq!(committed.version_id(), 4);
    assert_eq!(committed.manifest().fragments.len(), 3);
    assert_eq!(
        table.manifest().transaction_file.is_none(),
        disable_transaction_file
    );
}

/// The commit resolves and reads one more manifest, and does that again if
/// it finds a newer version. Taking a snapshot of a branch does it once, and reads
/// the branch metadata.
#[rstest]
#[case::table_uuid(false, true, 0)]
#[case::transaction_file(false, false, 0)]
#[case::branch(true, false, 3)]
#[tokio::test]
async fn read_snapshot_extra_reads(
    #[case] on_branch: bool,
    #[case] enable_table_uuid: bool,
    #[case] to_take: u64,
    #[values(false, true)] newer_version: bool,
) {
    let mut commit_reads = [0, 0];
    for (protected, commit_reads) in [false, true].into_iter().zip(&mut commit_reads) {
        let directory = tempfile::tempdir().unwrap();
        let uri = directory.path().to_str().unwrap();
        let table = if on_branch {
            create_branch(&test_commit_table_at_uri(uri, 2, 1).await, "x", 1).await
        } else {
            create_main(uri, &main_params(enable_table_uuid), 1).await
        };
        let transaction = stage(&table).await;
        if newer_version {
            let commit = CommitBuilder::new(Arc::new(table.clone()));
            commit.execute(stage(&table).await).await.unwrap();
        }
        let store = table.state.storage.clone();
        store.io_stats_incremental();
        let snapshot = table.read_snapshot().await.unwrap();
        let stats = store.io_stats_incremental();
        lance_io::assert_io_eq!(stats, read_iops, to_take);
        let mut commit = CommitBuilder::new(Arc::new(table));
        if protected {
            commit = commit.with_read_snapshot(snapshot);
        }
        commit.execute(transaction).await.unwrap();
        *commit_reads = store.io_stats_incremental().read_iops;
    }
    let [plain, protected] = commit_reads;
    let checks = if newer_version { 2 } else { 1 };
    assert_eq!(protected - plain, 2 * checks);
}

#[tokio::test]
async fn read_snapshot_needs_an_identity() {
    let table = test_commit_table(2, 1).await;
    let detached = CommitBuilder::new(Arc::new(table.clone()))
        .with_detached(true)
        .execute(stage(&table).await)
        .await
        .unwrap();
    assert!(is_detached_version(detached.version_id()));
    let error = detached.read_snapshot().await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("detached"), "{error}");

    let directory = tempfile::tempdir().unwrap();
    let params = WriteParams {
        disable_transaction_file: true,
        ..main_params(false)
    };
    let table = create_main(directory.path().to_str().unwrap(), &params, 0).await;
    let error = table.read_snapshot().await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("table UUID"), "{error}");
}

#[tokio::test]
async fn read_snapshot_must_match_the_commit() {
    let directory = tempfile::tempdir().unwrap();
    let main = test_commit_table_at_uri(directory.path().to_str().unwrap(), 2, 1).await;
    let branch = create_branch(&main, "x", 0).await;
    let snapshot = main.read_snapshot().await.unwrap();
    let commit = |table: &Table| {
        CommitBuilder::new(Arc::new(table.clone())).with_read_snapshot(snapshot.clone())
    };

    let error = commit(&branch).execute(stage(&branch).await).await;
    let error = error.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("targets branch x"), "{error}");

    let mut other_version = stage(&main).await;
    other_version.read_version = 2;
    let error = commit(&main).execute(other_version).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("read version 2"), "{error}");

    // These commits do not check a snapshot, so they must not accept one.
    let transaction = stage(&main).await;
    let detached = commit(&main).with_detached(true);
    let errors = [
        detached.execute(transaction.clone()).await.err(),
        commit(&main)
            .execute_batch(vec![transaction.clone()])
            .await
            .err(),
        commit(&main)
            .execute_with_decision(|_| {
                let prepared = PreparedCommit::new(transaction.clone());
                async move { Ok(CommitDecision::Rebaseable(prepared)) }
            })
            .await
            .err(),
    ];
    for error in errors {
        let error = error.unwrap();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    }
    assert_eq!(main.latest_version_id().await.unwrap(), 1);
}

/// A reader must not ignore a field it does not know.
#[tokio::test]
async fn read_snapshot_rejects_unknown_field() {
    let table = test_commit_table(2, 1).await;
    let mut sent = serde_json::to_value(table.read_snapshot().await.unwrap()).unwrap();
    sent["tag"] = "v1".into();
    let error = serde_json::from_value::<ReadSnapshot>(sent).unwrap_err();
    assert!(error.to_string().contains("unknown field"), "{error}");
}
