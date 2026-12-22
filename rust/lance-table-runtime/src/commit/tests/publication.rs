// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::commit::{CommitDecision, CommitLifecycleHook, ManifestPublication, PreparedCommit};
use crate::paths::TRANSACTIONS_DIR;
use crate::{InsertBuilder, WriteParams};
use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
use lance_table::io::commit::VERSIONS_DIR;
use std::sync::{Mutex, mpsc};
use tokio::sync::oneshot;

pub(super) struct PauseNewHistory {
    barrier: Mutex<Option<(oneshot::Sender<()>, mpsc::Receiver<()>)>>,
}

pub(super) fn fixed_clock() -> impl CommitLifecycleHook {
    PauseNewHistory {
        barrier: Mutex::new(None),
    }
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
        .with_source_store(store.clone())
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

#[derive(Debug)]
struct AmbiguousMissingHandler;

#[lance_derive::async_trait]
impl CommitHandler for AmbiguousMissingHandler {
    fn is_version_not_found_definitive(&self) -> bool {
        false
    }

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
        Err(CommitError::OtherError(Error::io(
            "ambiguous transport failure".to_string(),
        )))
    }
}

#[tokio::test]
async fn commit_artifacts_reclaimed_only_on_confirmed_not_published() {
    use crate::commit::CommitArtifacts;

    let table = test_commit_table(2, 1).await;
    let store = table.state.object_store.clone();
    let base = table.state.base.clone();

    // 1. Confirmed NotPublished (e.g. CompositeOperation without opt-in): reclaims data, patch, deletion & index dir.
    let transaction = append_transaction(&table, "early-reject.lance", &[1, 2]).await;
    let Operation::Append { fragments } = &transaction.operation else {
        unreachable!()
    };
    let data_path = base
        .clone()
        .join("data")
        .join(fragments[0].files[0].path.as_str());
    let mut patch_file = fragments[0].files[0].clone();
    patch_file.path = "early-patch.lance".to_string();
    let patch_path = base.clone().join("data").join("early-patch.lance");
    store.put(&patch_path, b"patch-bytes").await.unwrap();
    let del_rel = "_deletions/0-1-99.arrow".to_string();
    let del_path = base.clone().join("_deletions").join("0-1-99.arrow");
    store.put(&del_path, b"del-bytes").await.unwrap();
    let idx_dir = table.indices_dir().join(Uuid::new_v4().to_string());
    let idx_file = idx_dir.clone().join("index.idx");
    store.put(&idx_file, b"index-bytes").await.unwrap();
    assert!(store.exists(&data_path).await.unwrap());
    assert!(store.exists(&patch_path).await.unwrap());
    assert!(store.exists(&del_path).await.unwrap());
    assert!(store.exists(&idx_file).await.unwrap());

    let artifacts = CommitArtifacts::new()
        .with_data_fragments(fragments.clone())
        .with_data_files(vec![patch_file])
        .with_deletion_files(vec![del_rel])
        .with_minted_index_dirs(vec![idx_dir.clone()]);
    let composite_reject = Transaction::new(
        table.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new("step", vec![])])),
        None,
    );
    let err = CommitBuilder::new(Arc::new(table.clone()))
        .with_artifacts(artifacts)
        .execute(composite_reject)
        .await
        .expect_err("unopted composite operation must fail");
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    assert!(!store.exists(&data_path).await.unwrap());
    assert!(!store.exists(&patch_path).await.unwrap());
    assert!(!store.exists(&del_path).await.unwrap());
    assert!(!store.exists(&idx_file).await.unwrap());

    // 2. Timeout / Unknown outcome: artifacts must NOT be deleted.
    let transaction = append_transaction(&table, "timeout-keep.lance", &[3, 4]).await;
    let Operation::Append { fragments } = &transaction.operation else {
        unreachable!()
    };
    let data_path = base
        .clone()
        .join("data")
        .join(fragments[0].files[0].path.as_str());
    let idx_dir = table.indices_dir().join(Uuid::new_v4().to_string());
    let idx_file = idx_dir.clone().join("index.idx");
    store.put(&idx_file, b"index-bytes").await.unwrap();

    let artifacts = CommitArtifacts::new()
        .with_data_fragments(fragments.clone())
        .with_minted_index_dirs(vec![idx_dir.clone()]);
    let err = CommitBuilder::new(Arc::new(table.clone()))
        .with_commit_handler(Arc::new(SlowCommitHandler))
        .with_timeout(Some(Duration::from_millis(1)))
        .with_artifacts(artifacts)
        .execute(transaction)
        .await
        .expect_err("slow handler must time out");
    assert!(matches!(err, Error::Timeout { .. }), "{err}");
    assert!(store.exists(&data_path).await.unwrap());
    assert!(store.exists(&idx_file).await.unwrap());

    // 3. Ambiguous error with non-definitive not-found: artifacts must NOT be deleted.
    let transaction = append_transaction(&table, "ambiguous-keep.lance", &[5, 6]).await;
    let Operation::Append { fragments } = &transaction.operation else {
        unreachable!()
    };
    let data_path = base
        .clone()
        .join("data")
        .join(fragments[0].files[0].path.as_str());
    let artifacts = CommitArtifacts::new().with_data_fragments(fragments.clone());
    let mut publication = ManifestPublication::NotPublished;
    let err = CommitBuilder::new(Arc::new(table.clone()))
        .with_commit_handler(Arc::new(AmbiguousMissingHandler))
        .with_artifacts(artifacts)
        .execute_with_publication(transaction, None, Some(&mut publication))
        .await
        .expect_err("ambiguous error must fail");
    assert!(err.is_commit_status_unknown(), "{err:?}");
    assert_eq!(publication, ManifestPublication::Unknown);
    assert!(store.exists(&data_path).await.unwrap());
}

#[tokio::test]
async fn retry_pinned_decision_on_conflict_and_handle_noop() {
    use crate::commit::{CommitDecision, PreparedCommit};
    use std::sync::atomic::AtomicBool;

    let table = test_commit_table(2, 1).await;
    let initial_version = table.version_id();
    let raced = Arc::new(AtomicBool::new(false));
    let attempts = Arc::new(AtomicU32::new(0));

    let committed = Box::pin(
        CommitBuilder::new(Arc::new(table.clone()))
            .with_max_retries(3)
            .execute_with_decision(|current| {
                let attempt = attempts.fetch_add(1, Ordering::SeqCst) + 1;
                let raced = raced.clone();
                async move {
                    if attempt == 1 && !raced.swap(true, Ordering::SeqCst) {
                        // Race a concurrent commit before returning a pinned decision
                        // so the conditional commit sees ConcurrentVersion and retries.
                        let concurrent = append_transaction(&current, "racer.lance", &[9]).await;
                        CommitBuilder::new(Arc::new(current.clone()))
                            .execute(concurrent)
                            .await
                            .unwrap();
                        let pinned = append_transaction(&current, "pinned.lance", &[10]).await;
                        let Operation::Append { fragments } = &pinned.operation else {
                            unreachable!()
                        };
                        let artifacts = crate::commit::CommitArtifacts::new()
                            .with_data_fragments(fragments.clone());
                        return Ok(CommitDecision::PinnedToReadVersion(
                            PreparedCommit::new(pinned).with_artifacts(artifacts),
                        ));
                    }
                    let retried = append_transaction(&current, "retried.lance", &[11]).await;
                    Ok(CommitDecision::Rebaseable(PreparedCommit::new(retried)))
                }
            }),
    )
    .await
    .expect("pinned commit retry must succeed after concurrent commit");

    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(committed.version_id(), initial_version + 2);
    assert!(
        !table
            .state
            .object_store
            .exists(&table.state.base.join("data").join("pinned.lance"))
            .await
            .unwrap(),
        "artifacts from lost pinned attempt must be reclaimed"
    );

    // NoOp returns the current table without bumping the version.
    let noop = Box::pin(
        CommitBuilder::new(Arc::new(committed.clone()))
            .execute_with_decision(|_| async { Ok(CommitDecision::NoOp) }),
    )
    .await
    .unwrap();
    assert_eq!(noop.version_id(), committed.version_id());
}

#[tokio::test]
async fn detached_commit_reports_manifest_publication() {
    let table = test_commit_table(2, 1).await;
    let tx = append_transaction(&table, "detached-pub.lance", &[1]).await;
    let mut publication = ManifestPublication::NotPublished;
    let committed = CommitBuilder::new(Arc::new(table))
        .with_detached(true)
        .execute_with_publication(tx, None, Some(&mut publication))
        .await
        .unwrap();
    assert_eq!(
        publication,
        ManifestPublication::Published(committed.version_id())
    );
}

#[tokio::test]
async fn execute_with_decision_shares_retry_budget_across_pinned_and_rebaseable() {
    use crate::commit::{CommitDecision, PreparedCommit};
    use std::sync::atomic::AtomicBool;

    // With max_retries=2 (budget=3): 1 pinned conflict leaves 2 attempts (1 initial + 1 retry)
    // for the subsequent Rebaseable decision. Injecting 2 conflicts must exhaust after 2
    // publication attempts on the Rebaseable commit (3 total), not 3.
    let table = test_commit_table(2, 1).await;
    let raced = Arc::new(AtomicBool::new(false));
    let decisions = Arc::new(AtomicU32::new(0));
    let rebase_handler = Arc::new(ConflictHandler {
        conflicts: 2,
        ..Default::default()
    });
    let err = Box::pin(
        CommitBuilder::new(Arc::new(table.clone()))
            .with_commit_handler(rebase_handler.clone())
            .with_max_retries(2)
            .execute_with_decision(|current| {
                let decision = decisions.fetch_add(1, Ordering::SeqCst) + 1;
                let raced = raced.clone();
                async move {
                    if decision == 1 && !raced.swap(true, Ordering::SeqCst) {
                        let concurrent =
                            append_transaction(&current, "racer-budget.lance", &[9]).await;
                        CommitBuilder::new(Arc::new(current.clone()))
                            .execute(concurrent)
                            .await
                            .unwrap();
                        let pinned =
                            append_transaction(&current, "pinned-budget.lance", &[10]).await;
                        return Ok(CommitDecision::PinnedToReadVersion(PreparedCommit::new(
                            pinned,
                        )));
                    }
                    let rebaseable =
                        append_transaction(&current, "rebaseable-budget.lance", &[11]).await;
                    Ok(CommitDecision::Rebaseable(PreparedCommit::new(rebaseable)))
                }
            }),
    )
    .await
    .expect_err("2 conflicts on the remaining 1-retry rebaseable budget must fail");
    assert!(matches!(err, Error::CommitConflict { .. }), "{err}");
    assert!(err.to_string().contains("after 1 retries"), "{err}");
    assert_eq!(decisions.load(Ordering::SeqCst), 2);
    // Pinned attempt does not reach commit_handler (fails in pre-check), so handler sees
    // only the 2 rebaseable attempts (1 initial + 1 retry).
    assert_eq!(rebase_handler.attempts.load(Ordering::SeqCst), 2);

    // With max_retries=0 (budget=1): a single pinned conflict fails immediately without retry.
    let table_zero = test_commit_table(2, 1).await;
    let zero_decisions = Arc::new(AtomicU32::new(0));
    let err = Box::pin(
        CommitBuilder::new(Arc::new(table_zero))
            .with_max_retries(0)
            .execute_with_decision(|current| {
                zero_decisions.fetch_add(1, Ordering::SeqCst);
                async move {
                    let concurrent = append_transaction(&current, "racer-zero.lance", &[1]).await;
                    CommitBuilder::new(Arc::new(current.clone()))
                        .execute(concurrent)
                        .await
                        .unwrap();
                    let pinned = append_transaction(&current, "pinned-zero.lance", &[2]).await;
                    Ok(CommitDecision::PinnedToReadVersion(PreparedCommit::new(
                        pinned,
                    )))
                }
            }),
    )
    .await
    .expect_err("max_retries=0 must not retry after a pinned conflict");
    assert!(crate::commit::ConcurrentVersion::caused(&err), "{err}");
    assert_eq!(zero_decisions.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn execute_with_decision_final_attempt_overwrite_rebases() {
    use crate::commit::{CommitDecision, PreparedCommit};
    use std::sync::atomic::AtomicBool;

    let table = test_commit_table(2, 1).await;
    let initial_version = table.version_id();
    let raced_first = Arc::new(AtomicBool::new(false));
    let decisions = Arc::new(AtomicU32::new(0));

    // Caller configures non-strict max_retries=1 (budget=2). Attempt 1 hits a pinned
    // conflict; attempt 2 is the final attempt (remaining_retries=0) and returns a
    // Rebaseable Overwrite while another concurrent commit lands. It must rebase and
    // commit instead of silently flipping into strict_overwrite mode.
    let committed = Box::pin(
        CommitBuilder::new(Arc::new(table.clone()))
            .with_max_retries(1)
            .execute_with_decision(|current| {
                let decision = decisions.fetch_add(1, Ordering::SeqCst) + 1;
                let raced_first = raced_first.clone();
                async move {
                    if decision == 1 && !raced_first.swap(true, Ordering::SeqCst) {
                        let concurrent = append_transaction(&current, "racer1.lance", &[9]).await;
                        CommitBuilder::new(Arc::new(current.clone()))
                            .execute(concurrent)
                            .await
                            .unwrap();
                        let pinned = append_transaction(&current, "pinned-ow.lance", &[10]).await;
                        return Ok(CommitDecision::PinnedToReadVersion(PreparedCommit::new(
                            pinned,
                        )));
                    }
                    // Land another concurrent commit while deciding so the final-attempt
                    // Overwrite must rebase onto it.
                    let concurrent = append_transaction(&current, "racer2.lance", &[11]).await;
                    CommitBuilder::new(Arc::new(current.clone()))
                        .execute(concurrent)
                        .await
                        .unwrap();
                    let overwrite = Transaction::new(
                        current.version_id(),
                        Operation::Overwrite {
                            fragments: vec![],
                            schema: current.schema().clone(),
                            config_upsert_values: None,
                            initial_bases: None,
                        },
                        None,
                    );
                    Ok(CommitDecision::Rebaseable(PreparedCommit::new(overwrite)))
                }
            }),
    )
    .await
    .expect("final-attempt rebaseable overwrite must rebase when caller set max_retries > 0");

    assert_eq!(decisions.load(Ordering::SeqCst), 2);
    assert_eq!(committed.version_id(), initial_version + 3);
    assert_eq!(committed.count_fragments(), 0);
}

#[derive(Debug, Clone, Copy)]
enum FinalPinnedDecision {
    Append,
    NoOp,
    Invalid,
    Exhausted,
}

#[rstest::rstest]
#[case::last_attempt(FinalPinnedDecision::Append, 2)]
#[case::out_of_retries(FinalPinnedDecision::Exhausted, 1)]
#[case::already_done(FinalPinnedDecision::NoOp, 3)]
#[case::decision_error(FinalPinnedDecision::Invalid, 3)]
#[tokio::test]
async fn pinned_decision_after_two_winners(
    #[case] final_decision: FinalPinnedDecision,
    #[case] retries: u32,
) {
    async fn values(table: &Table) -> Vec<i32> {
        let count = table.count_rows().await.unwrap();
        let offsets = (0..count as u64).collect::<Vec<_>>();
        let data = table
            .take(&offsets, &table.schema().project(&["a"]).unwrap())
            .await
            .unwrap();
        data["a"]
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec()
    }

    let initial = test_commit_table(2, 1).await;
    let mut decided_at = Vec::new();
    let result = Box::pin(
        CommitBuilder::new(Arc::new(initial.clone()))
            .with_max_retries(retries)
            .execute_with_decision(|current| {
                let version = current.version_id();
                decided_at.push(version);
                async move {
                    if version <= 2 {
                        let name = format!("winner-{version}.lance");
                        let winner =
                            append_transaction(&current, &name, &[10 * version as i32]).await;
                        CommitBuilder::new(Arc::new(current.clone()))
                            .execute(winner)
                            .await?;
                    } else {
                        match final_decision {
                            FinalPinnedDecision::NoOp => return Ok(CommitDecision::NoOp),
                            FinalPinnedDecision::Invalid => {
                                return Err(Error::invalid_input("decision rejected at v3"));
                            }
                            FinalPinnedDecision::Exhausted => {
                                panic!("a third decision exceeds one retry")
                            }
                            FinalPinnedDecision::Append => {}
                        }
                    }
                    let name = format!("candidate-{version}.lance");
                    let candidate = append_transaction(&current, &name, &[-(version as i32)]).await;
                    Ok(CommitDecision::PinnedToReadVersion(PreparedCommit::new(
                        candidate,
                    )))
                }
            }),
    )
    .await;

    let mut expected = vec![0, 1, 10, 20];
    match final_decision {
        FinalPinnedDecision::Append => {
            expected.push(-3);
            let committed = result.unwrap();
            assert_eq!(committed.version_id(), 4);
            assert_eq!(values(&committed).await, expected);
        }
        FinalPinnedDecision::NoOp => {
            let current = result.unwrap();
            assert_eq!(current.version_id(), 3);
            assert_eq!(values(&current).await, expected);
        }
        FinalPinnedDecision::Invalid => {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains("decision rejected at v3"));
        }
        FinalPinnedDecision::Exhausted => assert!(crate::commit::ConcurrentVersion::caused(
            &result.unwrap_err()
        )),
    }
    let expected_decisions: &[u64] = if retries == 1 { &[1, 2] } else { &[1, 2, 3] };
    assert_eq!(decided_at, expected_decisions);
    let head = crate::TableBuilder::from_uri(initial.uri())
        .with_session(initial.session())
        .load()
        .await
        .unwrap();
    assert_eq!(
        head.version_id(),
        if matches!(final_decision, FinalPinnedDecision::Append) {
            4
        } else {
            3
        }
    );
    assert_eq!(values(&head).await, expected);
    assert_eq!(values(&initial).await, [0, 1]);
}
