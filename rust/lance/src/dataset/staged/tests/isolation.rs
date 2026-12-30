// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::FeatureChange;
use lance_table::feature_flags::Feature;
use lance_table::transaction::Operation;

fn staged_history(tx: &StagedTransaction) -> (String, Vec<String>) {
    let steps = tx
        .state
        .changes
        .steps()
        .iter()
        .map(|step| step.description.clone())
        .collect();
    (tx.id().to_owned(), steps)
}

async fn assert_history(dataset: &Dataset, expected: (String, Vec<String>)) {
    let recorded = dataset.read_transaction().await.unwrap().unwrap();
    let Operation::CompositeOperation(operation) = recorded.operation else {
        panic!("expected a composite transaction");
    };
    let descriptions = operation
        .steps
        .into_iter()
        .map(|step| step.description)
        .collect::<Vec<_>>();
    assert_eq!((recorded.uuid, descriptions), expected);
}

#[derive(Clone, Copy, Debug)]
enum Disposition {
    Commit,
    Abort,
    Drop,
}

#[rstest]
#[case::left_wins(true, Disposition::Commit)]
#[case::right_wins(false, Disposition::Commit)]
#[case::peer_aborts(true, Disposition::Abort)]
#[case::peer_drops(false, Disposition::Drop)]
#[tokio::test]
async fn private_transactions_keep_their_own_rows(
    #[case] first_wins: bool,
    #[case] disposition: Disposition,
) {
    let dir = TempStrDir::default();
    let base = InsertBuilder::new(dir.as_str())
        .execute(vec![id_batch([0, 1])])
        .await
        .unwrap();
    let mut first = base.begin_experimental_transaction().await.unwrap();
    let mut second = base.begin_experimental_transaction().await.unwrap();
    first.append(vec![id_batch([10])]).await.unwrap();
    second.append(vec![id_batch([20])]).await.unwrap();
    assert_eq!(first.delete("id = 0").await.unwrap(), 1);
    assert_eq!(second.delete("id = 1").await.unwrap(), 1);

    let (mut owner, mut peer, expected, private) = if first_wins {
        (first, second, [1, 10], [0, 20])
    } else {
        (second, first, [0, 20], [1, 10])
    };
    let owner_scan = owner.scan().unwrap();
    let peer_scan = peer.scan().unwrap();
    let public = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(public.version_id(), 1);
    assert_eq!(ids(&public).await, [0, 1]);
    let expected_history = staged_history(&owner);
    assert_ne!(peer.id(), owner.id());
    let contender = match disposition {
        Disposition::Commit => Some(peer),
        Disposition::Abort => {
            peer.abort();
            None
        }
        Disposition::Drop => {
            drop(peer);
            None
        }
    };
    owner.commit().await.unwrap();
    // A confirmed conflict can reclaim the losing writer's private files.
    assert_eq!(scan_ids(&peer_scan).await, private);
    if let Some(contender) = contender {
        let error = contender.commit().await.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert!(
            error.to_string().contains("latest version advanced"),
            "{error}"
        );
    }
    assert_eq!(scan_ids(&owner_scan).await, expected);
    let head = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(head.version_id(), 2);
    assert_eq!(ids(&head).await, expected);
    assert_history(&head, expected_history).await;
    assert_eq!(ids(&public).await, [0, 1]);
}

#[derive(Clone, Copy, Debug)]
enum Statement {
    Append,
    Update,
    Delete,
}

#[rstest]
#[case::append_update_delete([Statement::Append, Statement::Update, Statement::Delete], true)]
#[case::append_delete_update([Statement::Append, Statement::Delete, Statement::Update], false)]
#[case::update_append_delete([Statement::Update, Statement::Append, Statement::Delete], false)]
#[case::update_delete_append([Statement::Update, Statement::Delete, Statement::Append], true)]
#[case::delete_append_update([Statement::Delete, Statement::Append, Statement::Update], true)]
#[case::delete_update_append([Statement::Delete, Statement::Update, Statement::Append], false)]
#[tokio::test]
async fn mixed_statements_match_the_private_snapshot_at_each_step(
    #[case] statements: [Statement; 3],
    #[case] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let base = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: stable_row_ids,
            features: FeatureChange::enabling([Feature::DeletionFilePaths]),
            ..Default::default()
        })
        .execute(vec![id_batch([1, 2, 4])])
        .await
        .unwrap();
    let mut tx = base.begin_experimental_transaction().await.unwrap();
    let mut rows = vec![1, 2, 4];
    let mut snapshots = Vec::new();
    let mut step_names = Vec::new();
    for statement in statements {
        match statement {
            Statement::Append => {
                tx.append(vec![id_batch([2, 3])]).await.unwrap();
                rows.extend([2, 3]);
            }
            Statement::Update => {
                let mut matches = 0;
                for id in &mut rows {
                    if *id == 2 {
                        *id += 10;
                        matches += 1;
                    }
                }
                let affected = tx
                    .update()
                    .unwrap()
                    .update_where("id = 2")
                    .unwrap()
                    .set("id", "id + 10")
                    .unwrap()
                    .execute()
                    .await
                    .unwrap();
                assert_eq!(affected, matches);
            }
            Statement::Delete => {
                let before = rows.len();
                rows.retain(|id| *id < 3);
                let matches = before - rows.len();
                assert_eq!(tx.delete("id >= 3").await.unwrap(), matches as u64);
            }
        }
        rows.sort_unstable();
        let steps = tx.state.changes.steps();
        assert_eq!(steps.len(), step_names.len() + 1);
        step_names.push(steps.last().unwrap().description.clone());
        snapshots.push((tx.scan().unwrap(), rows.clone()));
    }

    let public = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(public.version_id(), 1);
    assert_eq!(ids(&public).await, [1, 2, 4]);
    let expected_history = (tx.id().to_owned(), step_names);
    tx.commit().await.unwrap();
    for (scanner, expected) in snapshots {
        assert_eq!(scan_ids(&scanner).await, expected);
    }
    let head = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(head.version_id(), 2);
    assert_eq!(ids(&head).await, rows);
    assert_history(&head, expected_history).await;
    assert_eq!(ids(&public).await, [1, 2, 4]);
}

#[tokio::test]
async fn failed_append_between_valid_statements_stays_out_of_public_history() {
    let dir = TempStrDir::default();
    let base = InsertBuilder::new(dir.as_str())
        .execute(vec![id_batch([1, 2])])
        .await
        .unwrap();
    let mut tx = base.begin_experimental_transaction().await.unwrap();
    assert_eq!(tx.delete("id = 1").await.unwrap(), 1);
    let before_failure = tx.scan().unwrap();
    let marker = id_batch([70, 71]);
    let source = RecordBatchStreamAdapter::new(
        marker.schema(),
        futures::stream::iter([
            Ok(marker),
            Err(DataFusionError::Execution("source stopped".into())),
        ]),
    );
    let error = tx
        .append_stream_with_params(
            Box::pin(source) as SendableRecordBatchStream,
            &WriteParams {
                max_rows_per_file: 1,
                ..append_params()
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::Execution { .. }), "{error}");
    assert!(error.to_string().contains("source stopped"), "{error}");
    assert_eq!(scan_ids(&tx.scan().unwrap()).await, [2]);
    tx.append(vec![id_batch([3])]).await.unwrap();
    let public = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(public.version_id(), 1);
    assert_eq!(ids(&public).await, [1, 2]);
    let expected_history = staged_history(&tx);
    tx.commit().await.unwrap();
    assert_eq!(scan_ids(&before_failure).await, [2]);
    let head = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(head.version_id(), 2);
    assert_eq!(ids(&head).await, [2, 3]);
    assert_eq!(expected_history.1.len(), 2);
    assert_history(&head, expected_history).await;
}

#[rstest]
#[case::delete_match(true, true)]
#[case::delete_no_match(true, false)]
#[case::update_match(false, true)]
#[case::update_no_match(false, false)]
#[tokio::test]
async fn staged_predicate_keeps_its_original_matches_after_a_concurrent_insert(
    #[case] delete: bool,
    #[case] initial_match: bool,
) {
    let dir = TempStrDir::default();
    let base = InsertBuilder::new(dir.as_str())
        .execute(vec![id_batch([1, 8])])
        .await
        .unwrap();
    let mut tx = base.begin_experimental_transaction().await.unwrap();
    // Even a zero-match statement runs in a transaction with a real write to publish.
    tx.append(vec![id_batch([20])]).await.unwrap();
    let predicate = if initial_match { "id < 5" } else { "id = 2" };
    let affected = if delete {
        tx.delete(predicate).await.unwrap()
    } else {
        tx.update()
            .unwrap()
            .update_where(predicate)
            .unwrap()
            .set("id", "id + 10")
            .unwrap()
            .execute()
            .await
            .unwrap()
    };
    assert_eq!(affected, u64::from(initial_match));

    // Both predicates match the new key 2. Scanning the transaction here would pin its base.
    let other = InsertBuilder::new(Arc::new(base.clone()))
        .with_params(&append_params())
        .execute(vec![id_batch([2, 9])])
        .await
        .unwrap();
    assert_eq!(other.version_id(), 2);
    let expected_history = staged_history(&tx);
    tx.commit().await.unwrap();
    let head = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(head.version_id(), 3);
    let expected: &[i32] = match (initial_match, delete) {
        (true, true) => &[2, 8, 9, 20],
        (true, false) => &[2, 8, 9, 11, 20],
        (false, _) => &[1, 2, 8, 9, 20],
    };
    assert_eq!(ids(&head).await, expected);
    assert_history(&head, expected_history).await;
    assert_eq!(ids(&other).await, [1, 2, 8, 9]);
    assert_eq!(ids(&base).await, [1, 8]);
}
