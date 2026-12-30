// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow_array::{Int32Array, RecordBatch};
use lance_core::utils::address::RowAddress;
use lance_core::utils::row_addr_remap::{GroupInput, RowAddrRemap};
use lance_file::version::ConcreteFileVersion;
use lance_table::format::overlay::DataOverlayFile;
use roaring::RoaringTreemap;
use rstest::rstest;

fn rewrite(table: &Table, new_fragments: Vec<Fragment>) -> Transaction {
    Transaction::new_from_version(
        table.version_id(),
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: table.fragments().as_ref().clone(),
                new_fragments,
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
    )
}

async fn write_output(table: &Table, id: u64, values: &[i32]) -> Fragment {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::from(table.schema())),
        vec![
            Arc::new(Int32Array::from_iter_values(values.iter().copied())),
            Arc::new(Int32Array::from(vec![Some(0); values.len()])),
        ],
    )
    .unwrap();
    let file = crate::test_util::write_file(
        &table.state.storage,
        &table.state.base,
        "output.lance",
        &batch,
        ConcreteFileVersion::V2_1,
    )
    .await;
    Fragment {
        files: vec![file],
        ..Fragment::new(id).with_physical_rows(values.len())
    }
}

fn delete(updated_fragments: Vec<Fragment>, deleted_fragment_ids: Vec<u64>) -> Operation {
    Operation::Delete {
        updated_fragments,
        deleted_fragment_ids,
        predicate: "test predicate".to_string(),
    }
}

fn update(
    updated_fragments: Vec<Fragment>,
    removed_fragment_ids: Vec<u64>,
    new_fragments: Vec<Fragment>,
    update_mode: Option<UpdateMode>,
) -> Operation {
    Operation::Update {
        updated_fragments,
        removed_fragment_ids,
        new_fragments,
        fields_modified: vec![],
        mem_wal_dir_id: None,
        compacted_sstables: vec![],
        fields_for_preserving_frag_bitmap: vec![],
        update_mode,
        inserted_rows_filter: None,
        updated_fragment_offsets: None,
    }
}

async fn commit_delete(table: &Table, rows: &[(u64, &[u32])]) -> (Table, Transaction) {
    let mut changed = Vec::with_capacity(rows.len());
    for &(id, offsets) in rows {
        let mut fragment = table.manifest.find_present_fragment(id).unwrap().clone();
        changed.push(apply_deletion(offsets, &mut fragment, table).await);
    }
    let transaction = Transaction::new_from_version(table.version_id(), delete(changed, vec![]));
    let latest = CommitBuilder::new(Arc::new(table.clone()))
        .execute(transaction.clone())
        .await
        .unwrap();
    (latest, transaction)
}

async fn folded_offsets(table: &Table, fragment: &Fragment) -> Vec<u32> {
    read_table_deletion_file(table, fragment.id, fragment.deletion_file.as_ref().unwrap())
        .await
        .unwrap()
        .to_sorted_iter()
        .collect()
}

fn row_addr(fragment_id: u32, offset: u32) -> u64 {
    RowAddress::new_from_parts(fragment_id, offset).into()
}

fn assert_retryable(error: Error, reason: &str) {
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );
    assert!(error.to_string().contains(reason), "{error}");
}

#[derive(Debug)]
enum Change {
    Delete,
    Update(Option<UpdateMode>),
}

#[rstest]
#[case::bare_delete(Change::Delete, false, false)]
#[case::bare_update(Change::Update(Some(RewriteRows)), false, false)]
#[case::rewrite_columns(Change::Update(Some(RewriteColumns)), false, true)]
#[case::unknown_mode(Change::Update(None), false, true)]
#[case::remove_by_delete(Change::Delete, true, true)]
#[case::remove_by_update(Change::Update(Some(RewriteRows)), true, true)]
#[tokio::test]
async fn rewrite_rejects_unsupported_changes(
    #[case] change: Change,
    #[case] remove: bool,
    #[case] ordered: bool,
) {
    let table = test_dataset(4, 1).await;
    let pending = rewrite(&table, vec![Fragment::new(2).with_physical_rows(4)]);
    let mut rebase = TransactionRebase::try_new(&table, pending, None)
        .await
        .unwrap();
    if ordered {
        rebase = rebase.with_rewrite_row_mapping(RewriteRowMapping::OrderedCompaction);
    }
    let mut source = table.fragments()[0].clone();
    let (changed, removed) = if remove {
        (vec![], vec![source.id])
    } else {
        (
            vec![apply_deletion(&[0], &mut source, &table).await],
            vec![],
        )
    };
    let operation = match change {
        Change::Update(mode) => update(changed, removed, vec![], mode),
        Change::Delete => delete(changed, removed),
    };
    let concurrent = Transaction::new_from_version(table.version_id(), operation);
    let error = rebase
        .check_txn(&concurrent, table.version_id() + 1)
        .unwrap_err();
    assert_retryable(error, "preempted by concurrent transaction");
}

#[rstest]
#[case::partial_delete(false)]
#[case::rewrite_rows(true)]
#[tokio::test]
async fn ordered_compaction_folds_only_post_scan_deletions(#[case] is_update: bool) {
    let base = test_dataset(6, 1).await;
    let (read, _) = commit_delete(&base, &[(0, &[1])]).await;
    let pending = rewrite(&read, vec![Fragment::new(2).with_physical_rows(5)]);
    let mut source = read.fragments()[0].clone();
    let changed = apply_deletion(&[2], &mut source, &read).await;
    let operation = if is_update {
        let replacement = write_output(&read, 0, &[102]).await;
        update(vec![changed], vec![], vec![replacement], Some(RewriteRows))
    } else {
        delete(vec![changed], vec![])
    };
    let concurrent = Transaction::new_from_version(read.version_id(), operation);
    let latest = CommitBuilder::new(Arc::new(read.clone()))
        .execute(concurrent.clone())
        .await
        .unwrap();
    let mut rebase = TransactionRebase::try_new(&read, pending, None)
        .await
        .unwrap()
        .with_rewrite_row_mapping(RewriteRowMapping::OrderedCompaction);
    rebase.check_txn(&concurrent, latest.version_id()).unwrap();
    let Operation::Rewrite { groups, .. } = rebase.finish(&latest).await.unwrap().operation else {
        panic!("expected a rewrite");
    };
    assert_eq!(
        folded_offsets(&latest, &groups[0].new_fragments[0]).await,
        [1]
    );
    assert_eq!(
        groups[0].old_fragments[0].deletion_file,
        latest.fragments()[0].deletion_file
    );
}

#[tokio::test]
async fn ordered_compaction_crosses_fragment_boundaries_in_group_order() {
    let base = test_dataset(8, 2).await;
    let (read, _) = commit_delete(&base, &[(0, &[1]), (1, &[0])]).await;
    let mut pending = rewrite(
        &read,
        vec![
            Fragment::new(2).with_physical_rows(2),
            Fragment::new(3).with_physical_rows(4),
        ],
    );
    let Operation::Rewrite { groups, .. } = &mut pending.operation else {
        unreachable!()
    };
    // The live rows are [5, 6] [7, 0, 2, 3] in the two output fragments.
    groups[0].old_fragments.reverse();
    let (latest, concurrent) = commit_delete(&read, &[(0, &[2]), (1, &[1, 3])]).await;
    let mut rebase = TransactionRebase::try_new(&read, pending, None)
        .await
        .unwrap()
        .with_rewrite_row_mapping(RewriteRowMapping::OrderedCompaction);
    rebase.check_txn(&concurrent, latest.version_id()).unwrap();
    let Operation::Rewrite { groups, .. } = rebase.finish(&latest).await.unwrap().operation else {
        panic!("expected a rewrite");
    };
    let outputs = &groups[0].new_fragments;
    assert_eq!(folded_offsets(&latest, &outputs[0]).await, [0]);
    assert_eq!(folded_offsets(&latest, &outputs[1]).await, [0, 2]);
}

#[tokio::test]
async fn explicit_change_of_address_rebases_through_commit_builder() {
    let base = test_dataset(4, 1).await;
    let output = write_output(&base, 1, &[1, 3, 0, 2]).await;
    let pending = rewrite(&base, vec![output]);
    let (latest, _) = commit_delete(&base, &[(0, &[0, 2])]).await;
    let mapping = RowAddrRemap::direct(HashMap::from([
        (row_addr(0, 0), Some(row_addr(1, 2))),
        (row_addr(0, 1), Some(row_addr(1, 0))),
        (row_addr(0, 2), Some(row_addr(1, 3))),
        (row_addr(0, 3), Some(row_addr(1, 1))),
    ]));
    let committed = CommitBuilder::new(Arc::new(latest))
        .with_change_of_address(Arc::new(mapping))
        .execute(pending)
        .await
        .unwrap();
    let destination = committed.manifest.find_present_fragment(1).unwrap();
    assert_eq!(folded_offsets(&committed, destination).await, [2, 3]);
}

#[tokio::test]
async fn explicit_compact_change_of_address_rebases_through_commit_builder() {
    let base = test_dataset(8, 2).await;
    let (read, _) = commit_delete(&base, &[(0, &[1]), (1, &[0])]).await;
    let out0 = write_output(&read, 2, &[5, 6]).await;
    let out1 = write_output(&read, 3, &[7, 0, 2, 3]).await;
    let mut pending = rewrite(&read, vec![out0, out1]);
    let Operation::Rewrite { groups, .. } = &mut pending.operation else {
        unreachable!()
    };
    // Non-ascending source order: fragment 1 (rows 5, 6, 7) then fragment 0 (rows 0, 2, 3).
    groups[0].old_fragments.reverse();
    let (latest, _) = commit_delete(&read, &[(0, &[2]), (1, &[1, 3])]).await;
    let live = RoaringTreemap::from_iter([
        row_addr(0, 0),
        row_addr(0, 2),
        row_addr(0, 3),
        row_addr(1, 1),
        row_addr(1, 2),
        row_addr(1, 3),
    ]);
    let mapping = RowAddrRemap::compact([GroupInput {
        rewritten_old_row_addrs: live,
        old_frag_ids: vec![1, 0],
        new_frags: vec![(2, 2), (3, 4)],
    }])
    .unwrap();
    let committed = CommitBuilder::new(Arc::new(latest))
        .with_change_of_address(Arc::new(mapping))
        .execute(pending)
        .await
        .unwrap();
    let dest0 = committed.manifest.find_present_fragment(2).unwrap();
    let dest1 = committed.manifest.find_present_fragment(3).unwrap();
    assert_eq!(folded_offsets(&committed, dest0).await, [0]);
    assert_eq!(folded_offsets(&committed, dest1).await, [0, 2]);
}

#[tokio::test]
async fn multi_group_retry_preserves_first_group_and_folds_second() {
    let read = test_dataset(8, 2).await;
    let out0 = write_output(&read, 2, &[0, 1, 2, 3]).await;
    let out1 = write_output(&read, 3, &[4, 5, 6, 7]).await;
    let pending = Transaction::new_from_version(
        read.version_id(),
        Operation::Rewrite {
            groups: vec![
                RewriteGroup {
                    old_fragments: vec![read.fragments()[0].clone()],
                    new_fragments: vec![out0],
                },
                RewriteGroup {
                    old_fragments: vec![read.fragments()[1].clone()],
                    new_fragments: vec![out1],
                },
            ],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
    );
    let had_initial = rewrite_has_dest_deletions(&pending.operation);
    assert!(!had_initial);

    // Attempt 1 sees a concurrent delete on group 0 and writes group 0's deletion file.
    let (v1, del0) = commit_delete(&read, &[(0, &[1, 3])]).await;
    let mut attempt1 = TransactionRebase::try_new(&read, pending, None)
        .await
        .unwrap()
        .with_read_version_dataset(&read)
        .with_rewrite_had_initial_dest_deletions(had_initial)
        .with_rewrite_row_mapping(RewriteRowMapping::OrderedCompaction);
    attempt1.check_txn(&del0, v1.version_id()).unwrap();
    let after_attempt1 = attempt1.finish(&v1).await.unwrap();

    // Attempt 2 starts from the attempt-1 transaction and sees a concurrent delete on group 1.
    let (v2, del1) = commit_delete(&v1, &[(1, &[0, 2])]).await;
    let mut attempt2 = TransactionRebase::try_new(&read, after_attempt1, None)
        .await
        .unwrap()
        .with_read_version_dataset(&read)
        .with_rewrite_had_initial_dest_deletions(had_initial)
        .with_rewrite_row_mapping(RewriteRowMapping::OrderedCompaction);
    attempt2.check_txn(&del1, v2.version_id()).unwrap();
    let Operation::Rewrite { groups, .. } = attempt2.finish(&v2).await.unwrap().operation else {
        panic!("expected a rewrite");
    };
    assert_eq!(
        folded_offsets(&v2, &groups[0].new_fragments[0]).await,
        [1, 3]
    );
    assert_eq!(
        folded_offsets(&v2, &groups[1].new_fragments[0]).await,
        [0, 2]
    );
}

#[derive(Debug)]
enum InvalidInput {
    Unassigned,
    MissingSourceCount,
    MissingDestinationCount,
    InitialDeletions,
    UncoveredTransition,
    DuplicateSource,
    Conservation,
    MissingSource,
    ChangedFiles,
    ChangedRows,
    ChangedOverlays,
    ShrunkDeletions,
}

#[rstest]
#[case::unassigned(InvalidInput::Unassigned, None)]
#[case::missing_source_count(InvalidInput::MissingSourceCount, None)]
#[case::missing_destination_count(InvalidInput::MissingDestinationCount, None)]
#[case::initial_deletions(InvalidInput::InitialDeletions, None)]
#[case::uncovered_transition(InvalidInput::UncoveredTransition, None)]
#[case::duplicate_source(InvalidInput::DuplicateSource, Some("duplicate source fragment id"))]
#[case::conservation(InvalidInput::Conservation, Some("new fragments hold"))]
#[case::missing_source(InvalidInput::MissingSource, Some("no longer present"))]
#[case::changed_files(InvalidInput::ChangedFiles, Some("changed row layout"))]
#[case::changed_rows(InvalidInput::ChangedRows, Some("changed row layout"))]
#[case::changed_overlays(InvalidInput::ChangedOverlays, Some("overlays"))]
#[case::shrunk(InvalidInput::ShrunkDeletions, Some("deletion vector shrank"))]
#[tokio::test]
async fn rewrite_rejects_invalid_fragments(
    #[case] invalid: InvalidInput,
    #[case] finish_error: Option<&str>,
) {
    let base = test_dataset(4, 1).await;
    let (read, _) = commit_delete(&base, &[(0, &[1])]).await;
    let (mut latest, concurrent) = commit_delete(&read, &[(0, &[2])]).await;
    let mut pending = rewrite(&read, vec![Fragment::new(1).with_physical_rows(3)]);
    let Operation::Rewrite { groups, .. } = &mut pending.operation else {
        unreachable!()
    };
    let group = &mut groups[0];
    let current = Arc::make_mut(&mut Arc::make_mut(&mut latest.manifest).fragments);
    match invalid {
        InvalidInput::Unassigned => group.new_fragments[0].id = 0,
        InvalidInput::MissingSourceCount => group.old_fragments[0].physical_rows = None,
        InvalidInput::MissingDestinationCount => group.new_fragments[0].physical_rows = None,
        InvalidInput::InitialDeletions => {
            apply_deletion(&[0], &mut group.new_fragments[0], &read).await;
        }
        InvalidInput::UncoveredTransition => {}
        InvalidInput::DuplicateSource => {
            let dup = group.old_fragments[0].clone();
            group.old_fragments.push(dup);
        }
        InvalidInput::Conservation => group.new_fragments[0].physical_rows = Some(2),
        InvalidInput::MissingSource => current.clear(),
        InvalidInput::ChangedFiles => current[0].files[0].path = "other.lance".into(),
        InvalidInput::ChangedRows => current[0].physical_rows = Some(5),
        InvalidInput::ChangedOverlays => current[0].overlays.push(DataOverlayFile {
            data_file: DataFile::new_legacy_from_fields("overlay.lance", vec![0], None),
            coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0])),
            committed_version: 0,
        }),
        InvalidInput::ShrunkDeletions => current[0].deletion_file = None,
    }
    let mut rebase = TransactionRebase::try_new(&read, pending, None)
        .await
        .unwrap();
    if matches!(invalid, InvalidInput::UncoveredTransition) {
        rebase.reuse.added_transitions = Some(vec![Transition::default()]);
    } else {
        rebase = rebase.with_rewrite_row_mapping(RewriteRowMapping::OrderedCompaction);
    }
    let checked = rebase.check_txn(&concurrent, latest.version_id());
    if let Some(reason) = finish_error {
        checked.unwrap();
        assert_retryable(rebase.finish(&latest).await.unwrap_err(), reason);
    } else {
        assert_retryable(checked.unwrap_err(), "preempted by concurrent transaction");
    }
}

#[rstest]
#[case::missing_delta(2, None, "outside compaction mapping")]
#[case::lost_delta(2, Some(None), "scan-time deletion state")]
#[case::moves_scan_deletion(1, Some(Some(row_addr(1, 1))), "scan-time deletion state")]
#[case::wrong_group(2, Some(Some(row_addr(2, 0))), "outside its rewrite group")]
#[case::out_of_bounds(2, Some(Some(row_addr(1, 3))), "invalid or duplicate")]
#[case::duplicate(2, Some(Some(row_addr(1, 0))), "invalid or duplicate")]
#[tokio::test]
async fn explicit_mapping_rejects_invalid_deletions(
    #[case] offset: u32,
    #[case] target: Option<Option<u64>>,
    #[case] reason: &str,
) {
    let base = test_dataset(4, 1).await;
    let (read, _) = commit_delete(&base, &[(0, &[1])]).await;
    let pending = rewrite(&read, vec![Fragment::new(1).with_physical_rows(3)]);
    let (latest, concurrent) = commit_delete(&read, &[(0, &[0, 2])]).await;
    let mut map = HashMap::from([
        (row_addr(0, 0), Some(row_addr(1, 0))),
        (row_addr(0, 1), None),
        (row_addr(0, 2), Some(row_addr(1, 1))),
        (row_addr(0, 3), Some(row_addr(1, 2))),
    ]);
    if let Some(target) = target {
        map.insert(row_addr(0, offset), target);
    } else {
        map.remove(&row_addr(0, offset));
    }
    let mapping = RewriteRowMapping::Explicit(Arc::new(RowAddrRemap::direct(map)));
    let mut rebase = TransactionRebase::try_new(&read, pending, None)
        .await
        .unwrap()
        .with_rewrite_row_mapping(mapping);
    rebase.check_txn(&concurrent, latest.version_id()).unwrap();
    assert_retryable(rebase.finish(&latest).await.unwrap_err(), reason);
}
