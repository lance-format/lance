// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use lance_table::format::overlay::TOMBSTONE_FIELD_ID;
use lance_table::transaction::action::{
    Action as TxnAction, CompositeOperation, FieldRef, Ref as ActionRef, TombstoneFieldData,
    UserStep,
};

#[test]
fn test_mem_wal_install_conflicts_with_merge() {
    let mem_wal_index = IndexMetadata {
        uuid: uuid::Uuid::new_v4(),
        name: MEM_WAL_INDEX_NAME.to_string(),
        fields: vec![],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: None,
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
    };
    let column_index = IndexMetadata {
        uuid: uuid::Uuid::new_v4(),
        name: "btree".to_string(),
        ..mem_wal_index.clone()
    };
    let merge = Transaction::new(
        0,
        Operation::Merge {
            fragments: vec![],
            schema: lance_core::datatypes::Schema::default(),
            preserves_nullability: true,
        },
        None,
    );

    // Install rebasing over a committed Merge conflicts; a column index
    // stays compatible.
    for (index, conflicts) in [(mem_wal_index.clone(), true), (column_index, false)] {
        let txn = Transaction::new(
            0,
            Operation::CreateIndex {
                new_indices: vec![index],
                removed_indices: vec![],
            },
            None,
        );
        let mut rebase = TransactionRebase {
            row_history: None,
            transaction: txn,
            initial_fragments: HashMap::new(),
            modified_fragment_ids: HashSet::new(),
            affected_rows: None,
            frag_reuse_base: None,
            conflicting_mem_wal_compacted_sstables: Vec::new(),
            current_lineage: None,
            untagged_reuse: None,
            current_live: None,
            current_schema: None,
            read_fragments: None,
            read_schema: None,
            reuse: Default::default(),
            staged_replay: false,
            window_bounds: Default::default(),
        };
        let result = rebase.check_txn(&merge, 1);
        assert_eq!(result.is_err(), conflicts, "{result:?}");
    }

    // And the reverse: a Merge rebasing over a committed install conflicts.
    let install = Transaction::new(
        0,
        Operation::CreateIndex {
            new_indices: vec![mem_wal_index],
            removed_indices: vec![],
        },
        None,
    );
    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: merge,
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };
    let result = rebase.check_txn(&install, 1);
    assert!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        "{result:?}"
    );
}

#[test]
fn test_create_index_conflicts_only_on_same_name() {
    let index0 = IndexMetadata {
        uuid: uuid::Uuid::new_v4(),
        name: "test".to_string(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: None,
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
    };
    let index1 = IndexMetadata {
        uuid: uuid::Uuid::new_v4(),
        name: "other".to_string(),
        ..index0.clone()
    };

    let txn = Transaction::new(
        0,
        Operation::CreateIndex {
            new_indices: vec![index0.clone()],
            removed_indices: vec![],
        },
        None,
    );
    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: txn,
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };

    let same_name = Transaction::new(
        0,
        Operation::CreateIndex {
            new_indices: vec![IndexMetadata {
                uuid: uuid::Uuid::new_v4(),
                ..index0
            }],
            removed_indices: vec![],
        },
        None,
    );
    let different_name = Transaction::new(
        0,
        Operation::CreateIndex {
            new_indices: vec![index1],
            removed_indices: vec![],
        },
        None,
    );

    let same_name_result = rebase.check_txn(&same_name, 1);
    assert!(
        matches!(same_name_result, Err(Error::RetryableCommitConflict { .. })),
        "Expected retryable conflict for same-name CreateIndex, got {:?}",
        same_name_result
    );

    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: Transaction::new(
            0,
            Operation::CreateIndex {
                new_indices: vec![IndexMetadata {
                    uuid: uuid::Uuid::new_v4(),
                    name: "test".to_string(),
                    fields: vec![0],
                    covering_fields: vec![],
                    dataset_version: 1,
                    fragment_bitmap: None,
                    index_details: None,
                    index_version: 0,
                    created_at: None,
                    base_id: None,
                    files: None,
                    clustering_id: None,
                    metadata: Default::default(),
                }],
                removed_indices: vec![],
            },
            None,
        ),
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };
    let different_name_result = rebase.check_txn(&different_name, 1);
    assert!(
        different_name_result.is_ok(),
        "Expected compatibility for different-name CreateIndex, got {:?}",
        different_name_result
    );
}

#[rstest::rstest]
#[case::optimize_after_drop(false, true)]
#[case::drop_after_optimize(true, true)]
#[case::append_segment_after_drop(false, false)]
#[case::drop_after_append_segment(true, false)]
fn test_create_index_conflicts_with_concurrent_drop(
    #[case] drop_is_current: bool,
    #[case] maintenance_replaces_existing: bool,
) {
    let existing = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "test".to_string(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: None,
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
    };
    let drop_operation = Operation::CreateIndex {
        new_indices: vec![],
        removed_indices: vec![existing.clone()],
    };
    let maintenance_operation = Operation::CreateIndex {
        new_indices: vec![IndexMetadata {
            uuid: Uuid::new_v4(),
            ..existing.clone()
        }],
        removed_indices: maintenance_replaces_existing
            .then(|| existing.clone())
            .into_iter()
            .collect(),
    };
    let (current_operation, committed_operation) = if drop_is_current {
        (drop_operation, maintenance_operation)
    } else {
        (maintenance_operation, drop_operation)
    };

    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: Transaction::new(0, current_operation, None),
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };
    let result = rebase.check_txn(&Transaction::new(0, committed_operation, None), 1);

    assert!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        "Expected a retryable conflict between index maintenance and drop, got {result:?}"
    );
    let message = result.unwrap_err().to_string();
    assert!(
        message.contains("preempted by concurrent transaction") && message.contains("version 1"),
        "Unexpected conflict message: {message}"
    );
}

#[test]
fn test_concurrent_index_drops_are_compatible() {
    let existing = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "test".to_string(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: None,
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
    };
    let drop_operation = Operation::CreateIndex {
        new_indices: vec![],
        removed_indices: vec![existing],
    };
    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: Transaction::new(0, drop_operation.clone(), None),
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };

    let result = rebase.check_txn(&Transaction::new(0, drop_operation, None), 1);

    assert!(
        result.is_ok(),
        "Concurrent drops of the same index should be idempotent, got {result:?}"
    );
}

#[test]
fn test_index_replacement_compatible_with_removing_disjoint_segment() {
    let index = |uuid| IndexMetadata {
        uuid,
        name: "test".to_string(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: None,
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
    };
    let replaced = index(Uuid::new_v4());
    let concurrently_removed = index(Uuid::new_v4());
    let replacement_operation = Operation::CreateIndex {
        new_indices: vec![index(Uuid::new_v4())],
        removed_indices: vec![replaced],
    };
    let removal_operation = Operation::CreateIndex {
        new_indices: vec![],
        removed_indices: vec![concurrently_removed],
    };
    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: Transaction::new(0, replacement_operation, None),
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };

    let result = rebase.check_txn(&Transaction::new(0, removal_operation, None), 1);

    assert!(
        result.is_ok(),
        "Replacing one segment should be compatible with removing another, got {result:?}"
    );
}

#[test]
fn test_create_ngram_index_conflicts_with_overlapping_deferred_rewrite() {
    let ngram_index = |fragment_id| IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "text_ngram".to_string(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: Some(RoaringBitmap::from_iter([fragment_id])),
        index_details: Some(Arc::new(prost_types::Any {
            type_url: "type.googleapis.com/lance.table.NGramIndexDetails".to_string(),
            value: Vec::new(),
        })),
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
    };
    let frag_reuse_index = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: FRAG_REUSE_INDEX_NAME.to_string(),
        fields: vec![],
        covering_fields: vec![],
        dataset_version: 2,
        fragment_bitmap: Some(RoaringBitmap::from_iter([2u32])),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
    };
    let rewrite = Transaction::new(
        1,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![Fragment::new(1)],
                new_fragments: vec![Fragment::new(2)],
            }],
            rewritten_indices: vec![],
            frag_reuse_index: Some(frag_reuse_index),
        },
        None,
    );

    for (covered_fragment, expect_conflict) in [(1u32, true), (3u32, false)] {
        let mut rebase = TransactionRebase {
            row_history: None,
            transaction: Transaction::new(
                1,
                Operation::CreateIndex {
                    new_indices: vec![ngram_index(covered_fragment)],
                    removed_indices: vec![],
                },
                None,
            ),
            initial_fragments: HashMap::new(),
            modified_fragment_ids: HashSet::new(),
            affected_rows: None,
            frag_reuse_base: None,
            conflicting_mem_wal_compacted_sstables: Vec::new(),
            current_lineage: None,
            untagged_reuse: None,
            current_live: None,
            current_schema: None,
            read_fragments: None,
            read_schema: None,
            reuse: Default::default(),
            staged_replay: false,
            window_bounds: Default::default(),
        };
        let result = rebase.check_txn(&rewrite, 2);
        if expect_conflict {
            assert!(
                matches!(result, Err(Error::RetryableCommitConflict { .. })),
                "overlapping staged NGram index should conflict, got {result:?}"
            );
        } else {
            assert!(
                result.is_ok(),
                "disjoint staged NGram index should remain compatible, got {result:?}"
            );
        }
    }
}

#[rstest::rstest]
#[case::rewrites_btree(1, false)]
#[case::rewrites_ngram(3, true)]
fn test_create_json_indices_checks_tagged_rewrite_per_segment(
    #[case] source: u32,
    #[case] expect_conflict: bool,
) {
    let history = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: FRAG_REUSE_INDEX_NAME.to_string(),
        fields: vec![],
        covering_fields: vec![],
        dataset_version: 2,
        fragment_bitmap: Some(RoaringBitmap::from_iter([source, 2])),
        index_details: None,
        index_version: 1,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
    };
    let json_segment = |fragment, target_url: &str| {
        let target_details = prost_types::Any {
            type_url: target_url.to_string(),
            value: Vec::new(),
        };
        let mut value = Vec::new();
        // JsonIndexDetails.target_details is protobuf field 2.
        prost::encoding::message::encode(2, &target_details, &mut value);
        IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "mixed".to_string(),
            fields: vec![0],
            dataset_version: 1,
            fragment_bitmap: Some(RoaringBitmap::from_iter([fragment])),
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "type.googleapis.com/lance.index.pb.JsonIndexDetails".to_string(),
                value,
            })),
            index_version: 0,
            ..history.clone()
        }
    };
    let rewrite = Transaction::new(
        1,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![Fragment::new(u64::from(source))],
                new_fragments: vec![Fragment::new(2)],
            }],
            rewritten_indices: vec![],
            // The persisted transaction leaves the rewrite evidence in the lineage.
            frag_reuse_index: None,
        },
        None,
    );
    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: Transaction::new(
            1,
            Operation::CreateIndex {
                new_indices: vec![
                    json_segment(1, "type.googleapis.com/lance.table.BTreeIndexDetails"),
                    json_segment(3, "type.googleapis.com/lance.table.NGramIndexDetails"),
                ],
                removed_indices: vec![],
            },
            None,
        ),
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: Some(TaggedLineage::new(&history, None)),
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        footprint_basis: Box::default(),
    };

    let result = rebase.check_txn(&rewrite, 2);
    if expect_conflict {
        assert!(
            matches!(result, Err(Error::RetryableCommitConflict { .. })),
            "the rewritten fragment overlaps the NGram segment, got {result:?}"
        );
    } else {
        result.unwrap();
    }
}

#[test]
fn test_create_index_conflicts_with_deferred_rewrite_under_stable_row_ids() {
    let row_id_domain_index = |fragment_id| IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "vector_ivf".to_string(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: Some(RoaringBitmap::from_iter([fragment_id])),
        index_details: Some(Arc::new(prost_types::Any {
            type_url: "lance.index.IvfPqIndexDetails".to_string(),
            value: Vec::new(),
        })),
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
    };
    let frag_reuse_index = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: FRAG_REUSE_INDEX_NAME.to_string(),
        fields: vec![],
        covering_fields: vec![],
        dataset_version: 2,
        fragment_bitmap: Some(RoaringBitmap::from_iter([2u32])),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
    };

    // The rewrite's own `old_fragments` are what the SRID inference reads:
    // `row_id_meta` set means stable row ids were on at the read version.
    for (row_id_meta, expect_conflict) in [
        (Some(RowIdMeta::Inline(InlineRowIds::from(vec![7]))), true),
        (None, false),
    ] {
        let mut old_fragment = Fragment::new(1);
        old_fragment.row_id_meta = row_id_meta;

        let mut rebase = TransactionRebase {
            row_history: None,
            transaction: Transaction::new(
                1,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments: vec![old_fragment],
                        new_fragments: vec![Fragment::new(2)],
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(frag_reuse_index.clone()),
                },
                None,
            ),
            initial_fragments: HashMap::new(),
            modified_fragment_ids: HashSet::new(),
            affected_rows: None,
            frag_reuse_base: None,
            conflicting_mem_wal_compacted_sstables: Vec::new(),
            current_lineage: None,
            untagged_reuse: None,
            current_live: None,
            current_schema: None,
            read_fragments: None,
            read_schema: None,
            reuse: Default::default(),

            staged_replay: false,
            window_bounds: Default::default(),
        };
        // Disjoint from the rewritten fragment, so this only exercises the
        // stable-row-ids check and not the group-straddling check below it.
        let create_index = Transaction::new(
            1,
            Operation::CreateIndex {
                new_indices: vec![row_id_domain_index(5u32)],
                removed_indices: vec![],
            },
            None,
        );
        let result = rebase.check_txn(&create_index, 2);
        if expect_conflict {
            assert!(
                matches!(result, Err(Error::RetryableCommitConflict { .. })),
                "stable row ids should conflict with a row-id-domain index built \
                     during a deferred rewrite, got {result:?}"
            );
        } else {
            assert!(
                result.is_ok(),
                "fragments without row ids should not trip the stable-row-ids \
                     inference, got {result:?}"
            );
        }
    }
}

#[tokio::test]
async fn test_add_bases_non_conflicting() {
    let dataset = test_dataset(10, 2).await;

    // Create two transactions adding different bases
    let txn1 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 1,
                path: "s3://bucket1/path1".to_string(),
                name: Some("base1".to_string()),
                is_dataset_root: false,
            }],
        },
    );

    let txn2 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 2,
                path: "s3://bucket2/path2".to_string(),
                name: Some("base2".to_string()),
                is_dataset_root: false,
            }],
        },
    );

    // txn1 should not conflict with txn2
    let mut rebase = TransactionRebase::try_new(&dataset, txn1, None)
        .await
        .unwrap();
    assert!(rebase.check_txn(&txn2, 2).is_ok());
}

fn action_txn(actions: Vec<TxnAction>) -> Transaction {
    Transaction::new_from_version(
        1,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "step", actions,
        )])),
    )
}

fn tombstone_txn(fragment: u64, field: i32) -> Transaction {
    action_txn(vec![TxnAction::TombstoneFieldData(
        TombstoneFieldData::new(
            ActionRef::Committed(fragment),
            vec![FieldRef::Committed(field)],
        ),
    )])
}

/// The manifest `committed` leaves on `dataset`'s as version 2: the fields a
/// tombstone set names tombstoned, and nothing else changed.
fn committed_manifest(dataset: &Table, committed: &Transaction) -> Arc<Manifest> {
    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.version = 2;
    if let Operation::CompositeOperation(set) = &committed.operation {
        let mut fragments = manifest.fragments.as_ref().clone();
        for action in set.iter_actions() {
            let TxnAction::TombstoneFieldData(tombstone) = action else {
                continue;
            };
            let fragment = fragments
                .iter_mut()
                .find(|fragment| Some(fragment.id) == tombstone.fragment().committed())
                .unwrap();
            let tombstoned: Vec<i32> = tombstone
                .field_ids()
                .iter()
                .filter_map(|field| field.committed())
                .collect();
            for file in &mut fragment.files {
                file.fields = file
                    .fields
                    .iter()
                    .map(|id| {
                        if tombstoned.contains(id) {
                            TOMBSTONE_FIELD_ID
                        } else {
                            *id
                        }
                    })
                    .collect();
            }
        }
        manifest.fragments = Arc::new(fragments);
    }
    Arc::new(manifest)
}

/// Assert the verdict holds whichever transaction is the one rebasing, the
/// other having committed version 2.
async fn assert_conflict(dataset: &Table, a: Transaction, b: Transaction, expected: bool) {
    for (ours, theirs) in [(a.clone(), b.clone()), (b, a)] {
        let mut rebase = TransactionRebase::try_new(dataset, ours, None)
            .await
            .unwrap();
        rebase.record_window(
            dataset.manifest.clone(),
            committed_manifest(dataset, &theirs),
        );
        assert_eq!(rebase.check_txn(&theirs, 2).is_err(), expected);
    }
}

#[tokio::test]
async fn test_action_txns_on_disjoint_parts_do_not_conflict() {
    let dataset = test_dataset(10, 2).await;
    assert_conflict(&dataset, tombstone_txn(0, 0), tombstone_txn(1, 0), false).await;
    assert_conflict(&dataset, tombstone_txn(0, 0), tombstone_txn(0, 1), false).await;
}

#[tokio::test]
async fn test_action_txns_writing_the_same_field_data_conflict() {
    let dataset = test_dataset(10, 2).await;
    assert_conflict(&dataset, tombstone_txn(0, 0), tombstone_txn(0, 0), true).await;
}

/// A named operation on the other side conflicts whatever it names, even
/// when it plainly touches nothing the action set does. Footprints are only
/// defined over actions, so there is nothing to compare a post-image
/// against; the pair fails closed rather than guessing.
#[rstest::rstest]
#[case::append(Operation::Append {
    fragments: vec![{
        let mut fragment = Fragment::new(0);
        fragment.physical_rows = Some(5);
        fragment
    }],
})]
#[case::delete(Operation::Delete {
    updated_fragments: vec![],
    deleted_fragment_ids: vec![7],
    predicate: "a > 5".into(),
})]
#[case::update_config(Operation::UpdateConfig {
    config_updates: None,
    table_metadata_updates: None,
    schema_metadata_updates: None,
    field_metadata_updates: HashMap::new(),
})]
// The two operations whose checkers would otherwise answer Ok without
// inspecting the other side: UpdateBases, which treats every named operation
// as compatible, and Clone, which has no checker of its own.
#[case::update_bases(Operation::UpdateBases {
    new_bases: vec![lance_table::format::BasePath {
        id: 1,
        path: "s3://bucket/base".to_string(),
        name: Some("base".to_string()),
        is_dataset_root: false,
    }],
})]
#[case::clone(Operation::Clone {
    is_shallow: true,
    ref_name: None,
    ref_version: 1,
    ref_path: "memory://source".to_string(),
    branch_name: None,
})]
#[case::update(Operation::Update {
    removed_fragment_ids: vec![],
    updated_fragments: vec![],
    new_fragments: vec![],
    fields_modified: vec![],
    compacted_sstables: vec![],
    mem_wal_dir_id: None,
    fields_for_preserving_frag_bitmap: vec![],
    update_mode: None,
    inserted_rows_filter: None,
    updated_fragment_offsets: None,
})]
#[case::create_index(Operation::CreateIndex {
    new_indices: vec![],
    removed_indices: vec![],
})]
#[case::rewrite(Operation::Rewrite {
    groups: vec![],
    rewritten_indices: vec![],
    frag_reuse_index: None,
})]
#[case::overwrite(Operation::Overwrite {
    fragments: vec![],
    schema: lance_core::datatypes::Schema::default(),
    config_upsert_values: None,
    initial_bases: None,
})]
#[case::data_replacement(Operation::DataReplacement { replacements: vec![], data_change: true })]
#[case::data_overlay(Operation::DataOverlay { groups: vec![] })]
#[case::merge(Operation::Merge {
    fragments: vec![],
    schema: lance_core::datatypes::Schema::default(),
    preserves_nullability: true,
})]
#[case::restore(Operation::Restore { version: 1 })]
#[case::reserve_fragments(Operation::ReserveFragments { num_fragments: 1 })]
#[case::project(Operation::Project {
    schema: lance_core::datatypes::Schema::default(),
    preserves_nullability: true,
})]
#[case::update_mem_wal_state(Operation::UpdateMemWalState {
    compacted_sstables: vec![],
    dir_id: String::new(),
})]
#[tokio::test]
async fn test_a_legacy_operation_conflicts_with_an_action_txn(#[case] legacy: Operation) {
    let dataset = test_dataset(10, 2).await;
    let legacy = Transaction::new_from_version(1, legacy);
    let action = tombstone_txn(0, 0);

    // Retryable, not incompatible: the mixed pair may well commute, so the
    // loser re-runs against the winner rather than giving up.
    for (ours, theirs) in [(action.clone(), legacy.clone()), (legacy, action)] {
        let ours_name = ours.operation.to_string();
        let mut rebase = TransactionRebase::try_new(&dataset, ours, None)
            .await
            .unwrap();
        let result = rebase.check_txn(&theirs, 2);
        assert!(
            matches!(result, Err(Error::RetryableCommitConflict { .. })),
            "{ours_name} against {}: expected a retryable conflict, got {result:?}",
            theirs.operation
        );
    }
}

/// Commit each transaction in turn on top of `dataset`, each read at the
/// version before it. Returns the latest dataset.
async fn commit_each(dataset: &Table, transactions: Vec<fn(u64) -> Transaction>) -> Table {
    let mut current = dataset.clone();
    for transaction in transactions {
        current = CommitBuilder::new(Arc::new(current.clone()))
            .with_experimental_composite_operations(true)
            .execute(transaction(current.manifest.version))
            .await
            .unwrap();
    }
    current
}

fn table_metadata_update(key: &str) -> UpdateMap {
    UpdateMap {
        update_entries: vec![(key, Some("v")).into()],
        replace: false,
    }
}

fn action_table_metadata_txn(read_version: u64, key: &str) -> Transaction {
    Transaction::new_from_version(
        read_version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "step",
            vec![TxnAction::ConfigUpdate(
                lance_table::transaction::action::ConfigUpdate::default()
                    .with_table_metadata(table_metadata_update(key)),
            )],
        )])),
    )
}

/// An action set catching up is checked once against every commit since it
/// read, the way the commit loop does: compatible where they touch other
/// keys, conflicting where one touches its own.
#[rstest::rstest]
#[case::one_touches_its_key(|version| action_table_metadata_txn(version, "a"), true)]
#[case::all_touch_other_keys(|version| action_table_metadata_txn(version, "d"), false)]
#[tokio::test]
async fn test_an_action_catch_up_is_checked_against_every_commit(
    #[case] third: fn(u64) -> Transaction,
    #[case] conflicts: bool,
) {
    let read = test_dataset(10, 2).await;
    commit_each(
        &read,
        vec![
            |version| action_table_metadata_txn(version, "b"),
            |version| action_table_metadata_txn(version, "c"),
            third,
        ],
    )
    .await;
    let (latest, transactions, _) =
        crate::commit::transactions::load_and_sort_new_transactions_with_location(
            &read,
            crate::commit::TransactionReadSource::SessionCache,
        )
        .await
        .unwrap();
    let mut rebase = TransactionRebase::try_new(
        &read,
        action_table_metadata_txn(read.manifest.version, "a"),
        None,
    )
    .await
    .unwrap();
    crate::commit::transaction::load_window(
        &mut rebase,
        &latest,
        read.manifest.clone(),
        &transactions,
    )
    .await
    .unwrap();

    let committed: Vec<(u64, &Transaction)> = transactions
        .iter()
        .map(|(version, transaction, _)| (*version, transaction.as_ref()))
        .collect();
    let result = rebase.check_txns(&committed);
    if conflicts {
        assert!(
            matches!(result, Err(Error::RetryableCommitConflict { .. })),
            "expected a retryable conflict on the shared key, got {result:?}",
        );
    } else {
        result.unwrap();
    }
}

/// A named operation in the window has no footprint, so an action set
/// catching up across it retries; the error names that operation, not the
/// last commit.
#[tokio::test]
async fn test_an_action_catch_up_names_the_operation_it_cannot_check() {
    let read = test_dataset(10, 2).await;
    let named = Transaction::new_from_version(
        read.manifest.version,
        Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: None,
            schema_metadata_updates: None,
            field_metadata_updates: HashMap::new(),
        },
    );
    let actions = action_table_metadata_txn(read.manifest.version + 1, "b");
    let mut rebase = TransactionRebase::try_new(
        &read,
        action_table_metadata_txn(read.manifest.version, "a"),
        None,
    )
    .await
    .unwrap();

    let named_version = read.manifest.version + 1;
    let result = rebase.check_txns(&[(named_version, &named), (named_version + 1, &actions)]);
    match result {
        Err(Error::RetryableCommitConflict {
            version, source, ..
        }) => {
            assert_eq!(version, named_version);
            assert!(source.to_string().contains("UpdateConfig"), "{source}");
        }
        other => panic!("expected a retryable conflict, got {other:?}"),
    }
}

#[tokio::test]
async fn test_add_bases_name_conflict() {
    let dataset = test_dataset(10, 2).await;

    // Create two transactions adding bases with the same name
    let txn1 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 1,
                path: "s3://bucket1/path1".to_string(),
                name: Some("duplicate_name".to_string()),
                is_dataset_root: false,
            }],
        },
    );

    let txn2 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 2,
                path: "s3://bucket2/path2".to_string(),
                name: Some("duplicate_name".to_string()),
                is_dataset_root: false,
            }],
        },
    );

    // txn1 should conflict with txn2 due to duplicate name
    let mut rebase = TransactionRebase::try_new(&dataset, txn1, None)
        .await
        .unwrap();
    let result = rebase.check_txn(&txn2, 2);
    assert!(
        matches!(result, Err(Error::IncompatibleTransaction { .. })),
        "Expected IncompatibleTransaction error for duplicate name, got {:?}",
        result
    );
}

#[tokio::test]
async fn test_add_bases_path_conflict() {
    let dataset = test_dataset(10, 2).await;

    // Create two transactions adding bases with the same path
    let txn1 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 1,
                path: "s3://bucket/duplicate_path".to_string(),
                name: Some("base1".to_string()),
                is_dataset_root: false,
            }],
        },
    );

    let txn2 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 2,
                path: "s3://bucket/duplicate_path".to_string(),
                name: Some("base2".to_string()),
                is_dataset_root: false,
            }],
        },
    );

    // txn1 should conflict with txn2 due to duplicate path
    let mut rebase = TransactionRebase::try_new(&dataset, txn1, None)
        .await
        .unwrap();
    let result = rebase.check_txn(&txn2, 2);
    assert!(
        matches!(result, Err(Error::IncompatibleTransaction { .. })),
        "Expected IncompatibleTransaction error for duplicate path, got {:?}",
        result
    );
}

#[tokio::test]
async fn test_add_bases_id_conflict() {
    let dataset = test_dataset(10, 2).await;

    // Create two transactions adding bases with the same non-zero ID
    let txn1 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 42,
                path: "s3://bucket1/path1".to_string(),
                name: Some("base1".to_string()),
                is_dataset_root: false,
            }],
        },
    );

    let txn2 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 42,
                path: "s3://bucket2/path2".to_string(),
                name: Some("base2".to_string()),
                is_dataset_root: false,
            }],
        },
    );

    // txn1 should conflict with txn2 due to duplicate non-zero ID
    let mut rebase = TransactionRebase::try_new(&dataset, txn1, None)
        .await
        .unwrap();
    let result = rebase.check_txn(&txn2, 2);
    assert!(
        matches!(result, Err(Error::IncompatibleTransaction { .. })),
        "Expected IncompatibleTransaction error for duplicate ID, got {:?}",
        result
    );
}

#[tokio::test]
async fn test_add_bases_no_conflict_with_data_operations() {
    let dataset = test_dataset(10, 2).await;

    let add_bases_txn = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 1,
                path: "s3://bucket/path".to_string(),
                name: Some("base1".to_string()),
                is_dataset_root: false,
            }],
        },
    );

    // Test against various data operations
    let data_operations = vec![
        Operation::Append { fragments: vec![] },
        Operation::Delete {
            deleted_fragment_ids: vec![0],
            updated_fragments: vec![],
            predicate: "a > 5".to_string(),
        },
        Operation::Update {
            updated_fragments: vec![Fragment::new(0)],
            removed_fragment_ids: vec![],
            new_fragments: vec![],
            fields_modified: vec![],
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: None,
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
        },
    ];

    for operation in data_operations {
        let data_txn = Transaction::new_from_version(1, operation.clone());
        let mut rebase = TransactionRebase::try_new(&dataset, add_bases_txn.clone(), None)
            .await
            .unwrap();
        assert!(
            rebase.check_txn(&data_txn, 2).is_ok(),
            "UpdateBases should not conflict with {:?}",
            operation
        );
    }
}

#[tokio::test]
async fn test_add_bases_multiple_bases() {
    let dataset = test_dataset(10, 2).await;

    // txn1 adds two bases
    let txn1 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![
                lance_table::format::BasePath {
                    id: 1,
                    path: "s3://bucket1/path1".to_string(),
                    name: Some("base1".to_string()),
                    is_dataset_root: false,
                },
                lance_table::format::BasePath {
                    id: 2,
                    path: "s3://bucket2/path2".to_string(),
                    name: Some("base2".to_string()),
                    is_dataset_root: false,
                },
            ],
        },
    );

    // txn2 adds a base that conflicts with one of txn1's bases
    let txn2 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 3,
                path: "s3://bucket1/path1".to_string(), // Same path as txn1's first base
                name: Some("base3".to_string()),
                is_dataset_root: false,
            }],
        },
    );

    // Should conflict due to path conflict
    let mut rebase = TransactionRebase::try_new(&dataset, txn1, None)
        .await
        .unwrap();
    let result = rebase.check_txn(&txn2, 2);
    assert!(
        matches!(result, Err(Error::IncompatibleTransaction { .. })),
        "Expected IncompatibleTransaction error, got {:?}",
        result
    );
}

#[tokio::test]
async fn test_add_bases_with_none_name() {
    let dataset = test_dataset(10, 2).await;

    // Bases with None names should not conflict on name
    let txn1 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 1,
                path: "s3://bucket1/path1".to_string(),
                name: None,
                is_dataset_root: false,
            }],
        },
    );

    let txn2 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 2,
                path: "s3://bucket2/path2".to_string(),
                name: None,
                is_dataset_root: false,
            }],
        },
    );

    // Should not conflict despite both having None names
    let mut rebase = TransactionRebase::try_new(&dataset, txn1, None)
        .await
        .unwrap();
    assert!(rebase.check_txn(&txn2, 2).is_ok());
}

#[tokio::test]
async fn test_add_bases_with_zero_id() {
    let dataset = test_dataset(10, 2).await;

    // Bases with zero IDs should not conflict on ID
    let txn1 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 0,
                path: "s3://bucket1/path1".to_string(),
                name: Some("base1".to_string()),
                is_dataset_root: false,
            }],
        },
    );

    let txn2 = Transaction::new_from_version(
        1,
        Operation::UpdateBases {
            new_bases: vec![lance_table::format::BasePath {
                id: 0,
                path: "s3://bucket2/path2".to_string(),
                name: Some("base2".to_string()),
                is_dataset_root: false,
            }],
        },
    );

    // Should not conflict despite both having zero IDs
    let mut rebase = TransactionRebase::try_new(&dataset, txn1, None)
        .await
        .unwrap();
    assert!(rebase.check_txn(&txn2, 2).is_ok());
}

#[test]
fn test_compacted_sstables_conflict_lower_generation_fails() {
    // Test: committed generation >= to_commit generation should be incompatible (no retry)
    let shard = Uuid::new_v4();

    // Committed has generation 10, we're trying to commit generation 5
    let committed_txn = Transaction::new(
        0,
        Operation::UpdateMemWalState {
            dir_id: String::new(),
            compacted_sstables: vec![CompactedSsTable::new(shard, 10)],
        },
        None,
    );

    let to_commit_txn = Transaction::new(
        0,
        Operation::UpdateMemWalState {
            dir_id: String::new(),
            compacted_sstables: vec![CompactedSsTable::new(shard, 5)],
        },
        None,
    );

    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: to_commit_txn,
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };

    let result = rebase.check_txn(&committed_txn, 1);
    assert!(
        matches!(result, Err(Error::IncompatibleTransaction { .. })),
        "Expected non-retryable IncompatibleTransaction for lower generation, got {:?}",
        result
    );
}

#[test]
fn test_compacted_sstables_conflict_equal_generation_fails() {
    // Test: committed generation == to_commit generation should be incompatible (no retry)
    let shard = Uuid::new_v4();

    let committed_txn = Transaction::new(
        0,
        Operation::UpdateMemWalState {
            dir_id: String::new(),
            compacted_sstables: vec![CompactedSsTable::new(shard, 10)],
        },
        None,
    );

    let to_commit_txn = Transaction::new(
        0,
        Operation::UpdateMemWalState {
            dir_id: String::new(),
            compacted_sstables: vec![CompactedSsTable::new(shard, 10)],
        },
        None,
    );

    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: to_commit_txn,
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };

    let result = rebase.check_txn(&committed_txn, 1);
    assert!(
        matches!(result, Err(Error::IncompatibleTransaction { .. })),
        "Expected non-retryable IncompatibleTransaction for equal generation, got {:?}",
        result
    );
}

#[test]
fn test_compacted_sstables_conflict_higher_generation_retryable() {
    // Test: committed generation < to_commit generation should be retryable
    let shard = Uuid::new_v4();

    // Committed has generation 5, we're trying to commit generation 10
    let committed_txn = Transaction::new(
        0,
        Operation::UpdateMemWalState {
            dir_id: String::new(),
            compacted_sstables: vec![CompactedSsTable::new(shard, 5)],
        },
        None,
    );

    let to_commit_txn = Transaction::new(
        0,
        Operation::UpdateMemWalState {
            dir_id: String::new(),
            compacted_sstables: vec![CompactedSsTable::new(shard, 10)],
        },
        None,
    );

    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: to_commit_txn,
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };

    let result = rebase.check_txn(&committed_txn, 1);
    assert!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        "Expected retryable conflict for higher generation, got {:?}",
        result
    );
}

#[test]
fn test_compacted_sstables_different_shards_ok() {
    // Test: different shards should not conflict
    let shard1 = Uuid::new_v4();
    let shard2 = Uuid::new_v4();

    let committed_txn = Transaction::new(
        0,
        Operation::UpdateMemWalState {
            dir_id: String::new(),
            compacted_sstables: vec![CompactedSsTable::new(shard1, 10)],
        },
        None,
    );

    let to_commit_txn = Transaction::new(
        0,
        Operation::UpdateMemWalState {
            dir_id: String::new(),
            compacted_sstables: vec![CompactedSsTable::new(shard2, 5)],
        },
        None,
    );

    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: to_commit_txn,
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };

    let result = rebase.check_txn(&committed_txn, 1);
    assert!(
        result.is_ok(),
        "Expected OK for different shards, got {:?}",
        result
    );
}

#[test]
fn test_update_mem_wal_state_vs_create_index_with_compacted_sstables() {
    use lance_table::system_index::mem_wal::MemWalIndexDetails;
    use lance_table::system_index::mem_wal::new_mem_wal_index_meta;

    let shard = Uuid::new_v4();

    // Create a MemWalIndex with compacted_sstables
    let details = MemWalIndexDetails {
        compacted_sstables: vec![CompactedSsTable::new(shard, 10)],
        ..Default::default()
    };
    let mem_wal_index = new_mem_wal_index_meta(1, details).unwrap();

    // CreateIndex with MemWalIndex that has generation 10
    let committed_txn = Transaction::new(
        0,
        Operation::CreateIndex {
            new_indices: vec![mem_wal_index],
            removed_indices: vec![],
        },
        None,
    );

    // UpdateMemWalState trying to set generation 5 (lower than committed)
    let to_commit_txn = Transaction::new(
        0,
        Operation::UpdateMemWalState {
            dir_id: String::new(),
            compacted_sstables: vec![CompactedSsTable::new(shard, 5)],
        },
        None,
    );

    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: to_commit_txn,
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };

    let result = rebase.check_txn(&committed_txn, 1);
    assert!(
        matches!(result, Err(Error::IncompatibleTransaction { .. })),
        "Expected non-retryable IncompatibleTransaction when UpdateMemWalState generation is lower than CreateIndex, got {:?}",
        result
    );

    // Now test with higher generation (should be retryable)
    let to_commit_txn_higher = Transaction::new(
        0,
        Operation::UpdateMemWalState {
            dir_id: String::new(),
            compacted_sstables: vec![CompactedSsTable::new(shard, 15)],
        },
        None,
    );

    let mut rebase_higher = TransactionRebase {
        row_history: None,
        transaction: to_commit_txn_higher,
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };

    let result_higher = rebase_higher.check_txn(&committed_txn, 1);
    assert!(
        matches!(result_higher, Err(Error::RetryableCommitConflict { .. })),
        "Expected retryable conflict when UpdateMemWalState generation is higher than CreateIndex, got {:?}",
        result_higher
    );
}

#[test]
fn test_create_index_vs_update_mem_wal_state_rebase() {
    use lance_table::system_index::mem_wal::MemWalIndexDetails;
    use lance_table::system_index::mem_wal::new_mem_wal_index_meta;

    let shard = Uuid::new_v4();

    // CreateIndex with MemWalIndex (no compacted_sstables initially)
    let details = MemWalIndexDetails::default();
    let mem_wal_index = new_mem_wal_index_meta(1, details).unwrap();

    let to_commit_txn = Transaction::new(
        0,
        Operation::CreateIndex {
            new_indices: vec![mem_wal_index],
            removed_indices: vec![],
        },
        None,
    );

    // UpdateMemWalState with generation 10
    let committed_txn = Transaction::new(
        0,
        Operation::UpdateMemWalState {
            dir_id: String::new(),
            compacted_sstables: vec![CompactedSsTable::new(shard, 10)],
        },
        None,
    );

    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: to_commit_txn,
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        window_bounds: Default::default(),
    };

    // CreateIndex of MemWalIndex should be compatible with UpdateMemWalState
    // and should collect the compacted_sstables for rebasing
    let result = rebase.check_txn(&committed_txn, 1);
    assert!(
        result.is_ok(),
        "Expected OK for CreateIndex vs UpdateMemWalState, got {:?}",
        result
    );

    // Verify that compacted_sstables were collected
    assert_eq!(rebase.conflicting_mem_wal_compacted_sstables.len(), 1);
    assert_eq!(
        rebase.conflicting_mem_wal_compacted_sstables[0].shard_id,
        shard
    );
    assert_eq!(
        rebase.conflicting_mem_wal_compacted_sstables[0].generation,
        10
    );
}
