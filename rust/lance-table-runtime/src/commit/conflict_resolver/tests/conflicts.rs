// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
use lance_table::transaction::DataOverlayGroup;
use roaring::RoaringBitmap;

#[test]
fn test_conflicts() {
    use ConflictResult::*;

    let index0 = IndexMetadata {
        uuid: uuid::Uuid::new_v4(),
        name: "test".to_string(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: None,
        index_details: None,
        index_version: 0,
        created_at: None, // Test index, not setting timestamp
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let fragment0 = Fragment::new(0);
    let fragment1 = Fragment::new(1);
    let fragment2 = Fragment::new(2);
    // The transactions that will be checked against
    let other_operations = [
        Operation::Append {
            fragments: vec![fragment0.clone()],
        },
        Operation::CreateIndex {
            new_indices: vec![index0.clone()],
            removed_indices: vec![index0.clone()],
        },
        Operation::Delete {
            updated_fragments: vec![fragment0.clone()],
            deleted_fragment_ids: vec![2],
            predicate: "x > 2".to_string(),
        },
        Operation::Merge {
            fragments: vec![fragment0.clone(), fragment2.clone()],
            schema: lance_core::datatypes::Schema::default(),
            preserves_nullability: true,
        },
        Operation::Overwrite {
            fragments: vec![fragment0.clone(), fragment2.clone()],
            schema: lance_core::datatypes::Schema::default(),
            config_upsert_values: Some(HashMap::from_iter(vec![(
                "overwrite-key".to_string(),
                "value".to_string(),
            )])),
            initial_bases: None,
        },
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![fragment0.clone()],
                new_fragments: vec![fragment1.clone()],
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
        Operation::ReserveFragments { num_fragments: 3 },
        Operation::Update {
            removed_fragment_ids: vec![1],
            updated_fragments: vec![fragment0.clone()],
            new_fragments: vec![fragment2.clone()],
            fields_modified: vec![0],
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: None,
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
        },
        create_update_config_for_test(
            Some(HashMap::from_iter(vec![(
                "lance.test".to_string(),
                "value".to_string(),
            )])),
            Some(vec!["remove-key".to_string()]),
            Some(HashMap::from_iter(vec![(
                "schema-key".to_string(),
                "schema-value".to_string(),
            )])),
            Some(HashMap::from_iter(vec![(
                0,
                HashMap::from_iter(vec![("field-key".to_string(), "field-value".to_string())]),
            )])),
        ),
    ];
    let other_transactions = other_operations
        .iter()
        .map(|op| Transaction::new(0, op.clone(), None))
        .collect::<Vec<_>>();

    // Transactions and whether they are expected to conflict with each
    // of other_transactions
    let cases = [
        (
            Operation::Append {
                fragments: vec![fragment0.clone()],
            },
            [
                Compatible,    // append
                Compatible,    // create index
                Compatible,    // delete
                Compatible,    // merge
                NotCompatible, // overwrite
                Compatible,    // rewrite
                Compatible,    // reserve
                Compatible,    // update
                Compatible,    // update config
            ],
        ),
        (
            Operation::Delete {
                // Delete that affects fragments different from other transactions
                updated_fragments: vec![fragment1.clone()],
                deleted_fragment_ids: vec![],
                predicate: "x > 2".to_string(),
            },
            [
                Compatible,    // append
                Compatible,    // create index
                Compatible,    // delete
                Retryable,     // merge
                NotCompatible, // overwrite
                Compatible,    // rewrite
                Compatible,    // reserve
                Retryable,     // update
                Compatible,    // update config
            ],
        ),
        (
            Operation::Delete {
                // Delete that affects same fragments as other transactions
                updated_fragments: vec![fragment0.clone(), fragment2.clone()],
                deleted_fragment_ids: vec![],
                predicate: "x > 2".to_string(),
            },
            [
                Compatible,    // append
                Compatible,    // create index
                Retryable,     // delete
                Retryable,     // merge
                NotCompatible, // overwrite
                Retryable,     // rewrite
                Compatible,    // reserve
                Retryable,     // update
                Compatible,    // update config
            ],
        ),
        (
            Operation::Overwrite {
                fragments: vec![fragment0.clone(), fragment2.clone()],
                schema: lance_core::datatypes::Schema::default(),
                config_upsert_values: None,
                initial_bases: None,
            },
            // Concurrent overwrites are retryable so user can decide
            // if their overwrite should still proceed.
            [
                Compatible, // append
                Compatible, // create index
                Compatible, // delete
                Compatible, // merge
                Retryable,  // overwrite
                Compatible, // rewrite
                Compatible, // reserve
                Compatible, // update
                Compatible, // update config
            ],
        ),
        (
            Operation::CreateIndex {
                new_indices: vec![index0.clone()],
                removed_indices: vec![index0],
            },
            // Conflicts with row-id-changing operations and same-name CreateIndex.
            [
                Compatible,    // append
                Retryable,     // create index
                Compatible,    // delete
                Compatible,    // merge
                NotCompatible, // overwrite
                Retryable,     // rewrite
                Compatible,    // reserve
                Compatible,    // update
                Compatible,    // update config
            ],
        ),
        (
            // Rewrite that affects different fragments
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: vec![fragment1],
                    new_fragments: vec![fragment0.clone()],
                }],
                rewritten_indices: Vec::new(),
                frag_reuse_index: None,
            },
            [
                Compatible,    // append
                Retryable,     // create index
                Compatible,    // delete
                Retryable,     // merge
                NotCompatible, // overwrite
                Compatible,    // rewrite
                Compatible,    // reserve
                Retryable,     // update
                Compatible,    // update config
            ],
        ),
        (
            // Rewrite that affects the same fragments
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: vec![fragment0.clone(), fragment2.clone()],
                    new_fragments: vec![fragment0.clone()],
                }],
                rewritten_indices: Vec::new(),
                frag_reuse_index: None,
            },
            [
                Compatible,    // append
                Retryable,     // create index
                Retryable,     // delete
                Retryable,     // merge
                NotCompatible, // overwrite
                Retryable,     // rewrite
                Compatible,    // reserve
                Retryable,     // update
                Compatible,    // update config
            ],
        ),
        (
            Operation::Merge {
                fragments: vec![fragment0.clone(), fragment2.clone()],
                schema: lance_core::datatypes::Schema::default(),
                preserves_nullability: true,
            },
            // Merge also conflicts with schema and field metadata updates.
            [
                Retryable,     // append
                Compatible,    // create index
                Retryable,     // delete
                Retryable,     // merge
                NotCompatible, // overwrite
                Retryable,     // rewrite
                Compatible,    // reserve
                Retryable,     // update
                Retryable,     // update config
            ],
        ),
        (
            Operation::ReserveFragments { num_fragments: 2 },
            // ReserveFragments only conflicts with Overwrite and Restore.
            [
                Compatible,    // append
                Compatible,    // create index
                Compatible,    // delete
                Compatible,    // merge
                NotCompatible, // overwrite
                Compatible,    // rewrite
                Compatible,    // reserve
                Compatible,    // update
                Compatible,    // update config
            ],
        ),
        (
            Operation::Update {
                // Update that affects same fragments as other transactions
                updated_fragments: vec![fragment0],
                removed_fragment_ids: vec![],
                new_fragments: vec![fragment2],
                fields_modified: vec![0],
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: None,
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            [
                Compatible,    // append
                Compatible,    // create index
                Retryable,     // delete
                Retryable,     // merge
                NotCompatible, // overwrite
                Retryable,     // rewrite
                Compatible,    // reserve
                Retryable,     // update
                Compatible,    // update config
            ],
        ),
        (
            // Update config that should not conflict with anything
            create_update_config_for_test(
                Some(HashMap::from_iter(vec![(
                    "other-key".to_string(),
                    "new-value".to_string(),
                )])),
                None,
                None,
                None,
            ),
            [Compatible; 9],
        ),
        (
            // Update config that conflicts with key being upserted by other UpdateConfig operation
            create_update_config_for_test(
                Some(HashMap::from_iter(vec![(
                    "lance.test".to_string(),
                    "new-value".to_string(),
                )])),
                None,
                None,
                None,
            ),
            [
                Compatible,    // append
                Compatible,    // create index
                Compatible,    // delete
                Compatible,    // merge
                Compatible,    // overwrite
                Compatible,    // rewrite
                Compatible,    // reserve
                Compatible,    // update
                NotCompatible, // update config
            ],
        ),
        (
            // Update config that conflicts with key being deleted by other UpdateConfig operation
            create_update_config_for_test(
                Some(HashMap::from_iter(vec![(
                    "remove-key".to_string(),
                    "new-value".to_string(),
                )])),
                None,
                None,
                None,
            ),
            [
                Compatible,    // append
                Compatible,    // create index
                Compatible,    // delete
                Compatible,    // merge
                Compatible,    // overwrite
                Compatible,    // rewrite
                Compatible,    // reserve
                Compatible,    // update
                NotCompatible, // update config
            ],
        ),
        (
            // Delete config keys currently being deleted by other UpdateConfig operation
            create_update_config_for_test(None, Some(vec!["remove-key".to_string()]), None, None),
            [Compatible; 9],
        ),
        (
            // Delete config keys currently being upserted by other UpdateConfig operation
            create_update_config_for_test(None, Some(vec!["lance.test".to_string()]), None, None),
            [
                Compatible,    // append
                Compatible,    // create index
                Compatible,    // delete
                Compatible,    // merge
                Compatible,    // overwrite
                Compatible,    // rewrite
                Compatible,    // reserve
                Compatible,    // update
                NotCompatible, // update config
            ],
        ),
        (
            // Changing schema metadata conflicts with another update changing schema
            // metadata or with an overwrite
            create_update_config_for_test(
                None,
                None,
                Some(HashMap::from_iter(vec![(
                    "schema-key".to_string(),
                    "new-value".to_string(),
                )])),
                None,
            ),
            [
                Compatible,    // append
                Compatible,    // create index
                Compatible,    // delete
                Retryable,     // merge
                NotCompatible, // overwrite
                Compatible,    // rewrite
                Compatible,    // reserve
                Compatible,    // update
                NotCompatible, // update config
            ],
        ),
        (
            // Changing field metadata conflicts with another update changing same field
            // metadata or overwrite
            create_update_config_for_test(
                None,
                None,
                None,
                Some(HashMap::from_iter(vec![(
                    0,
                    HashMap::from_iter(vec![("field_key".to_string(), "field_value".to_string())]),
                )])),
            ),
            [
                Compatible,    // append
                Compatible,    // create index
                Compatible,    // delete
                Retryable,     // merge
                NotCompatible, // overwrite
                Compatible,    // rewrite
                Compatible,    // reserve
                Compatible,    // update
                NotCompatible, // update config
            ],
        ),
        (
            // Updates to different field metadata are allowed
            create_update_config_for_test(
                None,
                None,
                None,
                Some(HashMap::from_iter(vec![(
                    1,
                    HashMap::from_iter(vec![("field_key".to_string(), "field_value".to_string())]),
                )])),
            ),
            [
                Compatible,    // append
                Compatible,    // create index
                Compatible,    // delete
                Retryable,     // merge
                NotCompatible, // overwrite
                Compatible,    // rewrite
                Compatible,    // reserve
                Compatible,    // update
                Compatible,    // update config
            ],
        ),
    ];

    // An operation written by a newer Lance may touch anything, so every
    // known operation must treat it as a conflict.
    let unknown = Transaction::try_from(lance_table::format::pb::Transaction {
        uuid: "unknown".to_string(),
        ..Default::default()
    })
    .unwrap();
    assert!(matches!(unknown.operation, Operation::Unknown { .. }));

    for (operation, expected_conflicts) in &cases {
        let transaction = Transaction::new(0, operation.clone(), None);
        let mut rebase = TransactionRebase {
            row_history: None,
            transaction,
            initial_fragments: HashMap::new(),
            modified_fragment_ids: modified_fragment_ids(operation).collect::<HashSet<_>>(),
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
            delete_row_overlap_requires_retry: false,
        };

        let result = rebase.check_txn(&unknown, 1);
        assert!(
            matches!(result, Err(Error::IncompatibleTransaction { .. })),
            "Transaction {:?} should be incompatible with an unknown operation, but was {:?}",
            operation,
            result
        );

        for (other, expected_conflict) in other_transactions.iter().zip(expected_conflicts) {
            match expected_conflict {
                Compatible => {
                    let result = rebase.check_txn(other, 1);
                    assert!(
                        result.is_ok(),
                        "Transaction {:?} should {:?} with {:?}, but was {:?}",
                        operation,
                        expected_conflict,
                        other,
                        result
                    )
                }
                NotCompatible => {
                    let result = rebase.check_txn(other, 1);
                    assert!(
                        matches!(result, Err(Error::IncompatibleTransaction { .. })),
                        "Transaction {:?} should be {:?} with {:?}, but was: {:?}",
                        operation,
                        expected_conflict,
                        other,
                        result
                    )
                }
                Retryable => {
                    let result = rebase.check_txn(other, 1);
                    assert!(
                        matches!(result, Err(Error::RetryableCommitConflict { .. })),
                        "Transaction {:?} should be {:?} with {:?}, but was {:?}",
                        operation,
                        expected_conflict,
                        other,
                        result
                    )
                }
            }
        }
    }
}

#[test]
fn test_data_overlay_conflicts() {
    use ConflictResult::*;
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use lance_table::transaction::{DataOverlayGroup, UpdateMode};
    use roaring::RoaringBitmap;

    // Our transaction overlays fragment 1.
    let overlay_op = |fragment_id: u64| Operation::DataOverlay {
        groups: vec![DataOverlayGroup {
            fragment_id,
            overlays: vec![DataOverlayFile {
                data_file: DataFile::new_legacy_from_fields("overlay.lance", vec![0], None),
                coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
                committed_version: 0,
            }],
        }],
    };
    let update_removing = |removed_fragment_ids: Vec<u64>| Operation::Update {
        removed_fragment_ids,
        updated_fragments: vec![],
        new_fragments: vec![],
        fields_modified: vec![],
        mem_wal_dir_id: None,
        compacted_sstables: Vec::new(),
        fields_for_preserving_frag_bitmap: vec![],
        update_mode: None,
        inserted_rows_filter: None,
        updated_fragment_offsets: None,
    };
    let delete = |updated: Vec<Fragment>, deleted: Vec<u64>| Operation::Delete {
        updated_fragments: updated,
        deleted_fragment_ids: deleted,
        predicate: "x > 2".to_string(),
    };
    // A row-moving update (RewriteRows) relocates the updated rows into
    // new_fragments; an in-place column rewrite (RewriteColumns) leaves rows
    // where they are.
    let update_moving = |updated: Vec<Fragment>, new: Vec<Fragment>| Operation::Update {
        removed_fragment_ids: vec![],
        updated_fragments: updated,
        new_fragments: new,
        fields_modified: vec![],
        mem_wal_dir_id: None,
        compacted_sstables: Vec::new(),
        fields_for_preserving_frag_bitmap: vec![],
        update_mode: Some(UpdateMode::RewriteRows),
        inserted_rows_filter: None,
        updated_fragment_offsets: None,
    };
    let update_rewrite_columns = |updated: Vec<Fragment>| Operation::Update {
        removed_fragment_ids: vec![],
        updated_fragments: updated,
        new_fragments: vec![],
        fields_modified: vec![0],
        mem_wal_dir_id: None,
        compacted_sstables: Vec::new(),
        fields_for_preserving_frag_bitmap: vec![],
        update_mode: Some(UpdateMode::RewriteColumns),
        inserted_rows_filter: None,
        updated_fragment_offsets: None,
    };
    let rewrite_of = |old: &Fragment| Operation::Rewrite {
        groups: vec![RewriteGroup {
            old_fragments: vec![old.clone()],
            new_fragments: vec![],
        }],
        rewritten_indices: vec![],
        frag_reuse_index: None,
    };

    let fragment0 = Fragment::new(0);
    let fragment1 = Fragment::new(1);
    // Fields 0 and 1; our overlay covers field 0.
    let two_field_schema =
        lance_core::datatypes::Schema::try_from(&arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("a", arrow_schema::DataType::Int32, true),
            arrow_schema::Field::new("b", arrow_schema::DataType::Int32, true),
        ]))
        .unwrap();

    // Each case is checked against our overlay on fragment 1.
    let cases: Vec<(Operation, ConflictResult)> = vec![
        // Permissive: preserves physical offsets / leaves fragment 1 in place.
        (
            Operation::Append {
                fragments: vec![fragment0.clone()],
            },
            Compatible,
        ),
        (
            Operation::CreateIndex {
                new_indices: vec![],
                removed_indices: vec![],
            },
            Compatible,
        ),
        (
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(
                    1,
                    DataFile::new_legacy_from_fields("r.lance", vec![0], None),
                )],
                data_change: true,
            },
            Compatible,
        ),
        // Another overlay on the same fragment stacks rather than conflicts.
        (overlay_op(1), Compatible),
        // A Delete only tombstones rows (deletion vector) on fragment 1, and
        // an in-place column rewrite preserves offsets, so both are compatible.
        (delete(vec![fragment1.clone()], vec![]), Compatible),
        (update_rewrite_columns(vec![fragment1.clone()]), Compatible),
        (update_removing(vec![2]), Compatible),
        // ...but removing our overlaid fragment 1 orphans the overlay -> conflict.
        (delete(vec![], vec![1]), Retryable),
        (update_removing(vec![1]), Retryable),
        // A row-moving update re-creates the rows it touches from the
        // pre-overlay base. Whether that actually drops any overlaid cell is
        // a per-row question answered in `finish_data_overlay` (see
        // test_data_overlay_finish_conflicts_with_row_moving_update), so the
        // check itself defers rather than conflicting; a moving update on any
        // fragment is compatible at this stage.
        (
            update_moving(vec![fragment1.clone()], vec![fragment0.clone()]),
            Compatible,
        ),
        (
            update_moving(vec![fragment0.clone()], vec![fragment0.clone()]),
            Compatible,
        ),
        // Rewriting fragment 1 invalidates its physical offsets -> conflict;
        // a rewrite of a different fragment does not.
        (rewrite_of(&fragment1), Retryable),
        (rewrite_of(&fragment0), Compatible),
        // Merge rewrites the whole fragment list; Restore replaces the dataset.
        (
            Operation::Merge {
                fragments: vec![fragment1.clone()],
                schema: lance_core::datatypes::Schema::default(),
                preserves_nullability: true,
            },
            Retryable,
        ),
        (Operation::Restore { version: 1 }, NotCompatible),
        // A projection that keeps our overlaid field 0 is compatible; one that
        // drops it would leave our overlay covering a missing field.
        (
            Operation::Project {
                schema: two_field_schema.clone(),
                preserves_nullability: true,
            },
            Compatible,
        ),
        (
            Operation::Project {
                schema: two_field_schema.project_by_ids(&[1], true),
                preserves_nullability: true,
            },
            Retryable,
        ),
        // Overwrite/Restore replace the dataset, and UpdateMemWalState does
        // not rebase against data operations — all hard conflicts.
        (
            Operation::Overwrite {
                fragments: vec![fragment0.clone()],
                schema: lance_core::datatypes::Schema::default(),
                config_upsert_values: None,
                initial_bases: None,
            },
            NotCompatible,
        ),
        (
            Operation::UpdateMemWalState {
                dir_id: String::new(),
                compacted_sstables: vec![],
            },
            NotCompatible,
        ),
    ];

    for (other, expected) in cases {
        let mut rebase = TransactionRebase {
            row_history: None,
            transaction: Transaction::new(0, overlay_op(1), None),
            initial_fragments: HashMap::new(),
            modified_fragment_ids: modified_fragment_ids(&overlay_op(1)).collect::<HashSet<_>>(),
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
            delete_row_overlap_requires_retry: false,
        };
        let other_txn = Transaction::new(0, other.clone(), None);
        let result = rebase.check_txn(&other_txn, 1);
        match expected {
            Compatible => assert!(
                result.is_ok(),
                "overlay should be compatible with {other:?}, got {result:?}"
            ),
            Retryable => assert!(
                matches!(result, Err(Error::RetryableCommitConflict { .. })),
                "overlay should retryably conflict with {other:?}, got {result:?}"
            ),
            NotCompatible => assert!(
                matches!(result, Err(Error::IncompatibleTransaction { .. })),
                "overlay should be incompatible with {other:?}, got {result:?}"
            ),
        }
    }
}

#[test]
fn test_rewrite_conflicts_with_data_overlay() {
    // Reverse direction of test_data_overlay_conflicts: our transaction is a
    // Rewrite and a concurrent DataOverlay has already committed. A rewrite
    // changes the physical row addresses of the fragments it touches, so an
    // overlay on one of those fragments is invalidated (retryable); an
    // overlay on any other fragment is unaffected.
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use lance_table::transaction::DataOverlayGroup;
    use roaring::RoaringBitmap;

    let overlay_on = |fragment_id: u64| Operation::DataOverlay {
        groups: vec![DataOverlayGroup {
            fragment_id,
            overlays: vec![DataOverlayFile {
                data_file: DataFile::new_legacy_from_fields("overlay.lance", vec![0], None),
                coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
                committed_version: 0,
            }],
        }],
    };
    // Our transaction rewrites fragment 1.
    let rewrite_op = Operation::Rewrite {
        groups: vec![RewriteGroup {
            old_fragments: vec![Fragment::new(1)],
            new_fragments: vec![],
        }],
        rewritten_indices: vec![],
        frag_reuse_index: None,
    };

    for (other, expect_conflict) in [(overlay_on(1), true), (overlay_on(0), false)] {
        let mut rebase = TransactionRebase {
            row_history: None,
            transaction: Transaction::new(0, rewrite_op.clone(), None),
            initial_fragments: HashMap::new(),
            modified_fragment_ids: modified_fragment_ids(&rewrite_op).collect::<HashSet<_>>(),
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
            delete_row_overlap_requires_retry: false,
        };
        let other_txn = Transaction::new(0, other.clone(), None);
        let result = rebase.check_txn(&other_txn, 1);
        if expect_conflict {
            assert!(
                matches!(result, Err(Error::RetryableCommitConflict { .. })),
                "rewrite of fragment 1 should retryably conflict with {other:?}, got {result:?}"
            );
        } else {
            assert!(
                result.is_ok(),
                "rewrite of fragment 1 should not conflict with {other:?}, got {result:?}"
            );
        }
    }
}

#[test]
fn test_update_conflicts_with_data_overlay() {
    // Reverse direction of test_data_overlay_conflicts: our transaction is an
    // Update and a concurrent DataOverlay has already committed. A row-moving
    // update relocates the rows it touches, so an overlay on one of those
    // fragments can no longer be applied (retryable); an overlay on any other
    // fragment is compatible. An in-place column rewrite preserves rows but
    // replaces the whole column from its own snapshot, so it conflicts
    // whenever the overlay covers a fragment and field it rewrote.
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use lance_table::transaction::{DataOverlayGroup, UpdateMode};
    use roaring::RoaringBitmap;

    let overlay_on_field = |fragment_id: u64, field: i32| Operation::DataOverlay {
        groups: vec![DataOverlayGroup {
            fragment_id,
            overlays: vec![DataOverlayFile {
                data_file: DataFile::new_legacy_from_fields("overlay.lance", vec![field], None),
                coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
                committed_version: 0,
            }],
        }],
    };
    let overlay_on = |fragment_id: u64| overlay_on_field(fragment_id, 0);
    // Our update always touches fragment 1.
    let update =
        |update_mode: Option<UpdateMode>, new_fragments: Vec<Fragment>| Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![Fragment::new(1)],
            new_fragments,
            fields_modified: vec![0],
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode,
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
        };

    // The overlay covers physical offset 0 of its fragment. Row addresses
    // pack the fragment id in the high 32 bits and the offset in the low 32.
    let rows_on = |fragment_id: u64, offsets: &[u32]| {
        let mut map = RowAddrTreeMap::new();
        map.insert_bitmap(
            fragment_id as u32,
            RoaringBitmap::from_iter(offsets.iter().copied()),
        );
        map
    };

    // (update, committed overlay, moved rows the update carries, expect conflict)
    let cases = [
        // Row-moving update whose moved rows include the overlaid cell -> the
        // update would undo the overlay, so conflict.
        (
            update(Some(UpdateMode::RewriteRows), vec![Fragment::new(2)]),
            overlay_on(1),
            Some(rows_on(1, &[0])),
            true,
        ),
        // ...but if the moved rows miss the overlaid cell, the overlay survives.
        (
            update(Some(UpdateMode::RewriteRows), vec![Fragment::new(2)]),
            overlay_on(1),
            Some(rows_on(1, &[5])),
            false,
        ),
        // An overlay on a fragment the update did not touch is fine.
        (
            update(Some(UpdateMode::RewriteRows), vec![Fragment::new(2)]),
            overlay_on(0),
            Some(rows_on(1, &[0])),
            false,
        ),
        // An in-place column rewrite replaces field 0 across all of fragment
        // 1 from its own snapshot, and `build_manifest` tombstones the
        // overlay for that field, so the overlay's value would be lost even
        // though it sits on a row the update never matched -> conflict.
        (
            update(Some(UpdateMode::RewriteColumns), vec![]),
            overlay_on(1),
            Some(rows_on(1, &[0])),
            true,
        ),
        // ...and the coverage is irrelevant: an overlay on a row the update
        // did not match is exactly the case that gets silently dropped.
        (
            update(Some(UpdateMode::RewriteColumns), vec![]),
            overlay_on(1),
            Some(rows_on(1, &[5])),
            true,
        ),
        // An overlay on a field the rewrite did not touch survives the
        // tombstoning, so it stays compatible.
        (
            update(Some(UpdateMode::RewriteColumns), vec![]),
            overlay_on_field(1, 7),
            Some(rows_on(1, &[0])),
            false,
        ),
        // So does an overlay on a fragment the rewrite did not touch.
        (
            update(Some(UpdateMode::RewriteColumns), vec![]),
            overlay_on(0),
            Some(rows_on(1, &[0])),
            false,
        ),
        // Without affected rows we cannot be precise, so a row-moving update
        // on the overlaid fragment falls back to a conservative conflict.
        (
            update(Some(UpdateMode::RewriteRows), vec![Fragment::new(2)]),
            overlay_on(1),
            None,
            true,
        ),
    ];

    for (update_op, other, affected_rows, expect_conflict) in cases {
        let mut rebase = TransactionRebase {
            row_history: None,
            transaction: Transaction::new(0, update_op.clone(), None),
            initial_fragments: HashMap::new(),
            modified_fragment_ids: modified_fragment_ids(&update_op).collect::<HashSet<_>>(),
            affected_rows: affected_rows.as_ref(),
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
            delete_row_overlap_requires_retry: false,
        };
        let other_txn = Transaction::new(0, other.clone(), None);
        let result = rebase.check_txn(&other_txn, 1);
        if expect_conflict {
            assert!(
                matches!(result, Err(Error::RetryableCommitConflict { .. })),
                "update should retryably conflict with {other:?}, got {result:?}"
            );
        } else {
            assert!(
                result.is_ok(),
                "update should be compatible with {other:?}, got {result:?}"
            );
        }
    }
}

async fn read_table_ab_rows(table: &Table) -> Vec<(i32, i32)> {
    let table_arc = Arc::new(table.clone());
    let mut rows = Vec::new();
    for frag in table.fragments().iter() {
        let file_frag = crate::FileFragment::new(table_arc.clone(), frag.clone());
        let live = file_frag.live_rows().await.unwrap();
        if live == 0 {
            continue;
        }
        let indices: Vec<u32> = (0..live as u32).collect();
        let batch = file_frag
            .take(&indices, &table.manifest.schema)
            .await
            .unwrap();
        let a = batch["a"].as_primitive::<Int32Type>().values();
        let b = batch["b"].as_primitive::<Int32Type>().values();
        for (&av, &bv) in a.iter().zip(b.iter()) {
            rows.push((av, bv));
        }
    }
    rows.sort_unstable();
    rows
}

#[rstest::rstest]
#[case::repacked_columns(false, false)]
#[case::repacked_fragment_then_removed(false, true)]
#[case::changed_predicate_value(true, false)]
#[case::changed_predicate_value_in_whole_fragment(true, true)]
#[tokio::test]
async fn test_delete_over_data_replacement(
    #[case] data_change: bool,
    #[case] whole_fragment: bool,
) {
    let table = Arc::new(test_dataset(6, 2).await);
    let read_version = table.manifest.version;
    assert_eq!(read_version, 1);
    let mut fragment = table.fragments()[0].clone();
    let (updated_fragments, deleted_fragment_ids, predicate) = if whole_fragment {
        (vec![], vec![fragment.id], "a < 3")
    } else {
        let updated = apply_deletion(&[0], &mut fragment, &table).await;
        (vec![updated], vec![], "a = 0")
    };
    let delete = Transaction::new_from_version(
        read_version,
        Operation::Delete {
            updated_fragments,
            deleted_fragment_ids,
            predicate: predicate.to_string(),
        },
    );

    let batch = arrow_array::RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, true),
        ])),
        vec![
            Arc::new(arrow_array::Int32Array::from(vec![
                if data_change { 9 } else { 0 },
                1,
                2,
            ])),
            Arc::new(arrow_array::Int32Array::from(vec![Some(0); 3])),
        ],
    )
    .unwrap();
    let replacement = crate::test_util::write_file(
        &table.state.storage,
        &table.state.base,
        "replacement.lance",
        &batch,
        lance_file::version::ConcreteFileVersion::V2_1,
    )
    .await;
    let latest = CommitBuilder::new(table)
        .execute(Transaction::new_from_version(
            read_version,
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(fragment.id, replacement)],
                data_change,
            },
        ))
        .await
        .unwrap();
    assert_eq!(latest.manifest.version, 2);

    let result = CommitBuilder::new(Arc::new(latest.clone()))
        .execute(delete)
        .await;
    if data_change {
        let error = result.expect_err("the selected row no longer matches the delete predicate");
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert_eq!(
            read_table_ab_rows(&latest).await,
            vec![(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (9, 0)]
        );
        return;
    }

    let committed = result.expect("a repack kept the values seen by the delete");
    assert_eq!(committed.manifest.version, 3);
    let fragments = committed.fragments();
    if whole_fragment {
        assert_eq!(fragments.as_slice(), &latest.fragments()[1..]);
        assert_eq!(
            read_table_ab_rows(&committed).await,
            vec![(3, 0), (4, 0), (5, 0)]
        );
        return;
    }
    assert_eq!(fragments.len(), 2);
    assert_eq!(fragments[1], latest.fragments()[1]);
    let fragment = &fragments[0];
    assert_eq!(fragment.files.len(), 1);
    assert_eq!(fragment.files[0].path, "replacement.lance");
    let deletions = read_deletion_file(
        fragment.id,
        fragment.deletion_file.as_ref().unwrap(),
        &committed.state.base,
        committed.state.storage.as_ref(),
    )
    .await
    .unwrap();
    assert_eq!(deletions.len(), 1);
    assert!(deletions.contains(0));
    assert_eq!(
        read_table_ab_rows(&committed).await,
        vec![(1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]
    );

    // A second delete prepared after the repack sees the repacked files.
    // Its disjoint deletion must merge with the first delete.
    let mut fragment = latest.fragments()[0].clone();
    let updated = apply_deletion(&[1], &mut fragment, &latest).await;
    let mut affected_rows = RowAddrTreeMap::new();
    affected_rows.insert_bitmap(fragment.id as u32, [1].into_iter().collect());
    let merged = CommitBuilder::new(Arc::new(latest.clone()))
        .with_affected_rows(affected_rows)
        .execute(Transaction::new_from_version(
            latest.manifest.version,
            Operation::Delete {
                updated_fragments: vec![updated],
                deleted_fragment_ids: vec![],
                predicate: "a = 1".to_string(),
            },
        ))
        .await
        .expect("the first delete must record the repacked file layout");
    assert_eq!(merged.manifest.version, 4);
    let fragment = &merged.fragments()[0];
    assert_eq!(fragment.files[0].path, "replacement.lance");
    let deletions = read_deletion_file(
        fragment.id,
        fragment.deletion_file.as_ref().unwrap(),
        &merged.state.base,
        merged.state.storage.as_ref(),
    )
    .await
    .unwrap();
    assert_eq!(deletions.len(), 2);
    assert!(deletions.contains(0));
    assert!(deletions.contains(1));
    assert_eq!(
        read_table_ab_rows(&merged).await,
        vec![(2, 0), (3, 0), (4, 0), (5, 0)]
    );
}

async fn assert_deletion_offsets(table: &Table, frag_idx: usize, expected: &[u32]) {
    let frag = &table.fragments()[frag_idx];
    let deletions = read_deletion_file(
        frag.id,
        frag.deletion_file.as_ref().unwrap(),
        &table.state.base,
        table.state.storage.as_ref(),
    )
    .await
    .unwrap();
    assert_eq!(deletions.len(), expected.len());
    for &offset in expected {
        assert!(deletions.contains(offset));
    }
}

#[rstest::rstest]
#[case::disjoint_overlay_rebases_and_preserves_both(2, false)]
#[case::overlapping_overlay_conflicts_retryably(0, true)]
#[tokio::test]
async fn test_delete_rebase_over_concurrent_data_overlay_e2e(
    #[case] overlay_offset: u32,
    #[case] expect_conflict: bool,
) {
    let v1 = Arc::new(test_dataset(6, 2).await);
    let mut frag0 = v1.fragments()[0].clone();
    let updated0 = apply_deletion(&[0], &mut frag0, &v1).await;
    let mut affected_rows = RowAddrTreeMap::new();
    affected_rows.insert_bitmap(0, RoaringBitmap::from_iter([0]));
    let delete_txn = Transaction::new_from_version(
        v1.manifest.version,
        Operation::Delete {
            updated_fragments: vec![updated0],
            deleted_fragment_ids: vec![],
            predicate: "a = 0".into(),
        },
    );

    let overlay_batch = arrow_array::RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("b", DataType::Int32, true)])),
        vec![Arc::new(arrow_array::Int32Array::from(vec![Some(77)]))],
    )
    .unwrap();
    let mut overlay_file = crate::test_util::write_file(
        &v1.state.storage,
        &v1.state.base,
        "overlay_b.lance",
        &overlay_batch,
        lance_file::version::ConcreteFileVersion::V2_1,
    )
    .await;
    overlay_file.fields = vec![1].into();
    let v2 = CommitBuilder::new(v1.clone())
        .execute(Transaction::new_from_version(
            v1.manifest.version,
            Operation::DataOverlay {
                groups: vec![DataOverlayGroup {
                    fragment_id: 0,
                    overlays: vec![DataOverlayFile {
                        data_file: overlay_file,
                        coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([
                            overlay_offset,
                        ])),
                        committed_version: 0,
                    }],
                }],
            },
        ))
        .await
        .unwrap();

    let res = CommitBuilder::new(Arc::new(v2.clone()))
        .with_affected_rows(affected_rows)
        .execute(delete_txn)
        .await;
    if expect_conflict {
        let err = res.expect_err("overlay touching deleted offset 0 must conflict");
        assert!(
            matches!(err, Error::RetryableCommitConflict { .. })
                && err.to_string().contains("DataOverlay")
        );
        assert_eq!(
            read_table_ab_rows(&v2).await,
            vec![(0, 77), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]
        );
        return;
    }

    let v3 = res.expect("overlay on disjoint offset 2 must allow delete rebase");
    assert_eq!((v3.manifest.version, v3.fragments().len()), (3, 2));
    let f0 = &v3.fragments()[0];
    assert_eq!(f0.files, v2.fragments()[0].files);
    assert_eq!(
        (
            f0.overlays.len(),
            f0.overlays[0].data_file.path.as_str(),
            f0.overlays[0].committed_version
        ),
        (1, "overlay_b.lance", 2)
    );
    assert_deletion_offsets(&v3, 0, &[0]).await;
    assert_eq!(
        read_table_ab_rows(&v3).await,
        vec![(1, 0), (2, 77), (3, 0), (4, 0), (5, 0)]
    );
}

#[rstest::rstest]
#[case::partial_delete(false)]
#[case::whole_fragment_delete(true)]
#[tokio::test]
async fn test_delete_rebase_over_concurrent_append_e2e(#[case] whole_fragment: bool) {
    let v1 = Arc::new(test_dataset(6, 2).await);
    let mut frag0 = v1.fragments()[0].clone();
    let (updated_fragments, deleted_fragment_ids) = if whole_fragment {
        (vec![], vec![frag0.id])
    } else {
        (vec![apply_deletion(&[1], &mut frag0, &v1).await], vec![])
    };
    let delete_txn = Transaction::new_from_version(
        v1.manifest.version,
        Operation::Delete {
            updated_fragments,
            deleted_fragment_ids,
            predicate: if whole_fragment { "a < 3" } else { "a = 1" }.into(),
        },
    );

    let append_batch = arrow_array::RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, true),
        ])),
        vec![
            Arc::new(arrow_array::Int32Array::from(vec![10, 11])),
            Arc::new(arrow_array::Int32Array::from(vec![Some(5), Some(5)])),
        ],
    )
    .unwrap();
    let appended_file = crate::test_util::write_file(
        &v1.state.storage,
        &v1.state.base,
        "appended.lance",
        &append_batch,
        lance_file::version::ConcreteFileVersion::V2_1,
    )
    .await;
    let v2 = CommitBuilder::new(v1.clone())
        .execute(Transaction::new_from_version(
            v1.manifest.version,
            Operation::Append {
                fragments: vec![Fragment {
                    files: vec![appended_file],
                    physical_rows: Some(2),
                    ..Fragment::new(0)
                }],
            },
        ))
        .await
        .unwrap();

    let v3 = CommitBuilder::new(Arc::new(v2))
        .execute(delete_txn)
        .await
        .expect("delete must rebase cleanly over concurrent append");
    assert_eq!(
        (v3.manifest.version, v3.manifest.max_fragment_id),
        (3, Some(2))
    );
    let frag_ids: Vec<u64> = v3.fragments().iter().map(|f| f.id).collect();
    if whole_fragment {
        assert_eq!(frag_ids, vec![1, 2]);
        assert_eq!(v3.fragments()[1].files[0].path, "appended.lance");
        assert_eq!(
            read_table_ab_rows(&v3).await,
            vec![(3, 0), (4, 0), (5, 0), (10, 5), (11, 5)]
        );
    } else {
        assert_eq!(frag_ids, vec![0, 1, 2]);
        assert_eq!(v3.fragments()[2].files[0].path, "appended.lance");
        assert_deletion_offsets(&v3, 0, &[1]).await;
        assert_eq!(
            read_table_ab_rows(&v3).await,
            vec![(0, 0), (2, 0), (3, 0), (4, 0), (5, 0), (10, 5), (11, 5)]
        );
    }
}

/// Reverse direction of `test_data_overlay_conflicts`: our transaction is a
/// Delete and a concurrent DataOverlay has already committed. The delete chose
/// its rows from values read before the overlay, so it must retry when the
/// overlay covers a row it deletes; an overlay on rows or fragments it keeps is
/// compatible. The first field in the overlay covers physical offset 0.
#[rstest::rstest]
#[case::deletes_overlaid_row(vec![1], vec![], Some((1, Some(vec![0, 5]))), 1, None, true)]
#[case::deletes_other_rows(vec![1], vec![], Some((1, Some(vec![5]))), 1, None, false)]
#[case::deletes_row_overlaid_by_second_field(vec![1], vec![], Some((1, Some(vec![5]))), 1, Some(5), true)]
#[case::overlay_on_other_fragment(vec![1], vec![], Some((1, Some(vec![0]))), 0, None, false)]
#[case::deletes_every_row(vec![1], vec![], Some((1, None)), 1, None, true)]
#[case::no_rows_recorded_for_fragment(vec![1], vec![], Some((2, Some(vec![0]))), 1, None, true)]
#[case::no_affected_rows(vec![1], vec![], None, 1, None, true)]
#[case::removes_overlaid_fragment(vec![], vec![1], None, 1, None, true)]
#[case::removes_other_fragment(vec![], vec![1], None, 0, None, false)]
fn test_delete_conflicts_with_data_overlay(
    #[case] updated_fragment_ids: Vec<u64>,
    #[case] deleted_fragment_ids: Vec<u64>,
    // The fragment the delete recorded rows for and their offsets; `None`
    // offsets select the whole fragment.
    #[case] deleted_rows: Option<(u32, Option<Vec<u32>>)>,
    #[case] overlay_fragment_id: u64,
    #[case] second_field_offset: Option<u32>,
    #[case] expect_conflict: bool,
) {
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use lance_table::transaction::DataOverlayGroup;
    use roaring::RoaringBitmap;

    let delete = Operation::Delete {
        updated_fragments: updated_fragment_ids
            .into_iter()
            .map(Fragment::new)
            .collect(),
        deleted_fragment_ids,
        predicate: "x > 2".to_string(),
    };
    let first_field_offsets = RoaringBitmap::from_iter([0]);
    let (fields, coverage) = match second_field_offset {
        Some(offset) => (
            vec![0, 1],
            OverlayCoverage::sparse(vec![
                first_field_offsets,
                RoaringBitmap::from_iter([offset]),
            ]),
        ),
        None => (vec![0], OverlayCoverage::dense(first_field_offsets)),
    };
    let overlay = Operation::DataOverlay {
        groups: vec![DataOverlayGroup {
            fragment_id: overlay_fragment_id,
            overlays: vec![DataOverlayFile {
                data_file: DataFile::new_legacy_from_fields("overlay.lance", fields, None),
                coverage,
                committed_version: 0,
            }],
        }],
    };
    let affected_rows = deleted_rows.map(|(fragment_id, offsets)| {
        let mut rows = RowAddrTreeMap::new();
        match offsets {
            Some(offsets) => rows.insert_bitmap(fragment_id, RoaringBitmap::from_iter(offsets)),
            None => rows.insert_fragment(fragment_id),
        }
        rows
    });

    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: Transaction::new(0, delete.clone(), None),
        initial_fragments: HashMap::new(),
        modified_fragment_ids: modified_fragment_ids(&delete).collect::<HashSet<_>>(),
        affected_rows: affected_rows.as_ref(),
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
        delete_row_overlap_requires_retry: false,
    };
    let result = rebase.check_txn(&Transaction::new(0, overlay, None), 1);
    if expect_conflict {
        let error = result.expect_err("delete should conflict with the overlay");
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "expected a retryable conflict, got {error}"
        );
        assert!(error.to_string().contains("DataOverlay"), "{error}");
    } else {
        assert!(
            result.is_ok(),
            "delete should be compatible with the overlay, got {result:?}"
        );
    }
}

/// A delete-only `Update` (empty `new_fragments`) and a row-moving `Update`
/// without per-fragment row offsets both select rows from values read before a
/// concurrent `DataOverlay`, so they follow the same rule as `Delete`: retry
/// when the overlay covers a removed row or when per-fragment offsets are
/// absent, and stay compatible when the overlay only covers kept rows or
/// untouched fragments. The first field in the overlay covers physical offset 0.
#[rstest::rstest]
#[case::delete_only_removes_overlaid_row(
    Some(lance_table::transaction::UpdateMode::RewriteRows),
    vec![1],
    vec![],
    vec![],
    Some((1, Some(vec![0, 5]))),
    (1, None),
    true
)]
#[case::delete_only_removes_other_rows(
    Some(lance_table::transaction::UpdateMode::RewriteRows),
    vec![1],
    vec![],
    vec![],
    Some((1, Some(vec![5]))),
    (1, None),
    false
)]
#[case::delete_only_removes_row_overlaid_by_second_field(
    Some(lance_table::transaction::UpdateMode::RewriteRows),
    vec![1],
    vec![],
    vec![],
    Some((1, Some(vec![5]))),
    (1, Some(5)),
    true
)]
#[case::delete_only_overlay_on_other_fragment(
    Some(lance_table::transaction::UpdateMode::RewriteRows),
    vec![1],
    vec![],
    vec![],
    Some((1, Some(vec![0]))),
    (0, None),
    false
)]
#[case::delete_only_removes_every_row(
    Some(lance_table::transaction::UpdateMode::RewriteRows),
    vec![1],
    vec![],
    vec![],
    Some((1, None)),
    (1, None),
    true
)]
#[case::delete_only_no_rows_recorded_for_fragment(
    Some(lance_table::transaction::UpdateMode::RewriteRows),
    vec![1],
    vec![],
    vec![],
    Some((2, Some(vec![0]))),
    (1, None),
    true
)]
#[case::delete_only_no_affected_rows(
    Some(lance_table::transaction::UpdateMode::RewriteRows),
    vec![1],
    vec![],
    vec![],
    None,
    (1, None),
    true
)]
#[case::delete_only_removes_overlaid_fragment(
    Some(lance_table::transaction::UpdateMode::RewriteRows),
    vec![],
    vec![1],
    vec![],
    None,
    (1, None),
    true
)]
#[case::delete_only_removes_overlaid_fragment_with_partial_offsets(
    Some(lance_table::transaction::UpdateMode::RewriteRows),
    vec![],
    vec![1],
    vec![],
    Some((1, Some(vec![5]))),
    (1, None),
    true
)]
#[case::delete_only_removes_other_fragment(
    Some(lance_table::transaction::UpdateMode::RewriteRows),
    vec![],
    vec![1],
    vec![],
    None,
    (0, None),
    false
)]
#[case::moving_update_removes_every_row(
    Some(lance_table::transaction::UpdateMode::RewriteRows),
    vec![1],
    vec![],
    vec![2],
    Some((1, None)),
    (1, None),
    true
)]
#[case::moving_update_no_rows_recorded_for_fragment(
    Some(lance_table::transaction::UpdateMode::RewriteRows),
    vec![1],
    vec![],
    vec![2],
    Some((2, Some(vec![0]))),
    (1, None),
    true
)]
#[case::mode_none_delete_only_removes_overlaid_row(
    None,
    vec![1],
    vec![],
    vec![],
    Some((1, Some(vec![0]))),
    (1, None),
    true
)]
#[case::mode_none_delete_only_removes_other_rows(
    None,
    vec![1],
    vec![],
    vec![],
    Some((1, Some(vec![5]))),
    (1, None),
    false
)]
fn test_delete_only_update_conflicts_with_data_overlay(
    #[case] update_mode: Option<lance_table::transaction::UpdateMode>,
    #[case] updated_fragment_ids: Vec<u64>,
    #[case] removed_fragment_ids: Vec<u64>,
    #[case] new_fragment_ids: Vec<u64>,
    // The fragment the update recorded rows for and their offsets; `None`
    // offsets select the whole fragment.
    #[case] removed_rows: Option<(u32, Option<Vec<u32>>)>,
    #[case] (overlay_fragment_id, second_field_offset): (u64, Option<u32>),
    #[case] expect_conflict: bool,
) {
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use lance_table::transaction::DataOverlayGroup;
    use roaring::RoaringBitmap;

    let update = Operation::Update {
        removed_fragment_ids,
        updated_fragments: updated_fragment_ids
            .into_iter()
            .map(Fragment::new)
            .collect(),
        new_fragments: new_fragment_ids.into_iter().map(Fragment::new).collect(),
        fields_modified: vec![],
        mem_wal_dir_id: None,
        compacted_sstables: Vec::new(),
        fields_for_preserving_frag_bitmap: vec![],
        update_mode,
        inserted_rows_filter: None,
        updated_fragment_offsets: None,
    };
    let first_field_offsets = RoaringBitmap::from_iter([0]);
    let (fields, coverage) = match second_field_offset {
        Some(offset) => (
            vec![0, 1],
            OverlayCoverage::sparse(vec![
                first_field_offsets,
                RoaringBitmap::from_iter([offset]),
            ]),
        ),
        None => (vec![0], OverlayCoverage::dense(first_field_offsets)),
    };
    let overlay = Operation::DataOverlay {
        groups: vec![DataOverlayGroup {
            fragment_id: overlay_fragment_id,
            overlays: vec![DataOverlayFile {
                data_file: DataFile::new_legacy_from_fields("overlay.lance", fields, None),
                coverage,
                committed_version: 0,
            }],
        }],
    };
    let affected_rows = removed_rows.map(|(fragment_id, offsets)| {
        let mut rows = RowAddrTreeMap::new();
        match offsets {
            Some(offsets) => rows.insert_bitmap(fragment_id, RoaringBitmap::from_iter(offsets)),
            None => rows.insert_fragment(fragment_id),
        }
        rows
    });

    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: Transaction::new(0, update.clone(), None),
        initial_fragments: HashMap::new(),
        modified_fragment_ids: modified_fragment_ids(&update).collect::<HashSet<_>>(),
        affected_rows: affected_rows.as_ref(),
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
        delete_row_overlap_requires_retry: false,
    };
    let result = rebase.check_txn(&Transaction::new(0, overlay, None), 1);
    if expect_conflict {
        let error = result.expect_err("delete-only update should conflict with the overlay");
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "expected a retryable conflict, got {error}"
        );
        assert!(error.to_string().contains("DataOverlay"), "{error}");
    } else {
        assert!(
            result.is_ok(),
            "delete-only update should be compatible with the overlay, got {result:?}"
        );
    }
}

/// Appends can cross merges only if their written fields survive and no
/// nullability claim is invalidated. A projection can drop written fields,
/// since it writes no replacement data. A merge in the reverse order always
/// conflicts because it replaces the fragment list.
#[rstest::rstest]
#[case::surviving_fields(vec![0, 1, 2], false)]
#[case::removed_field(vec![0, 3], true)]
#[case::removed_nested_field(vec![0, 1, 3], true)]
#[case::unwritten_field(vec![0], false)]
#[case::reserved_ids(vec![0, -2, -3, -4, -5], false)]
fn test_schema_change_blocks_stale_append(
    #[case] written_fields: Vec<i32>,
    #[case] field_removed: bool,
    #[values(false, true)] project: bool,
) {
    for claims in [true, false] {
        let schema = (&Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new_struct("s", vec![Field::new("x", DataType::Int64, true)], true),
        ]))
            .try_into()
            .unwrap();
        let schema_change = if project {
            Operation::Project {
                schema,
                preserves_nullability: !claims,
            }
        } else {
            Operation::Merge {
                fragments: vec![Fragment::new(0)],
                schema,
                preserves_nullability: !claims,
            }
        };
        let append = Operation::Append {
            fragments: vec![Fragment {
                files: vec![DataFile::new_legacy_from_fields(
                    "append.lance",
                    written_fields.clone(),
                    None,
                )],
                ..Fragment::new(1)
            }],
        };

        let mut append_rebase = TransactionRebase {
            row_history: None,
            transaction: Transaction::new(0, append.clone(), None),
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
            delete_row_overlap_requires_retry: false,
        };
        let result = append_rebase.check_txn(&Transaction::new(0, schema_change.clone(), None), 1);
        assert_eq!(
            matches!(result, Err(Error::RetryableCommitConflict { .. })),
            claims || (!project && field_removed),
            "append rebasing over {schema_change}/claims={claims}: got {result:?}"
        );

        let mut schema_rebase = TransactionRebase {
            row_history: None,
            transaction: Transaction::new(0, schema_change.clone(), None),
            initial_fragments: HashMap::new(),
            modified_fragment_ids: HashSet::from_iter([0]),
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
            delete_row_overlap_requires_retry: false,
        };
        let result = schema_rebase.check_txn(&Transaction::new(0, append, None), 1);
        assert_eq!(
            matches!(result, Err(Error::RetryableCommitConflict { .. })),
            claims || !project,
            "{schema_change} rebasing over append/claims={claims}: got {result:?}"
        );
    }
}

/// A claim conflicts with any write that can supply values, either order.
#[test]
fn test_non_null_claim_barrier() {
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use lance_table::transaction::{DataOverlayGroup, UpdateMode};
    use roaring::RoaringBitmap;

    let file = || DataFile::new_legacy_from_fields("w.lance", vec![0], None);
    let writers = [
        (
            "append",
            Operation::Append {
                fragments: vec![Fragment::new(1)],
            },
        ),
        (
            "update",
            Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![Fragment::new(0)],
                new_fragments: vec![],
                fields_modified: vec![0],
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
        ),
        (
            "replacement",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, file())],
                data_change: true,
            },
        ),
        (
            "overlay",
            Operation::DataOverlay {
                groups: vec![DataOverlayGroup {
                    fragment_id: 0,
                    overlays: vec![DataOverlayFile {
                        data_file: file(),
                        coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
                        committed_version: 0,
                    }],
                }],
            },
        ),
    ];

    for (writer_name, writer) in &writers {
        for claims in [true, false] {
            // Keeps field 0, the one every writer here names: this case
            // is about the nullability claim, not about dropped fields.
            let project = Operation::Project {
                schema: (&Schema::new(vec![Field::new("a", DataType::Int32, true)]))
                    .try_into()
                    .unwrap(),
                preserves_nullability: !claims,
            };
            for (order, ours, theirs) in [
                ("project-rebasing", project.clone(), writer.clone()),
                ("writer-rebasing", writer.clone(), project.clone()),
            ] {
                let mut rebase = TransactionRebase {
                    row_history: None,
                    transaction: Transaction::new(0, ours.clone(), None),
                    initial_fragments: HashMap::new(),
                    modified_fragment_ids: modified_fragment_ids(&ours).collect::<HashSet<_>>(),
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
                    delete_row_overlap_requires_retry: false,
                };
                let result = rebase.check_txn(&Transaction::new(0, theirs, None), 1);
                assert_eq!(
                    matches!(result, Err(Error::RetryableCommitConflict { .. })),
                    claims,
                    "{writer_name}/claims={claims}/{order}: got {result:?}"
                );
            }
        }
    }
}

/// An in-place column rewrite cannot land on a projection that dropped the
/// field it rewrote: the fragment would keep a replacement data file for a
/// field the schema no longer has. `check_data_replacement_txn` has always
/// refused this for the other operation that rewrites a field in place.
#[rstest::rstest]
#[case::field_survives_the_projection(0, false)]
#[case::field_dropped_by_the_projection(1, true)]
fn test_column_rewrite_conflicts_with_a_projection_that_dropped_its_field(
    #[case] field_modified: u32,
    #[case] expect_conflict: bool,
) {
    use lance_table::transaction::UpdateMode;

    let rewrite = Operation::Update {
        removed_fragment_ids: vec![],
        updated_fragments: vec![Fragment::new(0)],
        new_fragments: vec![],
        fields_modified: vec![field_modified],
        mem_wal_dir_id: None,
        compacted_sstables: Vec::new(),
        fields_for_preserving_frag_bitmap: vec![],
        update_mode: Some(UpdateMode::RewriteColumns),
        inserted_rows_filter: None,
        updated_fragment_offsets: None,
    };
    // The projection keeps field 0 and nothing else.
    let project = Operation::Project {
        schema: (&Schema::new(vec![Field::new("a", DataType::Int32, true)]))
            .try_into()
            .unwrap(),
        preserves_nullability: true,
    };
    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: Transaction::new(0, rewrite.clone(), None),
        initial_fragments: HashMap::new(),
        modified_fragment_ids: modified_fragment_ids(&rewrite).collect::<HashSet<_>>(),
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
        delete_row_overlap_requires_retry: false,
    };
    let result = rebase.check_txn(&Transaction::new(0, project, None), 1);
    assert_eq!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        expect_conflict,
        "got {result:?}"
    );
}

#[tokio::test]
#[rstest::rstest]
#[case::coverage_overlaps_moved_row(vec![0u32], true)]
#[case::coverage_disjoint_from_moved_row(vec![3u32], false)]
async fn test_data_overlay_finish_conflicts_with_row_moving_update(
    #[case] coverage_offsets: Vec<u32>,
    #[case] expect_conflict: bool,
) {
    // 5 rows in one fragment. A concurrent RewriteRows update moves row 0 out
    // to a new fragment (deleting it from fragment 0). Our overlay on fragment
    // 0 conflicts only when its coverage includes the moved row; the decision
    // is made in finish, which reads the deletion vectors.
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use lance_table::transaction::{DataOverlayGroup, UpdateMode};
    use roaring::RoaringBitmap;

    let dataset = test_dataset(5, 1).await;
    let mut fragment = dataset.fragments().as_slice()[0].clone();

    let moved_fragment = Fragment::new(0)
        .with_file(
            "moved.lance",
            vec![0],
            vec![0],
            LanceFileVersion::Stable.resolve(),
            NonZero::new(10),
        )
        .with_physical_rows(1);
    let update_op = Operation::Update {
        updated_fragments: vec![apply_deletion(&[0], &mut fragment, &dataset).await],
        removed_fragment_ids: vec![],
        new_fragments: vec![moved_fragment],
        fields_modified: vec![],
        mem_wal_dir_id: None,
        compacted_sstables: Vec::new(),
        fields_for_preserving_frag_bitmap: vec![],
        update_mode: Some(UpdateMode::RewriteRows),
        inserted_rows_filter: None,
        updated_fragment_offsets: None,
    };
    let update_txn = Transaction::new_from_version(dataset.manifest.version, update_op);

    let overlay_op = Operation::DataOverlay {
        groups: vec![DataOverlayGroup {
            fragment_id: 0,
            overlays: vec![DataOverlayFile {
                data_file: DataFile::new_legacy_from_fields("overlay.lance", vec![0], None),
                coverage: OverlayCoverage::dense(RoaringBitmap::from_iter(coverage_offsets)),
                committed_version: 0,
            }],
        }],
    };
    let overlay_txn = Transaction::new_from_version(dataset.manifest.version, overlay_op);

    // Commit the update so the latest dataset reflects the moved (deleted) row.
    let latest_dataset = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(update_txn.clone())
        .await
        .unwrap();

    let mut rebase = TransactionRebase::try_new(&dataset, overlay_txn.clone(), None)
        .await
        .unwrap();
    // The check defers the row-level decision to finish, flagging fragment 0.
    rebase.check_txn(&update_txn, 1).unwrap();
    assert_eq!(
        rebase
            .initial_fragments
            .iter()
            .map(|(id, (_, needs_check))| (*id, *needs_check))
            .collect::<Vec<_>>(),
        vec![(0, true)],
    );

    let res = rebase.finish(&latest_dataset).await;
    if expect_conflict {
        assert!(
            matches!(res, Err(Error::RetryableCommitConflict { .. })),
            "overlay covering the moved row should conflict, got {res:?}"
        );
    } else {
        assert!(
            res.is_ok(),
            "overlay disjoint from the moved row should succeed, got {res:?}"
        );
    }
}

#[rstest::rstest]
#[test]
#[case::indexed_field_updated(0, vec![0])]
#[case::other_field_updated(1, vec![0, 1])]
fn test_create_index_rebase_prunes_updated_field_coverage(
    #[case] field_modified: u32,
    #[case] expected_fragment_ids: Vec<u32>,
) {
    let index = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "test".to_string(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: Some(RoaringBitmap::from_iter([0, 1])),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: Transaction::new(
            1,
            Operation::CreateIndex {
                new_indices: vec![index],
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
        delete_row_overlap_requires_retry: false,
    };
    let update = Transaction::new(
        1,
        Operation::Update {
            updated_fragments: vec![Fragment::new(1)],
            removed_fragment_ids: vec![],
            new_fragments: vec![],
            fields_modified: vec![field_modified],
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
        },
        None,
    );

    rebase.check_txn(&update, 2).unwrap();

    let Operation::CreateIndex { new_indices, .. } = &rebase.transaction.operation else {
        panic!("expected CreateIndex operation");
    };
    assert_eq!(
        new_indices[0].fragment_bitmap.as_ref().unwrap(),
        &RoaringBitmap::from_iter(expected_fragment_ids)
    );
}

const KEYED: i32 = 0;
const CARRIED: i32 = 1;
const UNRELATED: i32 = 2;

/// Released writers repeat each carried column at the end of `fields`;
/// the keys-only shape lists it in `covering_fields` alone.
#[derive(Debug, Clone, Copy)]
enum CoveringShape {
    Suffix,
    KeysOnly,
}

impl CoveringShape {
    fn index(self) -> IndexMetadata {
        IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "covered".to_string(),
            fields: match self {
                Self::Suffix => vec![KEYED, CARRIED],
                Self::KeysOnly => vec![KEYED],
            },
            covering_fields: vec![CARRIED],
            dataset_version: 1,
            fragment_bitmap: Some(RoaringBitmap::from_iter([0])),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum CoveringConflictSite {
    /// The index, on a tagged table, over an `alter_columns` cast.
    IndexOverCast,
    IndexOverUntaggedCast,
    CastOverIndex,
    IndexOverProjection,
    IndexOverDataReplacement,
    DataReplacementOverIndex,
    IndexOverFoldedOverlay,
}

impl CoveringConflictSite {
    /// Whether the rebase retries, or withdraws the index's coverage of
    /// fragment 0, when the concurrent change reaches field `changed`.
    fn invalidates(self, index: IndexMetadata, changed: i32) -> bool {
        let schema = lance_core::datatypes::Schema::try_from(&Schema::new(
            ["keyed", "carried", "unrelated"]
                .map(|name| Field::new(name, DataType::Int32, false))
                .to_vec(),
        ))
        .unwrap();
        let rebase_of = |ours: Operation| TransactionRebase {
            row_history: None,
            transaction: Transaction::new(1, ours, None),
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
            delete_row_overlap_requires_retry: false,
        };
        let create_index = Operation::CreateIndex {
            new_indices: vec![index],
            removed_indices: vec![],
        };
        let replacement = Operation::DataReplacement {
            replacements: vec![DataReplacementGroup(
                0,
                DataFile::new_legacy_from_fields("replaced.lance", vec![changed], None),
            )],
            data_change: true,
        };
        let (mut rebase, theirs) = match self {
            Self::IndexOverCast | Self::IndexOverUntaggedCast | Self::IndexOverProjection => {
                let mut rebase = rebase_of(create_index);
                let history = IndexMetadata {
                    uuid: Uuid::new_v4(),
                    name: FRAG_REUSE_INDEX_NAME.to_string(),
                    fields: vec![],
                    covering_fields: vec![],
                    dataset_version: 1,
                    fragment_bitmap: None,
                    index_details: None,
                    index_version: 1,
                    created_at: None,
                    base_id: None,
                    files: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    local_fragment_aliases: Default::default(),
                    minor_version: 0,
                };
                if matches!(self, Self::IndexOverCast) {
                    rebase.current_lineage = Some(TaggedLineage::new(&history, None));
                }
                rebase.read_schema = Some(schema.clone());
                let kept: Vec<i32> = [KEYED, CARRIED, UNRELATED]
                    .into_iter()
                    .filter(|field| *field != changed)
                    .collect();
                // A cast moves the column to a new field id; a projection drops it.
                let schema = schema.project_by_ids(&kept, true);
                let change = if matches!(self, Self::IndexOverProjection) {
                    Operation::Project {
                        schema,
                        preserves_nullability: true,
                    }
                } else {
                    Operation::Merge {
                        fragments: vec![],
                        schema,
                        preserves_nullability: true,
                    }
                };
                (rebase, change)
            }
            Self::CastOverIndex => {
                let kept: Vec<i32> = [KEYED, CARRIED, UNRELATED]
                    .into_iter()
                    .filter(|field| *field != changed)
                    .collect();
                // A cast moves the column to a new field id.
                let merge = Operation::Merge {
                    fragments: vec![],
                    schema: schema.project_by_ids(&kept, true),
                    preserves_nullability: true,
                };
                let mut rebase = rebase_of(merge);
                rebase.read_schema = Some(schema);
                (rebase, create_index)
            }
            Self::IndexOverDataReplacement => (rebase_of(create_index), replacement),
            Self::DataReplacementOverIndex => (rebase_of(replacement), create_index),
            Self::IndexOverFoldedOverlay => {
                let mut rebase = rebase_of(create_index);
                rebase.untagged_reuse = Some(Box::new(UntaggedReuse {
                    groups: HashSet::from([Arc::from([0u64])]),
                    sources: HashMap::from([(7, Arc::from([0u64]))]),
                    details: None,
                    loaded_from_manifest: false,
                    latest_live_fragments: RoaringBitmap::new(),
                    latest_manifest_indices: Vec::new(),
                    latest_fragments: Arc::new(vec![]),
                    vector_details_compatible: |_, _| false,
                    manifest: Arc::new(lance_table::format::Manifest::new(
                        schema,
                        Arc::new(vec![]),
                        Default::default(),
                        HashMap::new(),
                    )),
                }));
                let mut overlaid = Fragment::new(0);
                overlaid.overlays = vec![lance_table::format::overlay::DataOverlayFile {
                    data_file: DataFile::new_legacy_from_fields(
                        "overlay.lance",
                        vec![changed],
                        None,
                    ),
                    coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
                    committed_version: 2,
                }];
                let compaction = Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments: vec![overlaid],
                        new_fragments: vec![Fragment::new(7)],
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: None,
                };
                (rebase, compaction)
            }
        };
        match rebase.check_txn(&Transaction::new(1, theirs, None), 2) {
            Err(Error::RetryableCommitConflict { .. }) => true,
            Err(error) => panic!("{self:?}: {error}"),
            Ok(()) => match &rebase.transaction.operation {
                Operation::CreateIndex { new_indices, .. } => {
                    !new_indices[0].fragment_bitmap.as_ref().unwrap().contains(0)
                }
                _ => false,
            },
        }
    }
}

/// A concurrent change to a new index's keyed or carried column makes
/// the rebase retry or withdraw coverage, whether or not `fields`
/// repeats the carried column; a change to another column does not.
#[rstest::rstest]
#[case::index_over_cast(CoveringConflictSite::IndexOverCast)]
#[case::index_over_untagged_cast(CoveringConflictSite::IndexOverUntaggedCast)]
#[case::cast_over_index(CoveringConflictSite::CastOverIndex)]
#[case::index_over_projection(CoveringConflictSite::IndexOverProjection)]
#[case::index_over_data_replacement(CoveringConflictSite::IndexOverDataReplacement)]
#[case::data_replacement_over_index(CoveringConflictSite::DataReplacementOverIndex)]
#[case::index_over_folded_overlay(CoveringConflictSite::IndexOverFoldedOverlay)]
fn test_covering_dependency(#[case] site: CoveringConflictSite) {
    for shape in [CoveringShape::Suffix, CoveringShape::KeysOnly] {
        for (column, changed, invalidates) in [
            ("keyed", KEYED, true),
            ("carried", CARRIED, true),
            ("unrelated", UNRELATED, false),
        ] {
            assert_eq!(
                site.invalidates(shape.index(), changed),
                invalidates,
                "{site:?}, {shape:?}: a change to the {column} column"
            );
        }
    }
}

/// A restore rewinds table, schema and field metadata with the rest of the
/// manifest, so a metadata update must not rebase over it; a plain config
/// upsert carries no metadata and still rebases.
#[rstest::rstest]
#[case::field_metadata(Some(HashMap::from([(0, HashMap::from([("fresh".to_string(), "{}".to_string())]))])), None, None, true)]
#[case::schema_metadata(None, Some(HashMap::from([("owner".to_string(), "refresh".to_string())])), None, true)]
#[case::table_upsert(None, None, Some(UpdateMap { update_entries: vec![("provider.active", Some("2")).into()], replace: false }), true)]
#[case::table_delete(None, None, Some(UpdateMap { update_entries: vec![("provider.active", None::<&str>).into()], replace: false }), true)]
#[case::table_replace(None, None, Some(UpdateMap { update_entries: vec![("provider.active", Some("2")).into()], replace: true }), true)]
#[case::table_clear(None, None, Some(UpdateMap { update_entries: vec![], replace: true }), true)]
#[case::empty_table_update(None, None, Some(UpdateMap { update_entries: vec![], replace: false }), false)]
#[case::config_only(None, None, None, false)]
fn test_update_config_conflicts_with_restore(
    #[case] field_metadata: Option<HashMap<u32, HashMap<String, String>>>,
    #[case] schema_metadata: Option<HashMap<String, String>>,
    #[case] table_metadata: Option<UpdateMap>,
    #[case] conflicts: bool,
) {
    let restore = Transaction::new(0, Operation::Restore { version: 1 }, None);
    let mut update = create_update_config_for_test(
        Some(HashMap::from([("key".to_string(), "value".to_string())])),
        None,
        schema_metadata,
        field_metadata,
    );
    let Operation::UpdateConfig {
        table_metadata_updates,
        ..
    } = &mut update
    else {
        unreachable!()
    };
    *table_metadata_updates = table_metadata;
    // Either commit order: the metadata the restore discarded must not
    // come back, whichever transaction rebases.
    for (ours, theirs) in [
        (update.clone(), restore.operation.clone()),
        (restore.operation, update),
    ] {
        let mut rebase = TransactionRebase {
            row_history: None,
            transaction: Transaction::new(0, ours, None),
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
            delete_row_overlap_requires_retry: false,
        };
        let result = rebase.check_txn(&Transaction::new(0, theirs, None), 1);
        if conflicts {
            let error = result.unwrap_err();
            assert!(
                matches!(error, Error::IncompatibleTransaction { .. }),
                "{error}"
            );
            assert!(error.to_string().contains("Restore"), "{error}");
        } else {
            result.unwrap();
        }
    }
}

/// A schema with fields 0, 2, and 3: field 1 was dropped.
fn project_schema_without_field_1() -> lance_core::datatypes::Schema {
    let arrow_schema = Schema::new(
        ["a", "b", "c", "d"]
            .map(|name| Field::new(name, DataType::Int32, true))
            .to_vec(),
    );
    let schema = lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap();
    schema.project_by_ids(&[0, 2, 3], true)
}

fn index_on_fields(fields: Vec<i32>) -> IndexMetadata {
    IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "idx".to_string(),
        fields,
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: Some(RoaringBitmap::from_iter([0u32])),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    }
}

#[tokio::test]
async fn test_conflicts_data_replacement() {
    use ConflictResult::*;

    let fragment0 = Fragment::new(0);
    let fragment1 = Fragment::new(1);

    let data_file_frag0_fields01 = DataFile::new_legacy_from_fields("path0_01", vec![0, 1], None);
    let data_file_frag0_fields23 = DataFile::new_legacy_from_fields("path0_23", vec![2, 3], None);
    let data_file_frag1_fields01 = DataFile::new_legacy_from_fields("path1_01", vec![0, 1], None);

    let cases = vec![
        (
            "Different fragments",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(1, data_file_frag1_fields01)],
                data_change: true,
            },
            Compatible,
        ),
        (
            "Same fragment, different fields",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields23)],
                data_change: true,
            },
            Compatible,
        ),
        (
            "Same fragment, same fields",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Retryable,
        ),
        (
            "Same fragment, overlapping fields",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(
                    0,
                    DataFile::new_legacy_from_fields("path0_12", vec![1, 2], None),
                )],
                data_change: true,
            },
            Retryable,
        ),
        (
            "DataReplacement vs Rewrite on same fragment",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: vec![fragment0.clone()],
                    new_fragments: vec![fragment1.clone()],
                }],
                rewritten_indices: vec![],
                frag_reuse_index: None,
            },
            Retryable,
        ),
        (
            "DataReplacement vs Rewrite on different fragment",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: vec![fragment1],
                    new_fragments: vec![fragment0],
                }],
                rewritten_indices: vec![],
                frag_reuse_index: None,
            },
            Compatible,
        ),
        // A concurrent Update/Delete only invalidates our positional file when it
        // removes our target fragment outright, or (a horizontal update) rewrites
        // one of our fields. A deletion-vector-only change stays aligned.
        (
            "DataReplacement vs Update (RewriteColumns) on a different field",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::Update {
                updated_fragments: vec![Fragment::new(0)],
                removed_fragment_ids: vec![],
                new_fragments: vec![],
                fields_modified: vec![2],
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            Compatible,
        ),
        (
            // RewriteColumns new_fragments are unrelated inserts, not moved rows.
            "DataReplacement vs Update (RewriteColumns) with inserts on a different field",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::Update {
                updated_fragments: vec![Fragment::new(0)],
                removed_fragment_ids: vec![],
                new_fragments: vec![Fragment::new(5)],
                fields_modified: vec![2],
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            Compatible,
        ),
        (
            "DataReplacement vs Update (RewriteColumns) that rewrote one of our fields",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::Update {
                updated_fragments: vec![Fragment::new(0)],
                removed_fragment_ids: vec![],
                new_fragments: vec![],
                fields_modified: vec![1],
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            Retryable,
        ),
        (
            "DataReplacement vs Update (RewriteRows) that moved our rows",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::Update {
                updated_fragments: vec![Fragment::new(0)],
                removed_fragment_ids: vec![],
                new_fragments: vec![Fragment::new(5)],
                fields_modified: vec![],
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(RewriteRows),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            Retryable,
        ),
        (
            "DataReplacement vs Update that removed our fragment",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::Update {
                updated_fragments: vec![],
                removed_fragment_ids: vec![0],
                new_fragments: vec![],
                fields_modified: vec![],
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: None,
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            NotCompatible,
        ),
        (
            "DataReplacement vs Update (RewriteRows) that moved a different fragment's rows",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::Update {
                updated_fragments: vec![Fragment::new(1)],
                removed_fragment_ids: vec![],
                new_fragments: vec![Fragment::new(5)],
                fields_modified: vec![],
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(RewriteRows),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            Compatible,
        ),
        (
            "DataReplacement vs Delete (deletion-vector only) on same fragment",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::Delete {
                deleted_fragment_ids: vec![],
                updated_fragments: vec![Fragment::new(0)],
                predicate: "a > 0".to_string(),
            },
            Compatible,
        ),
        (
            "DataReplacement vs Delete that removes the fragment",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::Delete {
                deleted_fragment_ids: vec![0],
                updated_fragments: vec![],
                predicate: "a > 0".to_string(),
            },
            NotCompatible,
        ),
        // Merge rewrites the whole fragment list -> always conflicts.
        (
            "DataReplacement vs Merge",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::Merge {
                fragments: vec![Fragment::new(0)],
                schema: lance_core::datatypes::Schema::default(),
                preserves_nullability: true,
            },
            Retryable,
        ),
        (
            // Unlike every other case here, op1 is CreateIndex and op2 is
            // DataReplacement. This is deliberate, not an inconsistency:
            // `check_txn` dispatches on op1's operation type, so only
            // op1 == CreateIndex reaches `check_create_index_txn`'s
            // `Operation::DataReplacement` arm, which is the arm this case
            // targets. Swapping the order to match the other cases would
            // instead exercise the mirrored `check_data_replacement_txn`'s
            // `Operation::CreateIndex` arm, leaving the intended arm with
            // zero coverage.
            "CreateIndex covering a field vs DataReplacement of that field",
            Operation::CreateIndex {
                new_indices: vec![IndexMetadata {
                    uuid: Uuid::new_v4(),
                    name: "covering_idx".to_string(),
                    fields: vec![0, 3],
                    covering_fields: vec![3],
                    dataset_version: 1,
                    fragment_bitmap: Some(RoaringBitmap::from_iter([0u32])),
                    index_details: None,
                    index_version: 0,
                    created_at: None,
                    base_id: None,
                    files: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    local_fragment_aliases: Default::default(),
                    minor_version: 0,
                }],
                removed_indices: vec![],
            },
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(
                    0,
                    DataFile::new_legacy_from_fields("path0_3", vec![3], None),
                )],
                data_change: true,
            },
            Retryable,
        ),
        // A replacement whose values only moved (compaction) retries where
        // a data-changing one fails, and never conflicts with an index.
        (
            "Moved DataReplacement vs Delete that removes the fragment",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: false,
            },
            Operation::Delete {
                deleted_fragment_ids: vec![0],
                updated_fragments: vec![],
                predicate: "a > 0".to_string(),
            },
            Retryable,
        ),
        (
            "Moved DataReplacement vs Project that dropped one of its fields",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: false,
            },
            Operation::Project {
                schema: project_schema_without_field_1(),
                preserves_nullability: true,
            },
            Retryable,
        ),
        (
            "DataReplacement vs Project that dropped one of its fields",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: true,
            },
            Operation::Project {
                schema: project_schema_without_field_1(),
                preserves_nullability: true,
            },
            NotCompatible,
        ),
        (
            "Moved DataReplacement vs CreateIndex on one of its fields",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: false,
            },
            Operation::CreateIndex {
                new_indices: vec![index_on_fields(vec![1])],
                removed_indices: vec![],
            },
            Compatible,
        ),
        (
            // op1 is CreateIndex for the same reason as the case above.
            "CreateIndex on a field vs moved DataReplacement of that field",
            Operation::CreateIndex {
                new_indices: vec![index_on_fields(vec![1])],
                removed_indices: vec![],
            },
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: false,
            },
            Compatible,
        ),
        // A moved replacement still retries against anything that wrote
        // new values into a field it moves: committed over them, it would
        // publish the values it read before they changed.
        (
            "Moved DataReplacement vs DataReplacement of an overlapping field",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: false,
            },
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(
                    0,
                    DataFile::new_legacy_from_fields("path0_1", vec![1], None),
                )],
                data_change: true,
            },
            Retryable,
        ),
        (
            "Moved DataReplacement vs Update (RewriteColumns) that rewrote one of its fields",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01.clone())],
                data_change: false,
            },
            Operation::Update {
                updated_fragments: vec![Fragment::new(0)],
                removed_fragment_ids: vec![],
                new_fragments: vec![],
                fields_modified: vec![1],
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            Retryable,
        ),
        (
            // op1 is the Update: committed after the move, it would put
            // back the fragment's files as it read them.
            "Update (RewriteColumns) of a field vs moved DataReplacement of that field",
            Operation::Update {
                updated_fragments: vec![Fragment::new(0)],
                removed_fragment_ids: vec![],
                new_fragments: vec![],
                fields_modified: vec![1],
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, data_file_frag0_fields01)],
                data_change: false,
            },
            Retryable,
        ),
    ];

    for (description, op1, op2, expected) in cases {
        let txn1 = Transaction::new(0, op1.clone(), None);
        let txn2 = Transaction::new(0, op2.clone(), None);

        let mut rebase = TransactionRebase {
            row_history: None,
            transaction: txn1,
            initial_fragments: HashMap::new(),
            modified_fragment_ids: modified_fragment_ids(&op1).collect::<HashSet<_>>(),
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
            delete_row_overlap_requires_retry: false,
        };

        let result = rebase.check_txn(&txn2, 1);
        match expected {
            Compatible => {
                assert!(
                    result.is_ok(),
                    "{}: expected Compatible but got {:?}",
                    description,
                    result
                );
            }
            NotCompatible => {
                // Removal returns a non-retryable IncompatibleTransaction so the
                // caller can drop the fragment instead of retrying.
                assert!(
                    matches!(result, Err(Error::IncompatibleTransaction { .. })),
                    "{}: expected NotCompatible but got {:?}",
                    description,
                    result
                )
            }
            Retryable => {
                assert!(
                    matches!(result, Err(Error::RetryableCommitConflict { .. })),
                    "{}: expected Retryable but got {:?}",
                    description,
                    result
                );
            }
        }
    }
}

fn make_test_vec_details(payload: &[u8]) -> Arc<prost_types::Any> {
    Arc::new(prost_types::Any {
        type_url: "/lance.index.pb.VectorIndexDetails".to_string(),
        value: payload.to_vec(),
    })
}

fn make_test_vec_index(
    uuid_byte: u8,
    frags: Option<&[u32]>,
    dataset_version: u64,
    details: Option<Arc<prost_types::Any>>,
    index_version: i32,
) -> IndexMetadata {
    IndexMetadata {
        uuid: uuid::Uuid::from_bytes([uuid_byte; 16]),
        name: "embedding_idx".to_string(),
        fields: vec![1],
        dataset_version,
        fragment_bitmap: frags.map(|ids| ids.iter().copied().collect()),
        index_details: details,
        index_version,
        created_at: Some(chrono::DateTime::from_timestamp_millis(1_700_000_000_000).unwrap()),
        base_id: None,
        files: None,
        covering_fields: vec![],
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    }
}

#[test]
fn test_disjoint_untagged_vector_create_index_rebase_matrix() {
    use lance_table::format::{DataFile, DeletionFile, DeletionFileType};
    use lance_table::system_index::frag_reuse::{FragDigest, FragReuseGroup};

    // Tag 6 (`50 = (6 << 3) | 2`) = RabitQuantization; tag 4 (`34 = (4 << 3) | 2`) = ProductQuantization.
    let rq_details = make_test_vec_details(&[8, 2, 50, 4, 8, 5, 16, 1]);
    let pq_details = make_test_vec_details(&[8, 2, 34, 4, 8, 8, 16, 16]);
    let make_vec_index = make_test_vec_index;
    let make_fri_remap = |dataset_version: u64| FragReuseVersion {
        dataset_version,
        groups: vec![FragReuseGroup {
            changed_row_addrs: vec![1],
            old_frags: vec![FragDigest {
                id: 4,
                physical_rows: 10,
                num_deleted_rows: 0,
            }],
            new_frags: vec![FragDigest {
                id: 4,
                physical_rows: 10,
                num_deleted_rows: 0,
            }],
        }],
    };

    let make_frag = |id: u64, path: &str, deletion: Option<u64>| -> Fragment {
        let mut frag = Fragment::new(id);
        frag.files = vec![DataFile::new_legacy_from_fields(
            path.to_string(),
            vec![0, 1],
            None,
        )];
        frag.deletion_file = deletion.map(|ver| DeletionFile {
            read_version: ver,
            id: id * 10 + ver,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: None,
        });
        frag
    };

    let schema = lance_core::datatypes::Schema::default();
    let base_frags = || -> Vec<Fragment> {
        vec![
            make_frag(0, "f0.lance", None),
            make_frag(1, "f1.lance", None),
            make_frag(2, "f2.lance", None),
            make_frag(3, "f3.lance", None),
            make_frag(4, "f4.lance", None),
            make_frag(5, "f5.lance", None),
        ]
    };
    let build_rebase = |self_new: Vec<IndexMetadata>,
                        self_rem: Vec<IndexMetadata>,
                        latest_indices: Vec<IndexMetadata>,
                        read_frags: Vec<Fragment>,
                        latest_frags: Vec<Fragment>,
                        remap_versions: Vec<FragReuseVersion>,
                        config: HashMap<String, String>|
     -> TransactionRebase<'static> {
        let op = Operation::CreateIndex {
            new_indices: self_new,
            removed_indices: self_rem,
        };
        let live_frags: RoaringBitmap = latest_frags.iter().map(|frag| frag.id as u32).collect();
        let mut manifest_val = lance_table::format::Manifest::new(
            schema.clone(),
            Arc::new(latest_frags.clone()),
            Default::default(),
            HashMap::new(),
        );
        manifest_val.config = config;
        let manifest = Arc::new(manifest_val);
        let details = (!remap_versions.is_empty()).then(|| {
            Arc::new(FragReuseIndexDetails {
                versions: remap_versions,
            })
        });
        TransactionRebase {
            row_history: None,
            transaction: Transaction::new(5, op, None),
            initial_fragments: HashMap::new(),
            modified_fragment_ids: HashSet::new(),
            affected_rows: None,
            delete_row_overlap_requires_retry: false,
            frag_reuse_base: None,
            conflicting_mem_wal_compacted_sstables: Vec::new(),
            current_lineage: None,
            untagged_reuse: Some(Box::new(UntaggedReuse {
                groups: HashSet::new(),
                sources: HashMap::new(),
                details,
                loaded_from_manifest: true,
                latest_live_fragments: live_frags,
                latest_manifest_indices: latest_indices,
                latest_fragments: Arc::new(latest_frags),
                vector_details_compatible: |lhs, rhs| {
                    lance_table::format::IndexDetailsType::from_url(&lhs.type_url)
                        == Some(lance_table::format::IndexDetailsType::Vector)
                        && !lhs.value.is_empty()
                        && lhs == rhs
                },
                manifest,
            })),
            current_live: None,
            current_schema: None,
            read_fragments: Some(Box::new(ReadFragments {
                fragments: Arc::new(read_frags),
                moved_files: None,
                dataset: None,
            })),
            read_schema: Some(schema.clone()),
            reuse: Default::default(),
            staged_replay: false,
        }
    };

    // Baseline segments: cold anchors A(0,1), B(2,3); hot T0(4); unindexed frag 5.
    let seg_a = make_vec_index(1, Some(&[0, 1]), 1, Some(rq_details.clone()), 1);
    let seg_b = make_vec_index(2, Some(&[2, 3]), 2, Some(rq_details.clone()), 1);
    let seg_t0 = make_vec_index(3, Some(&[4]), 4, Some(rq_details.clone()), 1);
    let seg_c = make_vec_index(10, Some(&[0, 1, 2, 3]), 6, Some(rq_details.clone()), 1);
    let seg_t0_next = make_vec_index(11, Some(&[4, 5]), 6, Some(rq_details.clone()), 1);
    let seg_t0_fresh = make_vec_index(12, Some(&[5]), 6, Some(rq_details.clone()), 1);

    // 1. Positive Order A: tail-fold committed first -> cold consolidation rebases cleanly.
    {
        let mut rebase = build_rebase(
            vec![seg_c.clone()],
            vec![seg_a.clone(), seg_b.clone()],
            vec![seg_a.clone(), seg_b.clone(), seg_t0_next.clone()],
            base_frags(),
            base_frags(),
            vec![],
            HashMap::new(),
        );
        let other = Transaction::new(
            5,
            Operation::CreateIndex {
                new_indices: vec![seg_t0_next.clone()],
                removed_indices: vec![seg_t0.clone()],
            },
            None,
        );
        assert!(rebase.check_txn(&other, 6).is_ok(), "Order A must rebase");
    }

    // Shared committed cold-consolidation transaction reused across all matrix cases.
    let committed_consolidation = Transaction::new(
        5,
        Operation::CreateIndex {
            new_indices: vec![seg_c.clone()],
            removed_indices: vec![seg_a.clone(), seg_b.clone()],
        },
        None,
    );

    // 2. Positive Order B: cold consolidation committed first -> tail-fold rebases cleanly.
    {
        let mut rebase = build_rebase(
            vec![seg_t0_next.clone()],
            vec![seg_t0.clone()],
            vec![seg_c.clone(), seg_t0.clone()],
            base_frags(),
            base_frags(),
            vec![],
            HashMap::new(),
        );
        assert!(
            rebase.check_txn(&committed_consolidation, 6).is_ok(),
            "Order B must rebase"
        );
    }

    // 3. Positive Mode 1 fresh append -> cold consolidation committed first.
    {
        let mut rebase = build_rebase(
            vec![seg_t0_fresh.clone()],
            vec![],
            vec![seg_c.clone()],
            base_frags(),
            base_frags(),
            vec![],
            HashMap::new(),
        );
        assert!(
            rebase.check_txn(&committed_consolidation, 6).is_ok(),
            "Mode 1 fresh append over cold consolidation must rebase"
        );
    }

    // 4. Positive: FRI remap with dataset_version < segment.dataset_version does NOT block.
    {
        let mut rebase = build_rebase(
            vec![seg_t0_next.clone()],
            vec![seg_t0.clone()],
            vec![seg_c.clone(), seg_t0.clone()],
            base_frags(),
            base_frags(),
            vec![make_fri_remap(3)],
            HashMap::new(),
        );
        assert!(
            rebase.check_txn(&committed_consolidation, 6).is_ok(),
            "Remap older than segment.dataset_version must not block"
        );
    }

    // 5. Negative Invariant 1: mismatched vector details (PQ vs RQ) fails closed.
    {
        let bad_other_new = make_vec_index(10, Some(&[0, 1, 2, 3]), 6, Some(pq_details), 1);
        let mut rebase = build_rebase(
            vec![seg_t0_next.clone()],
            vec![seg_t0.clone()],
            vec![bad_other_new.clone(), seg_t0.clone()],
            base_frags(),
            base_frags(),
            vec![],
            HashMap::new(),
        );
        let other = Transaction::new(
            5,
            Operation::CreateIndex {
                new_indices: vec![bad_other_new],
                removed_indices: vec![seg_a.clone(), seg_b],
            },
            None,
        );
        assert!(matches!(
            rebase.check_txn(&other, 6),
            Err(Error::RetryableCommitConflict { .. })
        ));
    }

    // 6. Negative Invariant 2: duplicate output UUID (same-name or cross-name) fails closed.
    {
        let dup = make_vec_index(10, Some(&[4, 5]), 6, Some(rq_details.clone()), 1);
        let mut rebase = build_rebase(
            vec![dup],
            vec![seg_t0.clone()],
            vec![seg_c.clone(), seg_t0.clone()],
            base_frags(),
            base_frags(),
            vec![],
            HashMap::new(),
        );
        assert!(matches!(
            rebase.check_txn(&committed_consolidation, 6),
            Err(Error::RetryableCommitConflict { .. })
        ));
    }
    {
        // Cross-name duplicate output UUID: Worker B submits a disjoint
        // replacement under `vec_idx` plus the same staged UUID (`10`, i.e.
        // `seg_c.uuid`) under another logical index name `other_idx`.
        let mut cross_name_dup = make_vec_index(10, Some(&[4, 5]), 6, Some(rq_details.clone()), 1);
        cross_name_dup.name = "other_idx".to_string();
        let mut rebase = build_rebase(
            vec![seg_t0_next.clone(), cross_name_dup],
            vec![seg_t0.clone()],
            vec![seg_c.clone(), seg_t0.clone()],
            base_frags(),
            base_frags(),
            vec![],
            HashMap::new(),
        );
        assert!(matches!(
            rebase.check_txn(&committed_consolidation, 6),
            Err(Error::RetryableCommitConflict { .. })
        ));
    }

    // 7. Negative Invariant 3a: changed source fragment data file fails closed.
    {
        let mut latest = base_frags();
        latest[4] = make_frag(4, "f4_rewritten.lance", None);
        let mut rebase = build_rebase(
            vec![seg_t0_next.clone()],
            vec![seg_t0.clone()],
            vec![seg_c.clone(), seg_t0.clone()],
            base_frags(),
            latest,
            vec![],
            HashMap::new(),
        );
        assert!(matches!(
            rebase.check_txn(&committed_consolidation, 6),
            Err(Error::RetryableCommitConflict { .. })
        ));
    }

    // 8. Negative Invariant 3b: deletion-vector restore protection fails closed.
    {
        let mut read = base_frags();
        read[4] = make_frag(4, "f4.lance", Some(2));
        let mut latest = base_frags();
        latest[4] = make_frag(4, "f4.lance", None); // restored deletion file
        let mut rebase = build_rebase(
            vec![seg_t0_next.clone()],
            vec![seg_t0.clone()],
            vec![seg_c.clone(), seg_t0.clone()],
            read,
            latest,
            vec![],
            HashMap::new(),
        );
        assert!(matches!(
            rebase.check_txn(&committed_consolidation, 6),
            Err(Error::RetryableCommitConflict { .. })
        ));
    }

    // 9. Negative Invariant 5: overlapping fragment bitmap or None bitmap fails closed.
    {
        let overlap = make_vec_index(11, Some(&[3, 4, 5]), 6, Some(rq_details.clone()), 1);
        let mut rebase = build_rebase(
            vec![overlap],
            vec![seg_t0.clone()],
            vec![seg_c.clone(), seg_t0.clone()],
            base_frags(),
            base_frags(),
            vec![],
            HashMap::new(),
        );
        assert!(matches!(
            rebase.check_txn(&committed_consolidation, 6),
            Err(Error::RetryableCommitConflict { .. })
        ));
    }
    {
        let no_bitmap = make_vec_index(11, None, 6, Some(rq_details.clone()), 1);
        let mut rebase = build_rebase(
            vec![no_bitmap],
            vec![seg_t0.clone()],
            vec![seg_c.clone(), seg_t0.clone()],
            base_frags(),
            base_frags(),
            vec![],
            HashMap::new(),
        );
        assert!(matches!(
            rebase.check_txn(&committed_consolidation, 6),
            Err(Error::RetryableCommitConflict { .. })
        ));
    }

    // 10. Negative Invariant 6: segment-count ceiling (>12) fails closed while ==12 rebases.
    {
        let wide_frags: Vec<Fragment> = (0u64..=15)
            .map(|id| make_frag(id, &format!("f{id}.lance"), None))
            .collect();
        let seg_t0_tail = make_vec_index(30, Some(&[15]), 6, Some(rq_details.clone()), 1);
        let mut at_ceiling = vec![seg_c.clone()];
        for i in 0u8..10 {
            let frag = 4 + u32::from(i);
            at_ceiling.push(make_vec_index(
                40 + i,
                Some(&[frag]),
                4,
                Some(rq_details.clone()),
                1,
            ));
        }
        let mut rebase_at_limit = build_rebase(
            vec![seg_t0_tail.clone()],
            vec![],
            at_ceiling.clone(),
            wide_frags.clone(),
            wide_frags.clone(),
            vec![],
            HashMap::new(),
        );
        assert!(
            rebase_at_limit
                .check_txn(&committed_consolidation, 6)
                .is_ok(),
            "live_after == 12 must rebase"
        );

        let mut over_ceiling = at_ceiling;
        over_ceiling.push(make_vec_index(
            50,
            Some(&[14]),
            4,
            Some(rq_details.clone()),
            1,
        ));
        let mut rebase_over_limit = build_rebase(
            vec![seg_t0_tail],
            vec![],
            over_ceiling,
            wide_frags.clone(),
            wide_frags,
            vec![],
            HashMap::new(),
        );
        assert!(matches!(
            rebase_over_limit.check_txn(&committed_consolidation, 6),
            Err(Error::RetryableCommitConflict { .. })
        ));
    }

    // 11. Negative Invariant 7: concurrent append-vs-append fails closed.
    {
        let other_append = make_vec_index(13, Some(&[4]), 6, Some(rq_details), 1);
        let mut rebase = build_rebase(
            vec![seg_t0_fresh],
            vec![],
            vec![seg_a, other_append.clone()],
            base_frags(),
            base_frags(),
            vec![],
            HashMap::new(),
        );
        let other = Transaction::new(
            5,
            Operation::CreateIndex {
                new_indices: vec![other_append],
                removed_indices: vec![],
            },
            None,
        );
        assert!(matches!(
            rebase.check_txn(&other, 6),
            Err(Error::RetryableCommitConflict { .. })
        ));
    }

    // 12. Negative Invariant 9: active version-aware untagged FRI remap fails closed.
    {
        let mut rebase = build_rebase(
            vec![seg_t0_next.clone()],
            vec![seg_t0.clone()],
            vec![seg_c.clone(), seg_t0.clone()],
            base_frags(),
            base_frags(),
            vec![make_fri_remap(5)],
            HashMap::new(),
        );
        assert!(matches!(
            rebase.check_txn(&committed_consolidation, 6),
            Err(Error::RetryableCommitConflict { .. })
        ));
    }

    // 13. Negative Invariant 1b: default fail-closed predicate rejects rebase
    // when no canonical vector details compatibility hook is supplied.
    {
        let mut rebase = build_rebase(
            vec![seg_t0_next],
            vec![seg_t0.clone()],
            vec![seg_c, seg_t0],
            base_frags(),
            base_frags(),
            vec![],
            HashMap::new(),
        );
        rebase.set_vector_details_compatibility(|_, _| false);
        assert!(matches!(
            rebase.check_txn(&committed_consolidation, 6),
            Err(Error::RetryableCommitConflict { .. })
        ));
    }
}

struct DisjointVectorRetryFixture {
    rq_details: Arc<prost_types::Any>,
    v2: Table,
    v3: Table,
    worker_b_txn: Transaction,
    rebased_v3_txn: Transaction,
}

async fn setup_disjoint_vector_retry_fixture(num_frags: usize) -> DisjointVectorRetryFixture {
    let rq_details = make_test_vec_details(&[8, 2, 50, 4, 8, 5, 16, 1]);
    let v1 = Arc::new(test_dataset(num_frags, 3).await);
    let base_ver = v1.manifest.version;

    // v2: initial disjoint vector segments on fragments 0 and 1.
    let seg_a = make_test_vec_index(1, Some(&[0]), base_ver, Some(rq_details.clone()), 1);
    let seg_t0 = make_test_vec_index(3, Some(&[1]), base_ver, Some(rq_details.clone()), 1);
    let v2 = CommitBuilder::new(v1)
        .execute(Transaction::new(
            base_ver,
            Operation::CreateIndex {
                new_indices: vec![seg_a.clone(), seg_t0.clone()],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap();

    // Worker B reads v2 and prepares a disjoint tail-fold under `embedding_idx`
    // replacing `seg_t0` (UUID `[3; 16]`) with fresh output UUID `[11; 16]`.
    let seg_t0_next = make_test_vec_index(
        11,
        Some(&[1, 2]),
        v2.manifest.version,
        Some(rq_details.clone()),
        1,
    );
    let worker_b_txn = Transaction::new(
        v2.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![seg_t0_next],
            removed_indices: vec![seg_t0],
        },
        None,
    );

    // v3: Worker A commits a disjoint consolidation on fragment 0 under `embedding_idx`.
    let seg_c = make_test_vec_index(
        10,
        Some(&[0]),
        v2.manifest.version,
        Some(rq_details.clone()),
        1,
    );
    let consolidation_txn = Transaction::new(
        v2.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![seg_c],
            removed_indices: vec![seg_a],
        },
        None,
    );
    let v3 = CommitBuilder::new(Arc::new(v2.clone()))
        .execute(consolidation_txn.clone())
        .await
        .unwrap();

    // Attempt 1: Worker B checks v3 -> disjoint rebase exemption granted and `finish` succeeds.
    let mut attempt1 = TransactionRebase::try_new(&v2, worker_b_txn.clone(), None)
        .await
        .unwrap()
        .with_read_version_dataset(&v2)
        .await
        .unwrap();
    attempt1.load_current_lineage(&v3).await.unwrap();
    attempt1.set_vector_details_compatibility(|lhs, rhs| lhs == rhs);
    assert!(
        attempt1
            .check_txn(&consolidation_txn, v3.manifest.version)
            .is_ok(),
        "Attempt 1 must receive disjoint rebase exemption"
    );
    let rebased_v3_txn = attempt1
        .finish(&v3)
        .await
        .expect("Attempt 1 finish must succeed before concurrent takeover");

    DisjointVectorRetryFixture {
        rq_details,
        v2,
        v3,
        worker_b_txn,
        rebased_v3_txn,
    }
}

#[tokio::test]
async fn test_disjoint_vector_create_index_retry_revalidates_output_uuid_freshness() {
    let DisjointVectorRetryFixture {
        rq_details,
        v2,
        v3,
        worker_b_txn,
        ..
    } = setup_disjoint_vector_retry_fixture(9).await;

    // v4: Before Worker B publishes, another worker commits the SAME staged UUID
    // `[11; 16]` under a DIFFERENT logical index name `other_idx`.
    let mut other_name_seg =
        make_test_vec_index(11, Some(&[2]), v3.manifest.version, Some(rq_details), 1);
    other_name_seg.name = "other_idx".to_string();
    let other_name_txn = Transaction::new(
        v3.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![other_name_seg],
            removed_indices: vec![],
        },
        None,
    );
    let v4 = CommitBuilder::new(Arc::new(v3))
        .execute(other_name_txn.clone())
        .await
        .unwrap();

    // Attempt 2: Publication retry checks only the newer commit (v4). Because
    // `other_idx != embedding_idx`, `check_txn` does not hit the same-name
    // predicate, so `finish` must re-prove output UUID freshness against v4's
    // live manifest and fail closed instead of dropping `other_idx`'s segment.
    let mut attempt2 = TransactionRebase::try_new(&v2, worker_b_txn, None)
        .await
        .unwrap()
        .with_read_version_dataset(&v2)
        .await
        .unwrap();
    attempt2.load_current_lineage(&v4).await.unwrap();
    attempt2.set_vector_details_compatibility(|lhs, rhs| lhs == rhs);
    assert!(
        attempt2
            .check_txn(&other_name_txn, v4.manifest.version)
            .is_ok()
    );
    assert!(matches!(
        attempt2.finish(&v4).await,
        Err(Error::RetryableCommitConflict { .. })
    ));
}

#[tokio::test]
async fn test_disjoint_vector_create_index_retry_revalidates_removed_uuid_ownership() {
    let DisjointVectorRetryFixture {
        rq_details,
        v3,
        rebased_v3_txn,
        ..
    } = setup_disjoint_vector_retry_fixture(9).await;

    // v4: Before Worker B publishes, another writer relists removed source UUID
    // `[3; 16]` under a DIFFERENT logical index name `other_idx`.
    let mut other_name_seg =
        make_test_vec_index(3, Some(&[2]), v3.manifest.version, Some(rq_details), 1);
    other_name_seg.name = "other_idx".to_string();
    let other_name_txn = Transaction::new(
        v3.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![other_name_seg],
            removed_indices: vec![],
        },
        None,
    );
    let v4 = CommitBuilder::new(Arc::new(v3.clone()))
        .execute(other_name_txn.clone())
        .await
        .unwrap();

    // Attempt 2: Publication retry checks only the newer commit (v4). Because
    // `other_idx != embedding_idx`, `check_txn` does not hit the same-name
    // predicate, so `finish` must revalidate removal ownership against v4's
    // live manifest and fail closed instead of dropping `other_idx`'s segment.
    let mut attempt2 = TransactionRebase::try_new(&v3, rebased_v3_txn, None)
        .await
        .unwrap()
        .with_read_version_dataset(&v3)
        .await
        .unwrap();
    attempt2.load_current_lineage(&v4).await.unwrap();
    attempt2.set_vector_details_compatibility(|lhs, rhs| lhs == rhs);
    assert!(
        attempt2
            .check_txn(&other_name_txn, v4.manifest.version)
            .is_ok()
    );
    assert!(matches!(
        attempt2.finish(&v4).await,
        Err(Error::RetryableCommitConflict { .. })
    ));
}

#[tokio::test]
async fn test_create_index_relist_same_uuid_across_unrelated_append_and_reject_modified_or_new_uuid()
 {
    let rq_details = make_test_vec_details(&[8, 2, 50, 4, 8, 5, 16, 1]);
    let v1 = Arc::new(test_dataset(10, 3).await);
    let base_ver = v1.manifest.version;

    // v2: initial segment `seg_a` (UUID `[21; 16]`) under `embedding_idx` with
    // sub-millisecond `created_at` precision retained in the commit cache while
    // manifest reads truncate to milliseconds.
    let mut seg_a = make_test_vec_index(21, Some(&[0]), base_ver, Some(rq_details.clone()), 1);
    seg_a.created_at = Some(chrono::DateTime::from_timestamp(1_700_000_000, 123_456_789).unwrap());
    let v2 = CommitBuilder::new(v1)
        .execute(Transaction::new(
            base_ver,
            Operation::CreateIndex {
                new_indices: vec![seg_a.clone()],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap();

    // v3: unrelated concurrent `Append` with a valid populated fragment leaves
    // `seg_a` unchanged in the manifest.
    let append_batch = arrow_array::RecordBatch::try_new(
        Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("a", arrow_schema::DataType::Int32, false),
            arrow_schema::Field::new("b", arrow_schema::DataType::Int32, true),
        ])),
        vec![
            Arc::new(arrow_array::Int32Array::from(vec![100, 101])),
            Arc::new(arrow_array::Int32Array::from(vec![Some(1), Some(2)])),
        ],
    )
    .unwrap();
    let appended_file = crate::test_util::write_file(
        &v2.state.storage,
        &v2.state.base,
        "relist_append.lance",
        &append_batch,
        lance_file::version::ConcreteFileVersion::V2_1,
    )
    .await;
    let append_txn = Transaction::new(
        v2.manifest.version,
        Operation::Append {
            fragments: vec![Fragment {
                files: vec![appended_file],
                physical_rows: Some(2),
                ..Fragment::new(3)
            }],
        },
        None,
    );
    let v3 = CommitBuilder::new(Arc::new(v2.clone()))
        .execute(append_txn.clone())
        .await
        .unwrap();
    // Simulate another session reading `v3` from disk (millisecond-truncated
    // `created_at`) while `v2` retains the writer's nanosecond commit cache.
    let mut v3_cold = v3.clone();
    v3_cold
        .state
        .set_session(Arc::new(crate::TableSession::default()));
    let cached_v2_seg = load_all_indices(&v2, None)
        .await
        .unwrap()
        .iter()
        .find(|idx| idx.uuid == seg_a.uuid)
        .unwrap()
        .clone();
    let persisted_v3_seg = load_all_indices(&v3_cold, None)
        .await
        .unwrap()
        .iter()
        .find(|idx| idx.uuid == seg_a.uuid)
        .unwrap()
        .clone();
    assert_eq!(
        cached_v2_seg.created_at.unwrap().timestamp_subsec_nanos(),
        123_456_789
    );
    assert_eq!(
        persisted_v3_seg
            .created_at
            .unwrap()
            .timestamp_subsec_nanos(),
        123_000_000
    );

    // Case 1: Legitimate same-UUID replacement (`operation.rs:79-84`) without
    // explicit `removed_indices` must succeed when `seg_a` existed unchanged
    // under the same name at the read snapshot (`v2`), even when `v2` retains
    // nanosecond precision in cache and `v3_cold` recovers milliseconds from disk.
    let seg_a_replacement = make_test_vec_index(
        21,
        Some(&[0, 1]),
        v2.manifest.version,
        Some(rq_details.clone()),
        1,
    );
    let relist_txn = Transaction::new(
        v2.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![seg_a_replacement.clone()],
            removed_indices: vec![],
        },
        None,
    );
    let mut relist_rebase = TransactionRebase::try_new(&v2, relist_txn.clone(), None)
        .await
        .unwrap()
        .with_read_version_dataset(&v2)
        .await
        .unwrap();
    relist_rebase.load_current_lineage(&v3_cold).await.unwrap();
    assert!(
        relist_rebase
            .check_txn(&append_txn, v3_cold.manifest.version)
            .is_ok()
    );
    assert!(
        relist_rebase.finish(&v3_cold).await.is_ok(),
        "relisting an unchanged same-name UUID from the read snapshot across an Append must succeed"
    );

    // Case 2: If a concurrent commit modifies that same UUID (`v4`), relisting
    // it from stale read snapshot `v2` must fail closed on retry.
    let seg_a_concurrent_mod = make_test_vec_index(
        21,
        Some(&[0, 2]),
        v3.manifest.version,
        Some(rq_details.clone()),
        1,
    );
    let mod_txn = Transaction::new(
        v3.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![seg_a_concurrent_mod],
            removed_indices: vec![],
        },
        None,
    );
    let v4 = CommitBuilder::new(Arc::new(v3.clone()))
        .execute(mod_txn)
        .await
        .unwrap();
    let mut modified_rebase = TransactionRebase::try_new(&v2, relist_txn, None)
        .await
        .unwrap()
        .with_read_version_dataset(&v2)
        .await
        .unwrap();
    modified_rebase.load_current_lineage(&v4).await.unwrap();
    assert!(matches!(
        modified_rebase.finish(&v4).await,
        Err(Error::RetryableCommitConflict { .. })
    ));

    // Case 3: A newly occupied UUID that did not exist at `v2` (published in
    // `v5` under another logical name) must be rejected on retry.
    let mut newly_occupied = make_test_vec_index(
        22,
        Some(&[1]),
        v4.manifest.version,
        Some(rq_details.clone()),
        1,
    );
    newly_occupied.name = "other_idx".to_string();
    let other_txn = Transaction::new(
        v4.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![newly_occupied],
            removed_indices: vec![],
        },
        None,
    );
    let v5 = CommitBuilder::new(Arc::new(v4))
        .execute(other_txn.clone())
        .await
        .unwrap();
    let collide_txn = Transaction::new(
        v2.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![make_test_vec_index(
                22,
                Some(&[0, 1]),
                v2.manifest.version,
                Some(rq_details),
                1,
            )],
            removed_indices: vec![],
        },
        None,
    );
    let mut collide_rebase = TransactionRebase::try_new(&v2, collide_txn, None)
        .await
        .unwrap()
        .with_read_version_dataset(&v2)
        .await
        .unwrap();
    collide_rebase.load_current_lineage(&v5).await.unwrap();
    assert!(
        collide_rebase
            .check_txn(&other_txn, v5.manifest.version)
            .is_ok()
    );
    assert!(matches!(
        collide_rebase.finish(&v5).await,
        Err(Error::RetryableCommitConflict { .. })
    ));
}

#[tokio::test]
async fn test_exact_source_cas_create_index_retry_rejects_cross_name_uuid_ownership() {
    let rq_details = make_test_vec_details(&[8, 2, 50, 4, 8, 5, 16, 1]);
    let v1 = Arc::new(test_dataset(9, 3).await);
    let base_ver = v1.manifest.version;

    // v2: initial vector segment `seg_s` (UUID `[3; 16]`) on fragment 0 under `embedding_idx`.
    let seg_s = make_test_vec_index(3, Some(&[0]), base_ver, Some(rq_details.clone()), 1);
    let v2 = CommitBuilder::new(v1)
        .execute(Transaction::new(
            base_ver,
            Operation::CreateIndex {
                new_indices: vec![seg_s.clone()],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap();

    // Merge worker prepares an `EXACT_SOURCE_CAS_PROPERTY` replacement of `seg_s`
    // under `embedding_idx` with fresh output UUID `[11; 16]`.
    let seg_s_next = make_test_vec_index(
        11,
        Some(&[0]),
        v2.manifest.version,
        Some(rq_details.clone()),
        1,
    );
    let mut cas_props = HashMap::new();
    cas_props.insert(
        lance_table::transaction::EXACT_SOURCE_CAS_PROPERTY.to_string(),
        "true".to_string(),
    );
    let merge_txn = lance_table::transaction::TransactionBuilder::new(
        v2.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![seg_s_next],
            removed_indices: vec![seg_s.clone()],
        },
    )
    .transaction_properties(Some(Arc::new(cas_props)))
    .build();

    // v3: A disjoint same-name append commits on fragment 1 under `embedding_idx`.
    let seg_append = make_test_vec_index(10, Some(&[1]), v2.manifest.version, Some(rq_details), 1);
    let append_txn = Transaction::new(
        v2.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![seg_append],
            removed_indices: vec![],
        },
        None,
    );
    let v3 = CommitBuilder::new(Arc::new(v2.clone()))
        .execute(append_txn.clone())
        .await
        .unwrap();

    // v4: Before the merge publishes, another writer relists UUID `[3; 16]`
    // under `other_idx` while preserving the exact `fragment_bitmap`,
    // `dataset_version`, and `base_id`.
    let mut relisted_other_name = seg_s;
    relisted_other_name.name = "other_idx".to_string();
    let other_name_txn = Transaction::new(
        v3.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![relisted_other_name],
            removed_indices: vec![],
        },
        None,
    );
    let v4 = CommitBuilder::new(Arc::new(v3.clone()))
        .execute(other_name_txn.clone())
        .await
        .unwrap();

    // Attempt 1: Rebase across v3 (disjoint same-name append -> exemption
    // admitted and `finish` succeeds while `seg_s` is still owned by `embedding_idx`).
    let mut attempt1 = TransactionRebase::try_new(&v2, merge_txn, None)
        .await
        .unwrap()
        .with_read_version_dataset(&v2)
        .await
        .unwrap();
    attempt1.load_current_lineage(&v3).await.unwrap();
    attempt1.set_vector_details_compatibility(|lhs, rhs| lhs == rhs);
    assert!(
        attempt1.check_txn(&append_txn, v3.manifest.version).is_ok(),
        "disjoint same-name append must be admitted for exact-source CAS merge"
    );
    let rebased_v3_txn = attempt1
        .finish(&v3)
        .await
        .expect("Attempt 1 finish must succeed while source UUID is owned by embedding_idx");

    // Attempt 2: Publication retry checks only the newer commit (v4: cross-name
    // UUID takeover). `other_idx != embedding_idx` passes per-txn check, so
    // `finish` must reject instead of silently dropping `other_idx`'s segment by UUID.
    let mut attempt2 = TransactionRebase::try_new(&v3, rebased_v3_txn, None)
        .await
        .unwrap()
        .with_read_version_dataset(&v3)
        .await
        .unwrap();
    attempt2.load_current_lineage(&v4).await.unwrap();
    attempt2.set_vector_details_compatibility(|lhs, rhs| lhs == rhs);
    assert!(
        attempt2
            .check_txn(&other_name_txn, v4.manifest.version)
            .is_ok(),
        "other-name transaction passes per-txn check; ownership is re-proven in finish"
    );
    let err = attempt2
        .finish(&v4)
        .await
        .expect_err("exact-source CAS retry must reject removed UUID now owned by another index");
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "expected InvalidInput on cross-name exact-source CAS takeover, got {err:?}"
    );
}

#[tokio::test]
async fn test_staged_replay_skips_publication_uuid_freshness_guard() {
    let rq_details = make_test_vec_details(&[8, 2, 50, 4, 8, 5, 16, 1]);
    let v1 = test_dataset(10, 2).await;
    let base_ver = v1.manifest.version;

    // v2: segment `seg` is committed after `v1`.
    let seg = make_test_vec_index(7, Some(&[0]), base_ver, Some(rq_details), 1);
    let commit_txn = Transaction::new(
        base_ver,
        Operation::CreateIndex {
            new_indices: vec![seg.clone()],
            removed_indices: vec![],
        },
        None,
    );
    let v2 = CommitBuilder::new(Arc::new(v1.clone()))
        .execute(commit_txn.clone())
        .await
        .unwrap();

    // `replay_staged_segments` wraps already-committed source segments in a
    // synthetic non-committing `CreateIndex` at their build version with
    // `for_staged_replay()`. `finish` must allow projecting coverage without
    // treating the already-committed UUID as a publication collision.
    let mut staged = TransactionRebase::try_new(&v1, commit_txn.clone(), None)
        .await
        .unwrap()
        .for_staged_replay();
    staged.load_current_lineage(&v2).await.unwrap();
    staged.check_txn(&commit_txn, v2.manifest.version).unwrap();
    let replayed = staged
        .finish(&v2)
        .await
        .expect("for_staged_replay must skip publication UUID freshness checks");
    assert!(matches!(
        replayed.operation,
        Operation::CreateIndex {
            ref new_indices,
            ..
        } if new_indices.len() == 1 && new_indices[0].uuid == seg.uuid
    ));

    // A normal committing rebase of the same already-committed UUID (built at
    // `v1`, where it did not yet exist) must still reject at `finish`.
    let mut committing = TransactionRebase::try_new(&v1, commit_txn, None)
        .await
        .unwrap()
        .with_read_version_dataset(&v1)
        .await
        .unwrap();
    committing.load_current_lineage(&v2).await.unwrap();
    let err = committing
        .finish(&v2)
        .await
        .expect_err("normal committing rebase must still reject already-committed output UUID");
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "expected RetryableCommitConflict on already-committed output UUID, got {err:?}"
    );
}
