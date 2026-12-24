// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use lance_table::transaction::RewrittenIndex;
use lance_table::transaction::action::{
    Action as TxnAction, AddFragment, AddFragmentParts, AddIndexSegment, AddIndexSegmentParts,
    CompositeOperation, FieldRef, Ref as ActionRef, RemoveFragment, TombstoneFieldData, UserStep,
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
        local_fragment_aliases: Default::default(),
        minor_version: 0,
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
            superseded_deletions: Vec::new(),
            delete_row_overlap_requires_retry: false,
            coverage_repair: Default::default(),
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
    };
    let result = rebase.check_txn(&install, 1);
    assert!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        "{result:?}"
    );
}

#[rstest::rstest]
#[case::cast_indexed_field("cast_a", false, true)]
#[case::cast_unrelated_field("cast_b", false, false)]
#[case::add_column("add_c", false, false)]
#[case::retype_indexed_field_in_place("retype_a", false, true)]
#[case::drop_index_only("cast_a", true, false)]
#[tokio::test]
async fn test_merge_over_create_index(
    #[case] merge_kind: &str,
    #[case] drop_only: bool,
    #[case] expect_conflict: bool,
) {
    let dataset = test_dataset(4, 2).await;
    let a_id = dataset.schema().field("a").unwrap().id;
    let b_id = dataset.schema().field("b").unwrap().id;
    let mut merge_schema = dataset.schema().clone();
    match merge_kind {
        "cast_a" => {
            merge_schema = dataset.schema().project_by_ids(&[b_id], true);
            let mut cast_a =
                lance_core::datatypes::Field::new_arrow("a", DataType::Int64, false).unwrap();
            let mut next_id = i64::from(dataset.manifest.max_field_id()) + 1;
            cast_a.try_set_id(-1, &mut next_id).unwrap();
            merge_schema.fields.insert(0, cast_a);
        }
        "cast_b" => {
            merge_schema = dataset.schema().project_by_ids(&[a_id], true);
            let mut cast_b =
                lance_core::datatypes::Field::new_arrow("b", DataType::Int64, true).unwrap();
            let mut next_id = i64::from(dataset.manifest.max_field_id()) + 1;
            cast_b.try_set_id(-1, &mut next_id).unwrap();
            merge_schema.fields.push(cast_b);
        }
        "add_c" => {
            let mut col_c =
                lance_core::datatypes::Field::new_arrow("c", DataType::Int32, true).unwrap();
            let mut next_id = i64::from(dataset.manifest.max_field_id()) + 1;
            col_c.try_set_id(-1, &mut next_id).unwrap();
            merge_schema.fields.push(col_c);
        }
        "retype_a" => {
            let field = merge_schema.mut_field_by_id(a_id).unwrap();
            field.logical_type =
                lance_core::datatypes::LogicalType::try_from(&DataType::Int64).unwrap();
        }
        other => panic!("unknown merge kind: {other}"),
    }

    let merge_txn = Transaction::new_from_version(
        dataset.manifest.version,
        Operation::Merge {
            fragments: dataset.fragments().as_ref().clone(),
            schema: merge_schema,
            preserves_nullability: true,
        },
    );
    let idx = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "a_idx".to_string(),
        fields: vec![a_id],
        covering_fields: vec![],
        dataset_version: dataset.manifest.version + 1,
        fragment_bitmap: Some(RoaringBitmap::from_iter([0u32, 1])),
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
    let create_index_txn = Transaction::new_from_version(
        dataset.manifest.version,
        if drop_only {
            Operation::CreateIndex {
                new_indices: vec![],
                removed_indices: vec![idx],
            }
        } else {
            Operation::CreateIndex {
                new_indices: vec![idx],
                removed_indices: vec![],
            }
        },
    );

    let mut rebase = TransactionRebase::try_new(&dataset, merge_txn, None)
        .await
        .unwrap();
    let result = rebase.check_txn(&create_index_txn, dataset.manifest.version + 1);
    if expect_conflict {
        let error = result.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "expected RetryableCommitConflict, got {error:?}"
        );
        let message = error.to_string();
        let expected = "Merge transaction was preempted by concurrent transaction CreateIndex";
        assert!(message.contains(expected), "{message}");
    } else {
        assert!(result.is_ok(), "expected compatible merge, got {result:?}");
    }
}

/// A cast of a field nested in an index dependency, such as the item of an
/// indexed list, leaves the dependency's own id and logical type alone. A
/// real cast gives the nested field a new id and a hand-built merge can
/// retype it in place: both must conflict. A cast next to the dependency, a
/// child added under it, a rename and a relaxed nullability must not.
#[rstest::rstest]
#[case::list_item("labels", "cast", "labels.item", true)]
#[case::large_list_item("large_labels", "cast", "large_labels.item", true)]
#[case::multivector_item("multivector", "cast", "multivector.item", true)]
#[case::struct_in_list("points", "cast", "points.item.x", true)]
#[case::struct_in_large_list("large_points", "cast", "large_points.item.x", true)]
#[case::struct_in_fixed_size_list("fixed_points", "cast", "fixed_points.item.x", true)]
#[case::child_of_struct_dependency("s.t", "cast", "s.t.c", true)]
#[case::struct_sibling("s.t.a", "cast", "s.t.c", false)]
#[case::struct_uncle("s.t.a", "cast", "s.a", false)]
#[case::other_list("labels", "cast", "points.item.x", false)]
#[case::child_added_under_list("points", "add_child", "points.item", false)]
#[case::child_renamed_under_list("points", "rename", "points.item.x", false)]
#[case::child_relaxed_under_list("points", "relax", "points.item.y", false)]
#[tokio::test]
async fn test_merge_nested_change_over_create_index(
    #[case] dependency: &str,
    #[case] change: &str,
    #[case] changed: &str,
    #[case] expect_conflict: bool,
) {
    let item = |data_type| Arc::new(Field::new("item", data_type, true));
    let point = DataType::Struct(
        vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Int32, false),
        ]
        .into(),
    );
    let inner = DataType::Struct(
        vec![
            Field::new("a", DataType::Int32, true),
            Field::new("c", DataType::Int32, true),
        ]
        .into(),
    );
    let outer = DataType::Struct(
        vec![
            Field::new("a", DataType::Int32, true),
            Field::new("t", inner, true),
        ]
        .into(),
    );
    let vector = DataType::FixedSizeList(item(DataType::Float32), 4);
    let nested_schema = lance_core::datatypes::Schema::try_from(&Schema::new(vec![
        Field::new("labels", DataType::List(item(DataType::Int32)), true),
        Field::new(
            "large_labels",
            DataType::LargeList(item(DataType::Int32)),
            true,
        ),
        Field::new("multivector", DataType::List(item(vector)), true),
        Field::new("points", DataType::List(item(point.clone())), true),
        Field::new(
            "large_points",
            DataType::LargeList(item(point.clone())),
            true,
        ),
        Field::new(
            "fixed_points",
            DataType::FixedSizeList(item(point), 2),
            true,
        ),
        Field::new("s", outer, true),
    ]))
    .unwrap();
    let flat = test_dataset(4, 2).await;
    let dataset = CommitBuilder::new(Arc::new(flat.clone()))
        .execute(Transaction::new_from_version(
            flat.manifest.version,
            Operation::Overwrite {
                fragments: vec![],
                schema: nested_schema,
                config_upsert_values: None,
                initial_bases: None,
            },
        ))
        .await
        .unwrap();
    let dependency_id = dataset.schema().field(dependency).unwrap().id;
    let changed_id = dataset.schema().field(changed).unwrap().id;
    let next_id = dataset.manifest.max_field_id() + 1;

    let merge_schemas = match change {
        "cast" => [true, false]
            .into_iter()
            .map(|new_field_id| {
                let mut merge_schema = dataset.schema().clone();
                let field = merge_schema.mut_field_by_id(changed_id).unwrap();
                let wider = match field.data_type() {
                    DataType::FixedSizeList(_, size) => {
                        DataType::FixedSizeList(item(DataType::Float64), size)
                    }
                    _ => DataType::Int64,
                };
                field.logical_type = lance_core::datatypes::LogicalType::try_from(&wider).unwrap();
                if new_field_id {
                    field.id = next_id;
                }
                merge_schema
            })
            .collect::<Vec<_>>(),
        _ => {
            let mut merge_schema = dataset.schema().clone();
            let field = merge_schema.mut_field_by_id(changed_id).unwrap();
            match change {
                "add_child" => {
                    let mut child =
                        lance_core::datatypes::Field::new_arrow("z", DataType::Int32, true)
                            .unwrap();
                    child.id = next_id;
                    child.parent_id = field.id;
                    field.children.push(child);
                }
                "rename" => field.name = "renamed".to_string(),
                "relax" => field.nullable = true,
                other => panic!("unknown change: {other}"),
            }
            vec![merge_schema]
        }
    };

    for (attempt, merge_schema) in merge_schemas.into_iter().enumerate() {
        let merge_txn = Transaction::new_from_version(
            dataset.manifest.version,
            Operation::Merge {
                fragments: vec![],
                schema: merge_schema,
                preserves_nullability: change != "relax",
            },
        );
        let index = IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "idx".to_string(),
            fields: vec![dependency_id],
            covering_fields: vec![],
            dataset_version: dataset.manifest.version + 1,
            fragment_bitmap: Some(RoaringBitmap::new()),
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
        let create_index_txn = Transaction::new_from_version(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![index],
                removed_indices: vec![],
            },
        );

        let mut rebase = TransactionRebase::try_new(&dataset, merge_txn, None)
            .await
            .unwrap();
        let result = rebase.check_txn(&create_index_txn, dataset.manifest.version + 1);
        if expect_conflict {
            let error = result.unwrap_err();
            assert!(
                matches!(error, Error::RetryableCommitConflict { .. }),
                "merge {attempt}: {error:?}"
            );
            let message = error.to_string();
            let expected = "Merge transaction was preempted by concurrent transaction CreateIndex";
            assert!(message.contains(expected), "{message}");
        } else {
            assert!(result.is_ok(), "merge {attempt}: {result:?}");
        }
    }
}

/// A merge replaces the schema, so it cannot be judged across a cleaned-up
/// version: a field or an index added there would be dropped unseen. Merges
/// over fragments were already refused. This one has none and only adds a
/// field.
#[tokio::test]
async fn test_fragmentless_merge_over_missing_versions() {
    let dataset = test_dataset(4, 2).await;
    let version = dataset.manifest.version;
    let mut merge_schema = dataset.schema().clone();
    let mut new_field =
        lance_core::datatypes::Field::new_arrow("c", DataType::Int64, true).unwrap();
    let mut next_id = i64::from(dataset.manifest.max_field_id()) + 1;
    new_field.try_set_id(-1, &mut next_id).unwrap();
    merge_schema.fields.push(new_field);
    let merge_txn = Transaction::new_from_version(
        version,
        Operation::Merge {
            fragments: vec![],
            schema: merge_schema,
            preserves_nullability: true,
        },
    );

    let mut rebase = TransactionRebase::try_new(&dataset, merge_txn, None)
        .await
        .unwrap();
    let error = rebase
        .check_missing_versions(
            &[version + 1],
            version + 2,
            dataset.schema(),
            dataset.schema(),
        )
        .unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("schema changes"), "{error}");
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
        local_fragment_aliases: Default::default(),
        minor_version: 0,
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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
                    local_fragment_aliases: Default::default(),
                    minor_version: 0,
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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
        local_fragment_aliases: Default::default(),
        minor_version: 0,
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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
        local_fragment_aliases: Default::default(),
        minor_version: 0,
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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
        local_fragment_aliases: Default::default(),
        minor_version: 0,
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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
        local_fragment_aliases: Default::default(),
        minor_version: 0,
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
        local_fragment_aliases: Default::default(),
        minor_version: 0,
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
            superseded_deletions: Vec::new(),
            delete_row_overlap_requires_retry: false,
            coverage_repair: Default::default(),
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
        local_fragment_aliases: Default::default(),
        metadata: Default::default(),
        minor_version: 0,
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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
        local_fragment_aliases: Default::default(),
        minor_version: 0,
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
        local_fragment_aliases: Default::default(),
        minor_version: 0,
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
            superseded_deletions: Vec::new(),
            delete_row_overlap_requires_retry: false,
            coverage_repair: Default::default(),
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

#[test]
fn test_create_index_vs_deferred_rewrite_bitmap_and_fri_checks() {
    let make_index =
        |name: &str, fragment_bitmap: Option<RoaringBitmap>, version: u64| IndexMetadata {
            uuid: Uuid::new_v4(),
            name: name.to_string(),
            fields: vec![0],
            covering_fields: vec![],
            dataset_version: version,
            fragment_bitmap,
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
    let make_rebase = |new_indices, removed_indices, untagged_reuse| TransactionRebase {
        row_history: None,
        transaction: Transaction::new(
            1,
            Operation::CreateIndex {
                new_indices,
                removed_indices,
            },
            None,
        ),
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
    };
    let fri = make_index(
        FRAG_REUSE_INDEX_NAME,
        Some(RoaringBitmap::from_iter([3u32])),
        2,
    );
    let old_fri = make_index(FRAG_REUSE_INDEX_NAME, None, 1);
    let make_rewrite = |old_ids: &[u64], new_id: u64, with_fri: bool| {
        Transaction::new(
            1,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: old_ids.iter().copied().map(Fragment::new).collect(),
                    new_fragments: vec![Fragment::new(new_id)],
                }],
                rewritten_indices: vec![],
                frag_reuse_index: with_fri.then(|| fri.clone()),
            },
            None,
        )
    };
    let schema = lance_core::datatypes::Schema::try_from(&Schema::new(vec![Field::new(
        "x",
        DataType::Int32,
        false,
    )]))
    .unwrap();

    // Missing bitmap, single straddle, full group, disjoint coverage.
    let rewrite = make_rewrite(&[1, 2], 3, true);
    for (label, bitmap, expect_retryable) in [
        ("missing_bitmap", None, true),
        (
            "single_straddle",
            Some(RoaringBitmap::from_iter([1u32])),
            true,
        ),
        (
            "full_group",
            Some(RoaringBitmap::from_iter([1u32, 2u32])),
            false,
        ),
        ("disjoint", Some(RoaringBitmap::from_iter([5u32])), false),
    ] {
        let mut rebase = make_rebase(vec![make_index("idx", bitmap, 1)], vec![], None);
        let result = rebase.check_txn(&rewrite, 2);
        if expect_retryable {
            assert!(
                matches!(result, Err(Error::RetryableCommitConflict { .. })),
                "{label}: expected RetryableCommitConflict, got {result:?}"
            );
        } else {
            assert!(result.is_ok(), "{label}: expected Ok, got {result:?}");
        }
    }

    // Pure drop passes.
    let mut pure_drop = make_rebase(
        vec![],
        vec![make_index("idx", Some(RoaringBitmap::from_iter([1u32])), 1)],
        None,
    );
    assert!(pure_drop.check_txn(&rewrite, 2).is_ok());

    // 1-for-1 FRI cleanup passes; mixed FRI + user index is incompatible.
    let cleanup_fri = make_index(FRAG_REUSE_INDEX_NAME, None, 2);
    let mut fri_cleanup = make_rebase(vec![cleanup_fri.clone()], vec![old_fri.clone()], None);
    assert!(fri_cleanup.check_txn(&rewrite, 2).is_ok());
    let mut mixed_fri = make_rebase(
        vec![
            cleanup_fri,
            make_index("idx", Some(RoaringBitmap::from_iter([1u32])), 1),
        ],
        vec![old_fri],
        None,
    );
    assert!(matches!(
        mixed_fri.check_txn(&rewrite, 2),
        Err(Error::IncompatibleTransaction { .. })
    ));

    // Chained deferred compactions: [1, 2] -> [3], then [3, 4] -> [5].
    let chained_reuse = UntaggedReuse {
        groups: HashSet::from([Arc::from([1u64, 2u64]), Arc::from([3u64, 4u64])]),
        sources: HashMap::from([(3, Arc::from([1u64, 2u64])), (5, Arc::from([3u64, 4u64]))]),
        outputs: HashMap::from([(1, vec![3]), (2, vec![3]), (3, vec![5]), (4, vec![5])]),
        manifest: Arc::new(lance_table::format::Manifest::new(
            schema.clone(),
            Arc::new(vec![]),
            Default::default(),
            HashMap::new(),
        )),
    };
    let mut chained = make_rebase(
        vec![make_index(
            "idx",
            Some(RoaringBitmap::from_iter([1u32, 2u32])),
            1,
        )],
        vec![],
        Some(Box::new(chained_reuse)),
    );
    let second_rewrite = make_rewrite(&[3, 4], 5, false);
    assert!(matches!(
        chained.check_txn(&second_rewrite, 3),
        Err(Error::RetryableCommitConflict { .. })
    ));

    // Folded overlay withdraws the group before the straddle check, so no false conflict fires.
    let overlay_reuse = UntaggedReuse {
        groups: HashSet::from([Arc::from([0u64, 1u64])]),
        sources: HashMap::from([(2, Arc::from([0u64, 1u64]))]),
        outputs: HashMap::from([(0, vec![2]), (1, vec![2])]),
        manifest: Arc::new(lance_table::format::Manifest::new(
            schema,
            Arc::new(vec![]),
            Default::default(),
            HashMap::new(),
        )),
    };
    let mut overlaid = Fragment::new(0);
    overlaid.overlays = vec![lance_table::format::overlay::DataOverlayFile {
        data_file: DataFile::new_legacy_from_fields("overlay.lance", vec![0], None),
        coverage: lance_table::format::overlay::OverlayCoverage::dense(RoaringBitmap::from_iter([
            0u32,
        ])),
        committed_version: 2,
    }];
    let overlay_rewrite = Transaction::new(
        1,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![overlaid, Fragment::new(1)],
                new_fragments: vec![Fragment::new(2)],
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
        None,
    );
    let mut folded = make_rebase(
        vec![make_index("idx", Some(RoaringBitmap::from_iter([0u32])), 1)],
        vec![],
        Some(Box::new(overlay_reuse)),
    );
    assert!(folded.check_txn(&overlay_rewrite, 2).is_ok());
    let Operation::CreateIndex { new_indices, .. } = &folded.transaction.operation else {
        panic!("expected CreateIndex");
    };
    assert!(
        !new_indices[0].fragment_bitmap.as_ref().unwrap().contains(0),
        "folded overlay should have withdrawn fragment 0"
    );
}

#[test]
fn test_create_index_conflicts_with_committed_deferred_rewrite_under_stable_row_ids() {
    let row_id_domain_index = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "vector_ivf".to_string(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: Some(RoaringBitmap::from_iter([5u32])),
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
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let row_addr_domain_index = IndexMetadata {
        name: "btree_idx".to_string(),
        index_details: Some(Arc::new(prost_types::Any {
            type_url: "type.googleapis.com/lance.table.BTreeIndexDetails".to_string(),
            value: Vec::new(),
        })),
        index_version: 1,
        ..row_id_domain_index.clone()
    };
    let fri = IndexMetadata {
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
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let schema = lance_core::datatypes::Schema::try_from(&Schema::new(vec![Field::new(
        "vec",
        DataType::Int32,
        false,
    )]))
    .unwrap();

    for (label, index, row_id_meta, manifest_srid, expect_conflict) in [
        (
            "row_id_meta_only",
            &row_id_domain_index,
            Some(RowIdMeta::Inline(InlineRowIds::from(vec![7]))),
            false,
            true,
        ),
        ("manifest_flag_only", &row_id_domain_index, None, true, true),
        (
            "row_addr_under_manifest_flag",
            &row_addr_domain_index,
            None,
            true,
            false,
        ),
        (
            "no_stable_row_ids",
            &row_id_domain_index,
            None,
            false,
            false,
        ),
    ] {
        let mut old_fragment = Fragment::new(1);
        old_fragment.row_id_meta = row_id_meta;
        let untagged_reuse = manifest_srid.then(|| {
            let mut manifest = lance_table::format::Manifest::new(
                schema.clone(),
                Arc::new(vec![]),
                Default::default(),
                HashMap::new(),
            );
            manifest.reader_feature_flags |= lance_table::feature_flags::FLAG_STABLE_ROW_IDS;
            Box::new(UntaggedReuse {
                groups: HashSet::from([Arc::from([1u64])]),
                sources: HashMap::from([(2, Arc::from([1u64]))]),
                outputs: HashMap::from([(1, vec![2])]),
                manifest: Arc::new(manifest),
            })
        });
        let rewrite = Transaction::new(
            1,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: vec![old_fragment],
                    new_fragments: vec![Fragment::new(2)],
                }],
                rewritten_indices: vec![],
                frag_reuse_index: untagged_reuse.is_none().then(|| fri.clone()),
            },
            None,
        );
        let mut rebase = TransactionRebase {
            row_history: None,
            transaction: Transaction::new(
                1,
                Operation::CreateIndex {
                    new_indices: vec![index.clone()],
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
            untagged_reuse,
            current_live: None,
            current_schema: None,
            read_fragments: None,
            read_schema: None,
            reuse: Default::default(),
            staged_replay: false,
            superseded_deletions: Vec::new(),
            delete_row_overlap_requires_retry: false,
            coverage_repair: Default::default(),
        };
        let result = rebase.check_txn(&rewrite, 2);
        if expect_conflict {
            assert!(
                matches!(result, Err(Error::RetryableCommitConflict { .. })),
                "{label}: expected RetryableCommitConflict, got {result:?}"
            );
        } else {
            assert!(result.is_ok(), "{label}: expected Ok, got {result:?}");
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

/// A named operation is compared with an action set by footprint, in
/// either order, so it conflicts only where it touches what the set does.
#[rstest::rstest]
#[case::append(
    Operation::Append {
        fragments: vec![{
            let mut fragment = Fragment::new(0);
            fragment.physical_rows = Some(5);
            fragment
        }],
    },
    false
)]
#[case::delete_elsewhere(
    Operation::Delete {
        updated_fragments: vec![],
        deleted_fragment_ids: vec![7],
        predicate: "a > 5".into(),
    },
    false
)]
#[case::update_config(
    Operation::UpdateConfig {
        config_updates: None,
        table_metadata_updates: None,
        schema_metadata_updates: None,
        field_metadata_updates: HashMap::new(),
    },
    false
)]
// The two operations whose checkers answer Ok without inspecting the other
// side: UpdateBases matched with a wildcard, and Clone has no checker at
// all. Both have to reach the comparison from either side.
#[case::update_bases(
    Operation::UpdateBases {
        new_bases: vec![lance_table::format::BasePath {
            id: 1,
            path: "s3://bucket/base".to_string(),
            name: Some("base".to_string()),
            is_dataset_root: false,
        }],
    },
    false
)]
#[case::clone(
    Operation::Clone {
        is_shallow: true,
        ref_name: None,
        ref_version: 1,
        ref_path: "memory://source".to_string(),
        branch_name: None,
    },
    false
)]
#[case::update(
    Operation::Update {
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
    },
    false
)]
#[case::create_index(
    Operation::CreateIndex {
        new_indices: vec![],
        removed_indices: vec![],
    },
    false
)]
#[case::rewrite(
    Operation::Rewrite {
        groups: vec![],
        rewritten_indices: vec![],
        frag_reuse_index: None,
    },
    false
)]
#[case::data_replacement(Operation::DataReplacement { replacements: vec![], data_change: true }, false)]
#[case::data_overlay(Operation::DataOverlay { groups: vec![] }, false)]
#[case::reserve_fragments(Operation::ReserveFragments { num_fragments: 1 }, false)]
// Opaque: it restates the MemWAL state, which no part describes yet.
#[case::update_mem_wal_state(
    Operation::UpdateMemWalState {
        compacted_sstables: vec![],
        dir_id: String::new(),
    },
    true
)]
#[tokio::test]
async fn test_a_legacy_operation_against_an_action_txn(
    #[case] legacy: Operation,
    #[case] expected: bool,
) {
    let dataset = test_dataset(10, 2).await;
    let legacy = Transaction::new_from_version(1, legacy);
    let action = tombstone_txn(0, 0);

    for (ours, theirs) in [(action.clone(), legacy.clone()), (legacy, action)] {
        assert_retryable_or_ok(&dataset, ours, &theirs, expected).await;
    }
}

/// Operations whose verdict depends on the order. A reset that landed
/// first conflicts with the action set, and one landing second wins over
/// it. A committed merge or projection is judged by what it changed, which
/// here is nothing. A pending merge restates the fragments it read; a
/// pending projection prunes files as they are at commit, so a column
/// rewrite landed first is kept.
#[rstest::rstest]
#[case::overwrite(
    Operation::Overwrite {
        fragments: vec![],
        schema: lance_core::datatypes::Schema::default(),
        config_upsert_values: None,
        initial_bases: None,
    },
    true,
    false
)]
#[case::restore(Operation::Restore { version: 1 }, true, false)]
#[case::merge(
    Operation::Merge {
        fragments: vec![],
        schema: lance_core::datatypes::Schema::default(),
        preserves_nullability: true,
    },
    false,
    true
)]
#[case::project(
    Operation::Project {
        schema: lance_core::datatypes::Schema::default(),
        preserves_nullability: true,
    },
    false,
    false
)]
#[tokio::test]
async fn test_a_legacy_operation_against_an_action_txn_by_order(
    #[case] mut legacy: Operation,
    #[case] action_over_legacy: bool,
    #[case] legacy_over_action: bool,
) {
    let dataset = test_dataset(10, 2).await;
    // `committed_manifest` leaves the schema as it was, so a schema change
    // here keeps every field rather than claim removals it never made.
    if let Operation::Merge { schema, .. } | Operation::Project { schema, .. } = &mut legacy {
        *schema = dataset.schema().clone();
    }
    let legacy = Transaction::new_from_version(1, legacy);
    let action = tombstone_txn(0, 0);

    assert_retryable_or_ok(&dataset, action.clone(), &legacy, action_over_legacy).await;
    assert_retryable_or_ok(&dataset, legacy, &action, legacy_over_action).await;
}

/// The manifest `committed` leaves on `dataset`'s as version 2: the fields a
/// tombstone set names tombstoned, and nothing else changed.
fn committed_manifest(dataset: &Table, committed: &Transaction) -> Manifest {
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
                    .map(|id| if tombstoned.contains(id) { -2 } else { *id })
                    .collect();
            }
        }
        manifest.fragments = Arc::new(fragments);
    }
    manifest
}

/// Check `ours` against `theirs`, committed as version 2. A conflict must be
/// retryable, not incompatible: the loser re-runs against the winner rather
/// than giving up.
async fn assert_retryable_or_ok(
    dataset: &Table,
    ours: Transaction,
    theirs: &Transaction,
    expected: bool,
) {
    let ours_name = ours.operation.to_string();
    let mut rebase = TransactionRebase::try_new(dataset, ours, None)
        .await
        .unwrap();
    let latest = committed_manifest(dataset, theirs);
    let result = rebase.check_txns(&dataset.manifest, &latest, &[(2, theirs)]);
    if expected {
        assert!(
            matches!(result, Err(Error::RetryableCommitConflict { .. })),
            "{ours_name} against {}: expected a retryable conflict, got {result:?}",
            theirs.operation
        );
    } else {
        assert!(
            result.is_ok(),
            "{ours_name} against {}: expected no conflict, got {result:?}",
            theirs.operation
        );
    }
}

/// Pending, a delete installs its post-image of fragment 0 and would put
/// back the tombstoned data. Committed, it is held to what it changed,
/// which here is nothing the tombstone touches.
#[tokio::test]
async fn test_a_legacy_delete_restating_a_tombstoned_fragment() {
    let dataset = test_dataset(10, 2).await;
    let delete = Transaction::new_from_version(
        1,
        Operation::Delete {
            updated_fragments: vec![Fragment::new(0)],
            deleted_fragment_ids: vec![],
            predicate: "a > 5".into(),
        },
    );
    let tombstone = tombstone_txn(0, 0);

    assert_retryable_or_ok(&dataset, tombstone.clone(), &delete, false).await;
    assert_retryable_or_ok(&dataset, delete, &tombstone, true).await;
}

fn create_index_txn(fragments: impl IntoIterator<Item = u32>) -> Transaction {
    Transaction::new_from_version(
        1,
        Operation::CreateIndex {
            new_indices: vec![IndexMetadata {
                uuid: uuid::Uuid::new_v4(),
                name: "by_i".to_string(),
                fields: vec![0],
                covering_fields: vec![],
                dataset_version: 1,
                fragment_bitmap: Some(fragments.into_iter().collect()),
                index_details: None,
                index_version: 0,
                created_at: None,
                base_id: None,
                files: None,
                clustering_id: None,
                metadata: HashMap::new(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
            }],
            removed_indices: vec![],
        },
    )
}

/// A legacy index build landing over an action set that rewrote an indexed
/// column gives up the rewritten fragment, as it does over a legacy
/// `Update` in `test_create_index_rebase_prunes_updated_field_coverage`.
#[rstest::rstest]
#[case::indexed_field_rewritten(0, vec![1])]
#[case::other_field_rewritten(1, vec![0, 1])]
#[tokio::test]
async fn test_a_legacy_index_build_prunes_a_column_an_action_set_rewrote(
    #[case] field: i32,
    #[case] expected_fragment_ids: Vec<u32>,
) {
    let dataset = test_dataset(10, 2).await;
    let rewrite = tombstone_txn(0, field);
    let latest = committed_manifest(&dataset, &rewrite);
    let fragment_bitmap =
        repaired_coverage(&dataset, create_index_txn([0, 1]), &rewrite, latest).await;
    assert_eq!(
        fragment_bitmap,
        RoaringBitmap::from_iter(expected_fragment_ids)
    );
}

/// An action set moving a covered fragment's rows records no fragment
/// reuse index, so nothing translates the build's coverage of it. Unlike
/// over an eager legacy compaction, the build still lands: it keeps naming
/// the removed fragment, which a reader drops, and the moved rows are
/// scanned.
#[tokio::test]
async fn test_a_legacy_index_build_lands_over_an_action_compaction() {
    let dataset = test_dataset(10, 2).await;
    let compaction = action_txn(vec![
        TxnAction::RemoveFragment(RemoveFragment::new_unchecked(
            ActionRef::Committed(0),
            false,
        )),
        TxnAction::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
            id: ActionRef::Local(0),
            physical_rows: 5,
            row_id_meta: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: false,
        })),
    ]);
    let mut latest = committed_manifest(&dataset, &compaction);
    latest.fragments = Arc::new(latest.fragments[1..].to_vec());
    let fragment_bitmap =
        repaired_coverage(&dataset, create_index_txn([0]), &compaction, latest).await;
    assert_eq!(fragment_bitmap, RoaringBitmap::from_iter([0]));
}

/// Coverage of only the fragments the set adds has nothing committed to
/// withdraw, and an empty window has nothing to withdraw it for, so neither
/// records the traced history.
#[rstest::rstest]
#[case::new_fragments_only(ActionRef::Local(0), 1, false)]
#[case::a_committed_fragment(ActionRef::Committed(0), 1, true)]
#[case::an_empty_window(ActionRef::Committed(0), 0, false)]
#[tokio::test]
async fn test_history_is_recorded_only_for_committed_coverage(
    #[case] covered: ActionRef,
    #[case] commits: usize,
    #[case] recorded: bool,
) {
    let dataset = test_dataset(10, 2).await;
    let append_and_index = action_txn(vec![
        TxnAction::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
            id: ActionRef::Local(0),
            physical_rows: 5,
            row_id_meta: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: true,
        })),
        TxnAction::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                uuid: uuid::Uuid::new_v4(),
                name: "idx".into(),
                fields: vec![FieldRef::Committed(0)],
                covering_fields: vec![],
                index_details: None,
                index_version: 1,
                minor_version: 0,
                covered_fragments: Some(vec![covered]),
                files: vec![],
                base: None,
                created_at: None,
                dataset_version: None,
                clustering_id: None,
                metadata: Default::default(),
                data_change: false,
            })
            .unwrap(),
        ),
    ]);
    let theirs = tombstone_txn(1, 1);
    let committed = [(2, &theirs)];
    let mut rebase = TransactionRebase::try_new(&dataset, append_and_index, None)
        .await
        .unwrap();
    rebase.record_traced_history(
        Some(Tracer::new(dataset.manifest.clone())),
        &committed[..commits],
    );
    assert_eq!(rebase.coverage_repair.history.is_some(), recorded);
}

/// The coverage of `create_index`'s one index once it is checked against
/// `theirs`, committed as version 2 leaving `latest`, and repaired.
async fn repaired_coverage(
    dataset: &Table,
    create_index: Transaction,
    theirs: &Transaction,
    latest: Manifest,
) -> RoaringBitmap {
    let latest = Arc::new(latest);
    let mut rebase = TransactionRebase::try_new(dataset, create_index, None)
        .await
        .unwrap();
    rebase.record_history(
        CommittedHistory::of(vec![dataset.manifest.clone(), latest.clone()]).unwrap(),
    );
    rebase
        .check_txns(&dataset.manifest, &latest, &[(2, theirs)])
        .unwrap();
    rebase.repair_index_coverage();
    let Operation::CreateIndex { new_indices, .. } = &rebase.transaction.operation else {
        panic!("expected CreateIndex operation");
    };
    new_indices[0].fragment_bitmap.clone().unwrap()
}

/// A retry repairs the coverage an index build adds as one attempt catching
/// up on every commit would: what an earlier attempt's window committed is
/// still seen. Here an overlay lands on a covered fragment in the first
/// attempt's window, and the fragment is removed in the retry's.
#[tokio::test]
async fn test_a_retry_repairs_coverage_as_one_attempt_would() {
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use lance_table::transaction::action::AddOverlays;

    let dataset = test_dataset(10, 2).await;
    let overlay = DataOverlayFile {
        data_file: DataFile::new_legacy_from_fields("o.lance", vec![0], None),
        coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
        committed_version: 2,
    };
    let overlaid = action_txn(vec![TxnAction::AddOverlays(AddOverlays::new_unchecked(
        ActionRef::Committed(0),
        vec![overlay.clone()],
    ))]);
    let removed = action_txn(vec![TxnAction::RemoveFragment(
        RemoveFragment::new_unchecked(ActionRef::Committed(0), true),
    )]);
    let read = dataset.manifest.clone();
    let mut with_overlay = read.as_ref().clone();
    with_overlay.version = 2;
    Arc::make_mut(&mut with_overlay.fragments)[0]
        .overlays
        .push(overlay);
    let with_overlay = Arc::new(with_overlay);
    let mut latest = with_overlay.as_ref().clone();
    latest.version = 3;
    latest.fragments = Arc::new(latest.fragments[1..].to_vec());
    let latest = Arc::new(latest);
    let coverage = |rebase: &TransactionRebase| {
        let Operation::CreateIndex { new_indices, .. } = &rebase.transaction.operation else {
            panic!("expected CreateIndex operation");
        };
        new_indices[0].fragment_bitmap.clone().unwrap()
    };

    let mut one_attempt = TransactionRebase::try_new(&dataset, create_index_txn([0, 1]), None)
        .await
        .unwrap();
    one_attempt.record_history(
        CommittedHistory::of(vec![read.clone(), with_overlay.clone(), latest.clone()]).unwrap(),
    );
    one_attempt
        .check_txns(&read, &latest, &[(2, &overlaid), (3, &removed)])
        .unwrap();
    one_attempt.repair_index_coverage();

    let mut first = TransactionRebase::try_new(&dataset, create_index_txn([0, 1]), None)
        .await
        .unwrap();
    first.record_history(CommittedHistory::of(vec![read.clone(), with_overlay.clone()]).unwrap());
    first
        .check_txns(&read, &with_overlay, &[(2, &overlaid)])
        .unwrap();
    first.repair_index_coverage();
    let mut retry = TransactionRebase::try_new(&dataset, first.transaction.clone(), None)
        .await
        .unwrap();
    retry.record_history(CommittedHistory::of(vec![with_overlay.clone(), latest.clone()]).unwrap());
    retry
        .check_txns(&with_overlay, &latest, &[(3, &removed)])
        .unwrap();
    retry.repair_index_coverage();

    assert_eq!(coverage(&one_attempt), RoaringBitmap::from_iter([1u32]));
    assert_eq!(coverage(&retry), coverage(&one_attempt));
}

/// A cleaned-up version hides its transaction from `check_create_index_txn`,
/// so an index commit compares the segments of the indices it touches at its
/// read version and at the latest one. Each list is `(index name, segment)`.
#[rstest::rstest]
#[case::create(&[], &[], &[("a", 9)], &[], false)]
#[case::create_after_same_name_create(&[], &[("a", 2)], &[("a", 9)], &[], true)]
#[case::append_segment(&[("a", 1)], &[("a", 1)], &[("a", 9)], &[], false)]
// A remap and a replacement look the same: one segment gone, another added.
#[case::append_segment_after_remap(&[("a", 1)], &[("a", 2)], &[("a", 9)], &[], true)]
#[case::append_segment_after_drop(&[("a", 1)], &[], &[("a", 9)], &[], true)]
#[case::replace_after_replace(&[("a", 1)], &[("a", 2)], &[("a", 9)], &[("a", 1)], true)]
#[case::replace_after_drop(&[("a", 1)], &[], &[("a", 9)], &[("a", 1)], true)]
// Stricter than the same pair seen as transactions; see
// `test_index_replacement_compatible_with_removing_disjoint_segment`.
#[case::replace_after_disjoint_removal(
    &[("a", 1), ("a", 2)],
    &[("a", 1)],
    &[("a", 9)],
    &[("a", 1)],
    true
)]
#[case::replace_after_other_index_changed(
    &[("a", 1), ("b", 1)],
    &[("a", 1), ("b", 2)],
    &[("a", 9)],
    &[("a", 1)],
    false
)]
#[case::drop(&[("a", 1)], &[("a", 1)], &[], &[("a", 1)], false)]
#[case::drop_after_drop(&[("a", 1)], &[], &[], &[("a", 1)], false)]
#[case::drop_after_remap(&[("a", 1)], &[("a", 2)], &[], &[("a", 1)], true)]
#[case::drop_after_append_segment(&[("a", 1)], &[("a", 1), ("a", 2)], &[], &[("a", 1)], true)]
// A drop names every segment of its index.
#[case::drop_all_segments(
    &[("a", 1), ("a", 2), ("b", 1)],
    &[("a", 1), ("a", 2), ("b", 2)],
    &[],
    &[("a", 1), ("a", 2)],
    false
)]
#[case::drop_all_segments_after_one_replaced(
    &[("a", 1), ("a", 2)],
    &[("a", 1), ("a", 3)],
    &[],
    &[("a", 1), ("a", 2)],
    true
)]
// Every change to the MemWAL index replaces its one segment.
#[case::mem_wal_rewrite(
    &[(MEM_WAL_INDEX_NAME, 1)],
    &[(MEM_WAL_INDEX_NAME, 1)],
    &[(MEM_WAL_INDEX_NAME, 9)],
    &[(MEM_WAL_INDEX_NAME, 1)],
    false
)]
#[case::mem_wal_rewrite_after_progress(
    &[(MEM_WAL_INDEX_NAME, 1)],
    &[(MEM_WAL_INDEX_NAME, 2)],
    &[(MEM_WAL_INDEX_NAME, 9)],
    &[(MEM_WAL_INDEX_NAME, 1)],
    true
)]
// The finish checks the fragment reuse index against the latest manifest.
#[case::frag_reuse(&[], &[(FRAG_REUSE_INDEX_NAME, 2)], &[(FRAG_REUSE_INDEX_NAME, 9)], &[], false)]
fn test_index_segments_changed_in_cleaned_up_history(
    #[case] read: &[(&str, u128)],
    #[case] latest: &[(&str, u128)],
    #[case] created: &[(&str, u128)],
    #[case] removed: &[(&str, u128)],
    #[case] expected: bool,
) {
    let Operation::CreateIndex {
        new_indices: template,
        ..
    } = create_index_txn([0]).operation
    else {
        unreachable!()
    };
    let segments = |list: &[(&str, u128)]| {
        list.iter()
            .map(|(name, segment)| IndexMetadata {
                uuid: Uuid::from_u128(*segment),
                name: (*name).to_string(),
                ..template[0].clone()
            })
            .collect::<Vec<_>>()
    };
    let operation = Operation::CreateIndex {
        new_indices: segments(created),
        removed_indices: segments(removed),
    };

    assert_eq!(
        super::super::init::index_segments_changed(&operation, &segments(read), &segments(latest)),
        expected
    );
}

/// A cleaned-up version can also hide a change to a column a new index is
/// built on, which would leave the index attached to a field that is gone or
/// holds another type. `create_index_txn` indexes field 0, `a: Int32`.
#[rstest::rstest]
#[case::renamed(&[(0, "renamed", DataType::Int32), (1, "b", DataType::Int32)], false)]
#[case::other_field_dropped(&[(0, "a", DataType::Int32)], false)]
#[case::dropped(&[(1, "b", DataType::Int32)], true)]
#[case::retyped(&[(0, "a", DataType::Int64), (1, "b", DataType::Int32)], true)]
#[tokio::test]
async fn test_create_index_over_missing_versions_checks_indexed_fields(
    #[case] latest_fields: &[(i32, &str, DataType)],
    #[case] expected_conflict: bool,
) {
    let dataset = test_dataset(4, 2).await;
    let version = dataset.manifest.version;
    let mut latest_schema = dataset.schema().clone();
    latest_schema.fields = latest_fields
        .iter()
        .map(|(id, name, data_type)| {
            let mut field =
                lance_core::datatypes::Field::new_arrow(name, data_type.clone(), true).unwrap();
            field.id = *id;
            field
        })
        .collect();

    let mut rebase = TransactionRebase::try_new(&dataset, create_index_txn([0, 1]), None)
        .await
        .unwrap();
    let result = rebase.check_missing_versions(
        &[version + 1],
        version + 2,
        dataset.schema(),
        &latest_schema,
    );

    if expected_conflict {
        let error = result.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("schema changes"), "{error}");
    } else {
        result.unwrap();
    }
}

/// A MemWAL index commit conflicts with every `Merge` it can see, so one that
/// crosses a gap is refused when the schema is no longer the one it read. An
/// index on `a` would still commit after `b` is dropped.
#[rstest::rstest]
#[case::schema_unchanged(false)]
#[case::other_field_dropped(true)]
#[tokio::test]
async fn test_mem_wal_index_over_missing_versions_checks_the_schema(#[case] drop_b: bool) {
    let dataset = test_dataset(4, 2).await;
    let version = dataset.manifest.version;
    let mut latest_schema = dataset.schema().clone();
    if drop_b {
        latest_schema.fields.truncate(1);
    }
    let mut transaction = create_index_txn([0, 1]);
    let Operation::CreateIndex { new_indices, .. } = &mut transaction.operation else {
        unreachable!()
    };
    new_indices[0].name = MEM_WAL_INDEX_NAME.to_string();

    let mut rebase = TransactionRebase::try_new(&dataset, transaction, None)
        .await
        .unwrap();
    let result = rebase.check_missing_versions(
        &[version + 1],
        version + 2,
        dataset.schema(),
        &latest_schema,
    );

    if drop_b {
        let error = result.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("schema changes"), "{error}");
    } else {
        result.unwrap();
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

fn named_table_metadata_txn(read_version: u64, key: &str) -> Transaction {
    Transaction::new_from_version(
        read_version,
        Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: Some(table_metadata_update(key)),
            schema_metadata_updates: None,
            field_metadata_updates: HashMap::new(),
        },
    )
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

/// A transaction catching up, action set or named, is checked against every
/// commit since it read, named or not, conflicting only if one touched its key.
#[rstest::rstest]
#[case::one_touches_its_key(|version| action_table_metadata_txn(version, "a"), true)]
#[case::a_named_one_touches_its_key(|version| named_table_metadata_txn(version, "a"), true)]
#[case::all_touch_other_keys(|version| action_table_metadata_txn(version, "d"), false)]
#[case::named_ones_touch_other_keys(|version| named_table_metadata_txn(version, "d"), false)]
#[tokio::test]
async fn test_a_catch_up_is_checked_against_every_commit(
    #[case] third: fn(u64) -> Transaction,
    #[case] conflicts: bool,
    #[values(action_table_metadata_txn, named_table_metadata_txn)] ours: fn(
        u64,
        &str,
    ) -> Transaction,
) {
    let read = test_dataset(10, 2).await;
    commit_each(
        &read,
        vec![
            |version| named_table_metadata_txn(version, "b"),
            |version| action_table_metadata_txn(version, "c"),
            third,
        ],
    )
    .await;
    let (latest, transactions) = crate::commit::transactions::load_and_sort_new_transactions(
        &read,
        crate::commit::TransactionReadSource::SessionCache,
    )
    .await
    .unwrap();
    let mut rebase = TransactionRebase::try_new(&read, ours(read.manifest.version, "a"), None)
        .await
        .unwrap();

    let committed: Vec<(u64, &Transaction)> = transactions
        .iter()
        .map(|(version, transaction)| (*version, transaction.as_ref()))
        .collect();
    let result = rebase.check_txns(&read.manifest, &latest.manifest, &committed);
    if conflicts {
        assert!(
            matches!(result, Err(Error::RetryableCommitConflict { .. })),
            "expected a retryable conflict on the shared key, got {result:?}",
        );
    } else {
        result.unwrap();
    }
}

/// A named operation in the window whose footprint cannot be stated makes
/// an action set catching up across it retry; the error names that
/// operation, not the last commit.
#[tokio::test]
async fn test_an_action_catch_up_names_the_operation_it_cannot_check() {
    let read = test_dataset(10, 2).await;
    let named = Transaction::new_from_version(
        read.manifest.version,
        Operation::UpdateMemWalState {
            compacted_sstables: vec![],
            dir_id: String::new(),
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
    let result = rebase.check_txns(
        &read.manifest,
        &read.manifest,
        &[(named_version, &named), (named_version + 1, &actions)],
    );
    match result {
        Err(Error::RetryableCommitConflict {
            version, source, ..
        }) => {
            assert_eq!(version, named_version);
            assert!(source.to_string().contains("UpdateMemWalState"), "{source}");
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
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

#[rstest::rstest]
#[case::drop_remapped_eager(true, false, false, true, false, true)]
#[case::drop_remapped_deferred(true, true, false, true, false, true)]
#[case::drop_kept_eager(true, false, false, true, true, true)]
#[case::drop_unrelated_eager(true, false, false, false, false, false)]
#[case::drop_deferred_without_remap(true, true, false, false, false, false)]
#[case::replace_disjoint_remapped_eager(true, false, true, true, false, true)]
#[case::replace_disjoint_remapped_deferred(true, true, true, true, false, true)]
#[case::rewrite_after_drop_eager(false, false, false, true, false, false)]
#[case::rewrite_after_drop_deferred(false, true, false, true, false, false)]
fn test_create_index_removal_vs_rewrite(
    #[case] is_rewrite_committed: bool,
    #[case] is_deferred: bool,
    #[case] is_disjoint_replacement: bool,
    #[case] is_same_uuid: bool,
    #[case] is_kept_uuid: bool,
    #[case] expect_conflict: bool,
) {
    let target_uuid = Uuid::new_v4();
    let rewritten_old_id = if is_same_uuid {
        target_uuid
    } else {
        Uuid::new_v4()
    };
    let rewritten_new_id = if is_kept_uuid {
        rewritten_old_id
    } else {
        Uuid::new_v4()
    };
    let make_index = |uuid, fragment_id| IndexMetadata {
        uuid,
        name: "id_idx".to_string(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: Some(RoaringBitmap::from_iter([fragment_id])),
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
    let frag_reuse_index = is_deferred.then(|| IndexMetadata {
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
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    });
    let rewritten_indices = if is_same_uuid || (!is_deferred && is_rewrite_committed) {
        vec![RewrittenIndex {
            old_id: rewritten_old_id,
            new_id: rewritten_new_id,
            new_index_details: prost_types::Any::default(),
            new_index_version: 0,
            new_index_files: None,
            new_minor_version: None,
        }]
    } else {
        vec![]
    };
    let create_index_op = Operation::CreateIndex {
        new_indices: if is_disjoint_replacement {
            vec![make_index(Uuid::new_v4(), 9)]
        } else {
            vec![]
        },
        removed_indices: vec![make_index(target_uuid, 0)],
    };
    let rewrite_op = Operation::Rewrite {
        groups: vec![RewriteGroup {
            old_fragments: vec![Fragment::new(0), Fragment::new(1)],
            new_fragments: vec![Fragment::new(2)],
        }],
        rewritten_indices,
        frag_reuse_index,
    };
    let (current_op, committed_op) = if is_rewrite_committed {
        (create_index_op, rewrite_op)
    } else {
        (rewrite_op, create_index_op)
    };
    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: Transaction::new(1, current_op, None),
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
        superseded_deletions: Vec::new(),
        delete_row_overlap_requires_retry: false,
        coverage_repair: Default::default(),
    };

    let result = rebase.check_txn(&Transaction::new(1, committed_op, None), 2);
    if expect_conflict {
        assert!(
            matches!(result, Err(Error::RetryableCommitConflict { .. })),
            "expected retryable conflict, got {result:?}"
        );
        let message = result.unwrap_err().to_string();
        assert!(
            message.contains("preempted by concurrent transaction")
                && message.contains("version 2"),
            "unexpected conflict message: {message}"
        );
    } else {
        assert!(
            result.is_ok(),
            "expected compatible transactions, got {result:?}"
        );
    }
}

/// A widened segment has seen what it was built from, not what the widening
/// writer read: an overlay committed between the two is masked by the read
/// path only until a compaction folds it in, so the widening gives up the
/// fragment that compaction removed.
#[rstest::rstest]
#[case::overlay_after_the_build(2, false)]
#[case::overlay_seen_by_the_build(1, true)]
#[tokio::test]
async fn test_a_widening_withdraws_an_overlay_newer_than_its_segment(
    #[case] overlay_version: u64,
    #[case] kept: bool,
) {
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use lance_table::transaction::action::{AdjustIndexCoverage, AdjustIndexCoverageParts};

    let dataset = test_dataset(10, 2).await;
    // Built over the version it commits on, so at version 1.
    let uuid = uuid::Uuid::new_v4();
    let dataset = CommitBuilder::new(Arc::new(dataset.clone()))
        .with_experimental_composite_operations(true)
        .execute(action_txn(vec![TxnAction::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                uuid,
                name: "by_i".into(),
                fields: vec![FieldRef::Committed(0)],
                covering_fields: vec![],
                index_details: None,
                index_version: 1,
                minor_version: 0,
                covered_fragments: Some(vec![ActionRef::Committed(0)]),
                files: vec![],
                base: None,
                created_at: None,
                dataset_version: None,
                clustering_id: None,
                metadata: Default::default(),
                data_change: false,
            })
            .unwrap(),
        )]))
        .await
        .unwrap();

    let mut read = dataset.manifest.as_ref().clone();
    read.version = 5;
    Arc::make_mut(&mut read.fragments)[1]
        .overlays
        .push(DataOverlayFile {
            data_file: DataFile::new_legacy_from_fields("o.lance", vec![0], None),
            coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
            committed_version: overlay_version,
        });
    let read = Arc::new(read);
    let mut latest = read.as_ref().clone();
    latest.version = 6;
    latest.fragments = Arc::new(latest.fragments[..1].to_vec());
    let latest = Arc::new(latest);
    let compaction = action_txn(vec![
        TxnAction::RemoveFragment(RemoveFragment::new_unchecked(
            ActionRef::Committed(1),
            false,
        )),
        TxnAction::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
            id: ActionRef::Local(0),
            physical_rows: 5,
            row_id_meta: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: false,
        })),
    ]);
    let widening = Transaction::new_from_version(
        5,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "widen",
            vec![TxnAction::AdjustIndexCoverage(
                AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
                    uuid,
                    name: "by_i".into(),
                    add_fragments: vec![ActionRef::Committed(1)],
                    // An addition must come with a removal to be built.
                    remove_fragments: vec![0],
                    fields: vec![FieldRef::Committed(0)],
                    covering_fields: vec![],
                })
                .unwrap(),
            )],
        )])),
    );

    let mut rebase = TransactionRebase::try_new(&dataset, widening, None)
        .await
        .unwrap();
    rebase.load_current_lineage(&dataset).await.unwrap();
    rebase.record_history(CommittedHistory::of(vec![read.clone(), latest.clone()]).unwrap());
    rebase
        .check_txns(&read, &latest, &[(6, &compaction)])
        .unwrap();
    rebase.repair_index_coverage();

    let Operation::CompositeOperation(set) = &rebase.transaction.operation else {
        panic!("expected an action set");
    };
    let added: Vec<ActionRef> = set
        .iter_actions()
        .filter_map(|action| match action {
            TxnAction::AdjustIndexCoverage(adjust) => Some(adjust.parts().add_fragments.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    let expected = if kept {
        vec![ActionRef::Committed(1)]
    } else {
        vec![]
    };
    assert_eq!(added, expected);
}

/// NGram detection matches how the legacy index check reads index details:
/// case-insensitive, and through a JSON index to its target.
#[rstest::rstest]
#[case::ngram("type.googleapis.com/lance.index.pb.NGramIndexDetails", None, true)]
#[case::lowercase("type.googleapis.com/lance.index.pb.ngramindexdetails", None, true)]
#[case::json_over_ngram(
    "type.googleapis.com/lance.index.pb.JsonIndexDetails",
    Some("type.googleapis.com/lance.index.pb.NGramIndexDetails"),
    true
)]
#[case::btree("type.googleapis.com/lance.index.pb.BTreeIndexDetails", None, false)]
#[case::json_over_btree(
    "type.googleapis.com/lance.index.pb.JsonIndexDetails",
    Some("type.googleapis.com/lance.index.pb.BTreeIndexDetails"),
    false
)]
fn test_is_ngram(#[case] type_url: &str, #[case] target_url: Option<&str>, #[case] expected: bool) {
    let mut value = Vec::new();
    if let Some(target_url) = target_url {
        let target_details = prost_types::Any {
            type_url: target_url.to_string(),
            value: Vec::new(),
        };
        // JsonIndexDetails.target_details is protobuf field 2.
        prost::encoding::message::encode(2, &target_details, &mut value);
    }
    let details = Arc::new(prost_types::Any {
        type_url: type_url.to_string(),
        value,
    });
    assert_eq!(
        crate::commit::conflict_resolver::check::is_ngram(Some(&details)),
        expected
    );
}

/// New coverage retries over a compaction that recorded no move, whether it
/// compacted the covered fragment or a fragment a recorded move put its rows
/// in; the repair can follow only recorded moves. A fragment a later recorded
/// move retired is not taken for one compacted with no record.
#[rstest::rstest]
#[case::unrecorded_move(&[], 0, true)]
#[case::unrecorded_move_after_a_recorded_one(&[(0, 7)], 7, true)]
#[case::unrelated_compaction(&[(0, 7)], 1, false)]
#[case::second_recorded_move(&[(0, 5), (5, 7)], 5, false)]
#[case::unrecorded_move_after_two_recorded_ones(&[(0, 5), (5, 7)], 7, true)]
#[tokio::test]
async fn test_new_coverage_retries_over_an_unrecorded_move(
    #[case] recorded_moves: &[(u32, u32)],
    #[case] compacted: u64,
    #[case] expected: bool,
) {
    let dataset = test_dataset(10, 2).await;
    let ours = action_txn(vec![TxnAction::AddIndexSegment(
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            uuid: uuid::Uuid::new_v4(),
            name: "by_i".into(),
            fields: vec![FieldRef::Committed(0)],
            covering_fields: vec![],
            index_details: None,
            index_version: 1,
            minor_version: 0,
            covered_fragments: Some(vec![ActionRef::Committed(0)]),
            files: vec![],
            base: None,
            created_at: None,
            dataset_version: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: false,
        })
        .unwrap(),
    )]);
    let mut rebase = TransactionRebase::try_new(&dataset, ours, None)
        .await
        .unwrap();
    if !recorded_moves.is_empty() {
        rebase.untagged_reuse = Some(Box::new(UntaggedReuse {
            groups: recorded_moves
                .iter()
                .map(|(source, _)| Arc::from([u64::from(*source)]))
                .collect(),
            sources: recorded_moves
                .iter()
                .map(|(source, destination)| (*destination, Arc::from([u64::from(*source)])))
                .collect(),
            outputs: recorded_moves
                .iter()
                .map(|(source, destination)| (*source, vec![*destination]))
                .collect(),
            manifest: dataset.manifest.clone(),
        }));
    }
    let compaction = Transaction::new_from_version(
        1,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![Fragment::new(compacted)],
                new_fragments: vec![Fragment::new(9)],
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
    );
    let mut latest = dataset.manifest.as_ref().clone();
    latest.version = 2;

    let result = rebase.check_txns(&dataset.manifest, &latest, &[(2, &compaction)]);
    assert_eq!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        expected,
        "{result:?}"
    );
}
