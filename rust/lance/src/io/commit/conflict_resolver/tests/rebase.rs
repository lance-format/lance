// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[tokio::test]
async fn tagged_fri_rebase_returns_error_instead_of_panicking() {
    let dataset = test_dataset(4, 2).await;
    let tagged = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: FRAG_REUSE_INDEX_NAME.into(),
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
    let operation = Operation::Rewrite {
        groups: vec![],
        rewritten_indices: vec![],
        frag_reuse_index: Some(tagged),
    };
    let transaction = Transaction::new_from_version(dataset.manifest.version, operation);
    // A rewrite's tagged entry is read for what it adds relative to the
    // read version before anything is rebased: an entry without readable
    // details is an error at that point, never a panic.
    let Err(error) = TransactionRebase::try_new(&dataset, transaction, None).await else {
        panic!("a tagged entry without details is refused");
    };
    assert!(matches!(error, Error::Index { .. }), "{error}");
    assert!(error.to_string().contains("details"), "{error}");
}

#[rstest::rstest]
#[case::config(false)]
#[case::table_metadata(true)]
#[tokio::test]
async fn test_schema_change_preserves_unrelated_update_config_compatibility(
    #[case] update_table_metadata: bool,
    #[values("merge", "drop", "rename")] schema_change: &str,
    #[values(true, false)] schema_change_commits_first: bool,
) {
    let dataset = Arc::new(test_dataset(4, 2).await);
    let read_version = dataset.manifest.version;

    let mut schema = dataset.schema().clone();
    schema
        .metadata
        .insert("schema.key".to_string(), "preserved".to_string());
    let field_id = schema.fields[0].id;
    schema.fields[0]
        .metadata
        .insert("field.key".to_string(), "preserved".to_string());
    let operation = match schema_change {
        "merge" => Operation::Merge {
            fragments: dataset.manifest.fragments.as_ref().clone(),
            schema,
            preserves_nullability: true,
        },
        "drop" | "rename" => {
            if schema_change == "drop" {
                schema.fields.truncate(1);
            } else {
                schema.fields[1].name = "renamed_b".to_string();
            }
            Operation::Project {
                schema,
                preserves_nullability: true,
            }
        }
        _ => unreachable!(),
    };
    let schema_transaction = Transaction::new_from_version(read_version, operation);

    let replacement = UpdateMap {
        update_entries: vec![("key", Some("value")).into()],
        replace: true,
    };
    let update_config = Transaction::new_from_version(
        read_version,
        Operation::UpdateConfig {
            config_updates: (!update_table_metadata).then_some(replacement.clone()),
            table_metadata_updates: update_table_metadata.then_some(replacement),
            schema_metadata_updates: None,
            field_metadata_updates: HashMap::new(),
        },
    );

    let (first, stale) = if schema_change_commits_first {
        (schema_transaction, update_config)
    } else {
        (update_config, schema_transaction)
    };
    CommitBuilder::new(dataset.clone())
        .execute(first)
        .await
        .unwrap();
    let latest_dataset = CommitBuilder::new(dataset).execute(stale).await.unwrap();

    assert_eq!(
        latest_dataset
            .schema()
            .metadata
            .get("schema.key")
            .map(String::as_str),
        Some("preserved")
    );
    assert_eq!(
        latest_dataset
            .schema()
            .field_by_id(field_id)
            .unwrap()
            .metadata
            .get("field.key")
            .map(String::as_str),
        Some("preserved")
    );
    let updated_map = if update_table_metadata {
        &latest_dataset.manifest.table_metadata
    } else {
        &latest_dataset.manifest.config
    };
    assert_eq!(updated_map.get("key").map(String::as_str), Some("value"));
}

#[rstest::rstest]
#[case::schema_metadata(true)]
#[case::field_metadata(false)]
#[tokio::test]
async fn test_concurrent_schema_change_and_metadata_update_conflict(
    #[case] replace_schema_metadata: bool,
    #[values("merge", "drop", "rename")] schema_change: &str,
    #[values(true, false)] replace: bool,
    #[values(true, false)] schema_change_commits_first: bool,
) {
    let dataset = Arc::new(test_dataset(4, 2).await);
    let read_version = dataset.manifest.version;

    let mut schema = dataset.schema().clone();
    schema
        .metadata
        .insert("schema.key".to_string(), "coordinated".to_string());
    let field_id = schema.fields[0].id;
    schema.fields[0]
        .metadata
        .insert("field.key".to_string(), "coordinated".to_string());
    let operation = match schema_change {
        "merge" => Operation::Merge {
            fragments: dataset.manifest.fragments.as_ref().clone(),
            schema,
            preserves_nullability: true,
        },
        "drop" | "rename" => {
            if schema_change == "drop" {
                schema.fields.truncate(1);
            } else {
                schema.fields[1].name = "renamed_b".to_string();
            }
            Operation::Project {
                schema,
                preserves_nullability: true,
            }
        }
        _ => unreachable!(),
    };
    let schema_transaction = Transaction::new_from_version(read_version, operation);

    let metadata_update = UpdateMap {
        update_entries: vec![("replacement", Some("coordinated")).into()],
        replace,
    };
    let update_config = Transaction::new_from_version(
        read_version,
        Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: None,
            schema_metadata_updates: replace_schema_metadata.then_some(metadata_update.clone()),
            field_metadata_updates: if replace_schema_metadata {
                HashMap::new()
            } else {
                HashMap::from_iter([(field_id, metadata_update)])
            },
        },
    );

    let (first, stale) = if schema_change_commits_first {
        (schema_transaction, update_config)
    } else {
        (update_config, schema_transaction)
    };
    CommitBuilder::new(dataset.clone())
        .execute(first)
        .await
        .unwrap();
    let error = CommitBuilder::new(dataset)
        .execute(stale)
        .await
        .unwrap_err();

    assert!(matches!(error, Error::RetryableCommitConflict { .. }));
    assert!(error.to_string().contains("Please retry"), "{error}");
}

#[tokio::test]
async fn test_non_overlapping_rebase_delete_update() {
    let dataset = test_dataset(5, 5).await;
    let operation = Operation::Update {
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
    };
    let transaction = Transaction::new_from_version(1, operation);
    let other_operations = [
        Operation::Update {
            updated_fragments: vec![Fragment::new(1)],
            removed_fragment_ids: vec![2],
            new_fragments: vec![],
            fields_modified: vec![],
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: None,
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
        },
        Operation::Delete {
            deleted_fragment_ids: vec![3],
            updated_fragments: vec![],
            predicate: "a > 0".to_string(),
        },
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![Fragment::new(4)],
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
    let other_transactions = other_operations.map(|op| Transaction::new_from_version(2, op));
    let mut rebase = TransactionRebase::try_new(&dataset, transaction.clone(), None)
        .await
        .unwrap();

    dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental(); // reset
    for (other_version, other_transaction) in other_transactions.iter().enumerate() {
        rebase
            .check_txn(other_transaction, other_version as u64)
            .unwrap();
        let io_stats = dataset
            .table_state
            .object_store
            .as_ref()
            .io_stats_incremental();
        assert_io_eq!(io_stats, read_iops, 0);
        assert_io_eq!(io_stats, write_iops, 0);
    }

    let expected_transaction = Transaction {
        // This doesn't really exercise it, since the other transactions
        // haven't been applied yet, but just doing this for completeness.
        read_version: dataset.manifest.version,
        ..transaction
    };
    let rebased_transaction = rebase.finish(&dataset).await.unwrap();
    assert_eq!(rebased_transaction, expected_transaction);
    // We didn't need to do any IO, so the stats should be 0.
    let io_stats = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental();
    assert_io_eq!(io_stats, read_iops, 0);
    assert_io_eq!(io_stats, write_iops, 0);
}

#[tokio::test]
async fn test_rebase_errors_when_read_version_was_cleaned_up() {
    // Regression test: `initial_fragments_for_rebase` used to `unwrap()` the
    // result of `checkout_version(read_version)`. If a concurrent
    // `cleanup_old_versions` removed that version between the conflicting
    // commit and the rebase, this panicked (aborting the whole process when
    // built with `panic = "abort"`). The rebase should fail with an error
    // instead so the commit can be retried.
    let tmp_dir = lance_core::utils::tempfile::TempStrDir::default();
    let uri = tmp_dir.as_str().to_string();
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..5)),
            Arc::new(Int32Array::from_iter_values(std::iter::repeat_n(0, 5))),
        ],
    )
    .unwrap();

    // Write version 1, then append version 2.
    let write_params = WriteParams {
        max_rows_per_file: 1,
        ..Default::default()
    };
    InsertBuilder::new(&uri)
        .with_params(&write_params)
        .execute(vec![batch.clone()])
        .await
        .unwrap();
    let append_params = WriteParams {
        mode: WriteMode::Append,
        max_rows_per_file: 1,
        ..Default::default()
    };
    let dataset = InsertBuilder::new(&uri)
        .with_params(&append_params)
        .execute(vec![batch])
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, 2);

    // A transaction that read version 1 and modified fragment 0.
    let operation = Operation::Update {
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
    };
    let transaction = Transaction::new_from_version(1, operation);

    // Simulate a concurrent `cleanup_old_versions` removing version 1.
    let naming_scheme = dataset.manifest_location().naming_scheme;
    let v1_manifest = naming_scheme.manifest_path(&dataset.table_state.base, 1);
    dataset
        .table_state
        .object_store
        .delete(&v1_manifest)
        .await
        .unwrap();

    // Rebasing now needs to check out version 1, which no longer exists.
    // This used to panic; it should return `DatasetNotFound` instead.
    let err = TransactionRebase::try_new(&dataset, transaction, None)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::DatasetNotFound { .. }));
}

#[tokio::test]
#[rstest::rstest]
async fn test_non_conflicting_rebase_delete_update() {
    // 5 rows, all in one fragment. Each transaction modifies a different row.
    let mut dataset = test_dataset(5, 1).await;
    let mut fragment = dataset.fragments().as_slice()[0].clone();

    // Other operations modify the 1st, 2nd, and 3rd rows sequentially.
    let sample_file = Fragment::new(0)
        .with_file(
            "path1",
            vec![0],
            vec![0],
            LanceFileVersion::Stable.resolve(),
            NonZero::new(10),
        )
        .with_physical_rows(1);
    let operations = [
        Operation::Update {
            updated_fragments: vec![apply_deletion(&[0], &mut fragment, &dataset).await],
            removed_fragment_ids: vec![],
            new_fragments: vec![sample_file.clone()],
            fields_modified: vec![],
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: None,
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
        },
        Operation::Delete {
            updated_fragments: vec![apply_deletion(&[1], &mut fragment, &dataset).await],
            deleted_fragment_ids: vec![],
            predicate: "a > 0".to_string(),
        },
        Operation::Update {
            updated_fragments: vec![apply_deletion(&[2], &mut fragment, &dataset).await],
            removed_fragment_ids: vec![],
            new_fragments: vec![sample_file],
            fields_modified: vec![],
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: None,
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
        },
    ];
    let transactions =
        operations.map(|op| Transaction::new_from_version(dataset.manifest.version, op));

    for (i, transaction) in transactions.iter().enumerate() {
        let previous_transactions = transactions.iter().take(i).cloned().collect::<Vec<_>>();

        let affected_rows = RowAddrTreeMap::from_iter([i as u64]);
        let mut rebase = TransactionRebase::try_new_with_inserted_row_count(
            &dataset,
            transaction.clone(),
            Some(&affected_rows),
            Some(0),
        )
        .await
        .unwrap();

        dataset
            .table_state
            .object_store
            .as_ref()
            .io_stats_incremental(); // reset
        for (other_version, other_transaction) in previous_transactions.iter().enumerate() {
            rebase
                .check_txn(other_transaction, other_version as u64)
                .unwrap();
            let io_stats = dataset
                .table_state
                .object_store
                .as_ref()
                .io_stats_incremental();
            assert_io_eq!(io_stats, read_iops, 0);
            assert_io_eq!(io_stats, write_iops, 0);
        }

        // First iteration, we don't need to rewrite the deletion file.
        let expected_rewrite = i > 0;

        let rebased_transaction = rebase.finish(&dataset).await.unwrap();
        assert_eq!(rebased_transaction.read_version, dataset.manifest.version);

        let io_stats = dataset
            .table_state
            .object_store
            .as_ref()
            .io_stats_incremental();
        if expected_rewrite {
            // Read the current deletion file, and write the new one.
            assert_io_eq!(io_stats, read_iops, 0, "deletion file should be cached");
            assert_io_eq!(io_stats, write_iops, 1, "write one deletion file");

            // TODO: The old deletion file should be gone.
            // This can be done later, as it will be cleaned up by the
            // background cleanup process for now.
            // let original_fragment = match &original_transaction.operation {
            //     Operation::Update {
            //         updated_fragments, ..
            //     }
            //     | Operation::Delete {
            //         updated_fragments, ..
            //     } => updated_fragments[0].clone(),
            //     _ => {
            //         panic!("Expected an update or delete operation");
            //     }
            // };
            // let old_path = deletion_file_path(
            //     &dataset.base,
            //     original_fragment.id,
            //     original_fragment.deletion_file.as_ref().unwrap(),
            // );
            // assert!(!dataset.object_store.as_ref().exists(&old_path).await.unwrap());
            // The new deletion file should exist.
            let final_fragment = match &rebased_transaction.operation {
                Operation::Update {
                    updated_fragments, ..
                }
                | Operation::Delete {
                    updated_fragments, ..
                } => updated_fragments[0].clone(),
                _ => {
                    panic!("Expected an update or delete operation");
                }
            };
            let new_path = deletion_file_path(
                &dataset.table_state.base,
                final_fragment.id,
                final_fragment.deletion_file.as_ref().unwrap(),
            );
            assert!(
                dataset
                    .table_state
                    .object_store
                    .as_ref()
                    .exists(&new_path)
                    .await
                    .unwrap()
            );

            assert_io_eq!(io_stats, num_stages, 1);
        } else {
            // No IO should have happened.
            assert_io_eq!(io_stats, read_iops, 0);
            assert_io_eq!(io_stats, write_iops, 0);
        }

        dataset = CommitBuilder::new(Arc::new(dataset))
            .execute(rebased_transaction)
            .await
            .unwrap();
    }
}

/// The two ways an update writes rows, each staged uncommitted against `base`
/// to set `value` to 100 and 101 for ids 4 and 5, both in fragment 1.
#[derive(Debug, Clone, Copy)]
enum StagedUpdate {
    RewriteColumns,
    RewriteRows,
}

/// Twelve rows over three fragments; `value` starts out equal to `id`.
async fn update_merge_dataset(
    stable_row_ids: bool,
) -> (lance_core::utils::tempfile::TempStrDir, Arc<Dataset>) {
    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("value", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from_iter_values(0..12)),
            Arc::new(Int32Array::from_iter_values(0..12)),
        ],
    )
    .unwrap();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap();
    assert_eq!(dataset.fragments().len(), 3);
    (dir, Arc::new(dataset))
}

async fn stage_update(
    base: &Arc<Dataset>,
    kind: StagedUpdate,
) -> (Transaction, Option<RowAddrTreeMap>) {
    use crate::dataset::transaction::UpdatedFragmentOffsets;
    use crate::dataset::{MergeInsertBuilder, WhenMatched, WhenNotMatched};
    use arrow_array::RecordBatchIterator;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("value", DataType::Int32, true),
    ]));
    let source = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![4, 5])),
            Arc::new(Int32Array::from(vec![100, 101])),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(source)], schema);
    match kind {
        StagedUpdate::RewriteColumns => {
            let mut fragment = base.get_fragment(1).unwrap();
            let result = fragment
                .update_columns_with_offsets(reader, "id", "id")
                .await
                .unwrap();
            let operation = Operation::Update {
                updated_fragments: vec![result.fragment],
                removed_fragment_ids: vec![],
                new_fragments: vec![],
                fields_modified: result.fields_modified,
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(lance_table::transaction::UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: Some(UpdatedFragmentOffsets(HashMap::from([(
                    1,
                    result.matched_offsets,
                )]))),
            };
            (
                Transaction::new_from_version(base.manifest.version, operation),
                None,
            )
        }
        StagedUpdate::RewriteRows => {
            let staged = MergeInsertBuilder::try_new(base.clone(), vec!["id".into()])
                .unwrap()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::DoNothing)
                .try_build()
                .unwrap()
                .execute_uncommitted(reader)
                .await
                .unwrap();
            (staged.transaction, staged.affected_rows)
        }
    }
}

async fn commit_staged(
    base: &Arc<Dataset>,
    transaction: Transaction,
    affected_rows: Option<RowAddrTreeMap>,
) -> Result<Dataset> {
    let mut builder = CommitBuilder::new(base.clone());
    if let Some(rows) = affected_rows {
        builder = builder.with_affected_rows(rows);
    }
    builder.execute(transaction).await
}

/// An update staged before a metadata-only `add_columns` commits over it
/// without a retry: the rows it wrote keep their values, and every row reads
/// the added column as null.
#[rstest::rstest]
#[tokio::test]
async fn test_update_rebases_over_null_column_merge(
    #[values(StagedUpdate::RewriteColumns, StagedUpdate::RewriteRows)] kind: StagedUpdate,
    #[values(false, true)] stable_row_ids: bool,
) {
    use crate::dataset::NewColumnTransform;
    use arrow_array::{Array, UInt64Array};
    use lance_core::ROW_LAST_UPDATED_AT_VERSION;

    let (_dir, base) = update_merge_dataset(stable_row_ids).await;
    let (update, affected_rows) = stage_update(&base, kind).await;

    let mut concurrent = base.as_ref().clone();
    concurrent
        .add_columns(
            NewColumnTransform::AllNulls(Arc::new(Schema::new(vec![Field::new(
                "extra",
                DataType::Utf8,
                true,
            )]))),
            None,
            None,
        )
        .await
        .unwrap();
    let merge_version = concurrent.manifest.version;

    let committed = commit_staged(&base, update, affected_rows).await.unwrap();
    assert_eq!(committed.manifest.version, merge_version + 1);
    assert!(committed.schema().field("extra").is_some());

    let mut columns = vec!["id", "value", "extra"];
    if stable_row_ids {
        columns.push(ROW_LAST_UPDATED_AT_VERSION);
    }
    let batch = committed
        .scan()
        .project(&columns)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 12);
    assert_eq!(batch.column_by_name("extra").unwrap().null_count(), 12);
    let ids = batch["id"].as_any().downcast_ref::<Int32Array>().unwrap();
    let values = batch["value"]
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let mut rows = (0..batch.num_rows())
        .map(|row| (ids.value(row), values.value(row), row))
        .collect::<Vec<_>>();
    rows.sort_unstable();
    let expected_values = (0..12)
        .map(|id| match id {
            4 => 100,
            5 => 101,
            id => id,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        rows.iter().map(|(_, value, _)| *value).collect::<Vec<_>>(),
        expected_values
    );

    if stable_row_ids {
        let updated_at = batch[ROW_LAST_UPDATED_AT_VERSION]
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        for (id, _, row) in rows {
            let expected = if id == 4 || id == 5 {
                committed.manifest.version
            } else {
                base.manifest.version
            };
            assert_eq!(updated_at.value(row), expected, "row with id {id}");
        }
    }
}

/// What a concurrent writer commits underneath a staged update that the update
/// still cannot commit over.
#[derive(Debug, Clone, Copy)]
enum ConflictingMerge {
    /// Writes values for a nullable new column into every fragment.
    AddComputed,
    /// Replaces `value` with a new field id.
    Cast,
    /// A Delete in the updated fragment, then a metadata-only add: the merge
    /// carries a deletion file the update did not read.
    DeleteThenAddNulls,
}

#[rstest::rstest]
#[case::add_computed_column(StagedUpdate::RewriteColumns, ConflictingMerge::AddComputed)]
#[case::cast_column(StagedUpdate::RewriteColumns, ConflictingMerge::Cast)]
#[case::delete_then_add_null_column(
    StagedUpdate::RewriteRows,
    ConflictingMerge::DeleteThenAddNulls
)]
#[tokio::test]
async fn test_update_conflicts_with_merge_that_touches_its_fragments(
    #[case] kind: StagedUpdate,
    #[case] merge: ConflictingMerge,
) {
    use crate::dataset::{ColumnAlteration, NewColumnTransform};

    let (_dir, base) = update_merge_dataset(false).await;
    let (update, affected_rows) = stage_update(&base, kind).await;

    let mut concurrent = base.as_ref().clone();
    match merge {
        ConflictingMerge::AddComputed => {
            concurrent
                .add_columns(
                    NewColumnTransform::SqlExpressions(vec![("extra".into(), "value * 2".into())]),
                    None,
                    None,
                )
                .await
                .unwrap();
        }
        ConflictingMerge::Cast => {
            concurrent
                .alter_columns(&[ColumnAlteration::new("value".into()).cast_to(DataType::Int64)])
                .await
                .unwrap();
        }
        ConflictingMerge::DeleteThenAddNulls => {
            concurrent.delete("id = 7").await.unwrap();
            concurrent
                .add_columns(
                    NewColumnTransform::AllNulls(Arc::new(Schema::new(vec![Field::new(
                        "extra",
                        DataType::Utf8,
                        true,
                    )]))),
                    None,
                    None,
                )
                .await
                .unwrap();
        }
    }

    let result = commit_staged(&base, update, affected_rows).await;
    assert!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        "{result:?}"
    );
}
