// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[rstest::rstest]
#[case::omitted(None, true)]
#[case::explicit_empty(Some(RowAddrTreeMap::default()), false)]
#[case::explicit_row(Some(RowAddrTreeMap::from_iter([0])), false)]
#[tokio::test]
async fn test_fragment_only_update_after_keyed_commit(
    #[case] affected_rows: Option<RowAddrTreeMap>,
    #[case] can_append: bool,
) {
    use lance_table::format::key_existence::{KeyExistenceFilterBuilder, KeyValue};

    let read = Arc::new(test_dataset(1, 1).await);
    let update = |filter| {
        Transaction::new_from_version(
            read.manifest.version,
            Operation::Update {
                new_fragments: vec![read.fragments()[0].clone()],
                removed_fragment_ids: vec![],
                updated_fragments: vec![],
                fields_modified: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                mem_wal_dir_id: None,
                compacted_sstables: vec![],
                update_mode: None,
                updated_fragment_offsets: None,
                inserted_rows_filter: filter,
            },
        )
    };
    let mut keys = KeyExistenceFilterBuilder::new(vec![0]);
    keys.insert(KeyValue::Int64(0)).unwrap();
    let mut latest = CommitBuilder::new(read.clone())
        .execute(update(Some(keys.build())))
        .await
        .unwrap();

    let mut commit = CommitBuilder::new(read.clone()).with_max_retries(0);
    if let Some(rows) = affected_rows {
        commit = commit.with_affected_rows(rows);
    }
    let result = commit.execute(update(None)).await;
    if can_append {
        result.unwrap();
    } else {
        assert!(
            matches!(result, Err(Error::RetryableCommitConflict { .. })),
            "{result:?}"
        );
    }
    latest.checkout_latest().await.unwrap();
    assert_eq!(latest.manifest.version, if can_append { 3 } else { 2 });
    assert_eq!(latest.fragments().len(), if can_append { 3 } else { 2 });
}

/// The first-activation fence judges each read field by its own identity:
/// a child added under a struct the writer read is fine, while a child of
/// that struct renamed, retyped or moved is not.
#[test]
fn additive_merge_keeps_every_read_field_but_a_changed_child_does_not() {
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    let schema = |children: Vec<Field>| {
        lance_core::datatypes::Schema::try_from(&ArrowSchema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("info", DataType::Struct(children.into()), true),
        ]))
        .unwrap()
    };
    let zip = Field::new("zip", DataType::Int32, true);
    let read = schema(vec![zip.clone()]);
    // Added child under the read struct: every read field keeps its identity.
    let added = schema(vec![zip, Field::new("note", DataType::Utf8, true)]);
    assert!(keeps_every_field_identity(&read, &added));
    // Renamed, retyped or missing child: not the same field any more.
    assert!(!keeps_every_field_identity(
        &read,
        &schema(vec![Field::new("postcode", DataType::Int32, true)])
    ));
    assert!(!keeps_every_field_identity(
        &read,
        &schema(vec![Field::new("zip", DataType::Int64, true)])
    ));
    assert!(!keeps_every_field_identity(&read, &schema(vec![])));
    // Moved: the same name and type under a different parent.
    let moved = lance_core::datatypes::Schema::try_from(&ArrowSchema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("info", DataType::Struct(Vec::<Field>::new().into()), true),
        Field::new("zip", DataType::Int32, true),
    ]))
    .unwrap();
    let mut moved = moved;
    // Give the moved column the read child's id so only its parent differs.
    let read_zip = read.field("info.zip").unwrap().id;
    for field in moved.fields.iter_mut() {
        if field.name == "zip" {
            field.id = read_zip;
        }
    }
    assert!(!keeps_every_field_identity(&read, &moved));
}

#[tokio::test]
#[rstest::rstest]
async fn test_conflicting_rebase(
    #[values("update_full", "update_partial", "delete_full", "delete_partial")] ours: &str,
    #[values("update_full", "update_partial", "delete_full", "delete_partial")] other: &str,
) {
    // 5 rows, all in one fragment. Each transaction modifies the same row.
    let dataset = test_dataset(5, 1).await;
    let mut fragment = dataset.fragments().as_slice()[0].clone();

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
        (
            "update_full",
            Operation::Update {
                updated_fragments: vec![],
                removed_fragment_ids: vec![0],
                new_fragments: vec![sample_file.clone()],
                fields_modified: vec![],
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: None,
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
        ),
        (
            "update_partial",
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
        ),
        (
            "delete_full",
            Operation::Delete {
                updated_fragments: vec![],
                deleted_fragment_ids: vec![0],
                predicate: "a > 0".to_string(),
            },
        ),
        (
            "delete_partial",
            Operation::Delete {
                updated_fragments: vec![apply_deletion(&[0], &mut fragment, &dataset).await],
                deleted_fragment_ids: vec![],
                predicate: "a > 0".to_string(),
            },
        ),
    ];

    let operation = operations
        .iter()
        .find(|(name, _)| *name == ours)
        .unwrap()
        .1
        .clone();
    let other_op = operations
        .iter()
        .find(|(name, _)| *name == other)
        .unwrap()
        .1
        .clone();

    let other_txn = Transaction::new_from_version(dataset.manifest.version, other_op);
    let txn = Transaction::new_from_version(dataset.manifest.version, operation);

    // Can apply first transaction to create the conflict
    let latest_dataset = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(other_txn.clone())
        .await
        .unwrap();

    let affected_rows = RowAddrTreeMap::from_iter([0]);

    dataset.state.storage.as_ref().io_stats_incremental(); // reset
    let mut rebase = TransactionRebase::try_new_with_inserted_row_count(
        &dataset,
        txn.clone(),
        Some(&affected_rows),
        Some(0),
    )
    .await
    .unwrap();

    let io_stats = dataset.state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(io_stats, read_iops, 0);
    assert_io_eq!(io_stats, write_iops, 0);

    let res = rebase.check_txn(&other_txn, 1);
    if other.ends_with("full") || ours.ends_with("full") {
        // If the other transaction fully deleted a fragment, we can error early.
        assert!(matches!(res, Err(Error::RetryableCommitConflict { .. })));
        return;
    } else {
        assert!(res.is_ok());
    }

    assert_eq!(
        rebase
            .initial_fragments
            .iter()
            .map(|(id, (_, needs_rewrite))| (*id, *needs_rewrite))
            .collect::<Vec<_>>(),
        vec![(0, true)],
    );

    let io_stats = dataset.state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(io_stats, read_iops, 0);
    assert_io_eq!(io_stats, write_iops, 0);

    let res = rebase.finish(&latest_dataset).await;

    let io_stats = dataset.state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(io_stats, read_iops, 0, "deletion file should be cached");
    if ours == "delete_partial" && other == "delete_partial" {
        // Both deletes target the same row: the deletion vectors union instead
        // of forcing a retry (#6149).
        let rebased = res.unwrap();
        assert_eq!(rebased.read_version, latest_dataset.manifest.version);
        assert!(
            io_stats.write_iops > 0,
            "the merged deletion file is written"
        );
    } else {
        assert!(matches!(res, Err(Error::RetryableCommitConflict { .. })));
        assert_io_eq!(io_stats, write_iops, 0, "failed before writing");
    }
}

/// How a concurrent Merge differs from the state an Update read.
#[derive(Debug, Clone, Copy)]
enum MergeChange {
    AddNullableColumn,
    AddNullableChild,
    /// A nullable new struct masks its subtree, so a required child is fine.
    AddNullableStructWithRequiredChild,
    AppendNewFragment,
    /// The merge carries a different cached file size and metadata size hint
    /// for the same data file, as after a scan fills in a missing size.
    RefreshFileSizes,
    AddRequiredColumn,
    RetypeColumn,
    TightenColumn,
    DropColumn,
    RewriteDataFiles,
    /// Same number of data files, but one points at a different file.
    ReplaceDataFile,
    /// The merge delivers a new column only through an overlay, leaving the
    /// base data files alone.
    AddOverlay,
    /// The same overlay file as the update read, with a cached size filled in.
    RefreshOverlayFileSizes,
    ChangeDeletionFile,
    ChangeVersionMeta,
    OmitUpdatedFragment,
    /// The update carries a key filter, which a merge cannot be checked against.
    UpdateHasKeyFilter,
    /// The rebase was built without the read-version snapshot.
    NoReadSchema,
    /// A whole-fragment update keeps no read state for its fragments.
    NoReadFragment,
}

#[rstest::rstest]
#[case::add_nullable_column(MergeChange::AddNullableColumn, true)]
#[case::add_nullable_child(MergeChange::AddNullableChild, true)]
#[case::add_nullable_struct_with_required_child(
    MergeChange::AddNullableStructWithRequiredChild,
    true
)]
#[case::append_new_fragment(MergeChange::AppendNewFragment, true)]
#[case::refresh_file_sizes(MergeChange::RefreshFileSizes, true)]
#[case::add_required_column(MergeChange::AddRequiredColumn, false)]
#[case::retype_column(MergeChange::RetypeColumn, false)]
#[case::tighten_column(MergeChange::TightenColumn, false)]
#[case::drop_column(MergeChange::DropColumn, false)]
#[case::rewrite_data_files(MergeChange::RewriteDataFiles, false)]
#[case::replace_data_file(MergeChange::ReplaceDataFile, false)]
#[case::add_overlay(MergeChange::AddOverlay, false)]
#[case::refresh_overlay_file_sizes(MergeChange::RefreshOverlayFileSizes, true)]
#[case::change_deletion_file(MergeChange::ChangeDeletionFile, false)]
#[case::change_version_meta(MergeChange::ChangeVersionMeta, false)]
#[case::omit_updated_fragment(MergeChange::OmitUpdatedFragment, false)]
#[case::update_has_key_filter(MergeChange::UpdateHasKeyFilter, false)]
#[case::no_read_schema(MergeChange::NoReadSchema, false)]
#[case::no_read_fragment(MergeChange::NoReadFragment, false)]
fn update_over_additive_merge(#[case] change: MergeChange, #[case] lands: bool) {
    use lance_table::format::DeletionFile;
    use lance_table::format::key_existence::KeyExistenceFilterBuilder;
    use lance_table::rowids::version::RowDatasetVersionMeta;

    let info = |children: Vec<Field>| Field::new("info", DataType::Struct(children.into()), true);
    let zip = Field::new("zip", DataType::Int32, true);
    let read_fields = vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, true),
        info(vec![zip.clone()]),
    ];
    let read_schema =
        lance_core::datatypes::Schema::try_from(&Schema::new(read_fields.clone())).unwrap();
    let field_b = read_schema.field("b").unwrap().id;
    let with_added = |added: Vec<Field>| {
        let mut merged = read_schema.merge(&Schema::new(added)).unwrap();
        merged.set_field_id(read_schema.max_field_id());
        merged
    };
    let replaced = |index: usize, field: Field| {
        let mut fields = read_fields.clone();
        fields[index] = field;
        lance_core::datatypes::Schema::try_from(&Schema::new(fields)).unwrap()
    };

    let mut read_fragment = Fragment::new(0).with_file(
        "data.lance",
        vec![0, 1, 2, 3],
        vec![0, 1, 2, 3],
        LanceFileVersion::Stable.resolve(),
        NonZero::new(10),
    );
    let mut merge_fragments = vec![read_fragment.clone(), Fragment::new(1)];
    let merge_schema = match change {
        MergeChange::AddNullableColumn
        | MergeChange::UpdateHasKeyFilter
        | MergeChange::NoReadSchema
        | MergeChange::NoReadFragment => with_added(vec![Field::new("c", DataType::Utf8, true)]),
        MergeChange::AddNullableChild => {
            let mut fields = read_fields.clone();
            fields[2] = info(vec![zip, Field::new("note", DataType::Utf8, true)]);
            let mut merged = read_schema.merge(&Schema::new(fields)).unwrap();
            merged.set_field_id(read_schema.max_field_id());
            merged
        }
        MergeChange::AddNullableStructWithRequiredChild => with_added(vec![Field::new(
            "extra",
            DataType::Struct(vec![Field::new("x", DataType::Int32, false)].into()),
            true,
        )]),
        MergeChange::AppendNewFragment => {
            // Staged with the placeholder id 0, after the merged fragment 0.
            merge_fragments.push(Fragment::new(0).with_physical_rows(3));
            with_added(vec![Field::new("c", DataType::Utf8, true)])
        }
        MergeChange::AddRequiredColumn => with_added(vec![Field::new("c", DataType::Utf8, false)]),
        MergeChange::RetypeColumn => replaced(1, Field::new("b", DataType::Int64, true)),
        MergeChange::TightenColumn => replaced(1, Field::new("b", DataType::Int32, false)),
        MergeChange::DropColumn => lance_core::datatypes::Schema::try_from(&Schema::new(vec![
            read_fields[0].clone(),
            read_fields[2].clone(),
        ]))
        .unwrap(),
        MergeChange::RefreshFileSizes
        | MergeChange::RewriteDataFiles
        | MergeChange::ReplaceDataFile
        | MergeChange::AddOverlay
        | MergeChange::RefreshOverlayFileSizes
        | MergeChange::ChangeDeletionFile
        | MergeChange::ChangeVersionMeta
        | MergeChange::OmitUpdatedFragment => {
            with_added(vec![Field::new("c", DataType::Utf8, true)])
        }
    };
    match change {
        MergeChange::RefreshFileSizes => {
            let file = &mut merge_fragments[0].files[0];
            file.file_size_bytes = NonZero::new(20).into();
            file.file_metadata_size_bytes = NonZero::new(5);
        }
        MergeChange::ReplaceDataFile => {
            merge_fragments[0].files[0].path = "rewritten.lance".into();
        }
        MergeChange::RewriteDataFiles => {
            merge_fragments[0]
                .files
                .push(DataFile::new_legacy_from_fields(
                    "c.lance",
                    vec![merge_schema.field("c").unwrap().id],
                    None,
                ));
        }
        MergeChange::AddOverlay => {
            use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
            merge_fragments[0].overlays.push(DataOverlayFile {
                data_file: DataFile::new_legacy_from_fields(
                    "c-overlay.lance",
                    vec![merge_schema.field("c").unwrap().id],
                    None,
                ),
                coverage: OverlayCoverage::dense(roaring::RoaringBitmap::from_iter([0u32])),
                committed_version: 2,
            });
        }
        MergeChange::RefreshOverlayFileSizes => {
            use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
            let mut overlay = DataOverlayFile {
                data_file: DataFile::new_legacy_from_fields(
                    "c-overlay.lance",
                    vec![merge_schema.field("c").unwrap().id],
                    Some(1),
                ),
                coverage: OverlayCoverage::dense(roaring::RoaringBitmap::from_iter([0u32])),
                committed_version: 2,
            };
            // Both sides describe one overlay file; only the merge carries a
            // cached size, as a scan that read it would leave behind.
            read_fragment.overlays.push(overlay.clone());
            overlay.data_file.file_size_bytes = NonZero::new(20).into();
            overlay.data_file.file_metadata_size_bytes = NonZero::new(5);
            merge_fragments[0].overlays.push(overlay);
        }
        MergeChange::ChangeDeletionFile => {
            merge_fragments[0].deletion_file = Some(DeletionFile {
                read_version: 2,
                id: 1,
                file_type: lance_table::format::DeletionFileType::Array,
                num_deleted_rows: Some(1),
                base_id: None,
                inline: None,
                path: None,
            });
        }
        MergeChange::ChangeVersionMeta => {
            merge_fragments[0].last_updated_at_version_meta =
                Some(RowDatasetVersionMeta::Inline(Arc::from([2u8].as_slice())));
        }
        MergeChange::OmitUpdatedFragment => {
            merge_fragments.remove(0);
        }
        _ => {}
    }

    let inserted_rows_filter = matches!(change, MergeChange::UpdateHasKeyFilter)
        .then(|| KeyExistenceFilterBuilder::new(vec![0]).build());
    let update = Transaction::new_from_version(
        1,
        Operation::Update {
            updated_fragments: vec![read_fragment.clone()],
            removed_fragment_ids: vec![],
            new_fragments: vec![],
            fields_modified: vec![field_b as u32],
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(RewriteColumns),
            inserted_rows_filter,
            updated_fragment_offsets: None,
        },
    );
    let mut rebase = TransactionRebase {
        row_history: None,
        transaction: update,
        initial_fragments: if matches!(change, MergeChange::NoReadFragment) {
            HashMap::new()
        } else {
            HashMap::from([(0, (read_fragment, false))])
        },
        modified_fragment_ids: HashSet::from([0]),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: (!matches!(change, MergeChange::NoReadSchema)).then_some(read_schema),
        reuse: Default::default(),
        staged_replay: false,
        delete_row_overlap_requires_retry: false,
    };
    let merge = Transaction::new_from_version(
        1,
        Operation::Merge {
            fragments: merge_fragments,
            schema: merge_schema,
            // Asserted even where it would not hold, so this check is what
            // decides rather than the nullability rule in `check_txn`.
            preserves_nullability: true,
        },
    );

    let result = rebase.check_txn(&merge, 2);
    if lands {
        assert!(result.is_ok(), "{result:?}");
    } else {
        assert!(
            matches!(result, Err(Error::RetryableCommitConflict { .. })),
            "{result:?}"
        );
    }
}
