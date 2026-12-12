// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Behaviour of the check: a pending transaction read at a small table, a
//! concurrent one applied to it for real, and the verdict on the pending one.
//! No IO: manifests are built in memory.

use super::*;
use crate::format::key_existence::FilterType;
use crate::format::{
    DataFile, DataStorageFormat, DeletionFile, DeletionFileType, Fragment, Manifest, RowIdMeta,
};
use crate::rowids::write_row_ids;
use crate::system_index::mem_wal::CompactedSsTable;
use crate::transaction::action::test_support::{frag_reuse, refresh};
use crate::transaction::action::{
    AddBase, AddDataFile, AddField, AddFragment, AddFragmentParts, AddIndexSegment,
    AddIndexSegmentParts, AddOverlays, AdjustIndexCoverage, AdjustIndexCoverageParts, AlterField,
    AssertCellsUnchanged, AssertUniqueKeys, ConfigUpdate, DropField, DropIndex, RemoveFragment,
    RemoveIndexSegment, ReserveFragmentIds, ResetTable, RowSelection, SelectedRows,
    SetDeletionFile, TombstoneFieldData, UpdateCompactedSsTables, UserStep,
};
use crate::transaction::test_support::{
    default_build_config, overlay_with_field, sample_index_metadata,
};
use crate::transaction::{
    DataOverlayGroup, DataReplacementGroup, Operation, RewriteGroup, RewrittenIndex, Transaction,
    UpdateMapEntry, UpdateMode, UpdatedFragmentOffsets,
};
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
use lance_core::datatypes::{Field, Schema};
use lance_file::version::ConcreteFileVersion;
use roaring::RoaringBitmap;
use rstest::rstest;
use std::collections::HashMap;

const A: i32 = 0;
const C: i32 = 1;
const S: i32 = 2;

/// Two fragments of three rows over `a` and `c`, each in a data file of its
/// own, plus a packed struct `s` with one child, unbacked.
fn table() -> Manifest {
    let schema = ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("c", DataType::Int32, true),
        ArrowField::new(
            "s",
            DataType::Struct(Fields::from(vec![ArrowField::new(
                "x",
                DataType::Int32,
                true,
            )])),
            true,
        )
        .with_metadata(HashMap::from([("packed".to_string(), "true".to_string())])),
    ]);
    let fragments = (0..2)
        .map(|id| {
            let mut fragment = Fragment::new(id);
            fragment.physical_rows = Some(3);
            fragment.files = vec![
                field_file(&format!("a-{id}"), A),
                field_file(&format!("c-{id}"), C),
            ];
            fragment
        })
        .collect();
    let mut manifest = Manifest::new(
        Schema::try_from(&schema).unwrap(),
        Arc::new(fragments),
        DataStorageFormat::new(ConcreteFileVersion::V2_0),
        HashMap::new(),
    );
    manifest.version = 2;
    manifest
}

fn field_file(name: &str, field: i32) -> DataFile {
    DataFile::new(
        format!("data/{name}.lance"),
        vec![FieldId::from(field)],
        vec![0],
        ConcreteFileVersion::V2_0,
        None,
        None,
    )
}

fn unbound(file: DataFile) -> DataFile {
    DataFile {
        fields: Default::default(),
        ..file
    }
}

fn set(actions: Vec<Action>) -> Operation {
    Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
        "step", actions,
    )]))
}

fn new_fragment(data_change: bool) -> Action {
    Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
        id: Ref::Local(0),
        physical_rows: 3,
        row_id_meta: None,
        last_updated_at_version_meta: None,
        created_at_version_meta: None,
        clustering_id: None,
        metadata: Default::default(),
        data_change,
    }))
}

fn new_fragment_with_row_ids(row_id_meta: RowIdMeta) -> Action {
    Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
        id: Ref::Local(0),
        physical_rows: 3,
        row_id_meta: Some(row_id_meta),
        last_updated_at_version_meta: None,
        created_at_version_meta: None,
        clustering_id: None,
        metadata: Default::default(),
        data_change: true,
    }))
}

fn inline_row_ids(start: u64) -> RowIdMeta {
    RowIdMeta::Inline(write_row_ids(&(start..start + 3).into()).into())
}

fn append_actions() -> Vec<Action> {
    vec![
        new_fragment(true),
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Local(0),
                DataFile {
                    column_indices: vec![0, 1].into(),
                    ..unbound(field_file("new", A))
                },
                vec![
                    FieldRef::Committed(FieldId::from(A)),
                    FieldRef::Committed(FieldId::from(C)),
                ],
                None,
                true,
            )
            .unwrap(),
        ),
    ]
}

fn append() -> Operation {
    set(append_actions())
}

/// `c`'s data in `fragment` re-encoded, its values unchanged.
fn reencode_c(fragment: u64) -> Operation {
    set(vec![
        Action::TombstoneFieldData(TombstoneFieldData::new_unchecked(
            Ref::Committed(fragment),
            vec![FieldRef::Committed(FieldId::from(C))],
            false,
        )),
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Committed(fragment),
                unbound(field_file(&format!("c-reencoded-{fragment}"), C)),
                vec![FieldRef::Committed(FieldId::from(C))],
                None,
                false,
            )
            .unwrap(),
        ),
    ])
}

/// `c`'s data in `fragment`, rewritten.
fn replace_c(fragment: u64) -> Operation {
    replace(C, fragment)
}

fn replace(field: i32, fragment: u64) -> Operation {
    set(vec![
        Action::TombstoneFieldData(TombstoneFieldData::new(
            Ref::Committed(fragment),
            vec![FieldRef::Committed(FieldId::from(field))],
        )),
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Committed(fragment),
                unbound(field_file(&format!("{field}-new-{fragment}"), field)),
                vec![FieldRef::Committed(FieldId::from(field))],
                None,
                true,
            )
            .unwrap(),
        ),
    ])
}

/// A legacy merge that rebinds `c` in fragment 0 to a file of its own.
fn merge_rewriting_c() -> Operation {
    let mut fragments = table().fragments.as_ref().clone();
    for file in &mut fragments[0].files {
        if file.fields.as_ref() == [FieldId::from(C)] {
            *file = field_file("c-merged-0", C);
        }
    }
    Operation::Merge {
        fragments,
        schema: table().schema,
        preserves_nullability: true,
    }
}

/// A legacy merge that leaves `c` in the schema but unbinds its file in
/// fragment 0, so it reads as null there.
fn merge_unbinding_c() -> Operation {
    let mut fragments = table().fragments.as_ref().clone();
    fragments[0]
        .files
        .retain(|file| file.fields.as_ref() != [FieldId::from(C)]);
    Operation::Merge {
        fragments,
        schema: table().schema,
        preserves_nullability: true,
    }
}

/// A legacy merge that overlays `c` in fragment 0.
fn merge_overlaying_c() -> Operation {
    let mut fragments = table().fragments.as_ref().clone();
    fragments[0].overlays = vec![overlay_with_field(C, 0)];
    Operation::Merge {
        fragments,
        schema: table().schema,
        preserves_nullability: true,
    }
}

fn deletion_file(deleted: u64) -> DeletionFile {
    DeletionFile {
        read_version: 2,
        id: deleted,
        file_type: DeletionFileType::Array,
        num_deleted_rows: Some(deleted as usize),
        base_id: None,
        inline: None,
        path: None,
    }
}

fn delete_rows_actions(fragment: u64) -> Vec<Action> {
    vec![Action::SetDeletionFile(
        SetDeletionFile::try_new_unchecked(Ref::Committed(fragment), deletion_file(1), None, true)
            .unwrap(),
    )]
}

fn delete_rows(fragment: u64) -> Operation {
    set(delete_rows_actions(fragment))
}

fn remove(fragment: u64) -> Operation {
    set(vec![Action::RemoveFragment(RemoveFragment::new(
        Ref::Committed(fragment),
    ))])
}

/// Rows of `fragment` deleted there and written anew in a fragment of its own.
fn moving_update(fragment: u64) -> Operation {
    let mut actions = append_actions();
    actions.extend(delete_rows_actions(fragment));
    set(actions)
}

/// `fragment` removed as a data change, and its surviving rows written anew
/// in a fragment of its own.
fn removal_with_an_append(fragment: u64) -> Operation {
    let mut actions = vec![Action::RemoveFragment(RemoveFragment::new(Ref::Committed(
        fragment,
    )))];
    actions.extend(append_actions());
    set(actions)
}

/// An append asserting the keys in `hashes` over `a`.
fn merge_insert(hashes: &[u64]) -> Operation {
    let mut actions = append_actions();
    actions.push(key_assertion(hashes));
    set(actions)
}

fn key_filter(hashes: &[u64]) -> KeyExistenceFilter {
    KeyExistenceFilter {
        field_ids: vec![FieldId::from(A)],
        filter: FilterType::ExactSet(hashes.iter().copied().collect()),
    }
}

fn key_assertion(hashes: &[u64]) -> Action {
    Action::AssertUniqueKeys(
        AssertUniqueKeys::try_new_unchecked(
            vec![FieldRef::Committed(FieldId::from(A))],
            key_filter(hashes),
        )
        .unwrap(),
    )
}

fn overlay(fragment: u64) -> Operation {
    set(vec![Action::AddOverlays(AddOverlays::new_unchecked(
        Ref::Committed(fragment),
        vec![overlay_with_field(C, 0)],
    ))])
}

fn alter_c(alter: impl FnOnce(AlterField) -> AlterField) -> Operation {
    set(vec![Action::AlterField(alter(AlterField::new(
        FieldRef::Committed(FieldId::from(C)),
    )))])
}

fn drop_c() -> Operation {
    set(vec![Action::DropField(DropField::new(
        FieldRef::Committed(FieldId::from(C)),
    ))])
}

/// Drops `s`, children first.
fn drop_s() -> Operation {
    set(vec![
        Action::DropField(DropField::new(FieldRef::Committed(FieldId::from(S + 1)))),
        Action::DropField(DropField::new(FieldRef::Committed(FieldId::from(S)))),
    ])
}

fn added_field(name: &str, nullable: bool) -> Field {
    Field::try_from(ArrowField::new(name, DataType::Int32, nullable)).unwrap()
}

/// A column `e` added and backed in both fragments.
fn add_column(nullable: bool) -> Operation {
    let mut actions = vec![Action::AddField(AddField::new(
        0,
        added_field("e", nullable),
    ))];
    for fragment in 0..2 {
        actions.push(Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Committed(fragment),
                unbound(field_file(&format!("e-{fragment}"), 9)),
                vec![FieldRef::Local(0)],
                None,
                true,
            )
            .unwrap(),
        ));
    }
    set(actions)
}

fn add_child_under_s() -> Operation {
    set(vec![Action::AddField(
        AddField::new(0, added_field("y", true)).with_parent(FieldRef::Committed(FieldId::from(S))),
    )])
}

fn index_over(fragments: &[u64]) -> Operation {
    set(vec![Action::AddIndexSegment(
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            uuid: Uuid::new_v4(),
            name: "idx".into(),
            fields: vec![FieldRef::Committed(FieldId::from(A))],
            covering_fields: vec![],
            index_details: None,
            index_version: 1,
            covered_fragments: Some(fragments.iter().copied().map(Ref::Committed).collect()),
            files: vec![],
            base: None,
            created_at: None,
            dataset_version: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: false,
            minor_version: 0,
        })
        .unwrap(),
    )])
}

fn config(key: &str) -> Operation {
    set(vec![Action::ConfigUpdate(
        ConfigUpdate::default().with_config(UpdateMap {
            update_entries: vec![UpdateMapEntry::from((key, Some("v")))],
            replace: false,
        }),
    )])
}

fn add_base(name: &str, path: &str) -> Operation {
    set(vec![Action::AddBase(AddBase::new(
        0,
        BasePath::new(0, path.into(), Some(name.into()), false),
    ))])
}

fn assert_unchanged_in(field: i32, fragment: u32) -> Operation {
    set(vec![Action::AssertCellsUnchanged(
        AssertCellsUnchanged::try_new(
            vec![FieldRef::Committed(FieldId::from(field))],
            vec![RowSelection {
                fragment_id: fragment,
                rows: SelectedRows::Full,
            }],
        )
        .unwrap(),
    )])
}

fn reset() -> Operation {
    set(vec![Action::ResetTable(ResetTable)])
}

fn legacy_update(updated: Vec<Fragment>, new: Vec<Fragment>) -> Operation {
    Operation::Update {
        removed_fragment_ids: vec![],
        updated_fragments: updated,
        new_fragments: new,
        fields_modified: vec![],
        compacted_sstables: vec![],
        mem_wal_dir_id: None,
        fields_for_preserving_frag_bitmap: vec![],
        update_mode: Some(UpdateMode::RewriteRows),
        inserted_rows_filter: None,
        updated_fragment_offsets: None,
    }
}

/// The same edit as [`overlay`] of fragment 0, as a named operation.
fn legacy_overlay() -> Operation {
    Operation::DataOverlay {
        groups: vec![DataOverlayGroup {
            fragment_id: 0,
            overlays: vec![overlay_with_field(C, 0)],
        }],
    }
}

/// A legacy update that rewrites `c` in the first row of fragment 1 of `read`.
fn legacy_update_of_c(read: &Manifest) -> Operation {
    let mut updated = read.fragments[1].clone();
    updated.files[1] = field_file("c-updated-1", C);
    let mut operation = legacy_update(vec![updated], vec![]);
    if let Operation::Update {
        fields_modified,
        update_mode,
        updated_fragment_offsets,
        ..
    } = &mut operation
    {
        *fields_modified = vec![FieldId::from(C)];
        *updated_fragment_offsets = Some(UpdatedFragmentOffsets(HashMap::from([(
            1,
            RoaringBitmap::from_iter([0]),
        )])));
        *update_mode = Some(UpdateMode::RewriteColumns);
    }
    operation
}

/// A legacy replacement of `c` in fragment 1.
fn replace_data_of_c(data_change: bool) -> Operation {
    Operation::DataReplacement {
        replacements: vec![DataReplacementGroup(1, field_file("c-replaced-1", C))],
        data_change,
    }
}

/// A legacy merge that adds a fragment of new rows.
fn merge_adding_rows() -> Operation {
    let mut fragments = table().fragments.as_ref().clone();
    fragments.push(Fragment {
        id: 9,
        ..fragments[0].clone()
    });
    Operation::Merge {
        fragments,
        schema: table().schema,
        preserves_nullability: true,
    }
}

/// Fragment 0 of [`table`] with one row deleted, as a legacy delete
/// restates it.
fn restated_with_deletions() -> Fragment {
    let mut fragment = table().fragments[0].clone();
    fragment.deletion_file = Some(deletion_file(1));
    fragment
}

fn legacy_delete() -> Operation {
    Operation::Delete {
        updated_fragments: vec![restated_with_deletions()],
        deleted_fragment_ids: vec![],
        predicate: "a = 0".into(),
    }
}

fn legacy_rewrite(old: u64) -> Operation {
    Operation::Rewrite {
        groups: vec![RewriteGroup {
            old_fragments: vec![table().fragments[old as usize].clone()],
            new_fragments: vec![table().fragments[old as usize].clone()],
        }],
        rewritten_indices: vec![],
        frag_reuse_index: None,
    }
}

#[derive(Debug, PartialEq)]
enum Outcome {
    Lands,
    Conflicts,
}
use Outcome::{Conflicts, Lands};

/// What it takes for `ours`, read at `read`, to land once `theirs`, which
/// read `read` too, has committed.
fn outcome_at(read: &Manifest, ours: &Operation, theirs: &Operation) -> Outcome {
    let committed = Transaction::new(read.version, theirs.clone(), None);
    let latest = if matches!(theirs, Operation::Restore { .. }) {
        // Built from the manifest it restores, which no test has.
        let mut latest = read.clone();
        latest.version += 1;
        latest
    } else {
        committed
            .build_manifest(Some(read), vec![], "tx.txn", &default_build_config())
            .unwrap_or_else(|error| panic!("{theirs:?} does not apply: {error}"))
            .0
    };
    let pending = Footprint::of(&Transaction::new(read.version, ours.clone(), None), read);
    let window = Window::new(read, &latest, vec![Footprint::of(&committed, read)]);
    match pending.check(&window) {
        Verdict::Compatible(_) => Outcome::Lands,
        Verdict::Conflict(_) => Outcome::Conflicts,
    }
}

fn outcome(ours: &Operation, theirs: &Operation) -> Outcome {
    outcome_at(&table(), ours, theirs)
}

/// Each pair in both orders: `ours` landing after `theirs`, then `theirs`
/// landing after `ours`.
#[rstest]
// Data: first committer wins on one field's data; other fields, other
// fragments, and deletions are untouched by it.
#[case::one_field_rewritten_twice(replace_c(0), replace_c(0), Conflicts, Conflicts)]
#[case::one_field_in_different_fragments(replace_c(0), replace_c(1), Lands, Lands)]
#[case::a_rewrite_and_a_delete(replace_c(0), delete_rows(0), Lands, Lands)]
#[case::a_rewrite_and_an_append(replace_c(0), append(), Lands, Lands)]
#[case::two_appends(append(), append(), Lands, Lands)]
// Deletions added on both sides conflict: the fragment's deletions are read
// whole.
#[case::two_deletes(delete_rows(0), delete_rows(0), Conflicts, Conflicts)]
#[case::a_delete_and_a_moving_update(delete_rows(0), moving_update(0), Conflicts, Conflicts)]
// A row-moving update copies the values it read; a write of the fragment's
// files is lost on the moved rows, in either order.
#[case::a_moving_update_and_a_rewrite(moving_update(0), replace_c(0), Conflicts, Conflicts)]
#[case::a_moving_update_and_a_rewrite_elsewhere(moving_update(0), replace_c(1), Lands, Lands)]
#[case::a_moving_update_and_an_overlay(moving_update(0), overlay(0), Conflicts, Conflicts)]
#[case::a_moving_update_and_an_added_column(
    moving_update(0),
    add_column(true),
    Conflicts,
    Conflicts
)]
// A removal discards what an overlay wrote over its rows, but an overlay
// cannot land on rows that are gone.
#[case::a_removal_and_an_overlay(remove(0), overlay(0), Lands, Conflicts)]
#[case::a_removal_and_a_rewrite(remove(0), replace_c(0), Conflicts, Conflicts)]
#[case::a_removal_and_an_added_column(remove(0), add_column(true), Conflicts, Conflicts)]
#[case::a_removal_and_a_delete(remove(0), delete_rows(0), Conflicts, Conflicts)]
// Delete and repack: the surviving rows are copied as read, so an overlay
// over them is lost, whether the removal is a compaction's or a data change
// beside an append.
#[case::a_compaction_and_an_overlay(compaction(0), overlay(0), Conflicts, Conflicts)]
#[case::a_removal_with_an_append_and_an_overlay(
    removal_with_an_append(0),
    overlay(0),
    Conflicts,
    Conflicts
)]
// A compaction landing over a delete would silently drop the deletions; one
// landing over a rewrite would carry the values it read.
#[case::a_compaction_and_a_delete(compaction(0), delete_rows(0), Conflicts, Conflicts)]
#[case::a_compaction_and_a_rewrite(compaction(0), replace_c(0), Conflicts, Conflicts)]
// Data, field by field and fragment by fragment.
#[case::different_fields_in_one_fragment(replace(A, 0), replace_c(0), Lands, Lands)]
#[case::a_removal_and_a_rewrite_elsewhere(remove(0), replace_c(1), Lands, Lands)]
#[case::two_removals(remove(0), remove(0), Conflicts, Conflicts)]
#[case::an_added_column_and_a_rewrite(add_column(true), replace_c(0), Lands, Lands)]
#[case::an_added_column_and_a_delete(add_column(true), delete_rows(0), Lands, Lands)]
#[case::a_drop_and_a_rewrite_of_another_field(drop_c(), replace(A, 0), Lands, Lands)]
#[case::a_drop_and_a_delete(drop_c(), delete_rows(0), Lands, Lands)]
#[case::a_drop_and_an_append_without_it(drop_c(), append_of(&[A]), Lands, Lands)]
#[case::a_drop_and_an_append_of_a_child(drop_s(), append_of(&[S + 1]), Lands, Lands)]
#[case::a_struct_drop_and_a_field_added_elsewhere(
    drop_s(),
    set(vec![Action::AddField(AddField::new(0, added_field("y", true)))]),
    Lands,
    Lands
)]
// Overlays commute with each other and with a re-encode, but not with new
// base values.
#[case::two_overlays(overlay(0), overlay(0), Lands, Lands)]
#[case::an_overlay_and_a_rewrite(overlay(0), replace_c(0), Conflicts, Conflicts)]
#[case::an_overlay_and_a_rewrite_elsewhere(overlay(0), replace_c(1), Lands, Lands)]
#[case::an_overlay_and_a_reencode(overlay(0), reencode_c(0), Lands, Lands)]
// An overlay commutes with deletions; its field must still be there, in a
// fragment the transaction mints too.
#[case::an_overlay_and_a_delete(overlay(0), delete_rows(0), Lands, Lands)]
#[case::an_overlay_and_a_rewrite_of_another_column(overlay(0), replace(A, 0), Lands, Lands)]
#[case::an_overlay_materialized_and_an_overlay(materialize_c(0), overlay(0), Conflicts, Conflicts)]
#[case::an_overlay_materialized_and_a_rewrite_of_another_column(
    materialize_c(0),
    replace(A, 0),
    Lands,
    Lands
)]
#[case::a_partly_tombstoned_overlay_and_a_rewrite(
    partly_tombstoned_overlay(0),
    replace_c(0),
    Conflicts,
    Conflicts
)]
#[case::a_partly_tombstoned_overlay_and_a_rewrite_of_another_column(
    partly_tombstoned_overlay(0),
    replace(A, 0),
    Lands,
    Lands
)]
#[case::an_overlay_in_a_new_fragment_and_a_drop(
    overlay_in_a_new_fragment(),
    drop_c(),
    Conflicts,
    Lands
)]
#[case::an_overlay_in_a_new_fragment_and_a_cast(
    overlay_in_a_new_fragment(),
    action_cast_c(),
    Conflicts,
    Conflicts
)]
#[case::an_overlay_in_a_new_fragment_and_a_delete(
    overlay_in_a_new_fragment(),
    delete_rows(0),
    Lands,
    Lands
)]
#[case::a_tightening_and_an_overlay(
    alter_c(|alter| alter.with_nullable(false)),
    overlay(0),
    Conflicts,
    Conflicts
)]
#[case::a_tightening_and_an_overlay_in_a_new_fragment(
    alter_c(|alter| alter.with_nullable(false)),
    overlay_in_a_new_fragment(),
    Conflicts,
    Conflicts
)]
// A drop tombstones the field out of every fragment it finds; data written
// for it into new fragments is left out after the check.
#[case::a_drop_and_an_append(drop_c(), append(), Lands, Lands)]
#[case::a_drop_and_a_rewrite(drop_c(), replace_c(0), Lands, Conflicts)]
#[case::a_drop_and_an_overlay(drop_c(), overlay(0), Lands, Conflicts)]
#[case::a_drop_and_a_rename(drop_c(), alter_c(|alter| alter.with_name("d")), Conflicts, Conflicts)]
#[case::a_struct_drop_and_a_child_added(drop_s(), add_child_under_s(), Conflicts, Conflicts)]
// Schema changes against rows.
#[case::a_rename_and_an_append(alter_c(|alter| alter.with_name("d")), append(), Lands, Lands)]
#[case::two_renames(
    alter_c(|alter| alter.with_name("d")),
    alter_c(|alter| alter.with_name("e")),
    Conflicts,
    Conflicts
)]
#[case::a_tightening_and_an_append(
    alter_c(|alter| alter.with_nullable(false)),
    append(),
    Conflicts,
    Conflicts
)]
#[case::a_tightening_and_a_rewrite(
    alter_c(|alter| alter.with_nullable(false)),
    replace_c(1),
    Conflicts,
    Conflicts
)]
// A tightening holds while no values were written for that field.
#[case::a_tightening_and_a_rewrite_of_another_field(
    alter_c(|alter| alter.with_nullable(false)),
    replace(A, 0),
    Lands,
    Conflicts
)]
#[case::a_tightening_and_a_merge_rewriting_it(
    alter_c(|alter| alter.with_nullable(false)),
    merge_rewriting_c(),
    Conflicts,
    Conflicts
)]
#[case::a_tightening_and_a_merge_adding_rows(
    alter_c(|alter| alter.with_nullable(false)),
    merge_adding_rows(),
    Conflicts,
    Conflicts
)]
#[case::a_tightening_and_a_legacy_update_of_it(
    alter_c(|alter| alter.with_nullable(false)),
    legacy_update_of_c(&table()),
    Conflicts,
    Conflicts
)]
#[case::a_tightening_and_a_legacy_replacement_of_it(
    alter_c(|alter| alter.with_nullable(false)),
    replace_data_of_c(true),
    Conflicts,
    Conflicts
)]
// A merge that unbinds a field's file, or overlays it, changes its values too.
#[case::a_cast_and_a_merge_unbinding_it(action_cast_c(), merge_unbinding_c(), Conflicts, Conflicts)]
#[case::a_cast_and_a_merge_overlaying_it(
    action_cast_c(),
    merge_overlaying_c(),
    Conflicts,
    Conflicts
)]
#[case::a_tightening_and_a_delete(
    alter_c(|alter| alter.with_nullable(false)),
    delete_rows(0),
    Lands,
    Lands
)]
#[case::a_required_column_and_an_append(add_column(false), append(), Conflicts, Conflicts)]
#[case::a_nullable_column_and_an_append(add_column(true), append(), Lands, Lands)]
#[case::a_child_added_and_an_append(add_child_under_s(), append(), Lands, Conflicts)]
// Schema changes against values: a cast holds while no values were written
// for the field it replaces, and a tightening while no nulls can have been.
#[case::a_cast_and_an_append(action_cast_c(), append(), Conflicts, Conflicts)]
#[case::a_cast_and_a_rewrite(action_cast_c(), replace_c(0), Conflicts, Conflicts)]
#[case::a_cast_and_an_append_without_it(action_cast_c(), append_of(&[A]), Conflicts, Lands)]
#[case::a_tightening_and_a_reencode(
    alter_c(|alter| alter.with_nullable(false)),
    reencode_c(0),
    Lands,
    Lands
)]
#[case::a_tightening_and_a_config_update(
    alter_c(|alter| alter.with_nullable(false)),
    config("k"),
    Lands,
    Lands
)]
#[case::a_tightening_and_an_append_without_it(
    alter_c(|alter| alter.with_nullable(false)),
    append_of(&[A]),
    Conflicts,
    Conflicts
)]
#[case::a_relaxation_and_an_append(alter_c(|alter| alter.with_nullable(true)), append(), Lands, Lands)]
#[case::a_rename_and_a_tightening(
    alter_c(|alter| alter.with_name("d")),
    alter_c(|alter| alter.with_nullable(false)),
    Conflicts,
    Conflicts
)]
#[case::alterations_of_different_fields(
    alter_c(|alter| alter.with_name("d")),
    set(vec![Action::AlterField(AlterField::new(FieldRef::Committed(FieldId::from(A))).with_name("b"))]),
    Lands,
    Lands
)]
// Keys: an assertion is a precondition on its own commit.
#[case::an_assertion_and_an_append(merge_insert(&[1]), append(), Conflicts, Lands)]
#[case::an_assertion_and_a_rewrite_of_the_key(merge_insert(&[1]), set(vec![
    Action::TombstoneFieldData(TombstoneFieldData::new(Ref::Committed(0), vec![FieldRef::Committed(FieldId::from(A))])),
]), Conflicts, Lands)]
#[case::disjoint_assertions(merge_insert(&[1]), merge_insert(&[2]), Lands, Lands)]
#[case::colliding_assertions(merge_insert(&[1]), merge_insert(&[1]), Conflicts, Conflicts)]
// Cells read stay as read.
#[case::cells_and_a_rewrite(assert_unchanged_in(C, 0), replace_c(0), Conflicts, Lands)]
#[case::cells_and_an_overlay(assert_unchanged_in(C, 0), overlay(0), Conflicts, Lands)]
#[case::cells_and_a_delete(assert_unchanged_in(C, 0), delete_rows(0), Lands, Lands)]
#[case::cells_elsewhere(assert_unchanged_in(C, 1), replace_c(0), Lands, Lands)]
// A row-moving update re-creates the rows it moves elsewhere and only adds
// deletions here, so the cells read show no change.
#[case::cells_and_a_moving_update(assert_unchanged_in(C, 0), moving_update(0), Conflicts, Lands)]
// Keys and cells.
#[case::an_assertion_and_a_rewrite_of_another_column(merge_insert(&[1]), replace_c(0), Lands, Lands)]
#[case::an_assertion_and_a_removal(merge_insert(&[1]), remove(1), Lands, Lands)]
#[case::two_columns_swapped(set_from(A, C), set_from(C, A), Conflicts, Conflicts)]
#[case::cells_and_a_removal(assert_unchanged_in(C, 0), remove(0), Conflicts, Lands)]
#[case::cells_and_a_drop(assert_unchanged_in(C, 0), drop_c(), Conflicts, Lands)]
#[case::cells_and_a_rename(
    assert_unchanged_in(C, 0),
    alter_c(|alter| alter.with_name("d")),
    Conflicts,
    Lands
)]
#[case::cells_and_a_tightening(
    assert_unchanged_in(C, 0),
    alter_c(|alter| alter.with_nullable(false)),
    Conflicts,
    Lands
)]
#[case::cells_and_a_child_added(assert_unchanged_in(S, 0), add_child_under_s(), Conflicts, Lands)]
#[case::cells_and_a_rewrite_of_another_field(
    assert_unchanged_in(C, 0),
    replace(A, 0),
    Lands,
    Lands
)]
// Indices: segments may not describe one fragment twice.
#[case::segments_over_one_fragment(index_over(&[0]), index_over(&[0]), Conflicts, Conflicts)]
#[case::segments_over_different_fragments(index_over(&[0]), index_over(&[1]), Lands, Lands)]
#[case::a_segment_and_a_rewrite(index_over(&[0]), replace_c(0), Lands, Lands)]
// Indices: a segment cannot land after a rewrite of what it indexes; landing
// before it, the segment is pruned by it. Removals and overlays commute.
#[case::a_segment_and_a_rewrite_of_its_column(index_over(&[0]), replace(A, 0), Conflicts, Lands)]
#[case::a_segment_and_a_reencode_of_its_column(index_over(&[0]), reencode(A, 0), Conflicts, Lands)]
#[case::a_segment_and_a_rewrite_of_a_column_it_carries(
    index_of(segment_parts("idx", &[A], &[C], &[0])),
    replace_c(0),
    Conflicts,
    Lands
)]
#[case::a_segment_and_a_rewrite_beside_a_removal(
    index_over(&[0]),
    set(vec![
        Action::RemoveFragment(RemoveFragment::new(Ref::Committed(1))),
        Action::TombstoneFieldData(TombstoneFieldData::new(Ref::Committed(0), vec![FieldRef::Committed(FieldId::from(A))])),
    ]),
    Conflicts,
    Lands
)]
#[case::a_segment_over_a_struct_and_a_write_of_its_child(
    index_of(segment_parts("idx", &[S], &[], &[1])),
    write_into(1, S + 1),
    Conflicts,
    Lands
)]
#[case::a_segment_and_a_drop_of_its_column(
    index_over(&[0]),
    set(vec![Action::DropField(DropField::new(FieldRef::Committed(FieldId::from(A))))]),
    Conflicts,
    Lands
)]
#[case::a_segment_over_a_child_and_a_struct_drop(
    index_of(segment_parts("idx", &[S + 1], &[], &[0])),
    drop_s(),
    Conflicts,
    Lands
)]
#[case::a_segment_and_a_removal_of_its_fragment(index_over(&[0]), remove(0), Lands, Lands)]
#[case::a_segment_and_an_overlay_of_its_column(
    index_of(segment_parts("idx", &[C], &[], &[0])),
    overlay(0),
    Lands,
    Lands
)]
#[case::segments_of_different_indices(
    index_over(&[0]),
    index_of(segment_parts("other", &[A], &[], &[0])),
    Lands,
    Lands
)]
// String maps and bases, key by key.
#[case::one_config_key(config("k"), config("k"), Conflicts, Conflicts)]
#[case::different_config_keys(config("k"), config("j"), Lands, Lands)]
#[case::one_base_name(add_base("b", "s3://x"), add_base("b", "s3://y"), Conflicts, Conflicts)]
#[case::different_bases(add_base("b", "s3://x"), add_base("d", "s3://y"), Lands, Lands)]
// String maps, field metadata, and bases.
#[case::a_map_replaced_and_an_edit(replace_config("a"), config("k"), Conflicts, Lands)]
#[case::a_map_replaced_and_another_map_edited(
    replace_config("a"),
    table_metadata("k"),
    Lands,
    Lands
)]
#[case::a_field_metadata_edit_and_a_drop(field_metadata(C), drop_c(), Conflicts, Lands)]
#[case::a_field_metadata_edit_and_a_drop_of_another_field(
    field_metadata(C),
    set(vec![Action::DropField(DropField::new(FieldRef::Committed(FieldId::from(A))))]),
    Lands,
    Lands
)]
#[case::one_base_location(add_base("b", "s3://x"), add_base("d", "s3://x"), Conflicts, Conflicts)]
#[case::unnamed_bases_at_different_locations(
    add_unnamed_base("s3://x"),
    add_unnamed_base("s3://y"),
    Lands,
    Lands
)]
#[case::unnamed_bases_at_one_location(
    add_unnamed_base("s3://x"),
    add_unnamed_base("s3://x"),
    Conflicts,
    Conflicts
)]
// A reset that landed first leaves nothing of what was read; one landing
// second wins.
#[case::a_reset_and_an_append(reset(), append(), Lands, Conflicts)]
#[case::a_reset_and_a_rewrite(reset(), replace_c(0), Lands, Conflicts)]
// A reset preempts even what claims nothing.
#[case::a_reset_and_rows_moved_in(reset(), rows_moved_in(), Lands, Conflicts)]
#[case::a_reset_and_a_reservation(
    reset(),
    set(vec![Action::ReserveFragmentIds(ReserveFragmentIds::new(3))]),
    Lands,
    Conflicts
)]
#[case::two_resets(reset(), reset(), Conflicts, Conflicts)]
#[case::a_legacy_overwrite_and_an_append(
    Operation::Overwrite {
        fragments: vec![],
        schema: table().schema,
        config_upsert_values: None,
        initial_bases: None,
    },
    append(),
    Lands,
    Conflicts
)]
// Named operations: post-images are read whole.
#[case::a_legacy_delete_and_a_delete(legacy_delete(), delete_rows(0), Conflicts, Conflicts)]
#[case::a_legacy_delete_and_a_rewrite(legacy_delete(), replace_c(0), Conflicts, Lands)]
#[case::a_legacy_overlay_and_a_rewrite(legacy_overlay(), replace_c(0), Conflicts, Conflicts)]
#[case::a_legacy_update_and_a_rename(
    legacy_update(vec![restated_with_deletions()], vec![]),
    alter_c(|alter| alter.with_name("d")),
    Lands,
    Lands
)]
#[case::a_legacy_moving_update_and_a_rewrite(
    legacy_update(vec![restated_with_deletions()], vec![table().fragments[0].clone()]),
    replace_c(0),
    Conflicts,
    Conflicts
)]
#[case::a_projection_and_an_append(
    Operation::Project { schema: table().schema.project(&["a", "s"]).unwrap(), preserves_nullability: true },
    append(),
    Lands,
    Lands
)]
#[case::a_projection_and_a_schema_metadata_edit(
    Operation::Project { schema: table().schema.project(&["a", "s"]).unwrap(), preserves_nullability: true },
    schema_metadata("k"),
    Conflicts,
    Lands
)]
#[case::a_merge_and_an_append(
    Operation::Merge {
        fragments: table().fragments.as_ref().clone(),
        schema: table().schema,
        preserves_nullability: true,
    },
    append(),
    Conflicts,
    Lands
)]
#[case::a_merge_and_an_index(
    Operation::Merge {
        fragments: table().fragments.as_ref().clone(),
        schema: table().schema,
        preserves_nullability: true,
    },
    index_over(&[0]),
    Lands,
    Lands
)]
// A compaction carries the indices over the rows it moves through a remap
// computed when it read; a segment over them since is left stale.
#[case::a_compaction_and_a_segment_over_it(legacy_rewrite(0), index_over(&[0]), Conflicts, Lands)]
#[case::a_compaction_and_a_segment_elsewhere(legacy_rewrite(0), index_over(&[1]), Lands, Lands)]
#[case::a_compaction_and_a_rewrite_of_it(legacy_rewrite(0), replace_c(0), Conflicts, Conflicts)]
#[case::a_restore_and_a_schema_metadata_edit(
    Operation::Restore { version: 1 },
    schema_metadata("k"),
    Conflicts,
    Conflicts
)]
#[case::a_restore_and_a_table_metadata_edit(
    Operation::Restore { version: 1 },
    table_metadata("k"),
    Conflicts,
    Conflicts
)]
// An operation whose footprint cannot be stated conflicts with everything.
#[case::an_opaque_operation(Operation::UpdateMemWalState { compacted_sstables: vec![], dir_id: String::new() }, config("k"), Conflicts, Conflicts)]
fn test_pairs(
    #[case] ours: Operation,
    #[case] theirs: Operation,
    #[case] ours_over_theirs: Outcome,
    #[case] theirs_over_ours: Outcome,
) {
    // A MemWAL state update cannot be built without a MemWAL.
    if !matches!(ours, Operation::UpdateMemWalState { .. }) {
        assert_eq!(
            outcome(&theirs, &ours),
            theirs_over_ours,
            "theirs over ours"
        );
    }
    assert_eq!(
        outcome(&ours, &theirs),
        ours_over_theirs,
        "ours over theirs"
    );
}

#[rstest]
#[case::crossed(C, A, Lands)]
#[case::first_assertion(A, A, Conflicts)]
#[case::second_assertion(C, C, Conflicts)]
fn test_read_assertions_keep_their_fragment_and_field_pairs(
    #[case] first_field: i32,
    #[case] second_field: i32,
    #[case] expected: Outcome,
) {
    let reads = [(0, A), (1, C)].map(|(fragment_id, field)| {
        Action::AssertCellsUnchanged(
            AssertCellsUnchanged::try_new(
                vec![FieldRef::Committed(FieldId::from(field))],
                vec![RowSelection {
                    fragment_id,
                    rows: SelectedRows::Offsets(RoaringBitmap::from_iter([0])),
                }],
            )
            .unwrap(),
        )
    });
    let writes = [(0, first_field), (1, second_field)].map(|(fragment, field)| {
        Action::AddOverlays(AddOverlays::new_unchecked(
            Ref::Committed(fragment),
            vec![overlay_with_field(field, 0)],
        ))
    });
    assert_eq!(outcome(&set(reads.into()), &set(writes.into())), expected);
}

/// A legacy V1 file places columns by field position, so it cannot be adapted
/// to a drop and requires the fields it backs.
#[test]
fn test_a_new_v1_file_conflicts_with_a_drop_of_a_field_it_backs() {
    let v1_append = set(vec![
        new_fragment(true),
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Local(0),
                DataFile::new_unstarted("data/x.lance", ConcreteFileVersion::V1),
                vec![
                    FieldRef::Committed(FieldId::from(A)),
                    FieldRef::Committed(FieldId::from(C)),
                ],
                None,
                true,
            )
            .unwrap(),
        ),
    ]);

    assert_eq!(outcome(&v1_append, &drop_c()), Conflicts);
}

/// A file's path is relative to its base, so moving a column to another base
/// with the same path and column replaces its values.
#[test]
fn test_a_column_replacement_over_a_replacement_moving_it_to_another_base() {
    let mut read = table();
    for id in [1, 2] {
        read.base_paths.insert(
            id,
            BasePath::new(id, format!("s3://example/base{id}"), None, false),
        );
    }
    let mut fragments = read.fragments.as_ref().clone();
    fragments[0].files[1].base_id = Some(1);
    read.fragments = Arc::new(fragments);
    let mut moved = read.fragments[0].files[1].clone();
    moved.base_id = Some(2);
    let replacement = Operation::DataReplacement {
        replacements: vec![crate::transaction::DataReplacementGroup(0, moved)],
        data_change: true,
    };

    assert_eq!(outcome_at(&read, &replace_c(0), &replacement), Conflicts);
}

/// A stale append may write a struct packed without a child a merge added
/// under it since, whatever the child's nullability, and the rows would not
/// decode. A nullable column added at the top level leaves the rows' existing
/// columns as they were.
#[rstest]
#[case::a_nullable_child_under_the_struct(true, Conflicts)]
#[case::a_nullable_top_level_column(false, Lands)]
fn test_an_append_over_a_merge_adding_a_nullable_field(
    #[case] under_the_struct: bool,
    #[case] expected: Outcome,
) {
    let read = table();
    let added = ArrowField::new("y", DataType::Int32, true);
    let struct_children = std::iter::once(ArrowField::new("x", DataType::Int32, true))
        .chain(under_the_struct.then(|| added.clone()))
        .collect::<Vec<_>>();
    let mut fields = vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("c", DataType::Int32, true),
        ArrowField::new("s", DataType::Struct(Fields::from(struct_children)), true),
    ];
    if !under_the_struct {
        fields.push(added);
    }
    // Ids are assigned in pre-order, so the committed fields keep theirs and
    // `y` is minted after them.
    let schema = Schema::try_from(&ArrowSchema::new(fields)).unwrap();
    let merge = Operation::Merge {
        fragments: read.fragments.as_ref().clone(),
        schema,
        preserves_nullability: true,
    };

    assert_eq!(outcome(&append(), &merge), expected);
}

/// The verdict on `ours`, read at `read`, once each of `theirs` has
/// committed over the one before it. Each is planned against the manifest it
/// lands on, as a writer that read it would.
fn verdict_over(
    read: &Manifest,
    ours: &Operation,
    theirs: &[fn(&Manifest) -> Operation],
) -> Verdict {
    let mut latest = read.clone();
    let mut committed = vec![];
    for plan in theirs {
        let transaction = Transaction::new(latest.version, plan(&latest), None);
        latest = transaction
            .build_manifest(Some(&latest), vec![], "tx.txn", &default_build_config())
            .unwrap_or_else(|error| panic!("{transaction:?} does not apply: {error}"))
            .0;
        committed.push(Footprint::of(&transaction, read));
    }
    let pending = Footprint::of(&Transaction::new(read.version, ours.clone(), None), read);
    pending.check(&Window::new(read, &latest, committed))
}

/// A legacy merge adding a nullable column `d` with the next free id, as
/// `add_columns` does.
fn legacy_add_d(at: &Manifest) -> Operation {
    let mut schema = at.schema.clone();
    let mut added = added_field("d", true);
    added.id = FieldId::from(at.max_field_id().get() + 1);
    schema.fields.push(added);
    Operation::Merge {
        fragments: at.fragments.as_ref().clone(),
        schema,
        preserves_nullability: true,
    }
}

/// A legacy projection dropping `c`, as `drop_columns` does.
fn legacy_drop_c(at: &Manifest) -> Operation {
    let kept: Vec<&str> = at
        .schema
        .fields
        .iter()
        .map(|field| field.name.as_str())
        .filter(|name| *name != "c")
        .collect();
    Operation::Project {
        schema: at.schema.project(&kept).unwrap(),
        preserves_nullability: true,
    }
}

/// A plain drop is adapted to, not taken for a cast, whatever else the window
/// holds. Committed footprints are stated against what the pending
/// transaction read, so a column added earlier in the window shows in a later
/// legacy commit's schema too; it is not that commit's own. A column an
/// action set added has no id to tell it by, so a legacy drop after one is
/// still taken for a cast, which fails safe.
#[rstest]
#[case::a_drop_then_a_legacy_add(&[|_: &Manifest| drop_c(), legacy_add_d], Lands)]
#[case::a_legacy_add_then_a_legacy_drop(&[legacy_add_d, legacy_drop_c], Lands)]
#[case::a_legacy_add_then_an_action_drop(&[legacy_add_d, |_: &Manifest| drop_c()], Lands)]
#[case::an_action_add_then_a_legacy_drop(&[|_: &Manifest| add_column(true), legacy_drop_c], Conflicts)]
fn test_an_append_over_a_drop_and_an_add(
    #[case] theirs: &[fn(&Manifest) -> Operation],
    #[case] expected: Outcome,
) {
    let verdict = verdict_over(&table(), &append(), theirs);
    let outcome = match verdict {
        Verdict::Compatible(_) => Lands,
        Verdict::Conflict(_) => Conflicts,
    };
    assert_eq!(outcome, expected);
}

/// A field added after a drop may reuse the dropped field's id, so the
/// pending set is told what was dropped by the commits that dropped it, not
/// by which ids the latest schema lacks.
#[test]
fn test_a_compatible_verdict_names_a_dropped_field_whose_id_was_reused() {
    let add_reusing_c = |at: &Manifest| {
        let mut schema = at.schema.clone();
        let mut added = added_field("y", true);
        added.id = FieldId::from(C);
        schema.fields.push(added);
        Operation::Merge {
            fragments: at.fragments.as_ref().clone(),
            schema,
            preserves_nullability: true,
        }
    };
    let verdict = verdict_over(&table(), &append(), &[legacy_drop_c, add_reusing_c]);
    let Verdict::Compatible(rebase) = verdict else {
        panic!("{verdict:?}");
    };
    assert_eq!(rebase.dropped_fields, HashSet::from([FieldId::from(C)]));
}

/// Row ids a named operation's new fragments arrive carrying are claimed as
/// an `AddFragment`'s are: two writers that spend the same reserved ids would
/// leave one row id live in two fragments. Ids that do not decode, or that
/// live in a row id column, claim everything.
#[rstest]
#[case::the_same_ids(10..15, Conflicts)]
#[case::overlapping_ids(14..19, Conflicts)]
#[case::other_ids(15..20, Lands)]
fn test_named_new_fragments_claim_their_row_ids(
    #[values(
        |fragment| Operation::Append { fragments: vec![fragment] },
        |fragment| legacy_update(vec![], vec![fragment]),
        |fragment| Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: table().fragments.as_ref().clone(),
                new_fragments: vec![fragment],
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        }
    )]
    named_operation: fn(Fragment) -> Operation,
    #[case] action_ids: std::ops::Range<u64>,
    #[case] expected: Outcome,
) {
    let inline = |ids: std::ops::Range<u64>| RowIdMeta::Inline(write_row_ids(&ids.into()).into());
    let mut actions = append_actions();
    actions[0] = Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
        id: Ref::Local(0),
        physical_rows: 5,
        row_id_meta: Some(inline(action_ids)),
        last_updated_at_version_meta: None,
        created_at_version_meta: None,
        clustering_id: None,
        metadata: Default::default(),
        data_change: true,
    }));
    let action_set = set(actions);
    let named = |row_id_meta: RowIdMeta| {
        let mut fragment = table().fragments[0].clone();
        fragment.id = 7;
        fragment.row_id_meta = Some(row_id_meta);
        named_operation(fragment)
    };
    let window_outcome = |ours: &Operation, theirs: &Operation| {
        // Applying stable row ids needs a table that keeps them, so the
        // window is the read manifest itself: only the footprints decide.
        let read = table();
        let pending = Footprint::of(&Transaction::new(read.version, ours.clone(), None), &read);
        let committed = Footprint::of(&Transaction::new(read.version, theirs.clone(), None), &read);
        match pending.check(&Window::new(&read, &read, vec![committed])) {
            Verdict::Compatible(_) => Lands,
            Verdict::Conflict(_) => Conflicts,
        }
    };

    let reserved = named(inline(10..15));
    assert_eq!(window_outcome(&action_set, &reserved), expected);
    assert_eq!(window_outcome(&reserved, &action_set), expected);

    let undecodable = named(RowIdMeta::Inline(vec![0xff; 3].into()));
    assert_eq!(window_outcome(&action_set, &undecodable), Conflicts);
    assert_eq!(window_outcome(&undecodable, &action_set), Conflicts);

    let in_a_column = named(RowIdMeta::Column);
    assert_eq!(window_outcome(&action_set, &in_a_column), Conflicts);
    assert_eq!(window_outcome(&in_a_column, &action_set), Conflicts);
}

/// Row ids supplied twice collide whatever fragments carry them. A reserved
/// fragment id claimed twice is left to apply, which rejects an id in use.
#[test]
fn test_reserved_row_ids_are_claimed_once() {
    let read = table();
    let supplying = |ids: &RoaringTreemap| {
        let mut footprint = Footprint::default();
        footprint.supply_row_ids(ids);
        footprint
    };
    let window = Window::new(
        &read,
        &read,
        vec![supplying(&RoaringTreemap::from_iter([1u64, 2]))],
    );
    assert!(matches!(
        supplying(&RoaringTreemap::from_iter([2u64, 3])).check(&window),
        Verdict::Conflict(_)
    ));
    assert!(matches!(
        supplying(&RoaringTreemap::from_iter([3u64])).check(&window),
        Verdict::Compatible(_)
    ));
}

/// Deletions cleared since, which only a named operation restating the
/// fragment can do, conflict with deletions added.
#[test]
fn test_cleared_deletions_do_not_merge() {
    let mut read = table();
    let mut fragments = read.fragments.as_ref().clone();
    fragments[0].deletion_file = Some(deletion_file(1));
    read.fragments = Arc::new(fragments);
    let mut cleared = read.fragments[0].clone();
    cleared.deletion_file = None;
    let clear = Operation::Delete {
        updated_fragments: vec![cleared],
        deleted_fragment_ids: vec![],
        predicate: String::new(),
    };
    let add = set(vec![Action::SetDeletionFile(
        SetDeletionFile::try_new_unchecked(Ref::Committed(0), deletion_file(2), None, true)
            .unwrap(),
    )]);

    assert_eq!(outcome_at(&read, &add, &clear), Conflicts);
}

/// The window is checked as one change of state: a pending transaction is
/// held to what the last manifest differs in from the one it read, plus every
/// committed transaction's facts, whatever order they landed in.
#[test]
fn test_a_window_of_several_commits() {
    let read = table();
    let commit = |before: &Manifest, operation: &Operation| {
        let transaction = Transaction::new(before.version, operation.clone(), None);
        let (after, _) = transaction
            .build_manifest(Some(before), vec![], "tx.txn", &default_build_config())
            .unwrap();
        (Footprint::of(&transaction, before), after)
    };
    let (rewrite, after_rewrite) = commit(&read, &replace_c(1));
    let (appended, latest) = commit(&after_rewrite, &append());
    let window = Window::new(&read, &latest, vec![rewrite, appended]);
    let pending = |operation: &Operation| {
        Footprint::of(
            &Transaction::new(read.version, operation.clone(), None),
            &read,
        )
        .check(&window)
    };

    assert!(matches!(pending(&replace_c(0)), Verdict::Compatible(_)));
    assert!(matches!(pending(&replace_c(1)), Verdict::Conflict(_)));
    // The append is a fact of the window, not of the latest manifest alone.
    assert!(matches!(
        pending(&alter_c(|alter| alter.with_nullable(false))),
        Verdict::Conflict(_)
    ));
}

/// The check looks up only the fragments the transactions touch: the same
/// pending transaction over the same concurrent appends does the same work on
/// a table a hundred times larger.
#[rstest]
#[case::a_delete(delete_rows(1))]
#[case::a_rewrite(replace_c(1))]
#[case::an_index_segment(index_over(&[0, 1]))]
fn test_the_check_follows_what_is_touched_not_the_table(#[case] pending: Operation) {
    const CONCURRENT_APPENDS: u64 = 10;
    let check = |fragments: u64| {
        let template = table().fragments[0].clone();
        let fragment = |id: u64| Fragment {
            id,
            ..template.clone()
        };
        let mut read = table();
        read.fragments = Arc::new((0..fragments).map(fragment).collect());
        let mut latest = read.clone();
        latest.version += CONCURRENT_APPENDS;
        Arc::make_mut(&mut latest.fragments)
            .extend((fragments..fragments + CONCURRENT_APPENDS).map(fragment));
        let committed = (0..CONCURRENT_APPENDS)
            .map(|_| Footprint::of(&Transaction::new(read.version, append(), None), &read))
            .collect();
        let window = Window::new(&read, &latest, committed);
        let footprint = Footprint::of(
            &Transaction::new(read.version, pending.clone(), None),
            &read,
        );
        let verdict = matches!(footprint.check(&window), Verdict::Compatible(_));
        (verdict, window.fragment_lookups())
    };

    let (small, large) = (check(1_000), check(100_000));
    assert!(small.1 > 0, "the check looked up no fragment");
    assert_eq!(small, large);
}

/// What only the committed transactions can say, with no change of state to
/// look at.
#[rstest]
#[case::one_segment_removed_twice(
    vec![remove_segment(SEGMENT)],
    vec![remove_segment(SEGMENT)],
    true
)]
#[case::different_segments_removed(
    vec![remove_segment(SEGMENT)],
    vec![remove_segment(Uuid::nil())],
    false
)]
#[case::an_index_dropped_and_built(vec![drop_index("idx")], index_actions(&[1]), true)]
#[case::an_index_dropped_and_another_built(vec![drop_index("other")], index_actions(&[1]), false)]
#[case::memwal_progress_recorded_twice(
    vec![compacted_sstables()],
    vec![compacted_sstables()],
    true
)]
// A compaction's rows were already in the table.
#[case::an_assertion_and_a_compaction(
    vec![key_assertion(&[1])],
    vec![new_fragment(false)],
    false
)]
#[case::assertions_over_different_key_columns(
    vec![key_assertion(&[1])],
    {
        let mut actions = append_actions();
        actions.push(Action::AssertUniqueKeys(
            AssertUniqueKeys::try_new_unchecked(
                vec![FieldRef::Committed(FieldId::from(C))],
                KeyExistenceFilter {
                    field_ids: vec![FieldId::from(C)],
                    filter: FilterType::ExactSet([2].into_iter().collect()),
                },
            )
            .unwrap(),
        ));
        actions
    },
    true
)]
#[case::one_segment_adjusted_twice(
    vec![adjust(SEGMENT, "idx", &[1], &[0])],
    vec![adjust(SEGMENT, "idx", &[], &[0])],
    true
)]
#[case::different_segments_adjusted(
    vec![adjust(SEGMENT, "idx", &[1], &[0])],
    vec![adjust(Uuid::nil(), "idx", &[], &[0])],
    false
)]
#[case::a_widening_onto_a_fragment_a_segment_covers(
    vec![adjust(SEGMENT, "idx", &[0], &[1])],
    index_actions(&[0]),
    true
)]
#[case::a_widening_onto_another_fragment(
    vec![adjust(SEGMENT, "idx", &[0], &[1])],
    index_actions(&[1]),
    false
)]
#[case::a_widening_of_another_index(
    vec![adjust(SEGMENT, "other", &[0], &[1])],
    index_actions(&[0]),
    false
)]
// Coverage given up cannot collide with coverage taken on.
#[case::coverage_given_up(vec![adjust(SEGMENT, "idx", &[], &[0])], index_actions(&[0]), false)]
#[case::a_segment_removed_and_its_index_built(vec![remove_segment(SEGMENT)], index_actions(&[0]), false)]
#[case::an_index_built_and_a_segment_of_it_removed(index_actions(&[0]), vec![remove_segment(SEGMENT)], false)]
#[case::an_index_built_and_dropped(index_actions(&[1]), vec![drop_index("idx")], true)]
#[case::an_index_dropped_twice(vec![drop_index("idx")], vec![drop_index("idx")], true)]
#[case::an_index_dropped_and_an_append(vec![drop_index("idx")], append_actions(), false)]
// Segment-level maintenance beside a writer indexing what it appends.
#[case::an_optimize_and_an_append_indexed(optimize(), append_indexed(), false)]
#[case::an_append_indexed_and_an_optimize(append_indexed(), optimize(), false)]
// The MemWAL index is one entry: recording progress rewrites all of it.
#[case::memwal_progress_and_a_memwal_rebuild(
    vec![compacted_sstables()],
    vec![memwal_segment()],
    true
)]
#[case::a_memwal_rebuild_and_memwal_progress(
    vec![memwal_segment()],
    vec![compacted_sstables()],
    true
)]
#[case::memwal_progress_and_an_ordinary_index(vec![compacted_sstables()], index_actions(&[0]), false)]
#[case::an_ordinary_index_and_memwal_progress(index_actions(&[0]), vec![compacted_sstables()], false)]
// A key column the transaction mints is no concurrent writer's to insert into.
#[case::assertions_over_minted_key_columns(
    keyed_insert(&[(FieldRef::Local(3), &[1, 2])]),
    keyed_insert(&[(FieldRef::Local(3), &[2, 3])]),
    false
)]
#[case::an_assertion_over_a_minted_key_column_and_an_append(
    keyed_insert(&[(FieldRef::Local(3), &[1])]),
    append_actions(),
    false
)]
// Each assertion is matched by its key columns.
#[case::assertions_disjoint_on_each_key(
    keyed_insert(&[(FieldRef::Committed(FieldId::from(A)), &[1]), (FieldRef::Committed(FieldId::from(C)), &[5])]),
    keyed_insert(&[(FieldRef::Committed(FieldId::from(A)), &[2]), (FieldRef::Committed(FieldId::from(C)), &[6])]),
    false
)]
#[case::assertions_overlapping_on_the_second_key(
    keyed_insert(&[(FieldRef::Committed(FieldId::from(A)), &[1]), (FieldRef::Committed(FieldId::from(C)), &[5])]),
    keyed_insert(&[(FieldRef::Committed(FieldId::from(A)), &[2]), (FieldRef::Committed(FieldId::from(C)), &[5])]),
    true
)]
#[case::an_insert_silent_on_the_second_key(
    keyed_insert(&[(FieldRef::Committed(FieldId::from(A)), &[1]), (FieldRef::Committed(FieldId::from(C)), &[5])]),
    keyed_insert(&[(FieldRef::Committed(FieldId::from(A)), &[2])]),
    true
)]
#[case::an_assertion_and_an_overlay_of_its_key_column(
    keyed_insert(&[(FieldRef::Committed(FieldId::from(A)), &[1])]),
    vec![Action::AddOverlays(AddOverlays::new_unchecked(Ref::Committed(0), vec![overlay_with_field(A, 0)]))],
    true
)]
#[case::an_assertion_and_an_overlay_of_another_column(
    keyed_insert(&[(FieldRef::Committed(FieldId::from(A)), &[1])]),
    vec![Action::AddOverlays(AddOverlays::new_unchecked(Ref::Committed(0), vec![overlay_with_field(C, 0)]))],
    false
)]
#[case::assertions_with_incomparable_filters(bloom_insert(100), bloom_insert(200), true)]
// Spilled row ids cannot be read, so the footprint is opaque rather than
// claiming nothing (https://github.com/lance-format/lance/issues/11276).
#[case::spilled_row_ids_and_an_append(
    vec![new_fragment_with_row_ids(RowIdMeta::Column)],
    append_actions(),
    true
)]
#[case::an_append_and_spilled_row_ids(
    append_actions(),
    vec![new_fragment_with_row_ids(RowIdMeta::Column)],
    true
)]
// Inline ids stay an exact claim, so disjoint ranges still do not collide.
#[case::disjoint_inline_row_ids(
    vec![new_fragment_with_row_ids(inline_row_ids(0))],
    vec![new_fragment_with_row_ids(inline_row_ids(10))],
    false
)]
#[case::overlapping_inline_row_ids(
    vec![new_fragment_with_row_ids(inline_row_ids(0))],
    vec![new_fragment_with_row_ids(inline_row_ids(2))],
    true
)]
fn test_facts(#[case] ours: Vec<Action>, #[case] theirs: Vec<Action>, #[case] conflicts: bool) {
    let read = table();
    let committed = |actions: Vec<Action>| match set(actions) {
        Operation::CompositeOperation(set) => Footprint::from(&set),
        _ => unreachable!(),
    };
    let window = Window::new(&read, &read, vec![committed(theirs)]);
    assert_eq!(
        matches!(committed(ours).check(&window), Verdict::Conflict(_)),
        conflicts
    );
}

/// A compaction carries along the indices it finds at apply through a remap
/// computed when it read. Only coverage added since is left stale; an index
/// dropped or rewritten without new coverage leaves nothing stale to carry.
#[rstest]
#[case::a_segment_over_it(index_actions(&[0]), true)]
#[case::a_segment_elsewhere(index_actions(&[1]), false)]
#[case::an_index_dropped(vec![drop_index("idx")], false)]
#[case::memwal_progress(vec![compacted_sstables()], false)]
fn test_a_compaction_over_index_writes(#[case] theirs: Vec<Action>, #[case] conflicts: bool) {
    let read = table();
    let Operation::CompositeOperation(theirs) = set(theirs) else {
        unreachable!()
    };
    let window = Window::new(&read, &read, vec![Footprint::from(&theirs)]);
    let ours = Footprint::of(
        &Transaction::new(read.version, legacy_rewrite(0), None),
        &read,
    );
    assert_eq!(
        matches!(ours.check(&window), Verdict::Conflict(_)),
        conflicts
    );
}

/// What a named operation does to an index beside its rows collides as the
/// action that does the same would.
#[rstest]
#[case::memwal_progress_recorded_twice(
    legacy_update_compacting_a_memwal(),
    set(vec![compacted_sstables()]),
    Conflicts
)]
#[case::a_segment_remapped_and_removed(
    legacy_rewrite_remapping(SEGMENT),
    set(vec![remove_segment(SEGMENT)]),
    Conflicts
)]
// Coverage added since is left stale by the remap. The other way round, the
// segment reaches the moved rows through the fragment reuse history.
#[case::a_compaction_and_an_index_over_it(legacy_rewrite(0), legacy_create_index(), Lands)]
fn test_named_operations_over_index_writes(
    #[case] ours: Operation,
    #[case] theirs: Operation,
    #[case] theirs_over_ours: Outcome,
) {
    assert_eq!(by_footprints(&ours, &theirs), Conflicts);
    assert_eq!(by_footprints(&theirs, &ours), theirs_over_ours);
}

fn legacy_update_compacting_a_memwal() -> Operation {
    let mut operation = legacy_update(vec![], vec![]);
    if let Operation::Update {
        compacted_sstables, ..
    } = &mut operation
    {
        *compacted_sstables = vec![CompactedSsTable::new(Uuid::nil(), 1)];
    }
    operation
}

/// A legacy compaction of fragment 0 that replaces the index segment `old_id`.
fn legacy_rewrite_remapping(old_id: Uuid) -> Operation {
    let mut operation = legacy_rewrite(0);
    if let Operation::Rewrite {
        rewritten_indices, ..
    } = &mut operation
    {
        *rewritten_indices = vec![RewrittenIndex {
            old_id,
            new_id: Uuid::nil(),
            new_index_details: Default::default(),
            new_index_version: 1,
            new_index_files: None,
            new_minor_version: None,
        }];
    }
    operation
}

/// A legacy index over `a` in fragment 0.
fn legacy_create_index() -> Operation {
    Operation::CreateIndex {
        new_indices: vec![sample_index_metadata("idx")],
        removed_indices: vec![],
    }
}

/// A struct made non-nullable holds only if no values were written for it or,
/// through it, for a child, which may null the struct's rows. Values for an
/// unrelated field leave it valid.
#[rstest]
#[case::a_child_written(S + 1, Conflicts)]
#[case::an_unrelated_field_written(A, Lands)]
fn test_a_struct_tightening_over_a_write(#[case] written: i32, #[case] expected: Outcome) {
    let tighten_s = set(vec![Action::AlterField(
        AlterField::new(FieldRef::Committed(FieldId::from(S))).with_nullable(false),
    )]);
    let write = set(vec![Action::AddDataFile(
        AddDataFile::try_new_unchecked(
            Ref::Committed(1),
            unbound(field_file("written-1", written)),
            vec![FieldRef::Committed(FieldId::from(written))],
            None,
            true,
        )
        .unwrap(),
    )]);
    assert_eq!(by_footprints(&tighten_s, &write), expected);
}

/// The verdict on `ours` landing over `theirs`, both read at [`table`], from
/// footprints alone, for a committed operation [`table`] cannot apply.
fn by_footprints(ours: &Operation, theirs: &Operation) -> Outcome {
    let read = table();
    let pending = Footprint::of(&Transaction::new(read.version, ours.clone(), None), &read);
    let committed = Footprint::of(&Transaction::new(read.version, theirs.clone(), None), &read);
    match pending.check(&Window::new(&read, &read, vec![committed])) {
        Verdict::Compatible(_) => Lands,
        Verdict::Conflict(_) => Conflicts,
    }
}

/// A cast replaces a field by one of the same name with a new id. A writer
/// that bound the old id in a fragment of its own would have its values read
/// back as null under the new one, so it conflicts rather than being adapted
/// as it is to a plain drop, whichever form the cast and the write take.
#[rstest]
#[case::an_action_append_over_a_legacy_cast(append(), legacy_cast_c(), Conflicts)]
#[case::an_action_append_over_a_legacy_cast_and_rename(append(), legacy_cast_c_to("d"), Conflicts)]
#[case::an_action_append_over_an_action_cast(append(), action_cast_c(), Conflicts)]
#[case::a_named_append_over_an_action_cast(named_append(), action_cast_c(), Conflicts)]
#[case::an_action_append_over_a_drop(append(), drop_c(), Lands)]
fn test_a_write_into_a_new_fragment_over_a_cast(
    #[case] ours: Operation,
    #[case] theirs: Operation,
    #[case] expected: Outcome,
) {
    assert_eq!(outcome(&ours, &theirs), expected);
}

/// A MemWAL attached or advanced holds rows matched to fields by id and
/// definition as it read them, so it cannot land over a field removed or
/// redefined since. A column added redefines nothing, nor does a child added
/// under a struct: a row written without it reads it back as null. The other
/// way round the footprint lets the change land: the manifest build refuses the
/// ones a MemWAL cannot take.
#[rstest]
#[case::a_legacy_cast(legacy_cast_c(), Conflicts)]
#[case::a_legacy_drop(legacy_drop_c(&table()), Conflicts)]
#[case::an_action_cast(action_cast_c(), Conflicts)]
#[case::an_action_drop(drop_c(), Conflicts)]
#[case::an_action_rename(alter_c(|alter| alter.with_name("d")), Conflicts)]
#[case::an_action_add(add_column(true), Lands)]
#[case::an_action_child_add(add_child_under_s(), Lands)]
fn test_a_memwal_over_a_schema_change(
    #[case] change: Operation,
    #[case] expected: Outcome,
    #[values(memwal_segment(), compacted_sstables())] memwal: Action,
) {
    let memwal = set(vec![memwal]);
    assert_eq!(by_footprints(&memwal, &change), expected);
    assert_eq!(by_footprints(&change, &memwal), Lands);
}

/// `c` replaced by a nullable field of the same name and a new id, as a
/// legacy merge casting it installs.
fn legacy_cast_c() -> Operation {
    legacy_cast_c_to("c")
}

/// `c` replaced by a nullable field named `name` with a new id, as a legacy
/// merge casting and renaming it installs.
fn legacy_cast_c_to(name: &str) -> Operation {
    let read = table();
    let mut schema = read.schema.clone();
    let field = schema.mut_field_by_id(C).unwrap();
    field.id = FieldId::from(read.schema.max_field_id().unwrap().get() + 1);
    field.name = name.to_string();
    let fragments = read
        .fragments
        .iter()
        .map(|fragment| {
            let mut fragment = fragment.clone();
            fragment
                .files
                .retain(|file| file.fields.as_ref() != [FieldId::from(C)]);
            fragment
        })
        .collect();
    Operation::Merge {
        fragments,
        schema,
        preserves_nullability: true,
    }
}

fn action_cast_c() -> Operation {
    set(vec![
        Action::DropField(DropField::new(FieldRef::Committed(FieldId::from(C)))),
        Action::AddField(AddField::new(0, added_field("c", true))),
    ])
}

/// A named append of one fragment backing `a` and `c`.
fn named_append() -> Operation {
    let mut fragment = table().fragments[0].clone();
    fragment.id = 7;
    Operation::Append {
        fragments: vec![fragment],
    }
}

fn compacted_sstables() -> Action {
    Action::UpdateCompactedSsTables(
        UpdateCompactedSsTables::try_new_unchecked(vec![CompactedSsTable::new(Uuid::nil(), 1)])
            .unwrap(),
    )
}

const SEGMENT: Uuid = Uuid::from_u128(7);

fn remove_segment(uuid: Uuid) -> Action {
    Action::RemoveIndexSegment(RemoveIndexSegment::try_new(uuid, "idx").unwrap())
}

fn drop_index(name: &str) -> Action {
    Action::DropIndex(DropIndex::try_new(name).unwrap())
}

fn index_actions(fragments: &[u64]) -> Vec<Action> {
    match index_over(fragments) {
        Operation::CompositeOperation(set) => set.iter_actions().cloned().collect(),
        _ => unreachable!(),
    }
}

/// Row ids are claimed as exact sets, not ranges: two supplies whose ids
/// interleave do not collide.
#[test]
fn test_interleaved_row_ids_do_not_collide() {
    let read = table();
    let supplying = |ids: &[u64]| {
        let mut footprint = Footprint::default();
        footprint.supply_row_ids(&ids.iter().copied().collect());
        footprint
    };
    let window = Window::new(&read, &read, vec![supplying(&[10, 30])]);
    assert!(matches!(
        supplying(&[20, 40]).check(&window),
        Verdict::Compatible(_)
    ));
}

/// A widening cannot land after a rewrite of a keyed or carried column, nor
/// over a fragment removed since; an overlay is masked by the read path
/// instead. Landing first, a widening leaves the fragments as they were.
#[rstest]
#[case::a_keyed_column_rewritten(replace(A, 0), Conflicts)]
#[case::a_carried_column_rewritten(replace_c(0), Conflicts)]
#[case::an_unrelated_column_rewritten(replace(A, 1), Lands)]
#[case::the_fragment_removed(remove(0), Conflicts)]
#[case::an_overlay(overlay(0), Lands)]
fn test_a_widening_over_a_change_to_what_it_covers(
    #[case] theirs: Operation,
    #[case] expected: Outcome,
) {
    let widen = set(vec![widening(&[A], &[C], 0)]);
    assert_eq!(outcome(&widen, &theirs), expected);
    assert_eq!(by_footprints(&theirs, &widen), Lands);
}

/// A child made non-nullable holds only if no values were written for it or
/// the struct it is in, which may null it.
#[test]
fn test_a_child_tightening_over_a_write_of_its_struct() {
    let tighten_x = set(vec![Action::AlterField(
        AlterField::new(FieldRef::Committed(FieldId::from(S + 1))).with_nullable(false),
    )]);
    assert_eq!(by_footprints(&tighten_x, &write_into(1, S)), Conflicts);
}

/// A fragment compacted by two writers is moved twice; compactions of
/// different fragments land.
#[test]
fn test_two_compactions() {
    assert_eq!(outcome(&compaction(0), &compaction(0)), Conflicts);
    assert_eq!(outcome(&compaction(0), &compaction(1)), Lands);
}

/// A refresh restamps rows that must still be there; a removal discards
/// restamped row versions along with the rows.
#[test]
fn test_a_refresh_and_a_removal() {
    let refresh = set(vec![crate::transaction::action::test_support::refresh(&[
        0,
    ])]);
    assert_eq!(outcome(&refresh, &remove(0)), Conflicts);
    assert_eq!(by_footprints(&remove(0), &refresh), Lands);
}

/// A compaction carries the row versions it read, so it cannot land over a
/// restamp of the rows it moves, and a restamp cannot land on rows moved away.
/// A restamp needs stable row ids, which [`table`] lacks.
#[test]
fn test_a_compaction_and_a_refresh() {
    let read = frag_reuse::table(2, true);
    let compaction = set(frag_reuse::compaction(&[0], 0, true, None));
    let refresh = set(vec![refresh(&[0])]);
    assert_eq!(outcome_at(&read, &compaction, &refresh), Conflicts);
    assert_eq!(outcome_at(&read, &refresh, &compaction), Conflicts);
}

/// A legacy update restates the fragment it deletes from, row versions
/// included, so landing over a restamp would revert it.
#[test]
fn test_a_legacy_update_over_a_refresh() {
    let read = frag_reuse::table(2, true);
    let mut updated = read.fragments[0].clone();
    updated.deletion_file = Some(deletion_file(1));
    let update = legacy_update(vec![updated], vec![]);
    let refresh = set(vec![refresh(&[0])]);
    assert_eq!(outcome_at(&read, &update, &refresh), Conflicts);
}

/// Fragment 0's overlay over `a` and `c` outlives a drop of `c`, tombstoned;
/// a compaction moving the fragment out carries it as it was, so the two
/// land.
#[test]
fn test_a_compaction_over_a_drop_of_an_overlaid_field() {
    let mut read = table();
    let mut fragments = read.fragments.as_ref().clone();
    let mut overlay = overlay_with_field(A, 1);
    overlay.data_file.fields = vec![FieldId::from(A), FieldId::from(C)].into();
    overlay.data_file.column_indices = vec![0, 1].into();
    fragments[0].overlays = vec![overlay];
    read.fragments = Arc::new(fragments);

    let move_out = set(vec![Action::RemoveFragment(RemoveFragment::new_unchecked(
        Ref::Committed(0),
        false,
    ))]);
    assert_eq!(outcome_at(&read, &move_out, &drop_c()), Lands);
}

/// A merge that drops an overlay of `c` changes its values, as one adding it
/// does.
#[test]
fn test_a_cast_over_a_merge_removing_an_overlay() {
    let mut read = table();
    let mut fragments = read.fragments.as_ref().clone();
    fragments[0].overlays = vec![overlay_with_field(C, 0)];
    read.fragments = Arc::new(fragments.clone());

    fragments[0].overlays.clear();
    let merge = Operation::Merge {
        fragments,
        schema: read.schema.clone(),
        preserves_nullability: true,
    };
    assert_eq!(outcome_at(&read, &action_cast_c(), &merge), Conflicts);
}

fn schema_metadata(key: &str) -> Operation {
    set(vec![Action::ConfigUpdate(
        ConfigUpdate::default().with_schema_metadata(UpdateMap {
            update_entries: vec![UpdateMapEntry::from((key, Some("v")))],
            replace: false,
        }),
    )])
}

fn table_metadata(key: &str) -> Operation {
    set(vec![Action::ConfigUpdate(
        ConfigUpdate::default().with_table_metadata(UpdateMap {
            update_entries: vec![UpdateMapEntry::from((key, Some("v")))],
            replace: false,
        }),
    )])
}

/// The dataset config replaced by one holding only `key`.
fn replace_config(key: &str) -> Operation {
    set(vec![Action::ConfigUpdate(
        ConfigUpdate::default().with_config(UpdateMap {
            update_entries: vec![UpdateMapEntry::from((key, Some("v")))],
            replace: true,
        }),
    )])
}

fn field_metadata(field: i32) -> Operation {
    set(vec![Action::ConfigUpdate(
        ConfigUpdate::default().with_field_metadata(
            FieldRef::Committed(FieldId::from(field)),
            UpdateMap {
                update_entries: vec![UpdateMapEntry::from(("comment", Some("v")))],
                replace: false,
            },
        ),
    )])
}

fn add_unnamed_base(path: &str) -> Operation {
    set(vec![Action::AddBase(AddBase::new(
        0,
        BasePath::new(0, path.into(), None, false),
    ))])
}

/// A new fragment with one file binding `fields`.
fn append_of(fields: &[i32]) -> Operation {
    set(vec![
        new_fragment(true),
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Local(0),
                DataFile {
                    column_indices: (0..).take(fields.len()).collect(),
                    ..unbound(field_file("new", A))
                },
                fields
                    .iter()
                    .copied()
                    .map(|id| FieldRef::Committed(FieldId::from(id)))
                    .collect(),
                None,
                true,
            )
            .unwrap(),
        ),
    ])
}

/// New values for `field`, unbacked in `fragment`, written there.
fn write_into(fragment: u64, field: i32) -> Operation {
    set(vec![Action::AddDataFile(
        AddDataFile::try_new_unchecked(
            Ref::Committed(fragment),
            unbound(field_file(&format!("written-{fragment}"), field)),
            vec![FieldRef::Committed(FieldId::from(field))],
            None,
            true,
        )
        .unwrap(),
    )])
}

/// `field`'s data in `fragment` re-encoded, its values unchanged.
fn reencode(field: i32, fragment: u64) -> Operation {
    set(vec![
        Action::TombstoneFieldData(TombstoneFieldData::new_unchecked(
            Ref::Committed(fragment),
            vec![FieldRef::Committed(FieldId::from(field))],
            false,
        )),
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Committed(fragment),
                unbound(field_file(&format!("{field}-reencoded-{fragment}"), field)),
                vec![FieldRef::Committed(FieldId::from(field))],
                None,
                false,
            )
            .unwrap(),
        ),
    ])
}

/// `UPDATE t SET written = read` in fragment 0: the read column's cells are
/// asserted unchanged.
fn set_from(written: i32, read: i32) -> Operation {
    let Operation::CompositeOperation(rewrite) = replace(written, 0) else {
        unreachable!()
    };
    let mut actions: Vec<Action> = rewrite.iter_actions().cloned().collect();
    actions.push(Action::AssertCellsUnchanged(
        AssertCellsUnchanged::try_new(
            vec![FieldRef::Committed(FieldId::from(read))],
            vec![RowSelection {
                fragment_id: 0,
                rows: SelectedRows::Full,
            }],
        )
        .unwrap(),
    ));
    set(actions)
}

/// An overlay of `c` in `fragment`, then `c` rewritten there in the same set.
fn materialize_c(fragment: u64) -> Operation {
    let Operation::CompositeOperation(rewrite) = replace_c(fragment) else {
        unreachable!()
    };
    let mut actions = vec![Action::AddOverlays(AddOverlays::new_unchecked(
        Ref::Committed(fragment),
        vec![overlay_with_field(C, 0)],
    ))];
    actions.extend(rewrite.iter_actions().cloned());
    set(actions)
}

/// An overlay over `c` and a tombstoned column, which holds nothing a reader
/// sees.
fn partly_tombstoned_overlay(fragment: u64) -> Operation {
    let mut overlay = overlay_with_field(C, 0);
    overlay.data_file.fields = vec![FieldId::from(-1), FieldId::from(C)].into();
    overlay.data_file.column_indices = vec![0, 1].into();
    set(vec![Action::AddOverlays(AddOverlays::new_unchecked(
        Ref::Committed(fragment),
        vec![overlay],
    ))])
}

fn overlay_in_a_new_fragment() -> Operation {
    set(vec![
        new_fragment(true),
        Action::AddOverlays(AddOverlays::new_unchecked(
            Ref::Local(0),
            vec![overlay_with_field(C, 0)],
        )),
    ])
}

/// Rows already in the table, moved into a new fragment: what a compaction
/// adds.
fn rows_moved_in() -> Operation {
    set(vec![
        new_fragment(false),
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Local(0),
                DataFile {
                    column_indices: vec![0, 1].into(),
                    ..unbound(field_file("moved", A))
                },
                vec![
                    FieldRef::Committed(FieldId::from(A)),
                    FieldRef::Committed(FieldId::from(C)),
                ],
                None,
                false,
            )
            .unwrap(),
        ),
    ])
}

/// `fragment`'s rows moved into a new fragment.
fn compaction(fragment: u64) -> Operation {
    let Operation::CompositeOperation(moved_in) = rows_moved_in() else {
        unreachable!()
    };
    let mut actions = vec![Action::RemoveFragment(RemoveFragment::new_unchecked(
        Ref::Committed(fragment),
        false,
    ))];
    actions.extend(moved_in.iter_actions().cloned());
    set(actions)
}

fn segment_parts(
    name: &str,
    fields: &[i32],
    covering_fields: &[i32],
    fragments: &[u64],
) -> AddIndexSegmentParts {
    AddIndexSegmentParts {
        uuid: Uuid::new_v4(),
        name: name.into(),
        fields: fields
            .iter()
            .copied()
            .map(|id| FieldRef::Committed(FieldId::from(id)))
            .collect(),
        covering_fields: covering_fields
            .iter()
            .copied()
            .map(|id| FieldRef::Committed(FieldId::from(id)))
            .collect(),
        index_details: None,
        index_version: 1,
        covered_fragments: Some(fragments.iter().copied().map(Ref::Committed).collect()),
        files: vec![],
        base: None,
        created_at: None,
        dataset_version: None,
        clustering_id: None,
        metadata: Default::default(),
        data_change: false,
        minor_version: 0,
    }
}

fn index_of(parts: AddIndexSegmentParts) -> Operation {
    set(vec![Action::AddIndexSegment(
        AddIndexSegment::try_new_unchecked(parts).unwrap(),
    )])
}

fn widening(fields: &[i32], covering_fields: &[i32], fragment: u64) -> Action {
    Action::AdjustIndexCoverage(
        AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
            uuid: SEGMENT,
            name: "idx".into(),
            add_fragments: vec![Ref::Committed(fragment)],
            remove_fragments: vec![1],
            fields: fields
                .iter()
                .copied()
                .map(|id| FieldRef::Committed(FieldId::from(id)))
                .collect(),
            covering_fields: covering_fields
                .iter()
                .copied()
                .map(|id| FieldRef::Committed(FieldId::from(id)))
                .collect(),
        })
        .unwrap(),
    )
}

fn adjust(uuid: Uuid, name: &str, add: &[u64], remove: &[u64]) -> Action {
    Action::AdjustIndexCoverage(
        AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
            uuid,
            name: name.into(),
            add_fragments: add.iter().copied().map(Ref::Committed).collect(),
            remove_fragments: remove.to_vec(),
            fields: vec![FieldRef::Committed(FieldId::from(A))],
            covering_fields: vec![],
        })
        .unwrap(),
    )
}

/// A segment of `idx` replaced by one over fragment 0.
fn optimize() -> Vec<Action> {
    let mut actions = vec![remove_segment(SEGMENT)];
    actions.extend(index_actions(&[0]));
    actions
}

/// An append, and a segment of `idx` over what it appended.
fn append_indexed() -> Vec<Action> {
    let mut actions = append_actions();
    actions.push(Action::AddIndexSegment(
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            covered_fragments: Some(vec![Ref::Local(0)]),
            ..segment_parts("idx", &[A], &[], &[])
        })
        .unwrap(),
    ));
    actions
}

fn memwal_segment() -> Action {
    Action::AddIndexSegment(
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            covered_fragments: None,
            data_change: true,
            ..segment_parts(MEM_WAL_INDEX_NAME, &[A], &[], &[])
        })
        .unwrap(),
    )
}

/// An append asserting, for each key column, the keys in its hashes.
fn keyed_insert(keys: &[(FieldRef, &[u64])]) -> Vec<Action> {
    let mut actions = append_actions();
    for (field, hashes) in keys {
        actions.push(Action::AssertUniqueKeys(
            AssertUniqueKeys::try_new_unchecked(
                vec![*field],
                KeyExistenceFilter {
                    field_ids: vec![],
                    filter: FilterType::ExactSet(hashes.iter().copied().collect()),
                },
            )
            .unwrap(),
        ));
    }
    actions
}

/// An append asserting its keys over `a` with a bloom filter sized for
/// `number_of_items`.
fn bloom_insert(number_of_items: u64) -> Vec<Action> {
    let mut actions = append_actions();
    actions.push(Action::AssertUniqueKeys(
        AssertUniqueKeys::try_new_unchecked(
            vec![FieldRef::Committed(FieldId::from(A))],
            KeyExistenceFilter {
                field_ids: Vec::new(),
                filter: FilterType::Bloom {
                    bitmap: vec![0; 32],
                    num_bits: 256,
                    number_of_items,
                    probability: 0.01,
                },
            },
        )
        .unwrap(),
    ));
    actions
}

fn config_actions(key: &str) -> Vec<Action> {
    vec![Action::ConfigUpdate(ConfigUpdate::default().with_config(
        UpdateMap {
            update_entries: vec![UpdateMapEntry::from((key, Some("v")))],
            replace: false,
        },
    ))]
}

/// One step per key, each writing that key.
fn steps_writing(keys: &[&str]) -> Operation {
    Operation::CompositeOperation(CompositeOperation::new(
        keys.iter()
            .map(|key| UserStep::new(format!("set {key}"), config_actions(key)))
            .collect(),
    ))
}

/// The conflict `ours`, read at `table()`, meets landing after `committed`,
/// each committed on the one before.
fn conflict(ours: &Operation, committed: &[Operation]) -> Conflict {
    let read = table();
    let mut latest = read.clone();
    let mut footprints = vec![];
    for theirs in committed {
        let theirs = Transaction::new(latest.version, theirs.clone(), None);
        let footprint = Footprint::of(&theirs, &read);
        // What an opaque commit changed cannot matter: nothing it did is
        // read. Its fixture is not built, as it needs a MemWAL to land on.
        if !footprint.is_opaque() {
            latest = theirs
                .build_manifest(Some(&latest), vec![], "tx.txn", &default_build_config())
                .unwrap()
                .0;
        }
        footprints.push(footprint);
    }
    let window = Window::new(&read, &latest, footprints);
    match Footprint::of(&Transaction::new(read.version, ours.clone(), None), &read).check(&window) {
        Verdict::Conflict(conflict) => conflict,
        Verdict::Compatible(_) => panic!("{ours:?} lands after {committed:?}"),
    }
}

/// A conflict names the step of ours that touched what changed, and the
/// committed transaction when it is the only one.
#[test]
fn test_a_conflict_names_the_step_and_a_lone_commit() {
    let found = conflict(
        &steps_writing(&["a", "b", "c"]),
        &[steps_writing(&["x", "b"])],
    );

    assert_eq!(found.steps, vec![1]);
    assert_eq!(
        found.cause,
        ConflictCause::Changed(Part::MapEntry {
            map: ConfigMap::Config,
            key: "b".into(),
        })
    );
    assert_eq!(found.committed, Some(0));
}

/// The window shows what changed, not which commit changed it, so with
/// several commits a changed part names none of them.
#[test]
fn test_a_changed_part_names_no_commit_among_several() {
    let found = conflict(
        &steps_writing(&["a", "b"]),
        &[steps_writing(&["a"]), steps_writing(&["b"])],
    );

    assert_eq!(found.steps, vec![0]);
    assert_eq!(found.other_steps, 1);
    assert_eq!(found.committed, None);
}

/// Every step that needs a changed part conflicts, not just the first.
#[test]
fn test_every_step_sharing_a_changed_part_is_named() {
    let found = conflict(&steps_writing(&["a", "b", "a"]), &[steps_writing(&["a"])]);

    assert_eq!(found.steps, vec![0, 2]);
}

/// A forbid that fires names the committed transaction whose facts trip it.
#[rstest]
#[case::lone_commit(vec![append()])]
#[case::lone_offender(vec![steps_writing(&["x"]), append()])]
fn test_a_collision_names_the_commit_that_tripped_it(#[case] committed: Vec<Operation>) {
    let ours = Operation::CompositeOperation(CompositeOperation::new(vec![
        UserStep::new("tag", config_actions("t")),
        UserStep::new(
            "require c",
            vec![Action::AlterField(
                AlterField::new(FieldRef::Committed(FieldId::from(C))).with_nullable(false),
            )],
        ),
    ]));

    let found = conflict(&ours, &committed);

    assert_eq!(found.steps, vec![1]);
    assert!(
        found.cause == ConflictCause::Collision(Collision::ValuesWritten(FieldId::from(C)))
            || found.cause == ConflictCause::Collision(Collision::RowsInserted),
        "{:?}",
        found.cause
    );
    assert_eq!(found.committed, Some(committed.len() - 1));
}

/// A named operation that cannot state what it did.
fn opaque_operation() -> Operation {
    Operation::UpdateMemWalState {
        compacted_sstables: vec![],
        dir_id: String::new(),
    }
}

/// A commit is named only when no other could be at fault: not when several
/// trip a forbid, when a part changed among several commits, or when an
/// opaque commit, which trips no forbid, could have done the same.
#[rstest]
#[case::two_offenders(vec![append(), append()])]
#[case::changed_part_beside_an_offender(vec![steps_writing(&["t"]), append()])]
#[case::offender_beside_an_opaque_commit(vec![opaque_operation(), append()])]
fn test_an_uncertain_commit_is_not_named(#[case] committed: Vec<Operation>) {
    let ours = Operation::CompositeOperation(CompositeOperation::new(vec![
        UserStep::new("tag", config_actions("t")),
        UserStep::new(
            "require c",
            vec![Action::AlterField(
                AlterField::new(FieldRef::Committed(FieldId::from(C))).with_nullable(false),
            )],
        ),
    ]));

    let found = conflict(&ours, &committed);

    assert_eq!(found.committed, None);
}

/// An opaque transaction conflicts as a whole from its first opaque step, and
/// a lone commit is named.
#[test]
fn test_an_opaque_transaction_names_its_first_opaque_step() {
    let ours = Operation::CompositeOperation(CompositeOperation::new(vec![
        UserStep::new("tag", config_actions("t")),
        UserStep::new("import", vec![new_fragment_with_row_ids(RowIdMeta::Column)]),
        UserStep::new(
            "import again",
            vec![new_fragment_with_row_ids(RowIdMeta::Column)],
        ),
    ]));

    let found = conflict(&ours, &[steps_writing(&["x"])]);

    assert_eq!(found.steps, vec![1]);
    assert_eq!(found.cause, ConflictCause::Unstated);
    assert_eq!(found.committed, Some(0));
}

/// A reset conflicts with the whole transaction and names the commit that
/// reset.
#[test]
fn test_a_reset_names_the_resetting_commit() {
    let found = conflict(&steps_writing(&["a"]), &[steps_writing(&["x"]), reset()]);

    assert!(found.steps.is_empty());
    assert_eq!(found.cause, ConflictCause::TableReset);
    assert_eq!(found.committed, Some(1));
}

/// An opaque commit explains a conflict only when nothing the window shows
/// does, and then it is named.
#[test]
fn test_an_opaque_commit_names_itself_when_nothing_else_explains() {
    let found = conflict(
        &steps_writing(&["a"]),
        &[steps_writing(&["x"]), opaque_operation()],
    );

    assert!(found.steps.is_empty());
    assert_eq!(found.cause, ConflictCause::CommittedUnstated);
    assert_eq!(found.committed, Some(1));
}

/// A named operation has no steps, so its conflicts are the whole
/// operation's, whether its footprint is stated or not.
#[rstest]
#[case::stated(legacy_delete())]
#[case::opaque(opaque_operation())]
fn test_a_named_operation_conflicts_as_a_whole(#[case] ours: Operation) {
    let found = conflict(&ours, &[delete_rows(0)]);

    assert!(found.steps.is_empty(), "{:?}", found.steps);
}

/// The cause is given for the steps it explains; steps that conflict for
/// other causes are counted, not named with it.
#[test]
fn test_a_conflict_names_only_the_steps_its_cause_explains() {
    let keys = ["a", "b", "c", "d", "e"];

    let found = conflict(&steps_writing(&keys), &[steps_writing(&keys)]);

    assert_eq!(found.steps, vec![0]);
    assert_eq!(found.other_steps, 4);
    assert_eq!(
        found.cause,
        ConflictCause::Changed(Part::MapEntry {
            map: ConfigMap::Config,
            key: "a".into(),
        })
    );
}

#[rstest]
#[case::independent_definition(set(vec![Action::AddClustering(crate::transaction::action::AddClustering::try_new(0, vec![FieldRef::Committed(FieldId::from(A))], "other".into(), 1).unwrap())]), Lands, Lands)]
#[case::rename(set(vec![Action::AlterField(AlterField::new(FieldRef::Committed(FieldId::from(S))).with_name("renamed"))]), Conflicts, Lands)]
#[case::new_child(add_child_under_s(), Conflicts, Conflicts)]
#[case::drop_key(drop_s(), Conflicts, Conflicts)]
fn test_clustering_definition_depends_on_key_identity(
    #[case] concurrent: Operation,
    #[case] legacy_expected: Outcome,
    #[case] active_expected: Outcome,
    #[values(false, true)] has_non_reusable_ids: bool,
) {
    let mut read = table();
    if has_non_reusable_ids {
        Transaction::activate_field_identity_for_clustering(&mut read).unwrap();
    }
    let clustering = set(vec![Action::AddClustering(
        crate::transaction::action::AddClustering::try_new(
            0,
            vec![FieldRef::Committed(FieldId::from(S))],
            "provider".into(),
            1,
        )
        .unwrap(),
    )]);
    assert_eq!(
        outcome_at(&read, &clustering, &concurrent),
        if has_non_reusable_ids {
            active_expected
        } else {
            legacy_expected
        }
    );
}

/// While field ids can still be reused, a clustering cannot land over a schema
/// change even if a later commit undid it, which the manifests do not show.
#[rstest]
#[case::actions(&[
    |_: &Manifest| alter_c(|alter| alter.with_name("d")),
    |_: &Manifest| alter_c(|alter| alter.with_name("c")),
])]
#[case::a_legacy_merge_and_projection(&[
    legacy_add_d,
    |_: &Manifest| Operation::Project { schema: table().schema, preserves_nullability: true },
])]
#[case::legacy_merges(&[
    legacy_add_d,
    |_: &Manifest| Operation::Merge {
        fragments: table().fragments.as_ref().clone(),
        schema: table().schema,
        preserves_nullability: true,
    },
])]
#[case::legacy_schema_metadata_edits(&[
    |_: &Manifest| legacy_schema_metadata(Some("v")),
    |_: &Manifest| legacy_schema_metadata(None),
])]
fn test_a_clustering_over_a_schema_change_undone(#[case] theirs: &[fn(&Manifest) -> Operation]) {
    let clustering = set(vec![Action::AddClustering(
        crate::transaction::action::AddClustering::try_new(
            0,
            vec![FieldRef::Committed(FieldId::from(A))],
            "provider".into(),
            1,
        )
        .unwrap(),
    )]);
    let Verdict::Conflict(conflict) = verdict_over(&table(), &clustering, theirs) else {
        panic!("the clustering landed");
    };
    assert_eq!(
        conflict.cause,
        ConflictCause::Collision(Collision::SchemaChanged)
    );
}

fn legacy_schema_metadata(value: Option<&str>) -> Operation {
    Operation::UpdateConfig {
        config_updates: None,
        table_metadata_updates: None,
        schema_metadata_updates: Some(UpdateMap {
            update_entries: vec![UpdateMapEntry::from(("k", value))],
            replace: false,
        }),
        field_metadata_updates: HashMap::new(),
    }
}

#[rstest]
#[case::rename(|schema: &mut Schema| schema.field_by_id_mut(4).unwrap().name = "renamed".into(), false)]
#[case::nullable(|schema: &mut Schema| schema.field_by_id_mut(4).unwrap().nullable = false, false)]
#[case::metadata(|schema: &mut Schema| { schema.field_by_id_mut(4).unwrap().metadata.insert("key".into(), "value".into()); }, false)]
#[case::descendant_type(|schema: &mut Schema| schema.field_by_id_mut(4).unwrap().logical_type = "string".into(), true)]
#[case::descendant_drop(|schema: &mut Schema| { schema.field_by_id_mut(3).unwrap().children.pop(); }, true)]
#[case::ancestor_type(|schema: &mut Schema| schema.field_by_id_mut(S).unwrap().logical_type = "list".into(), true)]
fn test_clustering_key_identity_includes_ancestors_and_descendants(
    #[case] change: fn(&mut Schema),
    #[case] conflicts: bool,
    #[values(S, S + 1)] key: i32,
) {
    let mut read = table();
    let mut grandchild = added_field("nested", true);
    grandchild.id = FieldId::from(4);
    grandchild.parent_id = FieldId::from(3);
    let child = read.schema.field_by_id_mut(3).unwrap();
    child.logical_type = "struct".into();
    child.children = vec![grandchild];
    let mut latest = read.clone();
    latest.version += 1;
    change(&mut latest.schema);
    let operation = CompositeOperation::new(vec![UserStep::new(
        "cluster",
        vec![Action::AddClustering(
            crate::transaction::action::AddClustering::try_new(
                0,
                vec![FieldRef::Committed(FieldId::from(key))],
                "provider".into(),
                1,
            )
            .unwrap(),
        )],
    )]);
    let window = Window::new(&read, &latest, vec![]);
    assert_eq!(
        matches!(
            Footprint::from(&operation).check(&window),
            Verdict::Conflict(_)
        ),
        conflicts
    );
}

#[test]
fn test_missing_clustering_key_is_invalid_input_not_a_concurrent_change() {
    let read = table();
    let invalid = set(vec![Action::AddClustering(
        crate::transaction::action::AddClustering::try_new(
            0,
            vec![FieldRef::Committed(FieldId::from(999))],
            "provider".into(),
            1,
        )
        .unwrap(),
    )]);
    let unrelated = set(vec![Action::ReserveFragmentIds(ReserveFragmentIds::new(1))]);
    assert_eq!(outcome_at(&read, &invalid, &unrelated), Lands);
    let error = Transaction::new(read.version, invalid, None)
        .build_manifest(Some(&read), vec![], "tx", &default_build_config())
        .unwrap_err();
    assert!(
        matches!(error, lance_core::Error::InvalidInput { .. }),
        "{error:?}"
    );
    assert!(error.to_string().contains("999"), "{error}");
}

fn check_verdict(ours: &Operation, committed: &[Operation]) -> Verdict {
    let read = table();
    let mut latest = read.clone();
    let mut footprints = vec![];
    for theirs in committed {
        let theirs = Transaction::new(latest.version, theirs.clone(), None);
        let footprint = Footprint::of(&theirs, &read);
        latest = theirs
            .build_manifest(Some(&latest), vec![], "tx.txn", &default_build_config())
            .unwrap()
            .0;
        footprints.push(footprint);
    }
    let window = Window::new(&read, &latest, footprints);
    Footprint::of(&Transaction::new(read.version, ours.clone(), None), &read).check(&window)
}

fn append_local(token: u32) -> Vec<Action> {
    vec![
        Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
            id: Ref::Local(token),
            physical_rows: 3,
            row_id_meta: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: true,
        })),
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Local(token),
                DataFile {
                    column_indices: vec![0, 1].into(),
                    ..unbound(field_file(&format!("new-{token}"), A))
                },
                vec![
                    FieldRef::Committed(FieldId::from(A)),
                    FieldRef::Committed(FieldId::from(C)),
                ],
                None,
                true,
            )
            .unwrap(),
        ),
    ]
}

#[test]
fn test_composite_key_assertions_across_steps() {
    let keyed_step = |token: u32, hashes: &[u64]| {
        let mut actions = append_local(token);
        actions.push(key_assertion(hashes));
        actions
    };
    let merge_merge = Operation::CompositeOperation(CompositeOperation::new(vec![
        UserStep::new("mi1", keyed_step(0, &[1, 2])),
        UserStep::new("mi2", keyed_step(1, &[3, 4])),
    ]));

    // Disjoint concurrent merge_insert commutes when every inserting step asserted the same keys.
    let disjoint = set(keyed_step(0, &[5, 6]));
    assert!(matches!(
        check_verdict(&disjoint, std::slice::from_ref(&merge_merge)),
        Verdict::Compatible(_)
    ));

    // Colliding against either step conflicts.
    let collide_step0 = set(keyed_step(0, &[2, 7]));
    assert!(matches!(
        check_verdict(&collide_step0, std::slice::from_ref(&merge_merge)),
        Verdict::Conflict(_)
    ));
    let collide_step1 = set(keyed_step(0, &[4, 8]));
    assert!(matches!(
        check_verdict(&collide_step1, &[merge_merge]),
        Verdict::Conflict(_)
    ));

    // A composite with an unguarded append step + a guarded merge_insert step cannot claim
    // disjointness on the inserted keys, so concurrent merge_insert must conflict.
    let append_then_merge = Operation::CompositeOperation(CompositeOperation::new(vec![
        UserStep::new("append", append_local(0)),
        UserStep::new("mi", keyed_step(1, &[3, 4])),
    ]));
    assert!(matches!(
        check_verdict(&disjoint, &[append_then_merge]),
        Verdict::Conflict(_)
    ));
}

#[test]
fn test_empty_key_assertion_and_key_schema_evolution_conflicts() {
    // Pure-update / zero-insert step emitting empty AssertUniqueKeys over committed key field A
    // still allows concurrent empty-key assertion on updates, while conflicting on unasserted append
    // or schema redefinition of key column A.
    let empty_key_step = set(vec![key_assertion(&[])]);
    let concurrent_reencode_c = reencode_c(0);
    assert!(matches!(
        check_verdict(&empty_key_step, &[concurrent_reencode_c]),
        Verdict::Compatible(_)
    ));
    assert!(matches!(
        check_verdict(&empty_key_step, &[append()]),
        Verdict::Conflict(_)
    ));

    let alter_key_a = set(vec![Action::AlterField(
        AlterField::new(FieldRef::Committed(FieldId::from(A))).with_nullable(false),
    )]);
    let found = conflict(&set(vec![key_assertion(&[1])]), &[alter_key_a]);
    assert_eq!(
        found.cause,
        ConflictCause::Changed(Part::FieldDefinition(FieldId::from(A)))
    );

    let drop_and_add_a = set(vec![
        Action::DropField(DropField::new(FieldRef::Committed(FieldId::from(A)))),
        Action::AddField(AddField::new(
            0,
            Field::try_from(&ArrowField::new("a", DataType::Int32, true)).unwrap(),
        )),
    ]);
    let found = conflict(&set(vec![key_assertion(&[1])]), &[drop_and_add_a]);
    assert_eq!(
        found.cause,
        ConflictCause::Changed(Part::FieldDefinition(FieldId::from(A)))
    );
}

#[rstest::rstest]
#[case::shared_domain_disjoint(A, 99, true)]
#[case::domain_missing_from_one_step(C, 99, false)]
#[case::collision_in_two_domain_step(A, 11, false)]
#[case::collision_in_one_domain_step(A, 23, false)]
fn key_evidence_must_cover_every_inserting_step(
    #[case] field: i32,
    #[case] hash: u64,
    #[case] compatible: bool,
    #[values(false, true)] reverse_steps: bool,
) {
    let a = FieldRef::Committed(FieldId::from(A));
    let c = FieldRef::Committed(FieldId::from(C));
    let both_keys = keyed_insert(&[(a, &[11]), (c, &[41])]);
    let mut only_a = append_local(1);
    only_a.push(key_assertion(&[23]));
    let mut steps = vec![
        UserStep::new("both domains", both_keys),
        UserStep::new("only a", only_a),
    ];
    if reverse_steps {
        steps.reverse();
    }
    let committed = Operation::CompositeOperation(CompositeOperation::new(steps));
    let ours = set(keyed_insert(&[(
        FieldRef::Committed(FieldId::from(field)),
        &[hash],
    )]));
    let verdict = check_verdict(&ours, &[committed]);
    assert_eq!(
        matches!(verdict, Verdict::Compatible(_)),
        compatible,
        "{verdict:?}"
    );
}

#[rstest::rstest]
#[case::first(Some(0), false)]
#[case::middle(Some(1), false)]
#[case::last(Some(2), false)]
#[case::unknown_middle(Some(1), true)]
#[case::all_disjoint(None, false)]
fn key_conflict_in_an_intervening_commit(#[case] culprit: Option<usize>, #[case] unknown: bool) {
    let ours = merge_insert(&[42]);
    let committed = (0..3)
        .map(|i| {
            if culprit == Some(i) {
                if unknown {
                    append()
                } else {
                    merge_insert(&[42])
                }
            } else {
                merge_insert(&[i as u64])
            }
        })
        .collect::<Vec<_>>();
    match (check_verdict(&ours, &committed), culprit) {
        (Verdict::Conflict(found), Some(index)) => assert_eq!(found.committed, Some(index)),
        (Verdict::Compatible(_), None) => {}
        (verdict, _) => panic!("unexpected key verdict: {verdict:?}"),
    }
}

fn v1_delete_frag0(at: &Manifest, df: Option<DeletionFile>) -> Operation {
    let mut frag = at.fragments[0].clone();
    frag.deletion_file = df;
    Operation::Delete {
        updated_fragments: vec![frag],
        deleted_fragment_ids: vec![],
        predicate: String::new(),
    }
}

#[test]
fn test_aba_deletion_cycle_conflicts() {
    let read = table();
    let set_frag0 = |at: &Manifest| v1_delete_frag0(at, Some(deletion_file(1)));
    let restore_frag0 = |at: &Manifest| v1_delete_frag0(at, None);

    let v2_pending = delete_rows(0);
    let Verdict::Conflict(v2_conflict) =
        verdict_over(&read, &v2_pending, &[|_| delete_rows(0), restore_frag0])
    else {
        panic!("expected conflict on V2 delete -> V1 restore cycle");
    };
    assert_eq!(
        v2_conflict.cause,
        ConflictCause::Changed(Part::Deletions(0))
    );

    let Verdict::Conflict(v1_aba_conflict) =
        verdict_over(&read, &v2_pending, &[set_frag0, restore_frag0])
    else {
        panic!("expected conflict on V1 delete -> V1 restore cycle");
    };
    assert_eq!(
        v1_aba_conflict.cause,
        ConflictCause::Changed(Part::Deletions(0))
    );

    let update_frag0 = |_: &Manifest| legacy_update(vec![restated_with_deletions()], vec![]);
    let Verdict::Conflict(update_aba_conflict) =
        verdict_over(&read, &v2_pending, &[update_frag0, restore_frag0])
    else {
        panic!("expected conflict on V1 update -> V1 restore cycle");
    };
    assert_eq!(
        update_aba_conflict.cause,
        ConflictCause::Changed(Part::Deletions(0))
    );

    let v1_pending = Operation::Update {
        removed_fragment_ids: vec![],
        updated_fragments: vec![read.fragments[0].clone()],
        new_fragments: vec![],
        fields_for_preserving_frag_bitmap: vec![],
        update_mode: Some(UpdateMode::RewriteRows),
        inserted_rows_filter: None,
        compacted_sstables: vec![],
        fields_modified: vec![],
        mem_wal_dir_id: None,
        updated_fragment_offsets: None,
    };
    let Verdict::Conflict(v1_conflict) =
        verdict_over(&read, &v1_pending, &[|_| delete_rows(0), restore_frag0])
    else {
        panic!("expected conflict for V1 Update over ABA deletion cycle");
    };
    assert_eq!(
        v1_conflict.cause,
        ConflictCause::Changed(Part::Deletions(0))
    );

    // Column-only rewrites still commute with deletion changes on the same fragment.
    let v1_col_only = |at: &Manifest| -> Operation {
        let mut updated = at.fragments[0].clone();
        updated.files[1].path = "c-v1-reencoded-0.lance".into();
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![updated],
            new_fragments: vec![],
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            compacted_sstables: vec![],
            fields_modified: vec![FieldId::from(C)],
            mem_wal_dir_id: None,
            updated_fragment_offsets: None,
        }
    };
    assert!(matches!(
        verdict_over(&read, &delete_rows(0), &[v1_col_only]),
        Verdict::Compatible(_)
    ));
    assert!(matches!(
        verdict_over(&read, &reencode_c(0), &[|_| delete_rows(0), restore_frag0]),
        Verdict::Compatible(_)
    ));
}

#[test]
fn test_merge_aba_deletion_cycle_conflicts() {
    fn merge_frag0(at: &Manifest, df: Option<DeletionFile>) -> Operation {
        let mut fragments = (*at.fragments).clone();
        fragments[0].deletion_file = df;
        Operation::Merge {
            fragments,
            schema: at.schema.clone(),
            preserves_nullability: true,
        }
    }

    let read = table();
    let Verdict::Conflict(conflict) = verdict_over(
        &read,
        &delete_rows(0),
        &[
            |at| merge_frag0(at, Some(deletion_file(1))),
            |at| merge_frag0(at, None),
        ],
    ) else {
        panic!("expected conflict on Merge ABA deletion cycle");
    };
    assert_eq!(conflict.cause, ConflictCause::Changed(Part::Deletions(0)));

    // A Merge that leaves deletion_file unchanged still commutes with SetDeletionFile.
    assert!(matches!(
        verdict_over(&read, &delete_rows(0), &[|at| merge_frag0(at, None)]),
        Verdict::Compatible(_)
    ));
}

mod completeness;
