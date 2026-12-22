// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The transactions the completeness tests check, and the tables they read.
//!
//! An action set is built of [`Unit`]s, small groups of actions that apply
//! together; the named operations are listed whole.

use super::super::*;
use crate::feature_flags::FLAG_STABLE_ROW_IDS;
use crate::format::IndexMetadata;
use crate::rowids::version::{RowDatasetVersionMeta, RowDatasetVersionSequence};
use crate::system_index::mem_wal::{CompactedSsTable, new_mem_wal_index_meta};
use crate::transaction::action::test_support::frag_reuse::ordered;
use crate::transaction::action::{
    AddClustering, AppendFragReuseTransition, ReserveRowIds, TrimFragReuse,
};
use crate::transaction::{DataOverlayGroup, DataReplacementGroup, RewrittenIndex};
use lance_core::utils::address::RowAddress;
use proptest::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Fixture {
    Plain,
    StableRowIds,
    /// `Plain` with a MemWAL attached, for what only applies with one.
    MemWal,
}

/// `s.x`, the only child of the struct `s`. Neither has data in any fragment.
const X: i32 = S + 1;
const FRAGMENTS: u64 = 3;
const ROWS: u64 = 3;
/// The first of `ROWS` row ids reserved before the read version and not yet
/// used, for an append to supply.
const FIRST_RESERVED_ROW_ID: u64 = FRAGMENTS * ROWS;

/// Three fragments of three rows over `a` and `c`: fragment 1 carries an
/// overlay over `c`, fragment 2 a deletion. A config, table and schema
/// metadata entry each, a named base, and an index `idx` over `a` covering
/// fragments 0 and 1. With stable row ids, each fragment carries its ids
/// inline.
pub(super) fn fixture(fixture: Fixture) -> (Manifest, Vec<IndexMetadata>) {
    let mut manifest = table();
    let fragments = (0..FRAGMENTS)
        .map(|id| {
            let mut fragment = Fragment::new(id);
            fragment.physical_rows = Some(ROWS as usize);
            fragment.files = vec![
                field_file(&format!("a-{id}"), A),
                field_file(&format!("c-{id}"), C),
            ];
            match id {
                1 => fragment.overlays = vec![overlay_with_field(C, 1)],
                2 => fragment.deletion_file = Some(deletion_file(1)),
                _ => {}
            }
            if fixture == Fixture::StableRowIds {
                fragment.row_id_meta = Some(inline_row_ids(id * ROWS));
            }
            fragment
        })
        .collect();
    manifest.fragments = Arc::new(fragments);
    manifest.update_max_fragment_id();
    if fixture == Fixture::StableRowIds {
        manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest.next_row_id = FIRST_RESERVED_ROW_ID + ROWS;
    }
    manifest.config = HashMap::from([("k".to_string(), "v".to_string())]);
    manifest.table_metadata = HashMap::from([("t".to_string(), "v".to_string())]);
    manifest.schema.metadata = HashMap::from([("m".to_string(), "v".to_string())]);
    manifest.base_paths.insert(
        1,
        BasePath::new(1, "s3://bucket/other".into(), Some("other".into()), false),
    );
    let index = IndexMetadata {
        uuid: SEGMENT,
        fields: vec![A],
        covering_fields: vec![],
        name: "idx".into(),
        dataset_version: manifest.version,
        fragment_bitmap: Some([0u32, 1].into_iter().collect()),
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
    let mut indices = vec![index];
    if fixture == Fixture::MemWal {
        indices.push(new_mem_wal_index_meta(manifest.version, Default::default()).unwrap());
    }
    (manifest, indices)
}

/// A transaction under test, named for the catalog entries it is built of.
#[derive(Debug)]
pub(super) struct Case {
    pub(super) names: Vec<&'static str>,
    pub(super) fixture: Fixture,
    pub(super) operation: Operation,
}

/// What a unit's actions are built from: the local id for whatever they mint,
/// unique within the action set, and the table they apply to.
#[derive(Clone, Copy)]
struct UnitContext {
    local: u32,
    fixture: Fixture,
}

impl UnitContext {
    fn stable(self) -> bool {
        self.fixture == Fixture::StableRowIds
    }

    /// A refresh of `fragments`' row versions, which a table with stable row
    /// ids requires of a transaction that changes their values in place.
    fn refreshing(self, fragments: &[u32], mut actions: Vec<Action>) -> Vec<Action> {
        if self.stable() {
            actions.push(refresh(fragments));
        }
        actions
    }
}

/// An action-set building block.
struct Unit {
    name: &'static str,
    fixtures: &'static [Fixture],
    actions: fn(UnitContext) -> Vec<Action>,
}

impl Unit {
    fn applies_to(&self, fixture: Fixture) -> bool {
        self.fixtures.contains(&fixture)
    }
}

fn new_rows(
    context: UnitContext,
    rows: u64,
    row_ids: Option<Vec<u64>>,
    data_change: bool,
) -> Action {
    let versions = || {
        RowDatasetVersionMeta::from_sequence(&RowDatasetVersionSequence::from_uniform_row_count(
            rows, 1,
        ))
        .unwrap()
    };
    let moved = row_ids.is_some() && !data_change;
    Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
        id: Ref::Local(context.local),
        physical_rows: rows,
        row_id_meta: row_ids
            .map(|row_ids| RowIdMeta::Inline(write_row_ids(&row_ids.as_slice().into()).into())),
        last_updated_at_version_meta: moved.then(versions),
        created_at_version_meta: moved.then(versions),
        clustering_id: None,
        metadata: Default::default(),
        data_change,
    }))
}

fn file_into(fragment: Ref, name: String, fields: &[FieldRef], data_change: bool) -> Action {
    Action::AddDataFile(
        AddDataFile::try_new_unchecked(
            fragment,
            DataFile {
                column_indices: (0..).take(fields.len()).collect(),
                ..unbound(field_file(&name, A))
            },
            fields.to_vec(),
            None,
            data_change,
        )
        .unwrap(),
    )
}

fn appended(context: UnitContext, row_ids: Option<Vec<u64>>, data_change: bool) -> Vec<Action> {
    vec![
        new_rows(context, ROWS, row_ids, data_change),
        file_into(
            Ref::Local(context.local),
            format!("new-{}", context.local),
            &[FieldRef::Committed(A), FieldRef::Committed(C)],
            data_change,
        ),
    ]
}

fn rewritten(context: UnitContext, fragment: u64, field: i32, data_change: bool) -> Vec<Action> {
    let actions = vec![
        Action::TombstoneFieldData(TombstoneFieldData::new_unchecked(
            Ref::Committed(fragment),
            vec![FieldRef::Committed(field)],
            data_change,
        )),
        file_into(
            Ref::Committed(fragment),
            format!("{field}-rewritten-{fragment}-{}", context.local),
            &[FieldRef::Committed(field)],
            data_change,
        ),
    ];
    if data_change {
        context.refreshing(&[fragment as u32], actions)
    } else {
        actions
    }
}

fn removed(fragment: u64, data_change: bool) -> Vec<Action> {
    vec![Action::RemoveFragment(RemoveFragment::new_unchecked(
        Ref::Committed(fragment),
        data_change,
    ))]
}

/// The live rows of `fragment` in [`fixture`].
fn live_rows(fragment: u64) -> u64 {
    if fragment == 2 { ROWS - 1 } else { ROWS }
}

/// `fragment`'s live rows moved into a fragment minted as `context.local`,
/// carrying their row ids and versions on a table with stable row ids.
fn compacted(context: UnitContext, fragment: u64) -> Vec<Action> {
    let start = fragment * ROWS;
    let row_ids = context
        .stable()
        .then(|| (start..start + live_rows(fragment)).collect());
    let mut actions = removed(fragment, false);
    actions.push(new_rows(context, live_rows(fragment), row_ids, false));
    actions.push(file_into(
        Ref::Local(context.local),
        format!("compacted-{}", context.local),
        &[FieldRef::Committed(A), FieldRef::Committed(C)],
        false,
    ));
    actions
}

fn deleted_in(fragment: u64) -> Vec<Action> {
    vec![Action::SetDeletionFile(
        SetDeletionFile::try_new_unchecked(Ref::Committed(fragment), deletion_file(2), None, true)
            .unwrap(),
    )]
}

fn overlaid(fragment: u64, field: i32) -> Vec<Action> {
    vec![Action::AddOverlays(AddOverlays::new_unchecked(
        Ref::Committed(fragment),
        vec![overlay_with_field(field, 0)],
    ))]
}

fn altered(field: i32, alter: fn(AlterField) -> AlterField) -> Vec<Action> {
    vec![Action::AlterField(alter(AlterField::new(
        FieldRef::Committed(field),
    )))]
}

fn dropped(fields: &[i32]) -> Vec<Action> {
    fields
        .iter()
        .map(|field| Action::DropField(DropField::new(FieldRef::Committed(*field))))
        .collect()
}

/// A new top-level field `e`, backed in every fragment when `backed`.
fn added(context: UnitContext, nullable: bool, backed: bool) -> Vec<Action> {
    let mut actions = vec![Action::AddField(AddField::new(
        context.local,
        added_field("e", nullable),
    ))];
    if !backed {
        return actions;
    }
    for fragment in 0..FRAGMENTS {
        actions.push(file_into(
            Ref::Committed(fragment),
            format!("e-{}-{fragment}", context.local),
            &[FieldRef::Local(context.local)],
            true,
        ));
    }
    context.refreshing(&[0, 1, 2], actions)
}

fn config_of(update: ConfigUpdate) -> Vec<Action> {
    vec![Action::ConfigUpdate(update)]
}

fn upsert(key: &str, value: Option<&str>, replace: bool) -> UpdateMap {
    UpdateMap {
        update_entries: vec![UpdateMapEntry::from((key, value))],
        replace,
    }
}

fn segment(name: &str, fragments: &[u64]) -> Vec<Action> {
    vec![Action::AddIndexSegment(
        AddIndexSegment::try_new_unchecked(segment_parts(name, &[A], &[], fragments)).unwrap(),
    )]
}

/// The rows of `fragment` in [`fixture`] that survive a compaction, by
/// address.
fn surviving_rows(fragment: u64) -> Vec<u8> {
    let bitmap: RoaringTreemap = (0..live_rows(fragment) as u32)
        .map(|offset| u64::from(RowAddress::new_from_parts(fragment as u32, offset)))
        .collect();
    let mut bytes = Vec::new();
    bitmap.serialize_into(&mut bytes).unwrap();
    bytes
}

const BOTH: &[Fixture] = &[Fixture::Plain, Fixture::StableRowIds];
const PLAIN: &[Fixture] = &[Fixture::Plain];
const STABLE: &[Fixture] = &[Fixture::StableRowIds];
const MEM_WAL: &[Fixture] = &[Fixture::MemWal];

macro_rules! units {
    ($($name:literal $fixtures:ident => $actions:expr,)*) => {
        &[$(Unit {
            name: $name,
            fixtures: $fixtures,
            actions: $actions,
        },)*]
    };
}

const UNITS: &[Unit] = units![
    "mem_wal_progress" MEM_WAL => |_| vec![compacted_sstables()],
    "append" BOTH => |context| appended(context, None, true),
    // Rows that claim to have moved from nowhere: data_change is the
    // writer's claim, unenforced.
    "append_moved_rows" PLAIN => |context| appended(context, None, false),
    "append_reserved_row_ids" STABLE => |context| {
        appended(context, Some((FIRST_RESERVED_ROW_ID..FIRST_RESERVED_ROW_ID + ROWS).collect()), true)
    },
    "rewrite_c_0" BOTH => |context| rewritten(context, 0, C, true),
    "rewrite_c_1" BOTH => |context| rewritten(context, 1, C, true),
    "rewrite_a_2" BOTH => |context| rewritten(context, 2, A, true),
    "reencode_c_1" BOTH => |context| rewritten(context, 1, C, false),
    "reencode_a_0" BOTH => |context| rewritten(context, 0, A, false),
    "tombstone_c_0" BOTH => |context| context.refreshing(
        &[0],
        vec![Action::TombstoneFieldData(TombstoneFieldData::new_unchecked(
            Ref::Committed(0),
            vec![FieldRef::Committed(C)],
            true,
        ))],
    ),
    "write_s_1" BOTH => |context| context.refreshing(
        &[1],
        vec![file_into(
            Ref::Committed(1),
            format!("s-1-{}", context.local),
            &[FieldRef::Committed(S)],
            true,
        )],
    ),
    "remove_0" BOTH => |_| removed(0, true),
    "remove_1" BOTH => |_| removed(1, true),
    "remove_2_moved" BOTH => |_| removed(2, false),
    "compact_0" BOTH => |context| compacted(context, 0),
    "compact_1" BOTH => |context| compacted(context, 1),
    "compact_2" BOTH => |context| compacted(context, 2),
    "compact_0_recorded" PLAIN => |context| {
        let mut actions = compacted(context, 0);
        actions.push(Action::AppendFragReuseTransition(
            AppendFragReuseTransition::try_new_unchecked(
                vec![Ref::Committed(0)],
                vec![Ref::Local(context.local)],
                ordered(surviving_rows(0)),
            )
            .unwrap(),
        ));
        actions
    },
    "trim_frag_reuse" BOTH => |_| vec![Action::TrimFragReuse(TrimFragReuse {})],
    "delete_0" BOTH => |_| deleted_in(0),
    "delete_2" BOTH => |_| deleted_in(2),
    "overlay_c_0" BOTH => |_| overlaid(0, C),
    "overlay_c_1" BOTH => |_| overlaid(1, C),
    "overlay_a_2" BOTH => |_| overlaid(2, A),
    "refresh_1" STABLE => |_| vec![refresh(&[1])],
    "rename_c" BOTH => |_| altered(C, |alter| alter.with_name("d")),
    "tighten_c" BOTH => |_| altered(C, |alter| alter.with_nullable(false)),
    "tighten_x" BOTH => |_| altered(X, |alter| alter.with_nullable(false)),
    "relax_a" BOTH => |_| altered(A, |alter| alter.with_nullable(true)),
    "rename_s" BOTH => |_| altered(S, |alter| alter.with_name("t")),
    "drop_c" BOTH => |_| dropped(&[C]),
    "drop_s" BOTH => |_| dropped(&[X, S]),
    "add_nullable_field" BOTH => |context| added(context, true, false),
    "add_backed_field" BOTH => |context| added(context, true, true),
    "add_required_field" BOTH => |context| added(context, false, true),
    "add_child_under_s" BOTH => |context| vec![Action::AddField(
        AddField::new(context.local, added_field("y", true)).with_parent(FieldRef::Committed(S)),
    )],
    "add_backed_child_under_s" BOTH => |context| context.refreshing(&[0], vec![
        Action::AddField(
            AddField::new(context.local, added_field("y", true)).with_parent(FieldRef::Committed(S)),
        ),
        file_into(
            Ref::Committed(0),
            format!("y-0-{}", context.local),
            &[FieldRef::Local(context.local)],
            true,
        ),
    ]),
    "add_clustering" BOTH => |context| vec![Action::AddClustering(
        AddClustering::try_new(context.local, vec![FieldRef::Committed(C)], "provider".into(), 1)
            .unwrap(),
    )],
    "cast_c" BOTH => |context| vec![
        Action::DropField(DropField::new(FieldRef::Committed(C))),
        Action::AddField(AddField::new(context.local, added_field("c", true))),
    ],
    "add_segment" BOTH => |_| segment("idx", &[2]),
    // Leaves `idx`'s first segment, over fragments 0 and 1, with no live
    // coverage while the index has another segment.
    "add_segment_and_remove_the_rest" BOTH => |_| {
        [segment("idx", &[2]), removed(0, true), removed(1, true)].concat()
    },
    "new_index" BOTH => |_| segment("idx2", &[0]),
    "remove_segment" BOTH => |_| vec![remove_segment(SEGMENT)],
    "widen_segment" BOTH => |_| vec![adjust(SEGMENT, "idx", &[2], &[])],
    "narrow_segment" BOTH => |_| vec![adjust(SEGMENT, "idx", &[], &[0])],
    "drop_index" BOTH => |_| vec![drop_index("idx")],
    "reserve_fragment_ids" BOTH => |_| vec![Action::ReserveFragmentIds(ReserveFragmentIds::new(2))],
    "reserve_row_ids" STABLE => |_| vec![Action::ReserveRowIds(ReserveRowIds::new(2))],
    "reset" BOTH => |_| vec![Action::ResetTable(ResetTable)],
    "config_set_k" BOTH => |_| config_of(ConfigUpdate::default().with_config(upsert("k", Some("w"), false))),
    "config_set_new" BOTH => |_| config_of(ConfigUpdate::default().with_config(upsert("n", Some("w"), false))),
    "config_delete_k" BOTH => |_| config_of(ConfigUpdate::default().with_config(upsert("k", None, false))),
    "config_replace" BOTH => |_| config_of(ConfigUpdate::default().with_config(upsert("n", Some("w"), true))),
    "table_metadata_set" BOTH => |_| config_of(
        ConfigUpdate::default().with_table_metadata(upsert("t", Some("w"), false)),
    ),
    "schema_metadata_set" BOTH => |_| config_of(
        ConfigUpdate::default().with_schema_metadata(upsert("n", Some("w"), false)),
    ),
    "field_metadata_c" BOTH => |_| config_of(ConfigUpdate::default().with_field_metadata(
        FieldRef::Committed(C),
        upsert("comment", Some("w"), false),
    )),
    "add_base" BOTH => |context| vec![Action::AddBase(AddBase::new(
        context.local,
        BasePath::new(
            0,
            format!("s3://bucket/minted-{}", context.local),
            Some(format!("minted-{}", context.local)),
            false,
        ),
    ))],
    "assert_unique_keys" BOTH => |_| vec![key_assertion(&[1, 2])],
    "assert_cells_unchanged" BOTH => |_| vec![Action::AssertCellsUnchanged(
        AssertCellsUnchanged::try_new(
            vec![FieldRef::Committed(C)],
            vec![RowSelection {
                fragment_id: 0,
                rows: SelectedRows::Full,
            }],
        )
        .unwrap(),
    )],
];

fn action_set(fixture: Fixture, units: &[&Unit]) -> Case {
    let actions = units
        .iter()
        .enumerate()
        .flat_map(|(local, unit)| {
            (unit.actions)(UnitContext {
                local: local as u32,
                fixture,
            })
        })
        .collect();
    Case {
        names: units.iter().map(|unit| unit.name).collect(),
        fixture,
        operation: set(actions),
    }
}

fn read_fragment(fixture: Fixture, id: u64) -> Fragment {
    self::fixture(fixture).0.fragments[id as usize].clone()
}

fn with_deletions(fixture: Fixture, id: u64) -> Fragment {
    let mut fragment = read_fragment(fixture, id);
    fragment.deletion_file = Some(deletion_file(2));
    fragment
}

fn with_c_rewritten(fixture: Fixture, id: u64) -> Fragment {
    let mut fragment = read_fragment(fixture, id);
    for file in &mut fragment.files {
        if file.fields.as_ref() == [C] {
            *file = field_file(&format!("c-updated-{id}"), C);
        }
    }
    fragment
}

/// A new fragment of three rows over `a` and `c`, its id assigned at commit.
fn fresh_fragment() -> Fragment {
    read_fragment(Fixture::Plain, 0)
}

/// A new fragment holding the live rows of `id`, with their row ids on a
/// table with stable row ids.
fn moved_rows(fixture: Fixture, id: u64) -> Fragment {
    let start = id * ROWS;
    let rows = live_rows(id);
    Fragment {
        physical_rows: Some(rows as usize),
        row_id_meta: (fixture == Fixture::StableRowIds)
            .then(|| RowIdMeta::Inline(write_row_ids(&(start..start + rows).into()).into())),
        ..fresh_fragment()
    }
}

fn update(
    mode: Option<UpdateMode>,
    removed: Vec<u64>,
    updated: Vec<Fragment>,
    new: Vec<Fragment>,
    fields_modified: Vec<u32>,
) -> Operation {
    Operation::Update {
        removed_fragment_ids: removed,
        updated_fragments: updated,
        new_fragments: new,
        fields_modified,
        compacted_sstables: vec![],
        mem_wal_dir_id: None,
        fields_for_preserving_frag_bitmap: vec![],
        update_mode: mode,
        inserted_rows_filter: None,
        updated_fragment_offsets: None,
    }
}

fn merge(fragments: Vec<Fragment>, schema: Schema) -> Operation {
    Operation::Merge {
        fragments,
        schema,
        preserves_nullability: true,
    }
}

fn read_fragments(fixture: Fixture) -> Vec<Fragment> {
    self::fixture(fixture).0.fragments.as_ref().clone()
}

fn read_schema() -> Schema {
    fixture(Fixture::Plain).0.schema
}

/// The read schema with a nullable field `e` minted as id `4`.
fn schema_with_e() -> Schema {
    let mut schema = read_schema();
    let mut field = added_field("e", true);
    field.set_id(-1, &mut 4);
    schema.fields.push(field);
    schema
}

fn index_segment(uuid: Uuid, name: &str, fragments: &[u32]) -> IndexMetadata {
    let mut index = fixture(Fixture::Plain).1.remove(0);
    index.uuid = uuid;
    index.name = name.into();
    index.fragment_bitmap = Some(fragments.iter().copied().collect());
    index
}

/// The named operations, by name. Left out: `Restore`, `Clone` and `Unknown`,
/// which `build_manifest` does not build, and `UpdateMemWalState`, whose
/// footprint is opaque.
fn named_operations(fixture: Fixture) -> Vec<(&'static str, Operation)> {
    use UpdateMode::{RewriteColumns, RewriteRows};
    if fixture == Fixture::MemWal {
        let mut operation = update(
            Some(RewriteRows),
            vec![],
            vec![],
            vec![fresh_fragment()],
            vec![],
        );
        if let Operation::Update {
            compacted_sstables,
            mem_wal_dir_id,
            ..
        } = &mut operation
        {
            *compacted_sstables = vec![CompactedSsTable::new(Uuid::nil(), 1)];
            *mem_wal_dir_id = Some(String::new());
        }
        return vec![("Update_compacting_mem_wal", operation)];
    }
    let rewrite_group = |id: u64| RewriteGroup {
        old_fragments: vec![read_fragment(fixture, id)],
        new_fragments: vec![moved_rows(fixture, id)],
    };
    vec![
        (
            "Append",
            Operation::Append {
                fragments: vec![fresh_fragment()],
            },
        ),
        (
            "Delete_rows",
            Operation::Delete {
                updated_fragments: vec![with_deletions(fixture, 0)],
                deleted_fragment_ids: vec![],
                predicate: "a = 0".into(),
            },
        ),
        (
            "Delete_fragment",
            Operation::Delete {
                updated_fragments: vec![],
                deleted_fragment_ids: vec![1],
                predicate: "a = 0".into(),
            },
        ),
        (
            "Update_rewrite_rows",
            update(
                Some(RewriteRows),
                vec![],
                vec![with_deletions(fixture, 0)],
                vec![fresh_fragment()],
                vec![],
            ),
        ),
        (
            "Update_rewrite_rows_removing",
            update(
                Some(RewriteRows),
                vec![1],
                vec![],
                vec![fresh_fragment()],
                vec![],
            ),
        ),
        (
            "Update_rewrite_columns",
            update(
                Some(RewriteColumns),
                vec![],
                vec![with_c_rewritten(fixture, 1)],
                vec![],
                vec![C as u32],
            ),
        ),
        (
            "Update_rewrite_indexed_column",
            update(
                Some(RewriteColumns),
                vec![],
                vec![{
                    let mut fragment = read_fragment(fixture, 0);
                    fragment.files[0] = field_file("a-updated-0", A);
                    fragment
                }],
                vec![],
                vec![A as u32],
            ),
        ),
        (
            "Update_unmoded",
            update(
                None,
                vec![],
                vec![with_deletions(fixture, 0)],
                vec![fresh_fragment()],
                vec![],
            ),
        ),
        ("Update_merge_insert", {
            let mut operation = update(
                Some(RewriteRows),
                vec![],
                vec![],
                vec![fresh_fragment()],
                vec![],
            );
            if let Operation::Update {
                inserted_rows_filter,
                ..
            } = &mut operation
            {
                *inserted_rows_filter = Some(key_filter(&[1, 2]));
            }
            operation
        }),
        (
            "DataReplacement",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(1, field_file("c-replaced-1", C))],
                data_change: true,
            },
        ),
        (
            "DataReplacement_reencode",
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(1, field_file("c-replaced-1", C))],
                data_change: false,
            },
        ),
        (
            "DataOverlay",
            Operation::DataOverlay {
                groups: vec![DataOverlayGroup {
                    fragment_id: 0,
                    overlays: vec![overlay_with_field(C, 0)],
                }],
            },
        ),
        (
            "Project",
            Operation::Project {
                schema: read_schema().project_by_ids(&[A, S, X], true),
                preserves_nullability: true,
            },
        ),
        ("Merge_rewriting_c", {
            let mut fragments = read_fragments(fixture);
            fragments[0].files[1] = field_file("c-merged-0", C);
            merge(fragments, read_schema())
        }),
        ("Merge_unbinding_c", {
            let mut fragments = read_fragments(fixture);
            fragments[0].files.truncate(1);
            merge(fragments, read_schema())
        }),
        ("Merge_overlaying_c", {
            let mut fragments = read_fragments(fixture);
            fragments[0].overlays = vec![overlay_with_field(C, 0)];
            merge(fragments, read_schema())
        }),
        ("Merge_adding_a_column", {
            let mut fragments = read_fragments(fixture);
            for fragment in &mut fragments {
                fragment
                    .files
                    .push(field_file(&format!("e-{}", fragment.id), 4));
            }
            merge(fragments, schema_with_e())
        }),
        ("Merge_casting_c", {
            let mut schema = read_schema();
            schema.mut_field_by_id(C).unwrap().id = 4;
            let fragments = read_fragments(fixture)
                .into_iter()
                .map(|mut fragment| {
                    fragment.files[1] = field_file(&format!("c-cast-{}", fragment.id), 4);
                    fragment
                })
                .collect();
            merge(fragments, schema)
        }),
        ("Merge_adding_a_fragment", {
            let mut fragments = read_fragments(fixture);
            let mut fragment = fresh_fragment();
            fragment.id = 9;
            fragments.push(fragment);
            merge(fragments, read_schema())
        }),
        (
            "CreateIndex",
            Operation::CreateIndex {
                new_indices: vec![index_segment(Uuid::from_u128(8), "idx2", &[0, 2])],
                removed_indices: vec![],
            },
        ),
        (
            "CreateIndex_replacing",
            Operation::CreateIndex {
                new_indices: vec![index_segment(Uuid::from_u128(9), "idx", &[0, 1, 2])],
                removed_indices: vec![index_segment(SEGMENT, "idx", &[0, 1])],
            },
        ),
        (
            "Rewrite",
            Operation::Rewrite {
                groups: vec![rewrite_group(0)],
                rewritten_indices: vec![],
                frag_reuse_index: None,
            },
        ),
        (
            "Rewrite_remapping_an_index",
            Operation::Rewrite {
                groups: vec![rewrite_group(0)],
                rewritten_indices: vec![RewrittenIndex {
                    old_id: SEGMENT,
                    new_id: Uuid::from_u128(8),
                    new_index_details: Default::default(),
                    new_index_version: 1,
                    new_index_files: None,
                    new_minor_version: None,
                }],
                frag_reuse_index: None,
            },
        ),
        (
            "Rewrite_with_deletions",
            Operation::Rewrite {
                groups: vec![rewrite_group(2)],
                rewritten_indices: vec![],
                frag_reuse_index: None,
            },
        ),
        (
            "UpdateConfig",
            Operation::UpdateConfig {
                config_updates: Some(upsert("k", Some("w"), false)),
                table_metadata_updates: Some(upsert("t", None, false)),
                schema_metadata_updates: Some(upsert("n", Some("w"), false)),
                field_metadata_updates: HashMap::from([(C, upsert("comment", Some("w"), false))]),
            },
        ),
        (
            "UpdateConfig_replacing",
            Operation::UpdateConfig {
                config_updates: Some(upsert("n", Some("w"), true)),
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: HashMap::new(),
            },
        ),
        (
            "Overwrite",
            Operation::Overwrite {
                fragments: vec![fresh_fragment()],
                schema: read_schema(),
                config_upsert_values: Some(HashMap::from([("n".to_string(), "w".to_string())])),
                initial_bases: None,
            },
        ),
        (
            "UpdateBases",
            Operation::UpdateBases {
                new_bases: vec![BasePath::new(
                    2,
                    "s3://bucket/new".into(),
                    Some("new".into()),
                    false,
                )],
            },
        ),
        (
            "ReserveFragments",
            Operation::ReserveFragments { num_fragments: 2 },
        ),
    ]
}

/// Every single-unit action set and every named operation on `fixture`.
pub(super) fn single_cases(fixture: Fixture) -> Vec<Case> {
    let units = UNITS
        .iter()
        .filter(|unit| unit.applies_to(fixture))
        .map(|unit| action_set(fixture, &[unit]));
    let named = named_operations(fixture)
        .into_iter()
        .map(|(name, operation)| Case {
            names: vec![name],
            fixture,
            operation,
        });
    units.chain(named).collect()
}

/// Action sets of one to four units, and now and then a named operation.
pub(super) fn arbitrary_case() -> impl Strategy<Value = Case> {
    prop_oneof![Just(Fixture::Plain), Just(Fixture::StableRowIds)].prop_flat_map(|fixture| {
        let units: Vec<usize> = (0..UNITS.len())
            .filter(|unit| UNITS[*unit].applies_to(fixture))
            .collect();
        let action_sets = proptest::collection::vec(proptest::sample::select(units), 1..=4)
            .prop_map(move |picks| {
                let units: Vec<&Unit> = picks.into_iter().map(|pick| &UNITS[pick]).collect();
                action_set(fixture, &units)
            });
        let named = proptest::sample::select(named_operations(fixture)).prop_map(
            move |(name, operation)| Case {
                names: vec![name],
                fixture,
                operation,
            },
        );
        prop_oneof![4 => action_sets, 1 => named]
    })
}
