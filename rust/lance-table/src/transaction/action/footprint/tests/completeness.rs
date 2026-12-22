// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Footprints declare what apply does.
//!
//! A transaction is applied to a small manifest it read, and every [`Part`]
//! that differs between the two manifests must be covered by its footprint.
//! A write it leaves out goes unnoticed by a concurrent writer of the same
//! part: a lost update. The facts of what it [`Did`] that the two manifests
//! show are checked the same way, and each exclusive write among them must
//! also be a [`Forbid`]. Other forbids are preconditions, which no diff shows;
//! the pair tests check them.
//!
//! A part restated with the value it was read at does not differ here, so
//! leaving it undeclared goes unseen, though landing it would revert a
//! concurrent write. The pair tests cover the legacy operations that do so.
//!
//! A changed part is covered when:
//!
//! - the footprint declares it, or a part whose comparison includes it: a
//!   piece of a fragment includes whether the fragment exists, a field's
//!   definition whether it exists, a map one of its entries, the schema every
//!   schema part, the fragment list every fragment part;
//! - it is an aggregate (the schema, the fragment list, a map, a fragment's
//!   data files or overlays, the data an index was built from, a field's type
//!   identity) and the change is explained by finer parts that changed, which
//!   are checked on their own, or by what the transaction minted, which no
//!   concurrent writer can name;
//! - it is a field's cells, which are its backing ([`Part::FieldData`]) plus
//!   the overlays over it: each component that changed is covered;
//! - a named [`Exception`] says why the design leaves it undeclared.
//!
//! Anything else is a violation, unless it is a [`KnownGap`].

use super::*;
use crate::feature_flags::FLAG_STABLE_ROW_IDS;
use crate::format::IndexMetadata;
use crate::format::overlay::DataOverlayFile;
use crate::rowids::read_row_ids;
use crate::rowids::version::{RowDatasetVersionMeta, RowDatasetVersionSequence};
use crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use crate::system_index::mem_wal::{CompactedSsTable, new_mem_wal_index_meta};
use crate::transaction::action::test_support::frag_reuse::ordered;
use crate::transaction::action::{
    AddClustering, AppendFragReuseTransition, ReserveRowIds, TrimFragReuse,
};
use crate::transaction::{DataOverlayGroup, DataReplacementGroup, RewrittenIndex};
use lance_core::utils::address::RowAddress;
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config, TestRunner};
use std::collections::HashSet;

/// A part a transaction changes without declaring it, by design.
#[derive(Debug, PartialEq)]
struct Exception {
    name: &'static str,
    reason: &'static str,
}

const RESET: Exception = Exception {
    name: "reset",
    reason: "a table reset preempts everything that read before it (Did::reset_table), and a \
             pending reset wins over what landed since it read; it keeps the config, table \
             metadata and bases, so it declares those it sets",
};

const OVERLAYS_COMMUTE: Exception = Exception {
    name: "overlays_commute",
    reason: "overlays only appended commute with each other and with a re-encode beneath them; \
             new base values are caught by Forbid::OverlaySuperseded and moved rows by \
             Forbid::RelocationFrom",
};

const REMOVAL_DISCARDS: Exception = Exception {
    name: "removal_discards_overlays_and_restamps",
    reason: "a fragment removed as a data change discards concurrent overlays and restamps \
             with it; it declares its data files and deletions, which it must see as read",
};

const RESTAMP_COMMUTES: Exception = Exception {
    name: "restamp_commutes",
    reason: "a restamp of rows' last-updated versions only needs the fragment to stay; a \
             compaction carrying the versions it read declares RowVersions and sees it",
};

const DROP_TOMBSTONES: Exception = Exception {
    name: "drop_tombstones_the_field",
    reason: "a drop tombstones the field out of every fragment and takes its metadata with \
             it; it declares the field's definition, and every writer of the field declares \
             that the field exists, or leaves the field out of the fragments it mints \
             (Rebase::dropped_fields)",
};

const CHILD_ADDED: Exception = Exception {
    name: "child_added_under_a_struct",
    reason: "a child added under a committed struct needs only the struct to exist; it \
             commutes with other edits of the struct, and a writer of rows sees it through \
             Part::NewRowSchema",
};

const CHILD_REDEFINES_NOTHING: Exception = Exception {
    name: "child_added_redefines_nothing",
    reason: "a pending MemWAL write need not see a child added under a struct \
             (Forbid::FieldsRedefined): a row still in the WAL reads the child back as null, \
             and one it writes to the table declares Part::NewRowSchema; attaching the MemWAL \
             first and adding the child after is accepted too",
};

const NEW_ROW_SCHEMA: Exception = Exception {
    name: "new_row_schema_is_read_by_writers",
    reason: "Part::NewRowSchema is declared by writers of rows and values; the change that \
             moves it is serialized by the field's definition, its parent's existence, or \
             Forbid::Inserts for a new required column",
};

const COVERAGE_WITHDRAWN: Exception = Exception {
    name: "index_coverage_withdrawn",
    reason: "apply withdraws index coverage of rewritten fragments from the latest indices on \
             every attempt, so a withdrawal is derived, not a write that can be lost",
};

const SPENT_SEGMENT: Exception = Exception {
    name: "spent_segment_discarded",
    reason: "on every attempt apply discards an index segment left with no live coverage while \
             the index has another (Transaction::retain_relevant_indices); an edit of the \
             segment landing later is rejected as it applies, not lost",
};

const REMAPPED_SEGMENT: Exception = Exception {
    name: "remapped_segment_stands_in",
    reason: "a segment a legacy Rewrite remapped declares an edit of the one it replaces, which \
             every writer of that segment sees; it brings no other committed fragment under the \
             index, and a writer that replaces the index by name reaches it too",
};

const NEWER_OVERLAYS_KEPT: Exception = Exception {
    name: "newer_overlays_kept",
    reason: "a legacy DataReplacement tombstones only overlays committed by its read version, \
             and a legacy Update declares the fragment's overlays, so neither discards a newer \
             one; an overlay landing after either stays on top",
};

const MOVED_ROWS_TRUSTED: Exception = Exception {
    name: "moved_rows_are_the_writers_claim",
    reason: "a fragment added with data_change false declares moved rows, not new ones; apply \
             does not check that they came from a fragment the transaction removes",
};

const FRAG_REUSE_HISTORY: Exception = Exception {
    name: "frag_reuse_is_history",
    reason: "the fragment reuse index is a history of compactions, not a logical index: a \
             transition is appended, and concurrent compactions of other fragments commute",
};

const EXCEPTIONS: &[&Exception] = &[
    &FRAG_REUSE_HISTORY,
    &MOVED_ROWS_TRUSTED,
    &RESET,
    &OVERLAYS_COMMUTE,
    &REMOVAL_DISCARDS,
    &RESTAMP_COMMUTES,
    &DROP_TOMBSTONES,
    &CHILD_ADDED,
    &CHILD_REDEFINES_NOTHING,
    &NEW_ROW_SCHEMA,
    &COVERAGE_WITHDRAWN,
    &SPENT_SEGMENT,
    &REMAPPED_SEGMENT,
    &NEWER_OVERLAYS_KEPT,
];

/// A declaration a case is known to miss, which is not deliberate.
struct KnownGap {
    /// The catalog entries whose presence in a case excuses the violation.
    cases: &'static [&'static str],
    violation: &'static str,
    reason: &'static str,
}

const KNOWN_GAPS: &[KnownGap] = &[KnownGap {
    cases: &[
        "Rewrite",
        "Rewrite_remapping_an_index",
        "Rewrite_with_deletions",
    ],
    violation: "Did.supplied_row_ids",
    reason: "suspected bug: on a table with stable row ids, a legacy Rewrite's new fragments \
             carry the row ids of the rows they keep, but its footprint does not record them, \
             so a pending writer's Forbid::RowIds over the same ids misses it; the action-set \
             compaction records them. Repro: Rewrite of fragment 0 into one fragment carrying \
             row ids 0..3, read at the stable fixture",
}];

#[derive(Debug, Clone, PartialEq)]
enum Violation {
    Undeclared(Part),
    MissingFact { fact: &'static str, detail: String },
}

impl Violation {
    /// The kind of violation, as a [`KnownGap`] names it.
    fn kind(&self) -> String {
        match self {
            Self::Undeclared(part) => {
                let part = format!("{part:?}");
                let end = part.find([' ', '(', '{']).unwrap_or(part.len());
                format!("Undeclared({})", &part[..end])
            }
            Self::MissingFact { fact, .. } => fact.to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Fixture {
    Plain,
    StableRowIds,
    /// `Plain` with a MemWAL attached, for what only applies with one.
    MemWal,
}

const X: i32 = S + 1;
const FRAGMENTS: u64 = 3;
const ROWS: u64 = 3;
/// Row ids reserved before the read version and not yet used, for an append
/// to supply.
const RESERVED_ROW_IDS: u64 = FRAGMENTS * ROWS;

/// Three fragments of three rows over `a` and `c`: fragment 1 carries an
/// overlay over `c`, fragment 2 a deletion. A config, table and schema
/// metadata entry each, a named base, and an index `idx` over `a` covering
/// fragments 0 and 1. With stable row ids, each fragment carries its ids
/// inline.
fn fixture(fixture: Fixture) -> (Manifest, Vec<IndexMetadata>) {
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
        manifest.next_row_id = RESERVED_ROW_IDS + ROWS;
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
#[derive(Debug, Clone)]
struct Case {
    names: Vec<&'static str>,
    fixture: Fixture,
    operation: Operation,
}

/// Where a unit's actions mint, and which table they apply to.
#[derive(Clone, Copy)]
struct Token {
    local: u32,
    fixture: Fixture,
}

impl Token {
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
    actions: fn(Token) -> Vec<Action>,
}

impl Unit {
    fn applies_to(&self, fixture: Fixture) -> bool {
        self.fixtures.contains(&fixture)
    }
}

fn new_rows(token: Token, rows: u64, row_ids: Option<Vec<u64>>, data_change: bool) -> Action {
    let versions = || {
        RowDatasetVersionMeta::from_sequence(&RowDatasetVersionSequence::from_uniform_row_count(
            rows, 1,
        ))
        .unwrap()
    };
    let moved = row_ids.is_some() && !data_change;
    Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
        id: Ref::Local(token.local),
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

fn appended(token: Token, row_ids: Option<Vec<u64>>, data_change: bool) -> Vec<Action> {
    vec![
        new_rows(token, ROWS, row_ids, data_change),
        file_into(
            Ref::Local(token.local),
            format!("new-{}", token.local),
            &[FieldRef::Committed(A), FieldRef::Committed(C)],
            data_change,
        ),
    ]
}

fn rewritten(token: Token, fragment: u64, field: i32, data_change: bool) -> Vec<Action> {
    let actions = vec![
        Action::TombstoneFieldData(TombstoneFieldData::new_unchecked(
            Ref::Committed(fragment),
            vec![FieldRef::Committed(field)],
            data_change,
        )),
        file_into(
            Ref::Committed(fragment),
            format!("{field}-rewritten-{fragment}-{}", token.local),
            &[FieldRef::Committed(field)],
            data_change,
        ),
    ];
    if data_change {
        token.refreshing(&[fragment as u32], actions)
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

/// `fragment`'s live rows moved into a fragment minted under `token`,
/// carrying their row ids and versions on a table with stable row ids.
fn compacted(token: Token, fragment: u64) -> Vec<Action> {
    let start = fragment * ROWS;
    let row_ids = token
        .stable()
        .then(|| (start..start + live_rows(fragment)).collect());
    let mut actions = removed(fragment, false);
    actions.push(new_rows(token, live_rows(fragment), row_ids, false));
    actions.push(file_into(
        Ref::Local(token.local),
        format!("compacted-{}", token.local),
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
fn added(token: Token, nullable: bool, backed: bool) -> Vec<Action> {
    let mut actions = vec![Action::AddField(AddField::new(
        token.local,
        added_field("e", nullable),
    ))];
    if !backed {
        return actions;
    }
    for fragment in 0..FRAGMENTS {
        actions.push(file_into(
            Ref::Committed(fragment),
            format!("e-{}-{fragment}", token.local),
            &[FieldRef::Local(token.local)],
            true,
        ));
    }
    token.refreshing(&[0, 1, 2], actions)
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
    "append" BOTH => |token| appended(token, None, true),
    // Rows that claim to have moved from nowhere: data_change is the
    // writer's claim, unenforced.
    "append_moved_rows" PLAIN => |token| appended(token, None, false),
    "append_reserved_row_ids" STABLE => |token| {
        appended(token, Some((RESERVED_ROW_IDS..RESERVED_ROW_IDS + ROWS).collect()), true)
    },
    "rewrite_c_0" BOTH => |token| rewritten(token, 0, C, true),
    "rewrite_c_1" BOTH => |token| rewritten(token, 1, C, true),
    "rewrite_a_2" BOTH => |token| rewritten(token, 2, A, true),
    "reencode_c_1" BOTH => |token| rewritten(token, 1, C, false),
    "reencode_a_0" BOTH => |token| rewritten(token, 0, A, false),
    "tombstone_c_0" BOTH => |token| token.refreshing(
        &[0],
        vec![Action::TombstoneFieldData(TombstoneFieldData::new_unchecked(
            Ref::Committed(0),
            vec![FieldRef::Committed(C)],
            true,
        ))],
    ),
    "write_s_1" BOTH => |token| token.refreshing(
        &[1],
        vec![file_into(
            Ref::Committed(1),
            format!("s-1-{}", token.local),
            &[FieldRef::Committed(S)],
            true,
        )],
    ),
    "remove_0" BOTH => |_| removed(0, true),
    "remove_1" BOTH => |_| removed(1, true),
    "remove_2_moved" BOTH => |_| removed(2, false),
    "compact_0" BOTH => |token| compacted(token, 0),
    "compact_1" BOTH => |token| compacted(token, 1),
    "compact_2" BOTH => |token| compacted(token, 2),
    "compact_0_recorded" PLAIN => |token| {
        let mut actions = compacted(token, 0);
        actions.push(Action::AppendFragReuseTransition(
            AppendFragReuseTransition::try_new_unchecked(
                vec![Ref::Committed(0)],
                vec![Ref::Local(token.local)],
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
    "add_nullable_field" BOTH => |token| added(token, true, false),
    "add_backed_field" BOTH => |token| added(token, true, true),
    "add_required_field" BOTH => |token| added(token, false, true),
    "add_child_under_s" BOTH => |token| vec![Action::AddField(
        AddField::new(token.local, added_field("y", true)).with_parent(FieldRef::Committed(S)),
    )],
    "add_backed_child_under_s" BOTH => |token| token.refreshing(&[0], vec![
        Action::AddField(
            AddField::new(token.local, added_field("y", true)).with_parent(FieldRef::Committed(S)),
        ),
        file_into(
            Ref::Committed(0),
            format!("y-0-{}", token.local),
            &[FieldRef::Local(token.local)],
            true,
        ),
    ]),
    "add_clustering" BOTH => |token| vec![Action::AddClustering(
        AddClustering::try_new(token.local, vec![FieldRef::Committed(C)], "provider".into(), 1)
            .unwrap(),
    )],
    "cast_c" BOTH => |token| vec![
        Action::DropField(DropField::new(FieldRef::Committed(C))),
        Action::AddField(AddField::new(token.local, added_field("c", true))),
    ],
    "add_segment" BOTH => |_| segment("idx", &[2]),
    // `idx`'s first segment covers fragments 0 and 1 only.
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
    "add_base" BOTH => |token| vec![Action::AddBase(AddBase::new(
        token.local,
        BasePath::new(
            0,
            format!("s3://bucket/minted-{}", token.local),
            Some(format!("minted-{}", token.local)),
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
            (unit.actions)(Token {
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
    let mut fragment = read_fragment(Fixture::Plain, 0);
    fragment.id = 0;
    fragment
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
fn single_cases(fixture: Fixture) -> Vec<Case> {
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
fn arbitrary_case() -> impl Strategy<Value = Case> {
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

/// What checking a case found.
#[derive(Debug, PartialEq)]
enum Finding {
    /// Apply rejected the transaction, for this reason.
    Discarded(String),
    /// The footprint cannot be stated, so it conflicts with everything.
    Opaque,
    Stated {
        violations: Vec<Violation>,
        exceptions: Vec<&'static str>,
    },
}

fn check(case: &Case) -> Finding {
    let (read, read_indices) = fixture(case.fixture);
    let transaction = Transaction::new(read.version, case.operation.clone(), None);
    let (latest, latest_indices) = match transaction.build_manifest(
        Some(&read),
        read_indices.clone(),
        "tx.txn",
        &default_build_config(),
    ) {
        Ok(built) => built,
        Err(error) => return Finding::Discarded(error.to_string()),
    };
    let footprint = Footprint::of(&transaction, &read);
    if footprint.is_opaque() {
        return Finding::Opaque;
    }
    let diff = Diff {
        operation: &case.operation,
        read: &read,
        latest: &latest,
        read_indices: &read_indices,
        latest_indices: &latest_indices,
        window: Window::new(&read, &latest, vec![]),
        footprint: &footprint,
    };
    let mut violations = vec![];
    let mut exceptions = vec![];
    for part in diff.universe() {
        if !diff.window.changed(&part) {
            continue;
        }
        match diff.covered(&part) {
            Ok(Some(exception)) => exceptions.push(exception.name),
            Ok(None) => {}
            Err(()) => violations.push(Violation::Undeclared(part)),
        }
    }
    diff.check_did(&mut violations, &mut exceptions);
    violations.retain(|violation| {
        !KNOWN_GAPS.iter().any(|gap| {
            gap.cases.iter().any(|name| case.names.contains(name))
                && gap.violation == violation.kind()
        })
    });
    exceptions.sort_unstable();
    exceptions.dedup();
    Finding::Stated {
        violations,
        exceptions,
    }
}

/// The read and latest manifests of one applied transaction, and its
/// footprint.
struct Diff<'a> {
    operation: &'a Operation,
    read: &'a Manifest,
    latest: &'a Manifest,
    read_indices: &'a [IndexMetadata],
    latest_indices: &'a [IndexMetadata],
    window: Window<'a>,
    footprint: &'a Footprint,
}

fn overlays_over(fragment: &Fragment, field: i32) -> Vec<&DataOverlayFile> {
    fragment
        .overlays
        .iter()
        .filter(|overlay| overlay.data_file.fields.contains(&field))
        .collect()
}

fn keys(map: Option<&HashMap<String, String>>) -> impl Iterator<Item = &String> {
    map.into_iter().flat_map(|map| map.keys())
}

impl Diff<'_> {
    fn read_fields(&self) -> Vec<i32> {
        self.read
            .schema
            .fields_pre_order()
            .map(|field| field.id)
            .collect()
    }

    fn in_latest(&self, field: i32) -> bool {
        self.latest.schema.field_by_id(field).is_some()
    }

    fn in_both(&self, id: u64) -> Option<(&Fragment, &Fragment)> {
        Some((
            self.read.fragment_by_id(id)?,
            self.latest.fragment_by_id(id)?,
        ))
    }

    /// Every part over what `read` holds, at every granularity, and the
    /// name-keyed parts over what either manifest holds: a key or a base name
    /// is not minted, so a concurrent writer can name it too.
    fn universe(&self) -> Vec<Part> {
        let mut parts = vec![Part::NewRowSchema, Part::Schema, Part::Fragments];
        let fields = self.read_fields();
        for fragment in self.read.fragments.iter().map(|fragment| fragment.id) {
            parts.extend([
                Part::FragmentExists(fragment),
                Part::DataFiles(fragment),
                Part::Overlays(fragment),
                Part::RowVersions(fragment),
                Part::Deletions(fragment),
            ]);
            for field in fields.iter().copied() {
                parts.push(Part::FieldData { fragment, field });
                parts.push(Part::IndexedFieldData { fragment, field });
                parts.push(Part::Cells { fragment, field });
            }
        }
        let mut maps = vec![
            ConfigMap::Config,
            ConfigMap::TableMetadata,
            ConfigMap::SchemaMetadata,
        ];
        for field in fields {
            parts.push(Part::FieldExists(field));
            parts.push(Part::FieldDefinition(field));
            parts.push(Part::FieldTypeIdentity(field));
            maps.push(ConfigMap::Field(field));
        }
        for map in maps {
            let mut map_keys: Vec<String> = keys(self.map(self.read, &map))
                .chain(keys(self.map(self.latest, &map)))
                .cloned()
                .collect();
            map_keys.sort_unstable();
            map_keys.dedup();
            for key in map_keys {
                parts.push(Part::MapEntry {
                    map: map.clone(),
                    key,
                });
            }
            parts.push(Part::Map(map));
        }
        let mut bases: Vec<&BasePath> = self.read.base_paths.values().collect();
        bases.extend(self.latest.base_paths.values());
        for base in bases {
            parts.extend(base.name.clone().map(Part::BaseName));
            parts.push(Part::BaseLocation(base.path.clone()));
        }
        parts.sort_unstable();
        parts.dedup();
        parts
    }

    fn map<'m>(
        &self,
        manifest: &'m Manifest,
        map: &ConfigMap,
    ) -> Option<&'m HashMap<String, String>> {
        match map {
            ConfigMap::Config => Some(&manifest.config),
            ConfigMap::TableMetadata => Some(&manifest.table_metadata),
            ConfigMap::SchemaMetadata => Some(&manifest.schema.metadata),
            ConfigMap::Field(id) => manifest
                .schema
                .field_by_id(*id)
                .map(|field| &field.metadata),
        }
    }

    fn declares(&self, part: &Part) -> bool {
        self.footprint.parts.contains_key(part)
    }

    /// Whether the footprint declares `part`, or a part whose comparison
    /// includes it.
    fn declared(&self, part: &Part) -> bool {
        if self.declares(part) {
            return true;
        }
        let in_fragments = matches!(
            part,
            Part::FragmentExists(_)
                | Part::DataFiles(_)
                | Part::Overlays(_)
                | Part::RowVersions(_)
                | Part::Deletions(_)
                | Part::FieldData { .. }
                | Part::IndexedFieldData { .. }
                | Part::Cells { .. }
        );
        let in_schema = matches!(
            part,
            Part::FieldExists(_)
                | Part::FieldDefinition(_)
                | Part::FieldTypeIdentity(_)
                | Part::NewRowSchema
                | Part::Map(ConfigMap::SchemaMetadata | ConfigMap::Field(_))
                | Part::MapEntry {
                    map: ConfigMap::SchemaMetadata | ConfigMap::Field(_),
                    ..
                }
        );
        if (in_fragments && self.declares(&Part::Fragments))
            || (in_schema && self.declares(&Part::Schema))
        {
            return true;
        }
        match part {
            Part::FragmentExists(id) => [
                Part::DataFiles(*id),
                Part::Overlays(*id),
                Part::RowVersions(*id),
                Part::Deletions(*id),
            ]
            .iter()
            .any(|piece| self.declares(piece)),
            // The data files are compared with dropped fields tombstoned, so
            // they include a field's backing only while the field is live.
            Part::FieldData { fragment, field } => {
                self.declares(&Part::Cells {
                    fragment: *fragment,
                    field: *field,
                }) || (self.in_latest(*field) && self.declares(&Part::DataFiles(*fragment)))
            }
            Part::FieldExists(id) => self.declares(&Part::FieldDefinition(*id)),
            Part::MapEntry { map, .. } => self.declares(&Part::Map(map.clone())),
            _ => false,
        }
    }

    /// `Ok(None)` when `part`, which changed, is covered without an
    /// exception, `Ok(Some(..))` when an exception covers it.
    fn covered(&self, part: &Part) -> Result<Option<&'static Exception>, ()> {
        if self.declared(part) {
            return Ok(None);
        }
        let outlives_a_reset = matches!(
            part,
            Part::Map(ConfigMap::Config | ConfigMap::TableMetadata)
                | Part::MapEntry {
                    map: ConfigMap::Config | ConfigMap::TableMetadata,
                    ..
                }
                | Part::BaseName(_)
                | Part::BaseLocation(_)
        );
        if self.footprint.did.reset_table && !outlives_a_reset {
            return Ok(Some(&RESET));
        }
        if self.explained_by_finer_parts(part) {
            return Ok(None);
        }
        if let Part::Cells { fragment, field } = part {
            return self.cells_covered(*fragment, *field);
        }
        self.exception(part).ok_or(()).map(Some)
    }

    /// Whether `part` is an aggregate whose change finer parts or minted
    /// state explain.
    fn explained_by_finer_parts(&self, part: &Part) -> bool {
        let changed = |part: Part| self.window.changed(&part);
        let read_fields = self.read_fields();
        match part {
            Part::Fragments => {
                let read_ids: HashSet<u64> = self
                    .read
                    .fragments
                    .iter()
                    .map(|fragment| fragment.id)
                    .collect();
                self.latest
                    .fragments
                    .iter()
                    .any(|fragment| !read_ids.contains(&fragment.id))
                    || read_ids.iter().any(|id| {
                        [
                            Part::FragmentExists(*id),
                            Part::DataFiles(*id),
                            Part::Overlays(*id),
                            Part::RowVersions(*id),
                            Part::Deletions(*id),
                        ]
                        .into_iter()
                        .any(changed)
                    })
            }
            Part::Schema => {
                self.latest
                    .schema
                    .fields_pre_order()
                    .any(|field| !read_fields.contains(&field.id))
                    || changed(Part::NewRowSchema)
                    || changed(Part::Map(ConfigMap::SchemaMetadata))
                    || read_fields.iter().any(|id| {
                        changed(Part::FieldExists(*id))
                            || changed(Part::FieldDefinition(*id))
                            || changed(Part::Map(ConfigMap::Field(*id)))
                    })
            }
            // Keys of both manifests are in the universe, so any change to a
            // map is a change to one of its entries, but for a field's map,
            // which goes when the field does.
            Part::Map(ConfigMap::Field(id)) => {
                changed(Part::FieldExists(*id))
                    || keys(self.map(self.read, &ConfigMap::Field(*id)))
                        .chain(keys(self.map(self.latest, &ConfigMap::Field(*id))))
                        .any(|key| {
                            changed(Part::MapEntry {
                                map: ConfigMap::Field(*id),
                                key: key.clone(),
                            })
                        })
            }
            Part::Map(map) => keys(self.map(self.read, map))
                .chain(keys(self.map(self.latest, map)))
                .any(|key| {
                    changed(Part::MapEntry {
                        map: map.clone(),
                        key: key.clone(),
                    })
                }),
            // A fragment's files and row count: explained when the row count,
            // clustering, and metadata stay and some field's backing changed,
            // a minted field's included.
            Part::DataFiles(id) => {
                let Some((was, now)) = self.in_both(*id) else {
                    return false;
                };
                let rest = |fragment: &Fragment| {
                    (
                        fragment.physical_rows,
                        fragment.clustering_id,
                        fragment.metadata.clone(),
                    )
                };
                let live = |field: i32| field >= 0 && self.in_latest(field);
                let backed: HashSet<i32> = was
                    .files
                    .iter()
                    .chain(&now.files)
                    .flat_map(|file| file.fields.iter().copied())
                    .filter(|field| live(*field))
                    .collect();
                rest(was) == rest(now)
                    && backed.into_iter().any(|field| {
                        !read_fields.contains(&field)
                            || changed(Part::FieldData {
                                fragment: *id,
                                field,
                            })
                    })
            }
            Part::Overlays(id) => {
                let Some((was, now)) = self.in_both(*id) else {
                    return false;
                };
                let overlaid: HashSet<i32> = was
                    .overlays
                    .iter()
                    .chain(&now.overlays)
                    .flat_map(|overlay| overlay.data_file.fields.iter().copied())
                    .filter(|field| *field >= 0 && self.in_latest(*field))
                    .collect();
                overlaid
                    .into_iter()
                    .any(|field| overlays_over(was, field) != overlays_over(now, field))
            }
            // The backing of every live field related to the indexed one, a
            // minted child's included.
            Part::IndexedFieldData { fragment, field } => {
                let Some((_, now)) = self.in_both(*fragment) else {
                    return false;
                };
                related_fields(&self.latest.schema, *field)
                    .into_iter()
                    .filter(|related| self.in_latest(*related))
                    .any(|related| {
                        if read_fields.contains(&related) {
                            changed(Part::FieldData {
                                fragment: *fragment,
                                field: related,
                            })
                        } else {
                            now.files.iter().any(|file| file.fields.contains(&related))
                        }
                    })
            }
            // The types of the field, its ancestors, and its descendants, and
            // which children each has: all part of some field's definition.
            Part::FieldTypeIdentity(id) => related_fields(&self.read.schema, *id)
                .into_iter()
                .any(|related| changed(Part::FieldDefinition(related))),
            // Listed rather than matched by a wildcard, so that a new part has
            // to be placed here, and added to `universe`.
            Part::FragmentExists(_)
            | Part::RowVersions(_)
            | Part::Deletions(_)
            | Part::FieldData { .. }
            | Part::Cells { .. }
            | Part::FieldExists(_)
            | Part::FieldDefinition(_)
            | Part::NewRowSchema
            | Part::MapEntry { .. }
            | Part::BaseName(_)
            | Part::BaseLocation(_) => false,
        }
    }

    /// A field's cells are its backing and the overlays over it; each that
    /// changed must be covered.
    fn cells_covered(&self, fragment: u64, field: i32) -> Result<Option<&'static Exception>, ()> {
        let mut exception = None;
        let backing = Part::FieldData { fragment, field };
        if self.window.changed(&backing) {
            exception = self.covered(&backing)?;
        }
        let [was, now] = [self.read, self.latest].map(|manifest| {
            manifest
                .fragment_by_id(fragment)
                .map(|fragment| overlays_over(fragment, field))
        });
        if was != now {
            let covered = if self.in_latest(field) && self.declares(&Part::Overlays(fragment)) {
                None
            } else {
                Some(self.overlay_exception(fragment, field).ok_or(())?)
            };
            exception = exception.or(covered);
        }
        Ok(exception)
    }

    fn overlay_exception(&self, fragment: u64, field: i32) -> Option<&'static Exception> {
        if let Some(exception) = self.removal_or_drop(fragment, Some(field)) {
            return Some(exception);
        }
        let (was, now) = self.in_both(fragment)?;
        if now.overlays.starts_with(&was.overlays) {
            return Some(&OVERLAYS_COMMUTE);
        }
        // Tombstoned in an overlay the transaction read: see
        // `NEWER_OVERLAYS_KEPT`.
        let keeps_newer_overlays = match self.operation {
            Operation::DataReplacement { .. } => true,
            Operation::Update { .. } => self.declares(&Part::Overlays(fragment)),
            _ => false,
        };
        (keeps_newer_overlays
            && self.window.changed(&Part::FieldData { fragment, field })
            && overlays_over(now, field).len() < overlays_over(was, field).len())
        .then_some(&NEWER_OVERLAYS_KEPT)
    }

    /// The exception for a part of a fragment removed as a data change, or
    /// of a field dropped.
    fn removal_or_drop(&self, fragment: u64, field: Option<i32>) -> Option<&'static Exception> {
        if self.latest.fragment_by_id(fragment).is_none()
            && !self.compacts(fragment)
            && self.declares(&Part::DataFiles(fragment))
            && self.declared(&Part::Deletions(fragment))
        {
            return Some(&REMOVAL_DISCARDS);
        }
        self.drop_of(field?)
    }

    /// Whether the transaction moves `fragment`'s rows out before removing it,
    /// carrying the overlays and row versions it read.
    fn compacts(&self, fragment: u64) -> bool {
        match self.operation {
            Operation::Rewrite { .. } => true,
            Operation::CompositeOperation(set) => set.iter_actions().any(|action| {
                matches!(action, Action::RemoveFragment(remove)
                    if remove.fragment() == Ref::Committed(fragment) && !remove.is_data_change())
            }),
            _ => false,
        }
    }

    fn drop_of(&self, field: i32) -> Option<&'static Exception> {
        (!self.in_latest(field) && self.declared(&Part::FieldDefinition(field)))
            .then_some(&DROP_TOMBSTONES)
    }

    fn exception(&self, part: &Part) -> Option<&'static Exception> {
        match part {
            Part::FieldData { fragment, field } => self.removal_or_drop(*fragment, Some(*field)),
            Part::Overlays(fragment) => {
                if let Some(exception) = self.removal_or_drop(*fragment, None) {
                    return Some(exception);
                }
                let (was, now) = self.in_both(*fragment)?;
                now.overlays
                    .starts_with(&was.overlays)
                    .then_some(&OVERLAYS_COMMUTE)
            }
            Part::RowVersions(fragment) => {
                if let Some(exception) = self.removal_or_drop(*fragment, None) {
                    return Some(exception);
                }
                let (was, now) = self.in_both(*fragment)?;
                (was.row_id_meta == now.row_id_meta
                    && was.created_at_version_meta == now.created_at_version_meta
                    && self.declares(&Part::FragmentExists(*fragment)))
                .then_some(&RESTAMP_COMMUTES)
            }
            Part::Map(ConfigMap::Field(field))
            | Part::MapEntry {
                map: ConfigMap::Field(field),
                ..
            } => self.drop_of(*field),
            Part::FieldDefinition(field) => (self.only_gained_children(*field)
                && self.declares(&Part::FieldExists(*field)))
            .then_some(&CHILD_ADDED),
            Part::NewRowSchema => self.new_row_schema_serialized().then_some(&NEW_ROW_SCHEMA),
            // Fragments pruned of a dropped field's files and overlays, which
            // the fragment parts compare with the field tombstoned.
            Part::Fragments => self
                .read_fields()
                .into_iter()
                .any(|field| !self.in_latest(field) && self.declared(&Part::FieldDefinition(field)))
                .then_some(&DROP_TOMBSTONES),
            _ => None,
        }
    }

    /// Whether children added after those it had are all that changed in
    /// `field`'s definition.
    fn only_gained_children(&self, field: i32) -> bool {
        let (Some(was), Some(now)) = (
            self.read.schema.field_by_id(field),
            self.latest.schema.field_by_id(field),
        ) else {
            return false;
        };
        let (name, nullable, logical_type, children) = window::definition(was);
        let (new_name, new_nullable, new_logical_type, new_children) = window::definition(now);
        (name, nullable, logical_type) == (new_name, new_nullable, new_logical_type)
            && new_children.starts_with(&children)
    }

    /// Whether every change that moved [`Part::NewRowSchema`] is serialized
    /// by another part or forbid of the footprint.
    fn new_row_schema_serialized(&self) -> bool {
        let forbids_inserts = self
            .footprint
            .forbids
            .iter()
            .any(|(forbid, _)| matches!(forbid, Forbid::Inserts));
        self.latest.schema.fields_pre_order().all(|field| {
            match self.read.schema.field_by_id(field.id) {
                Some(was) if was.nullable && !field.nullable => {
                    self.declares(&Part::FieldDefinition(field.id)) && forbids_inserts
                }
                Some(_) => true,
                None if !field.nullable => forbids_inserts,
                None if self.read.schema.field_by_id(field.parent_id).is_some() => {
                    self.declares(&Part::FieldExists(field.parent_id))
                }
                None => true,
            }
        })
    }

    /// Checks that each exclusive write is recorded as a [`Forbid`] too, so
    /// that it collides with a concurrent one in either order.
    fn check_exclusive_writes(&self, violations: &mut Vec<Violation>) {
        let did = &self.footprint.did;
        let forbids = |wanted: Forbid| {
            self.footprint
                .forbids
                .iter()
                .any(|(forbid, _)| *forbid == wanted)
        };
        let mut missing = |fact: &'static str, detail: String| {
            violations.push(Violation::MissingFact { fact, detail });
        };
        for write in &did.index_writes {
            if !forbids(Forbid::IndexWrite(write.clone())) {
                missing("Forbid.IndexWrite", write.name.clone());
            }
        }
        for segment in &did.edited_segments {
            if !forbids(Forbid::SegmentEdit(*segment)) {
                missing("Forbid.SegmentEdit", segment.to_string());
            }
        }
        let mut claimed = RoaringTreemap::new();
        for (forbid, _) in &self.footprint.forbids {
            if let Forbid::RowIds(row_ids) = forbid {
                claimed |= row_ids;
            }
        }
        if !did.supplied_row_ids.is_subset(&claimed) {
            missing(
                "Forbid.RowIds",
                format!("{:?}", &did.supplied_row_ids - &claimed),
            );
        }
    }

    /// Checks the facts of [`Did`] a manifest diff shows.
    ///
    /// Not checked, because a diff cannot show them: `relocated_rows_from` (a
    /// removed fragment and a new one do not say whether rows moved between
    /// them), `inserted_keys` (key values live in data files), `reset_table`,
    /// and `opaque`, which skips the check.
    fn check_did(&self, violations: &mut Vec<Violation>, exceptions: &mut Vec<&'static str>) {
        self.check_exclusive_writes(violations);
        let did = &self.footprint.did;
        if did.reset_table {
            exceptions.push(RESET.name);
            return;
        }
        let mut missing = |fact: &'static str, detail: String| {
            violations.push(Violation::MissingFact { fact, detail });
        };
        let read_ids: HashSet<u64> = self
            .read
            .fragments
            .iter()
            .map(|fragment| fragment.id)
            .collect();
        let new_fragments: Vec<&Fragment> = self
            .latest
            .fragments
            .iter()
            .filter(|fragment| !read_ids.contains(&fragment.id))
            .collect();

        // More rows arrived than left: some are new.
        let live = |fragment: &Fragment| {
            let deleted = fragment
                .deletion_file
                .as_ref()
                .and_then(|file| file.num_deleted_rows)
                .unwrap_or(0);
            fragment.physical_rows.unwrap_or(0) - deleted
        };
        let arrived: usize = new_fragments.iter().map(|fragment| live(fragment)).sum();
        let left: usize = self
            .read
            .fragments
            .iter()
            .map(|was| match self.latest.fragment_by_id(was.id) {
                Some(now) => live(was).saturating_sub(live(now)),
                None => live(was),
            })
            .sum();
        if arrived > left && !did.inserted_rows {
            let claims_moved = matches!(self.operation, Operation::CompositeOperation(set)
            if set.iter_actions().all(|action| {
                !matches!(action, Action::AddFragment(_)) || !action.is_data_change()
            }));
            if claims_moved {
                exceptions.push(MOVED_ROWS_TRUSTED.name);
            } else {
                missing(
                    "Did.inserted_rows",
                    format!("{arrived} rows arrived, {left} left"),
                );
            }
        }

        // Row ids not assigned by this commit were supplied.
        let assigned = self.read.next_row_id..self.latest.next_row_id;
        for fragment in &new_fragments {
            let Some(RowIdMeta::Inline(data)) = &fragment.row_id_meta else {
                continue;
            };
            let supplied: RoaringTreemap = read_row_ids(data)
                .unwrap()
                .iter()
                .filter(|id| !assigned.contains(id))
                .collect();
            if !supplied.is_subset(&did.supplied_row_ids) {
                missing(
                    "Did.supplied_row_ids",
                    format!("fragment {} carries {supplied:?}", fragment.id),
                );
            }
        }

        // Values written into committed fragments.
        let writes_base_values = match self.operation {
            Operation::CompositeOperation(set) => set.iter_actions().all(|action| {
                !matches!(
                    action,
                    Action::AddDataFile(_) | Action::TombstoneFieldData(_)
                ) || action.is_data_change()
            }),
            Operation::DataReplacement { data_change, .. } => *data_change,
            Operation::Rewrite { .. } => false,
            _ => true,
        };
        for fragment in self.read.fragments.iter().map(|fragment| fragment.id) {
            let Some((was, now)) = self.in_both(fragment) else {
                continue;
            };
            if was.deletion_file != now.deletion_file && !did.modified_deletions.contains(&fragment)
            {
                missing("Did.modified_deletions", format!("fragment {fragment}"));
            }
            for field in self.read_fields() {
                if !self.in_latest(field) {
                    continue;
                }
                let overlaid = overlays_over(now, field)
                    .iter()
                    .any(|overlay| !was.overlays.contains(overlay));
                let rebacked =
                    writes_base_values && self.window.changed(&Part::FieldData { fragment, field });
                if (overlaid || rebacked) && !did.wrote_values.contains(&field) {
                    missing(
                        "Did.wrote_values",
                        format!("field {field} in fragment {fragment}"),
                    );
                }
                // An overlay over the field that no longer covers it.
                let superseded = overlays_over(was, field).into_iter().any(|overlay| {
                    !now.overlays.iter().any(|kept| {
                        kept.data_file.path == overlay.data_file.path
                            && kept.data_file.fields.contains(&field)
                    })
                });
                if superseded && !did.superseded_overlays.contains(&(fragment, field)) {
                    match self.overlay_exception(fragment, field) {
                        Some(exception) if *exception == NEWER_OVERLAYS_KEPT => {
                            exceptions.push(exception.name)
                        }
                        _ => missing(
                            "Did.superseded_overlays",
                            format!("field {field} in fragment {fragment}"),
                        ),
                    }
                }
            }
        }

        let latest_fields: HashSet<i32> = self
            .latest
            .schema
            .fields_pre_order()
            .map(|field| field.id)
            .collect();
        for field in self.read_fields() {
            if !latest_fields.contains(&field) && !did.removed_fields.contains(&field) {
                missing("Did.removed_fields", format!("field {field}"));
            }
        }
        let read_fields: HashSet<i32> = self.read_fields().into_iter().collect();
        if !latest_fields.is_subset(&read_fields) && !did.adds_field {
            missing("Did.adds_field", String::new());
        }
        // An action set's adds have no ids until it lands.
        if !matches!(self.operation, Operation::CompositeOperation(_)) {
            for field in latest_fields.difference(&read_fields) {
                if !did.added_fields.contains(field) {
                    missing("Did.added_fields", format!("field {field}"));
                }
            }
        }
        for field in self.read_fields() {
            if self.window.changed(&Part::FieldDefinition(field)) && !did.redefines_fields {
                if self.only_gained_children(field) {
                    exceptions.push(CHILD_REDEFINES_NOTHING.name);
                } else {
                    missing("Did.redefines_fields", format!("field {field}"));
                }
            }
        }
        if self.window.changed(&Part::Schema) && !did.has_schema_changes {
            missing("Did.has_schema_changes", String::new());
        }

        self.check_index_facts(&mut missing, exceptions);
    }

    /// The segment a legacy rewrite replaced with `segment`, if it declares
    /// that.
    fn remapped_from(&self, segment: Uuid) -> Option<&IndexMetadata> {
        let Operation::Rewrite {
            rewritten_indices, ..
        } = self.operation
        else {
            return None;
        };
        let remap = rewritten_indices
            .iter()
            .find(|remap| remap.new_id == segment)?;
        self.footprint
            .did
            .edited_segments
            .contains(&remap.old_id)
            .then(|| {
                self.read_indices
                    .iter()
                    .find(|was| was.uuid == remap.old_id)
            })?
    }

    fn check_index_facts(
        &self,
        missing: &mut impl FnMut(&'static str, String),
        exceptions: &mut Vec<&'static str>,
    ) {
        let did = &self.footprint.did;
        let any_write = |name: &str, holds: &dyn Fn(&IndexWrite) -> bool| {
            did.index_writes
                .iter()
                .any(|write| write.name == name && holds(write))
        };
        let logical = |index: &&IndexMetadata| index.name != FRAG_REUSE_INDEX_NAME;
        let history = |indices: &[IndexMetadata]| indices.iter().any(|index| !logical(&index));
        if history(self.read_indices) || history(self.latest_indices) {
            exceptions.push(FRAG_REUSE_HISTORY.name);
        }
        for now in self.latest_indices.iter().filter(logical) {
            let replaced = self.remapped_from(now.uuid);
            if replaced.is_some() {
                exceptions.push(REMAPPED_SEGMENT.name);
            }
            let was =
                replaced.or_else(|| self.read_indices.iter().find(|was| was.uuid == now.uuid));
            if was.is_none() && !any_write(&now.name, &|_| true) {
                missing(
                    "Did.index_writes",
                    format!("segment {} of {}", now.uuid, now.name),
                );
            }
            // Committed fragments the segment newly covers.
            let covered_before = was
                .and_then(|was| was.fragment_bitmap.clone())
                .unwrap_or_default();
            for fragment in now.fragment_bitmap.iter().flatten() {
                let fragment = u64::from(fragment);
                if covered_before.contains(fragment as u32)
                    || self.read.fragment_by_id(fragment).is_none()
                {
                    continue;
                }
                let declared = any_write(&now.name, &|write| {
                    write
                        .adds
                        .as_ref()
                        .is_none_or(|adds| adds.contains(&fragment))
                });
                if !declared {
                    missing(
                        "Did.index_writes.adds",
                        format!("fragment {fragment} under {}", now.name),
                    );
                }
            }
        }
        for was in self.read_indices.iter().filter(logical) {
            let now = self.latest_indices.iter().find(|now| now.uuid == was.uuid);
            if now.is_some_and(|now| now.fragment_bitmap == was.fragment_bitmap) {
                continue;
            }
            if did.edited_segments.contains(&was.uuid)
                || any_write(&was.name, &|write| write.replaces)
            {
                continue;
            }
            let rewritten = |fragment: u32| {
                was.fields.iter().any(|field| {
                    self.window.changed(&Part::FieldData {
                        fragment: u64::from(fragment),
                        field: *field,
                    })
                })
            };
            let derived = match (&was.fragment_bitmap, now) {
                (Some(before), Some(now)) => now
                    .fragment_bitmap
                    .as_ref()
                    .is_some_and(|after| {
                        after.is_subset(before) && (before - after).iter().all(rewritten)
                    })
                    .then_some(&COVERAGE_WITHDRAWN),
                (Some(before), None) => {
                    let has_another_segment = self
                        .latest_indices
                        .iter()
                        .any(|other| other.name == was.name);
                    let is_spent = before.iter().all(|fragment| {
                        self.latest.fragment_by_id(u64::from(fragment)).is_none()
                            || rewritten(fragment)
                    });
                    (has_another_segment && is_spent).then_some(&SPENT_SEGMENT)
                }
                (None, _) => None,
            };
            match derived {
                Some(exception) => exceptions.push(exception.name),
                None => missing(
                    "Did.edited_segments",
                    format!("segment {} of {}", was.uuid, was.name),
                ),
            }
        }
    }
}

fn assert_declared(case: &Case) -> Result<(), String> {
    match check(case) {
        Finding::Stated { violations, .. } if !violations.is_empty() => Err(format!(
            "{:?} on {:?} leaves undeclared {violations:?}",
            case.names, case.fixture
        )),
        _ => Ok(()),
    }
}

/// Every unit and named operation alone, so a failure names its culprit.
#[rstest]
fn test_each_footprint_declares_what_apply_does(
    #[values(Fixture::Plain, Fixture::StableRowIds, Fixture::MemWal)] fixture: Fixture,
) {
    let failures: Vec<String> = single_cases(fixture)
        .iter()
        .filter_map(|case| assert_declared(case).err())
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// Every unit and named operation alone applies, so the property below
/// checks them rather than discarding them.
#[rstest]
fn test_each_single_case_applies(
    #[values(Fixture::Plain, Fixture::StableRowIds, Fixture::MemWal)] fixture: Fixture,
) {
    let discarded: Vec<_> = single_cases(fixture)
        .into_iter()
        .filter_map(|case| match check(&case) {
            Finding::Discarded(error) => Some(format!("{:?}: {error}", case.names)),
            _ => None,
        })
        .collect();
    assert!(
        discarded.is_empty(),
        "do not apply:\n{}",
        discarded.join("\n")
    );
}

/// Each exception is used by some single case: one no case needs is dead.
#[test]
fn test_every_exception_is_needed() {
    let used: HashSet<&str> = [Fixture::Plain, Fixture::StableRowIds]
        .into_iter()
        .flat_map(single_cases)
        .filter_map(|case| match check(&case) {
            Finding::Stated { exceptions, .. } => Some(exceptions),
            _ => None,
        })
        .flatten()
        .collect();
    let unused: Vec<_> = EXCEPTIONS
        .iter()
        .filter(|exception| !used.contains(exception.name))
        .map(|exception| exception.name)
        .collect();
    assert!(unused.is_empty(), "no case needs {unused:?}");
}

/// Each known gap is still a gap, so a fix removes its entry.
#[test]
fn test_every_known_gap_is_live() {
    for gap in KNOWN_GAPS {
        assert!(gap.reason.starts_with("suspected bug:"), "{}", gap.reason);
        let live = [Fixture::Plain, Fixture::StableRowIds]
            .into_iter()
            .flat_map(single_cases)
            .filter(|case| gap.cases.contains(&case.names[0]))
            .any(|case| {
                let mut unexcused = case;
                unexcused.names = vec![];
                matches!(check(&unexcused), Finding::Stated { violations, .. }
                    if violations.iter().any(|violation| violation.kind() == gap.violation))
            });
        assert!(
            live,
            "{:?} no longer miss {}: {}",
            gap.cases, gap.violation, gap.reason
        );
    }
}

const PROPERTY_CASES: u32 = 256;

proptest! {
    #![proptest_config(Config {
        cases: PROPERTY_CASES,
        failure_persistence: None,
        ..Config::default()
    })]

    #[test]
    fn test_footprints_declare_what_apply_does(case in arbitrary_case()) {
        assert_declared(&case).map_err(TestCaseError::fail)?;
    }
}

/// The generator builds cases that apply and that state their footprint:
/// a discarded or opaque case checks nothing.
#[test]
fn test_the_generator_builds_stated_cases() {
    let mut runner = TestRunner::deterministic();
    let strategy = arbitrary_case();
    let (mut discarded, mut opaque) = (0, 0);
    for _ in 0..PROPERTY_CASES {
        let case = strategy.new_tree(&mut runner).unwrap().current();
        match check(&case) {
            Finding::Discarded(_) => discarded += 1,
            Finding::Opaque => opaque += 1,
            Finding::Stated { .. } => {}
        }
    }
    assert!(
        discarded * 4 < PROPERTY_CASES && opaque * 10 < PROPERTY_CASES,
        "of {PROPERTY_CASES} cases, {discarded} discarded and {opaque} opaque"
    );
}
