// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Checks that a footprint declares everything apply changes.
//!
//! Each case applies one transaction to a small table and compares the
//! manifests before and after:
//!
//! - Every [`Part`] that differs must be covered by the footprint. A
//!   transaction that leaves one out can land over a concurrent write of that
//!   part and revert it.
//! - [`Did`] must record every fact the comparison can show, such as a field
//!   removed. The [`Forbid`]s of a transaction landing later miss one left out.
//! - Each exclusive write in [`Did`] (a supplied row id, an index write, a
//!   segment edit) must also be a [`Forbid`].
//!
//! The comparison cannot show the other forbids, which are preconditions, or a
//! part restated with the value it was read at, which can still revert a
//! concurrent write. Those are left to the pair tests.
//!
//! # When a case fails
//!
//! - Usually the footprint is wrong: declare the part, or record the fact.
//! - If no concurrent write can be lost without the declaration, add an
//!   [`Exception`] whose doc says why, list it in [`EXCEPTIONS`], return it
//!   where the violation is reported (`Diff::exception` for most parts), and
//!   add a case that needs it.
//! - If it is a bug to fix later, add a [`KnownGap`].
//!
//! # When a changed part is covered
//!
//! - The footprint declares it, or declares a part that includes it. Any piece
//!   of a fragment includes the fragment's existence, a field's definition
//!   includes the field's existence, and a map includes its entries. The schema
//!   includes every schema part, and the fragment list every fragment part.
//! - It is an aggregate (the schema, the fragment list, a map, a fragment's
//!   data files or overlays, the data an index was built from, a field's type
//!   identity), and either finer parts that changed explain it, which are
//!   checked on their own, or something the transaction minted does, which no
//!   concurrent writer can name.
//! - It is a field's cells, and each half that changed is covered: the backing
//!   ([`Part::FieldData`]) and the overlays over it.
//! - An [`Exception`] applies.

mod catalog;

use super::*;
use crate::format::IndexMetadata;
use crate::format::overlay::DataOverlayFile;
use crate::rowids::read_row_ids;
use crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use catalog::{Case, Fixture, arbitrary_case, fixture, single_cases};
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config, TestRunner};

/// Why a change goes undeclared, or a fact unrecorded, by design.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Exception {
    /// A table reset preempts everything that read before it
    /// (`Did::reset_table`), and a pending reset wins over what landed since it
    /// read; it keeps the config, table metadata and bases, so it declares
    /// those it sets.
    Reset,
    /// Overlays only appended commute with each other and with a re-encode
    /// beneath them; new base values are caught by `Forbid::OverlaySuperseded`
    /// and moved rows by `Forbid::RelocationFrom`.
    OverlaysCommute,
    /// A fragment removed as a data change discards concurrent overlays and
    /// restamps with it; it declares its data files and deletions, which it
    /// must see as read.
    RemovalDiscards,
    /// A restamp of rows' last-updated versions only needs the fragment to
    /// stay; a compaction carrying the versions it read declares `RowVersions`
    /// and sees it.
    RestampCommutes,
    /// A drop tombstones the field out of every fragment and takes its metadata
    /// with it; it declares the field's definition, and every writer of the
    /// field declares that the field exists, or leaves the field out of the
    /// fragments it mints (`Rebase::dropped_fields`).
    DropTombstones,
    /// A child added under a committed struct needs only the struct to exist;
    /// it commutes with other edits of the struct, and a writer of rows sees it
    /// through `Part::NewRowSchema`.
    ChildAdded,
    /// A pending MemWAL write need not see a child added under a struct
    /// (`Forbid::FieldsRedefined`): a row still in the WAL reads the child back
    /// as null, and one it writes to the table declares `Part::NewRowSchema`;
    /// attaching the MemWAL first and adding the child after is accepted too.
    ChildRedefinesNothing,
    /// `Part::NewRowSchema` is declared by writers of rows and values; the
    /// change that moves it is serialized by the field's definition, its
    /// parent's existence, or `Forbid::Inserts` for a new required column.
    NewRowSchema,
    /// Apply withdraws index coverage of rewritten fragments from the latest
    /// indices on every attempt, so a withdrawal is derived, not a write that
    /// can be lost.
    CoverageWithdrawn,
    /// On every attempt apply discards an index segment left with no live
    /// coverage while the index has another
    /// (`Transaction::retain_relevant_indices`); an edit of the segment landing
    /// later is rejected as it applies, not lost.
    SpentSegment,
    /// A segment a legacy Rewrite remapped declares an edit of the one it
    /// replaces, which every writer of that segment sees; it brings no other
    /// committed fragment under the index, and a writer that replaces the index
    /// by name reaches it too.
    RemappedSegment,
    /// A legacy DataReplacement tombstones only overlays committed by its read
    /// version, and a legacy Update declares the fragment's overlays, so
    /// neither discards a newer one; an overlay landing after either stays on
    /// top.
    NewerOverlaysKept,
    /// A fragment added with `data_change: false` declares moved rows, not new
    /// ones; apply does not check that they came from a fragment the
    /// transaction removes.
    MovedRowsTrusted,
    /// The fragment reuse index is a history of compactions, not a logical
    /// index: a transition is appended, and concurrent compactions of other
    /// fragments commute.
    FragReuseHistory,
}

/// Every [`Exception`], for `test_every_exception_is_needed`. The compiler does
/// not check this list, so add new variants here.
const EXCEPTIONS: &[Exception] = &[
    Exception::FragReuseHistory,
    Exception::MovedRowsTrusted,
    Exception::Reset,
    Exception::OverlaysCommute,
    Exception::RemovalDiscards,
    Exception::RestampCommutes,
    Exception::DropTombstones,
    Exception::ChildAdded,
    Exception::ChildRedefinesNothing,
    Exception::NewRowSchema,
    Exception::CoverageWithdrawn,
    Exception::SpentSegment,
    Exception::RemappedSegment,
    Exception::NewerOverlaysKept,
];

/// A suspected bug: a fact some cases fail to record by mistake, not by design.
struct KnownGap {
    /// The catalog entries whose presence in a case excuses the violation.
    cases: &'static [&'static str],
    /// As [`Violation::MissingFact`] names it.
    fact: &'static str,
    /// What is lost, and how to reproduce it.
    reason: &'static str,
}

impl KnownGap {
    fn explains(&self, violation: &Violation) -> bool {
        matches!(violation, Violation::MissingFact { fact, .. } if *fact == self.fact)
    }
}

const KNOWN_GAPS: &[KnownGap] = &[KnownGap {
    cases: &[
        "Rewrite",
        "Rewrite_remapping_an_index",
        "Rewrite_with_deletions",
    ],
    fact: "Did.supplied_row_ids",
    reason: "on a table with stable row ids, a legacy Rewrite's new fragments \
             carry the row ids of the rows they keep, but its footprint does not record them, \
             so a pending writer's Forbid::RowIds over the same ids misses it; the action-set \
             compaction records them. Repro: Rewrite of fragment 0 into one fragment carrying \
             row ids 0..3, read at the stable fixture",
}];

#[derive(Debug, PartialEq)]
enum Violation {
    Undeclared(Part),
    MissingFact { fact: &'static str, detail: String },
}

/// What checking a case found.
enum Finding {
    /// Apply rejected the transaction, for this reason.
    Discarded(String),
    /// The footprint cannot be stated, so it conflicts with everything.
    Opaque,
    Stated {
        violations: Vec<Violation>,
        exceptions: Vec<Exception>,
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
    let mut report = Report::default();
    for part in diff.universe() {
        if !diff.window.changed(&part) {
            continue;
        }
        match diff.covered(&part) {
            Ok(Some(exception)) => report.excuse(exception),
            Ok(None) => {}
            Err(()) => report.violations.push(Violation::Undeclared(part)),
        }
    }
    diff.check_did(&mut report);
    let Report {
        mut violations,
        mut exceptions,
    } = report;
    violations.retain(|violation| {
        !KNOWN_GAPS.iter().any(|gap| {
            gap.cases.iter().any(|name| case.names.contains(name)) && gap.explains(violation)
        })
    });
    exceptions.sort_unstable();
    exceptions.dedup();
    Finding::Stated {
        violations,
        exceptions,
    }
}

/// What checking a footprint against a manifest diff turned up.
#[derive(Default)]
struct Report {
    violations: Vec<Violation>,
    exceptions: Vec<Exception>,
}

impl Report {
    fn missing(&mut self, fact: &'static str, detail: String) {
        self.violations
            .push(Violation::MissingFact { fact, detail });
    }

    fn excuse(&mut self, exception: Exception) {
        self.exceptions.push(exception);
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
            let mut map_keys: Vec<String> = keys(window::map_of(self.read, &map))
                .chain(keys(window::map_of(self.latest, &map)))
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

    /// How `part`, which changed, is covered: `Ok(None)` by the footprint,
    /// `Ok(Some(..))` by an exception, `Err` not at all.
    fn covered(&self, part: &Part) -> Result<Option<Exception>, ()> {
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
            return Ok(Some(Exception::Reset));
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
            Part::Map(map) => {
                matches!(map, ConfigMap::Field(id) if changed(Part::FieldExists(*id)))
                    || keys(window::map_of(self.read, map))
                        .chain(keys(window::map_of(self.latest, map)))
                        .any(|key| {
                            changed(Part::MapEntry {
                                map: map.clone(),
                                key: key.clone(),
                            })
                        })
            }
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
    fn cells_covered(&self, fragment: u64, field: i32) -> Result<Option<Exception>, ()> {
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

    fn overlay_exception(&self, fragment: u64, field: i32) -> Option<Exception> {
        if let Some(exception) = self.removal_or_drop(fragment, Some(field)) {
            return Some(exception);
        }
        let (was, now) = self.in_both(fragment)?;
        if now.overlays.starts_with(&was.overlays) {
            return Some(Exception::OverlaysCommute);
        }
        // The operations that tombstone only overlays they read or declared; see
        // [`Exception::NewerOverlaysKept`].
        let keeps_newer_overlays = match self.operation {
            Operation::DataReplacement { .. } => true,
            Operation::Update { .. } => self.declares(&Part::Overlays(fragment)),
            _ => false,
        };
        (keeps_newer_overlays
            && self.window.changed(&Part::FieldData { fragment, field })
            && overlays_over(now, field).len() < overlays_over(was, field).len())
        .then_some(Exception::NewerOverlaysKept)
    }

    /// The exception for a part of a fragment removed as a data change, or
    /// of a field dropped.
    fn removal_or_drop(&self, fragment: u64, field: Option<i32>) -> Option<Exception> {
        if self.latest.fragment_by_id(fragment).is_none()
            && !self.compacts(fragment)
            && self.declares(&Part::DataFiles(fragment))
            && self.declared(&Part::Deletions(fragment))
        {
            return Some(Exception::RemovalDiscards);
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

    fn drop_of(&self, field: i32) -> Option<Exception> {
        (!self.in_latest(field) && self.declared(&Part::FieldDefinition(field)))
            .then_some(Exception::DropTombstones)
    }

    fn exception(&self, part: &Part) -> Option<Exception> {
        match part {
            Part::FieldData { fragment, field } => self.removal_or_drop(*fragment, Some(*field)),
            Part::Overlays(fragment) => {
                if let Some(exception) = self.removal_or_drop(*fragment, None) {
                    return Some(exception);
                }
                let (was, now) = self.in_both(*fragment)?;
                now.overlays
                    .starts_with(&was.overlays)
                    .then_some(Exception::OverlaysCommute)
            }
            Part::RowVersions(fragment) => {
                if let Some(exception) = self.removal_or_drop(*fragment, None) {
                    return Some(exception);
                }
                let (was, now) = self.in_both(*fragment)?;
                (was.row_id_meta == now.row_id_meta
                    && was.created_at_version_meta == now.created_at_version_meta
                    && self.declares(&Part::FragmentExists(*fragment)))
                .then_some(Exception::RestampCommutes)
            }
            Part::Map(ConfigMap::Field(field))
            | Part::MapEntry {
                map: ConfigMap::Field(field),
                ..
            } => self.drop_of(*field),
            Part::FieldDefinition(field) => (self.only_gained_children(*field)
                && self.declares(&Part::FieldExists(*field)))
            .then_some(Exception::ChildAdded),
            Part::NewRowSchema => self
                .new_row_schema_serialized()
                .then_some(Exception::NewRowSchema),
            // Fragments pruned of a dropped field's files and overlays, which
            // the fragment parts compare with the field tombstoned.
            Part::Fragments => self
                .read_fields()
                .into_iter()
                .any(|field| !self.in_latest(field) && self.declared(&Part::FieldDefinition(field)))
                .then_some(Exception::DropTombstones),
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
    fn check_exclusive_writes(&self, report: &mut Report) {
        let did = &self.footprint.did;
        let forbids = |wanted: Forbid| {
            self.footprint
                .forbids
                .iter()
                .any(|(forbid, _)| *forbid == wanted)
        };
        for write in &did.index_writes {
            if !forbids(Forbid::IndexWrite(write.clone())) {
                report.missing("Forbid.IndexWrite", write.name.clone());
            }
        }
        for segment in &did.edited_segments {
            if !forbids(Forbid::SegmentEdit(*segment)) {
                report.missing("Forbid.SegmentEdit", segment.to_string());
            }
        }
        let mut claimed = RoaringTreemap::new();
        for (forbid, _) in &self.footprint.forbids {
            if let Forbid::RowIds(row_ids) = forbid {
                claimed |= row_ids;
            }
        }
        if !did.supplied_row_ids.is_subset(&claimed) {
            report.missing(
                "Forbid.RowIds",
                format!("{:?}", &did.supplied_row_ids - &claimed),
            );
        }
    }

    /// Checks the facts of [`Did`] a manifest diff shows.
    fn check_did(&self, report: &mut Report) {
        // Listed without `..`, so that a new fact has to be placed here.
        let Did {
            // Checked by `check_new_rows`.
            inserted_rows: _,
            supplied_row_ids: _,
            // By `check_committed_fragments`.
            modified_deletions: _,
            wrote_values: _,
            superseded_overlays: _,
            // By `check_schema_facts`.
            removed_fields: _,
            adds_field: _,
            added_fields: _,
            redefines_fields: _,
            has_schema_changes: _,
            // By `check_index_facts`.
            index_writes: _,
            edited_segments: _,
            // Not shown by a diff: a removed fragment and a new one do not say
            // whether rows moved between them, and key values live in data
            // files.
            relocated_rows_from: _,
            inserted_keys: _,
            reset_table,
            // `check` returns before this.
            opaque: _,
        } = &self.footprint.did;
        self.check_exclusive_writes(report);
        if *reset_table {
            report.excuse(Exception::Reset);
            return;
        }
        self.check_new_rows(report);
        self.check_committed_fragments(report);
        self.check_schema_facts(report);
        self.check_index_facts(report);
    }

    /// Rows and row ids that arrive in new fragments.
    fn check_new_rows(&self, report: &mut Report) {
        let did = &self.footprint.did;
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
                report.excuse(Exception::MovedRowsTrusted);
            } else {
                report.missing(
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
                report.missing(
                    "Did.supplied_row_ids",
                    format!("fragment {} carries {supplied:?}", fragment.id),
                );
            }
        }
    }

    /// Deletions, values and overlays written into committed fragments.
    fn check_committed_fragments(&self, report: &mut Report) {
        let did = &self.footprint.did;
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
                report.missing("Did.modified_deletions", format!("fragment {fragment}"));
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
                    report.missing(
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
                        Some(exception @ Exception::NewerOverlaysKept) => report.excuse(exception),
                        _ => report.missing(
                            "Did.superseded_overlays",
                            format!("field {field} in fragment {fragment}"),
                        ),
                    }
                }
            }
        }
    }

    /// Fields added, removed and redefined.
    fn check_schema_facts(&self, report: &mut Report) {
        let did = &self.footprint.did;
        let latest_fields: HashSet<i32> = self
            .latest
            .schema
            .fields_pre_order()
            .map(|field| field.id)
            .collect();
        for field in self.read_fields() {
            if !latest_fields.contains(&field) && !did.removed_fields.contains(&field) {
                report.missing("Did.removed_fields", format!("field {field}"));
            }
        }
        let read_fields: HashSet<i32> = self.read_fields().into_iter().collect();
        if !latest_fields.is_subset(&read_fields) && !did.adds_field {
            report.missing("Did.adds_field", String::new());
        }
        // An action set's adds have no ids until it lands.
        if !matches!(self.operation, Operation::CompositeOperation(_)) {
            for field in latest_fields.difference(&read_fields) {
                if !did.added_fields.contains(field) {
                    report.missing("Did.added_fields", format!("field {field}"));
                }
            }
        }
        for field in self.read_fields() {
            if self.window.changed(&Part::FieldDefinition(field)) && !did.redefines_fields {
                if self.only_gained_children(field) {
                    report.excuse(Exception::ChildRedefinesNothing);
                } else {
                    report.missing("Did.redefines_fields", format!("field {field}"));
                }
            }
        }
        if self.window.changed(&Part::Schema) && !did.has_schema_changes {
            report.missing("Did.has_schema_changes", String::new());
        }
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

    /// Index segments added, edited and dropped, and the coverage they gain.
    fn check_index_facts(&self, report: &mut Report) {
        let did = &self.footprint.did;
        let any_write = |name: &str, holds: &dyn Fn(&IndexWrite) -> bool| {
            did.index_writes
                .iter()
                .any(|write| write.name == name && holds(write))
        };
        let logical = |index: &&IndexMetadata| index.name != FRAG_REUSE_INDEX_NAME;
        let history = |indices: &[IndexMetadata]| indices.iter().any(|index| !logical(&index));
        if history(self.read_indices) || history(self.latest_indices) {
            report.excuse(Exception::FragReuseHistory);
        }
        for now in self.latest_indices.iter().filter(logical) {
            let replaced = self.remapped_from(now.uuid);
            if replaced.is_some() {
                report.excuse(Exception::RemappedSegment);
            }
            let was =
                replaced.or_else(|| self.read_indices.iter().find(|was| was.uuid == now.uuid));
            if was.is_none() && !any_write(&now.name, &|_| true) {
                report.missing(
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
                    report.missing(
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
                    .then_some(Exception::CoverageWithdrawn),
                (Some(before), None) => {
                    let has_another_segment = self
                        .latest_indices
                        .iter()
                        .any(|other| other.name == was.name);
                    let is_spent = before.iter().all(|fragment| {
                        self.latest.fragment_by_id(u64::from(fragment)).is_none()
                            || rewritten(fragment)
                    });
                    (has_another_segment && is_spent).then_some(Exception::SpentSegment)
                }
                (None, _) => None,
            };
            match derived {
                Some(exception) => report.excuse(exception),
                None => report.missing(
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
            "{:?} on {:?}: apply changes what the footprint does not declare: {violations:?}\n\
             See \"When a case fails\" in footprint/tests/completeness.rs",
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

/// Every unit and named operation alone applies: the other tests pass a case
/// that does not, without checking it.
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
    let used: HashSet<Exception> = [Fixture::Plain, Fixture::StableRowIds]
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
        .filter(|exception| !used.contains(exception))
        .collect();
    assert!(
        unused.is_empty(),
        "no case needs {unused:?}: remove it, or add a case that does"
    );
}

/// Each known gap is still a gap, so a fix removes its entry.
#[test]
fn test_every_known_gap_is_live() {
    for gap in KNOWN_GAPS {
        let live = [Fixture::Plain, Fixture::StableRowIds]
            .into_iter()
            .flat_map(single_cases)
            .filter(|case| gap.cases.contains(&case.names[0]))
            .any(|case| {
                let mut unexcused = case;
                unexcused.names = vec![];
                matches!(check(&unexcused), Finding::Stated { violations, .. }
                    if violations.iter().any(|violation| gap.explains(violation)))
            });
        assert!(
            live,
            "{:?} no longer miss {}, so remove this entry from KNOWN_GAPS: {}",
            gap.cases, gap.fact, gap.reason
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
