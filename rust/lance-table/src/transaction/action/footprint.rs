// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Whether a pending transaction can still land on the commits that landed
//! after it read.
//!
//! A pending transaction states the parts of the table it reads or writes
//! ([`Part`]). The commits since it read are seen as one change of state, from
//! the manifest it read (on a retry, the previous attempt's latest) to the
//! latest one ([`Window`]); a part that differs between the two is a conflict.
//! Reads and writes are treated alike, so of two writers of one part the first
//! to commit wins.
//!
//! What the manifests do not show, such as whether rows were inserted, is
//! recorded per committed transaction as what it [`Did`]. A pending
//! transaction states what it cannot land over as [`Forbid`]s, checked against
//! each committed transaction's [`Did`].
//!
//! ```text
//! pending Footprint                Window
//!   parts   --- looked up in -----> since manifest, latest manifest
//!                                   (differs between them: conflict)
//!   forbids --- checked against --> each committed transaction's Did
//!                                   (occurs in any: conflict)
//! ```
//!
//! A part is found by id in each manifest rather than by diffing them, so the
//! cost grows with what the pending transaction touches, not with the table.
//!
//! Each action states its parts in its own module. The named operations, which
//! have no actions to ask, are in `legacy`; the comparison is in `window`.

mod column_group;
mod legacy;
mod window;

pub use column_group::IndexOwners;
use column_group::ResolvedIndexOwner;
pub use window::Window;

use super::{Action, CompositeOperation, FieldRef, Ref};
use crate::format::key_existence::KeyExistenceFilter;
use crate::format::{BasePath, Manifest};
use crate::system_index::mem_wal::MEM_WAL_INDEX_NAME;
use crate::transaction::{Operation, Transaction, UpdateMap};
use lance_core::datatypes::{Field, Schema};
use roaring::RoaringTreemap;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;
use uuid::Uuid;

/// A part of the table's state, found by key in a manifest. Any change to it
/// between the read and the latest manifest is a conflict, except where the
/// part says otherwise.
///
/// Only parts the read version holds appear, plus reserved fragment ids: what
/// the transaction mints has no id until it lands, so nothing concurrent can
/// touch it.
///
/// Every field of a [`Fragment`](crate::format::Fragment) is compared by
/// exactly one part.
///
/// Ordered by how plainly a change to it explains a conflict, the plainest
/// first: when several changed, the first is the one reported.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Part {
    /// Whether one fragment is there at all.
    FragmentExists(u64),
    /// One fragment's data files, row count, clustering, and metadata.
    DataFiles(u64),
    /// One fragment's overlays.
    Overlays(u64),
    /// One fragment's row ids and the versions its rows were created and
    /// last updated at.
    RowVersions(u64),
    /// One fragment's deletion file.
    Deletions(u64),
    /// The data file and column backing one field in one fragment.
    FieldData { fragment: u64, field: i32 },
    /// The data an index segment was built from: the backing, in one fragment,
    /// of an indexed field and every field nested in or containing it. A
    /// fragment removed since is no change, since the segment then reaches its
    /// rows through the fragment reuse history or loses that coverage.
    ///
    /// TODO: replace with repairing index coverage after the check, which
    /// withdraws rewritten fragments instead of conflicting.
    IndexedFieldData { fragment: u64, field: i32 },
    /// What a reader sees of one field in one fragment: its data and the
    /// overlays over it.
    Cells { fragment: u64, field: i32 },
    /// Whether a field is in the schema.
    FieldExists(i32),
    /// A field's definition: its name, type, nullability, and children.
    FieldDefinition(i32),
    /// A field's id and type, its ancestors, and its ordered descendant shape.
    /// Renames, metadata, and nullability changes preserve this identity.
    FieldTypeIdentity(i32),
    /// The schema new rows and values are written in. It changes when a field
    /// becomes required, or a child is added under a committed field, which a
    /// stale writer may write packed without the child.
    NewRowSchema,
    /// The whole schema: every field and all its metadata.
    Schema,
    /// Every fragment.
    Fragments,
    /// One key of one of the manifest's string maps.
    MapEntry { map: ConfigMap, key: String },
    /// One of the manifest's string maps, every key included.
    Map(ConfigMap),
    /// Whether a base by this name exists.
    BaseName(String),
    /// Whether a base at this location exists.
    BaseLocation(String),
    /// The whole column-group state: definitions, pointers to group objects,
    /// the group-id high-water mark and the sharded schema directory.
    ///
    /// The storage object of a group is content addressed, so its pointer
    /// changes whenever the group's data, indices or coverage do. A pending
    /// transaction that changes or depends on group state touches this part;
    /// a V2 group-index action touches only its group's definition instead, so
    /// a committed group-state change elsewhere does not block it.
    ColumnGroupSet,
    /// The set of non-empty `(name, version)` keys of the column groups.
    ColumnGroupName,
    /// One group's definition: whether it exists and its name, version,
    /// members and data base.
    ColumnGroupDefinition(u32),
    /// One group's data and index state: its definition, the pointer to its
    /// storage object, and the root files carrying its member fields.
    ColumnGroupData(u32),
    /// The root data files carrying one field, which a group change that adds
    /// or removes the field must not race with.
    ColumnGroupFieldData(i32),
}

/// One of the string maps a manifest carries.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ConfigMap {
    /// Dataset config.
    Config,
    /// Table metadata.
    TableMetadata,
    /// Schema-level metadata.
    SchemaMetadata,
    /// One field's metadata, by field id.
    Field(i32),
}

/// What a committed transaction did that its manifests do not show, which a
/// pending one's [`Forbid`]s are checked against.
///
/// Set-valued facts are unioned over the whole transaction, so a forbid costs
/// one lookup per committed transaction.
#[derive(Debug, Clone, Default, PartialEq)]
struct Did {
    /// Changed schema structure or metadata, even if another action restored it.
    has_schema_changes: bool,
    /// Brought rows into the table that were not there before.
    /// Over-approximated: the rows a merge insert updates arrive in a new
    /// fragment too.
    inserted_rows: bool,
    /// Which keys the inserted rows carry, over which columns, one per
    /// [`AssertUniqueKeys`](super::AssertUniqueKeys).
    inserted_keys: Vec<Arc<KeyAssertion>>,
    /// Committed fields it wrote values for in committed fragments, in data
    /// files or overlays.
    wrote_values: HashSet<i32>,
    /// Committed fragments it moved rows out of into a fragment of its own, as
    /// a row-moving update does. The moved rows carry the values it read.
    relocated_rows_from: HashSet<u64>,
    /// Row ids its new fragments carry, reserved or kept by a compaction.
    supplied_row_ids: RoaringTreemap,
    /// What it wrote into logical indices.
    index_writes: Vec<IndexWrite>,
    /// Committed fields whose column-group membership or data base changed:
    /// a group action added, removed, or re-homed them. An index write over
    /// one of these fields cannot land over the change (B layout).
    changed_group_fields: HashSet<i32>,
    /// Index segments it removed or edited.
    edited_segments: HashSet<Uuid>,
    /// The (fragment, field) pairs it wrote new base values for, which
    /// tombstone every overlay on them as they land.
    superseded_overlays: HashSet<(u64, i32)>,
    /// Committed fragments whose deletion file changed.
    modified_deletions: HashSet<u64>,
    /// Committed fields it removed from the schema.
    removed_fields: HashSet<i32>,
    /// Added a field. Every field it removed then counts as replaced, as by a
    /// cast, renaming or not: a writer that bound the old id in a fragment of
    /// its own wrote values the new field would read back as null.
    adds_field: bool,
    /// The ids of the fields it added, when it names them (a legacy schema
    /// change does; an action-set add mints its id as it lands).
    added_fields: HashSet<i32>,
    /// Removed or redefined a committed field. A MemWAL write holds rows
    /// written against the fields as it read them, so it cannot land over
    /// this (see [`Self::write_index`]). The other way round, the manifest
    /// build refuses the changes a MemWAL cannot take
    /// ([`check_schema_change`](crate::system_index::mem_wal::check_schema_change)).
    redefines_fields: bool,
    /// Rewrote the table wholesale, preempting everything that read before
    /// it. Read only on the committed side: a pending reset touches no part
    /// itself, so it wins over what landed since it read.
    reset_table: bool,
    /// What it touched cannot be stated, so it conflicts with everything.
    opaque: bool,
}

/// Something a pending transaction cannot land over, checked against each
/// committed [`Did`].
///
/// An exclusive write (a supplied row id, an index write, a segment edit) is
/// recorded in both, so two such writes collide in either order.
#[derive(Debug, Clone, PartialEq)]
enum Forbid {
    /// No schema change while the read version still allowed field ID reuse.
    LegacySchemaChanges,
    /// No rows were inserted: rows prepared against an older schema may lack
    /// a value for, or hold a null in, a column made required since.
    Inserts,
    /// No values were written for this field, its struct ancestors, or its
    /// descendants, and no rows were inserted. For a transaction that
    /// validated or copied the values it read, such as a tightened
    /// nullability or a cast.
    ValueWrites(i32),
    /// No key this assertion covers was inserted, nor any value written into
    /// its key columns. One-way, like legacy merge insert: the assertion is a
    /// precondition of its own commit, not a table invariant.
    CollidingKeys(Arc<KeyAssertion>),
    /// No rows were moved out of this fragment, whose files the transaction
    /// writes: in either order, the moved rows lose the write.
    RelocationFrom(u64),
    /// No index coverage was added over these fragments, whose rows the
    /// transaction moves and remaps the indices for as of its read version.
    /// Dropping an index adds no coverage, so the remap misses nothing.
    IndexOver(HashSet<u64>),
    /// No new fragment carries any of these row ids: one id names one row.
    RowIds(RoaringTreemap),
    /// No write into the same index that this one cannot coexist with; see
    /// [`IndexWrite::conflicts_with`].
    IndexWrite(IndexWrite),
    /// No index was written over these fields (B layout): a group change that
    /// adds, removes, or re-homes them must not race with an index build or
    /// maintenance over them.
    IndexWriteOverFields(Vec<i32>),
    /// No group change added, removed, or re-homed any of these fields (B
    /// layout): an index write over them must not race with a group change.
    GroupChangeOverFields(Vec<i32>),
    /// No edit of this index segment.
    SegmentEdit(Uuid),
    /// No cast replaced this field, which the transaction binds in a fragment
    /// it mints: the new field would read those values back as null.
    /// A plain drop is adapted to after the check instead.
    FieldReplaced(i32),
    /// No committed field was removed or redefined: a MemWAL write holds rows
    /// written against the fields as they were.
    FieldsRedefined,
    /// No new base values were written for this field in this fragment: they
    /// tombstone every overlay on it as they land, this transaction's
    /// included, so its values would be lost without a trace.
    OverlaySuperseded { fragment: u64, field: i32 },
}

impl Forbid {
    /// Whether `theirs` did what this forbids, relating fields through
    /// `schema`, the window's `since` schema.
    fn occurs_in(
        &self,
        theirs: &Did,
        manifest: &Manifest,
        has_endpoint_schema_changes: bool,
    ) -> bool {
        let schema = &manifest.schema;
        match self {
            Self::LegacySchemaChanges => {
                !manifest.uses_non_reusable_field_ids()
                    && (theirs.has_schema_changes || has_endpoint_schema_changes)
            }
            Self::Inserts => theirs.inserted_rows,
            Self::ValueWrites(field) => {
                theirs.inserted_rows
                    || related_fields(schema, *field)
                        .iter()
                        .any(|field| theirs.wrote_values.contains(field))
            }
            Self::CollidingKeys(ours) => {
                let wrote_a_key_column = ours
                    .key_fields
                    .iter()
                    .filter_map(|field| field.committed())
                    .any(|field| theirs.wrote_values.contains(&field));
                // Inserted rows are compatible only if `theirs` asserted keys
                // over the same columns and the filters provably do not
                // intersect.
                let mut over_same_columns = theirs
                    .inserted_keys
                    .iter()
                    .filter(|their_keys| their_keys.key_fields == ours.key_fields)
                    .peekable();
                let may_collide = theirs.inserted_rows
                    && (over_same_columns.peek().is_none()
                        || over_same_columns.any(|their_keys| {
                            !matches!(ours.filter.intersects(&their_keys.filter), Ok((false, _)))
                        }));
                wrote_a_key_column || may_collide
            }
            Self::RelocationFrom(fragment) => theirs.relocated_rows_from.contains(fragment),
            Self::IndexOver(fragments) => theirs.index_writes.iter().any(|write| {
                write
                    .adds
                    .as_ref()
                    .is_none_or(|added| !added.is_disjoint(fragments))
            }),
            Self::RowIds(ours) => !ours.is_disjoint(&theirs.supplied_row_ids),
            Self::IndexWrite(ours) => theirs.index_writes.iter().any(|theirs| {
                // Shared-field conflicts between different logical indices are a
                // B-layout rule: on a plain table two indexes over one column
                // are independent. Any group-owned side selects it too, since
                // ownership itself is a B-layout concept.
                let b_layout = manifest.has_column_groups()
                    || ours.is_group_owned()
                    || theirs.is_group_owned();
                ours.conflicts_with(theirs, b_layout)
            }),
            Self::IndexWriteOverFields(fields) => theirs
                .index_writes
                .iter()
                .any(|write| write.fields.iter().any(|field| fields.contains(field))),
            Self::GroupChangeOverFields(fields) => theirs
                .changed_group_fields
                .iter()
                .any(|field| fields.contains(field)),
            Self::SegmentEdit(segment) => theirs.edited_segments.contains(segment),
            Self::OverlaySuperseded { fragment, field } => {
                theirs.superseded_overlays.contains(&(*fragment, *field))
            }
            Self::FieldReplaced(field) => {
                theirs.adds_field && theirs.removed_fields.contains(field)
            }
            Self::FieldsRedefined => theirs.redefines_fields,
        }
    }

    /// What a committed transaction did that this forbids, for a conflict's
    /// reason.
    fn collision(&self) -> Collision {
        match self {
            Self::LegacySchemaChanges => Collision::SchemaChanged,
            Self::Inserts => Collision::RowsInserted,
            Self::ValueWrites(field) => Collision::ValuesWritten(*field),
            Self::CollidingKeys(assertion) => Collision::KeysInserted(
                assertion
                    .key_fields
                    .iter()
                    .filter_map(|field| field.committed())
                    .collect(),
            ),
            Self::RelocationFrom(fragment) => Collision::RowsMoved(*fragment),
            Self::IndexOver(_) => Collision::IndexCoverageAdded,
            Self::RowIds(_) => Collision::RowIdsReused,
            Self::IndexWrite(write) => Collision::IndexWritten(write.name.clone()),
            Self::IndexWriteOverFields(_) => Collision::IndexOverGroupFields,
            Self::GroupChangeOverFields(_) => Collision::GroupFieldsChanged,
            Self::SegmentEdit(segment) => Collision::IndexSegmentEdited(*segment),
            Self::OverlaySuperseded { fragment, field } => Collision::OverlaySuperseded {
                fragment: *fragment,
                field: *field,
            },
            Self::FieldReplaced(field) => Collision::FieldReplaced(*field),
            Self::FieldsRedefined => Collision::FieldsRedefined,
        }
    }
}

/// What a transaction reads and writes, for conflict resolution.
///
/// Pending, its parts and forbids are checked against a [`Window`], and of
/// what it did only `opaque` is read. Committed, only what it did is read.
/// Derived at conflict time and never serialized, so the rule can change
/// without a format change.
///
/// Each part and forbid keeps the steps that added it, so a conflict can name
/// the steps the user knows rather than actions.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Footprint {
    /// Every part this transaction reads or writes, with the steps that need
    /// it.
    parts: BTreeMap<Part, BTreeSet<usize>>,
    /// What it did that the manifests do not show.
    did: Did,
    /// What the committed transactions must not have done, each with the step
    /// that forbade it.
    forbids: Vec<(Forbid, Option<usize>)>,
    /// The step that made the footprint opaque, if one did.
    opaque_step: Option<usize>,
    /// The step the actions being recorded belong to. `None` for a named
    /// operation, which has no steps: its conflicts are the whole operation's.
    step: Option<usize>,
    /// Read-version index ownership and group membership, when the caller
    /// supplied them. Conflict input only: never serialized, and a named
    /// operation may leave it empty.
    owners: Arc<IndexOwners>,
}

/// A claim about which keys a transaction inserts, and over which columns.
#[derive(Debug, Clone, PartialEq)]
struct KeyAssertion {
    key_fields: Vec<FieldRef>,
    filter: KeyExistenceFilter,
}

/// What a transaction writes into one logical index.
///
/// An index is the set of segments sharing a name, and the query path unions
/// them, so two writers may extend one index at the same time -- what they may
/// not do is describe the same rows twice, disagree about what the index is,
/// or have one of them replace what the other adds to.
#[derive(Debug, Clone, PartialEq)]
struct IndexWrite {
    name: String,
    /// What the transaction says the index is. `None` for an action that
    /// edits a segment without restating the index's definition.
    identity: Option<IndexIdentity>,
    /// The committed fragments it brings under the index, or `None` when that
    /// is not stated -- what the system indices carry.
    adds: Option<HashSet<u64>>,
    /// Whether it replaces or drops whatever segments the index holds, rather
    /// than only adding one.
    replaces: bool,
    /// Committed fields whose data the logical index depends on (keyed and
    /// carried). On a B-layout table two different logical indices that share
    /// a field conflict conservatively, so a group change or index write over
    /// shared data cannot race. Empty when the action states none (a system
    /// index, or an index the read snapshot could not resolve).
    fields: Vec<i32>,
    /// The column group owning the logical index, when known. `None` for a
    /// root/global index or an unresolved one.
    column_group_id: Option<u32>,
}

/// What an index is, for the purpose of deciding whether two writers are
/// building the same one.
///
/// Keyed fields, carried fields, the index details compared byte for byte, and
/// the ownership that decides which group's state the index depends on
/// (`column_group_id`/`minted_group`) and, for a group-owned index, the one
/// base its segments keep (`base_id`/`base_minted`). Root/global segments may
/// sit on different bases, so their base is compared per segment instead and
/// is left out of the identity. `lance-table` cannot tell which details matter
/// to a query, so any difference counts; a conflict is only a retry, so being
/// strict costs little. The index version is left out: a newer library may
/// write segments of the same index.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct IndexIdentity {
    pub fields: Vec<FieldRef>,
    /// Which of `fields` are merely carried: two writers that disagree about
    /// this disagree about what the index answers for, not just what it holds.
    pub covering_fields: Vec<FieldRef>,
    pub index_details: Option<Arc<prost_types::Any>>,
    /// The owning column group, or `None` for root/global (and for a group
    /// minted in the same operation, which `minted_group` marks).
    pub column_group_id: Option<u32>,
    /// Whether the owner is a group minted in the same operation, which has no
    /// committed id yet. Kept distinct from root/global so a same-named
    /// committed index conflicts instead of being merged with an owner that
    /// will differ at apply.
    pub minted_group: bool,
    /// The base belonging to a group-owned logical index's identity; `None`
    /// for root/global or when the base is minted in the same operation.
    pub base_id: Option<u32>,
    /// Whether the group-owned base is minted in the same operation (a local
    /// base reference), which cannot be compared with a committed base.
    pub base_minted: bool,
}

impl IndexIdentity {
    /// The committed fields whose data the index depends on: keyed fields
    /// followed by carried ones, deduplicated. Minted fields have no
    /// committed id and are skipped.
    fn dependency_fields(&self) -> Vec<i32> {
        let mut fields: Vec<i32> = self
            .fields
            .iter()
            .chain(&self.covering_fields)
            .filter_map(|field| committed_field(*field))
            .collect();
        fields.sort_unstable();
        fields.dedup();
        fields
    }
}

impl IndexWrite {
    /// Whether this write names a group-owned index, directly or through its
    /// identity (a group minted in the same operation counts as group-owned).
    fn is_group_owned(&self) -> bool {
        self.column_group_id.is_some()
            || self
                .identity
                .as_ref()
                .is_some_and(|identity| identity.column_group_id.is_some() || identity.minted_group)
    }

    /// Whether this write collides with `other`.
    ///
    /// On a B-layout table (`b_layout`), two different logical indices that
    /// depend on a shared field also collide: a group change or index write
    /// over shared data must not race with an index build or maintenance over
    /// it. On a plain table different logical indices are independent, as
    /// before.
    fn conflicts_with(&self, other: &Self, b_layout: bool) -> bool {
        if self.name == other.name {
            if let (Some(ours), Some(theirs)) = (&self.identity, &other.identity)
                && ours != theirs
            {
                return true;
            }
            if self.replaces || other.replaces {
                return true;
            }
            return match (&self.adds, &other.adds) {
                (Some(ours), Some(theirs)) => !ours.is_disjoint(theirs),
                // An unstated reach could be any fragment, including one the
                // other side is covering.
                _ => true,
            };
        }
        b_layout
            && !self.fields.is_empty()
            && self.fields.iter().any(|field| other.fields.contains(field))
    }
}

/// What it takes for a pending transaction to land on the latest version.
///
/// Its own type rather than a `Result`: a conflict is a verdict, not a
/// failure of the check.
#[derive(Debug)]
pub enum Verdict {
    /// Nothing it depends on changed; it lands once adapted as the
    /// [`Rebase`] says.
    Compatible(Rebase),
    /// It has to be planned again. Says what changed.
    Conflict(Conflict),
}

/// How a compatible pending transaction is adapted to land on the latest
/// version.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Rebase {
    /// Committed fields removed since it read. Files written into fragments
    /// it mints leave them out (see
    /// [`CompositeOperation::forget_dropped_fields`]). Taken from the commits
    /// that removed them, not from the ids the latest schema has, since a
    /// field added since may reuse a removed field's id.
    pub dropped_fields: HashSet<i32>,
}

/// Why a pending transaction cannot land, in terms a user can be told: which
/// of its steps, what collided, and with which committed transaction, when
/// that is known.
#[derive(Debug, Clone, PartialEq)]
pub struct Conflict {
    /// The pending transaction's steps that `cause` explains, by index,
    /// lowest first. Empty when the whole transaction conflicts.
    pub steps: Vec<usize>,
    /// How many other steps conflict, for causes not given.
    pub other_steps: usize,
    /// What collided. When several things did, the plainest.
    pub cause: ConflictCause,
    /// The index, among the window's committed transactions, of the one that
    /// caused the conflict. `None` unless it is certain: the window holds
    /// only what changed between two manifests, not which commit changed it.
    pub committed: Option<usize>,
}

/// What collided.
#[derive(Debug, Clone, PartialEq)]
pub enum ConflictCause {
    /// A part the pending transaction depends on changed.
    Changed(Part),
    /// A committed transaction did something the pending one cannot land
    /// over.
    Collision(Collision),
    /// What the pending transaction touches cannot be stated.
    Unstated,
    /// What a committed transaction touched cannot be stated.
    CommittedUnstated,
    /// A committed transaction rewrote the table wholesale.
    TableReset,
}

/// Something a committed transaction did that the manifests do not show and
/// a pending one cannot land over.
#[derive(Debug, Clone, PartialEq)]
pub enum Collision {
    /// The schema changed while clustering keys could still have reusable IDs.
    SchemaChanged,
    /// Rows were inserted.
    RowsInserted,
    /// Values were written for this field, or one related to it.
    ValuesWritten(i32),
    /// Rows were inserted that may carry a key, over these fields, that the
    /// pending transaction asserts absent.
    KeysInserted(Vec<i32>),
    /// Rows were moved out of this fragment.
    RowsMoved(u64),
    /// An index was written that covers, or may cover, rows the pending
    /// transaction moves.
    IndexCoverageAdded,
    /// A new fragment carries some of the same row ids.
    RowIdsReused,
    /// The index by this name was written.
    IndexWritten(String),
    /// An index was written over fields a group change re-homes.
    IndexOverGroupFields,
    /// A group change re-homed fields an index write covers.
    GroupFieldsChanged,
    /// This index segment was removed or edited.
    IndexSegmentEdited(Uuid),
    /// New base values for this field in this fragment tombstone the
    /// pending transaction's overlay.
    OverlaySuperseded { fragment: u64, field: i32 },
    /// This field, which the pending transaction writes into a fragment of
    /// its own, was replaced by a new field.
    FieldReplaced(i32),
    /// A committed field was removed or redefined.
    FieldsRedefined,
}

impl Footprint {
    /// Whether an operation explicitly writes schema fields or metadata,
    /// including changes undone by later actions in the same operation.
    /// Also compare the window's endpoint schemas for implicit changes, such as
    /// blob promotion. Opaque named operations must be checked separately.
    ///
    /// ```
    /// use lance_table::transaction::action::{CompositeOperation, Footprint};
    /// let operation = CompositeOperation::new(vec![]);
    /// assert!(!Footprint::from(&operation).changes_schema());
    /// ```
    pub fn changes_schema(&self) -> bool {
        self.did.has_schema_changes
    }

    pub(super) fn require_clustering_fields(&mut self, columns: &[FieldRef]) {
        let mut has_committed_keys = false;
        for column in columns {
            if let FieldRef::Committed(id) = column {
                self.touch(Part::FieldTypeIdentity(*id));
                has_committed_keys = true;
            }
        }
        if has_committed_keys {
            self.forbid(Forbid::LegacySchemaChanges);
        }
    }

    /// What `transaction` reads and writes. `read` is the manifest it read,
    /// whose field metadata a `Restore` puts back.
    ///
    /// The read version's index ownership is unknown here; an action that
    /// names no owner on the wire (`RemoveIndexSegment`, `AdjustIndexCoverage`,
    /// `DropIndex`) claims every read group conservatively. The commit path
    /// uses [`Self::of_with_owners`] with the read version's listing instead.
    pub fn of(transaction: &Transaction, read: &Manifest) -> Self {
        Self::of_with_owners_arc(
            transaction,
            read,
            Arc::new(IndexOwners::from_read(read, &[])),
        )
    }

    /// What `transaction` reads and writes, with the read version's index
    /// ownership snapshot. `owners` must be built from the same `read`
    /// manifest (see [`IndexOwners::from_read`]).
    pub fn of_with_owners(
        transaction: &Transaction,
        read: &Manifest,
        owners: &IndexOwners,
    ) -> Self {
        Self::of_with_owners_arc(transaction, read, Arc::new(owners.clone()))
    }

    /// [`Self::of_with_owners`] sharing one snapshot across footprints, as a
    /// window check builds one per committed transaction.
    pub fn of_with_owners_arc(
        transaction: &Transaction,
        read: &Manifest,
        owners: Arc<IndexOwners>,
    ) -> Self {
        match &transaction.operation {
            Operation::CompositeOperation(composite_operation) => {
                Self::from_actions(composite_operation, owners)
            }
            operation => {
                let mut footprint = Self::of_named(operation, read);
                footprint.owners = owners;
                footprint.did.has_schema_changes = matches!(
                    operation,
                    Operation::Project { .. }
                        | Operation::Merge { .. }
                        | Operation::MergeDelta { .. }
                        | Operation::Overwrite { .. }
                        | Operation::Restore { .. }
                ) || matches!(operation, Operation::UpdateConfig {
                    schema_metadata_updates,
                    field_metadata_updates,
                    ..
                } if schema_metadata_updates.is_some() || !field_metadata_updates.is_empty());
                footprint
            }
        }
    }

    /// Whether what this transaction touches cannot be stated, so it
    /// conflicts with everything.
    pub fn is_opaque(&self) -> bool {
        self.did.opaque
    }

    /// Record that this transaction needs `part` unchanged since it read.
    pub(super) fn touch(&mut self, part: Part) {
        let steps = self.parts.entry(part).or_default();
        if let Some(step) = self.step {
            steps.insert(step);
        }
    }

    fn forbid(&mut self, forbid: Forbid) {
        self.forbids.push((forbid, self.step));
    }

    /// Record that this transaction needs `fragment` still there, but
    /// tolerates any other change to it: values for a field it mints, an
    /// overlay, a widened index segment, a restamp.
    pub(super) fn require_fragment(&mut self, fragment: u64) {
        self.touch(Part::FragmentExists(fragment));
    }

    /// Record that this transaction needs `field` to still be in the schema.
    pub(super) fn require_field(&mut self, field: FieldRef) {
        if let Some(field) = committed_field(field) {
            self.touch(Part::FieldExists(field));
        }
    }

    /// Record that this transaction removes `field` from the schema.
    pub(super) fn remove_field(&mut self, field: FieldRef) {
        self.write_field_definition(field);
        if let Some(field) = committed_field(field) {
            self.did.removed_fields.insert(field);
        }
    }

    /// Record that this transaction changes `field`'s definition, so any
    /// concurrent change to it, a child added included, collides.
    pub(super) fn write_field_definition(&mut self, field: FieldRef) {
        if let Some(field) = committed_field(field) {
            self.touch(Part::FieldDefinition(field));
            self.did.redefines_fields = true;
        }
    }

    /// Record that this transaction writes `fields`' data in `fragment`.
    ///
    /// In a committed fragment, each committed field must still exist: a drop
    /// landing first tombstoned it out of the fragment, and a file written for
    /// it now would put the column back. The fragment must stay too, or the
    /// cells of minted fields are lost with it. In a minted fragment, a drop is
    /// adapted to after the check instead, but a replacement is forbidden. New
    /// values are prepared against the read schema, so they need
    /// [`Part::NewRowSchema`].
    pub(super) fn write_field_data(
        &mut self,
        fragment: Ref,
        fields: impl IntoIterator<Item = FieldRef>,
        data_change: bool,
    ) {
        let fields: Vec<i32> = fields.into_iter().filter_map(committed_field).collect();
        if data_change && !fields.is_empty() {
            self.touch(Part::NewRowSchema);
        }
        let Some(fragment) = fragment.committed() else {
            for field in fields {
                self.forbid(Forbid::FieldReplaced(field));
            }
            return;
        };
        self.require_fragment(fragment);
        self.forbid(Forbid::RelocationFrom(fragment));
        for field in fields.iter().copied() {
            self.touch(Part::FieldExists(field));
            self.touch(Part::FieldData { fragment, field });
        }
        if data_change {
            self.did.wrote_values.extend(fields);
        }
    }

    /// Record that this transaction overlays some of the cells of each of
    /// `fields` in `fragment`, leaving the rest as they were.
    ///
    /// Overlays commute with each other and with a re-encode beneath them, so
    /// only the fragment's rows must stay where they are. New base values do
    /// not commute; see [`Self::supersede_overlays`].
    pub(super) fn write_overlays(
        &mut self,
        fragment: Ref,
        fields: impl IntoIterator<Item = FieldRef>,
    ) {
        let fields: Vec<i32> = fields.into_iter().filter_map(committed_field).collect();
        if !fields.is_empty() {
            self.touch(Part::NewRowSchema);
        }
        for field in fields.iter().copied() {
            self.touch(Part::FieldExists(field));
        }
        if let Some(fragment) = fragment.committed() {
            self.require_fragment(fragment);
            self.forbid(Forbid::RelocationFrom(fragment));
            for field in fields.iter().copied() {
                self.forbid(Forbid::OverlaySuperseded { fragment, field });
            }
            self.did.wrote_values.extend(fields);
        }
    }

    /// Record that this transaction's new base values for `fields` in
    /// `fragment` tombstone every overlay on them, so no overlay may land on
    /// those cells in either order (see [`Forbid::OverlaySuperseded`]).
    ///
    /// TODO: an overlay committed after this transaction read is newer than
    /// its values. `TombstoneFieldData` already keeps such an overlay; once
    /// `AddDataFile` does too, the two can commute.
    pub(super) fn supersede_overlays(
        &mut self,
        fragment: Ref,
        fields: impl IntoIterator<Item = FieldRef>,
    ) {
        let Some(fragment) = fragment.committed() else {
            return;
        };
        for field in fields.into_iter().filter_map(committed_field) {
            self.did.superseded_overlays.insert((fragment, field));
            self.touch(Part::Cells { fragment, field });
        }
    }

    /// Record that this transaction adds deletions to `fragment` and removes
    /// none, and needs the rest of the fragment only to still be there.
    pub(super) fn add_deletions(&mut self, fragment: u64) {
        self.require_fragment(fragment);
        self.touch(Part::Deletions(fragment));
        self.did.modified_deletions.insert(fragment);
    }

    /// Record that this transaction deletes `fragment` outright. Concurrent
    /// overlays and restamps are discarded with it, but not a new data file,
    /// which a reader may have expected the deletion to see, nor a change to
    /// the deletions.
    pub(super) fn remove_fragment(&mut self, fragment: u64) {
        self.require_fragment(fragment);
        self.touch(Part::DataFiles(fragment));
        self.touch(Part::Deletions(fragment));
    }

    /// Record that this transaction removes `fragment` after moving its rows
    /// into a fragment of its own, as a compaction does. The rows carry
    /// whatever the fragment held when it read, so nothing written into it
    /// since can be discarded.
    pub(super) fn compact_fragment(&mut self, fragment: u64) {
        self.touch(Part::FragmentExists(fragment));
        self.touch(Part::DataFiles(fragment));
        self.touch(Part::Overlays(fragment));
        self.touch(Part::RowVersions(fragment));
        self.touch(Part::Deletions(fragment));
    }

    /// Record that this transaction adds a fragment, whose rows were prepared
    /// against the schema it read, and whether its rows are new ones.
    pub(super) fn add_rows(&mut self, inserts: bool) {
        self.touch(Part::NewRowSchema);
        self.did.inserted_rows |= inserts;
    }

    /// Record row ids a fragment this transaction adds arrives carrying.
    pub(super) fn supply_row_ids(&mut self, row_ids: &RoaringTreemap) {
        self.did.supplied_row_ids |= row_ids;
        self.forbid(Forbid::RowIds(row_ids.clone()));
    }

    /// Record that this transaction makes a column required, which rows
    /// inserted since it read may violate.
    pub(super) fn add_required_column(&mut self) {
        self.forbid(Forbid::Inserts);
    }

    /// Record that this transaction holds only if no values were written for
    /// `field` since it read, as for a tightened nullability that apply does
    /// not check.
    pub(super) fn require_no_values_written(&mut self, field: FieldRef) {
        if let Some(field) = committed_field(field) {
            self.forbid(Forbid::ValueWrites(field));
        }
    }

    /// Record that this transaction adds a segment to `name`, defining the
    /// index as `identity` and describing `coverage`.
    pub(super) fn claim_index_segment(
        &mut self,
        name: String,
        identity: IndexIdentity,
        coverage: Option<impl IntoIterator<Item = Ref>>,
    ) {
        let fields = identity.dependency_fields();
        let column_group_id = identity.column_group_id;
        self.write_index(IndexWrite {
            name,
            identity: Some(identity),
            adds: coverage.map(committed_fragments),
            replaces: false,
            fields: fields.clone(),
            column_group_id,
        });
        self.forbid_group_change_over(fields);
    }

    /// Record that this transaction replaces or drops the index `name`
    /// wholesale, reaching whatever segments it holds when it applies, and
    /// brings no committed fragment under it.
    pub(super) fn rewrite_index(&mut self, name: String) {
        self.rewrite_index_with(name, None, Vec::new());
    }

    /// [`Self::rewrite_index`] for an index whose owner and dependency fields
    /// the read snapshot resolved, so a shared-field or group conflict can
    /// still be stated.
    pub(super) fn rewrite_index_with(
        &mut self,
        name: String,
        column_group_id: Option<u32>,
        fields: Vec<i32>,
    ) {
        self.write_index(IndexWrite {
            name,
            identity: None,
            adds: Some(HashSet::new()),
            replaces: true,
            fields,
            column_group_id,
        });
    }

    /// Record that this transaction brings `fragments` under `name` by
    /// widening a segment that is already there.
    pub(super) fn extend_index_coverage(
        &mut self,
        name: String,
        fragments: impl IntoIterator<Item = Ref>,
        identity: Option<IndexIdentity>,
        column_group_id: Option<u32>,
        fields: Vec<i32>,
    ) {
        self.write_index(IndexWrite {
            name,
            identity,
            adds: Some(committed_fragments(fragments)),
            replaces: false,
            fields: fields.clone(),
            column_group_id,
        });
        self.forbid_group_change_over(fields);
    }

    /// Record that this transaction indexes committed `fragment` from the
    /// data of `fields` as it read it; see [`Part::IndexedFieldData`].
    pub(super) fn require_indexed_field_data(
        &mut self,
        fragment: u64,
        fields: impl IntoIterator<Item = FieldRef>,
    ) {
        for field in fields.into_iter().filter_map(committed_field) {
            self.touch(Part::IndexedFieldData { fragment, field });
        }
    }

    /// Record that this transaction removes or edits the segment `uuid`.
    pub(super) fn write_segment(&mut self, uuid: Uuid) {
        self.did.edited_segments.insert(uuid);
        self.forbid(Forbid::SegmentEdit(uuid));
    }

    /// Record that this transaction removes one segment of `name` without
    /// claiming the whole logical index. The snapshot's dependency fields and
    /// owner are carried so a different index sharing those fields, or a group
    /// change re-homing them, conflicts on a B-layout table.
    pub(super) fn remove_index_segment_write(&mut self, name: String, owner: &ResolvedIndexOwner) {
        self.write_index(IndexWrite {
            name,
            identity: None,
            adds: Some(HashSet::new()),
            replaces: false,
            fields: owner.dependency_fields.clone(),
            column_group_id: owner.column_group_id,
        });
        self.forbid_group_change_over(owner.dependency_fields.iter().copied());
    }

    /// Record that the rows this transaction inserts carry keys `filter`
    /// describes, which no concurrent commit may have inserted.
    ///
    /// An assertion over a minted key column is skipped: no concurrent writer
    /// can insert into it, and its local token names a different column in
    /// each transaction.
    pub(super) fn assert_unique_keys(
        &mut self,
        key_fields: Vec<FieldRef>,
        filter: KeyExistenceFilter,
    ) {
        if key_fields.iter().any(|field| field.committed().is_none()) {
            return;
        }
        for field in &key_fields {
            if let Some(id) = committed_field(*field) {
                self.touch(Part::FieldDefinition(id));
            }
        }
        let assertion = Arc::new(KeyAssertion { key_fields, filter });
        self.forbid(Forbid::CollidingKeys(assertion.clone()));
        self.did.inserted_keys.push(assertion);
    }

    /// Record that this transaction needs what a reader sees of `fields` in
    /// `fragments` unchanged, at fragment granularity. A deletion does not
    /// count, since a deleted row's value is invisible; a change to a field's
    /// definition does, since it changes what the cells mean.
    pub(super) fn assert_cells_unchanged(&mut self, fields: &[i32], fragments: &[u64]) {
        for field in fields.iter().copied() {
            self.touch(Part::FieldDefinition(field));
        }
        for fragment in fragments.iter().copied() {
            // A row-moving update changes only the deletions here and adds the
            // rows elsewhere, with new values no cell of this fragment shows.
            self.forbid(Forbid::RelocationFrom(fragment));
            for field in fields.iter().copied() {
                self.touch(Part::Cells { fragment, field });
            }
        }
    }

    /// Record an edit to one of the manifest's string maps: the keys it names,
    /// or the whole map when it replaces rather than merges.
    pub(super) fn write_map_update(&mut self, map: ConfigMap, update: &UpdateMap) {
        if update.replace {
            self.touch(Part::Map(map));
            return;
        }
        for entry in &update.update_entries {
            self.touch(Part::MapEntry {
                map: map.clone(),
                key: entry.key.clone(),
            });
        }
    }

    /// Record that this transaction adds `base`, whose name and location must
    /// still be free.
    pub(super) fn add_base(&mut self, base: &BasePath) {
        if let Some(name) = &base.name {
            self.touch(Part::BaseName(name.clone()));
        }
        self.touch(Part::BaseLocation(base.path.clone()));
    }

    /// Record that this transaction depends on the whole column-group state
    /// unchanged: the definitions, the pointers to group objects, the
    /// high-water mark and the schema directory.
    ///
    /// Every pending operation that changes group state touches this part, and
    /// so does every legacy data or index operation on a B-layout table: on a
    /// plain table the window's group state is empty on both sides, so the part
    /// changes no existing verdict.
    pub(super) fn touch_column_group_set(&mut self) {
        self.touch(Part::ColumnGroupSet);
    }

    /// Record that this transaction depends on group `group_id`'s definition
    /// unchanged: its existence, name, version, members and data base.
    pub(super) fn touch_column_group_definition(&mut self, group_id: u32) {
        self.touch(Part::ColumnGroupDefinition(group_id));
    }

    /// Record that this transaction depends on the set of named group keys
    /// unchanged. Only a create or rename that installs a key, or a drop of a
    /// named group, needs it; anonymous groups cannot collide on a key.
    pub(super) fn touch_column_group_name(&mut self) {
        self.touch(Part::ColumnGroupName);
    }

    /// Record that this transaction depends on group `group_id`'s data and
    /// index state unchanged: its definition, its object pointer and the root
    /// files of its members.
    pub(super) fn touch_column_group_data(&mut self, group_id: u32) {
        self.touch(Part::ColumnGroupData(group_id));
    }

    /// Record that this transaction depends on `field`'s root data files
    /// unchanged, for a group change that adds or removes the field: a
    /// concurrent root or ungrouped append to the field changes them.
    pub(super) fn touch_column_group_field_data(&mut self, field: i32) {
        self.touch(Part::ColumnGroupFieldData(field));
    }

    /// Resolve an index action that names a segment `uuid` against the read
    /// version's index ownership snapshot. An index the snapshot does not hold
    /// claims every read group conservatively.
    pub(super) fn resolve_index_segment(&self, uuid: Uuid) -> ResolvedIndexOwner {
        self.owners.resolve_segment(uuid)
    }

    /// Resolve an index action that names a logical index `name` against the
    /// read version's index ownership snapshot. A name the snapshot does not
    /// hold claims every read group conservatively.
    pub(super) fn resolve_index_name(&self, name: &str) -> ResolvedIndexOwner {
        self.owners.resolve_name(name)
    }

    /// Record that a pending index action depends on its owner group's state:
    /// the definition (owner/base cannot change concurrently) and the group's
    /// data/index state (a same-group index or data write cannot land beside
    /// it). The whole group set is deliberately not claimed: a committed group
    /// change elsewhere must not block a group-owned index action.
    pub(super) fn touch_index_ownership(&mut self, owner: &ResolvedIndexOwner) {
        for group_id in &owner.groups {
            self.touch_column_group_definition(*group_id);
            self.touch_column_group_data(*group_id);
        }
    }

    /// The read version's member fields of `group_id`.
    pub(super) fn group_members(&self, group_id: u32) -> &[i32] {
        self.owners.group_members(group_id)
    }

    /// Record that this transaction adds, removes, or re-homes `fields` in a
    /// column group. A concurrent index write over any of them cannot land,
    /// and committed, they count as changed group fields for a pending index
    /// write to forbid.
    pub(super) fn record_column_group_change(&mut self, fields: impl IntoIterator<Item = i32>) {
        let fields = sorted_committed_fields(fields);
        if fields.is_empty() {
            return;
        }
        self.did.changed_group_fields.extend(fields.iter().copied());
        self.forbid(Forbid::IndexWriteOverFields(fields));
    }

    /// Record that this transaction's index write depends on `fields`, which a
    /// concurrent group change must not re-home.
    pub(super) fn forbid_group_change_over(&mut self, fields: impl IntoIterator<Item = i32>) {
        let fields = sorted_committed_fields(fields);
        if !fields.is_empty() {
            self.forbid(Forbid::GroupChangeOverFields(fields));
        }
    }

    /// Mark this transaction as one whose footprint cannot be stated.
    pub(super) fn mark_opaque(&mut self) {
        self.did.opaque = true;
        self.opaque_step = self.opaque_step.or(self.step);
    }

    /// Mark this transaction as rewriting the whole table.
    ///
    /// Also claims the MemWAL index: a reset drops every index, and unlike an
    /// ordinary index, the MemWAL's compaction progress cannot be rebuilt.
    pub(super) fn reset_table(&mut self) {
        self.did.reset_table = true;
        self.rewrite_index(MEM_WAL_INDEX_NAME.to_string());
    }

    /// Record that this transaction moves rows out of `fragment` (see
    /// [`Did::relocated_rows_from`]), copying them from its files, which must
    /// be as read.
    fn relocate_rows_out_of(&mut self, fragment: u64) {
        self.did.relocated_rows_from.insert(fragment);
        self.touch(Part::DataFiles(fragment));
        self.touch(Part::Overlays(fragment));
    }

    /// Record that this transaction moves the rows of `fragments` while
    /// carrying the indices over them along. See [`Forbid::IndexOver`].
    fn remap_indices_over(&mut self, fragments: HashSet<u64>) {
        if !fragments.is_empty() {
            self.forbid(Forbid::IndexOver(fragments));
        }
    }

    /// Record a write into a logical index, which no concurrent write it
    /// conflicts with may have landed before.
    fn write_index(&mut self, write: IndexWrite) {
        // A reset wins over any schema change, so only a MemWAL write that
        // keeps the rows it holds is held to the fields it read.
        if write.name == MEM_WAL_INDEX_NAME && !self.did.reset_table {
            self.forbid(Forbid::FieldsRedefined);
        }
        self.did.index_writes.push(write.clone());
        self.forbid(Forbid::IndexWrite(write));
    }
}

/// A field id a concurrent writer could also name, or `None` for one this
/// transaction mints. A reserved id is `None` too, since a lineage column
/// belongs to a fragment this transaction adds.
fn committed_field(reference: FieldRef) -> Option<i32> {
    reference.committed().filter(|id| *id >= 0)
}

/// `field`, its ancestors, and its descendants in `schema`: a write of any of
/// them may change whether `field` holds a null.
fn related_fields(schema: &Schema, field: i32) -> Vec<i32> {
    let Some(ancestry) = schema.field_ancestry_by_id(field) else {
        return vec![field];
    };
    let mut related: Vec<i32> = ancestry.iter().map(|field| field.id).collect();
    let mut descendants: Vec<&Field> = ancestry
        .last()
        .map(|field| field.children.iter().collect())
        .unwrap_or_default();
    while let Some(descendant) = descendants.pop() {
        related.push(descendant.id);
        descendants.extend(descendant.children.iter());
    }
    related
}

/// The committed fields among `fields`. A negative id is a tombstone, which
/// names no field.
fn field_refs(fields: &[i32]) -> impl Iterator<Item = FieldRef> + '_ {
    fields
        .iter()
        .filter(|field| **field >= 0)
        .map(|field| FieldRef::Committed(*field))
}

fn committed_fragments(fragments: impl IntoIterator<Item = Ref>) -> HashSet<u64> {
    fragments
        .into_iter()
        .filter_map(|fragment| fragment.committed())
        .collect()
}

/// Committed field ids among `fields`, sorted and deduped; minted and reserved
/// ids are skipped.
fn sorted_committed_fields(fields: impl IntoIterator<Item = i32>) -> Vec<i32> {
    let mut fields: Vec<i32> = fields.into_iter().filter(|field| *field >= 0).collect();
    fields.sort_unstable();
    fields.dedup();
    fields
}

impl From<&CompositeOperation> for Footprint {
    fn from(composite_operation: &CompositeOperation) -> Self {
        Self::from_actions(composite_operation, Arc::new(IndexOwners::default()))
    }
}

impl Footprint {
    fn from_actions(composite_operation: &CompositeOperation, owners: Arc<IndexOwners>) -> Self {
        let mut footprint = Self {
            owners,
            ..Self::default()
        };
        // Track whether every row-inserting step in this composite operation
        // guarded its inserts with AssertUniqueKeys over the same key fields.
        // Only the intersection across all row-inserting steps can safely claim
        // bounded inserted keys to a concurrent key-asserting writer.
        let mut any_inserted = false;
        let mut covered_key_fields: Option<HashSet<Vec<FieldRef>>> = None;
        for (step, user_step) in composite_operation.steps.iter().enumerate() {
            footprint.step = Some(step);
            footprint.did.inserted_rows = false;
            let prev_keys_len = footprint.did.inserted_keys.len();
            for action in &user_step.actions {
                footprint.did.has_schema_changes |= matches!(
                    action,
                    Action::AddField(_)
                        | Action::DropField(_)
                        | Action::AlterField(_)
                        | Action::ResetTable(_)
                ) || matches!(action, Action::ConfigUpdate(update)
                    if update.schema_metadata().is_some() || !update.field_metadata().is_empty());
                action.footprint(&mut footprint);
            }
            let step_inserted = std::mem::replace(&mut footprint.did.inserted_rows, false);
            any_inserted |= step_inserted;
            if step_inserted {
                let step_key_fields: HashSet<Vec<FieldRef>> = footprint.did.inserted_keys
                    [prev_keys_len..]
                    .iter()
                    .map(|assertion| assertion.key_fields.clone())
                    .collect();
                covered_key_fields = Some(match covered_key_fields {
                    Some(existing) => existing.intersection(&step_key_fields).cloned().collect(),
                    None => step_key_fields,
                });
            }
        }
        footprint.did.inserted_rows = any_inserted;
        if let Some(covered) = covered_key_fields {
            footprint
                .did
                .inserted_keys
                .retain(|assertion| covered.contains(&assertion.key_fields));
        }

        let actions = || {
            composite_operation
                .steps
                .iter()
                .enumerate()
                .flat_map(|(step, user_step)| {
                    user_step.actions.iter().map(move |action| (step, action))
                })
        };

        // A cast is spelled as a drop plus an add of the same name, rewriting
        // the data from the values read, so values written since would be
        // lost. Names are not matched, so an unrelated drop and add in one set
        // conflicts spuriously. Committed, the drop counts as a replacement;
        // see `Did::adds_field`.
        let adds_field = composite_operation
            .iter_actions()
            .any(|action| matches!(action, Action::AddField(_)));
        footprint.did.adds_field = adds_field;
        if adds_field {
            for (step, action) in actions() {
                if let Action::DropField(drop) = action {
                    footprint.step = Some(step);
                    footprint.require_no_values_written(drop.field());
                }
            }
        }

        // A row-moving update is spelled as deletions plus new rows without
        // saying which rows moved, so a set that inserts rows is taken to move
        // rows out of every fragment it deletes from or removes. A set that
        // inserts nothing is exempt by the `data_change` contract: its moved
        // rows come only from fragments removed whole with
        // `data_change = false`.
        if footprint.did.inserted_rows {
            let deleted_from: Vec<(usize, u64)> = actions()
                .filter_map(|(step, action)| {
                    match action {
                        Action::SetDeletionFile(set) => set.fragment().committed(),
                        Action::RemoveFragment(remove) if remove.is_data_change() => {
                            remove.fragment().committed()
                        }
                        _ => None,
                    }
                    .map(|fragment| (step, fragment))
                })
                .collect();
            for (step, fragment) in deleted_from {
                footprint.step = Some(step);
                footprint.relocate_rows_out_of(fragment);
            }
        }
        footprint
    }
}

#[cfg(test)]
mod tests;
