// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The action vocabulary of Transaction V2.
//!
//! Where an [`Operation`](super::Operation) names one whole change and carries a
//! post-image of the parts of the manifest it touches, a [`CompositeOperation`] is an
//! ordered list of [`Action`]s, each recording a single *delta*. Composing
//! several changes into one atomic commit and replaying a change onto a
//! different version both fall out of that, with no per-operation logic.
//!
//! The wire format and the reasoning behind it live in
//! `protos/transaction/actions.proto`; the two definitions must stay in step.
//! Actions without runtime support, including ones written by a newer Lance,
//! are rejected on load rather than skipped.
//!
//! Each action lives in its own module and owns everything about itself: its
//! definition, how it is applied, which parts it touches, and its wire
//! encoding. This module holds the shared vocabulary and dispatches to them.
//!
//! ```text
//! action                the vocabulary and the dispatch (this module)
//! action::<an_action>   one action, end to end
//! action::apply         the working state an action set is applied against
//! action::footprint     comparing two action sets for conflicts
//! action::proto         the envelope around the per-action encodings
//! ```
//!
//! # Building actions
//!
//! Actions are built through constructors, whose names say what the caller
//! takes on:
//!
//! * `_unchecked`: the caller certifies claims about bytes in storage that
//!   apply cannot verify, listed under each constructor's `# Contract`. It is
//!   deliberately not `unsafe`: a broken claim corrupts the table but is not
//!   undefined behavior.
//! * `try_`: the constructor runs the structural checks that need no manifest.
//! * Wide certified actions, such as [`AddFragment`] and [`AddIndexSegment`],
//!   take a `*Parts` struct of public fields. To change one, take its parts
//!   with `parts()` or `into_parts()` and certify again.
//! * `data_change = false` is a trusted claim apply does not enforce, so it
//!   only appears on `_unchecked` constructors.
//!
//! A committed transaction carries the certification of the writer that staged
//! it. Decoding shares the constructors' structural checks but must still read
//! transactions committed before a new write restriction.
//!
//! # Stability
//!
//! Transaction V2 is experimental for now: the Rust API here may change, and
//! some operations cannot be expressed as actions yet. The wire format is not
//! experimental.
//!
//! Any reader can open a table version committed as a [`CompositeOperation`],
//! since the inline transaction lives in a manifest field older readers ignore
//! (<https://github.com/lance-format/lance/pull/9482>). Lance before v14.0.0
//! fails only when it decodes the transaction itself, to read history or to
//! check a concurrent commit for conflicts.

/// The action vocabulary, as one list.
///
/// Every per-variant `match` over an [`Action`] -- the enum itself, its
/// forwarding methods, and both directions of its wire encoding -- is generated
/// from this, so an action is added by writing its module and adding one name
/// here. A module that does not supply the full set of methods fails to
/// compile.
///
/// Most variants share the protobuf `oneof` name and the name in errors and
/// logs. The protobuf conversion selects distinct wire variants for fragment
/// and index-segment additions carrying object metadata.
///
/// This is defined ahead of the modules below so it is in scope for all of
/// them; `macro_rules!` visibility runs from the definition to the end of the
/// enclosing module, children included.
macro_rules! for_each_action {
    ($emit:ident) => {
        $emit! {
            AddFragment,
            AddDataFile,
            AddField,
            AddBase,
            AddClustering,
            TombstoneFieldData,
            RemoveFragment,
            SetDeletionFile,
            AddOverlays,
            RefreshRowVersionMetadata,
            UpdateCompactedSsTables,
            AlterField,
            DropField,
            AddIndexSegment,
            RemoveIndexSegment,
            AdjustIndexCoverage,
            DropIndex,
            AppendFragReuseTransition,
            TrimFragReuse,
            ReserveFragmentIds,
            ReserveRowIds,
            ResetTable,
            ConfigUpdate,
            AssertUniqueKeys,
            AssertCellsUnchanged,
        }
    };
}

mod add_base;
mod add_clustering;
mod add_data_file;
mod add_field;
mod add_fragment;
mod add_index_segment;
mod add_overlays;
mod adjust_index_coverage;
mod alter_field;
mod append_frag_reuse_transition;
mod apply;
mod assert_cells_unchanged;
mod assert_unique_keys;
mod config_update;
mod drop_field;
mod drop_index;
mod footprint;
mod proto;
mod refresh_row_version_metadata;
mod remove_fragment;
mod remove_index_segment;
mod reserve_fragment_ids;
mod reserve_row_ids;
mod reset_table;
mod row_selection;
mod set_deletion_file;
mod tombstone_field_data;
mod trim_frag_reuse;
mod update_compacted_sstables;

#[cfg(test)]
mod test_support;

pub use add_base::AddBase;
pub use add_clustering::AddClustering;
pub use add_data_file::AddDataFile;
pub use add_field::AddField;
pub use add_fragment::{AddFragment, AddFragmentParts};
pub use add_index_segment::{AddIndexSegment, AddIndexSegmentParts};
pub use add_overlays::AddOverlays;
pub use adjust_index_coverage::{AdjustIndexCoverage, AdjustIndexCoverageParts};
pub use alter_field::AlterField;
pub use append_frag_reuse_transition::{AppendFragReuseTransition, FragReuseMapping};
pub(crate) use apply::TOMBSTONED_FIELD;
pub use apply::{ApplyError, StepOutcome, WorkingManifest};
pub use assert_cells_unchanged::AssertCellsUnchanged;
pub(crate) use assert_cells_unchanged::is_assertable_field;
pub use assert_unique_keys::AssertUniqueKeys;
pub(super) use config_update::refresh_reserved_key_positions;
pub use config_update::{ConfigUpdate, FieldMetadataUpdate};
pub use drop_field::DropField;
pub use drop_index::DropIndex;
pub use footprint::{
    Collision, ConfigMap, Conflict, ConflictCause, Footprint, Overlap, Part, Rebase, Verdict,
    Window,
};
pub use refresh_row_version_metadata::RefreshRowVersionMetadata;
pub use remove_fragment::RemoveFragment;
pub use remove_index_segment::RemoveIndexSegment;
pub use reserve_fragment_ids::ReserveFragmentIds;
pub use reserve_row_ids::ReserveRowIds;
pub use reset_table::ResetTable;
pub use row_selection::{RowSelection, SelectedRows};
pub use set_deletion_file::SetDeletionFile;
pub use tombstone_field_data::TombstoneFieldData;
pub use trim_frag_reuse::TrimFragReuse;
pub use update_compacted_sstables::UpdateCompactedSsTables;

use crate::format::DeletionFile;
use apply::ApplyResult;
use lance_core::FieldId;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use std::collections::HashSet;
use uuid::Uuid;

/// A reference to a counter-allocated fragment, base, or clustering id that may
/// not have been assigned yet. Field ids use [`FieldRef`].
///
/// [`Ref::Committed`] is a concrete id that already exists in the manifest.
/// [`Ref::Local`] is a placeholder token minted by an `Add*` action earlier in
/// the same [`CompositeOperation`]; it resolves to a freshly-allocated id at apply,
/// and re-resolves against the target's counters when the operation is replayed
/// onto a newer version. That re-resolution is what lets two independent
/// `AddField`s on divergent branches become two distinct fields rather than a
/// collision.
///
/// A committed id must exist at the operation's read version: apply rejects
/// one above that version's high-water mark, since a concurrent commit may
/// have minted it since. An object minted in the same operation is named by
/// its local token.
///
/// Local tokens are scoped to one [`CompositeOperation`] and must be distinct within
/// it. The id spaces (fragment, field, base, clustering) do not share a token namespace: a
/// fragment token 0 and a field token 0 are unrelated.
///
/// ```
/// # use lance_table::transaction::action::Ref;
/// // A fragment the dataset already has.
/// let existing = Ref::Committed(3);
/// assert_eq!(existing.committed(), Some(3));
///
/// // A fragment this operation is about to mint. It has no id until apply
/// // resolves it against whichever version the commit lands on.
/// let minted = Ref::Local(0);
/// assert_eq!(minted.committed(), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, DeepSizeOf)]
pub enum Ref {
    Committed(u64),
    Local(u32),
}

impl Ref {
    /// The committed id, or `None` if this is an unresolved local token.
    pub fn committed(&self) -> Option<u64> {
        match self {
            Self::Committed(id) => Some(*id),
            Self::Local(_) => None,
        }
    }

    /// The local token, or `None` if this reference is already committed.
    pub fn local(&self) -> Option<u32> {
        match self {
            Self::Local(token) => Some(*token),
            Self::Committed(_) => None,
        }
    }

    /// Names this reference in an error, e.g. "fragment 3" or "local fragment
    /// token 0". A `Ref` does not know its id space, so the caller names it.
    pub(super) fn display(self, space: &'static str) -> impl std::fmt::Display {
        std::fmt::from_fn(move |f| match self {
            Self::Committed(id) => write!(f, "{space} {id}"),
            Self::Local(token) => write!(f, "local {space} token {token}"),
        })
    }
}

/// A reference to a field id that may not have been assigned yet: the field-id
/// form of [`Ref`].
///
/// A separate type because field ids are signed. Schema fields are `>= 0`, and
/// [`AddDataFile::field_ids`] may also bind the reserved ids of the hidden row
/// lineage columns ([`lance_core::ROW_ID_FIELD_ID`] and its
/// two siblings), the way a data file's own field list does. Every other field
/// reference takes a schema field id; apply rejects anything else.
///
/// ```
/// # use lance_table::transaction::action::FieldRef;
/// let existing = FieldRef::Committed(3);
/// assert_eq!(existing.committed(), Some(3));
///
/// // A field minted by an AddField with `local: 0` earlier in the operation.
/// let minted = FieldRef::Local(0);
/// assert_eq!(minted.local(), Some(0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, DeepSizeOf)]
pub enum FieldRef {
    Committed(i32),
    Local(u32),
}

impl FieldRef {
    /// The committed id, or `None` if this is an unresolved local token.
    pub fn committed(&self) -> Option<i32> {
        match self {
            Self::Committed(id) => Some(*id),
            Self::Local(_) => None,
        }
    }

    /// The local token, or `None` if this reference is already committed.
    pub fn local(&self) -> Option<u32> {
        match self {
            Self::Local(token) => Some(*token),
            Self::Committed(_) => None,
        }
    }
}

impl std::fmt::Display for FieldRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Committed(id) => write!(f, "field {id}"),
            Self::Local(token) => write!(f, "local field token {token}"),
        }
    }
}

/// A composable transaction: an ordered list of user steps that commit
/// atomically as a single manifest change.
///
/// The `uuid` and `read_version` carried on the wire mirror the enclosing
/// [`Transaction`](super::Transaction) and are filled in from it, so they are
/// not repeated here.
///
/// The steps are applied in order, and a step may name what an earlier one
/// minted: below, the data file is attached to the fragment added in the step
/// before it, which has no committed id yet. Doing that as two named
/// operations would take two commits, and a reader could observe the empty
/// fragment in between.
///
/// ```
/// # use lance_file::version::ConcreteFileVersion;
/// # use lance_table::format::DataFile;
/// use lance_table::transaction::action::{
///     Action, AddDataFile, AddFragment, AddFragmentParts, CompositeOperation, FieldRef, Ref,
///     UserStep,
/// };
///
/// let operation = CompositeOperation::new(vec![
///     UserStep::new(
///         "add a fragment",
///         vec![Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
///             id: Ref::Local(0),
///             physical_rows: 10,
///             row_id_meta: None,
///             last_updated_at_version_meta: None,
///             created_at_version_meta: None,
///             clustering_id: None,
///             metadata: Default::default(),
///             data_change: true,
///         }))],
///     ),
///     UserStep::new(
///         "back its one column",
///         // A writer that just wrote this file would build the action and
///         // certify its contract; this example only shows the shape.
///         vec![Action::AddDataFile(AddDataFile::try_new_unchecked(
///             Ref::Local(0),
///             DataFile::new_unstarted("data/new.lance", ConcreteFileVersion::V2_0),
///             vec![FieldRef::Committed(0)],
///             None,
///             true,
///         )?)],
///     ),
/// ]);
///
/// // The steps are what a user did; the actions are the deltas they became.
/// assert_eq!(operation.steps.len(), 2);
/// assert_eq!(operation.iter_actions().count(), 2);
/// # Ok::<(), lance_core::Error>(())
/// ```
///
/// Committing one goes through
/// `CommitBuilder::with_experimental_composite_operations`, the caller's
/// acknowledgement that this API is experimental (see
/// [Stability](self#stability)).
#[derive(Debug, Clone, PartialEq, DeepSizeOf, Default)]
pub struct CompositeOperation {
    /// The ordered steps this operation applies.
    pub steps: Vec<UserStep>,
}

/// What merging an operation's deletions on a fragment with those committed
/// since it read leaves, when it differs from the file the operation wrote.
#[derive(Debug, Clone, PartialEq)]
pub enum SettledDeletions {
    /// Some rows are left: this file holds every deleted one.
    File(DeletionFile),
    /// No row is left, so the fragment is removed.
    AllRows,
}

impl CompositeOperation {
    pub fn new(steps: Vec<UserStep>) -> Self {
        Self { steps }
    }

    /// Every action in every step, in application order.
    pub fn iter_actions(&self) -> impl Iterator<Item = &Action> {
        self.steps.iter().flat_map(|step| step.actions.iter())
    }

    /// Unbind `dropped_fields`, those a compatible check found removed since
    /// this operation read (see [`Rebase`]), from the files of fragments it
    /// mints, removing any file left binding nothing.
    ///
    /// A drop tombstones the field out of every fragment it finds, so the new
    /// fragments end up as the drop would have left them, and as a legacy
    /// `Append` landing over a `Project` leaves them. The column written for
    /// the field stays in the file, unread. Fields dropped from committed
    /// fragments are no concern of this: writing one conflicts.
    pub fn forget_dropped_fields(&mut self, dropped_fields: &HashSet<i32>) {
        if dropped_fields.is_empty() {
            return;
        }
        let dropped = |field: &FieldRef| {
            field
                .committed()
                .is_some_and(|id| dropped_fields.contains(&id))
        };
        for step in &mut self.steps {
            step.actions.retain_mut(|action| match action {
                Action::AddDataFile(file) => file.forget_dropped(dropped),
                _ => true,
            });
        }
    }

    /// Install the deletions merged for committed `fragment` in the last
    /// action that sets its deletion file, the one whose file lands.
    pub fn set_merged_deletions(&mut self, fragment: u64, merged: SettledDeletions) -> Result<()> {
        let action = self.deletion_file_set_on(fragment)?;
        match merged {
            SettledDeletions::File(deletion_file) => {
                if let Action::SetDeletionFile(set) = action {
                    set.install_merged(deletion_file);
                }
            }
            SettledDeletions::AllRows => {
                *action = Action::RemoveFragment(RemoveFragment::new(Ref::Committed(fragment)));
            }
        }
        Ok(())
    }

    /// The last action that sets committed `fragment`'s deletion file, which
    /// is the one a reader sees once this operation lands.
    pub fn deletion_file_on(&self, fragment: u64) -> Option<&SetDeletionFile> {
        self.iter_actions()
            .filter_map(|action| match action {
                Action::SetDeletionFile(set) if set.fragment() == Ref::Committed(fragment) => {
                    Some(set)
                }
                _ => None,
            })
            .last()
    }

    /// The last action that sets `fragment`'s deletion file.
    fn deletion_file_set_on(&mut self, fragment: u64) -> Result<&mut Action> {
        self.steps
            .iter_mut()
            .flat_map(|step| step.actions.iter_mut())
            .filter(
                |action| matches!(action, Action::SetDeletionFile(set) if set.fragment() == Ref::Committed(fragment)),
            )
            .last()
            .ok_or_else(|| {
                Error::internal(format!(
                    "merged deletions name fragment {fragment}, whose deletion file this \
                     operation does not set"
                ))
            })
    }

    /// Withdraw committed `fragment` from the coverage this operation gives
    /// segment `uuid`, whether it adds the segment or widens an existing one.
    /// Coverage loss is always legal: a reader scans the rows instead.
    pub fn withdraw_index_coverage(&mut self, uuid: Uuid, fragment: u64) {
        for action in self
            .steps
            .iter_mut()
            .flat_map(|step| step.actions.iter_mut())
        {
            match action {
                Action::AddIndexSegment(segment) if segment.parts().uuid == uuid => {
                    segment.forget_covered_fragment(fragment);
                }
                Action::AdjustIndexCoverage(adjust) if adjust.parts().uuid == uuid => {
                    adjust.forget_added_fragment(fragment);
                }
                _ => {}
            }
        }
    }
}

/// A single user-recognizable step within a [`CompositeOperation`], e.g. "append
/// batch" or "rebuild index".
///
/// The description keeps transaction history readable. The intent is that
/// squashing a range of versions concatenates their steps, so the sequence a
/// user performed survives even though the deltas are flattened when applied;
/// the exact squash behavior is up to the implementing system.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct UserStep {
    /// What the user did, in their terms. Shown to end users in commit
    /// conflict errors, which name the step that conflicted rather than its
    /// actions; an empty description is shown as the step's position.
    pub description: String,
    pub actions: Vec<Action>,
}

impl UserStep {
    pub fn new(description: impl Into<String>, actions: Vec<Action>) -> Self {
        Self {
            description: description.into(),
            actions,
        }
    }
}

macro_rules! define_action {
    ($($variant:ident,)*) => {
        /// A single granular change to the manifest, or an assertion about the
        /// version it lands on.
        ///
        /// Each variant is defined, applied, and encoded in the module named
        /// after it, and appears here only because it is listed in
        /// `for_each_action!`.
        #[derive(Debug, Clone, PartialEq, DeepSizeOf)]
        pub enum Action {
            $($variant($variant),)*
        }

        impl Action {
            pub fn name(&self) -> &'static str {
                match self {
                    $(Self::$variant(_) => stringify!($variant),)*
                }
            }

            /// Whether this action changes the data a reader would see, as
            /// opposed to rearranging how it is stored (compaction, a segment
            /// rebuild).
            ///
            /// CDC and streaming consumers use this to skip commits that cannot
            /// have changed any row's value.
            pub fn is_data_change(&self) -> bool {
                match self {
                    $(Self::$variant(action) => action.is_data_change(),)*
                }
            }

            /// Fold this action into the state the next manifest is built from.
            fn apply(&self, state: &mut WorkingManifest) -> ApplyResult<()> {
                match self {
                    $(Self::$variant(action) => action.apply(state),)*
                }
            }

            /// Record the parts this action touches.
            fn footprint(&self, footprint: &mut Footprint) {
                match self {
                    $(Self::$variant(action) => action.footprint(footprint),)*
                }
            }
        }
    };
}

for_each_action!(define_action);

impl std::fmt::Display for Action {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ref_accessors() {
        assert_eq!(Ref::Committed(7).committed(), Some(7));
        assert_eq!(Ref::Committed(7).local(), None);
        assert_eq!(Ref::Local(2).local(), Some(2));
        assert_eq!(Ref::Local(2).committed(), None);
        assert_eq!(FieldRef::Committed(-3).committed(), Some(-3));
        assert_eq!(FieldRef::Local(2).local(), Some(2));
    }

    #[test]
    fn test_data_change_defaults_by_action_kind() {
        let alter =
            Action::AlterField(AlterField::new(FieldRef::Committed(1)).with_name("renamed"));
        assert!(!alter.is_data_change(), "a rename changes no row values");

        let remove = Action::RemoveFragment(RemoveFragment::new(Ref::Committed(3)));
        assert!(remove.is_data_change());

        // An index segment is derived state unless the writer says otherwise,
        // as the MemWAL index does for the rows it holds.
        for data_change in [false, true] {
            let add = Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    uuid: uuid::Uuid::from_u128(1),
                    name: "by_a".into(),
                    fields: vec![FieldRef::Committed(0)],
                    covering_fields: Vec::new(),
                    index_details: None,
                    index_version: 1,
                    covered_fragments: Some(vec![Ref::Committed(0)]),
                    files: Vec::new(),
                    base: None,
                    created_at: None,
                    dataset_version: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change,
                    minor_version: 0,
                })
                .unwrap(),
            );
            assert_eq!(add.is_data_change(), data_change);
            let remove = Action::RemoveIndexSegment(
                RemoveIndexSegment::try_new_unchecked(
                    uuid::Uuid::from_u128(1),
                    "by_a",
                    data_change,
                )
                .unwrap(),
            );
            assert_eq!(remove.is_data_change(), data_change);
        }

        let adjust = Action::AdjustIndexCoverage(
            AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
                uuid: uuid::Uuid::from_u128(1),
                name: "by_a".into(),
                add_fragments: vec![Ref::Committed(1)],
                remove_fragments: vec![0],
                fields: vec![FieldRef::Committed(0)],
                covering_fields: Vec::new(),
            })
            .unwrap(),
        );
        assert!(
            !adjust.is_data_change(),
            "coverage changes no row a reader sees"
        );
    }

    #[test]
    fn test_iter_actions_flattens_steps_in_order() {
        let operation = CompositeOperation::new(vec![
            UserStep::new(
                "first",
                vec![Action::RemoveFragment(RemoveFragment::new(Ref::Committed(
                    1,
                )))],
            ),
            UserStep::new(
                "second",
                vec![Action::RemoveFragment(RemoveFragment::new(Ref::Committed(
                    2,
                )))],
            ),
        ]);
        let fragments = operation
            .iter_actions()
            .map(|action| match action {
                Action::RemoveFragment(remove) => remove.fragment(),
                other => panic!("unexpected action {other}"),
            })
            .collect::<Vec<_>>();
        assert_eq!(fragments, vec![Ref::Committed(1), Ref::Committed(2)]);
    }
}
