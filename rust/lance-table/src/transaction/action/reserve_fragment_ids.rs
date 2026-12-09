// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reserve a range of fragment ids for a later writer.

use super::Footprint;
use super::apply::{ApplyResult, ApplyState};
use crate::format::pb_actions;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

/// Reserve a contiguous range of fragment ids from the counter, for a later
/// (possibly distributed) writer to populate.
///
/// The reservation is taken after the operation's own fragments are numbered,
/// wherever this action sits among them: the one exception to actions
/// applying in order, and an invisible one, since a reservation creates
/// nothing another action can name. The reserving writer learns which ids it
/// got by reading the committed manifest's high-water mark: the range is the
/// `count` ids ending there. An id reserved in this operation cannot be
/// claimed in it.
/// Fragments written against the range name those ids as
/// [`Ref::Committed`](super::Ref::Committed).
///
/// Ending there, not starting where the reserving writer's read version left
/// off: a concurrent commit may have moved the counter in between, and the
/// range is wherever apply found it. A writer that derives its range from the
/// version it read rather than the manifest it committed may name ids that
/// belong to someone else.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct ReserveFragmentIds {
    count: u32,
}

impl ReserveFragmentIds {
    /// Reserve `count` fragment ids.
    pub fn new(count: u32) -> Self {
        Self { count }
    }

    /// How many fragment ids are reserved.
    pub fn count(&self) -> u32 {
        self.count
    }

    pub(super) fn apply(&self, state: &mut ApplyState) -> ApplyResult<()> {
        state.reserve_fragment_ids(self.count)
    }

    /// A reserved id backs no rows until something is written to it.
    pub(super) fn is_data_change(&self) -> bool {
        false
    }

    /// Nothing. Ids come off a monotonic counter, so two operations reserving
    /// at once get disjoint ranges rather than colliding, and a reserved id is
    /// not a coordinate until a fragment claims it -- at which point
    /// [`AddFragment`](super::AddFragment) writes its existence, so two writers
    /// spending the same reservation are caught there.
    pub(super) fn footprint(&self, _footprint: &mut Footprint) {}
}

impl From<&ReserveFragmentIds> for pb_actions::ReserveFragmentIds {
    fn from(value: &ReserveFragmentIds) -> Self {
        Self { count: value.count }
    }
}

impl TryFrom<pb_actions::ReserveFragmentIds> for ReserveFragmentIds {
    type Error = Error;

    fn try_from(message: pb_actions::ReserveFragmentIds) -> Result<Self> {
        Ok(Self::new(message.count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transaction::action::test_support::{apply, backed_manifest};
    use crate::transaction::action::{Action, AddFragment, AddFragmentParts, Ref};
    use rstest::rstest;

    fn reserve(count: u32) -> Action {
        Action::ReserveFragmentIds(ReserveFragmentIds { count })
    }

    fn add_fragment(local: u32) -> Action {
        Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
            id: Ref::Local(local),
            physical_rows: 10,
            row_id_meta: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            data_change: true,
        }))
    }

    #[test]
    fn test_reserving_raises_the_high_water_mark_without_adding_fragments() {
        let manifest = backed_manifest();
        assert_eq!(manifest.max_fragment_id(), Some(0));

        let next = apply(&manifest, vec![reserve(3)]).unwrap();

        // Ids 1, 2 and 3 are now spoken for, but no fragment exists for them.
        assert_eq!(next.max_fragment_id(), Some(3));
        assert_eq!(next.fragments.len(), 1);
    }

    /// The reservation is taken after the operation's own mints wherever the
    /// action sits, so the range read back -- the `count` ids ending at the
    /// committed high-water mark -- never includes a fragment the operation
    /// added.
    #[rstest]
    #[case::reserve_then_add(vec![reserve(2), add_fragment(0)], vec![0, 1], 3)]
    #[case::add_then_reserve(vec![add_fragment(0), reserve(2)], vec![0, 1], 3)]
    #[case::two_reservations(vec![reserve(2), reserve(3)], vec![0], 5)]
    fn test_a_reservation_is_taken_after_the_operations_mints(
        #[case] actions: Vec<Action>,
        #[case] fragment_ids: Vec<u64>,
        #[case] high_water: u64,
    ) {
        let next = apply(&backed_manifest(), actions).unwrap();

        assert_eq!(
            next.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
            fragment_ids
        );
        assert_eq!(next.max_fragment_id(), Some(high_water));
    }

    #[test]
    fn test_a_reserved_id_is_usable_by_the_next_operation() {
        let reserved = apply(&backed_manifest(), vec![reserve(2)]).unwrap();
        assert_eq!(reserved.max_fragment_id(), Some(2));

        // The next operation mints past the range rather than into it: the
        // reservation holds even though nothing was written against it.
        let next = apply(&reserved, vec![add_fragment(0)]).unwrap();
        assert_eq!(
            next.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
            vec![0, 3]
        );
    }

    #[test]
    fn test_reserving_nothing_is_a_no_op() {
        let manifest = backed_manifest();
        let next = apply(&manifest, vec![reserve(0)]).unwrap();

        assert_eq!(next.max_fragment_id(), manifest.max_fragment_id());
    }
}
