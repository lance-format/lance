// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Assert that a logical index does not exist.

use super::Footprint;
use super::apply::{ApplyResult, WorkingManifest, reject_frag_reuse_history};
use super::proto::non_empty;
use crate::format::pb_actions;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

/// A precondition rather than a delta: no segment of the logical index `name`
/// exists when this action applies.
///
/// [`AddIndexSegment`](super::AddIndexSegment) merges segments sharing a name
/// so disjoint extensions commute. Place this assertion before the first
/// segment of a new index to reject concurrent creation of the same name.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct AssertIndexAbsent {
    name: String,
}

impl AssertIndexAbsent {
    /// Assert that no segment of the logical index `name` exists.
    ///
    /// # Errors
    ///
    /// Rejects an empty `name`.
    pub fn try_new(name: impl Into<String>) -> Result<Self> {
        Ok(Self {
            name: non_empty(name.into(), "AssertIndexAbsent.name")?,
        })
    }

    /// The logical index that must be absent.
    pub fn name(&self) -> &str {
        &self.name
    }

    pub(super) fn apply(&self, state: &mut WorkingManifest) -> ApplyResult<()> {
        reject_frag_reuse_history("AssertIndexAbsent", &self.name)?;
        state.assert_index_absent(&self.name)
    }

    pub(super) fn is_data_change(&self) -> bool {
        false
    }

    /// Nothing concurrent can collide on an index that does not exist yet
    /// unless it creates the same name, which fails the apply as a retryable
    /// conflict.
    pub(super) fn footprint(&self, _footprint: &mut Footprint) {}
}

impl From<&AssertIndexAbsent> for pb_actions::AssertIndexAbsent {
    fn from(value: &AssertIndexAbsent) -> Self {
        Self {
            name: value.name.clone(),
        }
    }
}

impl TryFrom<pb_actions::AssertIndexAbsent> for AssertIndexAbsent {
    type Error = Error;

    fn try_from(message: pb_actions::AssertIndexAbsent) -> Result<Self> {
        Self::try_new(message.name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::IndexMetadata;
    use crate::transaction::action::test_support::{apply_with_indices, backed_manifest};
    use crate::transaction::action::{
        Action, AddIndexSegment, AddIndexSegmentParts, DropIndex, FieldRef, Ref, ResetTable,
    };
    use crate::transaction::test_support::sample_index_metadata;
    use uuid::Uuid;

    fn assert_absent(name: &str) -> Action {
        Action::AssertIndexAbsent(AssertIndexAbsent::try_new(name).unwrap())
    }

    fn add_segment(name: &str) -> Action {
        Action::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                uuid: Uuid::from_u128(1),
                name: name.into(),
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
                data_change: false,
                minor_version: 0,
            })
            .unwrap(),
        )
    }

    #[test]
    fn test_empty_name_is_rejected() {
        let error = AssertIndexAbsent::try_new("").unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("AssertIndexAbsent.name"),
            "{error}"
        );
    }

    #[test]
    fn test_passes_when_absent_and_rejects_when_present() {
        let absent = assert_absent("by_a");
        assert!(!absent.is_data_change());

        let other = sample_index_metadata("by_b");
        apply_with_indices(&backed_manifest(), vec![absent], vec![other.clone()]).unwrap();

        let error =
            apply_with_indices(&backed_manifest(), vec![assert_absent("by_b")], vec![other])
                .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("'by_b'"), "{error}");
    }

    #[test]
    fn test_empty_bitmap_segment_still_blocks() {
        let withdrawn = IndexMetadata {
            fragment_bitmap: Some(Default::default()),
            ..sample_index_metadata("by_a")
        };
        let error = apply_with_indices(
            &backed_manifest(),
            vec![assert_absent("by_a")],
            vec![withdrawn],
        )
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("'by_a'"), "{error}");
    }

    #[test]
    fn test_action_order_with_add_drop_and_reset() {
        let existing = sample_index_metadata("by_a");

        apply_with_indices(
            &backed_manifest(),
            vec![assert_absent("by_a"), add_segment("by_a")],
            vec![],
        )
        .unwrap();

        let error = apply_with_indices(
            &backed_manifest(),
            vec![add_segment("by_a"), assert_absent("by_a")],
            vec![],
        )
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");

        apply_with_indices(
            &backed_manifest(),
            vec![
                Action::DropIndex(DropIndex::try_new("by_a").unwrap()),
                assert_absent("by_a"),
            ],
            vec![existing.clone()],
        )
        .unwrap();

        apply_with_indices(
            &backed_manifest(),
            vec![Action::ResetTable(ResetTable), assert_absent("by_a")],
            vec![existing],
        )
        .unwrap();
    }
}
