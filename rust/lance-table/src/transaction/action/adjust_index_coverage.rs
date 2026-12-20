// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Adjust the fragment coverage of an index segment.

use super::apply::{ApplyError, ApplyResult, WorkingManifest, reject_frag_reuse_history};
use super::proto::{non_empty, required};
use super::{AddIndexSegment, FieldRef, Footprint, Ref};
use crate::format::pb_actions;
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::{Error, Result};
use roaring::RoaringBitmap;
use uuid::Uuid;

/// The contents of an [`AdjustIndexCoverage`], before its caller certifies them with
/// [`AdjustIndexCoverage::try_new_unchecked`].
#[derive(Debug, Clone, PartialEq)]
pub struct AdjustIndexCoverageParts {
    /// The segment whose coverage changes.
    pub uuid: Uuid,
    /// The logical index the segment belongs to. Conflict detection compares
    /// coverage across the segments of one index, so it needs the index and not
    /// just the segment.
    pub name: String,
    /// Fragments to bring into the coverage. A [`Ref::Local`] names one this
    /// operation minted, which is how a segment follows its rows into the
    /// fragment a rewrite in the same operation moved them to.
    pub add_fragments: Vec<Ref>,
    /// Committed fragment ids to drop from the coverage. Unlike the additions
    /// these take no [`Ref`]: a fragment minted in this same operation was not
    /// in the coverage to begin with.
    pub remove_fragments: Vec<u64>,
    /// The fields the segment is keyed on, declared as
    /// [`AddIndexSegmentParts::fields`](super::AddIndexSegmentParts::fields) declares
    /// them. Apply rejects a declaration that does not match the segment.
    pub fields: Vec<FieldRef>,
    /// The fields whose values the segment carries, declared as
    /// [`AddIndexSegmentParts::covering_fields`](super::AddIndexSegmentParts::covering_fields)
    /// declares them.
    pub covering_fields: Vec<FieldRef>,
}

/// Adjust which fragments an existing index segment covers, without rewriting
/// the segment.
///
/// This is how a segment picks up fragments a compaction produced, or lets go
/// of ones it no longer describes, in cases where the index files themselves are
/// still good. Rewriting a segment's contents is a
/// [`RemoveIndexSegment`](super::RemoveIndexSegment) plus an
/// [`AddIndexSegment`](super::AddIndexSegment) instead.
///
/// Additions are applied before removals, so a fragment named on both sides ends
/// up outside the coverage.
///
/// # When a fragment may be added
///
/// Coverage says which fragments a segment's existing index files describe, so a
/// fragment may only be added when they already describe its rows. In practice
/// that means one case: a rewrite -- compaction, or an in-place column rewrite --
/// moved rows the segment already covered into a new fragment, and the segment
/// reaches them using the identifiers already in its files. The matching
/// removal of the old fragment ids belongs in the same action. An address
/// index that relies on fragment reuse keeps its source coverage until its
/// files are remapped.
///
/// Adding a fragment of genuinely new rows is a writer error, even though nothing
/// here can detect it: the segment has no entries for those rows, so a query
/// served by the index would silently miss them. New rows are covered by building
/// a segment over them ([`AddIndexSegment`](super::AddIndexSegment)), not by
/// widening an existing one.
///
/// Widening coverage is a claim about the segment's files, so it can only be
/// built with [`try_new_unchecked`](Self::try_new_unchecked). A removal-only
/// adjustment claims nothing but is built the same way, to keep one
/// constructor per action.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct AdjustIndexCoverage {
    parts: AdjustIndexCoverageParts,
}

impl AdjustIndexCoverage {
    /// Adjust the coverage `parts` describes.
    ///
    /// # Contract
    ///
    /// The caller certifies, and nothing downstream checks, that the segment's
    /// existing index files already describe every row of each fragment in
    /// `add_fragments`, as they stand after this operation. In practice that
    /// means a rewrite moved rows the segment already covered into the
    /// fragment while keeping the identifiers recorded in the index.
    /// Coverage available only through fragment reuse cannot be added
    /// directly. Adding a fragment of new rows breaks the contract.
    ///
    /// Breaking the contract is not undefined behavior, but queries the index
    /// serves miss rows or return the wrong ones.
    ///
    /// # Errors
    ///
    /// Rejects an empty `name`.
    pub fn try_new_unchecked(mut parts: AdjustIndexCoverageParts) -> Result<Self> {
        parts.name = non_empty(parts.name, "AdjustIndexCoverage.name")?;
        Ok(Self { parts })
    }

    /// What the adjustment was built from.
    pub fn parts(&self) -> &AdjustIndexCoverageParts {
        &self.parts
    }

    /// Take the parts back, e.g. to change one and certify the result again
    /// with [`try_new_unchecked`](Self::try_new_unchecked).
    pub fn into_parts(self) -> AdjustIndexCoverageParts {
        self.parts
    }

    pub(super) fn apply(&self, state: &mut WorkingManifest) -> ApplyResult<()> {
        reject_frag_reuse_history("AdjustIndexCoverage", &self.parts.name)?;
        let added = self
            .parts
            .add_fragments
            .iter()
            .map(|fragment| self.coverage_id(state.resolve_fragment(*fragment)?))
            .collect::<ApplyResult<Vec<_>>>()?;
        let removed = self
            .parts
            .remove_fragments
            .iter()
            .map(|fragment| self.coverage_id(state.resolve_fragment(Ref::Committed(*fragment))?))
            .collect::<ApplyResult<Vec<_>>>()?;
        let resolve = |fields: &[FieldRef]| {
            fields
                .iter()
                .map(|field| state.resolve_schema_field(*field, "AdjustIndexCoverage"))
                .collect::<ApplyResult<Vec<_>>>()
        };
        let (fields, covering_fields) = AddIndexSegment::lower_covering(
            &self.parts.name,
            resolve(&self.parts.fields)?,
            resolve(&self.parts.covering_fields)?,
        )?;

        let segment = state.index_segment_mut(self.parts.uuid, &self.parts.name)?;
        if !self.parts.add_fragments.is_empty() && !segment.local_fragment_aliases.is_empty() {
            return Err(ApplyError::Unsupported(Error::not_supported(format!(
                "AdjustIndexCoverage cannot add coverage to segment {} of index '{}' while it carries local_fragment_aliases",
                self.parts.uuid, self.parts.name
            ))));
        }
        if segment.fields != fields || segment.covering_fields != covering_fields {
            return Err(ApplyError::rejected(format!(
                "AdjustIndexCoverage for segment {} of index '{}' declares fields {fields:?} \
                 (carried {covering_fields:?}), which does not match the segment's fields {:?} \
                 (carried {:?}); declare the segment's keyed and carried fields as an \
                 AddIndexSegment would",
                self.parts.uuid, self.parts.name, segment.fields, segment.covering_fields
            )));
        }
        let Some(bitmap) = segment.fragment_bitmap.as_mut() else {
            return Err(ApplyError::rejected(format!(
                "index segment {} records no fragment coverage, so there is nothing to adjust; \
                 rewrite the segment to give it coverage",
                self.parts.uuid
            )));
        };
        let added = added
            .into_iter()
            .filter(|&fragment| bitmap.insert(fragment))
            .collect::<RoaringBitmap>();
        for &fragment in &removed {
            bitmap.remove(fragment);
        }
        if !removed.is_empty() && !segment.local_fragment_aliases.is_empty() {
            segment
                .local_fragment_aliases
                .retain(|_, committed| !removed.contains(committed));
        }
        state.record_added_index_coverage(self.parts.uuid, added);
        Ok(())
    }

    fn coverage_id(&self, fragment: u64) -> ApplyResult<u32> {
        u32::try_from(fragment).map_err(|_| {
            ApplyError::rejected(format!(
                "AdjustIndexCoverage for segment {} names fragment {fragment}, which is beyond \
                 the largest fragment id an index can record ({})",
                self.parts.uuid,
                u32::MAX
            ))
        })
    }

    /// Coverage says which fragments an index describes, never what any of them
    /// hold, so adjusting it cannot change a row a reader sees.
    pub(super) fn is_data_change(&self) -> bool {
        false
    }

    /// The segment, by uuid, plus a claim on the fragments this brings under
    /// the index. The claim is what stops one writer widening a segment onto a
    /// fragment another writer is covering with a segment of its own. Those
    /// fragments are also required to still be there: coverage of a fragment a
    /// concurrent set removed describes rows the dataset no longer has.
    ///
    /// Each committed fragment brought in also records the data of every
    /// keyed and carried field, as [`AddIndexSegment`] does: a rewrite
    /// committing first conflicts, and one committing second prunes the
    /// fragment as it applies. Overlays need nothing, since a read masks one
    /// newer than the segment's `dataset_version`.
    ///
    /// Removals claim nothing: coverage the index gives up cannot collide with
    /// coverage another writer takes on.
    pub(super) fn footprint(&self, footprint: &mut Footprint) {
        footprint.write_segment(self.parts.uuid);
        footprint.extend_index_coverage(
            self.parts.name.clone(),
            self.parts.add_fragments.iter().copied(),
        );
        let dependencies = self
            .parts
            .fields
            .iter()
            .chain(self.parts.covering_fields.iter());
        for fragment in self
            .parts
            .add_fragments
            .iter()
            .filter_map(|fragment| fragment.committed())
        {
            footprint.require_fragment(fragment);
            footprint.require_indexed_field_data(fragment, dependencies.clone().copied());
        }
    }
}

impl DeepSizeOf for AdjustIndexCoverageParts {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.uuid.as_bytes().deep_size_of_children(context)
            + self.name.deep_size_of_children(context)
            + self.add_fragments.deep_size_of_children(context)
            + self.remove_fragments.deep_size_of_children(context)
            + self.fields.deep_size_of_children(context)
            + self.covering_fields.deep_size_of_children(context)
    }
}

impl From<&AdjustIndexCoverage> for pb_actions::AdjustIndexCoverage {
    fn from(value: &AdjustIndexCoverage) -> Self {
        Self {
            uuid: Some((&value.parts.uuid).into()),
            name: value.parts.name.clone(),
            add_fragments: value
                .parts
                .add_fragments
                .iter()
                .map(|fragment| (*fragment).into())
                .collect(),
            remove_fragments: value.parts.remove_fragments.clone(),
            fields: value
                .parts
                .fields
                .iter()
                .map(|field| (*field).into())
                .collect(),
            covering_fields: value
                .parts
                .covering_fields
                .iter()
                .map(|field| (*field).into())
                .collect(),
        }
    }
}

impl TryFrom<pb_actions::AdjustIndexCoverage> for AdjustIndexCoverage {
    type Error = Error;

    fn try_from(message: pb_actions::AdjustIndexCoverage) -> Result<Self> {
        Self::try_new_unchecked(AdjustIndexCoverageParts {
            uuid: Uuid::try_from(&required(message.uuid, "AdjustIndexCoverage.uuid")?)?,
            name: message.name,
            add_fragments: message
                .add_fragments
                .into_iter()
                .map(Ref::try_from)
                .collect::<Result<Vec<_>>>()?,
            remove_fragments: message.remove_fragments,
            fields: message
                .fields
                .into_iter()
                .map(FieldRef::try_from)
                .collect::<Result<Vec<_>>>()?,
            covering_fields: message
                .covering_fields
                .into_iter()
                .map(FieldRef::try_from)
                .collect::<Result<Vec<_>>>()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{DataFile, IndexMetadata, Manifest};
    use crate::transaction::action::test_support::frag_reuse::{
        btree_details, history, table, tagged_history, vector_details,
    };
    use crate::transaction::action::test_support::{apply_with_indices, backed_manifest};
    use crate::transaction::action::{
        Action, AddDataFile, AddFragment, AddFragmentParts, FieldRef, TombstoneFieldData,
        TrimFragReuse,
    };
    use crate::transaction::test_support::sample_index_metadata;
    use lance_file::version::ConcreteFileVersion;
    use rstest::rstest;
    use std::sync::Arc;

    /// `backed_manifest` with fragment ids up to 9 handed out, so an
    /// adjustment can name fragments other than 0 as committed.
    fn manifest_with_reserved_ids() -> Manifest {
        let mut manifest = backed_manifest();
        manifest.max_fragment_id = Some(9);
        manifest
    }

    fn covering(name: &str, fragments: impl IntoIterator<Item = u32>) -> IndexMetadata {
        IndexMetadata {
            fragment_bitmap: Some(fragments.into_iter().collect()),
            ..sample_index_metadata(name)
        }
    }

    fn adjust(uuid: Uuid, name: &str, add: Vec<Ref>, remove: Vec<u64>) -> Action {
        Action::AdjustIndexCoverage(
            AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
                uuid,
                name: name.into(),
                add_fragments: add,
                remove_fragments: remove,
                fields: vec![FieldRef::Committed(0)],
                covering_fields: Vec::new(),
            })
            .unwrap(),
        )
    }

    #[test]
    fn test_adjust_index_coverage_adds_and_removes() {
        let segment = covering("by_a", [0, 1]);
        let (_, indices) = apply_with_indices(
            &manifest_with_reserved_ids(),
            vec![adjust(
                segment.uuid,
                "by_a",
                vec![Ref::Committed(2)],
                vec![1],
            )],
            vec![segment],
        )
        .unwrap();

        assert_eq!(
            indices[0].fragment_bitmap,
            Some([0, 2].into_iter().collect())
        );
    }

    #[test]
    fn test_coverage_can_take_in_a_fragment_minted_in_the_same_operation() {
        // Appending and extending an index's reach over what was appended is
        // one operation, and the fragment has no committed id until apply.
        let segment = covering("by_a", [0]);
        let (_, indices) = apply_with_indices(
            &backed_manifest(),
            vec![
                Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                    id: Ref::Local(0),
                    physical_rows: 10,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: true,
                })),
                adjust(segment.uuid, "by_a", vec![Ref::Local(0)], vec![]),
            ],
            vec![segment],
        )
        .unwrap();

        assert_eq!(
            indices[0].fragment_bitmap,
            Some([0, 1].into_iter().collect())
        );
    }

    #[test]
    fn test_a_fragment_named_on_both_sides_ends_up_uncovered() {
        let segment = covering("by_a", [0]);
        let (_, indices) = apply_with_indices(
            &manifest_with_reserved_ids(),
            vec![adjust(
                segment.uuid,
                "by_a",
                vec![Ref::Committed(5)],
                vec![5],
            )],
            vec![segment],
        )
        .unwrap();

        assert_eq!(indices[0].fragment_bitmap, Some([0].into_iter().collect()));
    }

    /// Widening is held to the same rule as adding a segment: two segments of
    /// one index may not describe the same fragment.
    #[test]
    fn test_widening_onto_a_fragment_a_sibling_segment_covers_is_rejected() {
        let mut manifest = backed_manifest();
        let mut second = manifest.fragments[0].clone();
        second.id = 1;
        second.files[0].path = "data/1.lance".into();
        manifest.fragments = Arc::new(vec![manifest.fragments[0].clone(), second]);
        let widened = covering("by_a", [0]);
        let sibling = covering("by_a", [1]);
        let error = apply_with_indices(
            &manifest,
            vec![adjust(
                widened.uuid,
                "by_a",
                vec![Ref::Committed(1)],
                vec![],
            )],
            vec![widened, sibling],
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("fragment 1"), "{message}");
        assert!(message.contains("counted twice"), "{message}");
    }

    #[rstest]
    #[case::added(vec![Ref::Committed(u64::from(u32::MAX) + 1)], vec![])]
    #[case::removed(vec![], vec![u64::from(u32::MAX) + 1])]
    fn test_a_fragment_id_no_manifest_can_hold_is_rejected(
        #[case] add: Vec<Ref>,
        #[case] remove: Vec<u64>,
    ) {
        let segment = covering("by_a", [0]);
        let error = apply_with_indices(
            &manifest_with_reserved_ids(),
            vec![adjust(segment.uuid, "by_a", add, remove)],
            vec![segment],
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("fragment 4294967296"), "{error}");
    }

    #[test]
    fn test_adjusting_a_segment_that_is_not_there_is_rejected() {
        let error = apply_with_indices(
            &manifest_with_reserved_ids(),
            vec![adjust(
                Uuid::from_u128(1),
                "by_a",
                vec![Ref::Committed(0)],
                vec![],
            )],
            vec![covering("by_a", [0])],
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("is not part of the dataset"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_adjusting_a_segment_with_no_recorded_coverage_is_rejected() {
        // Coverage of "unknown" is not an empty set to add to: turning it into
        // a concrete set would narrow what the segment serves, silently.
        let segment = IndexMetadata {
            fragment_bitmap: None,
            ..sample_index_metadata("system")
        };
        let error = apply_with_indices(
            &manifest_with_reserved_ids(),
            vec![adjust(
                segment.uuid,
                "system",
                vec![Ref::Committed(0)],
                vec![],
            )],
            vec![segment],
        )
        .unwrap_err();

        assert!(
            error.to_string().contains("records no fragment coverage"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_adjusting_a_segment_of_another_index_is_rejected() {
        let segment = covering("by_a", [0]);
        let error = apply_with_indices(
            &manifest_with_reserved_ids(),
            vec![adjust(
                segment.uuid,
                "by_b",
                vec![Ref::Committed(2)],
                vec![],
            )],
            vec![segment],
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("belongs to index 'by_a'"),
            "unexpected error: {error}"
        );
    }

    fn widen_declaring(fields: Vec<i32>, covering_fields: Vec<i32>, onto: u64) -> Action {
        Action::AdjustIndexCoverage(
            AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
                uuid: Uuid::from_u128(1),
                name: "by_a".into(),
                add_fragments: vec![Ref::Committed(onto)],
                remove_fragments: Vec::new(),
                fields: fields.into_iter().map(FieldRef::Committed).collect(),
                covering_fields: covering_fields
                    .into_iter()
                    .map(FieldRef::Committed)
                    .collect(),
            })
            .unwrap(),
        )
    }

    fn rewrite(fragment: u64, field: i32) -> Vec<Action> {
        vec![
            Action::TombstoneFieldData(TombstoneFieldData::new(
                Ref::Committed(fragment),
                vec![FieldRef::Committed(field)],
            )),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(fragment),
                    DataFile::new_unstarted("data/rewritten.lance", ConcreteFileVersion::V2_0),
                    vec![FieldRef::Committed(field)],
                    None,
                    true,
                )
                .unwrap(),
            ),
        ]
    }

    /// The order the footprint lets through: the rewrite lands on a version
    /// where the widened segment already covers the fragment, and takes it
    /// back out.
    #[test]
    fn test_a_rewrite_after_a_widening_prunes_the_widened_fragment() {
        let segment = covering("by_a", [0, 1]);
        let mut manifest = backed_manifest();
        let mut second = manifest.fragments[0].clone();
        second.id = 1;
        second.files[0].path = "data/1.lance".into();
        manifest.fragments = Arc::new(vec![manifest.fragments[0].clone(), second]);

        let (_, indices) = apply_with_indices(&manifest, rewrite(1, 0), vec![segment]).unwrap();

        assert_eq!(indices[0].fragment_bitmap, Some([0].into_iter().collect()));
    }

    /// The declared fields are what the footprint requires, so they have to be
    /// the segment's own. They are declared the way a segment is added, keys
    /// and carried columns apart, and compared with the legacy form the
    /// manifest stores.
    #[rstest]
    #[case::matching(vec![0], vec![], vec![0], vec![], None)]
    #[case::matching_with_a_carried_column(vec![0, 1], vec![1], vec![0], vec![1], None)]
    #[case::different_key(vec![0], vec![], vec![1], vec![], Some("fields"))]
    #[case::missing_key(vec![0], vec![], vec![], vec![], Some("fields"))]
    #[case::undeclared_carried_column(vec![0, 1], vec![1], vec![0, 1], vec![], Some("fields"))]
    #[case::carried_column_declared_as_a_key(vec![0, 1], vec![1], vec![0], vec![], Some("fields"))]
    fn test_the_declared_fields_must_match_the_segment(
        #[case] segment_fields: Vec<i32>,
        #[case] segment_covering_fields: Vec<i32>,
        #[case] fields: Vec<i32>,
        #[case] covering_fields: Vec<i32>,
        #[case] expected_error: Option<&str>,
    ) {
        let mut manifest = manifest_with_reserved_ids();
        manifest.schema.fields.push({
            let mut carried = crate::transaction::action::test_support::added_field("carried");
            carried.id = 1;
            carried
        });
        let segment = IndexMetadata {
            uuid: Uuid::from_u128(1),
            fields: segment_fields,
            covering_fields: segment_covering_fields,
            ..covering("by_a", [0])
        };

        let result = apply_with_indices(
            &manifest,
            vec![widen_declaring(fields, covering_fields, 2)],
            vec![segment],
        );

        let Some(expected_error) = expected_error else {
            let (_, indices) = result.unwrap();
            assert_eq!(
                indices[0].fragment_bitmap,
                Some([0, 2].into_iter().collect())
            );
            return;
        };
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        let message = error.to_string();
        assert!(message.contains(expected_error), "{message}");
        assert!(message.contains("does not match"), "{message}");
    }

    /// The tagged history translates row addresses, so on a table with stable
    /// row ids a segment storing stable row ids cannot widen beside it.
    #[rstest]
    #[case::without_details(None, 1, false)]
    #[case::legacy_vector(vector_details(), 3, false)]
    #[case::vector(vector_details(), 4, true)]
    #[case::legacy_btree(btree_details(), 0, false)]
    #[case::btree(btree_details(), 1, true)]
    fn test_a_segment_widening_beside_a_tagged_history_must_store_row_addresses(
        #[case] index_details: Option<Arc<prost_types::Any>>,
        #[case] index_version: i32,
        #[case] is_allowed: bool,
    ) {
        let segment = IndexMetadata {
            index_details,
            index_version,
            ..covering("idx", [0])
        };
        let uuid = segment.uuid;

        let result = apply_with_indices(
            &table(3, true),
            vec![adjust(uuid, "idx", vec![Ref::Committed(1)], vec![0])],
            vec![segment, tagged_history()],
        );

        if is_allowed {
            result.unwrap();
            return;
        }
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("stores stable row ids"), "{message}");
        assert!(message.contains("'idx'"), "{message}");
        assert!(message.contains(&uuid.to_string()), "{message}");
    }

    /// A trim in the same operation does not exempt a widening: it is judged
    /// against the history before the trim.
    #[rstest]
    #[case::tagged_history(tagged_history(), false)]
    #[case::legacy_history(history(0, Vec::new(), Vec::new()), true)]
    fn test_a_trim_does_not_exempt_a_widening_beside_a_tagged_history(
        #[case] history: IndexMetadata,
        #[case] is_allowed: bool,
    ) {
        let segment = IndexMetadata {
            index_details: vector_details(),
            index_version: 3,
            ..covering("idx", [0])
        };
        let uuid = segment.uuid;

        let result = apply_with_indices(
            &table(3, true),
            vec![
                adjust(uuid, "idx", vec![Ref::Committed(1)], vec![0]),
                Action::TrimFragReuse(TrimFragReuse {}),
            ],
            vec![segment, history],
        );

        if is_allowed {
            result.unwrap();
            return;
        }
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("stores stable row ids"), "{message}");
        assert!(message.contains(&uuid.to_string()), "{message}");
    }

    /// Only widening beside a tagged history on a table with stable row ids is
    /// refused: letting coverage go claims nothing, a legacy history is not
    /// bound by the rule, and without stable row ids a row id is a row
    /// address.
    #[rstest]
    #[case::removal_only(true, Some(tagged_history()), vec![])]
    #[case::no_history(true, None, vec![Ref::Committed(1)])]
    #[case::legacy_history(true, Some(history(0, Vec::new(), Vec::new())), vec![Ref::Committed(1)])]
    #[case::row_addresses(false, Some(tagged_history()), vec![Ref::Committed(1)])]
    fn test_a_row_id_segment_may_adjust_unless_widening_beside_a_tagged_history(
        #[case] stable_row_ids: bool,
        #[case] history: Option<IndexMetadata>,
        #[case] add: Vec<Ref>,
    ) {
        let segment = IndexMetadata {
            index_details: vector_details(),
            index_version: 3,
            ..covering("idx", [0])
        };
        let uuid = segment.uuid;
        let mut indices = vec![segment];
        indices.extend(history);

        apply_with_indices(
            &table(3, stable_row_ids),
            vec![adjust(uuid, "idx", add, vec![0])],
            indices,
        )
        .unwrap();
    }

    #[test]
    fn test_remove_only_adjust_on_aliased_segment_prunes_aliases() {
        let mut segment = covering("by_a", [4, 5]);
        segment.local_fragment_aliases = std::collections::BTreeMap::from([(1, 4), (2, 5)]);
        let uuid = segment.uuid;

        let (_, indices) = apply_with_indices(
            &manifest_with_reserved_ids(),
            vec![adjust(uuid, "by_a", vec![], vec![4])],
            vec![segment],
        )
        .unwrap();

        assert_eq!(indices[0].fragment_bitmap, Some([5].into_iter().collect()));
        assert_eq!(
            indices[0].local_fragment_aliases,
            std::collections::BTreeMap::from([(2, 5)])
        );
    }

    #[test]
    fn test_add_adjust_on_aliased_segment_is_rejected() {
        let mut segment = covering("by_a", [10]);
        segment.local_fragment_aliases = std::collections::BTreeMap::from([(1, 10)]);
        let uuid = segment.uuid;

        let error = apply_with_indices(
            &manifest_with_reserved_ids(),
            vec![adjust(uuid, "by_a", vec![Ref::Committed(2)], vec![])],
            vec![segment],
        )
        .unwrap_err();

        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        assert!(
            error.to_string().contains("local_fragment_aliases"),
            "unexpected error: {error}"
        );
    }
}
