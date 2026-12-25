// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_index::progress::IndexBuildProgress;
use lance_index::scalar::fmindex::FMIndexScalarIndex;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::{
    BuiltinIndexType, CreatedIndex, OldIndexDataFilter, ScalarIndexParams, TrainingCriteria,
    TrainingOrdering,
};
use lance_table::format::IndexMetadata;
use uuid::Uuid;

use super::merge::RowMergePlan;
use super::segment_merge::{MergeSources, downcast_sources, open_dyn_sources};
use crate::index::frag_reuse::{SegmentRemappingPlan, StagedRemappingPlans};
use crate::{Dataset, Result};

/// Merge existing partitions and optional newly appended text without rebuilding BWTs.
pub(in crate::index) async fn open_and_merge_segments(
    dataset: &Dataset,
    field_path: &str,
    segments: &[&IndexMetadata],
    plan: &mut RowMergePlan,
    new_store: &LanceIndexStore,
    staged: Option<&StagedRemappingPlans>,
    progress: &dyn IndexBuildProgress,
) -> Result<CreatedIndex> {
    let (segments, filters): (Vec<_>, Vec<_>) = segments
        .iter()
        .copied()
        .zip(std::mem::take(&mut plan.source_filters))
        .filter(|(_, filter)| {
            !filter
                .as_ref()
                .is_some_and(OldIndexDataFilter::has_empty_allowlist)
        })
        .unzip();
    let sources = open_dyn_sources(dataset, field_path, &segments, staged).await?;
    let indices = downcast_sources::<FMIndexScalarIndex>(&sources, &segments, "FMIndex")?;
    let criteria = sources.first().map_or_else(
        || TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
        |source| source.update_criteria().data_criteria,
    );
    let new_data = plan
        .take_training_stream(dataset, field_path, &criteria)
        .await?;
    FMIndexScalarIndex::merge_segments(&indices, new_data, new_store, &filters, progress).await
}

/// A staged FMIndex can sometimes keep its UUID or require a full rebuild.
pub(in crate::index) async fn try_reuse_or_rebuild(
    dataset: &Dataset,
    merge: &MergeSources<'_>,
    refresh: &super::merge::RefreshScope,
    has_remapped_coverage: bool,
    staged: Option<&StagedRemappingPlans>,
    progress: std::sync::Arc<dyn IndexBuildProgress>,
) -> Result<Option<IndexMetadata>> {
    lance_index::resources::admission::check_unscoped_index_build("FM index segment merge")?;
    let segments = merge.segments();
    let live_fragments = &dataset.table_state.fragment_bitmap;
    // Returning the staged UUID is safe only if the lifecycle never touched
    // its provenance and every covered fragment still exists.
    if let &[segment] = segments
        && refresh.is_empty()
        && staged.is_none()
        && !has_remapped_coverage
        && segment
            .fragment_bitmap
            .as_ref()
            .is_some_and(|coverage| !coverage.is_empty() && coverage.is_subset(live_fragments))
    {
        let mut reused = segment.clone();
        reused.minor_version = crate::index::segment::copied_minor_version(segment);
        return Ok(Some(reused));
    }

    let needs_tagged_translation = staged.is_some_and(|plans| {
        segments.iter().any(|segment| {
            matches!(
                plans.get(&segment.uuid),
                Some(SegmentRemappingPlan::Translate { .. })
            ) && segment
                .fragment_bitmap
                .as_ref()
                .is_some_and(|coverage| !coverage.is_disjoint(live_fragments))
        })
    });
    if needs_tagged_translation {
        let fragment_bitmap = (merge.stored_coverage_union()? & live_fragments.as_ref())
            | refresh.affected_fragments();
        let uuid = Uuid::new_v4();
        // The FMIndex reader cannot translate tagged addresses yet. Preserve
        // the staged build API's ability to merge this derived coverage by
        // training it at the snapshot whose addresses it describes.
        let created = super::build_scalar_index(
            dataset,
            merge.field_path(),
            uuid,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::Fm),
            true,
            Some(fragment_bitmap.iter().collect()),
            None,
            progress,
        )
        .await?;
        return Ok(Some(merge.build_metadata(
            uuid,
            fragment_bitmap,
            created,
            None,
        )));
    }

    Ok(None)
}
