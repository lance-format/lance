// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use datafusion::execution::SendableRecordBatchStream;
use lance_index::progress::{NoopIndexBuildProgress, noop_progress};
use lance_index::scalar::fmindex::FMIndexScalarIndex;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::{
    BuiltinIndexType, CreatedIndex, OldIndexDataFilter, ScalarIndexParams, TrainingCriteria,
    TrainingOrdering,
};
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::segment_merge::{SegmentMerge, downcast_sources, effective_coverage, open_dyn_sources};
use crate::index::frag_reuse::{SegmentRemappingPlan, StagedRemappingPlans};
use crate::{Dataset, Result};

/// Merge existing partitions and optional newly appended text without rebuilding BWTs.
pub(in crate::index) async fn open_and_merge_segments(
    dataset: &Dataset,
    field_path: &str,
    segments: &[&IndexMetadata],
    new_data: Option<SendableRecordBatchStream>,
    new_store: &LanceIndexStore,
    old_data_filters: &[Option<OldIndexDataFilter>],
    staged: Option<&StagedRemappingPlans>,
) -> Result<CreatedIndex> {
    let sources = open_dyn_sources(dataset, field_path, segments, staged).await?;
    let indices = downcast_sources::<FMIndexScalarIndex>(&sources, segments, "FMIndex")?;
    FMIndexScalarIndex::merge_segments(
        &indices,
        new_data,
        new_store,
        old_data_filters,
        &NoopIndexBuildProgress,
    )
    .await
}

/// Merge one caller-defined group after the lifecycle has reconciled its coverage.
///
/// Also returns whether the segment was built from the dataset's rows.
pub(in crate::index) async fn merge_segments(
    dataset: &Dataset,
    segments: Vec<IndexMetadata>,
    refresh: &super::merge::MergeRefresh,
    has_remapped_coverage: bool,
    staged: Option<&StagedRemappingPlans>,
) -> Result<(IndexMetadata, bool)> {
    lance_index::resources::admission::check_unscoped_index_build("FM index segment merge")?;
    let merge = SegmentMerge::new(dataset, "FMIndex", &segments)?;
    let live_fragments = &dataset.table_state.fragment_bitmap;
    // Returning the staged UUID is safe only if the lifecycle never touched
    // its provenance and every covered fragment still exists.
    if let [segment] = segments.as_slice()
        && refresh.is_empty()
        && staged.is_none()
        && !has_remapped_coverage
        && segment
            .fragment_bitmap
            .as_ref()
            .is_some_and(|coverage| !coverage.is_empty() && coverage.is_subset(live_fragments))
    {
        return Ok((segment.clone(), false));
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
        let fragment_bitmap =
            (merge.stored_coverage_union()? & live_fragments.as_ref()) | refresh.fragments();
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
            noop_progress(),
        )
        .await?;
        return Ok((merge.build_metadata(uuid, fragment_bitmap, created), true));
    }

    let (fragment_bitmap, filters, new_data) = if refresh.is_empty() {
        // Pure merges preserve values from the source snapshot. A deletion
        // in a still-live fragment can be undone before committing this segment.
        let mut coverage = RoaringBitmap::new();
        let mut filters = Vec::with_capacity(segments.len());
        for (segment, to_keep) in segments
            .iter()
            .zip(effective_coverage(dataset, merge.segments())?)
        {
            coverage |= &to_keep;
            filters.push(Some(OldIndexDataFilter::Fragments {
                to_keep,
                to_remove: segment
                    .deleted_fragment_bitmap(live_fragments)
                    .unwrap_or_default(),
            }));
        }
        (coverage, filters, None)
    } else {
        merge
            .staged_row_inputs(
                dataset,
                refresh,
                TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
            )
            .await?
    };
    let (sources, filters): (Vec<_>, Vec<_>) = segments
        .iter()
        .zip(filters)
        .filter(|(_, filter)| {
            !filter
                .as_ref()
                .is_some_and(OldIndexDataFilter::has_empty_allowlist)
        })
        .unzip();
    let (uuid, store) = merge.new_store(dataset)?;
    let created = open_and_merge_segments(
        dataset,
        merge.field_path(),
        &sources,
        new_data,
        &store,
        &filters,
        staged,
    )
    .await?;
    Ok((
        merge.build_metadata(
            uuid,
            fragment_bitmap,
            super::BuiltScalarIndex::from_created(created, &store),
        ),
        sources.is_empty() && !refresh.is_empty(),
    ))
}
