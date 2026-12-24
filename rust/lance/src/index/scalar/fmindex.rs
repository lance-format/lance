// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use datafusion::execution::SendableRecordBatchStream;
use lance_index::progress::{NoopIndexBuildProgress, noop_progress};
use lance_index::scalar::fmindex::FMIndexScalarIndex;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::{BuiltinIndexType, CreatedIndex, OldIndexDataFilter, ScalarIndexParams};
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::segment_merge::{SegmentMerge, downcast_sources, open_dyn_sources};
use crate::index::frag_reuse::{SegmentRemappingPlan, StagedRemappingPlans};
use crate::{Dataset, Error, Result};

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
    dataset_version: u64,
    has_remapped_coverage: bool,
    staged: Option<&StagedRemappingPlans>,
) -> Result<(IndexMetadata, bool)> {
    lance_index::resources::admission::check_unscoped_index_build("FM index segment merge")?;
    let merge = SegmentMerge::new(dataset, "FMIndex", &segments)?;
    let live_fragments = &dataset.table_state.fragment_bitmap;
    let mut fragment_bitmap = RoaringBitmap::new();
    let mut sources = Vec::with_capacity(segments.len());
    let mut filters = Vec::with_capacity(segments.len());
    let mut needs_tagged_translation = false;
    for &segment in merge.segments() {
        let effective = segment
            .effective_fragment_bitmap(live_fragments)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "FMIndex segment {} is missing fragment coverage",
                    segment.uuid
                ))
            })?;
        if effective.is_empty() {
            continue;
        }
        fragment_bitmap |= &effective;
        needs_tagged_translation |= matches!(
            staged.and_then(|plans| plans.get(&segment.uuid)),
            Some(SegmentRemappingPlan::Translate { .. })
        );
        sources.push(segment);
        // Pure merges preserve values from the source snapshot. A deletion
        // in a still-live fragment can be undone before committing this segment.
        filters.push(Some(OldIndexDataFilter::Fragments {
            to_keep: effective,
            to_remove: segment
                .deleted_fragment_bitmap(live_fragments)
                .unwrap_or_default(),
        }));
    }

    // Returning the staged UUID is safe only if the lifecycle never touched
    // its provenance and every covered fragment still exists.
    if segments.len() == 1
        && staged.is_none()
        && !has_remapped_coverage
        && !fragment_bitmap.is_empty()
        && segments[0].fragment_bitmap.as_ref() == Some(&fragment_bitmap)
    {
        return Ok((segments[0].clone(), false));
    }

    let (uuid, created, dataset_version, built_from_rows) = if needs_tagged_translation {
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
        (uuid, created, dataset.manifest.version, true)
    } else {
        let (uuid, store) = merge.new_store(dataset)?;
        let created = open_and_merge_segments(
            dataset,
            merge.field_path(),
            &sources,
            None,
            &store,
            &filters,
            staged,
        )
        .await?;
        (
            uuid,
            super::BuiltScalarIndex::from_created(created, &store),
            dataset_version,
            false,
        )
    };
    Ok((
        merge.build_metadata(uuid, dataset_version, fragment_bitmap, created),
        built_from_rows,
    ))
}
