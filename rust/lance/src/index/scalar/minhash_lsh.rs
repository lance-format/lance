// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use datafusion::execution::SendableRecordBatchStream;
use futures::future::try_join_all;
use lance_index::progress::noop_progress;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::minhash_lsh::MinHashLshIndex;
use lance_index::scalar::{CreatedIndex, OldIndexDataFilter};
use lance_table::format::IndexMetadata;

use super::segment_merge::{SegmentMerge, downcast_sources, open_dyn_source};
use crate::index::frag_reuse::StagedRemappingPlans;
use crate::{Dataset, Result};

/// Merge one caller-defined group of MinHash LSH segments into a single segment.
///
/// Rows of fragments that no longer exist are dropped through per-segment
/// filters; the merged segment is rebuilt from the stored signatures without
/// tokenizing the column again.
pub(in crate::index) async fn merge_segments(
    dataset: &Dataset,
    segments: Vec<IndexMetadata>,
    staged: Option<&StagedRemappingPlans>,
) -> Result<IndexMetadata> {
    let merge = SegmentMerge::new(dataset, "MinHash LSH", &segments)?;
    // The merged segment is always written in the current (row-address)
    // format with each source's identifiers copied as-is, so a pre-migration
    // segment's row ids would be misread as addresses wherever the two differ.
    merge.reject_legacy_segments_on_stable(dataset, "MinHash LSH")?;
    // Current segments store addresses. A legacy segment can only reach here
    // without stable row IDs, where its IDs are also physical addresses.
    let (fragment_bitmap, filters) = merge.per_segment_filters(dataset, staged, true).await?;

    let (new_uuid, new_store) = merge.new_store(dataset)?;
    let created_index = open_and_merge_segments(
        dataset,
        merge.field_path(),
        merge.segments(),
        None,
        &new_store,
        &filters,
        staged,
    )
    .await?;

    Ok(merge.build_metadata(
        new_uuid,
        merge.dataset_version(),
        fragment_bitmap,
        super::BuiltScalarIndex::from_created(created_index, &new_store),
    ))
}

pub(in crate::index) async fn open_and_merge_segments(
    dataset: &Dataset,
    field_path: &str,
    segments: &[&IndexMetadata],
    new_data: Option<SendableRecordBatchStream>,
    new_store: &LanceIndexStore,
    filters: &[Option<OldIndexDataFilter>],
    staged: Option<&StagedRemappingPlans>,
) -> Result<CreatedIndex> {
    let opened = try_join_all(segments.iter().map(|&segment| {
        open_dyn_source(
            dataset,
            field_path,
            segment,
            staged.and_then(|plans| plans.get(&segment.uuid)),
        )
    }))
    .await?;
    let source_indices = downcast_sources::<MinHashLshIndex>(&opened, segments, "MinHash LSH")?;
    let sources = source_indices
        .iter()
        .zip(filters)
        .map(|(source, filter)| (*source, filter.as_ref()))
        .collect::<Vec<_>>();

    MinHashLshIndex::merge_segments(&sources, new_data, new_store, noop_progress()).await
}
