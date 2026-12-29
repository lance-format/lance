// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared vector index and segment selection across scanner, pagination, and retrieval.

use std::collections::HashSet;

use lance_index::metrics::NoOpMetricsCollector;
use lance_linalg::distance::MetricType;
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::index::DatasetIndexExt;
use crate::index::append::is_definition_only_segment;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::segment::{index_type_is_known, segment_may_be_vector};
use crate::index::vector::details::metric_type_from_index_metadata;
use crate::{Dataset, Error, Result};

/// Output of resolving which logical vector index and segments answer a query.
#[derive(Debug)]
pub struct ResolvedVectorSelection {
    /// Name of the chosen logical index, if any.
    pub index_name: Option<String>,
    /// Metric of the chosen index, preserved even when no segments overlap the
    /// requested fragment scope so flat fallback keeps one distance scale.
    pub chosen_metric: Option<MetricType>,
    /// All segments belonging to the chosen index (or explicit segment subset)
    /// before fragment-scope filtering.
    pub chosen_segments: Vec<IndexMetadata>,
    /// Segments overlapping the requested fragment scope.
    pub relevant_segments: Vec<IndexMetadata>,
    /// Resolved metric of `relevant_segments` when non-empty.
    pub relevant_metric: Option<MetricType>,
    /// Whether unnamed selection observed at least one candidate index on the column.
    pub saw_candidate: bool,
}

/// How fragment-scope filtering treats segments with unknown (`None`) coverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnknownCoveragePolicy {
    /// Exclude segments whose `fragment_bitmap` is `None` when a fragment scope is set.
    Exclude,
    /// Retain segments whose `fragment_bitmap` is `None` when a fragment scope is set.
    Retain,
}

/// Caller surface used to phrase explicit segment selection error messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentSelectionContext {
    /// `Scanner::with_index_segments`.
    Scanner,
    /// `Dataset::resolve_vector_target` / `VectorTargetRequest::index_segments`.
    VectorTarget,
}

fn lookup_requested_segments(
    all_indices: &[IndexMetadata],
    requested_uuids: &[Uuid],
    context: SegmentSelectionContext,
) -> Result<Vec<IndexMetadata>> {
    if requested_uuids.is_empty() {
        return Err(Error::invalid_input(match context {
            SegmentSelectionContext::Scanner => {
                "with_index_segments does not accept an empty segment list"
            }
            SegmentSelectionContext::VectorTarget => {
                "explicit vector segment selection cannot be empty"
            }
        }));
    }
    let requested_set: HashSet<Uuid> = requested_uuids.iter().copied().collect();
    let matched: Vec<IndexMetadata> = all_indices
        .iter()
        .filter(|idx| requested_set.contains(&idx.uuid))
        .cloned()
        .collect();
    if matched.len() != requested_set.len() {
        let found_set: HashSet<Uuid> = matched.iter().map(|idx| idx.uuid).collect();
        let missing: Vec<String> = requested_set
            .difference(&found_set)
            .map(ToString::to_string)
            .collect();
        return Err(Error::invalid_input(match context {
            SegmentSelectionContext::Scanner => {
                format!("with_index_segments referenced unknown index segments: {missing:?}")
            }
            SegmentSelectionContext::VectorTarget => {
                format!("requested unknown vector index segments: {missing:?}")
            }
        }));
    }
    Ok(matched)
}

fn retain_relevant_segments(
    segments: Vec<IndexMetadata>,
    requested_fragments: Option<&RoaringBitmap>,
    unknown_coverage: UnknownCoveragePolicy,
) -> Vec<IndexMetadata> {
    if let Some(target_fragments) = requested_fragments {
        segments
            .into_iter()
            .filter(|idx| match idx.fragment_bitmap.as_ref() {
                Some(fragmap) => !fragmap.is_disjoint(target_fragments),
                None => matches!(unknown_coverage, UnknownCoveragePolicy::Retain),
            })
            .collect()
    } else {
        segments
    }
}

async fn resolve_segment_metric(
    dataset: &Dataset,
    column: &str,
    segment: &IndexMetadata,
) -> Result<MetricType> {
    if is_definition_only_segment(segment) {
        metric_type_from_index_metadata(segment).ok_or_else(|| {
            Error::not_supported(format!(
                "vector search requires current vector index details for definition-only segment {}",
                segment.uuid
            ))
        })
    } else if let Some(metric) = metric_type_from_index_metadata(segment) {
        Ok(metric)
    } else {
        Ok(dataset
            .open_vector_index(column, &segment.uuid, &NoOpMetricsCollector)
            .await?
            .metric_type())
    }
}

/// Resolve the logical vector index and candidate segments for a vector query.
///
/// - When `requested_segments` is set, validates that the UUIDs belong to a single
///   logical index on `column` and checks metric compatibility on relevant segments.
/// - Otherwise, selects the first vector index on `column` matching
///   `requested_metric` (or the first vector index on `column` when unset).
#[allow(clippy::too_many_arguments)]
pub async fn resolve_vector_selection(
    dataset: &Dataset,
    column: &str,
    requested_metric: Option<MetricType>,
    requested_segments: Option<&[Uuid]>,
    requested_fragments: Option<&RoaringBitmap>,
    unknown_coverage: UnknownCoveragePolicy,
    segment_context: SegmentSelectionContext,
    all_indices: &[IndexMetadata],
) -> Result<ResolvedVectorSelection> {
    let column_id = dataset.schema().field_id(column)?;

    if let Some(requested_uuids) = requested_segments {
        let requested_index_segments =
            lookup_requested_segments(all_indices, requested_uuids, segment_context)?;
        if requested_index_segments
            .iter()
            .any(|idx| idx.fields.first() != Some(&column_id))
        {
            return Err(Error::invalid_input(match segment_context {
                SegmentSelectionContext::Scanner => format!(
                    "with_index_segments contained a segment that does not belong to vector column '{column}'"
                ),
                SegmentSelectionContext::VectorTarget => {
                    format!("requested segment does not belong to vector column '{column}'")
                }
            }));
        }
        let index_name = requested_index_segments[0].name.clone();
        if requested_index_segments
            .iter()
            .any(|idx| idx.name != index_name)
        {
            return Err(Error::invalid_input(match segment_context {
                SegmentSelectionContext::Scanner => {
                    "with_index_segments must reference segments from a single logical index"
                }
                SegmentSelectionContext::VectorTarget => {
                    "requested vector segments must belong to a single logical index"
                }
            }));
        }
        // From the details alone: opening a segment the scope may exclude would add
        // I/O and a failure mode to what can end as a flat search.
        let chosen_metric = requested_index_segments
            .iter()
            .find_map(metric_type_from_index_metadata);
        let relevant_segments = retain_relevant_segments(
            requested_index_segments.clone(),
            requested_fragments,
            unknown_coverage,
        );
        let relevant_metric = if relevant_segments.is_empty() {
            None
        } else {
            let index_metric =
                resolve_segment_metric(dataset, column, &relevant_segments[0]).await?;
            if let Some(user_metric) = requested_metric
                && user_metric != index_metric
            {
                return Err(Error::invalid_input(match segment_context {
                    SegmentSelectionContext::Scanner => format!(
                        "with_index_segments requested metric {user_metric:?} but the selected index segments use {index_metric:?}"
                    ),
                    SegmentSelectionContext::VectorTarget => format!(
                        "requested metric {user_metric:?} does not match selected vector segments metric {index_metric:?}"
                    ),
                }));
            }
            Some(index_metric)
        };
        return Ok(ResolvedVectorSelection {
            index_name: Some(index_name),
            chosen_metric,
            chosen_segments: requested_index_segments,
            relevant_segments,
            relevant_metric,
            saw_candidate: true,
        });
    }

    // Unnamed selection: an index can only answer a query on the column it is keyed
    // on (`fields[0]`), not on columns merely carried in `fields` / `covering_fields`.
    let candidates = all_indices.iter().filter(|idx| {
        idx.fields.first() == Some(&column_id)
            && index_type_is_known(idx)
            && (requested_metric != Some(MetricType::Cosine) || segment_may_be_vector(idx))
    });

    // A column may carry several vector indices with different metrics. The query's
    // metric participates in selecting one rather than merely vetoing the first
    // candidate (issue #9873).
    let mut selected: Option<(&IndexMetadata, MetricType)> = None;
    let mut saw_candidate = false;
    for candidate in candidates {
        saw_candidate = true;
        let index_metric = if let Some(metric) = metric_type_from_index_metadata(candidate) {
            metric
        } else {
            dataset
                .open_vector_index(column, &candidate.uuid, &NoOpMetricsCollector)
                .await?
                .metric_type()
        };
        match requested_metric {
            None => {
                selected = Some((candidate, index_metric));
                break;
            }
            Some(user_metric) if user_metric == index_metric => {
                selected = Some((candidate, index_metric));
                break;
            }
            Some(_) => continue,
        }
    }

    match selected {
        Some((index, index_metric)) => {
            let chosen_segments = dataset.load_indices_by_name(&index.name).await?;
            let relevant_segments = retain_relevant_segments(
                chosen_segments.clone(),
                requested_fragments,
                unknown_coverage,
            );
            let relevant_metric = (!relevant_segments.is_empty()).then_some(index_metric);
            Ok(ResolvedVectorSelection {
                index_name: Some(index.name.clone()),
                chosen_metric: Some(index_metric),
                chosen_segments,
                relevant_segments,
                relevant_metric,
                saw_candidate,
            })
        }
        None => Ok(ResolvedVectorSelection {
            index_name: None,
            chosen_metric: None,
            chosen_segments: Vec::new(),
            relevant_segments: Vec::new(),
            relevant_metric: None,
            saw_candidate,
        }),
    }
}
