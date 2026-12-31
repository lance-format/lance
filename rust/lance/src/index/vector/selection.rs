// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Named logical vector index resolution and shared segment selection.

use std::collections::HashSet;
use std::sync::Arc;

use lance_core::datatypes::format_field_path_minimal;
use lance_index::INDEX_FILE_NAME;
use lance_index::metrics::NoOpMetricsCollector;
use lance_linalg::distance::MetricType;
use lance_table::format::IndexMetadata;
use lance_table::system_index::is_system_index;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::index::DatasetIndexExt;
use crate::index::append::is_definition_only_segment;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::segment::{
    index_type_is_known, segment_has_btree_details, segment_may_be_vector,
};
use crate::index::vector::details::{is_vector_details_type, metric_type_from_index_metadata};
use crate::index::vector::utils::get_vector_type;
use crate::{Dataset, Error, Result};

/// A validated logical vector index on a specific dataset snapshot.
///
/// The logical index remains bound even when execution searches no indexed
/// segments (for example, when coverage is empty or disjoint from the requested
/// fragments), preserving its metric for flat fallback and validation.
#[derive(Debug, Clone)]
pub struct ResolvedVectorIndex {
    pub name: String,
    pub field_id: i32,
    pub canonical_path: String,
    pub metric_type: MetricType,
    pub segments: Arc<[IndexMetadata]>,
}

impl ResolvedVectorIndex {
    /// Validate that this logical vector index targets `column` and matches
    /// `requested_metric` (if supplied).
    pub fn validate_target(
        &self,
        dataset: &Dataset,
        column: &str,
        requested_metric: Option<MetricType>,
    ) -> Result<()> {
        get_vector_type(dataset.schema(), column)?;
        let column_id = dataset.schema().field_id(column)?;
        if column_id != self.field_id {
            return Err(Error::invalid_input(format!(
                "Vector index '{}' at dataset version {} indexes column '{}', \
                 but the query requests column '{column}'",
                self.name,
                dataset.version_id(),
                self.canonical_path,
            )));
        }
        if let Some(user_metric) = requested_metric
            && user_metric != self.metric_type
        {
            return Err(Error::invalid_input(format!(
                "Vector index '{}' uses metric {:?}, but the query requests metric {:?}",
                self.name, self.metric_type, user_metric
            )));
        }
        Ok(())
    }
}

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

/// Resolve and validate a logical vector index by name on `dataset`.
pub async fn resolve_named_vector_index(
    dataset: &Dataset,
    index_name: &str,
) -> Result<ResolvedVectorIndex> {
    if index_name.is_empty() {
        return Err(Error::invalid_input("Vector index_name must not be empty"));
    }
    let segments = dataset.load_indices_by_name(index_name).await?;
    resolve_named_vector_segments(dataset, index_name, segments).await
}

async fn resolve_named_vector_segments(
    dataset: &Dataset,
    index_name: &str,
    segments: Vec<IndexMetadata>,
) -> Result<ResolvedVectorIndex> {
    let first = segments.first().ok_or_else(|| {
        Error::invalid_input(format!(
            "Vector index '{index_name}' does not exist at dataset version {}",
            dataset.version_id()
        ))
    })?;
    for segment in &segments {
        if is_system_index(segment) {
            return Err(Error::invalid_input(format!(
                "Index '{index_name}' is not a vector index"
            )));
        }
        if let Some(details) = &segment.index_details {
            if !is_vector_details_type(&details.type_url) {
                return Err(Error::invalid_input(format!(
                    "Index '{index_name}' segment {} is not a vector index (details type {})",
                    segment.uuid, details.type_url
                )));
            }
        } else if !is_definition_only_segment(segment)
            && (segment_has_btree_details(segment)
                || segment
                    .files
                    .as_ref()
                    .is_some_and(|files| !files.iter().any(|file| file.path == INDEX_FILE_NAME)))
        {
            return Err(Error::invalid_input(format!(
                "Index '{index_name}' segment {} is not a vector index",
                segment.uuid
            )));
        }
        if !segment.declares_same_fields(first) {
            return Err(Error::invalid_input(format!(
                "Vector index '{index_name}' has inconsistent fields across segments {} and {}",
                first.uuid, segment.uuid
            )));
        }
    }

    let &field_id = first.fields.first().ok_or_else(|| {
        Error::invalid_input(format!(
            "Vector index '{index_name}' does not declare a keyed field"
        ))
    })?;
    let ancestry = dataset
        .schema()
        .field_ancestry_by_id(field_id)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "Vector index '{index_name}' refers to missing field id {field_id}"
            ))
        })?;
    let path_parts: Vec<&str> = ancestry.iter().map(|field| field.name.as_str()).collect();
    let canonical_path = format_field_path_minimal(&path_parts);
    if get_vector_type(dataset.schema(), &canonical_path).is_err() {
        let data_type = ancestry
            .last()
            .map(|field| field.data_type().to_string())
            .unwrap_or_else(|| "unknown".to_string());
        return Err(Error::invalid_input(format!(
            "Index '{index_name}' is not a vector index (field '{canonical_path}' has type {data_type})"
        )));
    }

    let mut recorded_metric = None;
    for segment in &segments {
        if let Some(metric) = metric_type_from_index_metadata(segment) {
            if let Some(expected) = recorded_metric
                && expected != metric
            {
                return Err(Error::index(format!(
                    "Vector index '{index_name}' has inconsistent metrics across segments ({expected:?} vs {metric:?})"
                )));
            }
            recorded_metric = Some(metric);
        }
    }
    let metric_type = match recorded_metric {
        Some(metric) => metric,
        None => {
            let physical = segments
                .iter()
                .find(|segment| !is_definition_only_segment(segment))
                .ok_or_else(|| {
                    Error::not_supported(format!(
                        "vector search requires current vector index details for definition-only segment {}",
                        first.uuid
                    ))
                })?;
            dataset
                .open_vector_index(&canonical_path, &physical.uuid, &NoOpMetricsCollector)
                .await?
                .metric_type()
        }
    };

    Ok(ResolvedVectorIndex {
        name: first.name.clone(),
        field_id,
        canonical_path,
        metric_type,
        segments: segments.into(),
    })
}

/// Resolve the logical vector index and candidate segments for a vector query.
///
/// Supports four combinations of `named_index` and `requested_segments`:
/// - Both set: validates `named_index` against `(column, requested_metric)` and
///   verifies every requested segment UUID exists and belongs to `named_index`.
/// - Only `named_index` set: validates `named_index` against `(column, requested_metric)`
///   and selects all of its segments.
/// - Only `requested_segments` set: validates the UUIDs belong to a single logical
///   index on `column` and checks metric compatibility on relevant segments.
/// - Neither set: selects the first vector index on `column` matching
///   `requested_metric` (or the first vector index on `column` when unset).
#[allow(clippy::too_many_arguments)]
pub async fn resolve_vector_selection(
    dataset: &Dataset,
    column: &str,
    requested_metric: Option<MetricType>,
    named_index: Option<&ResolvedVectorIndex>,
    requested_segments: Option<&[Uuid]>,
    requested_fragments: Option<&RoaringBitmap>,
    unknown_coverage: UnknownCoveragePolicy,
    segment_context: SegmentSelectionContext,
    all_indices: &[IndexMetadata],
) -> Result<ResolvedVectorSelection> {
    if let Some(resolved) = named_index {
        resolved.validate_target(dataset, column, requested_metric)?;
        let chosen_segments = if let Some(requested_uuids) = requested_segments {
            let matched = lookup_requested_segments(all_indices, requested_uuids, segment_context)?;
            for segment in &matched {
                if segment.name != resolved.name {
                    return Err(Error::invalid_input(match segment_context {
                        SegmentSelectionContext::Scanner => format!(
                            "with_index_segments contained segment {} belonging to index '{}', \
                             which does not match requested vector index '{}'",
                            segment.uuid, segment.name, resolved.name
                        ),
                        SegmentSelectionContext::VectorTarget => format!(
                            "requested vector segment {} belongs to index '{}', \
                             which does not match requested vector index '{}'",
                            segment.uuid, segment.name, resolved.name
                        ),
                    }));
                }
            }
            matched
        } else {
            resolved.segments.to_vec()
        };
        let relevant_segments = retain_relevant_segments(
            chosen_segments.clone(),
            requested_fragments,
            unknown_coverage,
        );
        let relevant_metric = (!relevant_segments.is_empty()).then_some(resolved.metric_type);
        return Ok(ResolvedVectorSelection {
            index_name: Some(resolved.name.clone()),
            chosen_metric: Some(resolved.metric_type),
            chosen_segments,
            relevant_segments,
            relevant_metric,
            saw_candidate: true,
        });
    }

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

/// Load the committed vector index segments selected by an optional logical index name.
///
/// When `index_name` is `None`, selects the first compatible vector index on `column`
/// matching `metric_type` (or the first vector index on `column` when `metric_type`
/// is `None`), returning `Ok(None)` if no compatible index exists.
///
/// When `index_name` is `Some`, validates that the named index exists on this snapshot,
/// is a vector index on `column`, and uses `metric_type` (if supplied); missing or
/// incompatible names return an error. Empty or definition-only fragment coverage
/// remains valid and returns the committed segments of that index.
///
/// ```
/// # use lance::{Dataset, Result};
/// # async fn example(dataset: &Dataset) -> Result<()> {
/// let segments = lance::index::vector::load_segments_with_index_name(
///     dataset, "vector", None, Some("vector_idx"),
/// ).await?;
/// assert!(segments.is_some());
/// # Ok(())
/// # }
/// ```
pub async fn load_segments_with_index_name(
    dataset: &Dataset,
    column: &str,
    metric_type: Option<MetricType>,
    index_name: Option<&str>,
) -> Result<Option<Vec<IndexMetadata>>> {
    get_vector_type(dataset.schema(), column)?;
    match index_name {
        Some(name) => {
            let resolved = resolve_named_vector_index(dataset, name).await?;
            resolved.validate_target(dataset, column, metric_type)?;
            Ok(Some(resolved.segments.to_vec()))
        }
        None => {
            let all_indices = dataset.load_indices().await?;
            let selection = resolve_vector_selection(
                dataset,
                column,
                metric_type,
                None,
                None,
                None,
                UnknownCoveragePolicy::Exclude,
                SegmentSelectionContext::Scanner,
                &all_indices,
            )
            .await?;
            if selection.chosen_segments.is_empty() {
                Ok(None)
            } else {
                Ok(Some(selection.chosen_segments))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{
        Array, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
    };
    use arrow_schema::{DataType, Field, Schema};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_index::IndexType;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_table::format::IndexFile;
    use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
    use rstest::rstest;

    use super::*;
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::index::vector::VectorIndexParams;
    use crate::index::vector::details::vector_index_details;

    async fn write_two_vector_dataset() -> Dataset {
        let vec_arr = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![
                1.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]),
            4,
        )
        .unwrap();
        let vec2_arr =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0_f32; 16]), 4)
                .unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("vec", vec_arr.data_type().clone(), false),
            Field::new("vec2", vec2_arr.data_type().clone(), false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
                Arc::new(vec_arr),
                Arc::new(vec2_arr),
            ],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap()
    }

    async fn commit_synthetic_indices(dataset: &mut Dataset, new_indices: Vec<IndexMetadata>) {
        let tx = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices,
                removed_indices: vec![],
            },
            None,
        );
        dataset
            .apply_commit(tx, &Default::default(), &Default::default())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn resolve_named_vector_index_rejects_system_index() {
        let mut ds = write_two_vector_dataset().await;
        let system_index = crate::index::frag_reuse::build_frag_reuse_index_metadata(
            &ds,
            None,
            lance_table::system_index::frag_reuse::FragReuseIndexDetails { versions: vec![] },
            RoaringBitmap::new(),
        )
        .await
        .unwrap();
        commit_synthetic_indices(&mut ds, vec![system_index]).await;

        let err = resolve_named_vector_index(&ds, FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("not a vector index"), "{err}");
    }

    #[tokio::test]
    async fn resolve_named_vector_index_reads_legacy_segment_without_details() {
        let mut ds = write_two_vector_dataset().await;
        let params =
            VectorIndexParams::with_ivf_flat_params(MetricType::Cosine, IvfBuildParams::new(1));
        let mut segment = ds
            .create_index_builder(&["vec"], IndexType::Vector, &params)
            .name("legacy_cos".to_string())
            .execute_uncommitted()
            .await
            .unwrap();
        // Simulate a pre-details legacy manifest entry that retains only on-disk files.
        segment.index_details = None;
        commit_synthetic_indices(&mut ds, vec![segment]).await;

        let resolved = resolve_named_vector_index(&ds, "legacy_cos").await.unwrap();
        assert_eq!(resolved.name, "legacy_cos");
        assert_eq!(resolved.canonical_path, "vec");
        assert_eq!(resolved.metric_type, MetricType::Cosine);
        assert_eq!(resolved.segments.len(), 1);
    }

    #[rstest]
    #[case::files_none(None)]
    #[case::files_empty(Some(Vec::new()))]
    #[tokio::test]
    async fn resolve_named_vector_index_rejects_legacy_definition_only_without_details(
        #[case] files: Option<Vec<IndexFile>>,
    ) {
        let mut ds = write_two_vector_dataset().await;
        let vec_field_id = ds.schema().field_id("vec").unwrap();
        let def_only = IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "legacy_def_only".to_string(),
            fields: vec![vec_field_id],
            covering_fields: vec![],
            dataset_version: ds.manifest.version,
            fragment_bitmap: Some(RoaringBitmap::new()),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        commit_synthetic_indices(&mut ds, vec![def_only]).await;

        let err = resolve_named_vector_index(&ds, "legacy_def_only")
            .await
            .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");
        assert!(
            err.to_string().contains("current vector index details"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn resolve_named_vector_index_rejects_inconsistent_fields_and_metrics() {
        let ds = write_two_vector_dataset().await;
        let vec_id = ds.schema().field_id("vec").unwrap();
        let vec2_id = ds.schema().field_id("vec2").unwrap();
        let l2_details = Arc::new(vector_index_details(
            &VectorIndexParams::with_ivf_flat_params(MetricType::L2, IvfBuildParams::new(1)),
            None,
        ));
        let cos_details = Arc::new(vector_index_details(
            &VectorIndexParams::with_ivf_flat_params(MetricType::Cosine, IvfBuildParams::new(1)),
            None,
        ));
        let dataset_version = ds.manifest.version;
        let make_seg = |name: &str, field_id: i32, details: Arc<prost_types::Any>| IndexMetadata {
            uuid: Uuid::new_v4(),
            name: name.to_string(),
            fields: vec![field_id],
            covering_fields: vec![],
            dataset_version,
            fragment_bitmap: Some(RoaringBitmap::new()),
            index_details: Some(details),
            index_version: 0,
            created_at: None,
            base_id: None,
            files: Some(Vec::new()),
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };

        let err = resolve_named_vector_segments(
            &ds,
            "mixed_fields",
            vec![
                make_seg("mixed_fields", vec_id, l2_details.clone()),
                make_seg("mixed_fields", vec2_id, l2_details.clone()),
            ],
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("inconsistent fields"), "{err}");

        let err = resolve_named_vector_segments(
            &ds,
            "mixed_metrics",
            vec![
                make_seg("mixed_metrics", vec_id, l2_details),
                make_seg("mixed_metrics", vec_id, cos_details),
            ],
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::Index { .. }), "{err}");
        assert!(err.to_string().contains("inconsistent metrics"), "{err}");
    }
}
