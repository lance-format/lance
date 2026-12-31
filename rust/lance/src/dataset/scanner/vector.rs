// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Vector-search source planning and index-to-flat fallback.
//!
//! This module maps nearest-neighbor queries to indexed or flat plans, applies
//! fragment and segment coverage, combines prefilters, and preserves distance
//! semantics during refinement. Stable-row-ID and deletion handling must match
//! the selected source. Tests live below and in
//! `dataset/tests/dataset_scanner_knn.rs` and
//! `dataset/tests/dataset_scanner_segments.rs`.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef};
use arrow_schema::{DataType, SortOptions};
use datafusion::common::DFSchema;
use datafusion::logical_expr::{Expr, Operator, col, lit};
use datafusion::physical_expr::PhysicalSortExpr;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::partitioned_topk::{PartitionedTopKExec, WindowFnKind};
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::{ExecutionPlan, expressions};
use datafusion::scalar::ScalarValue;
use datafusion_expr::execution_props::ExecutionProps;
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion_physical_expr::expressions::{Column, Literal};
use datafusion_physical_expr::{LexOrdering, Partitioning, PhysicalExpr, create_physical_expr};
use datafusion_physical_plan::empty::EmptyExec;
use datafusion_physical_plan::projection::ProjectionExec;
use futures::future::BoxFuture;
use lance_core::datatypes::OnMissing;
use lance_core::error::LanceOptionExt;
use lance_core::{ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID, ROW_LAST_UPDATED_AT_VERSION};
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::pb::{VectorIndexDetails, vector_index_details::Compression};
use lance_index::scalar::expression::ScalarIndexExpr;
use lance_index::scalar::inverted::DOC_INDEX_COL;
use lance_index::vector::warp::DEFAULT_WARP_NPROBE;
use lance_index::vector::{DIST_COL, Query};
use lance_linalg::distance::MetricType;
use lance_select::{MaskDomain, RowAddrTreeMap};
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;

use crate::index::DatasetIndexExt;
use crate::index::append::is_definition_only_segment;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::scalar_logical::scalar_index_fragment_bitmap;
use crate::index::vector::details::{rq_ignores_lower_bound, vector_index_distance_scales};
use crate::index::vector::utils::{
    default_distance_type_for, get_vector_dim, get_vector_type, has_zero_norm, infer_vector_dim,
    validate_distance_type_for,
};
use crate::index::vector::vector_segments_are_address_domain;
use crate::index::visibility::IndexVisibility;
use crate::io::exec::knn::warp::{WarpExec, WarpParams, warp_supports_segments};
use crate::io::exec::knn::{
    ANNIvfBatchExec, BatchRefineExec, KnnBatchParams, MultivectorScoringExec, QUERY_INDEX_COL,
    QuantizedBatchOptions, knn_empty_result_schema, new_knn_batch_exec, new_knn_exec,
    scale_distance,
};
use crate::io::exec::scalar_index::ScalarIndexExec;
use crate::io::exec::utils::{PreFilterMasks, ScopedFilteredRowsExec, shared_prefilter_source};
use crate::io::exec::{
    FilterPlan as ExprFilterPlan, KNNVectorDistanceExec, LanceFilterExec, Planner, PreFilterSource,
    RowAddrMaskFilterExec, project,
};
use crate::session::index_caches::QuantizedRefinementOptions;
use crate::{Error, Result};

use super::source::ScanOptions;
use super::{DEFAULT_XTR_OVERFETCH, FilterPlan, PlannedFilteredScan, Scanner};

/// Estimated vector bytes above which an unindexed nearest query warns about brute-force
/// search. Matches the flat FTS warning threshold (`BYTES_ACCUMULATED_WARNING_THRESHOLD`).
const FLAT_SEARCH_WARN_BYTES: u64 = 1024 * 1024 * 1024;

#[derive(Clone)]
pub(super) struct VectorRefinement {
    pub(super) column: String,
    pub(super) key: ArrayRef,
    pub(super) metric: MetricType,
}

pub(super) struct VectorFilter<'a> {
    expr: &'a ExprFilterPlan,
    overlay_domain: MaskDomain,
    // When present, these hits already satisfy `expr` in the FTS plan.
    hits: Option<Arc<dyn ExecutionPlan>>,
}

impl<'a> VectorFilter<'a> {
    pub(super) fn scalar(expr: &'a ExprFilterPlan, overlay_domain: MaskDomain) -> Self {
        Self {
            expr,
            overlay_domain,
            hits: None,
        }
    }
}

impl Scanner {
    pub(super) async fn vector_search_source(
        &self,
        filter_plan: &mut FilterPlan,
        overlay_domain: MaskDomain,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if self.include_deleted_rows {
            return Err(Error::invalid_input_source(
                "Cannot include deleted rows in a nearest neighbor search".into(),
            ));
        }
        let Some(query) = self.nearest.as_ref() else {
            return Err(Error::invalid_input("No nearest query".to_string()));
        };

        if self.prefilter {
            log::trace!("source is a vector search (prefilter)");
            // If we are prefiltering then the ann / knn node will take care of the filter
            let source: Arc<dyn ExecutionPlan> = match &filter_plan.fts_filter() {
                Some(fts_query) => {
                    let mut fts_plan = self
                        .fts(
                            &filter_plan.expr_filter_plan,
                            fts_query,
                            fts_query.params(),
                            overlay_domain,
                        )
                        .await?;
                    if query.use_index && self.index_segments.is_some() {
                        // A fragment can contain contributions from multiple segments.
                        // Filter the actual index search, not a flat scan of their fragments.
                        let filter = VectorFilter {
                            expr: &filter_plan.expr_filter_plan,
                            overlay_domain,
                            hits: Some(shared_prefilter_source(fts_plan)),
                        };
                        self.vector_search(&filter, query).await?
                    } else {
                        // Unlike a row allow-list, a stream of list-element hits
                        // can feed the same vector to flat top-k more than once.
                        if fts_plan.schema().field_with_name(DOC_INDEX_COL).is_ok() {
                            fts_plan = self.deduplicate_fts_filter_rows(fts_plan)?;
                        }
                        self.flat_knn_from_hits(fts_plan, query).await?
                    }
                }
                None => {
                    self.vector_search(
                        &VectorFilter::scalar(&filter_plan.expr_filter_plan, overlay_domain),
                        query,
                    )
                    .await?
                }
            };

            filter_plan.disable_refine();
            Ok(source)
        } else {
            log::trace!("source is a vector search (postfilter)");
            // If we are postfiltering then we can't use scalar indices for the filter
            // and will need to run the postfilter in memory
            filter_plan.make_refine_only();
            self.vector_search(
                &VectorFilter::scalar(&ExprFilterPlan::default(), overlay_domain),
                query,
            )
            .await
        }
    }

    async fn flat_knn_from_hits(
        &self,
        hits: Arc<dyn ExecutionPlan>,
        q: &Query,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let projection = self
            .dataset
            .empty_projection()
            .with_row_id()
            .union_column(&q.column, OnMissing::Error)?;
        self.flat_knn(self.take(hits, projection)?, q).await
    }

    // ANN/KNN search execution node with optional prefilter
    // Boxed by hand: the lifetime bounds `#[async_recursion]` adds stop rustc from caching
    // the `Send` proof, which made this slow to compile. See `lance_derive::async_trait`.
    pub(super) fn vector_search<'a>(
        &'a self,
        filter_plan: &'a VectorFilter<'a>,
        q: &'a Query,
    ) -> BoxFuture<'a, Result<Arc<dyn ExecutionPlan>>> {
        Box::pin(self.vector_search_impl(filter_plan, q))
    }

    async fn vector_search_impl(
        &self,
        filter_plan: &VectorFilter<'_>,
        q: &Query,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let mut q = q.clone();

        if matches!(self.quantized_refine_factor, Some(0)) {
            return Err(Error::invalid_input(
                "Quantized refine factor cannot be zero".to_string(),
            ));
        }

        if let Some(refine) = &self.nearest_refine {
            if self.is_batch_nearest {
                return self.batch_per_query_vector_search(filter_plan, &q).await;
            }
            return self
                .cross_column_vector_search(filter_plan, &q, refine)
                .await;
        }

        // Sanity check
        let (vector_type, element_type) = get_vector_type(self.dataset.schema(), &q.column)?;

        let column_id = self.dataset.schema().field_id(q.column.as_str())?;
        let use_index = q.use_index;
        let resident_indices = if use_index {
            self.dataset.resident_vector_planning_indices().await?
        } else {
            None
        };
        let can_reuse_listing = resident_indices.is_some();
        let indices = match resident_indices {
            Some(indices) => indices,
            None if use_index => self.dataset.load_indices().await?,
            None => Arc::new(Vec::new()),
        };
        // The metric of the index chosen for this query. When that index ends up unused
        // because no searched fragment is in its coverage, or the fragment-reuse check drops
        // it, the flat branch below still ranks by it if the query names no metric, so
        // `_distance` keeps one scale whichever fragments are searched.
        let mut chosen_index_metric = None;
        // Every segment of the index chosen for this query, before fragment scoping.
        let mut chosen_index_segments = Vec::new();
        let mut reuse_chosen_coverage = false;
        let mut index_and_segments = if use_index {
            if let Some(requested_segments) = self.index_segments.as_ref() {
                let requested_segment_set =
                    requested_segments.iter().copied().collect::<HashSet<_>>();
                let requested_index_segments = indices
                    .iter()
                    .filter(|idx| requested_segment_set.contains(&idx.uuid))
                    .cloned()
                    .collect::<Vec<_>>();

                if requested_index_segments.len() != requested_segment_set.len() {
                    let found_segment_set = requested_index_segments
                        .iter()
                        .map(|idx| idx.uuid)
                        .collect::<HashSet<_>>();
                    let missing_segments = requested_segment_set
                        .difference(&found_segment_set)
                        .map(ToString::to_string)
                        .collect::<Vec<_>>();
                    return Err(Error::invalid_input(format!(
                        "with_index_segments referenced unknown index segments: {missing_segments:?}",
                    )));
                }

                if requested_index_segments
                    .iter()
                    .any(|idx| idx.fields.first() != Some(&column_id))
                {
                    return Err(Error::invalid_input(format!(
                        "with_index_segments contained a segment that does not belong to vector column '{}'",
                        q.column
                    )));
                }

                let index_name = requested_index_segments[0].name.clone();
                if requested_index_segments
                    .iter()
                    .any(|idx| idx.name != index_name)
                {
                    return Err(Error::invalid_input(
                        "with_index_segments must reference segments from a single logical index"
                            .to_string(),
                    ));
                }

                // From the details alone: opening a segment the scope may exclude would add
                // I/O and a failure mode to what can end as a flat search.
                chosen_index_metric = requested_index_segments
                    .iter()
                    .find_map(crate::index::vector::details::metric_type_from_index_metadata);
                chosen_index_segments = requested_index_segments.clone();
                let selected_index_segments =
                    self.retain_relevant_index_segments(requested_index_segments);
                if selected_index_segments.is_empty() {
                    None
                } else {
                    let first_segment = &selected_index_segments[0];
                    let index_metric = if is_definition_only_segment(first_segment) {
                        // A definition-only index has no files to open.
                        crate::index::vector::details::metric_type_from_index_metadata(
                            first_segment,
                        ).ok_or_else(|| Error::not_supported(format!(
                            "vector search requires current vector index details for definition-only segment {}",
                            first_segment.uuid
                        )))?
                    } else if can_reuse_listing {
                        let mut segment = first_segment.clone();
                        self.dataset
                            .verify_fts_coverage(std::slice::from_mut(&mut segment))
                            .await?;
                        self.dataset
                            .open_vector_index_from_metadata(
                                q.column.as_str(),
                                &segment,
                                &NoOpMetricsCollector,
                            )
                            .await?
                            .metric_type()
                    } else {
                        let idx = self
                            .dataset
                            .open_vector_index(
                                q.column.as_str(),
                                &first_segment.uuid,
                                &NoOpMetricsCollector,
                            )
                            .await?;
                        idx.metric_type()
                    };
                    let use_this_index = match q.metric_type {
                        Some(user_metric) => {
                            if user_metric == index_metric {
                                true
                            } else {
                                return Err(Error::invalid_input(format!(
                                    "with_index_segments requested metric {:?} but the selected index segments use {:?}",
                                    user_metric, index_metric
                                )));
                            }
                        }
                        None => true,
                    };
                    if use_this_index {
                        Some((index_name, selected_index_segments, index_metric))
                    } else {
                        None
                    }
                }
            } else {
                // An index can only answer a query on the column it is keyed on, which
                // is always `fields[0]`. Not `contains`: `fields` also lists columns the
                // index merely carries values for, which it cannot search. Not a boundary
                // derived from `covering_fields` either -- that is computed from a field
                // older writers drop, so it would widen to the carried columns exactly
                // when the declaration is lost.
                let candidates = indices.iter().filter(|i| {
                    i.fields.first() == Some(&column_id)
                        && crate::index::segment::index_type_is_known(i)
                        && (q.metric_type != Some(MetricType::Cosine)
                            || crate::index::segment::segment_may_be_vector(i))
                });

                // A column may carry several vector indices with different metrics. The
                // query's metric has to take part in *selecting* one, not merely veto the
                // first candidate: picking the first keyed index and then rejecting it on
                // a metric mismatch brute-forced the whole column even when another index
                // on it had exactly the requested metric (issue #9873).
                let mut selected: Option<(&IndexMetadata, MetricType)> = None;
                let mut saw_candidate = false;
                let mut opened_metric = false;
                for index in candidates {
                    saw_candidate = true;
                    // Resolve the metric from index metadata first (fast path for newer
                    // indices); open the index only for legacy candidates without details.
                    let index_metric = if let Some(metric) =
                        crate::index::vector::details::metric_type_from_index_metadata(index)
                    {
                        metric
                    } else {
                        // The open can suspend even when this index is later
                        // rejected. Use the guarded lookup after selection.
                        opened_metric = true;
                        self.dataset
                            .open_vector_index(
                                q.column.as_str(),
                                &index.uuid,
                                &NoOpMetricsCollector,
                            )
                            .await?
                            .metric_type()
                    };
                    match q.metric_type {
                        // No metric requested: the first keyed index answers, as before.
                        None => {
                            selected = Some((index, index_metric));
                            break;
                        }
                        Some(user_metric) if user_metric == index_metric => {
                            selected = Some((index, index_metric));
                            break;
                        }
                        // Metric mismatch: keep looking at the column's other indices.
                        Some(_) => continue,
                    }
                }

                match selected {
                    Some((index, index_metric)) => {
                        chosen_index_metric = Some(index_metric);
                        chosen_index_segments = if can_reuse_listing && !opened_metric {
                            self.dataset
                                .index_segments_by_name_from_listing(&indices, &index.name)
                                .await?
                        } else {
                            let unscoped_coverage = self.fragments.is_none() && !self.fast_search;
                            let resident_coverage = if opened_metric && unscoped_coverage {
                                self.dataset
                                    .resident_vector_segments_for_coverage(&index.name)
                                    .await?
                            } else {
                                None
                            };
                            let (segments, can_reuse_coverage) = match resident_coverage {
                                Some(segments) => (segments, true),
                                None => {
                                    self.dataset
                                        .vector_segments_for_planning(
                                            &index.name,
                                            unscoped_coverage,
                                        )
                                        .await?
                                }
                            };
                            reuse_chosen_coverage = can_reuse_coverage;
                            segments
                        };
                        let index_segments =
                            self.retain_relevant_index_segments(chosen_index_segments.clone());
                        let index_frags = self.get_indexed_frags(&index_segments);
                        if !index_segments.is_empty()
                            && (!index_frags.is_empty()
                                || (self.quantized_refine_factor.is_some()
                                    && self.dataset.fragments().is_empty()))
                        {
                            Some((index.name.clone(), index_segments, index_metric))
                        } else {
                            None
                        }
                    }
                    None => {
                        if saw_candidate {
                            // Every index on this column uses a different metric than the
                            // query asked for, so none can accelerate it.
                            log::warn!(
                                "Requested metric {:?} does not match any index on column '{}', falling back to brute-force search",
                                q.metric_type,
                                q.column
                            );
                        } else if !self.fast_search {
                            // `fast_search` skips the flat scan. The estimate uses manifest row
                            // counts (no I/O) and ignores filters, so it is approximate.
                            let searched_fragments = self
                                .fragments
                                .as_deref()
                                .unwrap_or(self.dataset.fragments().as_slice());
                            let num_rows: u64 = searched_fragments
                                .iter()
                                .filter_map(Fragment::num_rows)
                                .map(|rows| rows as u64)
                                .sum();
                            // A warning must never fail the query.
                            let bytes_per_row = (infer_vector_dim(&vector_type).unwrap_or_default()
                                * element_type.primitive_width().unwrap_or_default())
                                as u64;
                            let estimated_bytes = num_rows.saturating_mul(bytes_per_row);
                            if estimated_bytes > FLAT_SEARCH_WARN_BYTES {
                                log::warn!(
                                    "No vector index on column '{}', falling back to brute-force search over {} rows (~{} MiB of vectors); create a vector index on this column to speed up nearest-neighbor queries",
                                    q.column,
                                    num_rows,
                                    estimated_bytes / (1024 * 1024)
                                );
                            }
                        }
                        None
                    }
                }
            }
        } else {
            None
        };

        // Explicit segment selection may remove a contributor to FRI-derived coverage.
        // When fragments are requested, they must still be searched completely.
        // Segment-only search intentionally permits partial results and is unchanged.
        if self.index_segments.is_some()
            && self.fragments.is_some()
            && indices
                .iter()
                .any(lance_table::system_index::frag_reuse::metadata::is_tagged)
            && let Some((name, segments, _)) = &index_and_segments
        {
            let selected: HashSet<_> = segments.iter().map(|segment| segment.uuid).collect();
            let covered = self.get_indexed_frags(segments);
            let missing_contributor = indices.iter().any(|index| {
                index.name == *name
                    && !selected.contains(&index.uuid)
                    && index
                        .fragment_bitmap
                        .as_ref()
                        .is_some_and(|bitmap| !bitmap.is_disjoint(&covered))
            });
            if missing_contributor {
                index_and_segments = None;
            }
        }

        if let Some((index_name, index_segments, index_metric)) = index_and_segments {
            if let Some(factor) = self.quantized_refine_factor {
                Self::validate_quantized_refine(&q, &vector_type, &index_segments, factor)?;
            }
            // Use the index's metric type
            q.metric_type = Some(index_metric);
            validate_distance_type_for(index_metric, &element_type)?;

            if matches!(q.refine_factor, Some(0)) {
                return Err(Error::invalid_input(
                    "Refine factor cannot be zero".to_string(),
                ));
            }
            // A definition-only index has no files or candidates, even on a populated table.
            if index_segments.iter().all(is_definition_only_segment)
                || (self.quantized_refine_factor.is_some() && self.dataset.fragments().is_empty())
            {
                return Ok(Arc::new(EmptyExec::new(knn_empty_result_schema(
                    self.is_batch_nearest,
                ))));
            }
            // A flat search returns no rows for a zero vector, whose cosine distances are
            // all NaN. An index would rank made-up distances, so its rows are dropped.
            let zero_queries = if index_metric == MetricType::Cosine
                && matches!(vector_type, DataType::FixedSizeList(_, _))
            {
                let dim = q.key.len() / self.nearest_query_count;
                (0..self.nearest_query_count)
                    .filter(|i| has_zero_norm(&q.key.slice(i * dim, dim)))
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            // Coverage determines whether to scan appended vectors. That scan
            // can be shared even when the index must search each key separately.
            let fallback_fragments = if self.fast_search {
                Vec::new()
            } else if reuse_chosen_coverage {
                self.dataset
                    .unindexed_fragments_from_listing(&chosen_index_segments)?
            } else {
                self.fragments_missing_from_index_segments(&index_name, &index_segments)
                    .await?
            };
            // Mask data overlay files: compute which row addresses within each segment have
            // been updated by a newer overlay so their ANN entries may be stale.
            // These stale rows are blocked from ANN results via the prefilter and re-scored
            // on the targeted flat path below — only the specific stale rows, not the whole
            // fragment, so sparse overlays incur near-zero overhead.
            let stale_rows = self.overlay_stale_vector_rows(&index_segments)?;
            if self.is_batch_nearest {
                let mixed = !fallback_fragments.is_empty();
                if self
                    .batch_index_search_supported(
                        &q,
                        &index_name,
                        &index_segments,
                        &stale_rows,
                        mixed,
                    )
                    .await?
                {
                    let plan = self
                        .batch_indexed_vector_search(
                            filter_plan,
                            &q,
                            &index_segments,
                            fallback_fragments,
                            &stale_rows,
                        )
                        .await?;
                    return self.drop_zero_queries(plan, &zero_queries);
                }
                if !mixed {
                    return self.batch_per_query_vector_search(filter_plan, &q).await;
                }
                // Only the ANN side needs per-key plans. The flat side can still share I/O.
            }

            let (native_distance_scale, ann_score_scale) =
                if matches!(vector_type, DataType::FixedSizeList(_, _)) {
                    self.indexed_distance_scales(&q, &index_segments).await?
                } else {
                    (1.0, 1.0)
                };

            log::trace!("index found for vector search");
            // A native search on address-based segments can exclude stale
            // rows directly. Exported plans and ID-based segments need IDs.
            let overlay_domain = if !stale_rows.is_empty()
                && filter_plan.overlay_domain == MaskDomain::RowAddress
                && vector_segments_are_address_domain(&index_segments)?
            {
                MaskDomain::RowAddress
            } else {
                MaskDomain::RowId
            };
            let masks = PreFilterMasks::from_visibility(
                &stale_rows,
                overlay_domain,
                self.external_row_mask.clone(),
            )
            .await?;
            let stale_rows = if !self.fast_search
                && !stale_rows.is_empty()
                && self.index_segments.is_some()
                && self.fragments.is_none()
            {
                stale_rows
                    .into_selected_vector_replay(&index_name, &index_segments, &indices)
                    .await?
            } else {
                stale_rows
            };
            // Refine, or merging unindexed and stale rows into the result,
            // re-scores the index's candidates exactly and applies the range
            // to those distances. Retained quantized scores are not re-scored.
            let rescored_exactly = q.refine_factor.is_some()
                || (!self.fast_search
                    && self.quantized_refine_factor.is_none()
                    && (!fallback_fragments.is_empty() || !stale_rows.is_empty()));

            let ann_query = if self.quantized_refine_factor.is_some() {
                let exact_factor = q.refine_factor.unwrap_or(1) as usize;
                let mut ann_query = q.clone();
                ann_query.k = q.k.checked_mul(exact_factor).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "quantized refinement result count overflows: k={} exact_refine_factor={exact_factor}",
                        q.k
                    ))
                })?;
                ann_query.refine_factor = None;
                ann_query
            } else {
                q.clone()
            };

            let ann_node = match vector_type {
                DataType::FixedSizeList(_, _) => {
                    // Apply bounds before the ANN heaps cut their candidate
                    // lists, except for the upper bound of a refined search,
                    // which the ANN node leaves to refinement. An exact
                    // re-score later uses the original bounds.
                    let bound_scale = if rescored_exactly || ann_score_scale != 1.0 {
                        native_distance_scale
                    } else {
                        1.0
                    };
                    let ann_query = Query {
                        lower_bound: self
                            .ann_lower_bound(&q, &index_segments, bound_scale)
                            .await?,
                        upper_bound: q.upper_bound.map(|upper| upper * bound_scale),
                        ..ann_query
                    };
                    self.ann(
                        &ann_query,
                        &index_segments,
                        filter_plan,
                        masks,
                        ann_score_scale,
                    )
                    .await?
                }
                DataType::List(_) => {
                    // WARP and XTR scores are approximate too, so a refined
                    // search leaves the upper bound to refinement here as well.
                    let ann_query = Query {
                        lower_bound: self.ann_lower_bound(&q, &index_segments, 1.0).await?,
                        upper_bound: q.upper_bound.filter(|_| q.refine_factor.is_none()),
                        ..ann_query
                    };
                    // XTR remains for the indices WARP cannot search.
                    if warp_supports_segments(&self.dataset, &q.column, &index_segments).await? {
                        self.multivec_warp_ann(&ann_query, &index_segments, filter_plan, masks)
                            .await?
                    } else {
                        self.multivec_ann(&ann_query, &index_segments, filter_plan, masks)
                            .await?
                    }
                }
                _ => unreachable!(),
            };

            // Mixed batches refine by query index in knn_combined.
            let mut knn_node = if q.refine_factor.is_some() && !self.is_batch_nearest {
                let vector_projection = self
                    .dataset
                    .empty_projection()
                    .union_column(&q.column, OnMissing::Error)
                    .unwrap();
                let knn_node_with_vector = self.take(ann_node, vector_projection)?;
                self.flat_knn(knn_node_with_vector, &q).await?
            } else {
                ann_node
            }; // vector, _distance, _rowid

            if !self.fast_search {
                knn_node = self
                    .knn_combined(
                        &q,
                        fallback_fragments,
                        native_distance_scale * ann_score_scale,
                        &stale_rows,
                        knn_node,
                        filter_plan,
                    )
                    .await?;
            }

            self.drop_zero_queries(knn_node, &zero_queries)
        } else {
            if let Some(factor) = self.quantized_refine_factor {
                // The chosen index answers by flat search when it is still awaiting
                // training or covers none of the searched fragments, as long as it
                // could refine the rows it does cover.
                let refining_segments = chosen_index_segments
                    .iter()
                    .filter(|index| {
                        q.metric_type.is_none()
                            || q.metric_type
                                == crate::index::vector::details::metric_type_from_index_metadata(
                                    index,
                                )
                    })
                    .cloned()
                    .collect::<Vec<_>>();
                if refining_segments.is_empty() {
                    return Err(Error::not_supported(
                        "quantized refinement requires an IVF_RQ flat, IVF_SQ, or IVF_HNSW_SQ vector index",
                    ));
                }
                Self::validate_quantized_refine(&q, &vector_type, &refining_segments, factor)?;
            }
            if self.fast_search {
                return Ok(Arc::new(EmptyExec::new(knn_empty_result_schema(
                    self.is_batch_nearest,
                ))));
            }
            // Resolve metric type for flat search: the query's, else the chosen index's,
            // else the column type's default. An untrained index can record a metric its
            // column cannot use, so such a metric is skipped.
            let metric = q
                .metric_type
                .or(chosen_index_metric
                    .filter(|metric| validate_distance_type_for(*metric, &element_type).is_ok()))
                .unwrap_or_else(|| default_distance_type_for(&element_type));
            q.metric_type = Some(metric);
            validate_distance_type_for(metric, &element_type)?;
            if let Some(hits) = &filter_plan.hits {
                let mut scope = RowAddrTreeMap::new();
                for fragment in self.get_fragments_as_bitmap() {
                    scope.insert_fragment(fragment);
                }
                let rows = ScopedFilteredRowsExec::new(
                    self.dataset.clone(),
                    hits.clone(),
                    Arc::new(scope),
                );
                return self.flat_knn_from_hits(Arc::new(rows), &q).await;
            }
            let filter_plan = filter_plan.expr;
            // No index found. use flat search.
            let mut columns = vec![q.column.clone()];
            if let Some(refine_expr) = filter_plan.refine_expr.as_ref() {
                columns.extend(Planner::column_names_in_expr(refine_expr));
            }
            if let Some(prefilter) = &self.flat_knn_prefilter {
                columns.extend(prefilter.columns.iter().cloned());
            }
            let mut vector_scan_projection = self
                .dataset
                .empty_projection()
                .with_blob_handling(self.blob_handling.clone())
                .with_row_id()
                .union_columns(&columns, OnMissing::Error)?;

            vector_scan_projection.with_row_addr =
                self.projection_plan.physical_projection.with_row_addr;
            vector_scan_projection = self
                .calc_eager_projection(filter_plan, &vector_scan_projection)?
                .union_columns(&columns, OnMissing::Error)?;

            let PlannedFilteredScan { mut plan, .. } = self
                .filtered_read(
                    filter_plan,
                    vector_scan_projection,
                    /*include_deleted_rows=*/ true,
                    self.fragments.clone().map(Arc::new),
                    None,
                    /*is_prefilter= */ true,
                    None,
                )
                .await?;

            // The flat branch never reaches the index-side prefilter, so apply
            // the external row-address mask here against the scanned _rowid.
            if let Some(mask) = self.external_row_mask.clone() {
                plan = Arc::new(RowAddrMaskFilterExec::new(plan, mask));
            }
            if let Some(prefilter) = &self.flat_knn_prefilter {
                plan = (prefilter.filter)(plan);
            }
            self.flat_knn(plan, &q).await
        }
    }

    async fn cross_column_vector_search(
        &self,
        filter_plan: &VectorFilter<'_>,
        q: &Query,
        refine: &VectorRefinement,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let factor = q
            .refine_factor
            .filter(|factor| *factor > 0)
            .ok_or_else(|| {
                Error::invalid_input(
                    "refine_column requires an explicit positive refine_factor".to_string(),
                )
            })?;
        let mut coarse = q.clone();
        coarse.k = q.k.checked_mul(factor as usize).ok_or_else(|| {
            Error::invalid_input("k * refine_factor overflows the candidate budget".to_string())
        })?;
        coarse.refine_factor = None;
        // Bounds apply to the final distance space, not the coarse index.
        coarse.lower_bound = None;
        coarse.upper_bound = None;

        let mut coarse_scanner = self.clone();
        coarse_scanner.nearest_refine = None;
        coarse_scanner.nearest = Some(coarse.clone());
        // Merge indexed, appended, and updated rows before cross-column scoring.
        let candidates = coarse_scanner.vector_search(filter_plan, &coarse).await?;
        let projection = self
            .dataset
            .empty_projection()
            .union_column(&refine.column, OnMissing::Error)?;
        let candidates = self.take(candidates, projection)?;

        let mut final_query = q.clone();
        final_query.column = refine.column.clone();
        final_query.key = refine.key.clone();
        final_query.metric_type = Some(refine.metric);
        final_query.refine_factor = None;
        final_query.use_index = false;
        self.flat_knn(candidates, &final_query).await
    }

    /// Decide whether one ANN scan can serve all keys, independently of
    /// whether the query also needs to scan unindexed fragments.
    async fn batch_index_search_supported(
        &self,
        q: &Query,
        index_name: &str,
        segments: &[IndexMetadata],
        stale_rows: &IndexVisibility,
        mixed: bool,
    ) -> Result<bool> {
        // The batch node cannot apply caller-supplied or overlay block masks,
        // even when fast search skips re-scoring the updated rows.
        if self.external_row_mask.is_some() || !stale_rows.is_empty() {
            return Ok(false);
        }

        let adaptive = q.maximum_nprobes != Some(q.minimum_nprobes);
        let sequential = matches!(q.query_parallelism, 0 | 1);
        let quantized = self.quantized_refine_factor.is_some();

        if q.minimum_nprobes == 0 {
            return Ok(false);
        }
        // The batch late-probe stop budget can differ from single-key search
        // with parallelism or overfetch. Mixed search additionally re-scores
        // only ANN survivors, so visiting partitions in a different order can
        // change the cutoff before filtering.
        let would_fall_back = (adaptive
            && (!sequential || q.refine_factor.is_some_and(|factor| factor > 1)))
            || (mixed && (adaptive || q.minimum_nprobes != 1));
        if would_fall_back {
            // Exhaustive IVF_FLAT Hamming searches score all rows in their
            // initial probe phase. With a prefilter (or no filter) they can
            // safely merge the indexed and flat candidates by exact distance.
            // An omitted maximum also covers the common default one-partition
            // case, once the search-visible segments confirm that geometry.
            if quantized
                || q.metric_type != Some(MetricType::Hamming)
                || (!self.prefilter && !self.filter.is_none())
            {
                return Ok(false);
            }
            let fixed_floor = q
                .minimum_nprobes
                .min(q.maximum_nprobes.unwrap_or(usize::MAX));
            for segment in segments
                .iter()
                .filter(|segment| !is_definition_only_segment(segment))
            {
                if !segment.index_details.as_ref().is_some_and(|details| {
                    crate::index::vector::details::derive_vector_index_type(details) == "IVF_FLAT"
                }) {
                    return Ok(false);
                }
                let index = self
                    .dataset
                    .open_vector_index_from_metadata_for_query(
                        &q.column,
                        segment,
                        &NoOpMetricsCollector,
                    )
                    .await?;
                if index.index_type() != IndexType::IvfFlat
                    || index.total_partitions() > fixed_floor
                {
                    return Ok(false);
                }
            }
        }
        // Shared quantized refinement requires a complete, fixed-probe search.
        if quantized
            && (mixed
                || adaptive
                || q.query_parallelism != 0
                || self.fragments.is_some()
                || self.index_segments.is_some()
                || self.physical_row_addr_prefilter.is_some()
                || segments
                    .iter()
                    .any(|segment| segment.fragment_bitmap.is_none()))
        {
            return Ok(false);
        }

        // The adaptive batch search would drop refinement candidates whose
        // approximate distance is past the upper bound. Single-key search
        // leaves that bound to refinement.
        let adaptive_upper_bound = adaptive && q.refine_factor.is_some() && q.upper_bound.is_some();

        // PQ and SQ use the same accumulator as sequential scalar search.
        // RQ can select different candidates even within a single partition.
        let supports = |ty| match ty {
            IndexType::IvfFlat => !quantized,
            IndexType::IvfPq => !quantized && !adaptive_upper_bound && (!mixed || sequential),
            IndexType::IvfSq => !adaptive_upper_bound && (!mixed || sequential),
            IndexType::IvfRq => !mixed && !adaptive,
            _ => false,
        };
        // Reject unsupported manifests before opening any files.
        if !segments.iter().all(|segment| {
            segment.index_details.as_ref().is_some_and(|details| {
                let name = crate::index::vector::details::derive_vector_index_type(details);
                IndexType::try_from(name.as_str()).is_ok_and(supports)
            })
        }) {
            return Ok(false);
        }
        // Fast search skips the flat scan, but cannot assume complete coverage.
        if quantized
            && self.fast_search
            && !self
                .fragments_missing_from_index_segments(index_name, segments)
                .await?
                .is_empty()
        {
            return Ok(false);
        }
        // Legacy or raw-committed segments can differ from their manifest.
        // Mixed cutoffs and cosine distance conversion depend on physical types.
        if mixed || q.metric_type == Some(MetricType::Cosine) {
            let capabilities = self
                .dataset
                .vector_index_capabilities_for_segments(&q.column, segments)
                .await?;
            return Ok(capabilities
                .into_iter()
                .all(|(ty, supported)| supported && supports(ty)));
        }
        Ok(true)
    }

    /// Target fragments the given `index_segments` do not cover.
    ///
    /// The ANN scan reads only the selected segments' partitions, so these are
    /// exactly the fragments the single-query path re-scores on a flat fallback
    /// in [`Self::knn_combined`]. Coverage is measured against the *selected*
    /// segments rather than every segment of the logical index (which
    /// `Dataset::unindexed_fragments` would do): a caller may select a subset
    /// via [`with_index_segments`](Self::with_index_segments) while another,
    /// unselected segment covers one of the requested fragments.
    pub(super) async fn fragments_missing_from_index_segments(
        &self,
        index_name: &str,
        index_segments: &[IndexMetadata],
    ) -> Result<Vec<Fragment>> {
        if let Some(target_fragments) = &self.fragments {
            let indexed_fragments = self.get_indexed_frags(index_segments);
            Ok(target_fragments
                .iter()
                .filter(|fragment| !indexed_fragments.contains(fragment.id as u32))
                .cloned()
                .collect())
        } else if self.index_segments.is_some() {
            // An explicit segment selection with no fragment restriction searches
            // exactly those segments; there is nothing to fall back for.
            Ok(Vec::new())
        } else {
            self.dataset.unindexed_fragments(index_name).await
        }
    }

    /// The ANN node's input scale and the factor to apply to its output.
    pub(super) async fn indexed_distance_scales(
        &self,
        query: &Query,
        segments: &[IndexMetadata],
    ) -> Result<(f32, f32)> {
        let Some(metric @ MetricType::Cosine) = query.metric_type else {
            return Ok((1.0, 1.0));
        };
        let types = self
            .dataset
            .vector_index_types_for_segments(&query.column, segments)
            .await?;
        Ok(vector_index_distance_scales(metric, types, segments))
    }

    /// The lower bound of the ANN node, whose scores are exact distances times
    /// `scale`.
    ///
    /// A bound that [`rq_ignores_lower_bound`] becomes `f32::MIN`, not `None`:
    /// a search without a range can return rows it did not score, at an
    /// infinite distance.
    async fn ann_lower_bound(
        &self,
        query: &Query,
        segments: &[IndexMetadata],
        scale: f32,
    ) -> Result<Option<f32>> {
        let scaled = query.lower_bound.map(|lower| lower * scale);
        let Some(metric) = query.metric_type else {
            return Ok(scaled);
        };
        // Look up the index types only for a bound that RQ would ignore.
        if !rq_ignores_lower_bound(metric, query.lower_bound, [IndexType::IvfRq]) {
            return Ok(scaled);
        }
        let types = self
            .dataset
            .vector_index_types_for_segments(&query.column, segments)
            .await?;
        if rq_ignores_lower_bound(metric, query.lower_bound, types) {
            Ok(Some(f32::MIN))
        } else {
            Ok(scaled)
        }
    }

    // The batch ANN node cuts each query at its own k. Expand only its
    // candidate budget, keeping the original k for the exact scoring stage.
    fn batch_ann_query(q: &Query) -> Result<Query> {
        let k =
            q.k.checked_mul(q.refine_factor.unwrap_or(1) as usize)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Candidate count overflows usize: k={}, refine_factor={:?}",
                        q.k, q.refine_factor
                    ))
                })?;
        Ok(Query {
            k,
            refine_factor: None,
            ..q.clone()
        })
    }

    async fn batch_indexed_vector_search(
        &self,
        filter_plan: &VectorFilter<'_>,
        q: &Query,
        index_segments: &[IndexMetadata],
        fallback_fragments: Vec<Fragment>,
        stale_rows: &IndexVisibility,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (native_distance_scale, ann_score_scale) =
            self.indexed_distance_scales(q, index_segments).await?;
        let mut batch_query = Self::batch_ann_query(q)?;
        // The ANN scan uses native bounds. BatchRefineExec receives
        // the original query for exact rescoring.
        let bound_scale = if !fallback_fragments.is_empty()
            || q.refine_factor.is_some()
            || ann_score_scale != 1.0
        {
            native_distance_scale
        } else {
            1.0
        };
        batch_query.lower_bound = self.ann_lower_bound(q, index_segments, bound_scale).await?;
        batch_query.upper_bound = q.upper_bound.map(|bound| bound * bound_scale);
        if q.refine_factor.is_some()
            && self.quantized_refine_factor.is_none()
            && q.maximum_nprobes == Some(q.minimum_nprobes)
        {
            // BatchRefineExec applies the upper bound to exact distances. On
            // approximate ones it could only lose rows that are in range.
            // Adaptive probing needs it to decide when to stop.
            batch_query.upper_bound = None;
        }
        let prefilter_source = self
            .ann_prefilter_source(filter_plan, index_segments)
            .await?;
        let retain_vector = self.quantized_refine_factor.is_some()
            && q.refine_factor.is_some()
            && self.projects_vector(&q.column)?;
        let quantized = if let Some(factor) = self.quantized_refine_factor {
            let cache = if matches!(prefilter_source, PreFilterSource::None) {
                self.quantized_refinement_cache_options(index_segments, filter_plan.expr)
            } else {
                None
            };
            let retained_bytes = if retain_vector {
                let Some(bytes) =
                    BatchRefineExec::retained_bytes_per_query(self.dataset.schema(), q)?
                else {
                    return self.batch_per_query_vector_search(filter_plan, q).await;
                };
                bytes
            } else {
                0
            };
            let Some(options) = QuantizedBatchOptions::for_query(
                &batch_query,
                self.nearest_query_count,
                factor,
                cache,
                retained_bytes,
            ) else {
                return self.batch_per_query_vector_search(filter_plan, q).await;
            };
            let adaptive_exact = q.refine_factor.is_some()
                && index_segments.len() == 1
                && batch_query.minimum_nprobes == 1
                && q.metric_type == Some(MetricType::L2)
                && q.lower_bound.is_none()
                && q.upper_bound.is_none()
                && index_segments[0]
                    .index_details
                    .as_ref()
                    .is_some_and(|details| {
                        let index_type =
                            crate::index::vector::details::derive_vector_index_type(details);
                        index_type == "IVF_RQ" || (index_type == "IVF_SQ" && retain_vector)
                    });
            Some(options.with_adaptive_exact(adaptive_exact))
        } else {
            None
        };
        let input: Arc<dyn ExecutionPlan> = if let Some(options) = quantized {
            Arc::new(
                ANNIvfBatchExec::try_new(
                    self.dataset.clone(),
                    index_segments.to_vec(),
                    batch_query,
                    self.nearest_query_count,
                    prefilter_source,
                )?
                .with_quantized_refinement(options),
            )
        } else {
            new_knn_batch_exec(
                self.dataset.clone(),
                index_segments,
                &batch_query,
                self.nearest_query_count,
                prefilter_source,
            )?
        };
        if !fallback_fragments.is_empty() {
            // The mixed merge re-scores indexed candidates against the
            // original keys and bounds before ranking them with flat hits.
            return self
                .knn_combined(
                    q,
                    fallback_fragments,
                    native_distance_scale * ann_score_scale,
                    stale_rows,
                    input,
                    filter_plan,
                )
                .await;
        }
        let input = if quantized.is_some() && q.refine_factor.is_some() {
            input
        } else {
            scale_distance(input, ann_score_scale)?
        };
        if q.refine_factor.is_some() {
            let refine = BatchRefineExec::try_new(
                self.dataset.clone(),
                input,
                q.clone(),
                self.nearest_query_count,
            )?;
            let refine = if quantized.is_some() {
                refine.with_query_chunks(retain_vector)?
            } else {
                refine
            };
            Ok(Arc::new(refine))
        } else {
            Ok(input)
        }
    }

    /// Search each key separately, retaining query indices for the shared merge.
    async fn ann(
        &self,
        q: &Query,
        index_segments: &[IndexMetadata],
        filter_plan: &VectorFilter<'_>,
        masks: PreFilterMasks,
        score_scale: f32,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !self.is_batch_nearest {
            return self
                .single_ann(q, index_segments, filter_plan, masks, score_scale)
                .await;
        }

        let dim = q.key.len() / self.nearest_query_count;
        let mut plans = Vec::with_capacity(self.nearest_query_count);
        for i in 0..self.nearest_query_count {
            let query = Query {
                key: q.key.slice(i * dim, dim),
                ..q.clone()
            };
            let ann = self
                .single_ann(
                    &query,
                    index_segments,
                    filter_plan,
                    masks.clone(),
                    score_scale,
                )
                .await?;
            plans.push(Self::add_query_index_column(ann, i as i32)?);
        }
        Ok(Arc::new(CoalescePartitionsExec::new(UnionExec::try_new(
            plans,
        )?)))
    }

    async fn batch_per_query_vector_search(
        &self,
        filter_plan: &VectorFilter<'_>,
        q: &Query,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let query_dim = q.key.len() / self.nearest_query_count;
        let mut query_plans = Vec::with_capacity(self.nearest_query_count);

        for query_index in 0..self.nearest_query_count {
            let mut single_query = q.clone();
            single_query.key = q.key.slice(query_index * query_dim, query_dim);

            let mut single_scanner = self.clone();
            single_scanner.nearest_query_count = 1;
            single_scanner.is_batch_nearest = false;
            single_scanner.nearest = Some(single_query.clone());
            if let Some(refine) = &self.nearest_refine {
                let refine_dim = refine.key.len() / self.nearest_query_count;
                let mut single_refine = refine.clone();
                single_refine.key = refine.key.slice(query_index * refine_dim, refine_dim);
                single_scanner.nearest_refine = Some(single_refine);
            }

            let single_plan = single_scanner
                .vector_search(filter_plan, &single_query)
                .await?;
            query_plans.push(Self::add_query_index_column(
                single_plan,
                query_index as i32,
            )?);
        }

        let unioned = UnionExec::try_new(query_plans)?;
        let unioned = Arc::new(RepartitionExec::try_new(
            unioned,
            Partitioning::RoundRobinBatch(1),
        )?) as Arc<dyn ExecutionPlan>;

        let ordering = Self::batch_knn_ordering(unioned.as_ref())?;
        Ok(Arc::new(SortExec::new(ordering, unioned)))
    }

    fn batch_knn_ordering(plan: &dyn ExecutionPlan) -> Result<LexOrdering> {
        let schema = plan.schema();
        let ascending = |name| -> Result<PhysicalSortExpr> {
            Ok(
                PhysicalSortExpr::new_default(expressions::col(name, &schema)?)
                    .asc()
                    .nulls_last(),
            )
        };
        Ok([
            ascending(QUERY_INDEX_COL)?,
            ascending(DIST_COL)?,
            ascending(ROW_ID)?,
        ]
        .into())
    }

    fn add_query_index_column(
        plan: Arc<dyn ExecutionPlan>,
        query_index: i32,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = plan.schema();
        let mut projection_exprs = Vec::with_capacity(schema.fields().len() + 1);
        projection_exprs.push((
            Arc::new(Literal::new(ScalarValue::Int32(Some(query_index)))) as Arc<dyn PhysicalExpr>,
            QUERY_INDEX_COL.to_string(),
        ));
        for field in schema.fields() {
            projection_exprs.push((
                Arc::new(Column::new_with_schema(field.name(), schema.as_ref())?)
                    as Arc<dyn PhysicalExpr>,
                field.name().clone(),
            ));
        }
        Ok(Arc::new(ProjectionExec::try_new(projection_exprs, plan)?))
    }

    /// Combine ANN results with KNN results for data appended after index creation
    async fn knn_combined(
        &self,
        q: &Query,
        fallback_fragments: Vec<Fragment>,
        ann_distance_scale: f32,
        stale_rows: &IndexVisibility,
        mut knn_node: Arc<dyn ExecutionPlan>,
        filter_plan: &VectorFilter<'_>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let has_fallback = !fallback_fragments.is_empty();
        let has_stale = !stale_rows.is_empty();

        if !has_fallback && !has_stale {
            return Ok(knn_node);
        }

        let q = q.clone();
        debug_assert!(q.metric_type.is_some());
        let keep_quantized_distances =
            self.quantized_refine_factor.is_some() && q.refine_factor.is_none();

        // Retained ANN scores and flat scores must use one scale before merging.
        // Normalized cosine plans already report on the exact metric's scale.
        let flat_distance_scale = if keep_quantized_distances {
            ann_distance_scale
        } else {
            1.0
        };
        let flat_query = Query {
            lower_bound: q.lower_bound.map(|bound| bound / flat_distance_scale),
            upper_bound: q.upper_bound.map(|bound| bound / flat_distance_scale),
            ..q.clone()
        };

        // Batch candidates already carry a query index. Score each against
        // its own key, not against every key as a flat batch scan would.
        if self.is_batch_nearest && !keep_quantized_distances {
            knn_node = Arc::new(BatchRefineExec::try_new(
                self.dataset.clone(),
                knn_node,
                q.clone(),
                self.nearest_query_count,
            )?);
        } else if !keep_quantized_distances
            && knn_node.schema().column_with_name(&q.column).is_none()
        {
            let vector_projection = self
                .dataset
                .empty_projection()
                .union_column(&q.column, OnMissing::Error)?;
            knn_node = self.take(knn_node, vector_projection)?;
        }

        // The batch merge needs only row IDs and scores. Keep vectors out
        // of the flat heaps even if the output requests them.
        let mut batch;
        let flat_scan = if self.is_batch_nearest {
            batch = self.clone();
            batch.project(&[ROW_ID])?;
            &batch
        } else {
            self
        };

        // Collect flat-path plans; union order matches original (flat before ANN) so test snapshots
        // and downstream plan analyses remain stable.
        let mut flat_inputs: Vec<Arc<dyn ExecutionPlan>> = Vec::new();

        if let Some(hits) = &filter_plan.hits {
            // Both residual sources take current vectors, and can share one
            // top-k over the text hits in the union of their address scopes.
            let mut scope = stale_rows.physical_selection();
            for fragment in &fallback_fragments {
                scope.insert_fragment(fragment.id as u32);
            }
            let rows =
                ScopedFilteredRowsExec::new(self.dataset.clone(), hits.clone(), Arc::new(scope));
            let topk = flat_scan
                .flat_knn_from_hits(Arc::new(rows), &flat_query)
                .await?;
            flat_inputs.push(Arc::new(project(topk, knn_node.schema().as_ref())?));
        } else if has_fallback {
            let topk_fallback = flat_scan
                .unindexed_knn(&flat_query, fallback_fragments, filter_plan.expr)
                .await?;
            let topk_fallback: Arc<dyn ExecutionPlan> =
                Arc::new(project(topk_fallback, knn_node.schema().as_ref())?);
            flat_inputs.push(topk_fallback);
        }

        // Flat KNN for stale rows only (row-level precision).
        // Only specific row addresses need re-scoring, not the whole fragment, so sparse overlays
        // incur near-zero overhead.
        if has_stale && filter_plan.hits.is_none() {
            let filter_plan = filter_plan.expr;
            // Fetch vector + filter columns for the stale rows. `flat_knn` sorts by row id, so the
            // take must carry it (the fallback scan above gets it via `scan_fragments`).
            let mut take_proj = self
                .dataset
                .empty_projection()
                .with_row_id()
                .union_column(&q.column, OnMissing::Error)?;
            if let Some(expr) = filter_plan.full_expr.as_ref() {
                let filter_columns = Planner::column_names_in_expr(expr);
                take_proj = take_proj.union_columns(filter_columns, OnMissing::Error)?;
            }
            let mut stale_node = self
                .row_addrs_take(stale_rows.physical_selection(), take_proj)
                .await?;
            if let Some(expr) = filter_plan.full_expr.as_ref() {
                stale_node = Arc::new(LanceFilterExec::try_new(expr.clone(), stale_node)?);
            }
            let topk_stale = flat_scan.flat_knn(stale_node, &flat_query).await?;
            let topk_stale: Arc<dyn ExecutionPlan> =
                Arc::new(project(topk_stale, knn_node.schema().as_ref())?);
            flat_inputs.push(topk_stale);
        }

        if flat_distance_scale != 1.0 {
            for input in &mut flat_inputs {
                *input = scale_distance(input.clone(), flat_distance_scale)?;
            }
        }

        // Union: flat paths first (matching original order), then ANN results.
        flat_inputs.push(knn_node);
        let unioned = UnionExec::try_new(flat_inputs)?;
        // Exact refinement has already scored the indexed candidates. Each flat
        // input was scored by flat_knn with the same query before the union.
        if self.is_batch_nearest {
            let candidates = Arc::new(CoalescePartitionsExec::new(unioned));
            let ordering = Self::batch_knn_ordering(candidates.as_ref())?;
            Ok(Arc::new(PartitionedTopKExec::try_new(
                candidates,
                ordering,
                1,
                q.k,
                WindowFnKind::RowNumber,
            )?))
        } else if keep_quantized_distances || q.refine_factor.is_some() {
            let parallel = unioned.properties().partitioning.partition_count() > 1;
            Self::sorted_top_k(unioned, q.k, parallel)
        } else {
            self.flat_knn(unioned, &q).await
        }
    }

    async fn unindexed_knn(
        &self,
        q: &Query,
        fragments: Vec<Fragment>,
        filter_plan: &ExprFilterPlan,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let fragments = Arc::new(fragments);
        let scan_node = if self
            .use_scalar_index_for_residual(filter_plan, &fragments)
            .await?
        {
            let projection = self
                .dataset
                .empty_projection()
                .with_row_id()
                .union_column(&q.column, OnMissing::Error)?;
            self.filtered_read(
                filter_plan,
                projection,
                false,
                Some(fragments),
                None,
                true,
                None,
            )
            .await?
            .plan
        } else {
            let mut columns = vec![q.column.clone()];
            let mut options = ScanOptions {
                with_row_id: true,
                ..Default::default()
            };
            if let Some(expr) = &filter_plan.full_expr {
                for column in Planner::column_names_in_expr(expr) {
                    match column.as_str() {
                        ROW_ID => {}
                        ROW_ADDR => options.with_row_address = true,
                        ROW_LAST_UPDATED_AT_VERSION => {
                            options.with_row_last_updated_at_version = true;
                        }
                        ROW_CREATED_AT_VERSION => options.with_row_created_at_version = true,
                        _ => columns.push(column),
                    }
                }
            }
            let scan = self.scan_fragments(
                options,
                Arc::new(self.dataset.schema().project(&columns)?),
                fragments,
                None,
            );
            if let Some(expr) = &filter_plan.full_expr {
                Arc::new(LanceFilterExec::try_new(expr.clone(), scan)?) as Arc<dyn ExecutionPlan>
            } else {
                scan
            }
        };
        // Appended fragments are not covered by the index, so the external
        // row-address mask must be applied to them here.
        let scan_node = match self.external_row_mask.clone() {
            Some(mask) => Arc::new(RowAddrMaskFilterExec::new(scan_node, mask)) as _,
            None => scan_node,
        };
        self.flat_knn(scan_node, q).await
    }

    async fn use_scalar_index_for_residual(
        &self,
        filter: &ExprFilterPlan,
        fragments: &[Fragment],
    ) -> Result<bool> {
        let Some(expr) = &filter.index_query else {
            return Ok(false);
        };
        let covered = self.fragments_covered_by_index_query(expr).await?;
        let is_covered = |fragment: &Fragment| covered.contains(fragment.id as u32);

        // A comparison on a mixed tail can match scattered rows in every
        // vector read window. Scan and filter it once instead of evaluating
        // the index again and scoring the matches in many small batches.
        let comparison = matches!(
            &filter.full_expr,
            Some(Expr::BinaryExpr(cmp))
                if matches!(
                    cmp.op,
                    Operator::Eq | Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
                )
        );
        if comparison && filter.is_exact_index_search() {
            Ok(fragments.iter().all(is_covered))
        } else {
            Ok(fragments.iter().any(is_covered))
        }
    }

    // Boxed by hand: the lifetime bounds `#[async_recursion]` adds stop rustc from caching
    // the `Send` proof, which made this slow to compile. See `lance_derive::async_trait`.
    fn fragments_covered_by_index_query<'a>(
        &'a self,
        index_expr: &'a ScalarIndexExpr,
    ) -> BoxFuture<'a, Result<RoaringBitmap>> {
        Box::pin(self.fragments_covered_by_index_query_impl(index_expr))
    }

    async fn fragments_covered_by_index_query_impl(
        &self,
        index_expr: &ScalarIndexExpr,
    ) -> Result<RoaringBitmap> {
        match index_expr {
            ScalarIndexExpr::And(lhs, rhs) => {
                Ok(self.fragments_covered_by_index_query(lhs).await?
                    & self.fragments_covered_by_index_query(rhs).await?)
            }
            ScalarIndexExpr::Or(lhs, rhs) => Ok(self.fragments_covered_by_index_query(lhs).await?
                & self.fragments_covered_by_index_query(rhs).await?),
            ScalarIndexExpr::Not(expr) => self.fragments_covered_by_index_query(expr).await,
            ScalarIndexExpr::Query(search) => scalar_index_fragment_bitmap(
                self.dataset.as_ref(),
                &search.column,
                &search.index_name,
            )
            .await?
            .ok_or_else(|| {
                crate::Error::internal(format!(
                    "Index not found even though it must have been found earlier: {}",
                    search.index_name
                ))
            }),
        }
    }

    /// Given an index query, split the fragments into two groups and collect per-row stale data.
    ///
    /// - `relevant_frags`: covered by ALL indices. Stale rows within them are returned separately
    ///   so callers can block them from `MaterializeIndexExec` and re-score via a targeted take.
    /// - `missing_frags`: not covered by at least one index; fall back to full scan + filter.
    /// - `stale_rows`: per-fragment row offsets whose indexed values are stale due to a data
    ///   overlay committed after the index was built (field-aware, version-gated). Empty when no
    ///   overlays are present.
    ///
    /// There is no point in partially indexing a fragment (some indices cover it, others do not).
    /// If we have to do a full scan of a fragment for any reason, we do it entirely.
    pub(super) async fn partition_frags_by_coverage(
        &self,
        index_expr: &ScalarIndexExpr,
        fragments: Arc<Vec<Fragment>>,
    ) -> Result<(Vec<Fragment>, Vec<Fragment>, IndexVisibility)> {
        let covered_frags = self.fragments_covered_by_index_query(index_expr).await?;
        let stale_rows = self
            .overlay_stale_index_rows(index_expr, fragments.as_slice())
            .await?;
        let mut relevant_frags = Vec::with_capacity(fragments.len());
        let mut missing_frags = Vec::with_capacity(fragments.len());
        for fragment in fragments.iter() {
            if covered_frags.contains(fragment.id as u32) {
                // Indexed fragments stay on the indexed path. Stale rows within them are blocked
                // from the index result and re-evaluated separately via a targeted take.
                relevant_frags.push(fragment.clone());
            } else {
                missing_frags.push(fragment.clone());
            }
        }
        Ok((relevant_frags, missing_frags, stale_rows))
    }

    /// Add a knn search node to the input plan
    pub(super) async fn flat_knn(
        &self,
        input: Arc<dyn ExecutionPlan>,
        q: &Query,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (_, element_type) = get_vector_type(self.dataset.schema(), &q.column)?;
        let mut metric_type = q.metric_type;
        // Ranking FTS hits still needs the index's metric, even though the rows
        // are scored directly instead of being retrieved through ANN.
        if metric_type.is_none() && q.use_index {
            let column_id = self.dataset.schema().field_id(&q.column)?;
            let indices = self.dataset.load_indices().await?;
            if let Some(index) = indices.iter().find(|index| {
                index.fields.first() == Some(&column_id)
                    && crate::index::segment::index_type_is_known(index)
            }) {
                let index_metric = if let Some(metric) =
                    crate::index::vector::details::metric_type_from_index_metadata(index)
                {
                    metric
                } else {
                    self.dataset
                        .open_vector_index(&q.column, &index.uuid, &NoOpMetricsCollector)
                        .await?
                        .metric_type()
                };
                // Match the flat fallback in vector_search for untrained indices
                // whose recorded metric is incompatible with the column type.
                if validate_distance_type_for(index_metric, &element_type).is_ok() {
                    metric_type = Some(index_metric);
                }
            }
        }
        let metric_type = metric_type.unwrap_or_else(|| default_distance_type_for(&element_type));
        validate_distance_type_for(metric_type, &element_type)?;
        let input = if self.is_batch_nearest {
            Arc::new(CoalescePartitionsExec::new(input)) as Arc<dyn ExecutionPlan>
        } else {
            input
        };
        let retain_vector = self.is_batch_nearest && self.projects_vector(&q.column)?;
        let flat_dist = Arc::new(KNNVectorDistanceExec::try_new_batch(
            input,
            &q.column,
            q.key.clone(),
            KnnBatchParams {
                is_batch: self.is_batch_nearest,
                query_count: self.nearest_query_count,
                k: q.k,
                lower_bound: q.lower_bound,
                upper_bound: q.upper_bound,
                distance_type: metric_type,
                retain_vector,
            },
        )?);

        if self.is_batch_nearest {
            return Ok(flat_dist);
        }

        let lower: Option<(Expr, Arc<dyn PhysicalExpr>)> = q
            .lower_bound
            .map(|v| -> Result<(Expr, Arc<dyn PhysicalExpr>)> {
                let logical = col(DIST_COL).gt_eq(lit(v));
                let schema = flat_dist.schema();
                let df_schema = DFSchema::try_from(schema)?;
                let physical = create_physical_expr(
                    &logical,
                    &df_schema,
                    &ExecutionProps::new(),
                    &PhysicalPlanningContext::default(),
                )?;
                Ok::<(Expr, Arc<dyn PhysicalExpr>), _>((logical, physical))
            })
            .transpose()?;

        let upper = q
            .upper_bound
            .map(|v| -> Result<(Expr, Arc<dyn PhysicalExpr>)> {
                let logical = col(DIST_COL).lt(lit(v));
                let schema = flat_dist.schema();
                let df_schema = DFSchema::try_from(schema)?;
                let physical = create_physical_expr(
                    &logical,
                    &df_schema,
                    &ExecutionProps::new(),
                    &PhysicalPlanningContext::default(),
                )?;
                Ok::<(Expr, Arc<dyn PhysicalExpr>), _>((logical, physical))
            })
            .transpose()?;

        let filter_expr = match (lower, upper) {
            (Some((llog, _)), Some((ulog, _))) => {
                let logical = llog.and(ulog);
                let schema = flat_dist.schema();
                let df_schema = DFSchema::try_from(schema)?;
                let physical = create_physical_expr(
                    &logical,
                    &df_schema,
                    &ExecutionProps::new(),
                    &PhysicalPlanningContext::default(),
                )?;
                Some((logical, physical))
            }
            (Some((llog, lphys)), None) => Some((llog, lphys)),
            (None, Some((ulog, uphys))) => Some((ulog, uphys)),
            (None, None) => None,
        };

        let knn_plan: Arc<dyn ExecutionPlan> = if let Some(filter_expr) = filter_expr {
            Arc::new(LanceFilterExec::try_new(filter_expr.0, flat_dist)?)
        } else {
            flat_dist
        };

        // The distance operator requires one input partition. Its pre-optimization
        // partition count can still reflect all children of the residual union.
        Self::sorted_top_k(knn_plan, q.k, false)
    }

    fn sorted_top_k(
        input: Arc<dyn ExecutionPlan>,
        k: usize,
        parallel: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let options = SortOptions {
            descending: false,
            nulls_first: false,
        };
        // The second key only has to make the order total, so it is whichever
        // identity the input carries: `_rowid` for a scan, `_rowaddr` for rows
        // that reached here from an FTS plan, which ranks on the identifier its
        // postings store.
        let input_schema = input.schema();
        let identity = if input_schema.column_with_name(ROW_ID).is_some() {
            ROW_ID
        } else {
            ROW_ADDR
        };
        let ordering: LexOrdering = [
            PhysicalSortExpr {
                expr: expressions::col(DIST_COL, input_schema.as_ref())?,
                options,
            },
            PhysicalSortExpr {
                expr: expressions::col(identity, input_schema.as_ref())?,
                options,
            },
        ]
        .into();
        let sorted = Arc::new(
            SortExec::new(ordering.clone(), input)
                .with_preserve_partitioning(parallel)
                .with_fetch(Some(k)),
        );
        let sorted: Arc<dyn ExecutionPlan> = if parallel {
            Arc::new(SortPreservingMergeExec::new(ordering, sorted).with_fetch(Some(k)))
        } else {
            sorted
        };
        Self::flat_knn_not_null_filter(sorted)
    }

    fn projects_vector(&self, column: &str) -> Result<bool> {
        let field_id = self.dataset.schema().field_id(column)?;
        Ok(self
            .projection_plan
            .physical_projection
            .contains_field_id(field_id))
    }

    fn flat_knn_not_null_filter(
        knn_plan: Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let logical_not_null = col(DIST_COL).is_not_null();
        Ok(Arc::new(LanceFilterExec::try_new(
            logical_not_null,
            knn_plan,
        )?))
    }

    pub(super) fn get_fragments_as_bitmap(&self) -> RoaringBitmap {
        if let Some(fragments) = &self.fragments {
            RoaringBitmap::from_iter(fragments.iter().map(|f| f.id as u32))
        } else {
            self.dataset.fragment_bitmap().as_ref().clone()
        }
    }

    /// Reject a quantized refinement that `segments` could not serve.
    fn validate_quantized_refine(
        q: &Query,
        vector_type: &DataType,
        segments: &[IndexMetadata],
        factor: u32,
    ) -> Result<()> {
        let candidate_count = q.k
            .checked_mul(q.refine_factor.unwrap_or(1) as usize)
            .and_then(|count| count.checked_mul(factor as usize))
            .ok_or_else(|| Error::invalid_input(format!(
                "quantized refinement candidate count overflows: k={}, quantized_refine_factor={factor}, exact_refine_factor={}",
                q.k, q.refine_factor.unwrap_or(1)
            )))?;
        if matches!(vector_type, DataType::List(_)) {
            return Err(Error::not_supported(
                "quantized refinement is not supported for multivector columns",
            ));
        }
        for segment in segments {
            let unsupported_index = || {
                Error::not_supported(format!(
                    "quantized refinement requires an IVF_RQ flat, IVF_SQ, or IVF_HNSW_SQ index, got {} (segment {})",
                    segment
                        .index_details
                        .as_ref()
                        .map(|details| {
                            crate::index::vector::details::derive_vector_index_type(details)
                        })
                        .unwrap_or_else(|| "legacy index".to_string()),
                    segment.uuid
                ))
            };
            let raw_details = segment
                .index_details
                .as_ref()
                .ok_or_else(unsupported_index)?;
            let details = raw_details
                .to_msg::<VectorIndexDetails>()
                .map_err(|error| {
                    Error::index(format!(
                        "invalid vector index details for segment {}: {error}",
                        segment.uuid
                    ))
                })?;
            match &details.compression {
                Some(Compression::Rq(_)) if details.hnsw_index_config.is_none() => {}
                Some(Compression::Sq(sq)) => {
                    if sq.num_bits != 8 {
                        return Err(Error::not_supported(format!(
                            "quantized refinement requires SQ8, got SQ num_bits={}",
                            sq.num_bits
                        )));
                    }
                    if details.hnsw_index_config.is_some()
                        && let Some(ef) = q.ef
                        && ef < candidate_count
                    {
                        return Err(Error::invalid_input(format!(
                            "ef must be greater than or equal to the quantized refinement candidate count: ef={ef}, candidate_count={candidate_count}"
                        )));
                    }
                }
                _ => return Err(unsupported_index()),
            }
        }
        Ok(())
    }

    pub(super) fn retain_relevant_index_segments(
        &self,
        index_segments: Vec<IndexMetadata>,
    ) -> Vec<IndexMetadata> {
        if let Some(fragments) = &self.fragments {
            let target_fragments = RoaringBitmap::from_iter(fragments.iter().map(|f| f.id as u32));
            index_segments
                .into_iter()
                .filter(|idx| {
                    idx.fragment_bitmap
                        .as_ref()
                        .is_some_and(|fragmap| !(fragmap & &target_fragments).is_empty())
                })
                .collect()
        } else {
            index_segments
        }
    }

    /// Retain only fragments that are in the user-specified fragment list.
    /// If no fragment list is specified, returns the fragments unchanged.
    pub(super) fn retain_target_fragments(&self, mut fragments: Vec<Fragment>) -> Vec<Fragment> {
        if let Some(target) = &self.fragments {
            let bitmap = RoaringBitmap::from_iter(target.iter().map(|f| f.id as u32));
            fragments.retain(|f| bitmap.contains(f.id as u32));
        }
        fragments
    }

    pub(super) fn get_indexed_frags(&self, index: &[IndexMetadata]) -> RoaringBitmap {
        let all_fragments = self.get_fragments_as_bitmap();

        let mut all_indexed_frags = RoaringBitmap::new();
        for idx in index {
            if let Some(fragmap) = idx.fragment_bitmap.as_ref() {
                all_indexed_frags |= fragmap;
            } else {
                // If any index is missing the fragment bitmap it is safest to just assume we
                // need all fragments
                return all_fragments;
            }
        }

        all_indexed_frags & all_fragments
    }

    /// Choose the prefilter source for an indexed ANN scan.
    ///
    /// Skip the row-ID allow-list when there is no predicate and every selected
    /// segment has known coverage with no currently visible fragment outside the
    /// scan scope. The scope cannot reject an indexed row in that case.
    /// `DatasetPreFilter` still enforces deletions and missing fragments, while
    /// ANN retains overlay and external masks.
    ///
    /// Check the segments' raw bitmaps: [`Self::get_indexed_frags`] intersects
    /// coverage with the scan scope and would hide excluded fragments. Obsolete
    /// fragment IDs do not block this optimization because they are not visible
    /// in the current snapshot. Predicates, unknown coverage, partial coverage,
    /// and an empty segment list fall back to [`Self::prefilter_source`].
    async fn ann_prefilter_source(
        &self,
        filter_plan: &VectorFilter<'_>,
        indices: &[IndexMetadata],
    ) -> Result<PreFilterSource> {
        if let Some(hits) = &filter_plan.hits {
            return Ok(PreFilterSource::FilteredRowIds(hits.clone()));
        }
        let filter_plan = filter_plan.expr;
        if filter_plan.is_empty() && !indices.is_empty() {
            let excluded_fragments =
                self.dataset.fragment_bitmap().as_ref() - &self.get_fragments_as_bitmap();
            let has_full_index_coverage = indices.iter().all(|index| {
                index
                    .fragment_bitmap
                    .as_ref()
                    .is_some_and(|fragments| fragments.is_disjoint(&excluded_fragments))
            });
            if has_full_index_coverage {
                return Ok(PreFilterSource::None);
            }
        }
        // The search consults the prefilter against the identifiers its
        // segments store.
        let domain = if vector_segments_are_address_domain(indices.iter())? {
            MaskDomain::RowAddress
        } else {
            MaskDomain::RowId
        };
        self.prefilter_source(filter_plan, self.get_indexed_frags(indices), domain)
            .await
    }

    fn quantized_refinement_cache_options(
        &self,
        index: &[IndexMetadata],
        filter_plan: &ExprFilterPlan,
    ) -> Option<QuantizedRefinementOptions> {
        self.nearest
            .as_ref()
            .filter(|_| {
                self.quantized_refine_factor.is_some()
                    && self.filter.is_none()
                    && filter_plan.is_empty()
                    && self.fragments.is_none()
                    && self.index_segments.is_none()
                    && self.physical_row_addr_prefilter.is_none()
                    && self.get_indexed_frags(index) == **self.dataset.fragment_bitmap()
            })
            .map(|query| QuantizedRefinementOptions {
                result_count: query.k,
                exact_factor: query.refine_factor,
            })
    }

    /// Create an Execution plan to do indexed ANN search
    async fn single_ann(
        &self,
        q: &Query,
        index: &[IndexMetadata],
        filter_plan: &VectorFilter<'_>,
        masks: PreFilterMasks,
        score_scale: f32,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let prefilter_source = self.ann_prefilter_source(filter_plan, index).await?;
        let inner_fanout_search = new_knn_exec(
            self.dataset.clone(),
            index,
            q,
            prefilter_source,
            masks,
            self.quantized_refine_factor,
            self.quantized_refinement_cache_options(index, filter_plan.expr),
        )?;
        let sort_expr = PhysicalSortExpr {
            expr: expressions::col(DIST_COL, inner_fanout_search.schema().as_ref())?,
            options: SortOptions {
                descending: false,
                nulls_first: false,
            },
        };
        let sort_expr_row_id = PhysicalSortExpr {
            expr: expressions::col(ROW_ID, inner_fanout_search.schema().as_ref())?,
            options: SortOptions {
                descending: false,
                nulls_first: false,
            },
        };
        let top_k = Arc::new(
            SortExec::new([sort_expr, sort_expr_row_id].into(), inner_fanout_search)
                .with_fetch(Some(q.k * q.refine_factor.unwrap_or(1) as usize)),
        );
        // A positive rescale preserves rank. Keep the ANN sort directly above
        // the sub-index so distribution rules and remote optimizers see it.
        scale_distance(top_k, score_scale)
    }

    /// Create an execution plan for WARP multivector search.
    ///
    /// Unlike XTR's independent per-token ANN searches, [`WarpExec`] scores
    /// every query token against the IVF centroids once to choose its
    /// partitions and missing-similarity estimate, scores every token of those
    /// partitions, and merges the scores into the top k documents.
    async fn multivec_warp_ann(
        &self,
        q: &Query,
        index: &[IndexMetadata],
        filter_plan: &VectorFilter<'_>,
        masks: PreFilterMasks,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let dim = get_vector_dim(self.dataset.schema(), &q.column)?;
        let params = WarpParams {
            // WARP probes a fixed count rather than expanding until k results
            // are found, so an explicit ceiling is its default budget.
            nprobe: q.maximum_nprobes.unwrap_or(DEFAULT_WARP_NPROBE),
            minimum_nprobes: q.minimum_nprobes,
            maximum_nprobes: q.maximum_nprobes,
            search_effort: q.search_effort,
            imputation_rank: self.warp_imputation_rank,
            k: q.k,
            approx_mode: q.approx_mode,
        };
        let prefilter_source = self.ann_prefilter_source(filter_plan, index).await?;
        Ok(Arc::new(WarpExec::new(
            self.dataset.clone(),
            index.to_vec(),
            q.clone(),
            dim,
            params,
            prefilter_source,
            masks,
        )))
    }

    /// Drop the rows of `zero_queries` from a finished search plan. The schema stays that
    /// of `plan`, so it can be combined with the plans of other queries.
    fn drop_zero_queries(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        zero_queries: &[usize],
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if zero_queries.is_empty() {
            return Ok(plan);
        }
        if zero_queries.len() == self.nearest_query_count {
            return Ok(Arc::new(EmptyExec::new(plan.schema())));
        }
        let zero_queries = zero_queries.iter().map(|i| lit(*i as i32)).collect();
        let keep = col(QUERY_INDEX_COL).in_list(zero_queries, true);
        Ok(Arc::new(LanceFilterExec::try_new(keep, plan)?))
    }

    // Create an Execution plan to do ANN over multivectors
    async fn multivec_ann(
        &self,
        q: &Query,
        index: &[IndexMetadata],
        filter_plan: &VectorFilter<'_>,
        masks: PreFilterMasks,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // we split the query procedure into two steps:
        // 1. collect the candidates by vector searching on each query vector
        // 2. scoring the candidates

        let over_fetch_factor = *DEFAULT_XTR_OVERFETCH;

        let (_, ann_score_scale) = self.indexed_distance_scales(q, index).await?;
        let prefilter_source = self.ann_prefilter_source(filter_plan, index).await?;
        let dim = get_vector_dim(self.dataset.schema(), &q.column)?;

        let num_queries = q.key.len() / dim;
        if q.metric_type == Some(MetricType::Cosine)
            && (0..num_queries).any(|i| has_zero_norm(&q.key.slice(i * dim, dim)))
        {
            return Ok(Arc::new(EmptyExec::new(knn_empty_result_schema(false))));
        }
        let new_queries = (0..num_queries)
            .map(|i| q.key.slice(i * dim, dim))
            .map(|query_vec| {
                let mut new_query = q.clone();
                new_query.key = query_vec;
                // with XTR, we don't need to refine the result with original vectors,
                // but here we really need to over-fetch the candidates to reach good enough recall.
                // TODO: improve the recall with WARP, expose this parameter to the users.
                new_query.refine_factor = Some(over_fetch_factor);
                // distance_range applies to the combined document distance, not per-token searches.
                new_query.lower_bound = None;
                new_query.upper_bound = None;
                new_query
            });
        let mut ann_nodes: Vec<Arc<dyn ExecutionPlan>> = Vec::with_capacity(new_queries.len());
        for query in new_queries {
            // this produces `nprobes * k * over_fetch_factor * num_indices` candidates
            let ann_node = new_knn_exec(
                self.dataset.clone(),
                index,
                &query,
                prefilter_source.clone(),
                masks.clone(),
                None,
                None,
            )?;
            // The scoring reads its inputs closest first. Rescale below the sort: a
            // projection above it may run in parallel and lose that order.
            let ann_node = scale_distance(ann_node, ann_score_scale)?;
            let sort_expr = PhysicalSortExpr {
                expr: expressions::col(DIST_COL, ann_node.schema().as_ref())?,
                options: SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            };
            let sort_expr_row_id = PhysicalSortExpr {
                expr: expressions::col(ROW_ID, ann_node.schema().as_ref())?,
                options: SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            };
            // Not limited here: the index returns one entry per vector of a row, so
            // the scoring below limits each query vector's candidates by row.
            let ann_node = Arc::new(SortExec::new(
                [sort_expr, sort_expr_row_id].into(),
                ann_node,
            ));
            ann_nodes.push(ann_node);
        }

        let ann_node = Arc::new(
            MultivectorScoringExec::try_new(ann_nodes, q.clone())?
                .with_rows_per_input(q.k * over_fetch_factor as usize),
        );

        let sort_expr = PhysicalSortExpr {
            expr: expressions::col(DIST_COL, ann_node.schema().as_ref())?,
            options: SortOptions {
                descending: false,
                nulls_first: false,
            },
        };
        let sort_expr_row_id = PhysicalSortExpr {
            expr: expressions::col(ROW_ID, ann_node.schema().as_ref())?,
            options: SortOptions {
                descending: false,
                nulls_first: false,
            },
        };
        let ann_node = Arc::new(
            SortExec::new([sort_expr, sort_expr_row_id].into(), ann_node)
                .with_fetch(Some(q.k * q.refine_factor.unwrap_or(1) as usize)),
        );

        Ok(ann_node)
    }

    /// Create prefilter source from filter plan
    ///
    /// A prefilter is an input to a vector or fts search.  It tells us which rows are eligible
    /// for the search.  A prefilter is calculated by doing a filtered read of a row identity
    /// column.
    ///
    /// `domain` is the domain the consuming index identifies its rows in. A source that has
    /// to scan projects the matching identity column, so the mask reaches the index without
    /// a translation. Where `_rowid` and `_rowaddr` hold the same values (no stable row ids,
    /// or legacy storage) the scan projects `_rowid` and its mask is tagged `RowId`.
    pub(super) async fn prefilter_source(
        &self,
        filter_plan: &ExprFilterPlan,
        required_frags: RoaringBitmap,
        domain: MaskDomain,
    ) -> Result<PreFilterSource> {
        if filter_plan.is_empty() {
            let has_full_fragment_coverage = self.fragments.as_ref().is_none_or(|fragments| {
                let all_fragments = self.dataset.fragments();
                let selected: HashSet<_> = fragments.iter().map(|fragment| fragment.id).collect();
                selected.len() == all_fragments.len()
                    && all_fragments
                        .iter()
                        .all(|fragment| selected.contains(&fragment.id))
            });
            // A full-snapshot scope cannot reject any live row. Avoid materializing its row IDs,
            // but retain self.fragments for unindexed fallback and leave deletion/overlay masks
            // to DatasetPreFilter. Comparing IDs also prevents duplicate fragments hiding a gap.
            if has_full_fragment_coverage {
                log::trace!("no filter plan or effective fragment restriction, no prefilter");
                return Ok(PreFilterSource::None);
            }
        }

        // Load only fragments covered by the index (and in `.with_fragments()`, if set).
        let target_ids: Vec<u64> = if let Some(target) = &self.fragments {
            let target_bitmap: RoaringBitmap = target.iter().map(|f| f.id as u32).collect();
            (required_frags & target_bitmap)
                .iter()
                .map(u64::from)
                .collect()
        } else {
            required_frags.iter().map(u64::from).collect()
        };
        let loaded = self
            .dataset
            .table_view()
            .load_fragments(&target_ids)
            .await?;

        let is_legacy = self
            .dataset
            .manifest()
            .data_storage_format
            .lance_file_format()
            == lance_file::version::ConcreteFileVersion::V1;
        // The legacy storage scan keeps identifying its rows by `_rowid`. So
        // does a dataset without stable row ids: there the two columns hold the
        // same values, so `_rowaddr` saves nothing, and `_rowid` is the column
        // executors that predate address-domain prefilters can load.
        let scan_row_addrs = !is_legacy && self.dataset.manifest.uses_stable_row_ids();
        let identity_projection = match domain {
            MaskDomain::RowAddress if scan_row_addrs => {
                self.dataset.empty_projection().with_row_addr()
            }
            _ => self.dataset.empty_projection().with_row_id(),
        };
        // Keep the legacy storage planner's existing direct-mask eligibility.
        if is_legacy && filter_plan.is_exact_index_search() && self.fragments.is_none() {
            let index_query = filter_plan.index_query.as_ref().expect_ok()?;
            let covered_frags = self.fragments_covered_by_index_query(index_query).await?;
            let stale_rows = self
                .overlay_stale_index_rows(index_query, loaded.iter().filter_map(Option::as_deref))
                .await?;
            let has_missing = loaded
                .iter()
                .filter_map(Option::as_deref)
                .any(|fragment| !covered_frags.contains(fragment.id as u32));
            if stale_rows.is_empty() && (!has_missing || self.fast_search) {
                let mut exec = ScalarIndexExec::new(
                    self.dataset.clone(),
                    index_query.clone(),
                    self.index_expr_result_format(),
                );
                if let Some(segment_uuids) = self
                    .scalar_index_selection
                    .as_ref()
                    .and_then(|selection| selection.segment_uuids.clone())
                {
                    exec = exec.with_segment_uuids(segment_uuids);
                }
                let scope: RoaringBitmap = loaded
                    .iter()
                    .filter_map(Option::as_deref)
                    .map(|fragment| fragment.id as u32)
                    .collect();
                if !has_missing && !scope.is_empty() {
                    exec = exec.with_fragment_scope(scope);
                }
                return Ok(PreFilterSource::ScalarIndexQuery(Arc::new(exec)));
            }
        }
        if filter_plan.is_exact_index_search() && !is_legacy {
            let index_query = filter_plan.index_query.as_ref().expect_ok()?;
            let covered_frags = self.fragments_covered_by_index_query(index_query).await?;
            let stale_rows = self
                .overlay_stale_index_rows(index_query, loaded.iter().filter_map(Option::as_deref))
                .await?;

            // Stale index values require the existing re-evaluation path. Missing physical
            // counts cannot be recovered from column data on an index-only prefilter path.
            if stale_rows.is_empty()
                && loaded.iter().filter_map(Option::as_deref).all(|fragment| {
                    !covered_frags.contains(fragment.id as u32) || fragment.physical_rows.is_some()
                })
            {
                let mut scope = RoaringBitmap::new();
                let mut missing_frags = Vec::new();
                let mut has_missing_fragments = false;
                for fragment in loaded.into_iter().flatten() {
                    let id = fragment.id as u32;
                    if covered_frags.contains(id) {
                        scope.insert(id);
                    } else {
                        has_missing_fragments = true;
                        if !self.fast_search {
                            missing_frags.push(fragment.into_owned());
                        }
                    }
                }
                let mut coverage = scope.clone();
                let missing = if !self.fast_search && !missing_frags.is_empty() {
                    if filter_plan.full_expr.is_none() {
                        return Err(Error::internal(format!(
                            "exact scalar prefilter {index_query} has no full predicate to evaluate missing fragments"
                        )));
                    }
                    coverage.extend(missing_frags.iter().map(|fragment| fragment.id as u32));
                    let mut refine = filter_plan.clone();
                    refine.make_refine_only();
                    let PlannedFilteredScan { plan, .. } = self
                        .filtered_read(
                            &refine,
                            identity_projection.clone(),
                            false,
                            Some(Arc::new(missing_frags)),
                            None,
                            true,
                            None,
                        )
                        .await?;
                    Some(plan)
                } else {
                    None
                };
                if scope.is_empty() {
                    if let Some(plan) = missing {
                        return Ok(PreFilterSource::FilteredRowIds(plan));
                    }
                    let batch = lance_select::IndexExprResult::exact(
                        lance_select::RowAddrMask::allow_nothing(),
                    )
                    .serialize(&coverage, self.index_expr_result_format())?;
                    let plan = datafusion::datasource::memory::MemorySourceConfig::try_new_exec(
                        &[vec![batch]],
                        self.index_expr_result_format().schema().clone(),
                        None,
                    )?;
                    return Ok(PreFilterSource::ScalarIndexQuery(plan));
                }
                let result_format = self.index_expr_result_format();
                let mut exec =
                    ScalarIndexExec::new(self.dataset.clone(), index_query.clone(), result_format)
                        .with_fragment_scope(scope.clone());
                if let Some(segment_uuids) = self
                    .scalar_index_selection
                    .as_ref()
                    .and_then(|selection| selection.segment_uuids.clone())
                {
                    exec = exec.with_segment_uuids(segment_uuids);
                }
                // The consumer bounds hits to its own index fragments. A separate scope
                // mask is needed only for explicit selections or skipped/missing coverage.
                if self.fragments.is_none() && !has_missing_fragments {
                    return Ok(PreFilterSource::ScalarIndexQuery(Arc::new(exec)));
                }
                let plan = crate::io::exec::PrefilterUnionExec::new(
                    self.dataset.clone(),
                    Arc::new(exec),
                    missing,
                    scope,
                    coverage,
                    result_format,
                );
                return Ok(PreFilterSource::ScalarIndexQuery(Arc::new(plan)));
            }
        }

        // If one of our criteria is not met, we need to do a filtered read of just the identity column
        let fragments: Vec<Fragment> = loaded.into_iter().flatten().map(Cow::into_owned).collect();
        log::trace!(
            "prefilter is a filtered read of {} fragments",
            fragments.len()
        );
        let PlannedFilteredScan { plan, .. } = self
            .filtered_read(
                filter_plan,
                identity_projection,
                false,
                Some(Arc::new(fragments)),
                None,
                /*is_prefilter= */ true,
                None,
            )
            .await?;
        Ok(PreFilterSource::FilteredRowIds(plan))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use datafusion::logical_expr::{col, lit};
    use futures::TryStreamExt;
    use lance_file::version::LanceFileVersion;
    use rstest::rstest;

    use crate::dataset::scanner::test_dataset::TestVectorDataset;

    #[rstest]
    #[case::covered(vec![Some(vec![0])], true)]
    #[case::partial(vec![Some(vec![0, 1])], false)]
    #[case::removed_fragment(vec![Some(vec![0, 100])], true)]
    #[case::unknown(vec![None], false)]
    #[case::mixed_unknown(vec![Some(vec![0]), None], false)]
    #[case::multiple_segments(vec![Some(vec![0]), Some(vec![1])], false)]
    #[tokio::test]
    async fn test_segment_prefilter_coverage(
        #[case] coverage: Vec<Option<Vec<u32>>>,
        #[case] no_prefilter: bool,
    ) {
        let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
            .await
            .unwrap();
        test_ds.make_vector_index().await.unwrap();
        let metadata = test_ds.dataset.load_indices().await.unwrap();
        let indices: Vec<_> = coverage
            .into_iter()
            .map(|fragments| {
                let mut index = metadata[0].clone();
                index.fragment_bitmap = fragments.map(|ids| ids.into_iter().collect());
                index
            })
            .collect();
        let mut scanner = test_ds.dataset.scan();
        scanner.with_fragments(vec![test_ds.dataset.manifest.fragments[0].clone()]);
        let source = scanner
            .ann_prefilter_source(
                &super::VectorFilter::scalar(&ExprFilterPlan::default(), MaskDomain::RowId),
                &indices,
            )
            .await
            .unwrap();
        assert_eq!(matches!(source, PreFilterSource::None), no_prefilter);
    }

    #[rstest]
    #[case::all(vec![0, 1], false, true)]
    #[case::reordered(vec![1, 0], false, true)]
    #[case::duplicates(vec![0, 0], false, false)]
    #[case::subset(vec![0], false, false)]
    #[case::empty(vec![], false, false)]
    #[case::filtered(vec![0, 1], true, false)]
    #[tokio::test]
    async fn test_full_snapshot_prefilter(
        #[case] selected: Vec<usize>,
        #[case] has_filter: bool,
        #[case] no_prefilter: bool,
    ) {
        let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
            .await
            .unwrap();
        let fragments = &test_ds.dataset.manifest.fragments;
        assert_eq!(fragments.len(), 2);
        let mut scanner = test_ds.dataset.scan();
        scanner.with_fragments(selected.iter().map(|i| fragments[*i].clone()).collect());
        let filter = if has_filter {
            ExprFilterPlan::new_refine_only(col("i").gt(lit(100)))
        } else {
            ExprFilterPlan::default()
        };
        let source = scanner
            .prefilter_source(
                &filter,
                fragments.iter().map(|f| f.id as u32).collect(),
                MaskDomain::RowId,
            )
            .await
            .unwrap();
        assert_eq!(matches!(source, PreFilterSource::None), no_prefilter);
        // Planning must preserve the explicit scope used by unindexed-fragment fallback.
        assert_eq!(scanner.fragments.as_ref().unwrap().len(), selected.len());
    }

    #[tokio::test]
    async fn test_prefilter_source_detached_view() {
        let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
            .await
            .unwrap();
        let mut base = test_ds.dataset.clone();
        base.create_index(
            &["i"],
            lance_index::IndexType::BTree,
            None,
            &lance_index::scalar::ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
        test_ds.dataset = base;
        let frags = test_ds.dataset.fragments().clone();
        assert_eq!(frags.len(), 2);

        // Detached view restricting the manifest to fragment 0: prefilter planning
        // must resolve through TableView without consulting a stale bitmap.
        let mut restricted = (*test_ds.dataset.manifest).clone();
        restricted.fragments = Arc::new(vec![frags[0].clone()]);
        let restricted_ds = test_ds.dataset.with_manifest_view(Arc::new(restricted));
        let mut scanner = restricted_ds.scan();
        scanner.filter("i >= 0").unwrap();
        let filter = scanner.create_filter_plan(true, None, None).await.unwrap();
        let source = scanner
            .prefilter_source(
                &filter.expr_filter_plan,
                [0, 1].into_iter().collect(),
                MaskDomain::RowAddress,
            )
            .await
            .unwrap();
        let PreFilterSource::ScalarIndexQuery(plan) = source else {
            panic!("expected ScalarIndexQuery on exact scalar prefilter");
        };
        assert_eq!(
            plan.execute(0, Arc::new(datafusion::execution::TaskContext::default()))
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn vector_search_with_old_fragments_excludes_appended_fragment_after_manifest_replacement()
     {
        use arrow_array::{
            ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch,
            RecordBatchIterator,
        };
        use lance_arrow::FixedSizeListArrayExt;
        use lance_index::vector::ivf::IvfBuildParams;
        use lance_linalg::distance::MetricType;

        use crate::Dataset;
        use crate::dataset::{WriteMode, WriteParams};
        use crate::index::vector::VectorIndexParams;

        let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
            .await
            .unwrap();
        let mut old_ds = test_ds.dataset.clone();
        let old_frags = old_ds.fragments().as_ref().clone();
        assert_eq!(old_frags.len(), 2);

        // Append a new fragment whose vectors are an exact match for the query
        // vector (all -10_000.0, far from existing positive vectors) and whose `i`
        // IDs are >= 10_000 so any leaked row is immediately distinguishable.
        let dim = 32usize;
        let appended_rows = 20usize;
        let query_values = vec![-10_000.0_f32; dim];
        let vec_values = Float32Array::from(vec![-10_000.0_f32; appended_rows * dim]);
        let vec_col: ArrayRef =
            Arc::new(FixedSizeListArray::try_new_from_values(vec_values, dim as i32).unwrap());
        let i_col: ArrayRef = Arc::new(Int32Array::from_iter_values(
            10_000..(10_000 + appended_rows as i32),
        ));
        let s_col: ArrayRef = Arc::new(arrow_array::StringArray::from_iter_values(
            (0..appended_rows).map(|n| format!("appended-{n}")),
        ));
        let batch =
            RecordBatch::try_new(test_ds.schema.clone(), vec![i_col, s_col, vec_col]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let mut new_ds = Dataset::write(
            reader,
            old_ds.uri(),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(new_ds.fragments().len(), 3);

        let params =
            VectorIndexParams::with_ivf_flat_params(MetricType::L2, IvfBuildParams::new(2));
        new_ds
            .create_index(
                &["vec"],
                lance_index::IndexType::Vector,
                None,
                &params,
                true,
            )
            .await
            .unwrap();

        // Replacing the pub manifest field directly leaves old_ds.table_state.fragment_bitmap stale.
        old_ds.manifest = new_ds.manifest.clone();

        let query = Float32Array::from(query_values);
        let mut scanner = old_ds.scan();
        scanner
            .with_fragments(old_frags.clone())
            .project(&["i"])
            .unwrap()
            .nearest("vec", &query, 10)
            .unwrap();
        let result = scanner.try_into_batch().await.unwrap();
        let returned_ids = result
            .column_by_name("i")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(returned_ids.len(), 10);
        for idx in 0..returned_ids.len() {
            assert!(
                returned_ids.value(idx) < 10_000,
                "row {} from appended fragment leaked despite with_fragments(old_frags)",
                returned_ids.value(idx)
            );
        }

        // Also check prefilter_source directly: with_fragments(old_frags) is a strict
        // subset of old_ds.manifest.fragments, so it must not return PreFilterSource::None.
        let mut prefilter_scanner = old_ds.scan();
        prefilter_scanner.with_fragments(old_frags);
        let source = prefilter_scanner
            .prefilter_source(
                &ExprFilterPlan::default(),
                [0, 1, 2].into_iter().collect(),
                MaskDomain::RowId,
            )
            .await
            .unwrap();
        assert!(
            !matches!(source, PreFilterSource::None),
            "prefilter_source must not treat stale fragment_bitmap as full coverage"
        );
    }
}
