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

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Float32Array, RecordBatch, UInt64Array, cast::AsArray};
use arrow_schema::{DataType, Field, Schema as ArrowSchema, SortOptions};
use async_recursion::async_recursion;
use datafusion::common::DFSchema;
use datafusion::logical_expr::{Expr, Operator, col, lit};
use datafusion::physical_expr::PhysicalSortExpr;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::repartition::RepartitionExec;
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
use futures::{StreamExt, TryStreamExt};
use lance_core::ROW_ID;
use lance_core::datatypes::OnMissing;
use lance_core::error::LanceOptionExt;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::pb::{VectorIndexDetails, vector_index_details::Compression};
use lance_index::prefilter::NoFilter;
use lance_index::scalar::expression::ScalarIndexExpr;
use lance_index::scalar::inverted::DOC_INDEX_COL;
use lance_index::vector::warp::DEFAULT_WARP_NPROBE;
use lance_index::vector::{DIST_COL, Query};
use lance_linalg::distance::MetricType;
use lance_select::RowAddrMask;
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;

use crate::index::DatasetIndexExt;
use crate::index::append::is_definition_only_segment;
use crate::index::loading::{DatasetIndexInternalExt, DirectVectorSearchSegment};
use crate::index::scalar_logical::scalar_index_fragment_bitmap;
use crate::index::vector::utils::{
    default_distance_type_for, get_vector_dim, get_vector_type, infer_vector_dim,
    validate_distance_type_for,
};
use crate::index::visibility::IndexVisibility;
use crate::io::exec::knn::warp::{WarpExec, WarpParams, warp_supports_segments};
use crate::io::exec::knn::{
    BatchRefineExec, KnnBatchParams, MultivectorScoringExec, QUERY_INDEX_COL,
    apply_auto_probe_policy, check_segment_contract, find_partitions_on_cpu,
    knn_empty_result_schema, new_knn_batch_exec, new_knn_exec, new_knn_exec_with_refinement_cache,
    normalize_query_for_index, segment_ownership_mask,
};
use crate::io::exec::scalar_index::ScalarIndexExec;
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

/// The multiple of the exact distance a vector index ranks by. Lance indexes
/// cosine on SQ, PQ, and RQ as L2 over normalized vectors, twice `1 - cos`;
/// FLAT ranks it, and every other metric, on its own scale.
fn index_distance_scale(metric: MetricType, segments: &[IndexMetadata]) -> f32 {
    let quantized_as_l2 = segments.iter().any(|segment| {
        segment.index_details.as_ref().is_some_and(|details| {
            let index_type = crate::index::vector::details::derive_vector_index_type(details);
            index_type.ends_with("PQ") || index_type.ends_with("SQ") || index_type.ends_with("RQ")
        })
    });
    if metric == MetricType::Cosine && quantized_as_l2 {
        2.0
    } else {
        1.0
    }
}

#[derive(Clone)]
pub(super) struct VectorRefinement {
    pub(super) column: String,
    pub(super) key: ArrayRef,
    pub(super) metric: MetricType,
}

struct DirectOwnershipPreFilter {
    mask: Arc<RowAddrMask>,
}

#[async_trait::async_trait]
impl lance_index::prefilter::PreFilter for DirectOwnershipPreFilter {
    async fn wait_for_ready(&self) -> Result<()> {
        Ok(())
    }

    fn is_empty(&self) -> bool {
        false
    }

    fn selects_nothing(&self) -> bool {
        crate::index::prefilter::mask_selects_nothing(&self.mask)
    }

    fn deletions_only(&self) -> bool {
        true
    }

    fn is_mask_equivalent(&self) -> bool {
        true
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        self.mask.clone()
    }

    fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        self.mask.selected_indices(row_ids)
    }

    fn filter_row_offsets_into(&self, row_ids: &[u64], out: &mut Vec<u32>) {
        self.mask.selected_offsets_into(row_ids.iter(), out);
    }
}

async fn search_direct_segment_initial(
    index: Arc<dyn lance_index::vector::VectorIndex>,
    mut q: Query,
    segment_prefilter: Arc<dyn lance_index::prefilter::PreFilter>,
    base_prefilter: Arc<dyn lance_index::prefilter::PreFilter>,
    metrics: Arc<dyn lance_index::metrics::MetricsCollector>,
) -> Result<(Vec<RecordBatch>, bool)> {
    q = normalize_query_for_index(index.as_ref(), q)?;
    let (partitions, q_c_dists) = find_partitions_on_cpu(index.clone(), q.clone()).await?;
    if q.maximum_nprobes != Some(q.minimum_nprobes) {
        apply_auto_probe_policy(
            &mut q,
            index.as_ref(),
            base_prefilter.as_ref(),
            q_c_dists.values(),
        )
        .await?;
    } else {
        q.validate_search_effort()?;
    }

    let initial_probes = q.minimum_nprobes.min(partitions.len());
    let max_probes = q
        .maximum_nprobes
        .map_or(partitions.len(), |max| max.min(partitions.len()));
    let partitions = Arc::new(partitions);
    let q_c_dists = Arc::new(q_c_dists);
    let stream = index
        .search_partitions(
            q,
            partitions,
            q_c_dists,
            0,
            initial_probes,
            segment_prefilter,
            None,
            metrics,
        )
        .await?;
    let batches: Vec<RecordBatch> = stream.try_collect().await?;
    Ok((batches, initial_probes < max_probes))
}

async fn search_single_direct_segment(
    index: Arc<dyn lance_index::vector::VectorIndex>,
    mut q: Query,
    segment_prefilter: Arc<dyn lance_index::prefilter::PreFilter>,
    base_prefilter: Arc<dyn lance_index::prefilter::PreFilter>,
    metrics: Arc<dyn lance_index::metrics::MetricsCollector>,
) -> Result<Vec<RecordBatch>> {
    q = normalize_query_for_index(index.as_ref(), q)?;
    let (partitions, q_c_dists) = find_partitions_on_cpu(index.clone(), q.clone()).await?;
    if q.maximum_nprobes != Some(q.minimum_nprobes) {
        apply_auto_probe_policy(
            &mut q,
            index.as_ref(),
            base_prefilter.as_ref(),
            q_c_dists.values(),
        )
        .await?;
    } else {
        q.validate_search_effort()?;
    }

    let initial_probes = q.minimum_nprobes.min(partitions.len());
    let max_probes = q
        .maximum_nprobes
        .map_or(partitions.len(), |max| max.min(partitions.len()));
    let partitions = Arc::new(partitions);
    let q_c_dists = Arc::new(q_c_dists);
    let stream = index
        .clone()
        .search_partitions(
            q.clone(),
            partitions.clone(),
            q_c_dists.clone(),
            0,
            initial_probes,
            segment_prefilter.clone(),
            None,
            metrics.clone(),
        )
        .await?;
    let mut batches: Vec<RecordBatch> = stream.try_collect().await?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows < q.k && initial_probes < max_probes {
        struct DirectLateStopControl {
            found: std::sync::atomic::AtomicUsize,
            target: usize,
        }
        impl lance_index::vector::PartitionSearchControl for DirectLateStopControl {
            fn should_stop(&self) -> bool {
                self.found.load(std::sync::atomic::Ordering::Relaxed) >= self.target
            }
            fn record_batch(&self, batch: &RecordBatch) {
                self.found
                    .fetch_add(batch.num_rows(), std::sync::atomic::Ordering::Relaxed);
            }
        }
        let control = Arc::new(DirectLateStopControl {
            found: std::sync::atomic::AtomicUsize::new(total_rows),
            target: q.k,
        });
        let extra_stream = index
            .search_partitions(
                q,
                partitions,
                q_c_dists,
                initial_probes,
                max_probes,
                segment_prefilter,
                Some(control),
                metrics,
            )
            .await?;
        let extra_batches: Vec<RecordBatch> = extra_stream.try_collect().await?;
        batches.extend(extra_batches);
    }
    Ok(batches)
}

impl Scanner {
    /// Direct fast path for simple single-query indexed ANN searches that only
    /// project `_rowid` and/or `_distance`, bypassing DataFusion physical
    /// planning, optimizer passes, `TaskContext` setup, `SortExec`, and
    /// `ANNIvfPartitionExec` -> `ANNIvfSubIndexExec` Arrow list round-trips.
    /// Supports both full-table (single- or multi-segment) indices and explicit
    /// distributed segment subsets via [`Self::with_index_segments`].
    pub(super) async fn try_direct_vector_search(
        &self,
        output_limit: Option<usize>,
    ) -> Result<Option<RecordBatch>> {
        let Some(raw_q) = self.nearest.as_ref() else {
            return Ok(None);
        };
        let has_retired_fragments = self.dataset.manifest.max_fragment_id.is_none_or(|max_id| {
            u64::from(max_id) + 1 != self.dataset.manifest.fragments.len() as u64
        });
        if self.is_batch_nearest
            || !raw_q.use_index
            || raw_q.refine_factor.is_some()
            || raw_q.k == 0
            || self.nearest_refine.is_some()
            || self.quantized_refine_factor.is_some()
            || !self.filter.is_none()
            || self.external_row_mask.is_some()
            || self.physical_row_addr_prefilter.is_some()
            || self.full_text_query.is_some()
            || self.minhash_query.is_some()
            || self.limit.is_some()
            || self.offset.is_some()
            || self.ordering.is_some()
            || self.fragments.is_some()
            || ((self.index_segments.is_some() || has_retired_fragments)
                && raw_q.maximum_nprobes != Some(raw_q.minimum_nprobes))
            || self.include_deleted_rows
            || self.fragment_id_column.is_some()
            || self.scan_stats_callback.is_some()
            || self.aggregate.is_some()
            || self.strict_batch_size
            || self.projection_plan.must_add_row_offset
            || self.projection_plan.physical_projection.has_data_fields()
            || self.projection_plan.physical_projection.with_row_addr
            || self
                .projection_plan
                .physical_projection
                .with_row_last_updated_at_version
            || self
                .projection_plan
                .physical_projection
                .with_row_created_at_version
        {
            return Ok(None);
        }

        // Only handle simple direct column references to `_rowid` and `_distance`.
        let mut output_cols: Vec<(&str, &str)> =
            Vec::with_capacity(self.projection_plan.requested_output_expr.len() + 1);
        let mut has_distance = false;
        for out_col in &self.projection_plan.requested_output_expr {
            let Expr::Column(col) = &out_col.expr else {
                return Ok(None);
            };
            if col.relation.is_some() {
                return Ok(None);
            }
            let src = col.name.as_str();
            if src != ROW_ID && src != DIST_COL {
                return Ok(None);
            }
            if out_col.name == DIST_COL {
                has_distance = true;
            }
            output_cols.push((src, out_col.name.as_str()));
        }
        if self.autoproject_scoring_columns && !has_distance {
            if self.explicit_projection {
                log::warn!(
                    "Deprecation warning, this behavior will change in the future. This search specified output columns but did not include `_distance`.  Currently the `_distance` column will be included.  In the future it will not.  Call `disable_scoring_autoprojection` to adopt the future behavior and avoid this warning"
                );
            }
            output_cols.push((DIST_COL, DIST_COL));
        }
        // Match `Scanner::output_expr` (`plan.rs`): `legacy_with_row_id` rotates
        // `_rowid` to the final output position.
        if self.legacy_with_row_id
            && let Some(row_id_pos) = output_cols.iter().position(|&(_, dst)| dst == ROW_ID)
            && row_id_pos != output_cols.len() - 1
        {
            let row_id_col = output_cols.remove(row_id_pos);
            output_cols.push(row_id_col);
        }

        let canonical_segments: Option<Vec<uuid::Uuid>> =
            self.index_segments.as_ref().map(|segs| {
                let mut v = segs.clone();
                v.sort_unstable();
                v.dedup();
                v
            });

        let (segments, index_metric, element_type) = if let Some(cached) =
            self.dataset.get_cached_direct_vector_target(
                &raw_q.column,
                raw_q.metric_type,
                canonical_segments.as_deref(),
            ) {
            (cached.segments, cached.index_metric, cached.element_type)
        } else {
            // Deletions require the deletion prefilter; fall back to full plan.
            if self
                .dataset
                .manifest
                .fragments
                .iter()
                .any(|f| f.deletion_file.is_some())
            {
                return Ok(None);
            }

            let (vector_type, element_type) =
                get_vector_type(self.dataset.schema(), &raw_q.column)?;
            if !matches!(vector_type, DataType::FixedSizeList(_, _)) {
                return Ok(None);
            }

            let column_id = self.dataset.schema().field_id(raw_q.column.as_str())?;
            let indices = self.dataset.load_indices().await?;

            let (selected_segments, index_metric): (Vec<IndexMetadata>, MetricType) = if let Some(
                requested_segments,
            ) =
                self.index_segments.as_ref()
            {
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
                        raw_q.column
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

                let selected = self.retain_relevant_index_segments(requested_index_segments);
                if selected.is_empty()
                    || selected
                        .iter()
                        .any(|seg| is_definition_only_segment(seg) || seg.fragment_bitmap.is_none())
                {
                    return Ok(None);
                }
                let Some(index_metric) =
                    crate::index::vector::details::metric_type_from_index_metadata(&selected[0])
                else {
                    return Ok(None);
                };
                if let Some(user_metric) = raw_q.metric_type
                    && user_metric != index_metric
                {
                    return Err(Error::invalid_input(format!(
                        "with_index_segments requested metric {:?} but the selected index segments use {:?}",
                        user_metric, index_metric
                    )));
                }
                (selected, index_metric)
            } else {
                let mut selected: Option<(&IndexMetadata, MetricType)> = None;
                for index in indices.iter().filter(|i| {
                    i.fields.first() == Some(&column_id)
                        && crate::index::segment::index_type_is_known(i)
                }) {
                    let Some(index_metric) =
                        crate::index::vector::details::metric_type_from_index_metadata(index)
                    else {
                        return Ok(None);
                    };
                    match raw_q.metric_type {
                        None => {
                            selected = Some((index, index_metric));
                            break;
                        }
                        Some(user_metric) if user_metric == index_metric => {
                            selected = Some((index, index_metric));
                            break;
                        }
                        Some(_) => continue,
                    }
                }
                let Some((chosen, index_metric)) = selected else {
                    return Ok(None);
                };

                let chosen_name = chosen.name.as_str();
                let matching: Vec<IndexMetadata> = indices
                    .iter()
                    .filter(|idx| idx.name == chosen_name)
                    .cloned()
                    .collect();
                let selected = self.retain_relevant_index_segments(matching);
                if selected.is_empty()
                    || selected
                        .iter()
                        .any(|seg| is_definition_only_segment(seg) || seg.fragment_bitmap.is_none())
                {
                    return Ok(None);
                }
                let all_frags = self.dataset.table_state.fragment_bitmap.as_ref();
                if all_frags.is_empty() {
                    return Ok(None);
                }
                // Require the selected segments' combined coverage to match the full
                // dataset fragment bitmap so there are zero unindexed fallback fragments.
                let indexed_frags = self.get_indexed_frags(&selected);
                if indexed_frags != *all_frags {
                    return Ok(None);
                }
                (selected, index_metric)
            };

            let stale_rows = self.overlay_stale_vector_rows(&selected_segments)?;
            if !stale_rows.is_empty() {
                return Ok(None);
            }

            let opened_indices = if selected_segments.len() == 1 {
                vec![
                    self.dataset
                        .open_vector_index_from_metadata_for_query(
                            &raw_q.column,
                            &selected_segments[0],
                            &NoOpMetricsCollector,
                        )
                        .await?,
                ]
            } else {
                let open_concurrency =
                    lance_core::utils::tokio::get_num_compute_intensive_cpus().max(1);
                let ds = self.dataset.clone();
                let col = raw_q.column.clone();
                futures::stream::iter(selected_segments.iter().cloned())
                    .map(move |seg| {
                        let ds = ds.clone();
                        let col = col.clone();
                        async move {
                            ds.open_vector_index_from_metadata_for_query(
                                &col,
                                &seg,
                                &NoOpMetricsCollector,
                            )
                            .await
                        }
                    })
                    .buffered(open_concurrency)
                    .try_collect::<Vec<_>>()
                    .await?
            };

            let mut contract = None;
            let mut resolved_segments = Vec::with_capacity(selected_segments.len());
            for (seg_meta, index) in selected_segments.iter().zip(opened_indices) {
                check_segment_contract(
                    &mut contract,
                    seg_meta.uuid,
                    crate::index::vector::ivf::VectorQueryContract::of_index(index.as_ref()),
                )?;
                if !index.supports_prepared_partition_search()
                    || index.auto_query_parallelism(2) != 1
                {
                    return Ok(None);
                }
                let ownership_mask = segment_ownership_mask(&self.dataset, seg_meta).await?;
                resolved_segments.push(DirectVectorSearchSegment {
                    index,
                    ownership_mask,
                });
            }

            let cache_pairs: Vec<(&IndexMetadata, DirectVectorSearchSegment)> = selected_segments
                .iter()
                .zip(resolved_segments.iter())
                .map(|(meta, seg)| {
                    (
                        meta,
                        DirectVectorSearchSegment {
                            index: seg.index.clone(),
                            ownership_mask: seg.ownership_mask.clone(),
                        },
                    )
                })
                .collect();
            self.dataset.cache_direct_vector_target(
                &raw_q.column,
                raw_q.metric_type,
                canonical_segments,
                &cache_pairs,
                index_metric,
                element_type.clone(),
            );
            (resolved_segments, index_metric, element_type)
        };

        let mut q = raw_q.clone();
        q.metric_type = Some(index_metric);
        validate_distance_type_for(index_metric, &element_type)?;

        if output_limit == Some(0) {
            let fields: Vec<Field> = output_cols
                .iter()
                .map(|&(src, dst)| {
                    if src == ROW_ID {
                        Field::new(dst, DataType::UInt64, true)
                    } else {
                        Field::new(dst, DataType::Float32, true)
                    }
                })
                .collect();
            return Ok(Some(RecordBatch::new_empty(Arc::new(ArrowSchema::new(
                fields,
            )))));
        }

        static STATIC_NO_FILTER: std::sync::LazyLock<Arc<dyn lance_index::prefilter::PreFilter>> =
            std::sync::LazyLock::new(|| Arc::new(NoFilter));
        static STATIC_NO_OP_METRICS: std::sync::LazyLock<
            Arc<dyn lance_index::metrics::MetricsCollector>,
        > = std::sync::LazyLock::new(|| Arc::new(NoOpMetricsCollector));
        let base_prefilter = STATIC_NO_FILTER.clone();
        let metrics = STATIC_NO_OP_METRICS.clone();

        let batches: Vec<RecordBatch> = if segments.len() == 1 {
            let seg = &segments[0];
            let seg_prefilter: Arc<dyn lance_index::prefilter::PreFilter> =
                match &seg.ownership_mask {
                    Some(mask) => Arc::new(DirectOwnershipPreFilter { mask: mask.clone() }),
                    None => base_prefilter.clone(),
                };
            search_single_direct_segment(
                seg.index.clone(),
                q.clone(),
                seg_prefilter,
                base_prefilter,
                metrics,
            )
            .await?
        } else {
            // Run initial probes across all segments first and check the shared
            // `q.k` budget before deciding whether late search is needed,
            // matching `ANNIvfSubIndexExec` (`knn.rs`).
            let per_segment = futures::future::try_join_all(segments.iter().map(|seg| {
                let seg_prefilter: Arc<dyn lance_index::prefilter::PreFilter> =
                    match &seg.ownership_mask {
                        Some(mask) => Arc::new(DirectOwnershipPreFilter { mask: mask.clone() }),
                        None => base_prefilter.clone(),
                    };
                search_direct_segment_initial(
                    seg.index.clone(),
                    q.clone(),
                    seg_prefilter,
                    base_prefilter.clone(),
                    metrics.clone(),
                )
            }))
            .await?;
            let total_initial_rows: usize = per_segment
                .iter()
                .flat_map(|(bs, _)| bs.iter())
                .map(RecordBatch::num_rows)
                .sum();
            let any_can_continue = per_segment.iter().any(|(_, can_cont)| *can_cont);
            if total_initial_rows < q.k && any_can_continue {
                return Ok(None);
            }
            let total_batches: usize = per_segment.iter().map(|(bs, _)| bs.len()).sum();
            let mut merged = Vec::with_capacity(total_batches);
            for (mut b, _) in per_segment {
                merged.append(&mut b);
            }
            merged
        };
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();

        let cap = output_limit.map_or(q.k, |lim| q.k.min(lim));
        // Zero-copy fast path when the index already emitted one sorted batch
        // (always true for `search_rabit_direct` via `global_heap_to_batch`).
        let (dist_arr, row_id_arr): (ArrayRef, ArrayRef) = if batches.len() == 1
            && let Some(dist_col) = batches[0].column_by_name(DIST_COL)
            && let Some(row_id_col) = batches[0].column_by_name(ROW_ID)
            && {
                let d = dist_col
                    .as_primitive::<arrow_array::types::Float32Type>()
                    .values();
                let r = row_id_col
                    .as_primitive::<arrow_array::types::UInt64Type>()
                    .values();
                d.windows(2).zip(r.windows(2)).all(|(dw, rw)| {
                    dw[0]
                        .total_cmp(&dw[1])
                        .then_with(|| rw[0].cmp(&rw[1]))
                        .is_le()
                })
            } {
            let take_len = batches[0].num_rows().min(cap);
            if take_len == batches[0].num_rows() {
                (dist_col.clone(), row_id_col.clone())
            } else {
                (dist_col.slice(0, take_len), row_id_col.slice(0, take_len))
            }
        } else {
            // Collect and sort top-k rows by (_distance ASC NULLS LAST, _rowid ASC NULLS LAST),
            // matching the SortExec in `Scanner::ann`.
            let mut pairs: Vec<(f32, u64)> = Vec::with_capacity(total_rows);
            for batch in &batches {
                if batch.num_rows() == 0 {
                    continue;
                }
                let dists = batch
                    .column_by_name(DIST_COL)
                    .ok_or_else(|| Error::internal("vector search batch missing _distance column"))?
                    .as_primitive::<arrow_array::types::Float32Type>()
                    .values();
                let row_ids = batch
                    .column_by_name(ROW_ID)
                    .ok_or_else(|| Error::internal("vector search batch missing _rowid column"))?
                    .as_primitive::<arrow_array::types::UInt64Type>()
                    .values();
                pairs.extend(dists.iter().copied().zip(row_ids.iter().copied()));
            }
            pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            pairs.truncate(cap);

            let mut dists_vec = Vec::with_capacity(pairs.len());
            let mut row_ids_vec = Vec::with_capacity(pairs.len());
            for (d, id) in pairs {
                dists_vec.push(d);
                row_ids_vec.push(id);
            }
            (
                Arc::new(Float32Array::from(dists_vec)),
                Arc::new(UInt64Array::from(row_ids_vec)),
            )
        };

        static ROWID_DIST_SCHEMA: std::sync::LazyLock<Arc<ArrowSchema>> =
            std::sync::LazyLock::new(|| {
                Arc::new(ArrowSchema::new(vec![
                    Field::new(ROW_ID, DataType::UInt64, true),
                    Field::new(DIST_COL, DataType::Float32, true),
                ]))
            });
        static DIST_ROWID_SCHEMA: std::sync::LazyLock<Arc<ArrowSchema>> =
            std::sync::LazyLock::new(|| {
                Arc::new(ArrowSchema::new(vec![
                    Field::new(DIST_COL, DataType::Float32, true),
                    Field::new(ROW_ID, DataType::UInt64, true),
                ]))
            });

        let batch = match output_cols.as_slice() {
            [] => RecordBatch::try_new_with_options(
                Arc::new(ArrowSchema::empty()),
                vec![],
                &arrow_array::RecordBatchOptions::new().with_row_count(Some(row_id_arr.len())),
            )?,
            [(ROW_ID, ROW_ID), (DIST_COL, DIST_COL)] => {
                RecordBatch::try_new(ROWID_DIST_SCHEMA.clone(), vec![row_id_arr, dist_arr])?
            }
            [(DIST_COL, DIST_COL), (ROW_ID, ROW_ID)] => {
                RecordBatch::try_new(DIST_ROWID_SCHEMA.clone(), vec![dist_arr, row_id_arr])?
            }
            _ => {
                let mut fields = Vec::with_capacity(output_cols.len());
                let mut columns = Vec::with_capacity(output_cols.len());
                for &(src, dst) in &output_cols {
                    if src == ROW_ID {
                        fields.push(Field::new(dst, DataType::UInt64, true));
                        columns.push(row_id_arr.clone());
                    } else {
                        fields.push(Field::new(dst, DataType::Float32, true));
                        columns.push(dist_arr.clone());
                    }
                }
                RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns)?
            }
        };
        Ok(Some(batch))
    }

    pub(super) async fn vector_search_source(
        &self,
        filter_plan: &mut FilterPlan,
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
                        .fts(&filter_plan.expr_filter_plan, fts_query, fts_query.params())
                        .await?;
                    if fts_plan.schema().field_with_name(DOC_INDEX_COL).is_ok() {
                        fts_plan = self.deduplicate_fts_filter_rows(fts_plan)?;
                    }
                    let projection = self
                        .dataset
                        .empty_projection()
                        .union_column(&query.column, OnMissing::Error)?;
                    let plan = self.take(fts_plan, projection)?;

                    self.flat_knn(plan, query).await?
                }
                None => {
                    self.vector_search(&filter_plan.expr_filter_plan, query)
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
            self.vector_search(&ExprFilterPlan::default(), query).await
        }
    }

    // ANN/KNN search execution node with optional prefilter
    #[async_recursion]
    pub(super) async fn vector_search(
        &self,
        filter_plan: &ExprFilterPlan,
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
        let indices = if use_index {
            self.dataset.load_indices().await?
        } else {
            Arc::new(vec![])
        };
        // The metric of the index chosen for this query. When that index ends up unused
        // because no searched fragment is in its coverage, or the fragment-reuse check drops
        // it, the flat branch below still ranks by it if the query names no metric, so
        // `_distance` keeps one scale whichever fragments are searched.
        let mut chosen_index_metric = None;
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
                let selected_index_segments =
                    self.retain_relevant_index_segments(requested_index_segments);
                if selected_index_segments.is_empty() {
                    None
                } else {
                    let index_metric = if is_definition_only_segment(&selected_index_segments[0]) {
                        // A definition-only index has no files to open.
                        crate::index::vector::details::metric_type_from_index_metadata(
                            &selected_index_segments[0],
                        ).ok_or_else(|| Error::not_supported(format!(
                            "vector search requires current vector index details for definition-only segment {}",
                            selected_index_segments[0].uuid
                        )))?
                    } else {
                        let idx = self
                            .dataset
                            .open_vector_index(
                                q.column.as_str(),
                                &selected_index_segments[0].uuid,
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
                });

                // A column may carry several vector indices with different metrics. The
                // query's metric has to take part in *selecting* one, not merely veto the
                // first candidate: picking the first keyed index and then rejecting it on
                // a metric mismatch brute-forced the whole column even when another index
                // on it had exactly the requested metric (issue #9873).
                let mut selected: Option<(&IndexMetadata, MetricType)> = None;
                let mut saw_candidate = false;
                for index in candidates {
                    saw_candidate = true;
                    // Resolve the metric from index metadata first (fast path for newer
                    // indices); open the index only for legacy candidates without details.
                    let index_metric = if let Some(metric) =
                        crate::index::vector::details::metric_type_from_index_metadata(index)
                    {
                        metric
                    } else {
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
                        let index_segments = self.retain_relevant_index_segments(
                            self.dataset.load_indices_by_name(&index.name).await?,
                        );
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
                let candidate_count = q.k
                    .checked_mul(q.refine_factor.unwrap_or(1) as usize)
                    .and_then(|count| count.checked_mul(factor as usize))
                    .ok_or_else(|| Error::invalid_input(format!(
                        "quantized refinement candidate count overflows: k={}, quantized_refine_factor={factor}, exact_refine_factor={}",
                        q.k, q.refine_factor.unwrap_or(1)
                    )))?;
                if matches!(&vector_type, DataType::List(_)) {
                    return Err(Error::not_supported(
                        "quantized refinement is not supported for multivector columns",
                    ));
                }
                for segment in &index_segments {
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
            if self.is_batch_nearest {
                return self
                    .batch_indexed_vector_search(
                        filter_plan,
                        &q,
                        &index_name,
                        &index_segments,
                        index_metric,
                    )
                    .await;
            }

            log::trace!("index found for vector search");
            // Mask data overlay files: compute which row addresses within each segment have
            // been updated by a newer overlay so their ANN entries may be stale.
            // These stale rows are blocked from ANN results via the prefilter and re-scored
            // on the targeted flat path below — only the specific stale rows, not the whole
            // fragment, so sparse overlays incur near-zero overhead.
            let stale_rows = self.overlay_stale_vector_rows(&index_segments)?;
            // Build a prefilter block mask for stale rows (empty = no-op fast path).
            let overlay_block = stale_rows.block_mask().await?;
            let fallback_fragments = if self.fast_search {
                Vec::new()
            } else {
                self.fragments_missing_from_index_segments(&index_name, &index_segments)
                    .await?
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
                    // An exact re-score applies the distance range to exact
                    // distances, but the search still has to, or a lower bound
                    // leaves it only candidates the re-score then drops. It
                    // ranks on the index's own scale, so it gets the range on
                    // that scale.
                    let ann_query = if rescored_exactly {
                        let scale = index_distance_scale(index_metric, &index_segments);
                        Query {
                            lower_bound: q.lower_bound.map(|lower| lower * scale),
                            upper_bound: q.upper_bound.map(|upper| upper * scale),
                            ..ann_query
                        }
                    } else {
                        ann_query
                    };
                    self.ann(
                        &ann_query,
                        &index_segments,
                        filter_plan,
                        overlay_block.clone(),
                    )
                    .await?
                }
                DataType::List(_) => {
                    // XTR remains for the indices WARP cannot search.
                    if warp_supports_segments(&self.dataset, &q.column, &index_segments).await? {
                        self.multivec_warp_ann(
                            &q,
                            &index_segments,
                            filter_plan,
                            overlay_block.clone(),
                        )
                        .await?
                    } else {
                        self.multivec_ann(&q, &index_segments, filter_plan, overlay_block.clone())
                            .await?
                    }
                }
                _ => unreachable!(),
            };

            let mut knn_node = if q.refine_factor.is_some() {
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
                        &index_segments,
                        &stale_rows,
                        knn_node,
                        filter_plan,
                    )
                    .await?;
            }

            Ok(knn_node)
        } else {
            if self.quantized_refine_factor.is_some() {
                return Err(Error::not_supported(
                    "quantized refinement requires an IVF_RQ flat, IVF_SQ, or IVF_HNSW_SQ vector index",
                ));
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
            // No index found. use flat search.
            let mut columns = vec![q.column.clone()];
            if let Some(refine_expr) = filter_plan.refine_expr.as_ref() {
                columns.extend(Planner::column_names_in_expr(refine_expr));
            }
            let mut vector_scan_projection = self
                .dataset
                .empty_projection()
                .with_row_id()
                .union_columns(&columns, OnMissing::Error)?;

            vector_scan_projection.with_row_addr =
                self.projection_plan.physical_projection.with_row_addr;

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
            self.flat_knn(plan, &q).await
        }
    }

    async fn cross_column_vector_search(
        &self,
        filter_plan: &ExprFilterPlan,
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

    /// Whether a batch (multi-query) vector search can use the shared-scan
    /// indexed fast path ([`new_knn_batch_exec`]) instead of running one indexed
    /// search per query vector.
    ///
    /// Requires all of:
    /// - no quantized refinement step; adaptive exact refinement uses factor one;
    /// - a positive `minimum_nprobes`;
    /// - every segment an IVF index with a flat-style sub-index (i.e. not HNSW);
    /// - every target fragment covered by the *selected* `index_segments` (or
    ///   `fast_search`, which searches only the selected segments anyway).
    ///
    /// Both fixed and adaptive nprobes are supported: the batch node applies the
    /// same initial probe budget and sequential late-search cut. Across deltas
    /// it consumes results round-robin, while single-query search follows their
    /// nondeterministic completion order. Explicit parallel adaptive probing
    /// falls back because it can search beyond the sequential cut. Adaptive RQ
    /// also falls back until its scalar and batch scoring paths agree.
    async fn batch_index_search_supported(
        &self,
        index_name: &str,
        index_segments: &[IndexMetadata],
        q: &Query,
    ) -> Result<bool> {
        // Quantized refinement uses the per-query candidate/scoring path.
        if self.quantized_refine_factor.is_some() {
            return Ok(false);
        }
        // `minimum_nprobes(0)` is not rejected by the query builder. The
        // single-query path then probes nothing up front and leaves every probe
        // to its late search; fall back so the per-query loop keeps defining
        // those semantics rather than reproducing them in the batch node.
        if q.minimum_nprobes == 0 {
            return Ok(false);
        }
        // Parallel late search can admit more partitions before observing the
        // shared stop count. Preserve that behavior for callers that requested it.
        if q.maximum_nprobes != Some(q.minimum_nprobes)
            && (q.query_parallelism == -1 || q.query_parallelism > 1)
        {
            return Ok(false);
        }
        // The batch plan exposes the candidate count as query.k to consumers.
        // Adaptive refinement with overfetch needs both that count and the
        // original k to stop probing. A factor of one uses k for both.
        if q.refine_factor.is_some_and(|factor| factor > 1)
            && q.maximum_nprobes != Some(q.minimum_nprobes)
        {
            return Ok(false);
        }
        // The per-query path threads a caller-supplied external row-address mask
        // (`with_row_id_prefilter`) into each query's prefilter via
        // `with_external_mask`; the shared batch path builds one prefilter across
        // the batch and does not carry that mask. Rather than silently returning
        // masked-out rows, fall back to the per-query loop whenever a mask is set.
        if self.external_row_mask.is_some() {
            return Ok(false);
        }
        // Decide from the index metadata (no I/O) rather than opening the index
        // to call `supports_batch_partition_search()`: this is a planning-time
        // gate and the single-query path likewise avoids opening the index here.
        // An IVF index with a flat-style sub-index (i.e. not HNSW) is exactly the
        // set for which `supports_batch_partition_search()` is true; adaptive RQ
        // compatibility further restricts eligibility below. The exec re-checks
        // the trait as a defensive invariant. Legacy segments without details fall back.
        let all_support_batch_search = index_segments.iter().all(|index| {
            index
                .index_details
                .as_ref()
                .filter(|details| !details.value.is_empty())
                .map(|details| {
                    let index_type =
                        crate::index::vector::details::derive_vector_index_type(details);
                    // RQ's filtered batch accumulator can differ from scalar
                    // single-query scoring. Preserve the per-query adaptive path.
                    let is_adaptive_rq =
                        index_type == "IVF_RQ" && q.maximum_nprobes != Some(q.minimum_nprobes);
                    index_type.starts_with("IVF_")
                        && !index_type.contains("HNSW")
                        && !is_adaptive_rq
                })
                .unwrap_or(false)
        });
        if !all_support_batch_search {
            return Ok(false);
        }
        // The batch node searches only the index's own entries; unlike the
        // single-query path it does not reconcile data overlays (which block
        // overlay-stale rows from the ANN result and re-score them on a flat
        // take path — see `overlay_stale_vector_rows` in `vector_search`). If any
        // indexed row was updated by a newer overlay, the batch path would return
        // that row's stale index entry, so fall back to the per-query loop. This
        // must precede the `fast_search` shortcut below because the single-query
        // path applies the overlay block even in fast-search mode. Cheap in the
        // common case: returns an empty map when no target fragment has overlays.
        if !self.overlay_stale_vector_rows(index_segments)?.is_empty() {
            return Ok(false);
        }
        if self.fast_search {
            return Ok(true);
        }
        // The batch node only searches the selected `index_segments`, so any
        // target fragment those segments do not cover would silently drop rows
        // (the single-query path re-scores such fragments on a flat fallback in
        // `knn_combined`). Measure coverage against the selected segments -- not
        // the whole logical index -- so a subset selected via
        // `with_index_segments` cannot hide a fragment that an unselected
        // segment happens to cover; fall back whenever any remain.
        let uncovered_fragments = self
            .fragments_missing_from_index_segments(index_name, index_segments)
            .await?;
        Ok(uncovered_fragments.is_empty())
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
    async fn fragments_missing_from_index_segments(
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

    async fn batch_indexed_vector_search(
        &self,
        filter_plan: &ExprFilterPlan,
        q: &Query,
        index_name: &str,
        index_segments: &[IndexMetadata],
        index_metric: MetricType,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // Fast path: when every index segment is an IVF index with a flat-style
        // sub-index (IVF_FLAT/PQ/SQ/RQ), search all query vectors in a single
        // pass that reads each partition's storage once and shares the prefilter
        // across the batch. HNSW and mixed indexed/unindexed scans fall
        // back to the per-query loop below, which never regresses behavior.
        if q.refine_factor == Some(0) {
            return Err(Error::invalid_input("Refine factor cannot be zero"));
        }
        if self
            .batch_index_search_supported(index_name, index_segments, q)
            .await?
        {
            let mut batch_query = q.clone();
            batch_query.metric_type = Some(index_metric);
            batch_query.k =
                q.k.checked_mul(q.refine_factor.unwrap_or(1) as usize)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "Candidate count overflows usize: k={}, refine_factor={:?}",
                            q.k, q.refine_factor
                        ))
                    })?;
            if q.refine_factor.is_some() {
                // Refinement applies the range to exact distances, while the
                // ANN stage ranks on the index's own scale. Transform only the
                // candidate bounds; BatchRefineExec receives the original query.
                let scale = index_distance_scale(index_metric, index_segments);
                batch_query.lower_bound = q.lower_bound.map(|bound| bound * scale);
                batch_query.upper_bound = q.upper_bound.map(|bound| bound * scale);
            }
            batch_query.refine_factor = None;
            let prefilter_source = self
                .ann_prefilter_source(filter_plan, index_segments)
                .await?;
            let input = new_knn_batch_exec(
                self.dataset.clone(),
                index_segments,
                &batch_query,
                self.nearest_query_count,
                prefilter_source,
            )?;
            return if q.refine_factor.is_some() {
                let mut refine_query = q.clone();
                refine_query.metric_type = Some(index_metric);
                Ok(Arc::new(BatchRefineExec::try_new(
                    self.dataset.clone(),
                    input,
                    refine_query,
                    self.nearest_query_count,
                )?))
            } else {
                Ok(input)
            };
        }

        self.batch_per_query_vector_search(filter_plan, q).await
    }

    async fn batch_per_query_vector_search(
        &self,
        filter_plan: &ExprFilterPlan,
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

        let query_index_sort = PhysicalSortExpr {
            expr: expressions::col(QUERY_INDEX_COL, unioned.schema().as_ref())?,
            options: SortOptions {
                descending: false,
                nulls_first: false,
            },
        };
        let distance_sort = PhysicalSortExpr {
            expr: expressions::col(DIST_COL, unioned.schema().as_ref())?,
            options: SortOptions {
                descending: false,
                nulls_first: false,
            },
        };
        let row_id_sort = PhysicalSortExpr {
            expr: expressions::col(ROW_ID, unioned.schema().as_ref())?,
            options: SortOptions {
                descending: false,
                nulls_first: false,
            },
        };

        Ok(Arc::new(SortExec::new(
            [query_index_sort, distance_sort, row_id_sort].into(),
            unioned,
        )))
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
        indexed_segments: &[IndexMetadata],
        stale_rows: &IndexVisibility,
        mut knn_node: Arc<dyn ExecutionPlan>,
        filter_plan: &ExprFilterPlan,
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

        // Retained RQ scores use the index's native distance scale. Convert the
        // flat arms' bounds before filtering, then their scores before merging;
        // fetching indexed vectors just to recompute distances defeats quantized refinement.
        let flat_distance_scale = if keep_quantized_distances {
            q.metric_type
                .map_or(1.0, |metric| index_distance_scale(metric, indexed_segments))
        } else {
            1.0
        };
        let flat_query = Query {
            lower_bound: q.lower_bound.map(|bound| bound / flat_distance_scale),
            upper_bound: q.upper_bound.map(|bound| bound / flat_distance_scale),
            ..q.clone()
        };

        // Ensure the vector column is present for distance computation.
        if !keep_quantized_distances && knn_node.schema().column_with_name(&q.column).is_none() {
            let vector_projection = self
                .dataset
                .empty_projection()
                .union_column(&q.column, OnMissing::Error)?;
            knn_node = self.take(knn_node, vector_projection)?;
        }

        // Collect flat-path plans; union order matches original (flat before ANN) so test snapshots
        // and downstream plan analyses remain stable.
        let mut flat_inputs: Vec<Arc<dyn ExecutionPlan>> = Vec::new();

        // Flat KNN for unindexed (new-data) fragments.
        if has_fallback {
            let fragments = Arc::new(fallback_fragments);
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
                if let Some(expr) = &filter_plan.full_expr {
                    columns.extend(Planner::column_names_in_expr(expr));
                }
                let scan = self.scan_fragments(
                    ScanOptions {
                        with_row_id: true,
                        ordered: false,
                        ..Default::default()
                    },
                    Arc::new(self.dataset.schema().project(&columns)?),
                    fragments,
                    None,
                );
                if let Some(expr) = &filter_plan.full_expr {
                    Arc::new(LanceFilterExec::try_new(expr.clone(), scan)?)
                        as Arc<dyn ExecutionPlan>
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
            let topk_fallback = self.flat_knn(scan_node, &flat_query).await?;
            let topk_fallback: Arc<dyn ExecutionPlan> =
                Arc::new(project(topk_fallback, knn_node.schema().as_ref())?);
            flat_inputs.push(topk_fallback);
        }

        // Flat KNN for stale rows only (row-level precision).
        // Only specific row addresses need re-scoring, not the whole fragment, so sparse overlays
        // incur near-zero overhead.
        if has_stale {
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
            let topk_stale = self.flat_knn(stale_node, &flat_query).await?;
            let topk_stale: Arc<dyn ExecutionPlan> =
                Arc::new(project(topk_stale, knn_node.schema().as_ref())?);
            flat_inputs.push(topk_stale);
        }

        if flat_distance_scale != 1.0 {
            for input in &mut flat_inputs {
                let exprs: Vec<_> = input
                    .schema()
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(index, field)| {
                        let column =
                            Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>;
                        let expr = if field.name() == DIST_COL {
                            Arc::new(expressions::BinaryExpr::new(
                                column,
                                datafusion::logical_expr::Operator::Multiply,
                                Arc::new(Literal::new(ScalarValue::Float32(Some(
                                    flat_distance_scale,
                                )))),
                            )) as Arc<dyn PhysicalExpr>
                        } else {
                            column
                        };
                        (expr, field.name().clone())
                    })
                    .collect();
                *input = Arc::new(ProjectionExec::try_new(exprs, input.clone())?);
            }
        }

        // Union: flat paths first (matching original order), then ANN results.
        flat_inputs.push(knn_node);
        let unioned = UnionExec::try_new(flat_inputs)?;
        // Exact refinement has already scored the indexed candidates. Each flat
        // input was scored by flat_knn with the same query before the union.
        let exact_inputs = q.refine_factor.is_some() && !self.is_batch_nearest;
        if keep_quantized_distances || exact_inputs {
            let parallel = unioned.properties().partitioning.partition_count() > 1;
            Self::sorted_top_k(unioned, q.k, parallel)
        } else {
            self.flat_knn(unioned, &q).await
        }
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

    #[async_recursion]
    async fn fragments_covered_by_index_query(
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
            .overlay_stale_index_rows(index_expr, &fragments)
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
        let retain_vector = if self.is_batch_nearest {
            let vector_field_id = self.dataset.schema().field_id(q.column.as_str())?;
            self.projection_plan
                .physical_projection
                .contains_field_id(vector_field_id)
        } else {
            false
        };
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
        let ordering: LexOrdering = [
            PhysicalSortExpr {
                expr: expressions::col(DIST_COL, input.schema().as_ref())?,
                options,
            },
            PhysicalSortExpr {
                expr: expressions::col(ROW_ID, input.schema().as_ref())?,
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
            self.dataset.table_state.fragment_bitmap.as_ref().clone()
        }
    }

    fn retain_relevant_index_segments(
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
        filter_plan: &ExprFilterPlan,
        indices: &[IndexMetadata],
    ) -> Result<PreFilterSource> {
        if filter_plan.is_empty() && !indices.is_empty() {
            let excluded_fragments =
                self.dataset.table_state.fragment_bitmap.as_ref() - &self.get_fragments_as_bitmap();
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
        self.prefilter_source(filter_plan, self.get_indexed_frags(indices))
            .await
    }

    /// Create an Execution plan to do indexed ANN search
    async fn ann(
        &self,
        q: &Query,
        index: &[IndexMetadata],
        filter_plan: &ExprFilterPlan,
        overlay_block: Option<RowAddrMask>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let prefilter_source = self.ann_prefilter_source(filter_plan, index).await?;
        let inner_fanout_search = new_knn_exec_with_refinement_cache(
            self.dataset.clone(),
            index,
            q,
            prefilter_source,
            overlay_block,
            self.external_row_mask.clone(),
            self.quantized_refine_factor,
            self.nearest
                .as_ref()
                .filter(|_| {
                    self.quantized_refine_factor.is_some()
                        && self.filter.is_none()
                        && filter_plan.is_empty()
                        && self.fragments.is_none()
                        && self.index_segments.is_none()
                        && self.physical_row_addr_prefilter.is_none()
                        && self.get_indexed_frags(index)
                            == *self.dataset.table_state.fragment_bitmap
                })
                .map(|query| QuantizedRefinementOptions {
                    result_count: query.k,
                    exact_factor: query.refine_factor,
                }),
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
        Ok(Arc::new(
            SortExec::new([sort_expr, sort_expr_row_id].into(), inner_fanout_search)
                .with_fetch(Some(q.k * q.refine_factor.unwrap_or(1) as usize)),
        ))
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
        filter_plan: &ExprFilterPlan,
        overlay_block: Option<RowAddrMask>,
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
            overlay_block,
            self.external_row_mask.clone(),
        )))
    }

    // Create an Execution plan to do ANN over multivectors
    async fn multivec_ann(
        &self,
        q: &Query,
        index: &[IndexMetadata],
        filter_plan: &ExprFilterPlan,
        overlay_block: Option<RowAddrMask>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // we split the query procedure into two steps:
        // 1. collect the candidates by vector searching on each query vector
        // 2. scoring the candidates

        let over_fetch_factor = *DEFAULT_XTR_OVERFETCH;

        let prefilter_source = self.ann_prefilter_source(filter_plan, index).await?;
        let dim = get_vector_dim(self.dataset.schema(), &q.column)?;

        let num_queries = q.key.len() / dim;
        let new_queries = (0..num_queries)
            .map(|i| q.key.slice(i * dim, dim))
            .map(|query_vec| {
                let mut new_query = q.clone();
                new_query.key = query_vec;
                // with XTR, we don't need to refine the result with original vectors,
                // but here we really need to over-fetch the candidates to reach good enough recall.
                // TODO: improve the recall with WARP, expose this parameter to the users.
                new_query.refine_factor = Some(over_fetch_factor);
                new_query
            });
        let mut ann_nodes = Vec::with_capacity(new_queries.len());
        for query in new_queries {
            // this produces `nprobes * k * over_fetch_factor * num_indices` candidates
            let ann_node = new_knn_exec(
                self.dataset.clone(),
                index,
                &query,
                prefilter_source.clone(),
                overlay_block.clone(),
                self.external_row_mask.clone(),
                None,
            )?;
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
                    .with_fetch(Some(q.k * over_fetch_factor as usize)),
            );
            ann_nodes.push(ann_node as Arc<dyn ExecutionPlan>);
        }

        let ann_node = Arc::new(MultivectorScoringExec::try_new(ann_nodes, q.clone())?);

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
    /// for the search.  A prefilter is calculated by doing a filtered read of the row id column.
    pub(super) async fn prefilter_source(
        &self,
        filter_plan: &ExprFilterPlan,
        required_frags: RoaringBitmap,
    ) -> Result<PreFilterSource> {
        if filter_plan.is_empty() {
            let has_full_fragment_coverage = self.fragments.as_ref().is_none_or(|fragments| {
                let selected: HashSet<_> = fragments.iter().map(|fragment| fragment.id).collect();
                selected.len() == self.dataset.manifest.fragments.len()
                    && self
                        .dataset
                        .manifest
                        .fragments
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

        // get fragments covered by index
        let fragments: Vec<Fragment> = self
            .dataset
            .manifest
            .fragments
            .iter()
            .filter(|f| required_frags.contains(f.id as u32))
            .cloned()
            .collect();

        // If explicitly specified fragments with .with_fragments(), intersect with those
        let fragments = Arc::new(self.retain_target_fragments(fragments));

        let is_legacy = self
            .dataset
            .manifest()
            .data_storage_format
            .lance_file_format()
            == lance_file::version::ConcreteFileVersion::V1;
        // Keep the legacy storage planner's existing direct-mask eligibility.
        if is_legacy && filter_plan.is_exact_index_search() && self.fragments.is_none() {
            let index_query = filter_plan.index_query.as_ref().expect_ok()?;
            let (relevant, missing, stale_rows) = self
                .partition_frags_by_coverage(index_query, fragments.clone())
                .await?;
            if stale_rows.is_empty() && (missing.is_empty() || self.fast_search) {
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
                if missing.is_empty() && !relevant.is_empty() {
                    exec = exec.with_fragment_scope(
                        relevant.iter().map(|fragment| fragment.id as u32).collect(),
                    );
                }
                return Ok(PreFilterSource::ScalarIndexQuery(Arc::new(exec)));
            }
        }
        if filter_plan.is_exact_index_search() && !is_legacy {
            let index_query = filter_plan.index_query.as_ref().expect_ok()?;
            let (relevant_frags, missing_frags, stale_rows) = self
                .partition_frags_by_coverage(index_query, fragments.clone())
                .await?;

            // Stale index values require the existing re-evaluation path. Missing physical
            // counts cannot be recovered from column data on an index-only prefilter path.
            if stale_rows.is_empty()
                && relevant_frags
                    .iter()
                    .all(|fragment| fragment.physical_rows.is_some())
            {
                let scope: RoaringBitmap = relevant_frags
                    .iter()
                    .map(|fragment| fragment.id as u32)
                    .collect();
                let mut coverage = scope.clone();
                let has_missing_fragments = !missing_frags.is_empty();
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
                            self.dataset.empty_projection().with_row_id(),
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

        // If one of our criteria is not met, we need to do a filtered read of just the row id column
        log::trace!(
            "prefilter is a filtered read of {} fragments",
            fragments.len()
        );
        let PlannedFilteredScan { plan, .. } = self
            .filtered_read(
                filter_plan,
                self.dataset.empty_projection().with_row_id(),
                false,
                Some(fragments),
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
            .ann_prefilter_source(&ExprFilterPlan::default(), &indices)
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
            .prefilter_source(&filter, fragments.iter().map(|f| f.id as u32).collect())
            .await
            .unwrap();
        assert_eq!(matches!(source, PreFilterSource::None), no_prefilter);
        // Planning must preserve the explicit scope used by unindexed-fragment fallback.
        assert_eq!(scanner.fragments.as_ref().unwrap().len(), selected.len());
    }

    #[tokio::test]
    async fn test_direct_vector_search_preserves_default_metric_schema_and_options() {
        use lance_datagen::{Dimension, array, gen_batch};
        use lance_index::IndexType;
        use lance_index::vector::bq::RQBuildParams;
        use lance_index::vector::ivf::IvfBuildParams;
        use lance_linalg::distance::DistanceType;

        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

        let mut ds = gen_batch()
            .col(
                "vector",
                array::rand_vec::<arrow_array::types::Float32Type>(Dimension::from(32)),
            )
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(64))
            .await
            .unwrap();

        // Create two full-coverage indices on the same column: L2 first, Dot second.
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("idx_l2".into()),
            &VectorIndexParams::with_ivf_rq_params(
                DistanceType::L2,
                IvfBuildParams::new(4),
                RQBuildParams::new(5),
            ),
            true,
        )
        .await
        .unwrap();
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("idx_dot".into()),
            &VectorIndexParams::with_ivf_rq_params(
                DistanceType::Dot,
                IvfBuildParams::new(4),
                RQBuildParams::new(5),
            ),
            false,
        )
        .await
        .unwrap();

        let query = Float32Array::from(vec![0.25f32; 32]);

        // 1. Default -> explicit Dot -> default must keep selecting L2 for default.
        let mut s_default1 = ds.scan();
        s_default1
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &query, 5)
            .unwrap();
        let b_default1 = s_default1.try_into_batch().await.unwrap();

        let mut s_dot = ds.scan();
        s_dot
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &query, 5)
            .unwrap()
            .distance_metric(DistanceType::Dot);
        let b_dot = s_dot.try_into_batch().await.unwrap();

        let mut s_default2 = ds.scan();
        s_default2
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &query, 5)
            .unwrap();
        let b_default2 = s_default2.try_into_batch().await.unwrap();

        assert_eq!(b_default1, b_default2);
        assert_ne!(
            b_default1.column_by_name(DIST_COL).unwrap(),
            b_dot.column_by_name(DIST_COL).unwrap(),
            "explicit Dot query must not pollute cached default metric selection"
        );

        // 2. empty_project().with_row_id() must match Scanner::schema() ([_distance, _rowid]).
        let mut s_empty_rowid = ds.scan();
        s_empty_rowid
            .empty_project()
            .unwrap()
            .with_row_id()
            .nearest("vector", &query, 5)
            .unwrap();
        let expected_schema = s_empty_rowid.schema().await.unwrap();
        let b_empty_rowid = s_empty_rowid.try_into_batch().await.unwrap();
        assert_eq!(b_empty_rowid.schema(), expected_schema);
        assert_eq!(b_empty_rowid.num_rows(), 5);

        // 3. empty_project().disable_scoring_autoprojection() produces a 0-column batch with 5 rows.
        let mut s_zero_col = ds.scan();
        s_zero_col
            .empty_project()
            .unwrap()
            .disable_scoring_autoprojection()
            .nearest("vector", &query, 5)
            .unwrap();
        let b_zero_col = s_zero_col.try_into_batch().await.unwrap();
        assert_eq!(b_zero_col.num_columns(), 0);
        assert_eq!(b_zero_col.num_rows(), 5);

        // 4. Invalid scanner options must still fail on the direct path.
        let mut s_invalid = ds.scan();
        s_invalid
            .project(&[ROW_ID])
            .unwrap()
            .batch_readahead(0)
            .nearest("vector", &query, 5)
            .unwrap();
        assert!(s_invalid.try_into_batch().await.is_err());

        // 5. Direct path must match planned path identically (same schema, _rowid, _distance).
        let mut s_direct = ds.scan();
        s_direct
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &query, 5)
            .unwrap()
            .nprobes(4);
        let direct_batch = s_direct.try_into_batch().await.unwrap();

        let mut s_planned = ds.scan();
        s_planned
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &query, 5)
            .unwrap()
            .nprobes(4);
        use lance_io::stream::RecordBatchStream;
        let planned_stream = s_planned
            .try_into_planned_stream_with_output_limit(None)
            .await
            .unwrap();
        let planned_schema = planned_stream.schema();
        let planned_batches: Vec<RecordBatch> = planned_stream.try_collect().await.unwrap();
        let planned_batch =
            arrow::compute::concat_batches(&planned_schema, &planned_batches).unwrap();

        assert_eq!(direct_batch.schema(), planned_batch.schema());
        assert_eq!(direct_batch, planned_batch);

        // 6. Explicit batch_size(2) on stream must cap every yielded batch at 2 rows.
        let mut s_stream = ds.scan();
        s_stream
            .project(&[ROW_ID])
            .unwrap()
            .batch_size(2)
            .nearest("vector", &query, 5)
            .unwrap()
            .nprobes(4);
        let streamed: Vec<RecordBatch> = s_stream
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(streamed.len(), 3);
        assert!(streamed.iter().all(|b| b.num_rows() <= 2));
        assert_eq!(streamed.iter().map(RecordBatch::num_rows).sum::<usize>(), 5);

        // 7. Adaptive expansion: build a deterministic 16-partition dataset with
        //    fixed centroids and exactly 16 rows per partition so initial
        //    probing (`search_effort(0.0)`, `minimum_nprobes(1)`) is guaranteed
        //    to return 16 < 40 rows (`initial_probes < max_probes`), forcing
        //    the direct continuation path `[initial_probes..max_probes)` to run
        //    without falling back or re-visiting initial probes.
        use lance_arrow::FixedSizeListArrayExt;
        let dim = 32usize;
        let num_partitions = 16usize;
        let rows_per_partition = 16usize;
        let mut centroid_values = vec![0.0f32; num_partitions * dim];
        for p in 0..num_partitions {
            centroid_values[p * dim] = (p as f32) * 100.0;
        }
        let centroids = arrow_array::FixedSizeListArray::try_new_from_values(
            Float32Array::from(centroid_values),
            dim as i32,
        )
        .unwrap();

        let mut vec_values = vec![0.0f32; num_partitions * rows_per_partition * dim];
        for p in 0..num_partitions {
            for r in 0..rows_per_partition {
                let row = p * rows_per_partition + r;
                vec_values[row * dim] = (p as f32) * 100.0 + (r as f32) * 0.01;
                vec_values[row * dim + 1] = (r as f32) * 0.1;
            }
        }
        let vectors = arrow_array::FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec_values),
            dim as i32,
        )
        .unwrap();
        let vec_schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "vector",
            vectors.data_type().clone(),
            false,
        )]));
        let vec_batch = RecordBatch::try_new(vec_schema.clone(), vec![Arc::new(vectors)]).unwrap();
        let reader = arrow_array::RecordBatchIterator::new(vec![Ok(vec_batch)], vec_schema);
        let mut ds16 = crate::Dataset::write(reader, "memory://adaptive_16_direct", None)
            .await
            .unwrap();
        ds16.create_index(
            &["vector"],
            IndexType::Vector,
            Some("idx_l2_16".into()),
            &VectorIndexParams::with_ivf_rq_params(
                DistanceType::L2,
                IvfBuildParams::try_with_centroids(num_partitions, Arc::new(centroids)).unwrap(),
                RQBuildParams::new(5),
            ),
            true,
        )
        .await
        .unwrap();

        let adaptive_query = Float32Array::from(vec![0.0f32; dim]);

        // Prove the single initial partition holds exactly 16 < 40 rows.
        let mut s_single_probe = ds16.scan();
        s_single_probe
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &adaptive_query, 40)
            .unwrap()
            .search_effort(0.0)
            .unwrap()
            .minimum_nprobes(1)
            .maximum_nprobes(1);
        let single_probe_direct = s_single_probe
            .try_direct_vector_search(None)
            .await
            .unwrap()
            .expect("single-probe query must use direct path");
        assert_eq!(single_probe_direct.num_rows(), rows_per_partition);

        let mut s_adaptive = ds16.scan();
        s_adaptive
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &adaptive_query, 40)
            .unwrap()
            .search_effort(0.0)
            .unwrap()
            .minimum_nprobes(1)
            .maximum_nprobes(num_partitions);
        let adaptive_direct = s_adaptive
            .try_direct_vector_search(None)
            .await
            .unwrap()
            .expect("adaptive expansion must stay on direct path without falling back");
        assert_eq!(adaptive_direct.num_rows(), 40);

        let mut s_adaptive_planned = ds16.scan();
        s_adaptive_planned
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &adaptive_query, 40)
            .unwrap()
            .search_effort(0.0)
            .unwrap()
            .minimum_nprobes(1)
            .maximum_nprobes(num_partitions);
        let planned_adaptive_stream = s_adaptive_planned
            .try_into_planned_stream_with_output_limit(None)
            .await
            .unwrap();
        let planned_adaptive_schema = planned_adaptive_stream.schema();
        let planned_adaptive_batches: Vec<RecordBatch> =
            planned_adaptive_stream.try_collect().await.unwrap();
        let planned_adaptive =
            arrow::compute::concat_batches(&planned_adaptive_schema, &planned_adaptive_batches)
                .unwrap();
        assert_eq!(adaptive_direct, planned_adaptive);
    }

    #[tokio::test]
    async fn test_direct_vector_search_multi_segment_and_with_index_segments() {
        use crate::index::CreateIndexBuilder;
        use crate::index::vector::VectorIndexParams;
        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
        use lance_datagen::{Dimension, array, gen_batch};
        use lance_index::IndexType;
        use lance_index::vector::bq::RQBuildParams;
        use lance_index::vector::ivf::IvfBuildParams;
        use lance_io::stream::RecordBatchStream;
        use lance_linalg::distance::DistanceType;

        let mut ds = gen_batch()
            .col(
                "vector",
                array::rand_vec::<arrow_array::types::Float32Type>(Dimension::from(32)),
            )
            .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(128))
            .await
            .unwrap();

        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::new(4),
            RQBuildParams::new(5),
        );
        let mut built_segments = Vec::new();
        for frag_id in 0u32..3 {
            let seg = CreateIndexBuilder::new(&mut ds, &["vector"], IndexType::Vector, &params)
                .name("idx_sharded".into())
                .fragments(vec![frag_id])
                .execute_uncommitted()
                .await
                .unwrap();
            built_segments.push(seg);
        }
        let seg_uuids: Vec<uuid::Uuid> = built_segments.iter().map(|s| s.uuid).collect();
        ds.commit_existing_index_segments("idx_sharded", "vector", built_segments)
            .await
            .unwrap();

        let query = Float32Array::from(vec![0.25f32; 32]);

        let assert_direct_matches_planned = |ds: &crate::Dataset, segs: Option<Vec<uuid::Uuid>>| {
            let ds = ds.clone();
            let query = query.clone();
            async move {
                let mut s_direct = ds.scan();
                s_direct
                    .project(&[ROW_ID])
                    .unwrap()
                    .nearest("vector", &query, 10)
                    .unwrap()
                    .nprobes(4);
                if let Some(ref ids) = segs {
                    s_direct.with_index_segments(ids.clone()).unwrap();
                }
                let direct = s_direct
                    .try_direct_vector_search(None)
                    .await
                    .unwrap()
                    .expect("expected direct vector search fast path");

                let mut s_planned = ds.scan();
                s_planned
                    .project(&[ROW_ID])
                    .unwrap()
                    .nearest("vector", &query, 10)
                    .unwrap()
                    .nprobes(4);
                if let Some(ids) = segs {
                    s_planned.with_index_segments(ids).unwrap();
                }
                let planned_stream = s_planned
                    .try_into_planned_stream_with_output_limit(None)
                    .await
                    .unwrap();
                let planned_schema = planned_stream.schema();
                let planned_batches: Vec<RecordBatch> = planned_stream.try_collect().await.unwrap();
                let planned =
                    arrow::compute::concat_batches(&planned_schema, &planned_batches).unwrap();
                assert_eq!(direct, planned);
                direct
            }
        };

        // 1. Full-table multi-segment scan (cold target cache + warm target cache).
        let full1 = assert_direct_matches_planned(&ds, None).await;
        assert_eq!(full1.num_rows(), 10);
        let full2 = assert_direct_matches_planned(&ds, None).await;
        assert_eq!(full1, full2);

        // 2. Single-segment distributed worker query (`with_index_segments([seg1])`).
        let worker_one = assert_direct_matches_planned(&ds, Some(vec![seg_uuids[1]])).await;
        assert_eq!(worker_one.num_rows(), 10);
        let rids = worker_one
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<arrow_array::types::UInt64Type>()
            .values();
        assert!(
            rids.iter().all(|&rid| (rid >> 32) == 1),
            "segment 1 query must only return rows from fragment 1"
        );

        // 3. Multi-segment distributed subset (`[seg2, seg0]` and `[seg0, seg2]`).
        let sub_a =
            assert_direct_matches_planned(&ds, Some(vec![seg_uuids[2], seg_uuids[0]])).await;
        let sub_b =
            assert_direct_matches_planned(&ds, Some(vec![seg_uuids[0], seg_uuids[2]])).await;
        assert_eq!(sub_a, sub_b);

        // 4. Error parity for unknown segment UUID and mismatched metric.
        let mut s_unknown = ds.scan();
        s_unknown
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &query, 5)
            .unwrap()
            .nprobes(4)
            .with_index_segments(vec![uuid::Uuid::new_v4()])
            .unwrap();
        assert!(s_unknown.try_direct_vector_search(None).await.is_err());

        let mut s_bad_metric = ds.scan();
        s_bad_metric
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &query, 5)
            .unwrap()
            .nprobes(4)
            .distance_metric(DistanceType::Dot)
            .with_index_segments(vec![seg_uuids[0]])
            .unwrap();
        assert!(s_bad_metric.try_direct_vector_search(None).await.is_err());

        // 5. Appending an unindexed fragment forces full-table scan to fall back
        //    to planned path, while explicit `with_index_segments` stays direct.
        let extra_reader = gen_batch()
            .col(
                "vector",
                array::rand_vec::<arrow_array::types::Float32Type>(Dimension::from(32)),
            )
            .into_reader_rows(
                lance_datagen::RowCount::from(64),
                lance_datagen::BatchCount::from(1),
            );
        ds.append(extra_reader, None).await.unwrap();

        let mut s_full_unindexed = ds.scan();
        s_full_unindexed
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &query, 10)
            .unwrap()
            .nprobes(4);
        assert!(
            s_full_unindexed
                .try_direct_vector_search(None)
                .await
                .unwrap()
                .is_none(),
            "full-table scan with unindexed fragment must fall back to planned path"
        );
        assert_direct_matches_planned(&ds, Some(vec![seg_uuids[0], seg_uuids[1]])).await;

        // 6. Adaptive `with_index_segments` falls back conservatively to planned.
        let mut s_adaptive_worker = ds.scan();
        s_adaptive_worker
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &query, 10)
            .unwrap()
            .minimum_nprobes(1)
            .maximum_nprobes(4)
            .with_index_segments(vec![seg_uuids[0]])
            .unwrap();
        assert!(
            s_adaptive_worker
                .try_direct_vector_search(None)
                .await
                .unwrap()
                .is_none(),
            "adaptive with_index_segments must fall back to planned path"
        );

        // 7. Multi-segment shared `k` stopping: 2 segments each with 4 fixed
        //    centroids (x = 0, 100, 200, 300) and 6 rows/partition. Query at
        //    x = 49 is closer to centroid 0 (dist 49) than centroid 1 (dist 51),
        //    while partition 1's vectors sit at x = 55 (dist 6 << 49). With
        //    k=10 and search_effort(0.0), initial_probes=1 finds 6 rows per
        //    segment (< 10 individually, 6 + 6 = 12 >= 10 combined). Direct
        //    must stop after initial probes matching planned; continuing late
        //    search per segment would pull in partition 1's dist-6 vectors and
        //    break parity.
        use lance_arrow::FixedSizeListArrayExt;
        let dim = 32usize;
        let num_parts = 4usize;
        let rows_per_part = 6usize;
        let mut centroid_vals = vec![0.0f32; num_parts * dim];
        for p in 0..num_parts {
            centroid_vals[p * dim] = (p as f32) * 100.0;
        }
        let centroids = Arc::new(
            arrow_array::FixedSizeListArray::try_new_from_values(
                Float32Array::from(centroid_vals),
                dim as i32,
            )
            .unwrap(),
        );
        let make_seg_batch = |seg_idx: usize| -> RecordBatch {
            let mut vals = vec![0.0f32; num_parts * rows_per_part * dim];
            for p in 0..num_parts {
                for r in 0..rows_per_part {
                    let row = p * rows_per_part + r;
                    vals[row * dim] = if p == 1 {
                        55.0 + (r as f32) * 0.05
                    } else {
                        (p as f32) * 100.0 + (r as f32) * 0.1
                    };
                    vals[row * dim + 1] = (seg_idx as f32) * 0.05 + (r as f32) * 0.1;
                }
            }
            let fsl = arrow_array::FixedSizeListArray::try_new_from_values(
                Float32Array::from(vals),
                dim as i32,
            )
            .unwrap();
            let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
                "vector",
                fsl.data_type().clone(),
                false,
            )]));
            RecordBatch::try_new(schema, vec![Arc::new(fsl)]).unwrap()
        };
        let b0 = make_seg_batch(0);
        let b1 = make_seg_batch(1);
        let schema = b0.schema();
        let mut ds_shared_k = crate::Dataset::write(
            arrow_array::RecordBatchIterator::new(vec![Ok(b0), Ok(b1)], schema),
            "memory://multi_seg_shared_k",
            Some(crate::dataset::WriteParams {
                max_rows_per_file: num_parts * rows_per_part,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let det_params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(num_parts, centroids).unwrap(),
            RQBuildParams::new(5),
        );
        let mut det_segs = Vec::new();
        for frag_id in 0u32..2 {
            det_segs.push(
                CreateIndexBuilder::new(
                    &mut ds_shared_k,
                    &["vector"],
                    IndexType::Vector,
                    &det_params,
                )
                .name("idx_det".into())
                .fragments(vec![frag_id])
                .execute_uncommitted()
                .await
                .unwrap(),
            );
        }
        ds_shared_k
            .commit_existing_index_segments("idx_det", "vector", det_segs)
            .await
            .unwrap();

        let mut det_q_vals = vec![0.0f32; dim];
        det_q_vals[0] = 49.0;
        let det_query = Float32Array::from(det_q_vals);
        let mut s_det_direct = ds_shared_k.scan();
        s_det_direct
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &det_query, 10)
            .unwrap()
            .search_effort(0.0)
            .unwrap()
            .minimum_nprobes(1)
            .maximum_nprobes(num_parts);
        let det_direct = s_det_direct
            .try_direct_vector_search(None)
            .await
            .unwrap()
            .expect("multi-segment adaptive query reaching k on initial probes must stay direct");
        assert_eq!(det_direct.num_rows(), 10);

        let mut s_det_planned = ds_shared_k.scan();
        s_det_planned
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &det_query, 10)
            .unwrap()
            .search_effort(0.0)
            .unwrap()
            .minimum_nprobes(1)
            .maximum_nprobes(num_parts);
        let det_planned_stream = s_det_planned
            .try_into_planned_stream_with_output_limit(None)
            .await
            .unwrap();
        let det_planned_schema = det_planned_stream.schema();
        let det_planned_batches: Vec<RecordBatch> = det_planned_stream.try_collect().await.unwrap();
        let det_planned =
            arrow::compute::concat_batches(&det_planned_schema, &det_planned_batches).unwrap();
        assert_eq!(det_direct, det_planned);

        // 8. Whole-fragment deletion: retiring an entire fragment leaves no
        //    deletion files on remaining fragments. Adaptive queries must fall
        //    back to planned (so global visibility mask / `+inf` fill stays
        //    exact), while fixed-nprobes direct queries must filter retired
        //    fragment rows via `segment_ownership_mask` and match planned.
        let mut ds_retire = gen_batch()
            .col("id", array::step::<arrow_array::types::Int32Type>())
            .col(
                "vector",
                array::rand_vec::<arrow_array::types::Float32Type>(Dimension::from(32)),
            )
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(64))
            .await
            .unwrap();
        ds_retire
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("idx_retire".into()),
                &VectorIndexParams::with_ivf_rq_params(
                    DistanceType::L2,
                    IvfBuildParams::new(4),
                    RQBuildParams::new(5),
                ),
                true,
            )
            .await
            .unwrap();
        // Delete every row of fragment 1 (ids 64..128) so fragment 1 is retired.
        ds_retire.delete("id >= 64").await.unwrap();
        assert_eq!(ds_retire.manifest.fragments.len(), 1);
        assert!(
            ds_retire
                .manifest
                .fragments
                .iter()
                .all(|f| f.deletion_file.is_none())
        );

        let mut s_retire_adaptive = ds_retire.scan();
        s_retire_adaptive
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &query, 10)
            .unwrap()
            .minimum_nprobes(1)
            .maximum_nprobes(4);
        assert!(
            s_retire_adaptive
                .try_direct_vector_search(None)
                .await
                .unwrap()
                .is_none(),
            "adaptive query after whole-fragment deletion must fall back to planned"
        );

        let mut s_retire_fixed = ds_retire.scan();
        s_retire_fixed
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &query, 10)
            .unwrap()
            .nprobes(4);
        let retire_direct = s_retire_fixed
            .try_direct_vector_search(None)
            .await
            .unwrap()
            .expect("fixed-nprobes query after whole-fragment deletion stays direct with ownership mask");
        let retire_rids = retire_direct
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<arrow_array::types::UInt64Type>()
            .values();
        assert!(
            retire_rids.iter().all(|&rid| (rid >> 32) == 0),
            "retired fragment 1 rows must not appear in direct search results"
        );

        let mut s_retire_planned = ds_retire.scan();
        s_retire_planned
            .project(&[ROW_ID])
            .unwrap()
            .nearest("vector", &query, 10)
            .unwrap()
            .nprobes(4);
        let retire_planned_stream = s_retire_planned
            .try_into_planned_stream_with_output_limit(None)
            .await
            .unwrap();
        let retire_planned_schema = retire_planned_stream.schema();
        let retire_planned_batches: Vec<RecordBatch> =
            retire_planned_stream.try_collect().await.unwrap();
        let retire_planned =
            arrow::compute::concat_batches(&retire_planned_schema, &retire_planned_batches)
                .unwrap();
        assert_eq!(retire_direct, retire_planned);
    }
}
