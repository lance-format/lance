// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BinaryHeap, HashMap, HashSet},
    sync::Arc,
};

use arrow_array::{Array, Float32Array, RecordBatch, UInt32Array, UInt64Array, make_array};
use arrow_schema::DataType;
use futures::{StreamExt, TryStreamExt};
use lance_core::{ROW_ADDR, datatypes::OnMissing};
use lance_index::{
    metrics::MetricsCollector,
    prefilter::PreFilter,
    vector::{DIST_COL, Query, flat::compute_distance},
};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_linalg::distance::DistanceType;
use lance_select::{MaskDomain, RowAddrMask, RowAddrTreeMap, RowSetOps};
use lance_table::format::Fragment;
use lance_table_runtime::{BaseSchedulers, FragReadConfig, TakeOptions, TakeSelection};

use crate::dataset::rowids::RowAddrToRowId;
use crate::index::prefilter::DatasetPreFilter;
use crate::index::vector::details::{rq_ignores_lower_bound, vector_index_distance_scales};
use crate::index::vector::utils::{
    get_vector_dim, get_vector_type, has_zero_norm, validate_distance_type_for,
};
use crate::index::vector::vector_segments_row_addr_to_row_id;
use crate::{Dataset, Error, Result};

use super::materialize::row_id_array;
use super::snapshot::validate_quantized_refinement;
use super::{
    IoStatsRecorder, ResolvedVectorSegment, ResolvedVectorTarget, ScoreDomain, VectorPreFilter,
    apply_auto_probe_policy, find_partitions_on_cpu, intersect_segment_ownership,
    normalize_batch_query_for_index, normalize_query_for_index, take_physical,
};

/// Parallel arrays of logical row IDs and distances from a local vector kernel.
///
/// Row IDs are always in [`MaskDomain::RowId`]; on non-stable-row-ID datasets
/// these equal physical row addresses.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorCandidates {
    /// Logical row IDs of surviving candidates.
    pub row_ids: Vec<u64>,
    /// Candidate distances in [`Self::score_domain`] units.
    pub distances: Vec<f32>,
    /// Zero-based query index for every candidate in a batch query (`None` for
    /// single-vector queries).
    pub query_indices: Option<Vec<i32>>,
    /// Coordinate domain of `row_ids` (always [`MaskDomain::RowId`]).
    pub coordinate_domain: MaskDomain,
    /// Metric and scaling domain of `distances`.
    pub score_domain: ScoreDomain,
}

impl VectorCandidates {
    /// Create an empty candidate list with the given batch shape and score domain.
    pub fn empty(is_batch: bool, score_domain: ScoreDomain) -> Self {
        Self {
            row_ids: Vec::new(),
            distances: Vec::new(),
            query_indices: is_batch.then(Vec::new),
            coordinate_domain: MaskDomain::RowId,
            score_domain,
        }
    }

    /// Replace stored row addresses with the row ids this type documents.
    ///
    /// A candidate whose address no longer resolves -- deleted, or moved by a
    /// rewrite the segment has not caught up with -- is dropped along with its
    /// distance and query index, rather than reported under whatever row now
    /// occupies its slot.
    pub(super) fn translate_row_addrs_to_row_ids(&mut self, lookup: &RowAddrToRowId) {
        let mut kept = 0;
        for index in 0..self.row_ids.len() {
            let Some(row_id) = lookup(self.row_ids[index]) else {
                continue;
            };
            self.row_ids[kept] = row_id;
            self.distances[kept] = self.distances[index];
            if let Some(indices) = &mut self.query_indices {
                indices[kept] = indices[index];
            }
            kept += 1;
        }
        self.row_ids.truncate(kept);
        self.distances.truncate(kept);
        if let Some(indices) = &mut self.query_indices {
            indices.truncate(kept);
        }
    }

    /// Number of candidate entries.
    pub fn len(&self) -> usize {
        self.row_ids.len()
    }

    /// Whether there are no candidate entries.
    pub fn is_empty(&self) -> bool {
        self.row_ids.is_empty()
    }

    /// Validate internal invariants of this candidate container.
    pub fn validate(&self) -> Result<()> {
        if self.coordinate_domain != MaskDomain::RowId {
            return Err(Error::invalid_input(
                "vector candidates must be in the logical row-ID domain",
            ));
        }
        if self.row_ids.len() != self.distances.len()
            || self
                .query_indices
                .as_ref()
                .is_some_and(|indices| indices.len() != self.row_ids.len())
        {
            return Err(Error::invalid_input(
                "candidate IDs, distances, and query indices must have equal lengths",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct RankedDistance(f32, u64);

impl Ord for RankedDistance {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .total_cmp(&other.0)
            .then_with(|| self.1.cmp(&other.1))
    }
}

impl PartialOrd for RankedDistance {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for RankedDistance {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for RankedDistance {}

/// Bounded per-query min-distance top-k accumulator enforcing half-open
/// `[lower_bound, upper_bound)` range bounds and deterministic `(distance, row_id)`
/// ordering.
struct VectorTopK {
    groups: BTreeMap<i32, BinaryHeap<RankedDistance>>,
    k: usize,
    lower_bound: Option<f32>,
    upper_bound: Option<f32>,
}

impl VectorTopK {
    fn new(k: usize, lower_bound: Option<f32>, upper_bound: Option<f32>) -> Self {
        Self {
            groups: BTreeMap::new(),
            k,
            lower_bound,
            upper_bound,
        }
    }

    fn push(&mut self, query_index: i32, row_id: u64, distance: f32) {
        if self.k == 0
            || distance.is_nan()
            || self.lower_bound.is_some_and(|b| distance < b)
            || self.upper_bound.is_some_and(|b| distance >= b)
        {
            return;
        }
        let group = self.groups.entry(query_index).or_default();
        let candidate = RankedDistance(distance, row_id);
        if group.len() < self.k {
            group.push(candidate);
        } else if let Some(mut worst) = group.peek_mut()
            && candidate < *worst
        {
            *worst = candidate;
        }
    }

    fn query_len(&self, query_index: i32) -> usize {
        self.groups.get(&query_index).map_or(0, BinaryHeap::len)
    }

    fn extend_batch(&mut self, batch: &RecordBatch, query_index: i32, scale: f32) -> Result<()> {
        let (row_ids, distances) = scored_columns(batch)?;
        for (row_id, distance) in row_ids.iter().zip(distances.iter()) {
            if let (Some(row_id), Some(distance)) = (row_id, distance) {
                self.push(query_index, row_id, distance * scale);
            }
        }
        Ok(())
    }

    fn finish(self, is_batch: bool, score_domain: ScoreDomain) -> VectorCandidates {
        let total: usize = self.groups.values().map(BinaryHeap::len).sum();
        let mut row_ids = Vec::with_capacity(total);
        let mut distances = Vec::with_capacity(total);
        let mut query_indices = is_batch.then(|| Vec::with_capacity(total));
        for (query_index, heap) in self.groups {
            for RankedDistance(distance, row_id) in heap.into_sorted_vec() {
                row_ids.push(row_id);
                distances.push(distance);
                if let Some(indices) = &mut query_indices {
                    indices.push(query_index);
                }
            }
        }
        VectorCandidates {
            row_ids,
            distances,
            query_indices,
            coordinate_domain: MaskDomain::RowId,
            score_domain,
        }
    }
}

fn scored_columns(batch: &RecordBatch) -> Result<(&UInt64Array, &Float32Array)> {
    let distances = batch
        .column_by_name(DIST_COL)
        .and_then(|array| array.as_any().downcast_ref::<Float32Array>())
        .ok_or_else(|| Error::internal("expected Float32 _distance column in vector results"))?;
    Ok((row_id_array(batch)?, distances))
}

/// Merge parallel candidate arrays from one search, retaining each batch
/// query's top-`k` within half-open `[lower_bound, upper_bound)`.
///
/// All non-empty inputs must share the same `score_domain`. A single-query
/// input belongs to query index `0` when combined with batch inputs.
pub fn merge_vector_candidates(
    inputs: Vec<VectorCandidates>,
    k: usize,
    lower_bound: Option<f32>,
    upper_bound: Option<f32>,
    score_domain: ScoreDomain,
) -> Result<VectorCandidates> {
    let is_batch = inputs.iter().any(|input| input.query_indices.is_some());
    let mut top = VectorTopK::new(k, lower_bound, upper_bound);
    for input in inputs {
        input.validate()?;
        if !input.is_empty() && input.score_domain != score_domain {
            return Err(Error::invalid_input(format!(
                "cannot merge vector candidates across score domains {:?} and {:?}",
                input.score_domain, score_domain
            )));
        }
        let indices = input
            .query_indices
            .into_iter()
            .flatten()
            .chain(std::iter::repeat(0));
        for ((row_id, distance), query_index) in
            input.row_ids.into_iter().zip(input.distances).zip(indices)
        {
            top.push(query_index, row_id, distance);
        }
    }
    Ok(top.finish(is_batch, score_domain))
}

/// Execution contract describing candidate budgets and distance-bound scaling
/// for a vector query.
#[derive(Clone, Debug, PartialEq)]
pub enum VectorScoringMode {
    /// Retrieve a coarse candidate pool in native index units, then re-score
    /// surviving candidates in exact metric units.
    SameColExact {
        coarse_k: usize,
        coarse_lower_bound: Option<f32>,
        coarse_upper_bound: Option<f32>,
        final_lower_bound: Option<f32>,
        final_upper_bound: Option<f32>,
    },
    /// Retain index scores and scale any exact flat scores by `distance_scale`
    /// (and raw index outputs by `output_distance_scale`).
    QuantizedOnly {
        coarse_k: usize,
        distance_scale: f32,
        output_distance_scale: f32,
        index_lower_bound: Option<f32>,
        index_upper_bound: Option<f32>,
    },
    /// Route to the general execution plan before searching segments.
    FallbackRequired { reason: &'static str },
}

/// Classify candidate budgets and distance-bound units for `query` against
/// `target`.
///
/// An L2 or cosine RQ index gets no lower bound when `query` has one of zero or
/// less: its scores are estimates that can be negative, but no exact distance is.
pub fn classify_vector_scoring(
    target: &ResolvedVectorTarget,
    query: &Query,
    has_nearest_refine: bool,
    quantized_refine_factor: Option<u32>,
    has_tail_or_overlay: bool,
) -> Result<VectorScoringMode> {
    if let Some(factor) = quantized_refine_factor {
        if factor != 0 && target.segments.is_empty() {
            return Err(Error::not_supported(
                "quantized refinement requires an IVF_RQ flat, IVF_SQ, or IVF_HNSW_SQ vector index",
            ));
        }
        validate_quantized_refinement(
            query,
            target.segments.iter().map(|segment| &segment.metadata),
            factor,
        )?;
    }
    if query.refine_factor == Some(0) {
        return Err(Error::invalid_input("Refine factor cannot be zero"));
    }
    let Some(coarse_k) = query
        .k
        .checked_mul(query.refine_factor.unwrap_or(1) as usize)
    else {
        return Ok(VectorScoringMode::FallbackRequired {
            reason: "exact refinement candidate count overflows",
        });
    };
    if has_nearest_refine {
        return Ok(VectorScoringMode::FallbackRequired {
            reason: "cross-column exact refinement",
        });
    }
    if quantized_refine_factor.is_some() {
        return Ok(VectorScoringMode::FallbackRequired {
            reason: "quantized refinement",
        });
    }
    let index_types = target
        .segments
        .iter()
        .map(|segment| segment.index.index_type());
    let lower_bound = query
        .lower_bound
        .filter(|_| !rq_ignores_lower_bound(target.index_metric, query.lower_bound, index_types));
    if query.refine_factor.is_some() || has_tail_or_overlay {
        let (coarse_lower_bound, coarse_upper_bound) = ScoreDomain::scale_metric_bounds(
            target.distance_scale,
            lower_bound,
            query.upper_bound,
        )?;
        Ok(VectorScoringMode::SameColExact {
            coarse_k,
            coarse_lower_bound,
            coarse_upper_bound,
            final_lower_bound: query.lower_bound,
            final_upper_bound: query.upper_bound,
        })
    } else {
        let (index_lower_bound, index_upper_bound) = if target.output_distance_scale != 1.0 {
            ScoreDomain::scale_metric_bounds(target.distance_scale, lower_bound, query.upper_bound)?
        } else {
            (lower_bound, query.upper_bound)
        };
        Ok(VectorScoringMode::QuantizedOnly {
            coarse_k,
            distance_scale: target.distance_scale,
            output_distance_scale: target.output_distance_scale,
            index_lower_bound,
            index_upper_bound,
        })
    }
}

fn query_dimension(key: &dyn Array, is_batch: bool, count: usize) -> Result<usize> {
    if count == 0 || (!is_batch && count != 1) || key.is_empty() || !key.len().is_multiple_of(count)
    {
        return Err(Error::invalid_input(format!(
            "cannot split a query key with {} values into {count} vectors (batch: {is_batch})",
            key.len()
        )));
    }
    if key.null_count() != 0 {
        return Err(Error::invalid_input("query vector values must be non-null"));
    }
    i32::try_from(count - 1)
        .map_err(|_| Error::invalid_input("too many batch queries for Int32 query indices"))?;
    Ok(key.len() / count)
}

/// Attach query-local prepared interval membership acceleration to a segment
/// prefilter when supported by `index`.
fn maybe_prepare_segment_membership(
    index: &Arc<dyn lance_index::vector::VectorIndex>,
    partitions: &Arc<UInt32Array>,
    initial_probes: usize,
    query: &Query,
    query_prefilter: &Arc<DatasetPreFilter>,
    segment_prefilter: Arc<dyn PreFilter>,
) -> Arc<dyn PreFilter> {
    if !index.supports_prepared_partition_search()
        || query.k == 0
        || query.refine_factor == Some(0)
        || segment_prefilter.is_empty()
        || segment_prefilter.deletions_only()
        || !segment_prefilter.is_mask_equivalent()
    {
        return segment_prefilter;
    }
    let index = index.clone();
    let partitions = partitions.clone();
    let partition_row_counts = move || {
        (0..initial_probes)
            .map(|idx| index.partition_size(partitions.value(idx) as usize))
            .collect()
    };
    let dataset_filter: Arc<dyn PreFilter> = query_prefilter.clone();
    if Arc::ptr_eq(&dataset_filter, &segment_prefilter) {
        query_prefilter.with_query_membership(segment_prefilter, partition_row_counts)
    } else {
        DatasetPreFilter::with_restricted_membership(segment_prefilter, partition_row_counts)
    }
}

/// Execute a vector search over a single resolved segment on a snapshot without
/// building a DataFusion `ExecutionPlan`.
///
/// The search enforces segment ownership via `prefilter`, short-circuits before
/// loading partitions when the intersected prefilter selects nothing, and
/// applies Lance's adaptive probe policy unless `preselected_partitions` is
/// supplied. When `preselected_partitions` is `Some`, it must provide one
/// `(partition_ids, centroid_distances)` pair per query (`len() == query_count`)
/// so batch queries never reuse another query's centroid distances.
///
/// Distance bounds in `query` must be expressed in the segment's native index
/// units (`ResolvedVectorTarget::distance_scale`). Set `query.k` to the desired
/// candidate budget and clear `query.refine_factor` when the budget already
/// includes refinement over-fetching.
#[allow(clippy::too_many_arguments)]
pub async fn search_vector_segment(
    segment: &ResolvedVectorSegment,
    query: &Query,
    is_batch: bool,
    query_count: usize,
    preselected_partitions: Option<&[(&[u32], &[f32])]>,
    prefilter: &VectorPreFilter,
    metrics: Arc<dyn MetricsCollector>,
) -> Result<VectorCandidates> {
    let segment_prefilter = intersect_segment_ownership(prefilter, segment)?;
    let dim = query_dimension(query.key.as_ref(), is_batch, query_count)?;
    let k = query
        .k
        .checked_mul(query.refine_factor.unwrap_or(1) as usize)
        .filter(|_| query.refine_factor != Some(0))
        .ok_or_else(|| Error::invalid_input("invalid vector refinement candidate count"))?;
    let index = &segment.index;
    let metric = index.metric_type();
    let (scale, _) =
        vector_index_distance_scales(metric, [segment.index.index_type()], [&segment.metadata]);
    let score_domain = ScoreDomain::IndexScaledDistance { metric, scale };

    if let Some(selections) = preselected_partitions {
        if selections.len() != query_count {
            return Err(Error::invalid_input(format!(
                "preselected partitions count ({}) must match query_count ({query_count}) for segment {}",
                selections.len(),
                segment.metadata.uuid
            )));
        }
        for (partitions, distances) in selections {
            if partitions.len() != distances.len()
                || partitions
                    .iter()
                    .any(|&part| part as usize >= index.total_partitions())
            {
                return Err(Error::invalid_input(format!(
                    "invalid preselected partitions for segment {}",
                    segment.metadata.uuid
                )));
            }
        }
    }
    if k == 0
        || preselected_partitions.is_some_and(|selections| {
            selections
                .iter()
                .all(|(partitions, _)| partitions.is_empty())
        })
    {
        return Ok(VectorCandidates::empty(is_batch, score_domain));
    }

    // Wait on the intersected segment prefilter before touching centroids or
    // posting partitions so an empty allow-list or disjoint segment ownership
    // short-circuits with zero partition loads.
    segment_prefilter.wait_for_ready().await?;
    if segment_prefilter.selects_nothing() {
        return Ok(VectorCandidates::empty(is_batch, score_domain));
    }

    // A zero vector has no cosine distance to any row, so it has no candidates.
    let is_zero = |idx: usize| {
        metric == DistanceType::Cosine && has_zero_norm(&query.key.slice(idx * dim, dim))
    };
    if (0..query_count).all(is_zero) {
        return Ok(VectorCandidates::empty(is_batch, score_domain));
    }

    let mut query = query.clone();
    query.metric_type = Some(metric);
    query.k = k;
    query.refine_factor = None;

    let mut top = VectorTopK::new(k, query.lower_bound, query.upper_bound);
    if is_batch && index.supports_batch_partition_search() {
        let normalized =
            normalize_batch_query_for_index(index.as_ref(), query.clone(), query_count, dim)?;
        let mut rankings = Vec::with_capacity(query_count);
        for query_index in 0..query_count {
            if is_zero(query_index) {
                let ids = Arc::new(UInt32Array::from(Vec::<u32>::new()));
                let distances = Arc::new(Float32Array::from(Vec::<f32>::new()));
                rankings.push((ids, distances, 0, 0));
                continue;
            }
            let mut single = normalized.clone();
            single.key = normalized.key.slice(query_index * dim, dim);
            let (partitions, distances, initial, maximum) = match preselected_partitions {
                Some(selections) => {
                    let (partitions, distances) = selections[query_index];
                    (
                        UInt32Array::from(partitions.to_vec()),
                        Float32Array::from(distances.to_vec()),
                        partitions.len(),
                        partitions.len(),
                    )
                }
                None => {
                    let (partitions, distances) =
                        find_partitions_on_cpu(index.clone(), single.clone()).await?;
                    apply_auto_probe_policy(
                        &mut single,
                        index.as_ref(),
                        prefilter.filter.as_ref(),
                        segment_prefilter.as_ref(),
                        distances.values(),
                    )
                    .await?;
                    let maximum = single
                        .maximum_nprobes
                        .unwrap_or(partitions.len())
                        .min(partitions.len());
                    let initial = single.minimum_nprobes.min(maximum);
                    (partitions, distances, initial, maximum)
                }
            };
            rankings.push((Arc::new(partitions), Arc::new(distances), initial, maximum));
        }
        let (partitions, distances): (Vec<_>, Vec<_>) = rankings
            .iter()
            .map(|(ids, distances, initial, _)| {
                (
                    Arc::new(ids.slice(0, *initial)),
                    Arc::new(distances.slice(0, *initial)),
                )
            })
            .unzip();
        let batches = index
            .clone()
            .search_partitions_batch(
                normalized.clone(),
                partitions,
                distances,
                segment_prefilter.clone(),
                metrics.clone(),
            )
            .await?;
        for (idx, (batch, (ids, distances, initial, maximum))) in
            batches.into_iter().zip(rankings).enumerate()
        {
            top.extend_batch(&batch, idx as i32, 1.0)?;
            let mut single = normalized.clone();
            single.key = normalized.key.slice(idx * dim, dim);
            for partition in initial..maximum {
                if top.query_len(idx as i32) >= k || segment_prefilter.selects_nothing() {
                    break;
                }
                let mut batches = index
                    .clone()
                    .search_partitions(
                        single.clone(),
                        ids.clone(),
                        distances.clone(),
                        partition,
                        partition + 1,
                        segment_prefilter.clone(),
                        None,
                        metrics.clone(),
                    )
                    .await?;
                while let Some(batch) = batches.try_next().await? {
                    top.extend_batch(&batch, idx as i32, 1.0)?;
                }
            }
        }
    } else {
        for idx in 0..query_count {
            if is_zero(idx) {
                continue;
            }
            let mut single = query.clone();
            single.key = query.key.slice(idx * dim, dim);
            single = normalize_query_for_index(index.as_ref(), single)?;
            let (partitions, distances, initial, maximum) = match preselected_partitions {
                Some(selections) => {
                    let (partitions, distances) = selections[idx];
                    (
                        Arc::new(UInt32Array::from(partitions.to_vec())),
                        Arc::new(Float32Array::from(distances.to_vec())),
                        partitions.len(),
                        partitions.len(),
                    )
                }
                None => {
                    let (partitions, distances) =
                        find_partitions_on_cpu(index.clone(), single.clone()).await?;
                    apply_auto_probe_policy(
                        &mut single,
                        index.as_ref(),
                        prefilter.filter.as_ref(),
                        segment_prefilter.as_ref(),
                        distances.values(),
                    )
                    .await?;
                    let maximum = single
                        .maximum_nprobes
                        .unwrap_or(partitions.len())
                        .min(partitions.len());
                    let initial = single.minimum_nprobes.min(maximum);
                    (Arc::new(partitions), Arc::new(distances), initial, maximum)
                }
            };
            let prepared_prefilter = maybe_prepare_segment_membership(
                index,
                &partitions,
                initial,
                &single,
                &prefilter.filter,
                segment_prefilter.clone(),
            );
            if initial > 0 {
                let mut batches = index
                    .clone()
                    .search_partitions(
                        single.clone(),
                        partitions.clone(),
                        distances.clone(),
                        0,
                        initial,
                        prepared_prefilter.clone(),
                        None,
                        metrics.clone(),
                    )
                    .await?;
                while let Some(batch) = batches.try_next().await? {
                    top.extend_batch(&batch, idx as i32, 1.0)?;
                }
            }
            for partition in initial..maximum {
                if top.query_len(idx as i32) >= k || prepared_prefilter.selects_nothing() {
                    break;
                }
                let mut batches = index
                    .clone()
                    .search_partitions(
                        single.clone(),
                        partitions.clone(),
                        distances.clone(),
                        partition,
                        partition + 1,
                        prepared_prefilter.clone(),
                        None,
                        metrics.clone(),
                    )
                    .await?;
                while let Some(batch) = batches.try_next().await? {
                    top.extend_batch(&batch, idx as i32, 1.0)?;
                }
            }
        }
    }

    let mut candidates = top.finish(is_batch, score_domain);
    // An address-domain segment ranks and reports the identifier its
    // partitions store, exactly as `ANNIvfSubIndexExec` does, so the surviving
    // top-k is translated here rather than the whole search being kept in the
    // row-id domain. Everything this kernel hands back -- the take in
    // `refine_vector_candidates`, the merge with flat results, the caller's
    // own row ids -- is keyed by row id.
    if let Some(lookup) = vector_segments_row_addr_to_row_id(
        &segment.dataset,
        std::slice::from_ref(&segment.metadata),
    )
    .await?
    {
        candidates.translate_row_addrs_to_row_ids(lookup.as_ref());
    }
    Ok(candidates)
}

/// Re-score vector candidates against current stored vectors on `dataset`.
///
/// Fetches every unique candidate row ID in a single physical take and matches
/// surviving rows by `_rowid` so deleted or absent stable row IDs are omitted
/// cleanly. Candidates with non-finite distances are omitted before ranking.
/// Supports both shard-local single-pass refinement (pass final `k`
/// and bounds) and Mode A owner-local refinement (pass `k = candidates.len()`,
/// `lower_bound = None`, `upper_bound = None` so the caller can apply global
/// bounds across owners).
#[allow(clippy::too_many_arguments)]
pub async fn refine_vector_candidates(
    dataset: &Dataset,
    column: &str,
    metric: DistanceType,
    query_vectors: &dyn Array,
    is_batch: bool,
    candidates: VectorCandidates,
    k: usize,
    lower_bound: Option<f32>,
    upper_bound: Option<f32>,
    io_stats: Option<Arc<dyn IoStatsRecorder>>,
) -> Result<VectorCandidates> {
    candidates.validate()?;
    let dim = exact_vector_dimension(dataset, column, metric)?;
    if query_vectors.null_count() != 0 {
        return Err(Error::invalid_input("query vector values must be non-null"));
    }
    if query_vectors.is_empty()
        || !query_vectors.len().is_multiple_of(dim)
        || (!is_batch && query_vectors.len() != dim)
        || candidates.query_indices.is_some() != is_batch
    {
        return Err(Error::invalid_input(
            "query vectors and candidates do not agree on batch shape",
        ));
    }
    let score_domain = ScoreDomain::ExactDistance { metric };
    let mut query_rows = BTreeMap::<i32, HashSet<u64>>::new();
    let mut row_ids = HashSet::with_capacity(candidates.row_ids.len());
    for (idx, row_id) in candidates.row_ids.into_iter().enumerate() {
        let query_index = candidates
            .query_indices
            .as_ref()
            .map_or(0, |indices| indices[idx]);
        if query_index < 0 || query_index as usize >= query_vectors.len() / dim {
            return Err(Error::invalid_input(format!(
                "invalid candidate query index {query_index}"
            )));
        }
        query_rows.entry(query_index).or_default().insert(row_id);
        row_ids.insert(row_id);
    }
    if k == 0 || row_ids.is_empty() {
        return Ok(VectorCandidates::empty(is_batch, score_domain));
    }
    let mut row_ids: Vec<_> = row_ids.into_iter().collect();
    row_ids.sort_unstable();
    let projection = Arc::new(dataset.clone())
        .empty_projection()
        .with_row_id()
        .union_column(column, OnMissing::Error)?;
    let Some(batch) = take_physical(
        dataset,
        TakeSelection::RowIds(&row_ids),
        &projection,
        false,
        TakeOptions::default(),
        io_stats,
    )
    .await?
    else {
        return Ok(VectorCandidates::empty(is_batch, score_domain));
    };
    let offsets: HashMap<_, _> = row_id_array(&batch)?
        .iter()
        .enumerate()
        .filter_map(|(idx, id)| id.map(|id| (id, idx as u64)))
        .collect();
    let key = make_array(query_vectors.to_data());
    let mut top = VectorTopK::new(k, lower_bound, upper_bound);
    for (query_index, rows) in query_rows {
        let selected_offsets: Vec<u64> = rows
            .iter()
            .filter_map(|id| offsets.get(id).copied())
            .collect();
        if selected_offsets.is_empty() {
            continue;
        }
        let selected = UInt64Array::from(selected_offsets);
        let selected = arrow_select::take::take_record_batch(&batch, &selected)?;
        let distances = compute_distance(
            key.slice(query_index as usize * dim, dim),
            metric,
            column,
            selected,
        )
        .await?;
        let (row_ids, distances) = scored_columns(&distances)?;
        for (row_id, distance) in row_ids.iter().zip(distances.iter()) {
            if let (Some(row_id), Some(distance)) = (row_id, distance)
                && distance.is_finite()
            {
                top.push(query_index, row_id, distance);
            }
        }
    }
    Ok(top.finish(is_batch, score_domain))
}

fn exact_vector_dimension(dataset: &Dataset, column: &str, metric: DistanceType) -> Result<usize> {
    let (vector_type, element_type) = get_vector_type(dataset.schema(), column)?;
    if !matches!(vector_type, DataType::FixedSizeList(_, _)) {
        return Err(Error::not_supported(
            "snapshot-bound exact vector search requires fixed-size list vectors",
        ));
    }
    validate_distance_type_for(metric, &element_type)?;
    get_vector_dim(dataset.schema(), column)
}

/// Score current vectors from uncovered fragments and stale overlay physical
/// addresses without building a DataFusion `ExecutionPlan`.
///
/// `mask`, when supplied, carries its explicit [`MaskDomain`] so callers can
/// pass either physical row-address masks from exact scalar index evaluation or
/// logical row-ID masks without manual translation. Emitted candidates always
/// carry logical row IDs (`MaskDomain::RowId`).
///
/// Use `distance_scale = 1.0` for exact distances or the target's
/// `distance_scale` when merging with retained index-scaled distances. Bounds
/// in `query` are interpreted in the output scale.
#[allow(clippy::too_many_arguments)]
pub async fn flat_search_fragments(
    dataset: &Dataset,
    fragments: &[Fragment],
    stale_overlay_addrs: Option<&RowAddrTreeMap>,
    query: &Query,
    is_batch: bool,
    query_count: usize,
    distance_scale: f32,
    mask: Option<(&RowAddrMask, MaskDomain)>,
    io_stats: Option<Arc<dyn IoStatsRecorder>>,
) -> Result<VectorCandidates> {
    let metric = query.metric_type.ok_or_else(|| {
        Error::invalid_input("flat vector search requires a resolved distance metric")
    })?;
    let dim = query_dimension(query.key.as_ref(), is_batch, query_count)?;
    if dim != exact_vector_dimension(dataset, &query.column, metric)? {
        return Err(Error::invalid_input(
            "query dimension does not match the vector column",
        ));
    }
    if !distance_scale.is_finite() || distance_scale <= 0.0 {
        return Err(Error::invalid_input(format!(
            "invalid flat distance scale {distance_scale}"
        )));
    }
    let score_domain = if distance_scale == 1.0 {
        ScoreDomain::ExactDistance { metric }
    } else {
        ScoreDomain::IndexScaledDistance {
            metric,
            scale: distance_scale,
        }
    };
    let mut top = VectorTopK::new(query.k, query.lower_bound, query.upper_bound);
    if query.k == 0 {
        return Ok(top.finish(is_batch, score_domain));
    }
    if let Some((filter_mask, _)) = mask
        && matches!(filter_mask, RowAddrMask::AllowList(rows) if rows.is_empty())
    {
        return Ok(top.finish(is_batch, score_domain));
    }
    let filter_by_row_addr =
        matches!(mask, Some((_, MaskDomain::RowAddress))) && dataset.manifest.uses_stable_row_ids();
    let schema = dataset.schema().project(&[&query.column])?;
    let store = &dataset.table_state.storage;
    let config = SchedulerConfig::max_bandwidth(store);
    let read_config = FragReadConfig::default()
        .with_row_id(true)
        .with_row_address(filter_by_row_addr)
        .with_base_schedulers(BaseSchedulers::new(config.io_buffer_size_bytes))
        .with_scan_scheduler(ScanScheduler::new(store.clone(), config));
    let table = dataset.table_view().to_table();
    let covered: HashSet<u32> = fragments
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    for fragment in fragments {
        let loaded = table.load_file_fragment(fragment.id as usize).await?;
        let fragment = loaded.ok_or_else(|| {
            Error::invalid_input(format!(
                "fragment {} is absent from the snapshot",
                fragment.id
            ))
        })?;
        let mut reader = fragment.open(&schema, read_config.clone()).await?;
        if let Some(stats) = io_stats.clone() {
            reader = reader.with_io_stats(stats);
        }
        let mut batches = reader.read_all(8192).await?.buffered(2);
        while let Some(batch) = batches.try_next().await? {
            score_flat_batch(
                batch,
                query,
                dim,
                query_count,
                metric,
                distance_scale,
                mask.map(|(m, _)| (m, filter_by_row_addr)),
                &mut top,
            )
            .await?;
        }
    }
    if let Some(stale) = stale_overlay_addrs {
        let mut projection = Arc::new(dataset.clone())
            .empty_projection()
            .with_row_id()
            .union_column(&query.column, OnMissing::Error)?;
        if filter_by_row_addr {
            projection = projection.with_row_addr();
        }
        let mut addresses = stale
            .row_addrs()
            .ok_or_else(|| {
                Error::invalid_input("overlay replay requires an explicit address selection")
            })?
            .filter(|address| !covered.contains(&address.fragment_id()))
            .map(u64::from);
        loop {
            let addresses = addresses.by_ref().take(8192).collect::<Vec<_>>();
            if addresses.is_empty() {
                break;
            }
            if let Some(batch) = take_physical(
                dataset,
                TakeSelection::RowAddresses(&addresses),
                &projection,
                false,
                TakeOptions::default(),
                io_stats.clone(),
            )
            .await?
            {
                score_flat_batch(
                    batch,
                    query,
                    dim,
                    query_count,
                    metric,
                    distance_scale,
                    mask.map(|(m, _)| (m, filter_by_row_addr)),
                    &mut top,
                )
                .await?;
            }
        }
    }
    Ok(top.finish(is_batch, score_domain))
}

#[allow(clippy::too_many_arguments)]
async fn score_flat_batch(
    mut batch: RecordBatch,
    query: &Query,
    dim: usize,
    query_count: usize,
    metric: DistanceType,
    scale: f32,
    mask: Option<(&RowAddrMask, bool)>,
    top: &mut VectorTopK,
) -> Result<()> {
    if let Some((mask, filter_by_row_addr)) = mask {
        let filter_col = if filter_by_row_addr {
            batch
                .column_by_name(ROW_ADDR)
                .and_then(|array| array.as_any().downcast_ref::<UInt64Array>())
                .ok_or_else(|| Error::internal("flat vector batch missing UInt64 _rowaddr"))?
        } else {
            row_id_array(&batch)?
        };
        let selection = arrow_array::BooleanArray::from_iter(
            filter_col.iter().map(|id| id.map(|id| mask.selected(id))),
        );
        batch = arrow_select::filter::filter_record_batch(&batch, &selection)?;
    }
    if batch.num_rows() == 0 {
        return Ok(());
    }
    for query_index in 0..query_count {
        let distances = compute_distance(
            query.key.slice(query_index * dim, dim),
            metric,
            &query.column,
            batch.clone(),
        )
        .await?;
        top.extend_batch(&distances, query_index as i32, scale)?;
    }
    Ok(())
}
