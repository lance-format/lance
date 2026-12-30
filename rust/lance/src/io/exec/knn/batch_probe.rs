// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Adaptive nprobes for the shared-scan batch IVF search ([`super::ANNIvfBatchExec`]).
//!
//! The single-query path ([`super::ANNIvfSubIndexExec`]) probes adaptively:
//!
//! 1. every delta ranks the partitions and [`AutoProbePolicy`] raises the
//!    initial budget (`minimum_nprobes`) from the centroid distances, and
//!    [`FilteredProbeBudget`] raises it further when a prefilter passes few rows;
//! 2. the *early* search probes that budget in every delta;
//! 3. once all deltas finish, a query that found fewer than `k` rows either
//!    returns the unseen prefilter rows directly (when fewer than `k` rows can
//!    match at all) or runs a *late* search that probes further partitions in
//!    rank order, one at a time, until it has found `min(k, rows allowed by the
//!    prefilter)` rows or reaches `maximum_nprobes`.
//!
//! This module reproduces those rules for a batch of queries while sharing the
//! partition loads across queries. The early search is one shared scan per
//! delta. The late search runs in rounds: each still-active query contributes
//! its next few partitions (a *wave*), every distinct partition in the round is
//! loaded once, and each query then consumes its wave in rank order and stops
//! at the same partition a sequential single-delta search would stop at. Rows
//! from partitions after that cut are discarded. With multiple deltas, results
//! are consumed round-robin rather than following the single-query path's
//! nondeterministic completion order. The wave width doubles per round, subject
//! to a strict total probe cap across all queries and deltas. Rounds admit whole
//! queries, so a query's rows do not depend on the rest of the batch unless its
//! own waves exceed the cap.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::datatypes::{Float32Type, UInt64Type};
use arrow_array::{Array, ArrayRef, Float32Array, RecordBatch, UInt32Array, cast::AsArray};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::memory_pool::{MemoryPool, MemoryReservation};
use futures::future::BoxFuture;
use lance_core::ROW_ID;
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_index::metrics::MetricsCollector;
use lance_index::prefilter::PreFilter;
use lance_index::scalar::minhash_lsh::{MinHashHit, TopHits};
use lance_index::vector::graph::OrderedFloat;
use lance_index::vector::{DIST_COL, Query, VectorIndex};
use lance_linalg::distance::DistanceType;
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::adaptive_probe::{AutoProbePolicy, FilteredProbeBudget};
use super::direct_take::{
    DirectTakeCandidate, IvfGuaranteedWork, SegmentProbes, execute_direct_take,
    try_reserve_direct_take_memory,
};
use super::{
    AnnIndexMetrics, LateSearchBudget, ResultRestriction, SegmentFilter, UnseenRowSource,
    index_widens_query, normalize_batch_query_for_index, restrict_to_segment,
    retain_rows_with_vectors, segment_owns_rows,
};
use crate::Dataset;
use crate::index::prefilter::DatasetPreFilter;
use crate::index::vector::ivf::search_memory::{
    PartitionSearchMemory, SegmentSearchMemory, with_search_memory,
};

/// The most memory that a batch uses to keep the partition rankings of several segments
/// while its queries compare the work of all segments with a direct take.
#[cfg(not(test))]
const MAX_HELD_RANKING_BYTES: usize = 64 * 1024 * 1024;
/// Smaller threshold for unit tests, which keeps the first of two segments only.
#[cfg(test)]
const MAX_HELD_RANKING_BYTES: usize = 4 * 1024;

/// One query's probe plan against one index delta.
pub(super) struct QueryProbePlan {
    /// Partition ids ranked by centroid distance (at most `maximum_nprobes`).
    partitions: Arc<UInt32Array>,
    /// Query-to-centroid distance for each entry of `partitions`.
    q_c_dists: Arc<Float32Array>,
    /// Number of leading partitions probed by the early search.
    early_end: usize,
    /// Exclusive end of the late-search range `[early_end, late_end)`. Equal to
    /// `early_end` when late search cannot expand the probe set.
    late_end: usize,
}

impl QueryProbePlan {
    pub(super) fn early_partitions(&self) -> (Arc<UInt32Array>, Arc<Float32Array>) {
        (
            Arc::new(self.partitions.slice(0, self.early_end)),
            Arc::new(self.q_c_dists.slice(0, self.early_end)),
        )
    }

    fn has_late_range(&self) -> bool {
        self.late_end > self.early_end
    }

    /// Free the ranking once late search cannot read it. Replacing the arrays
    /// rather than slicing them matters: a slice keeps the whole buffer alive.
    fn release(&mut self) {
        self.partitions = Arc::new(UInt32Array::from(Vec::<u32>::new()));
        self.q_c_dists = Arc::new(Float32Array::from(Vec::<f32>::new()));
        self.early_end = 0;
        self.late_end = 0;
    }
}

/// The batch query as the segments of an index search it.
///
/// A normalized query is as large as the batch, so the segments that need the same
/// vectors share one copy, however many of them are searched or wait for late search.
pub(super) struct SegmentQueries {
    query: Query,
    query_count: usize,
    /// The metric and the widening that each copy is for.
    shared: Vec<((DistanceType, bool), Query)>,
}

impl SegmentQueries {
    pub(super) fn new(query: Query, query_count: usize) -> Self {
        Self {
            query,
            query_count,
            shared: Vec::new(),
        }
    }

    /// Each query vector normalized independently (cosine only) for `index`, see
    /// [`normalize_batch_query_for_index`].
    pub(super) fn for_index(&mut self, index: &dyn VectorIndex) -> DataFusionResult<Query> {
        let form = (index.metric_type(), index_widens_query(index, &self.query));
        if let Some((_, query)) = self.shared.iter().find(|(shared, _)| *shared == form) {
            return Ok(query.clone());
        }
        let dim = self.query.key.len() / self.query_count;
        let query =
            normalize_batch_query_for_index(index, self.query.clone(), self.query_count, dim)?;
        self.shared.push((form, query.clone()));
        Ok(query)
    }
}

/// A searched index delta: the opened index, the batch query normalized for
/// it, one probe plan per query (in query order), and its segment ownership.
pub(super) struct BatchDelta {
    pub(super) memory: Option<SegmentSearchMemory>,
    pub(super) index: Arc<dyn VectorIndex>,
    pub(super) query: Query,
    pub(super) plans: Vec<QueryProbePlan>,
    pub(super) filter: SegmentFilter,
}

impl BatchDelta {
    /// Load the filter of one opened segment and rank its partitions for every vector of
    /// the batch `query`, which is normalized for `index`.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn plan(
        dataset: &Arc<Dataset>,
        segment: &IndexMetadata,
        index: Arc<dyn VectorIndex>,
        query: Query,
        query_count: usize,
        prefilter: &Arc<DatasetPreFilter>,
        restriction: ResultRestriction,
        memory: Option<Arc<PartitionSearchMemory>>,
    ) -> DataFusionResult<Self> {
        let filter = SegmentFilter::load(dataset, segment, prefilter.clone(), restriction).await?;
        let mut delta = Self {
            memory: memory.map(|pool| SegmentSearchMemory::new(pool, &index)),
            index,
            query,
            plans: Vec::new(),
            filter,
        };
        delta.rank_partitions(query_count, prefilter).await?;
        Ok(delta)
    }

    async fn rank_partitions(
        &mut self,
        query_count: usize,
        prefilter: &Arc<DatasetPreFilter>,
    ) -> DataFusionResult<()> {
        self.plans = plan_batch_probes(
            self.index.clone(),
            self.query.clone(),
            query_count,
            self.query.key.len() / query_count,
            prefilter.as_ref(),
            self.filter.prefilter.as_ref(),
        )
        .await?;
        Ok(())
    }

    fn ranking_bytes(&self) -> usize {
        self.plans
            .iter()
            .map(|plan| {
                plan.partitions.get_array_memory_size() + plan.q_c_dists.get_array_memory_size()
            })
            .sum()
    }

    /// Release the rankings late search will not read and return whether any
    /// query still joins this delta's late search.
    ///
    /// A query that already holds `budget` candidates (`k`, or fewer when the
    /// prefilter allows fewer rows) never probes further, so its ranking can go.
    /// Adaptive rankings cover every partition, so releasing them between early
    /// scans keeps the batch from holding a full ranking for every query of every
    /// delta until the early-search barrier.
    pub(super) fn retain_late_work(
        &mut self,
        candidates: &[TopHits],
        k: usize,
        budget: usize,
    ) -> bool {
        for (plan, hits) in self.plans.iter_mut().zip(candidates) {
            let found = k - hits.missing();
            if !plan.partitions.is_empty() && (found >= budget || !plan.has_late_range()) {
                plan.release();
            }
        }
        (0..self.plans.len()).any(|query_index| self.joins_late_search(query_index))
    }

    /// Whether any query probes this delta in its early search.
    pub(super) fn has_early_work(&self) -> bool {
        self.plans.iter().any(|plan| plan.early_end > 0)
    }

    /// Whether this delta joins query `query_index`'s late search. Like the
    /// single-query path, a segment that can produce no row is skipped rather than
    /// probed to `maximum_nprobes`: either its fragments all moved to newer deltas,
    /// or its own prefilter selects nothing (counted in `segments_skipped` once its
    /// early search has made the prefilter ready).
    fn joins_late_search(&self, query_index: usize) -> bool {
        self.plans[query_index].has_late_range()
            && !self.filter.prefilter.selects_nothing()
            && segment_owns_rows(self.filter.result_mask.as_deref())
    }
}

/// The queries of a batch that score the rows a filter leaves instead of searching the
/// index, see [`super::direct_take`].
///
/// Each query decides as it would alone, so its rows do not depend on the rest of the
/// batch. The queries share one read of the rows.
pub(super) struct BatchDirectTake {
    candidate: DirectTakeCandidate,
    /// Any one segment, for the metric and the distance scale that all of them share.
    segment: (Uuid, Arc<dyn VectorIndex>),
    /// Per query, the guaranteed probes of the segments planned so far.
    work: Vec<IvfGuaranteedWork>,
    is_chosen: Vec<bool>,
    memory_pool: Arc<dyn MemoryPool>,
    /// Memory for the rows, held from the first choice on.
    reservation: Option<MemoryReservation>,
}

impl BatchDirectTake {
    pub(super) fn new(
        candidate: DirectTakeCandidate,
        segment: (Uuid, Arc<dyn VectorIndex>),
        query_count: usize,
        memory_pool: Arc<dyn MemoryPool>,
    ) -> Self {
        Self {
            candidate,
            segment,
            work: vec![IvfGuaranteedWork::default(); query_count],
            is_chosen: vec![false; query_count],
            memory_pool,
            reservation: None,
        }
    }

    /// Plan the deltas of `planning` and choose the queries whose early search of them, and
    /// of the deltas before them, costs clearly more than the rows. They no longer probe
    /// any of these deltas.
    ///
    /// The comparison needs all deltas but only a few numbers of each, so beyond
    /// [`MAX_HELD_RANKING_BYTES`] a delta is returned without its ranking, for
    /// [`Self::rank_again`].
    pub(super) async fn choose_before_early_search(
        &mut self,
        planning: Vec<BoxFuture<'_, DataFusionResult<BatchDelta>>>,
    ) -> DataFusionResult<Vec<BatchDelta>> {
        let is_only_delta = planning.len() == 1;
        let mut deltas = Vec::with_capacity(planning.len());
        let mut held_bytes = 0;
        for delta in planning {
            let mut delta = delta.await?;
            self.add_early_search(&delta).await?;
            let ranking_bytes = delta.ranking_bytes();
            if is_only_delta || held_bytes + ranking_bytes <= MAX_HELD_RANKING_BYTES {
                held_bytes += ranking_bytes;
            } else {
                delta.plans = Vec::new();
            }
            deltas.push(delta);
        }
        for query_index in 0..self.work.len() {
            if self.candidate.beats_initial_search(&self.work[query_index]) {
                self.choose(query_index);
            }
        }
        self.release_chosen(&mut deltas);
        Ok(deltas)
    }

    async fn add_early_search(&mut self, delta: &BatchDelta) -> DataFusionResult<()> {
        delta.filter.prefilter.wait_for_ready().await?;
        if delta.filter.prefilter.selects_nothing() {
            return Ok(());
        }
        let mut segment = SegmentProbes::new(delta.index.as_ref());
        for (plan, work) in delta.plans.iter().zip(&mut self.work) {
            let partitions = &plan.partitions.values()[..plan.early_end];
            work.add_probes(&mut segment, partitions).await;
        }
        Ok(())
    }

    /// Restore the ranking of a delta that [`Self::choose_before_early_search`] returned
    /// without it, if any query still probes the delta.
    pub(super) async fn rank_again(
        &self,
        mut delta: BatchDelta,
        prefilter: &Arc<DatasetPreFilter>,
    ) -> DataFusionResult<BatchDelta> {
        if delta.plans.is_empty() && self.is_chosen.contains(&false) {
            delta
                .rank_partitions(self.is_chosen.len(), prefilter)
                .await?;
            self.release_chosen(std::slice::from_mut(&mut delta));
        }
        Ok(delta)
    }

    /// Choose the queries that are short of rows and whose late search is expected to
    /// cost clearly more than all rows.
    pub(super) async fn choose_before_late_search(
        &mut self,
        deltas: &mut Vec<BatchDelta>,
        candidates: &[TopHits],
        k: usize,
    ) {
        let stop_at = self.candidate.rows.min(k);
        let mut segments = deltas
            .iter()
            .map(|delta| SegmentProbes::new(delta.index.as_ref()))
            .collect::<Vec<_>>();
        for (query_index, hits) in candidates.iter().enumerate() {
            let found = k - hits.missing();
            if self.is_chosen[query_index] || found >= stop_at {
                continue;
            }
            let mut expected_work = IvfGuaranteedWork::default();
            for (delta, segment) in deltas.iter().zip(&mut segments) {
                if !delta.joins_late_search(query_index) {
                    continue;
                }
                let plan = &delta.plans[query_index];
                let horizon = self
                    .candidate
                    .late_search_horizon(stop_at - found, found, plan.partitions.len())
                    .min(plan.late_end - plan.early_end);
                let partitions = &plan.partitions.values()[plan.early_end..][..horizon];
                expected_work.add_probes(segment, partitions).await;
            }
            if self.candidate.beats_late_search(&expected_work) {
                self.choose(query_index);
            }
        }
        self.release_chosen(deltas);
        deltas.retain(|delta| {
            (0..delta.plans.len()).any(|query_index| delta.joins_late_search(query_index))
        });
    }

    /// Without memory for the rows, the query searches the index.
    fn choose(&mut self, query_index: usize) {
        if self.reservation.is_none() {
            self.reservation =
                try_reserve_direct_take_memory(&self.memory_pool, self.candidate.io.take_bytes);
        }
        self.is_chosen[query_index] = self.reservation.is_some();
    }

    fn release_chosen(&self, deltas: &mut [BatchDelta]) {
        for delta in deltas {
            for (plan, is_chosen) in delta.plans.iter_mut().zip(&self.is_chosen) {
                if *is_chosen {
                    plan.release();
                }
            }
        }
    }

    /// Replace the candidates of the chosen queries by the best of all allowed rows.
    pub(super) async fn execute(
        self,
        dataset: Arc<Dataset>,
        indices: &[IndexMetadata],
        query: &Query,
        metrics: &AnnIndexMetrics,
        address_domain: bool,
        candidates: &mut [TopHits],
    ) -> DataFusionResult<()> {
        let Some(reservation) = self.reservation else {
            return Ok(());
        };
        let dim = query.key.len() / candidates.len();
        let chosen = (0..candidates.len())
            .filter(|&query_index| self.is_chosen[query_index])
            .collect::<Vec<_>>();
        let keys = chosen
            .iter()
            .map(|&query_index| query.key.slice(query_index * dim, dim))
            .collect();
        let batches = execute_direct_take(
            dataset,
            indices,
            &[self.segment],
            query,
            keys,
            &self.candidate.mask,
            metrics,
            reservation,
            address_domain,
        )
        .await?;
        for (query_index, batch) in chosen.into_iter().zip(batches) {
            candidates[query_index] = TopHits::new(query.k);
            append_candidates(&batch, &mut candidates[query_index])?;
        }
        Ok(())
    }
}

/// Rank every query of a batch against the IVF centroids of `index` and apply
/// the same initial-budget policy the single-query path applies per delta.
///
/// `query.key` holds `query_count` vectors of width `dim`, already normalized
/// for `index`. Ranking and applying the policy are pure CPU work that the
/// batch width multiplies, so that loop runs as one `spawn_cpu` job.
pub(super) async fn plan_batch_probes(
    index: Arc<dyn VectorIndex>,
    query: Query,
    query_count: usize,
    dim: usize,
    prefilter: &dyn PreFilter,
    segment_prefilter: &dyn PreFilter,
) -> DataFusionResult<Vec<QueryProbePlan>> {
    // The policy depends on k, the probe bounds, search effort and the metric,
    // which every query of the batch shares, not on the vector. It reads
    // environment overrides, so it is selected here rather than on the CPU pool.
    let policy =
        AutoProbePolicy::from_env(&query, index.as_ref(), prefilter, segment_prefilter).await?;
    let filtered_budget = FilteredProbeBudget::from_prefilter(
        &query,
        index.as_ref(),
        Some(index.num_rows()),
        prefilter,
        segment_prefilter,
    )
    .await?;
    let total_work = query_count
        .saturating_mul(index.total_partitions())
        .saturating_mul(dim);
    let max_tasks = lance_core::utils::tokio::get_num_compute_intensive_cpus().max(1);
    let task_count = if query_count >= 4 && total_work > 262_144 && max_tasks > 1 {
        query_count.min(max_tasks)
    } else {
        1
    };

    let plan_range = move |index: Arc<dyn VectorIndex>,
                           query: Query,
                           start: usize,
                           end: usize|
          -> DataFusionResult<Vec<QueryProbePlan>> {
        let metric = index.metric_type();
        let mut plans = Vec::with_capacity(end - start);
        for query_index in start..end {
            let mut single_query = query.clone();
            single_query.key = query.key.slice(query_index * dim, dim);
            // The scanner rejects `nprobes(0)` for the batch path (the single-query
            // path probes nothing for it), so the budget is always positive here.
            debug_assert!(
                single_query.minimum_nprobes > 0,
                "batch node reached with minimum_nprobes == 0; the scanner gate should have fallen back"
            );
            let (partitions, q_c_dists) = index.find_partitions(&single_query).map_err(|e| {
                DataFusionError::Execution(format!("Failed to find partitions: {e}"))
            })?;
            policy.apply(&mut single_query, q_c_dists.values(), metric);
            if let Some(budget) = &filtered_budget {
                budget.apply(&mut single_query, q_c_dists.values(), metric);
            }

            // Same clamps as the single-query early and late searches.
            let available = partitions.len();
            let early_end = single_query.minimum_nprobes.min(available);
            let late_end = single_query
                .maximum_nprobes
                .unwrap_or(available)
                .min(available)
                .max(early_end);
            plans.push(QueryProbePlan {
                partitions: Arc::new(partitions),
                q_c_dists: Arc::new(q_c_dists),
                early_end,
                late_end,
            });
        }
        Ok(plans)
    };

    if task_count == 1 {
        return spawn_cpu(move || plan_range(index, query, 0, query_count)).await;
    }

    let queries_per_task = query_count.div_ceil(task_count);
    let mut tasks = Vec::with_capacity(task_count);
    let mut start = 0;
    while start < query_count {
        let end = (start + queries_per_task).min(query_count);
        let idx_clone = index.clone();
        let q_clone = query.clone();
        tasks.push(spawn_cpu(move || {
            plan_range(idx_clone, q_clone, start, end)
        }));
        start = end;
    }
    let chunks = futures::future::try_join_all(tasks).await?;
    let mut plans = Vec::with_capacity(query_count);
    for mut chunk in chunks {
        plans.append(&mut chunk);
    }
    Ok(plans)
}

/// Push a `search_partitions_batch` result batch into a query's bounded
/// candidates and return how many rows it held.
pub(super) fn append_candidates(
    batch: &RecordBatch,
    candidates: &mut TopHits,
) -> DataFusionResult<usize> {
    let dists = batch
        .column_by_name(DIST_COL)
        .ok_or_else(|| {
            DataFusionError::Internal(format!(
                "batch partition search result missing '{DIST_COL}' column"
            ))
        })?
        .as_primitive::<Float32Type>();
    let row_ids = batch
        .column_by_name(ROW_ID)
        .ok_or_else(|| {
            DataFusionError::Internal(format!(
                "batch partition search result missing '{ROW_ID}' column"
            ))
        })?
        .as_primitive::<UInt64Type>();
    candidates.extend(
        dists
            .values()
            .iter()
            .zip(row_ids.values())
            .map(|(&distance, &row_id)| MinHashHit {
                distance: OrderedFloat(distance),
                row_id,
            }),
    );
    Ok(batch.num_rows())
}

/// Run `search_partitions_batch`, check it returned one batch per query, and
/// drop rows the segment does not own (see [`super::restrict_to_segment`]).
pub(super) async fn search_batch(
    delta: &BatchDelta,
    query: Query,
    partitions: Vec<Arc<UInt32Array>>,
    q_c_dists: Vec<Arc<Float32Array>>,
    metrics: &AnnIndexMetrics,
) -> DataFusionResult<Vec<RecordBatch>> {
    let query_count = partitions.len();
    let distinct_partitions: RoaringBitmap = partitions
        .iter()
        .flat_map(|parts| parts.values().iter().copied())
        .collect();
    let index_metrics: Arc<dyn MetricsCollector> = Arc::new(metrics.index_metrics.clone());
    let per_query = with_search_memory(
        delta.memory.clone(),
        delta.index.clone().search_partitions_batch(
            query,
            partitions,
            q_c_dists,
            delta.filter.prefilter.clone(),
            index_metrics,
        ),
    )
    .await?;
    // The batch search loads each distinct partition once for every query that
    // probes it, so the union is the honest "partitions searched" count. When
    // the prefilter selects nothing, `search_partitions_batch` short-circuits
    // before loading any partitions.
    if !delta.filter.prefilter.selects_nothing() {
        metrics
            .partitions_searched
            .add(distinct_partitions.len() as usize);
    }
    // A mismatch would silently drop or misattribute results.
    if per_query.len() != query_count {
        return Err(DataFusionError::Internal(format!(
            "batch partition search returned {} result batches for {query_count} queries",
            per_query.len()
        )));
    }
    per_query
        .into_iter()
        .map(|batch| restrict_to_segment(batch, delta.filter.result_mask.as_deref()))
        .collect()
}

/// Upper bound on (query, partition) probes issued in one late-search round.
///
/// Each probe copies its query vector into the round's key array and returns up
/// to `k` rows, so the cap bounds a round's scratch to `cap * dim` values and
/// `cap * k` rows whatever the batch size; 1024 probes of a 1024-d Float32 query
/// copy 4 MiB. The round cap is the larger of this and the compute CPU count so
/// that a query's wave in one delta, at most one partition per CPU, always fits.
const MAX_LATE_PROBES_PER_ROUND: usize = 1024;

struct LateSearchProgress {
    cursor: Vec<Vec<usize>>,
    wave: Vec<Vec<usize>>,
    /// The query a round considers first.
    next_query: usize,
    /// Per query, the delta where a clipped admission resumes.
    next_delta: Vec<usize>,
}

impl LateSearchProgress {
    fn new(deltas: &[BatchDelta], query_count: usize) -> Self {
        Self {
            cursor: deltas
                .iter()
                .map(|delta| delta.plans.iter().map(|plan| plan.early_end).collect())
                .collect(),
            wave: vec![vec![1; query_count]; deltas.len()],
            next_query: 0,
            next_delta: vec![0; query_count],
        }
    }

    /// Admit whole queries, rotating the first query between rounds so none
    /// starves. A query's deltas therefore advance in step and its rows do not
    /// depend on the rest of the batch. A query whose own waves exceed the cap
    /// is clipped when it opens a round, resuming at the first delta it could
    /// not fully admit.
    fn plan_round(
        &mut self,
        deltas: &[BatchDelta],
        found: &[usize],
        is_active: &[bool],
        budget: usize,
        max_probes: usize,
    ) -> Vec<Vec<(usize, usize)>> {
        let mut round = vec![Vec::new(); deltas.len()];
        let query_count = found.len();
        debug_assert!(
            !deltas.is_empty() && query_count > 0,
            "late search plans rounds only when some query joins some delta"
        );
        debug_assert!(max_probes > 0, "late-search probe cap must be positive");
        let mut remaining_probes = max_probes;
        let mut widths = Vec::with_capacity(deltas.len());
        for step in 0..query_count {
            let query_index = (self.next_query + step) % query_count;
            if !is_active[query_index] || found[query_index] >= budget {
                continue;
            }
            let first_delta = self.next_delta[query_index];
            widths.clear();
            for offset in 0..deltas.len() {
                let delta_index = (first_delta + offset) % deltas.len();
                if !deltas[delta_index].joins_late_search(query_index) {
                    continue;
                }
                let remaining = deltas[delta_index].plans[query_index].late_end
                    - self.cursor[delta_index][query_index];
                let width = self.wave[delta_index][query_index].min(remaining);
                if width > 0 {
                    widths.push((delta_index, width));
                }
            }
            let demand: usize = widths.iter().map(|&(_, width)| width).sum();
            if demand <= remaining_probes {
                for &(delta_index, width) in &widths {
                    round[delta_index].push((query_index, width));
                }
                remaining_probes -= demand;
            } else if remaining_probes < max_probes {
                // Defer the whole query rather than admit some of its deltas.
                self.next_query = query_index;
                return round;
            } else {
                // The query alone exceeds the cap.
                for &(delta_index, width) in &widths {
                    let admitted = width.min(remaining_probes);
                    round[delta_index].push((query_index, admitted));
                    remaining_probes -= admitted;
                    if remaining_probes == 0 {
                        self.next_delta[query_index] = if admitted < width {
                            delta_index
                        } else {
                            (delta_index + 1) % deltas.len()
                        };
                        break;
                    }
                }
            }
            if remaining_probes == 0 {
                self.next_query = (query_index + 1) % query_count;
                return round;
            }
        }
        round
    }
}

/// Adaptive completion after the early search of every delta.
///
/// `candidates[i]` holds query `i`'s best early-search rows from all deltas and
/// is extended in place with its late-search rows (or the unseen prefilter rows
/// at `+inf` distance when fewer than `k` rows can match). Rounds admit whole
/// queries under a shared probe cap; deltas share each query's found count, so
/// a query stops as soon as its budget is met.
///
/// `source` validates fragment ownership and indexable vectors before emitting
/// unseen rows. Test indices without a backing dataset have no source.
pub(super) async fn late_search(
    deltas: &[BatchDelta],
    dim: usize,
    k: usize,
    pre_filter: Arc<DatasetPreFilter>,
    candidates: &mut [TopHits],
    metrics: &AnnIndexMetrics,
    source: Option<&UnseenRowSource>,
) -> DataFusionResult<()> {
    let query_count = candidates.len();
    let needs_late: Vec<bool> = (0..query_count)
        .map(|query_index| {
            deltas
                .iter()
                .any(|delta| delta.joins_late_search(query_index))
        })
        .collect();
    if !needs_late.iter().any(|&needs| needs) {
        return Ok(());
    }

    // The early search already waited on the prefilter; this is a no-op that
    // makes the dependency explicit before reading the mask.
    pre_filter.wait_for_ready().await?;
    let prefilter_mask = pre_filter.mask();
    // Every delta holds the same batch query, so any one carries its range.
    let stop = LateSearchBudget::new(&prefilter_mask, k).with_distance_range_of(&deltas[0].query);
    let budget = stop.stop_at();

    // Rows found so far, counted like the single-query `initial_ids` (capped at k).
    let mut found: Vec<usize> = candidates.iter().map(|c| k - c.missing()).collect();
    let mut is_active: Vec<bool> = Vec::with_capacity(query_count);
    // Allowed rows that have a vector, read once for every query that needs them.
    let mut allowed_with_vectors: Option<HashSet<u64>> = None;
    for query_index in 0..query_count {
        if !needs_late[query_index] || found[query_index] >= k {
            is_active.push(false);
            continue;
        }
        let emit_unseen = stop
            .can_emit_from_mask(found[query_index], &prefilter_mask, source)
            .await;
        if emit_unseen
            && allowed_with_vectors.is_none()
            && let Some(source) = source
        {
            // The shortcut below returns at most k allowed rows; read them once.
            let rows = prefilter_mask
                .iter_addrs()
                .into_iter()
                .flatten()
                .map(u64::from)
                .collect();
            allowed_with_vectors = Some(
                retain_rows_with_vectors(
                    &source.dataset,
                    &deltas[0].query.column,
                    rows,
                    source.address_domain,
                    deltas[0].index.metric_type(),
                )
                .await?
                .into_iter()
                .collect(),
            );
        }
        if emit_unseen && let Some(allowed) = prefilter_mask.iter_addrs() {
            // Fewer than k rows can match the prefilter: return every allowed row
            // the early search did not reach instead of probing further. As in the
            // single-query path, a restricted delta emits only the rows it owns and
            // an unrestricted delta emits every allowed row.
            let joining: Vec<&BatchDelta> = deltas
                .iter()
                .filter(|delta| delta.joins_late_search(query_index))
                .collect();
            let is_unrestricted = joining
                .iter()
                .any(|delta| delta.filter.result_mask.is_none());
            let mut seen: HashSet<u64> = candidates[query_index]
                .iter()
                .map(|hit| hit.row_id)
                .collect();
            let unseen: Vec<MinHashHit> = allowed
                .map(u64::from)
                .filter(|&addr| {
                    allowed_with_vectors
                        .as_ref()
                        .is_none_or(|rows| rows.contains(&addr))
                        && (is_unrestricted
                            || joining.iter().any(|delta| {
                                delta
                                    .filter
                                    .result_mask
                                    .as_ref()
                                    .is_some_and(|mask| mask.selected(addr))
                            }))
                        && seen.insert(addr)
                })
                .map(|row_id| MinHashHit {
                    distance: OrderedFloat(f32::INFINITY),
                    row_id,
                })
                .collect();
            candidates[query_index].extend(unseen);
            is_active.push(false);
            continue;
        }
        is_active.push(found[query_index] < budget);
    }

    let max_wave = get_num_compute_intensive_cpus().max(1);
    let max_round_probes = MAX_LATE_PROBES_PER_ROUND.max(max_wave);
    let mut progress = LateSearchProgress::new(deltas, query_count);
    loop {
        let round = progress.plan_round(deltas, &found, &is_active, budget, max_round_probes);
        if round.iter().all(Vec::is_empty) {
            break;
        }

        let searches = deltas
            .iter()
            .zip(&round)
            .enumerate()
            .filter(|(_, (_, probes))| !probes.is_empty())
            .map(|(d, (delta, probes))| {
                // One virtual query per (query, partition) so each partition's rows
                // stay separable and the per-query cut can match the sequential search.
                let probe_count = probes.iter().map(|&(_, width)| width).sum();
                let mut keys: Vec<ArrayRef> = Vec::with_capacity(probe_count);
                let mut partitions = Vec::with_capacity(probe_count);
                let mut q_c_dists = Vec::with_capacity(probe_count);
                for &(query_index, width) in probes {
                    let plan = &delta.plans[query_index];
                    let start = progress.cursor[d][query_index];
                    let key = delta.query.key.slice(query_index * dim, dim);
                    for offset in start..start + width {
                        keys.push(key.clone());
                        partitions.push(Arc::new(plan.partitions.slice(offset, 1)));
                        q_c_dists.push(Arc::new(plan.q_c_dists.slice(offset, 1)));
                    }
                }
                async move {
                    let key_refs: Vec<&dyn Array> = keys.iter().map(|key| key.as_ref()).collect();
                    let mut round_query = delta.query.clone();
                    round_query.key = arrow_select::concat::concat(&key_refs)?;
                    let results =
                        search_batch(delta, round_query, partitions, q_c_dists, metrics).await?;
                    Ok::<_, DataFusionError>((d, results))
                }
            });
        let delta_results = futures::future::try_join_all(searches).await?;

        // Per query, the probe results of each delta in rank order.
        let mut per_query: Vec<Vec<(usize, std::vec::IntoIter<RecordBatch>)>> =
            vec![Vec::new(); query_count];
        for (d, results) in delta_results {
            let mut results = results.into_iter();
            for &(query_index, width) in &round[d] {
                let batches: Vec<RecordBatch> = results.by_ref().take(width).collect();
                if batches.len() != width {
                    return Err(DataFusionError::Internal(format!(
                        "late batch search of delta {d} returned {} result batches for \
                         query {query_index}'s {width} probes",
                        batches.len()
                    )));
                }
                per_query[query_index].push((d, batches.into_iter()));
                progress.wave[d][query_index] = progress.wave[d][query_index]
                    .saturating_mul(2)
                    .min(max_wave);
            }
        }
        // Consume each query's partitions round-robin across deltas, stopping at the
        // budget exactly like the sequential search checks it before each partition.
        for (query_index, mut streams) in per_query.into_iter().enumerate() {
            let mut is_progress = true;
            while is_progress && found[query_index] < budget {
                is_progress = false;
                for (d, stream) in &mut streams {
                    if found[query_index] >= budget {
                        break;
                    }
                    if let Some(batch) = stream.next() {
                        found[query_index] +=
                            append_candidates(&batch, &mut candidates[query_index])?;
                        progress.cursor[*d][query_index] += 1;
                        is_progress = true;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use datafusion::execution::memory_pool::UnboundedMemoryPool;
    use futures::FutureExt;
    use lance_select::{RowAddrMask, RowAddrTreeMap};
    use rstest::rstest;

    use super::super::direct_take::TakeIoEstimate;
    use super::super::tests::{
        PreparedThreadCapturingIndex, base_query, empty_prefilter, prefilter_with_mask,
        prepared_index_multi, prepared_index_with_metric, prepared_metrics,
    };
    use super::*;

    fn delta(
        row_ids: Vec<Vec<u64>>,
        query_count: usize,
        pre_filter: Arc<DatasetPreFilter>,
    ) -> (BatchDelta, Arc<Mutex<Vec<usize>>>) {
        let partition_count = row_ids.len();
        let (index, _, searched, _) = prepared_index_multi(row_ids);
        let partitions = Arc::new(UInt32Array::from_iter_values(0..partition_count as u32));
        let distances = Arc::new(Float32Array::from_iter_values(
            (0..partition_count).map(|i| i as f32),
        ));
        let mut query = base_query();
        query.key = Arc::new(Float32Array::from(vec![0.0; query_count]));
        let plans = (0..query_count)
            .map(|_| QueryProbePlan {
                partitions: partitions.clone(),
                q_c_dists: distances.clone(),
                early_end: 1,
                late_end: partition_count,
            })
            .collect();
        (
            BatchDelta {
                memory: None,
                index,
                query,
                plans,
                filter: SegmentFilter {
                    prefilter: pre_filter,
                    result_mask: None,
                },
            },
            searched,
        )
    }

    fn top_hits(k: usize, rows: &[(f32, u64)]) -> TopHits {
        let mut hits = TopHits::new(k);
        hits.extend(rows.iter().map(|&(distance, row_id)| MinHashHit {
            distance: OrderedFloat(distance),
            row_id,
        }));
        hits
    }

    /// The held hits as `(distance, row_id)`, ordered like the final output.
    fn sorted_hits(hits: &TopHits) -> Vec<(f32, u64)> {
        let mut hits: Vec<MinHashHit> = hits.iter().copied().collect();
        hits.sort();
        hits.into_iter()
            .map(|hit| (hit.distance.0, hit.row_id))
            .collect()
    }

    /// A normalized batch is as large as the batch itself, so the segments share one.
    #[test]
    fn test_segments_share_one_normalized_batch() {
        let mut query = base_query();
        query.key = Arc::new(Float32Array::from(vec![2.0, 0.0, 0.0, 4.0]));
        let mut queries = SegmentQueries::new(query.clone(), 2);
        let [first, second] = [(); 2].map(|_| {
            let index = prepared_index_with_metric(DistanceType::Cosine);
            queries.for_index(index.as_ref()).unwrap().key
        });
        assert!(Arc::ptr_eq(&first, &second));
        let normalized = first.as_primitive::<Float32Type>().values();
        assert_eq!(normalized, &[1.0, 0.0, 0.0, 1.0]);

        let index = prepared_index_with_metric(DistanceType::L2);
        let unchanged = queries.for_index(index.as_ref()).unwrap().key;
        assert!(Arc::ptr_eq(&unchanged, &query.key));
    }

    fn direct_take_of_one_row(query_count: usize) -> BatchDirectTake {
        let candidate = DirectTakeCandidate {
            mask: Arc::new(RowAddrMask::allow_nothing()),
            rows: 1,
            io: TakeIoEstimate {
                distinct_fragments: 1,
                coalesced_ranges: 1,
                take_cold_gets: 7,
                take_bytes: 4,
            },
        };
        let (index, ..) = prepared_index_multi(vec![vec![]]);
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        BatchDirectTake::new(candidate, (Uuid::new_v4(), index), query_count, pool)
    }

    /// While the queries compare the work of all deltas with a direct take, only the
    /// rankings that fit into the limit stay in memory.
    #[rstest]
    #[case::only_delta(&[1024], &[true])]
    #[case::several_deltas(&[128, 128, 32], &[true, false, true])]
    #[tokio::test]
    async fn test_direct_take_choice_holds_bounded_rankings(
        #[case] partition_counts: &[usize],
        #[case] expected: &[bool],
    ) {
        let pre_filter = prefilter_with_mask(Some(RowAddrMask::allow_nothing())).await;
        let mut planning = Vec::new();
        for &partition_count in partition_counts {
            let (delta, _) = delta(vec![vec![]; partition_count], 2, pre_filter.clone());
            planning.push(async { Ok(delta) }.boxed());
        }
        let deltas = direct_take_of_one_row(2)
            .choose_before_early_search(planning)
            .await
            .unwrap();
        let is_held = deltas.iter().map(|delta| !delta.plans.is_empty());
        assert_eq!(is_held.collect::<Vec<_>>(), expected);
    }

    /// The queries of a batch share the cache lookups for the partitions they probe.
    #[tokio::test]
    async fn test_batch_looks_up_each_partition_once() {
        let (mut delta, _) = delta(vec![vec![]; 5], 3, empty_prefilter().await);
        for (plan, early_end) in delta.plans.iter_mut().zip([2, 1, 3]) {
            plan.early_end = early_end;
        }
        let mut direct_take = direct_take_of_one_row(3);
        let mut deltas = direct_take
            .choose_before_early_search(vec![async { Ok(delta) }.boxed()])
            .await
            .unwrap();
        let cold_probes = direct_take.work.iter().map(|work| work.cold_min_probes);
        assert_eq!(cold_probes.collect::<Vec<_>>(), [2, 1, 3]);
        let index = deltas[0].index.clone();
        let index: &PreparedThreadCapturingIndex = index.as_any().downcast_ref().unwrap();
        assert_eq!(*index.cache_lookups.lock().unwrap(), [0, 1, 2]);

        index.cache_lookups.lock().unwrap().clear();
        let candidates = (0..3).map(|_| TopHits::new(1)).collect::<Vec<_>>();
        direct_take
            .choose_before_late_search(&mut deltas, &candidates, 1)
            .await;
        // The first two queries go on from partitions 2 and 1, the last one from 3.
        assert_eq!(*index.cache_lookups.lock().unwrap(), [2, 3, 4, 1]);
    }

    #[rstest]
    #[case::fixed(false, false)]
    #[case::adaptive(true, false)]
    #[case::empty_ownership(true, true)]
    #[tokio::test]
    async fn test_early_delta_retention_releases_unused_state(
        #[case] has_late_range: bool,
        #[case] empty_ownership: bool,
    ) {
        let pre_filter = empty_prefilter().await;
        let mut retained = Vec::new();
        let should_retain = has_late_range && !empty_ownership;
        for delta_index in 0..6 {
            let (mut delta, _) = delta(vec![vec![]; 3], 2, pre_filter.clone());
            for plan in &mut delta.plans {
                plan.late_end = plan.early_end;
            }
            if has_late_range {
                delta.plans[1].late_end = 3;
            }
            if empty_ownership {
                delta.filter.result_mask = Some(Arc::new(RowAddrMask::allow_nothing()));
            }
            let index = Arc::downgrade(&delta.index);
            let keys = Arc::downgrade(&delta.query.key);
            let partitions = Arc::downgrade(&delta.plans[0].partitions);
            let distances = Arc::downgrade(&delta.plans[0].q_c_dists);
            let candidates = vec![TopHits::new(1), TopHits::new(1)];
            if delta.retain_late_work(&candidates, 1, 1) {
                retained.push(delta);
            } else {
                drop(delta);
            }
            assert_eq!(index.upgrade().is_some(), should_retain);
            assert_eq!(keys.upgrade().is_some(), should_retain);
            assert_eq!(partitions.upgrade().is_some(), should_retain);
            assert_eq!(distances.upgrade().is_some(), should_retain);
            assert_eq!(
                retained.len(),
                if should_retain { delta_index + 1 } else { 0 },
                "fixed-probe rankings must be released before opening the next delta"
            );
        }
    }

    #[tokio::test]
    async fn test_retention_releases_rankings_of_completed_queries() {
        let pre_filter = empty_prefilter().await;
        let (mut delta, _) = delta(vec![vec![]; 3], 2, pre_filter);
        for plan in &mut delta.plans {
            plan.partitions = Arc::new(UInt32Array::from(vec![0, 1, 2]));
            plan.q_c_dists = Arc::new(Float32Array::from(vec![0.0, 1.0, 2.0]));
        }
        let rankings: Vec<_> = delta
            .plans
            .iter()
            .map(|plan| Arc::downgrade(&plan.partitions))
            .collect();
        // Query 0 already holds k = 1 candidate; query 1 still needs late search.
        let mut candidates = vec![top_hits(1, &[(0.0, 7)]), TopHits::new(1)];
        assert!(delta.retain_late_work(&candidates, 1, 1));
        assert!(rankings[0].upgrade().is_none());
        assert!(rankings[1].upgrade().is_some());
        // A later delta's early rows complete query 1 as well.
        candidates[1] = top_hits(1, &[(0.5, 8)]);
        assert!(!delta.retain_late_work(&candidates, 1, 1));
        assert!(rankings[1].upgrade().is_none());
    }

    /// A query that already holds every row the prefilter allows probes no further,
    /// so its ranking is released even though it holds fewer than `k` rows.
    #[tokio::test]
    async fn test_retention_releases_rankings_once_budget_is_met() {
        let pre_filter = empty_prefilter().await;
        let (mut delta, _) = delta(vec![vec![]; 3], 2, pre_filter);
        for plan in &mut delta.plans {
            plan.partitions = Arc::new(UInt32Array::from(vec![0, 1, 2]));
            plan.q_c_dists = Arc::new(Float32Array::from(vec![0.0, 1.0, 2.0]));
        }
        let rankings: Vec<_> = delta
            .plans
            .iter()
            .map(|plan| Arc::downgrade(&plan.partitions))
            .collect();
        // k = 2, but the prefilter allows a single row: query 0 already holds it.
        let candidates = vec![top_hits(2, &[(0.0, 7)]), TopHits::new(2)];
        assert!(delta.retain_late_work(&candidates, 2, 1));
        assert!(rankings[0].upgrade().is_none());
        assert!(rankings[1].upgrade().is_some());
    }

    /// A delta whose own prefilter selects nothing can produce no row, so like the
    /// single-query path it does not join late search.
    #[tokio::test]
    async fn test_delta_whose_prefilter_selects_nothing_skips_late_search() {
        let pre_filter = prefilter_with_mask(Some(RowAddrMask::allow_nothing())).await;
        pre_filter.wait_for_ready().await.unwrap();
        assert!(pre_filter.selects_nothing());
        let (mut delta, _) = delta(vec![vec![]; 3], 2, pre_filter);
        let candidates = vec![TopHits::new(1), TopHits::new(1)];
        assert!(!delta.joins_late_search(0));
        assert!(!delta.retain_late_work(&candidates, 1, 1));
    }

    /// A query's late search must not depend on the rest of the batch. Here the
    /// round's last probe falls between the two deltas of the final query: if it
    /// were admitted for its first delta only, it would consume that delta's
    /// second partition (row 11) before the other delta's first (row 20).
    #[tokio::test]
    async fn test_late_search_result_does_not_depend_on_batch() {
        let pre_filter = empty_prefilter().await;
        let limit = MAX_LATE_PROBES_PER_ROUND.max(get_num_compute_intensive_cpus());
        let query_count = limit / 2 + 1;
        let (first, _) = delta(
            vec![vec![], vec![10], vec![11]],
            query_count,
            pre_filter.clone(),
        );
        let (mut second, _) = delta(
            vec![vec![], vec![20], vec![21]],
            query_count,
            pre_filter.clone(),
        );
        // With an even cap, query 0 probes only the first delta so the others
        // still leave one probe for the final query.
        if limit.is_multiple_of(2) {
            second.plans[0].late_end = second.plans[0].early_end;
        }
        let mut candidates: Vec<_> = (0..query_count).map(|_| TopHits::new(2)).collect();
        late_search(
            &[first, second],
            1,
            2,
            pre_filter,
            &mut candidates,
            prepared_metrics().as_ref(),
            None,
        )
        .await
        .unwrap();
        for (query_index, hits) in candidates.iter().enumerate().skip(1) {
            assert_eq!(
                sorted_hits(hits),
                vec![(1.0, 10), (1.0, 20)],
                "query {query_index} must take one partition from each delta"
            );
        }
    }

    #[tokio::test]
    async fn test_late_search_enforces_probe_limit() {
        let pre_filter = empty_prefilter().await;
        let query_count = MAX_LATE_PROBES_PER_ROUND + 1;
        let (delta, _) = delta(vec![vec![]; 64], query_count, pre_filter.clone());
        let sizes = delta
            .index
            .as_any()
            .downcast_ref::<PreparedThreadCapturingIndex>()
            .unwrap()
            .batch_sizes
            .clone();
        let mut candidates: Vec<_> = (0..query_count).map(|_| TopHits::new(1)).collect();
        late_search(
            &[delta],
            1,
            1,
            pre_filter,
            &mut candidates,
            prepared_metrics().as_ref(),
            None,
        )
        .await
        .unwrap();
        let limit = MAX_LATE_PROBES_PER_ROUND.max(get_num_compute_intensive_cpus());
        let sizes = sizes.lock().unwrap();
        assert!(
            sizes.iter().all(|&size| size <= limit),
            "every late-search round must obey its probe limit: {sizes:?}"
        );
        assert!(candidates.iter().all(|hits| hits.iter().next().is_none()));
    }

    #[tokio::test]
    async fn test_late_search_caps_combined_delta_admission() {
        const DELTA_COUNT: usize = 3;
        let pre_filter = empty_prefilter().await;
        let limit = MAX_LATE_PROBES_PER_ROUND.max(get_num_compute_intensive_cpus());
        let query_count = limit / DELTA_COUNT + 1;
        let mut deltas = Vec::with_capacity(DELTA_COUNT);
        let mut batch_sizes = Vec::with_capacity(DELTA_COUNT);
        for _ in 0..DELTA_COUNT {
            let (delta, _) = delta(vec![vec![], vec![10]], query_count, pre_filter.clone());
            batch_sizes.push(
                delta
                    .index
                    .as_any()
                    .downcast_ref::<PreparedThreadCapturingIndex>()
                    .unwrap()
                    .batch_sizes
                    .clone(),
            );
            deltas.push(delta);
        }
        let mut candidates: Vec<_> = (0..query_count).map(|_| TopHits::new(1)).collect();
        late_search(
            &deltas,
            1,
            1,
            pre_filter,
            &mut candidates,
            prepared_metrics().as_ref(),
            None,
        )
        .await
        .unwrap();
        // Rounds admit whole queries: the first takes every query that fits under
        // the cap, and the remaining query runs on its own in the second.
        let rounds: Vec<Vec<usize>> = batch_sizes
            .iter()
            .map(|sizes| sizes.lock().unwrap().clone())
            .collect();
        assert!(rounds.iter().all(|sizes| sizes.len() == 2), "{rounds:?}");
        let combined = |round: usize| rounds.iter().map(|sizes| sizes[round]).sum::<usize>();
        assert_eq!(combined(0), DELTA_COUNT * (limit / DELTA_COUNT));
        assert!(combined(0) <= limit);
        assert_eq!(combined(1), DELTA_COUNT);
        assert!(candidates.iter().all(|hits| hits.missing() == 0));
    }

    #[rstest]
    #[case::partial_wave(6, 2, 17)]
    #[case::many_deltas(1, 129, 1024)]
    #[case::many_queries(1025, 1, 1024)]
    #[case::one_probe(3, 4, 1)]
    #[tokio::test]
    async fn test_late_round_cap_and_fairness(
        #[case] query_count: usize,
        #[case] delta_count: usize,
        #[case] cap: usize,
    ) {
        let pre_filter = empty_prefilter().await;
        let deltas: Vec<_> = (0..delta_count)
            .map(|_| delta(vec![vec![]; 33], query_count, pre_filter.clone()).0)
            .collect();
        let mut progress = LateSearchProgress::new(&deltas, query_count);
        progress.wave.iter_mut().for_each(|waves| waves.fill(16));
        let found = vec![0; query_count];
        let is_active = vec![true; query_count];
        let expected_probes = query_count * delta_count * 32;
        let mut total_probes = 0;
        for _ in 0..=expected_probes {
            let round = progress.plan_round(&deltas, &found, &is_active, 1, cap);
            let probes: usize = round.iter().flatten().map(|&(_, width)| width).sum();
            assert!(probes <= cap, "round issued {probes} probes, cap is {cap}");
            if probes == 0 {
                break;
            }
            total_probes += probes;
            for (delta_index, probes) in round.iter().enumerate() {
                for &(query_index, width) in probes {
                    progress.cursor[delta_index][query_index] += width;
                }
            }
        }
        assert_eq!(total_probes, expected_probes);
        assert!(progress.cursor.iter().flatten().all(|&cursor| cursor == 33));
    }

    #[rstest]
    #[case::both_deltas(vec![10], vec![11], vec![20], vec![10, 20])]
    #[case::newer_delta_only(vec![], vec![], vec![20, 21], vec![20, 21])]
    #[tokio::test]
    async fn test_late_search_advances_deltas_together(
        #[case] first_rows: Vec<u64>,
        #[case] first_later_rows: Vec<u64>,
        #[case] second_rows: Vec<u64>,
        #[case] expected_rows: Vec<u64>,
    ) {
        let pre_filter = empty_prefilter().await;
        let (first, first_searched) = delta(
            vec![vec![], first_rows, first_later_rows],
            1,
            pre_filter.clone(),
        );
        let (second, second_searched) =
            delta(vec![vec![], second_rows, vec![22]], 1, pre_filter.clone());
        let mut candidates = vec![TopHits::new(2)];
        late_search(
            &[first, second],
            1,
            2,
            pre_filter,
            &mut candidates,
            prepared_metrics().as_ref(),
            None,
        )
        .await
        .unwrap();
        let rows: Vec<_> = sorted_hits(&candidates[0])
            .into_iter()
            .map(|(_, row_id)| row_id)
            .collect();
        assert_eq!(rows, expected_rows);
        assert_eq!(*first_searched.lock().unwrap(), vec![1]);
        assert_eq!(*second_searched.lock().unwrap(), vec![1]);
    }

    #[tokio::test]
    async fn test_late_search_discards_rows_after_the_cut() {
        let pre_filter = empty_prefilter().await;
        // Partition 2 meets k, so partition 3 is past the cut. Its row 14 ties
        // row 15 at distance 3.0 and wins on row id, so it would displace row 15
        // from the bounded top-k if it were consumed.
        let (delta, _) = delta(
            vec![vec![], vec![10], vec![12, 13, 15, 16], vec![14]],
            1,
            pre_filter.clone(),
        );
        let mut candidates = vec![TopHits::new(4)];
        late_search(
            &[delta],
            1,
            4,
            pre_filter,
            &mut candidates,
            prepared_metrics().as_ref(),
            None,
        )
        .await
        .unwrap();
        let rows: Vec<_> = sorted_hits(&candidates[0])
            .into_iter()
            .map(|(_, row_id)| row_id)
            .collect();
        assert_eq!(rows, vec![10, 12, 13, 15]);
    }

    #[tokio::test]
    async fn test_late_search_does_not_count_unowned_rows() {
        let pre_filter = empty_prefilter().await;
        let (mut first, _) = delta(vec![vec![], vec![10], vec![11]], 1, pre_filter.clone());
        first.filter.result_mask = Some(Arc::new(RowAddrMask::from_allowed(
            [12_u64].into_iter().collect::<RowAddrTreeMap>(),
        )));
        let (second, _) = delta(vec![vec![], vec![20], vec![21]], 1, pre_filter.clone());
        let mut candidates = vec![TopHits::new(1)];
        late_search(
            &[first, second],
            1,
            1,
            pre_filter,
            &mut candidates,
            prepared_metrics().as_ref(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(sorted_hits(&candidates[0]), vec![(1.0, 20)]);
    }

    #[rstest]
    #[case::restricted(false, vec![10, 20])]
    #[case::unrestricted(true, vec![10, 20, 30])]
    #[tokio::test]
    async fn test_shortcut_respects_segment_ownership(
        #[case] is_unrestricted: bool,
        #[case] expected_rows: Vec<u64>,
    ) {
        let pre_filter = prefilter_with_mask(Some(RowAddrMask::from_allowed(
            [10_u64, 20, 30].into_iter().collect::<RowAddrTreeMap>(),
        )))
        .await;
        let (mut first, first_searched) = delta(vec![vec![], vec![10]], 1, pre_filter.clone());
        if !is_unrestricted {
            first.filter.result_mask = Some(Arc::new(RowAddrMask::from_allowed(
                [10_u64].into_iter().collect::<RowAddrTreeMap>(),
            )));
        }
        let (mut second, second_searched) = delta(vec![vec![], vec![20]], 1, pre_filter.clone());
        second.filter.result_mask = Some(Arc::new(RowAddrMask::from_allowed(
            [20_u64].into_iter().collect::<RowAddrTreeMap>(),
        )));
        let mut candidates = vec![top_hits(4, &[(0.0, 10)])];
        late_search(
            &[first, second],
            1,
            4,
            pre_filter,
            &mut candidates,
            prepared_metrics().as_ref(),
            None,
        )
        .await
        .unwrap();
        let hits = sorted_hits(&candidates[0]);
        let rows: Vec<_> = hits.iter().map(|&(_, row_id)| row_id).collect();
        assert_eq!(rows, expected_rows);
        assert!(hits.iter().skip(1).all(|&(dist, _)| dist == f32::INFINITY));
        assert!(first_searched.lock().unwrap().is_empty());
        assert!(second_searched.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_late_search_skips_empty_ownership() {
        let pre_filter = empty_prefilter().await;
        let (mut delta, searched) = delta(vec![vec![], vec![10]], 1, pre_filter.clone());
        delta.filter.result_mask = Some(Arc::new(RowAddrMask::allow_nothing()));
        let mut candidates = vec![TopHits::new(1)];
        late_search(
            &[delta],
            1,
            1,
            pre_filter,
            &mut candidates,
            prepared_metrics().as_ref(),
            None,
        )
        .await
        .unwrap();
        assert!(searched.lock().unwrap().is_empty());
        assert!(candidates[0].iter().next().is_none());
    }
}
