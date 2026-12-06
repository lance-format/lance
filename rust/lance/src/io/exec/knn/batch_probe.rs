// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Adaptive nprobes for the shared-scan batch IVF search ([`super::ANNIvfBatchExec`]).
//!
//! The single-query path ([`super::ANNIvfSubIndexExec`]) probes adaptively:
//!
//! 1. every delta ranks the partitions and [`AutoProbePolicy`] raises the
//!    initial budget (`minimum_nprobes`) from the centroid distances;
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
//!
//! A scorer whose results depend on the rows already in a query's top-k, as
//! multi-bit RQ's does, gets a different late search: each query searches its
//! late range the way the single-query path does, sharing one top-k heap across
//! its partitions (see [`late_scores_depend_on_heap`]). The shared late search
//! can't serve such a scorer, even by seeding each virtual query with its
//! query's top-k: a round scores all of a query's wave partitions at once, one
//! virtual query each, so a partition can't see the rows of the earlier
//! partitions in the same wave, which the single-query path's heap already
//! holds when it scores that partition.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::datatypes::{Float32Type, UInt64Type};
use arrow_array::{Array, ArrayRef, Float32Array, RecordBatch, UInt32Array, cast::AsArray};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use futures::{StreamExt, TryStreamExt};
use lance_core::ROW_ID;
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_index::metrics::MetricsCollector;
use lance_index::prefilter::PreFilter;
use lance_index::scalar::minhash_lsh::{MinHashHit, TopHits};
use lance_index::vector::graph::OrderedFloat;
use lance_index::vector::quantizer::QuantizationType;
use lance_index::vector::{DIST_COL, PartitionSearchControl, Query, VectorIndex};
use lance_select::RowAddrMask;
use roaring::RoaringBitmap;

use super::adaptive_probe::AutoProbePolicy;
use super::{
    AnnIndexMetrics, LateSearchBudget, num_rows_in_segment, restrict_to_segment, segment_owns_rows,
};
use crate::index::prefilter::DatasetPreFilter;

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

/// A searched index delta: the opened index, the batch query normalized for
/// it, one probe plan per query (in query order), and its segment ownership.
pub(super) struct BatchDelta {
    pub(super) index: Arc<dyn VectorIndex>,
    pub(super) query: Query,
    pub(super) plans: Vec<QueryProbePlan>,
    /// The shared prefilter restricted to the fragments this segment owns.
    pub(super) pre_filter: Arc<dyn PreFilter>,
    /// Rows this segment owns, when a per-segment restriction is in effect.
    pub(super) seg_mask: Option<Arc<RowAddrMask>>,
}

impl BatchDelta {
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

    /// Whether this delta joins query `query_index`'s late search. Like the
    /// single-query path, a segment that can produce no row is skipped rather than
    /// probed to `maximum_nprobes`: either its fragments all moved to newer deltas,
    /// or its own prefilter selects nothing (counted in `segments_skipped` once its
    /// early search has made the prefilter ready).
    fn joins_late_search(&self, query_index: usize) -> bool {
        self.plans[query_index].has_late_range()
            && !self.pre_filter.selects_nothing()
            && segment_owns_rows(self.seg_mask.as_deref())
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
    index: Arc<dyn VectorIndex>,
    query: Query,
    partitions: Vec<Arc<UInt32Array>>,
    q_c_dists: Vec<Arc<Float32Array>>,
    pre_filter: Arc<dyn PreFilter>,
    seg_mask: Option<&RowAddrMask>,
    metrics: &AnnIndexMetrics,
) -> DataFusionResult<Vec<RecordBatch>> {
    let query_count = partitions.len();
    let distinct_partitions: RoaringBitmap = partitions
        .iter()
        .flat_map(|parts| parts.values().iter().copied())
        .collect();
    let index_metrics: Arc<dyn MetricsCollector> = Arc::new(metrics.index_metrics.clone());
    let per_query = index
        .search_partitions_batch(
            query,
            partitions,
            q_c_dists,
            pre_filter.clone(),
            index_metrics,
        )
        .await?;
    // The batch search loads each distinct partition once for every query that
    // probes it, so the union is the honest "partitions searched" count. When
    // the prefilter selects nothing, `search_partitions_batch` short-circuits
    // before loading any partitions.
    if !pre_filter.selects_nothing() {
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
        .map(|batch| restrict_to_segment(batch, seg_mask))
        .collect()
}

/// Whether `index` scores a partition depending on the rows already in the
/// query's top-k. Multi-bit RQ does: it computes a row's full distance only when
/// a probabilistic bound on it beats the current k-th distance. Searching each
/// late partition with a heap of its own, as the shared late search does, then
/// returns other distances than the single-query path, which keeps one heap
/// across a query's late partitions.
fn late_scores_depend_on_heap(index: &dyn VectorIndex) -> bool {
    index.sub_index_type().1 == QuantizationType::Rabit
}

/// Late search for a scorer whose results depend on the query's top-k
/// ([`late_scores_depend_on_heap`]). Each active query searches its late range
/// in every delta it joins with `search_partitions`, as the single-query path
/// does, so its partitions share one top-k heap and it stops at the same
/// partition. Each partition's rows go straight into the query's bounded
/// candidates as they arrive, so the search holds at most `k` rows per query.
/// Deltas are searched in order; queries run in parallel.
async fn sequential_late_search(
    deltas: &[BatchDelta],
    dim: usize,
    budget: usize,
    found: &mut [usize],
    is_active: &[bool],
    candidates: &mut [TopHits],
    metrics: &AnnIndexMetrics,
) -> DataFusionResult<()> {
    let mut searches = Vec::new();
    for (query_index, (hits, found)) in candidates.iter_mut().zip(found.iter_mut()).enumerate() {
        if is_active[query_index] {
            searches.push(sequential_late_search_of_query(
                deltas,
                dim,
                budget,
                query_index,
                hits,
                found,
                metrics,
            ));
        }
    }
    futures::stream::iter(searches)
        .buffer_unordered(get_num_compute_intensive_cpus().max(1))
        .try_for_each(|()| async { Ok(()) })
        .await
}

/// One query's part of [`sequential_late_search`]: its late range in every delta
/// it joins, with its rows going into `hits` and its row count into `found`.
async fn sequential_late_search_of_query(
    deltas: &[BatchDelta],
    dim: usize,
    budget: usize,
    query_index: usize,
    hits: &mut TopHits,
    found: &mut usize,
    metrics: &AnnIndexMetrics,
) -> DataFusionResult<()> {
    let query_found = Arc::new(AtomicUsize::new(*found));
    for delta in deltas
        .iter()
        .filter(|delta| delta.joins_late_search(query_index))
    {
        if query_found.load(Ordering::Relaxed) >= budget {
            break;
        }
        let plan = &delta.plans[query_index];
        let mut query = delta.query.clone();
        query.key = delta.query.key.slice(query_index * dim, dim);
        let control: Arc<dyn PartitionSearchControl> = Arc::new(BatchLateSearchControl {
            found: query_found.clone(),
            max_results: budget,
            seg_mask: delta.seg_mask.clone(),
        });
        let index_metrics: Arc<dyn MetricsCollector> = Arc::new(metrics.index_metrics.clone());
        let mut stream = delta
            .index
            .clone()
            .search_partitions(
                query,
                plan.partitions.clone(),
                plan.q_c_dists.clone(),
                plan.early_end,
                plan.late_end,
                delta.pre_filter.clone(),
                Some(control),
                index_metrics,
            )
            .await?;
        while let Some(batch) = stream.next().await {
            metrics.partitions_searched.add(1);
            let batch = restrict_to_segment(batch?, delta.seg_mask.as_deref())?;
            if batch.num_rows() > 0 {
                append_candidates(&batch, hits)?;
            }
        }
    }
    *found = query_found.load(Ordering::Relaxed);
    Ok(())
}

/// Stops a query's sequential late search at its budget, counting the rows of
/// each partition that the delta's segment owns, like the single-query path's
/// late search control.
struct BatchLateSearchControl {
    found: Arc<AtomicUsize>,
    max_results: usize,
    seg_mask: Option<Arc<RowAddrMask>>,
}

impl PartitionSearchControl for BatchLateSearchControl {
    fn should_stop(&self) -> bool {
        self.found.load(Ordering::Relaxed) >= self.max_results
    }

    fn record_batch(&self, batch: &RecordBatch) {
        let num_rows = match self.seg_mask.as_ref() {
            Some(seg_mask) => num_rows_in_segment(batch, seg_mask),
            None => batch.num_rows(),
        };
        self.found.fetch_add(num_rows, Ordering::Relaxed);
    }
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
pub(super) async fn late_search(
    deltas: &[BatchDelta],
    dim: usize,
    k: usize,
    pre_filter: Arc<DatasetPreFilter>,
    candidates: &mut [TopHits],
    metrics: &AnnIndexMetrics,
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
    for query_index in 0..query_count {
        if !needs_late[query_index] || found[query_index] >= k {
            is_active.push(false);
            continue;
        }
        if stop.emits_unseen_rows(found[query_index])
            && let Some(allowed) = prefilter_mask.iter_addrs()
        {
            // Fewer than k rows can match the prefilter: return every allowed row
            // the early search did not reach instead of probing further. As in the
            // single-query path, a restricted delta emits only the rows it owns and
            // an unrestricted delta emits every allowed row.
            let joining: Vec<&BatchDelta> = deltas
                .iter()
                .filter(|delta| delta.joins_late_search(query_index))
                .collect();
            let is_unrestricted = joining.iter().any(|delta| delta.seg_mask.is_none());
            let mut seen: HashSet<u64> = candidates[query_index]
                .iter()
                .map(|hit| hit.row_id)
                .collect();
            let unseen: Vec<MinHashHit> = allowed
                .map(u64::from)
                .filter(|&addr| {
                    (is_unrestricted
                        || joining.iter().any(|delta| {
                            delta
                                .seg_mask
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

    if deltas
        .iter()
        .any(|delta| late_scores_depend_on_heap(delta.index.as_ref()))
    {
        return sequential_late_search(
            deltas, dim, budget, &mut found, &is_active, candidates, metrics,
        )
        .await;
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
                let pre_filter = delta.pre_filter.clone();
                let seg_mask = delta.seg_mask.as_deref();
                async move {
                    let key_refs: Vec<&dyn Array> = keys.iter().map(|key| key.as_ref()).collect();
                    let mut round_query = delta.query.clone();
                    round_query.key = arrow_select::concat::concat(&key_refs)?;
                    let results = search_batch(
                        delta.index.clone(),
                        round_query,
                        partitions,
                        q_c_dists,
                        pre_filter,
                        seg_mask,
                        metrics,
                    )
                    .await?;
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

    use lance_select::RowAddrTreeMap;
    use rstest::rstest;

    use super::super::tests::{
        PreparedThreadCapturingIndex, base_query, empty_prefilter, prefilter_with_mask,
        prepared_index_multi, prepared_metrics,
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
                index,
                query,
                plans,
                pre_filter,
                seg_mask: None,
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
                delta.seg_mask = Some(Arc::new(RowAddrMask::allow_nothing()));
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
        )
        .await
        .unwrap();
        let rows: Vec<_> = sorted_hits(&candidates[0])
            .into_iter()
            .map(|(_, row_id)| row_id)
            .collect();
        assert_eq!(rows, vec![10, 12, 13, 15]);
    }

    /// The per-query late search of a heap-dependent scorer stops at the same
    /// cut as the shared one: partition 2 meets k, so partition 3 is not read.
    #[tokio::test]
    async fn test_sequential_late_search_stops_at_the_cut() {
        let pre_filter = empty_prefilter().await;
        let (delta, searched) = delta(
            vec![vec![], vec![10], vec![12, 13, 15, 16], vec![14]],
            1,
            pre_filter,
        );
        let mut candidates = vec![TopHits::new(4)];
        let mut found = vec![0];
        sequential_late_search(
            &[delta],
            1,
            4,
            &mut found,
            &[true],
            &mut candidates,
            prepared_metrics().as_ref(),
        )
        .await
        .unwrap();
        let rows: Vec<_> = sorted_hits(&candidates[0])
            .into_iter()
            .map(|(_, row_id)| row_id)
            .collect();
        assert_eq!(rows, vec![10, 12, 13, 15]);
        assert_eq!(*searched.lock().unwrap(), vec![1, 2]);
        assert_eq!(found, vec![5]);
    }

    /// Empty partitions leave nothing behind: every query probes every late
    /// partition and keeps only its bounded candidates.
    #[tokio::test]
    async fn test_sequential_late_search_over_empty_partitions() {
        let (query_count, partition_count) = (32, 256);
        let pre_filter = empty_prefilter().await;
        let (delta, searched) = delta(vec![vec![]; partition_count], query_count, pre_filter);
        let mut candidates: Vec<_> = (0..query_count).map(|_| TopHits::new(1)).collect();
        let metrics = prepared_metrics();
        sequential_late_search(
            &[delta],
            1,
            1,
            &mut vec![0; query_count],
            &vec![true; query_count],
            &mut candidates,
            metrics.as_ref(),
        )
        .await
        .unwrap();
        assert!(candidates.iter().all(|hits| hits.missing() == 1));
        assert_eq!(
            searched.lock().unwrap().len(),
            query_count * (partition_count - 1)
        );
        assert_eq!(
            metrics.partitions_searched.value(),
            query_count * (partition_count - 1)
        );
    }

    /// Run the late search of every query, through [`late_search`] or, when
    /// `sequential`, straight through [`sequential_late_search`], which
    /// `late_search` only picks for a scorer the mock index is not.
    async fn run_late_search(
        sequential: bool,
        deltas: &[BatchDelta],
        k: usize,
        pre_filter: Arc<DatasetPreFilter>,
        candidates: &mut [TopHits],
    ) {
        let metrics = prepared_metrics();
        if !sequential {
            late_search(deltas, 1, k, pre_filter, candidates, metrics.as_ref())
                .await
                .unwrap();
            return;
        }
        pre_filter.wait_for_ready().await.unwrap();
        let budget = LateSearchBudget::new(&pre_filter.mask(), k).stop_at();
        let mut found: Vec<usize> = candidates.iter().map(|hits| k - hits.missing()).collect();
        let is_active: Vec<bool> = found.iter().map(|&found| found < budget).collect();
        sequential_late_search(
            deltas,
            1,
            budget,
            &mut found,
            &is_active,
            candidates,
            metrics.as_ref(),
        )
        .await
        .unwrap();
    }

    /// Rows a restricted delta returns but its segment does not own count
    /// toward no query's budget, so the search goes on to the next delta, while
    /// rows the segment owns do count. The shared search takes the deltas'
    /// partitions round-robin and the sequential search one delta after
    /// another, so they stop at different partitions.
    #[rstest]
    #[case::shared_unowned(false, 12, vec![(1.0, 20)], vec![1], vec![1])]
    #[case::shared_owned(false, 11, vec![(1.0, 20)], vec![1], vec![1])]
    #[case::sequential_unowned(true, 12, vec![(1.0, 20)], vec![1, 2], vec![1])]
    #[case::sequential_owned(true, 11, vec![(2.0, 11)], vec![1, 2], vec![])]
    #[tokio::test]
    async fn test_late_search_does_not_count_unowned_rows(
        #[case] sequential: bool,
        #[case] owned_row: u64,
        #[case] expected_hits: Vec<(f32, u64)>,
        #[case] expected_first_searched: Vec<usize>,
        #[case] expected_second_searched: Vec<usize>,
    ) {
        let pre_filter = empty_prefilter().await;
        let (mut first, first_searched) =
            delta(vec![vec![], vec![10], vec![11]], 1, pre_filter.clone());
        first.seg_mask = Some(Arc::new(RowAddrMask::from_allowed(
            [owned_row].into_iter().collect::<RowAddrTreeMap>(),
        )));
        let (second, second_searched) =
            delta(vec![vec![], vec![20], vec![21]], 1, pre_filter.clone());
        let mut candidates = vec![TopHits::new(1)];
        run_late_search(sequential, &[first, second], 1, pre_filter, &mut candidates).await;
        assert_eq!(sorted_hits(&candidates[0]), expected_hits);
        assert_eq!(*first_searched.lock().unwrap(), expected_first_searched);
        assert_eq!(*second_searched.lock().unwrap(), expected_second_searched);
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
            first.seg_mask = Some(Arc::new(RowAddrMask::from_allowed(
                [10_u64].into_iter().collect::<RowAddrTreeMap>(),
            )));
        }
        let (mut second, second_searched) = delta(vec![vec![], vec![20]], 1, pre_filter.clone());
        second.seg_mask = Some(Arc::new(RowAddrMask::from_allowed(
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

    #[rstest]
    #[tokio::test]
    async fn test_late_search_skips_empty_ownership(#[values(false, true)] sequential: bool) {
        let pre_filter = empty_prefilter().await;
        let (mut delta, searched) = delta(vec![vec![], vec![10]], 1, pre_filter.clone());
        delta.seg_mask = Some(Arc::new(RowAddrMask::allow_nothing()));
        let mut candidates = vec![TopHits::new(1)];
        run_late_search(sequential, &[delta], 1, pre_filter, &mut candidates).await;
        assert!(searched.lock().unwrap().is_empty());
        assert!(candidates[0].iter().next().is_none());
    }
}
