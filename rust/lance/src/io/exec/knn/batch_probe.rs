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
//! 3. once all deltas finish, a query for which fewer than `k` rows can match at
//!    all returns the prefilter rows it has not seen directly. Any other query runs
//!    a *late* search: every delta probes further partitions in rank order, one at
//!    a time, until the partitions nearer than its next one, of all deltas
//!    together, hold `k` rows and it covers the spread of the matches (see
//!    [`super::match_spread`]), every row the prefilter allows was found, or it
//!    reaches `maximum_nprobes`. A delta for which this holds from the start
//!    probes nothing more.
//!
//! This module reproduces those rules for a batch of queries while sharing the
//! partition loads across queries. The early search is one shared scan per
//! delta. The late search runs in rounds: each still-active query contributes
//! its next few partitions (a *wave*), nearest first across the deltas, every
//! distinct partition in the round is loaded once, and each query then consumes
//! its wave in the same order and stops at the same partition a sequential search
//! would stop at. Rows from partitions after that cut are discarded, so a query's
//! rows depend neither on the wave width nor on the rest of the batch. The wave
//! width doubles per round, or takes everything up to the spread of the matches
//! once that is known, subject to a strict total probe cap across all queries and
//! deltas.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use arrow::datatypes::{Float32Type, UInt64Type};
use arrow_array::{Array, ArrayRef, Float32Array, RecordBatch, UInt32Array, cast::AsArray};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{ROW_ID, Result};
use lance_index::metrics::MetricsCollector;
use lance_index::prefilter::PreFilter;
use lance_index::scalar::minhash_lsh::{MinHashHit, TopHits};
use lance_index::vector::graph::OrderedFloat;
use lance_index::vector::{DIST_COL, Query, VectorIndex};
use roaring::RoaringBitmap;

use super::adaptive_probe::{AutoProbePolicy, FilteredProbeBudget, has_profiles};
use super::found_rows::{FoundRows, ProbePosition};
use super::match_spread::{SpreadBudget, count_matches};
use super::{
    AnnIndexMetrics, LateSearchBudget, SegmentFilter, UnseenRowSource, restrict_to_segment,
    retain_rows_with_vectors, segment_owns_rows,
};
use crate::index::prefilter::DatasetPreFilter;
use crate::index::vector::ivf::search_memory::{SegmentSearchMemory, with_search_memory};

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
    /// How far the late search has to go for the spread of the matches, when the
    /// batch measures it.
    spread: Option<SpreadBudget>,
}

impl QueryProbePlan {
    pub(super) fn early_partitions(&self) -> (Arc<UInt32Array>, Arc<Float32Array>) {
        (
            Arc::new(self.partitions.slice(0, self.early_end)),
            Arc::new(self.q_c_dists.slice(0, self.early_end)),
        )
    }

    /// Where the early search of this delta ended.
    pub(super) fn early_position(&self) -> ProbePosition {
        ProbePosition::farthest(&self.q_c_dists, self.early_end)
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
        self.spread = None;
    }

    /// Whether the late search of this delta stops after `num_probes` partitions.
    fn is_done(
        &self,
        candidates: &QueryCandidates,
        budget: &LateSearchBudget,
        num_probes: usize,
    ) -> bool {
        let next = ProbePosition::new(&self.q_c_dists, num_probes);
        budget.is_met(&candidates.found, next, || {
            self.spread
                .as_ref()
                .is_none_or(|spread| spread.is_met(&candidates.matches, num_probes))
        })
    }
}

/// One query's best rows and how near the partitions they came from are.
pub(super) struct QueryCandidates {
    pub(super) hits: TopHits,
    found: FoundRows,
    /// The rows that pass the prefilter in the probed partitions, returned or not,
    /// when the late search probes as far as these are spread.
    matches: FoundRows,
}

impl QueryCandidates {
    pub(super) fn new(k: usize) -> Self {
        Self {
            hits: TopHits::new(k),
            found: FoundRows::new(k),
            matches: FoundRows::new(k),
        }
    }

    /// Add the rows of the partition at `position`.
    pub(super) fn append(
        &mut self,
        batch: &RecordBatch,
        position: ProbePosition,
    ) -> DataFusionResult<()> {
        let num_rows = append_candidates(batch, &mut self.hits)?;
        self.found.add(position, num_rows);
        self.matches.add(position, num_rows);
        Ok(())
    }

    /// Add the rows of the early search of a delta, which ended at `position`, and
    /// the matches in its partitions.
    pub(super) fn append_early(
        &mut self,
        batch: &RecordBatch,
        position: ProbePosition,
        matches: Vec<(ProbePosition, usize)>,
    ) -> DataFusionResult<()> {
        let num_rows = append_candidates(batch, &mut self.hits)?;
        self.found.add(position, num_rows);
        self.matches.extend(matches);
        Ok(())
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
    /// Release the rankings late search will not read and return whether any
    /// query still joins this delta's late search.
    ///
    /// A query that already meets `budget` before this delta's next partition
    /// never probes it further: rows found later only bring that point nearer. So
    /// its ranking can go. Adaptive rankings cover every partition, so releasing
    /// them between early scans keeps the batch from holding a full ranking for
    /// every query of every delta until the early-search barrier.
    pub(super) fn retain_late_work(
        &mut self,
        candidates: &[QueryCandidates],
        budget: &LateSearchBudget,
    ) -> bool {
        for (plan, candidates) in self.plans.iter_mut().zip(candidates) {
            if !plan.partitions.is_empty()
                && (!plan.has_late_range() || plan.is_done(candidates, budget, plan.early_end))
            {
                plan.release();
            }
        }
        (0..self.plans.len()).any(|query_index| self.joins_late_search(query_index))
    }

    /// The matches in the partitions of each query's early search, if their spread
    /// is measured. A partition that several queries probed is counted once.
    pub(super) async fn count_early_matches(
        &self,
        metrics: &AnnIndexMetrics,
    ) -> Result<Vec<Vec<(ProbePosition, usize)>>> {
        let probed: BTreeSet<u32> = self
            .plans
            .iter()
            .filter(|plan| plan.spread.is_some())
            .flat_map(|plan| &plan.partitions.values()[..plan.early_end])
            .copied()
            .collect();
        let probed: Vec<u32> = probed.into_iter().collect();
        let counting: Vec<_> = probed
            .chunks(PARTITIONS_PER_COUNT)
            .map(|partition_ids| {
                count_matches(
                    &self.index,
                    partition_ids,
                    &self.filter.prefilter,
                    &metrics.index_metrics,
                )
            })
            .collect();
        let counts: Vec<Vec<usize>> = stream::iter(counting)
            .buffered(get_num_compute_intensive_cpus().max(1))
            .try_collect()
            .await?;
        let counts: HashMap<u32, usize> = probed.into_iter().zip(counts.concat()).collect();
        Ok(self
            .plans
            .iter()
            .map(|plan| {
                (0..plan.early_end)
                    .filter_map(|rank| {
                        let num_matches = *counts.get(&plan.partitions.value(rank))?;
                        Some((ProbePosition::new(&plan.q_c_dists, rank), num_matches))
                    })
                    .collect()
            })
            .collect())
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
    segment_filter: &SegmentFilter,
    is_spread_measured: bool,
) -> DataFusionResult<Vec<QueryProbePlan>> {
    let is_spread_measured = is_spread_measured && has_profiles(index.metric_type());
    let segment_prefilter = segment_filter.prefilter.as_ref();
    let row_share = segment_filter.row_share;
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
            let partitions = Arc::new(partitions);
            let q_c_dists = Arc::new(q_c_dists);
            let spread = if is_spread_measured {
                Some(SpreadBudget::try_new(
                    index.clone(),
                    &single_query,
                    partitions.clone(),
                    q_c_dists.clone(),
                    row_share,
                )?)
            } else {
                None
            };
            plans.push(QueryProbePlan {
                partitions,
                q_c_dists,
                early_end,
                late_end,
                spread,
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
/// copy 4 MiB. The round cap is the larger of this and the compute CPU count.
const MAX_LATE_PROBES_PER_ROUND: usize = 1024;

/// Partitions whose matches are counted in one job on the CPU pool.
const PARTITIONS_PER_COUNT: usize = 32;

struct LateSearchProgress {
    /// Per delta and query, the rank of the next partition to consume.
    cursor: Vec<Vec<usize>>,
    /// Per query, how many partitions its next round probes for each delta that
    /// has some left. They go to the nearest partitions, whichever delta holds them.
    wave: Vec<usize>,
    /// The query a round considers first.
    next_query: usize,
}

impl LateSearchProgress {
    fn new(deltas: &[BatchDelta], query_count: usize) -> Self {
        Self {
            cursor: deltas
                .iter()
                .map(|delta| delta.plans.iter().map(|plan| plan.early_end).collect())
                .collect(),
            wave: vec![1; query_count],
            next_query: 0,
        }
    }

    /// The nearest partition a query has left once it consumed `ahead[d]` more
    /// partitions of each delta `d`: its position and its delta. Deltas that stop
    /// before their next partition, given its `candidates`, have none left.
    fn nearest(
        &self,
        deltas: &[BatchDelta],
        query_index: usize,
        ahead: &[usize],
        candidates: &QueryCandidates,
        budget: &LateSearchBudget,
    ) -> Option<(ProbePosition, usize)> {
        deltas
            .iter()
            .enumerate()
            .filter_map(|(delta_index, delta)| {
                let plan = &delta.plans[query_index];
                let rank = self.cursor[delta_index][query_index] + ahead[delta_index];
                (rank < plan.late_end && !plan.is_done(candidates, budget, rank))
                    .then(|| (ProbePosition::new(&plan.q_c_dists, rank), delta_index))
            })
            .min()
    }

    /// Pick the probes of the next round: per delta, the queries that probe it and
    /// how many of their next partitions they probe.
    ///
    /// Admit whole queries, rotating the first query between rounds so none
    /// starves. Only a query whose own wave exceeds the cap is clipped.
    fn plan_round(
        &mut self,
        deltas: &[BatchDelta],
        candidates: &[QueryCandidates],
        is_active: &[bool],
        budget: &LateSearchBudget,
        max_probes: usize,
    ) -> Vec<Vec<(usize, usize)>> {
        let mut round = vec![Vec::new(); deltas.len()];
        let query_count = self.wave.len();
        debug_assert!(
            !deltas.is_empty() && query_count > 0,
            "late search plans rounds only when some query joins some delta"
        );
        debug_assert!(max_probes > 0, "late-search probe cap must be positive");
        let mut remaining_probes = max_probes;
        let mut widths = vec![0; deltas.len()];
        for step in 0..query_count {
            let query_index = (self.next_query + step) % query_count;
            if !is_active[query_index] {
                continue;
            }
            let candidates = &candidates[query_index];
            widths.fill(0);
            let open_deltas = deltas
                .iter()
                .zip(&self.cursor)
                .filter(|(delta, cursor)| {
                    let plan = &delta.plans[query_index];
                    let next = cursor[query_index];
                    next < plan.late_end && !plan.is_done(candidates, budget, next)
                })
                .count();
            // The spread of k matches tells how far to go: no need to feel the way.
            let is_spread_known = candidates.matches.kth_row().is_some()
                && deltas
                    .iter()
                    .any(|delta| delta.plans[query_index].spread.is_some());
            let max_demand = if is_spread_known {
                max_probes
            } else {
                self.wave[query_index]
                    .saturating_mul(open_deltas)
                    .min(max_probes)
            };
            let mut demand = 0;
            while demand < max_demand
                && let Some((_, delta_index)) =
                    self.nearest(deltas, query_index, &widths, candidates, budget)
            {
                widths[delta_index] += 1;
                demand += 1;
            }
            if demand > remaining_probes {
                // Defer the whole query rather than admit some of its probes.
                self.next_query = query_index;
                return round;
            }
            for (delta_index, &width) in widths.iter().enumerate() {
                if width > 0 {
                    round[delta_index].push((query_index, width));
                }
            }
            remaining_probes -= demand;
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
/// queries under a shared probe cap. A query consumes the partitions of all
/// deltas nearest first and stops as soon as its budget is met.
///
/// `source` validates fragment ownership and indexable vectors before emitting
/// unseen rows. Test indices without a backing dataset have no source.
pub(super) async fn late_search(
    deltas: &[BatchDelta],
    dim: usize,
    k: usize,
    pre_filter: Arc<DatasetPreFilter>,
    candidates: &mut [QueryCandidates],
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
    let budget = LateSearchBudget::new(&prefilter_mask, k).with_distance_range_of(&deltas[0].query);

    let mut is_active: Vec<bool> = Vec::with_capacity(query_count);
    // Allowed rows that have a vector, read once for every query that needs them.
    let mut allowed_with_vectors: Option<HashSet<u64>> = None;
    for query_index in 0..query_count {
        if !needs_late[query_index] {
            is_active.push(false);
            continue;
        }
        // Rows found so far, counted like the single-query `initial_ids` (capped at k).
        let found = k - candidates[query_index].hits.missing();
        let emit_unseen = budget
            .can_emit_from_mask(found, &prefilter_mask, source)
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
                .hits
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
            candidates[query_index].hits.extend(unseen);
            is_active.push(false);
            continue;
        }
        is_active.push(true);
    }

    let max_wave = get_num_compute_intensive_cpus().max(1);
    let max_round_probes = MAX_LATE_PROBES_PER_ROUND.max(max_wave);
    let mut progress = LateSearchProgress::new(deltas, query_count);
    loop {
        let round = progress.plan_round(deltas, candidates, &is_active, &budget, max_round_probes);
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

        // Per query and delta, the probe results in rank order.
        let mut loaded = HashMap::new();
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
                loaded.insert((query_index, d), batches.into_iter());
            }
        }
        // Consume each query's partitions nearest first, stopping exactly like the
        // sequential search checks the budget before each partition.
        let no_lookahead = vec![0; deltas.len()];
        for (query_index, candidates) in candidates.iter_mut().enumerate() {
            let mut is_progress = false;
            while is_active[query_index]
                && let Some((position, d)) =
                    progress.nearest(deltas, query_index, &no_lookahead, candidates, &budget)
                && let Some(batch) = loaded.get_mut(&(query_index, d)).and_then(Iterator::next)
            {
                candidates.append(&batch, position)?;
                progress.cursor[d][query_index] += 1;
                is_progress = true;
            }
            if is_progress {
                progress.wave[query_index] =
                    progress.wave[query_index].saturating_mul(2).min(max_wave);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Mutex;

    use lance_select::{RowAddrMask, RowAddrTreeMap};
    use rstest::rstest;

    use super::super::tests::{
        PreparedThreadCapturingIndex, base_query, empty_prefilter, prefilter_with_mask,
        prepared_index_multi, prepared_metrics,
    };
    use super::*;
    use crate::io::exec::knn::KNN_INDEX_SCHEMA;
    use arrow_array::UInt64Array;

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
                spread: None,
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
                    row_share: 1.0,
                },
            },
            searched,
        )
    }

    /// A [`delta`] for one query, whose partitions with these centroid distances
    /// hold these rows. The rows of a partition start at its centroid distance.
    fn delta_at(partitions: &[(u32, Vec<u64>)], pre_filter: Arc<DatasetPreFilter>) -> BatchDelta {
        let partition_count = partitions.last().map_or(0, |(id, _)| *id as usize + 1);
        let mut row_ids = vec![vec![]; partition_count];
        for (id, rows) in partitions {
            row_ids[*id as usize] = rows.clone();
        }
        let (mut delta, _) = delta(row_ids, 1, pre_filter);
        let ids = || partitions.iter().map(|(id, _)| *id);
        let plan = &mut delta.plans[0];
        plan.partitions = Arc::new(UInt32Array::from_iter_values(ids()));
        plan.q_c_dists = Arc::new(Float32Array::from_iter_values(ids().map(|id| id as f32)));
        plan.late_end = partitions.len();
        delta
    }

    fn new_candidates(query_count: usize, k: usize) -> Vec<QueryCandidates> {
        (0..query_count).map(|_| QueryCandidates::new(k)).collect()
    }

    /// Candidates that an early search found in the nearest partition of a
    /// [`delta`].
    fn early_hits(k: usize, rows: &[(f32, u64)]) -> QueryCandidates {
        early_hits_at(k, rows, 0.0)
    }

    /// Candidates that the early search of a segment with one partition found, at
    /// this centroid distance.
    fn early_hits_at(k: usize, rows: &[(f32, u64)], centroid_distance: f32) -> QueryCandidates {
        let mut candidates = QueryCandidates::new(k);
        let position = ProbePosition::farthest(&Float32Array::from(vec![centroid_distance]), 1);
        candidates.append(&hits(rows), position).unwrap();
        candidates
    }

    fn hits(rows: &[(f32, u64)]) -> RecordBatch {
        let (distances, row_ids): (Vec<_>, Vec<_>) = rows.iter().copied().unzip();
        RecordBatch::try_new(
            KNN_INDEX_SCHEMA.clone(),
            vec![
                Arc::new(Float32Array::from(distances)),
                Arc::new(UInt64Array::from(row_ids)),
            ],
        )
        .unwrap()
    }

    fn budget(k: usize, prefilter_rows: Option<usize>) -> LateSearchBudget {
        LateSearchBudget {
            k,
            prefilter_rows,
            has_distance_range: false,
        }
    }

    /// The held hits as `(distance, row_id)`, ordered like the final output.
    fn sorted_hits(candidates: &QueryCandidates) -> Vec<(f32, u64)> {
        let mut hits: Vec<MinHashHit> = candidates.hits.iter().copied().collect();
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
                delta.filter.result_mask = Some(Arc::new(RowAddrMask::allow_nothing()));
            }
            let index = Arc::downgrade(&delta.index);
            let keys = Arc::downgrade(&delta.query.key);
            let partitions = Arc::downgrade(&delta.plans[0].partitions);
            let distances = Arc::downgrade(&delta.plans[0].q_c_dists);
            let candidates = new_candidates(2, 1);
            if delta.retain_late_work(&candidates, &budget(1, None)) {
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
        let mut candidates = vec![early_hits(1, &[(0.0, 7)]), QueryCandidates::new(1)];
        assert!(delta.retain_late_work(&candidates, &budget(1, None)));
        assert!(rankings[0].upgrade().is_none());
        assert!(rankings[1].upgrade().is_some());
        // A later delta's early rows complete query 1 as well.
        candidates[1] = early_hits(1, &[(0.5, 8)]);
        assert!(!delta.retain_late_work(&candidates, &budget(1, None)));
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
        let candidates = vec![early_hits(2, &[(0.0, 7)]), QueryCandidates::new(2)];
        assert!(delta.retain_late_work(&candidates, &budget(2, Some(1))));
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
        let candidates = new_candidates(2, 1);
        assert!(!delta.joins_late_search(0));
        assert!(!delta.retain_late_work(&candidates, &budget(1, None)));
    }

    /// The batch counterpart of
    /// `test_late_search_goes_as_far_as_the_matches_are_spread`.
    #[rstest]
    #[case::every_row_passes(3, |_| true, 3..6, 3)]
    // Three matches in the first partitions do not tell how far to go.
    #[case::one_row_per_partition_passes(3, |id| id % 10 == 0, 3..9, 1)]
    #[case::only_farther_rows_pass(11, |id| id >= 100, 11..12, 1)]
    #[tokio::test]
    async fn test_late_search_goes_as_far_as_the_matches_are_spread(
        #[case] initial_nprobes: usize,
        #[case] passes: fn(u64) -> bool,
        #[case] expected_partitions: Range<usize>,
        #[case] expected_first_round: usize,
    ) {
        let k = 4;
        let row_ids = (0..40)
            .map(|id| (id * 10..id * 10 + 10).collect())
            .collect();
        let allowed = (0..400u64).filter(|&id| passes(id)).collect();
        let pre_filter = prefilter_with_mask(Some(RowAddrMask::from_allowed(allowed))).await;
        let (mut delta, searched) = delta(row_ids, 1, pre_filter.clone());
        delta.query.k = k;
        let plan = &mut delta.plans[0];
        plan.early_end = initial_nprobes;
        plan.spread = Some(
            SpreadBudget::try_new(
                delta.index.clone(),
                &delta.query,
                plan.partitions.clone(),
                plan.q_c_dists.clone(),
                1.0,
            )
            .unwrap(),
        );
        let found: Vec<_> = (0..initial_nprobes as u64 * 10)
            .filter(|&id| passes(id))
            .map(|id| (0.0, id))
            .take(k)
            .collect();
        let found = hits(&found);
        let matches = delta
            .count_early_matches(&prepared_metrics())
            .await
            .unwrap();
        let mut candidates = new_candidates(1, k);
        candidates[0]
            .append_early(&found, delta.plans[0].early_position(), matches[0].clone())
            .unwrap();
        let deltas = [delta];
        let first_round = LateSearchProgress::new(&deltas, 1).plan_round(
            &deltas,
            &candidates,
            &[true],
            &budget(k, None),
            MAX_LATE_PROBES_PER_ROUND,
        );
        assert_eq!(first_round, vec![vec![(0, expected_first_round)]]);
        late_search(
            &deltas,
            1,
            k,
            pre_filter,
            &mut candidates,
            prepared_metrics().as_ref(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            *searched.lock().unwrap(),
            expected_partitions.collect::<Vec<_>>()
        );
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
        let mut candidates = new_candidates(query_count, 2);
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
        let mut candidates = new_candidates(query_count, 1);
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
        assert!(
            candidates
                .iter()
                .all(|query| query.hits.iter().next().is_none())
        );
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
        let mut candidates = new_candidates(query_count, 1);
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
        assert!(candidates.iter().all(|query| query.hits.missing() == 0));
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
        // No partition holds a row, so every query probes all of them.
        let candidates = new_candidates(query_count, 1);
        let is_active = vec![true; query_count];
        let budget = budget(1, None);
        let mut progress = LateSearchProgress::new(&deltas, query_count);
        progress.wave.fill(16);
        let expected_probes = query_count * delta_count * 32;
        let mut total_probes = 0;
        for _ in 0..=expected_probes {
            let round = progress.plan_round(&deltas, &candidates, &is_active, &budget, cap);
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
        let mut candidates = new_candidates(1, 2);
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

    /// A delta must not end the search for another one that has nearer partitions
    /// left, whichever of them comes first.
    #[rstest]
    // The deltas share their centroids: the partitions at distance 1 are one
    // cluster, and either delta alone holds k rows of it.
    #[case::same_centroids(
        &[(0, vec![]), (1, vec![11, 12])],
        &[(0, vec![]), (1, vec![10, 13])],
        vec![(1.0, 10), (1.0, 11)],
    )]
    // The delta with rows at distance 5 gets there with its first late probe, the
    // other one needs four probes to reach distance 4.
    #[case::nearer_partition_at_a_later_rank(
        &[(0, vec![]), (5, vec![50, 51])],
        &[(0, vec![]), (1, vec![]), (2, vec![]), (3, vec![]), (4, vec![40, 41]), (6, vec![60])],
        vec![(4.0, 40), (4.5, 41)],
    )]
    #[case::rows_of_both(
        &[(0, vec![]), (3, vec![30]), (7, vec![70, 71])],
        &[(0, vec![]), (1, vec![]), (2, vec![]), (4, vec![40]), (5, vec![50, 51])],
        vec![(3.0, 30), (4.0, 40)],
    )]
    #[tokio::test]
    async fn test_late_search_probes_deltas_nearest_first(
        #[case] first: &[(u32, Vec<u64>)],
        #[case] second: &[(u32, Vec<u64>)],
        #[case] expected: Vec<(f32, u64)>,
        #[values(false, true)] is_swapped: bool,
    ) {
        let pre_filter = empty_prefilter().await;
        let mut deltas = [first, second].map(|rows| delta_at(rows, pre_filter.clone()));
        if is_swapped {
            deltas.reverse();
        }
        let mut candidates = new_candidates(1, 2);
        late_search(
            &deltas,
            1,
            2,
            pre_filter,
            &mut candidates,
            prepared_metrics().as_ref(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(sorted_hits(&candidates[0]), expected);
    }

    /// The early search of one delta can find k rows farther away than the
    /// partitions another delta has left. The search then goes on in the latter,
    /// but not beyond the distance of these rows.
    #[rstest]
    #[case::nearer_rows_left(2.5, vec![(2.0, 20), (2.5, 21)])]
    #[case::no_nearer_partition_left(0.5, vec![(8.0, 80), (8.5, 81)])]
    #[case::rows_behind_the_early_ones(1.5, vec![(8.0, 80), (8.5, 81)])]
    #[tokio::test]
    async fn test_late_search_goes_on_before_far_early_rows(
        #[case] early_distance: f32,
        #[case] expected: Vec<(f32, u64)>,
    ) {
        let pre_filter = empty_prefilter().await;
        let mut delta = delta_at(
            &[
                (0, vec![]),
                (1, vec![]),
                (2, vec![20, 21]),
                (3, vec![30, 31]),
            ],
            pre_filter.clone(),
        );
        let mut candidates = vec![early_hits_at(2, &[(8.0, 80), (8.5, 81)], early_distance)];
        let has_nearer_partition = early_distance > 1.0;
        assert_eq!(
            delta.retain_late_work(&candidates, &budget(2, None)),
            has_nearer_partition
        );
        late_search(
            &[delta],
            1,
            2,
            pre_filter,
            &mut candidates,
            prepared_metrics().as_ref(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(sorted_hits(&candidates[0]), expected);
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
        let mut candidates = new_candidates(1, 4);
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
        let mut candidates = new_candidates(1, 1);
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
        let mut candidates = vec![early_hits(4, &[(0.0, 10)])];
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
        let mut candidates = new_candidates(1, 1);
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
        assert!(candidates[0].hits.iter().next().is_none());
    }
}
