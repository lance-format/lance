// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! How far a segment has to probe for the nearest matches of a filtered query.
//!
//! The Auto profiles tell how many partitions cover the `k` nearest rows. The
//! `k` nearest rows that pass a prefilter are some of the `k'` nearest rows, so
//! they take the budget of an unfiltered search for `k'` neighbors. Before the
//! search, [`super::adaptive_probe::FilteredProbeBudget`] can only assume that the filter passes the
//! same share of the rows everywhere. A filter that is related to the vectors,
//! such as a category, passes fewer rows near a query of another category. The
//! first `k` matches then come from the edge of a distant cluster, and nearer
//! ones are in partitions that rank a little lower.
//!
//! Once the probed partitions hold `k` matches, they show how far the matches
//! are spread: `k'` is the number of rows up to the `k`-th match, in the order in
//! which the partitions are probed.

use std::sync::{Arc, Mutex};

use arrow::datatypes::UInt64Type;
use arrow_array::{Float32Array, RecordBatch, UInt32Array, cast::AsArray};
use datafusion::error::Result as DataFusionResult;
use futures::{TryStreamExt, stream};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{ROW_ID, Result};
use lance_index::metrics::MetricsCollector;
use lance_index::prefilter::PreFilter;
use lance_index::vector::{Query, VectorIndex};

use super::adaptive_probe::UnfilteredProbeBudgets;
use super::found_rows::{FoundRows, ProbePosition};
use super::search_admitted_partitions;
use crate::index::vector::ivf::search_memory::{SegmentSearchMemory, partition_memory};

/// Count the rows of each partition that pass `prefilter`.
///
/// Meant for partitions that were just searched, whose row ids are usually
/// cached. Those of the others are read again, so a partition takes memory like
/// in a search, until its rows are counted.
pub(super) async fn count_matches(
    index: &Arc<dyn VectorIndex>,
    partition_ids: &[u32],
    prefilter: &Arc<dyn PreFilter>,
    memory: Option<&SegmentSearchMemory>,
    metrics: &dyn MetricsCollector,
) -> Result<Vec<usize>> {
    prefilter.wait_for_ready().await?;
    if prefilter.selects_nothing() {
        return Ok(vec![0; partition_ids.len()]);
    }
    search_admitted_partitions(
        stream::iter(0..partition_ids.len()),
        Arc::new(UInt32Array::from(partition_ids.to_vec())),
        memory.cloned(),
        get_num_compute_intensive_cpus().max(1),
        |idx| async move {
            let rows = index
                .partition_reader(partition_ids[idx] as usize, false, metrics)
                .await?;
            let batches: Vec<RecordBatch> = rows.try_collect().await?;
            let prefilter = prefilter.clone();
            let reservation = partition_memory();
            spawn_cpu(move || {
                let mut offsets = Vec::new();
                let num_matches = batches
                    .iter()
                    .map(|batch| {
                        let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>();
                        prefilter.filter_row_offsets_into(row_ids.values(), &mut offsets);
                        offsets.len()
                    })
                    .sum::<usize>();
                drop((batches, reservation));
                Ok(num_matches)
            })
            .await
        },
    )
    .try_collect()
    .await
}

/// The probe budget of one segment for the measured spread of the matches.
pub(super) struct SpreadBudget {
    index: Arc<dyn VectorIndex>,
    partitions: Arc<UInt32Array>,
    q_c_dists: Arc<Float32Array>,
    /// The share of the rows of all segments that this one holds.
    row_share: f64,
    k: usize,
    budgets: UnfilteredProbeBudgets,
    /// Where the `k`-th match was in the last call, and the budget for it.
    last: Mutex<Option<((ProbePosition, f64), usize)>>,
}

impl SpreadBudget {
    pub(super) fn try_new(
        index: Arc<dyn VectorIndex>,
        query: &Query,
        partitions: Arc<UInt32Array>,
        q_c_dists: Arc<Float32Array>,
        row_share: f64,
    ) -> DataFusionResult<Self> {
        let budgets =
            UnfilteredProbeBudgets::try_new(query, q_c_dists.values(), index.metric_type())?;
        Ok(Self {
            index,
            partitions,
            q_c_dists,
            row_share,
            k: query.k,
            budgets,
            last: Mutex::new(None),
        })
    }

    /// The matches in the nearest `num_probes` partitions, which were searched, up
    /// to the partition that holds the `k`-th one.
    pub(super) async fn count_nearest(
        &self,
        num_probes: usize,
        prefilter: &Arc<dyn PreFilter>,
        memory: Option<&SegmentSearchMemory>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<(ProbePosition, usize)>> {
        let partitions = &self.partitions.values()[..num_probes];
        let mut matches = Vec::new();
        let mut total = 0;
        let mut wave = 1;
        while total < self.k && matches.len() < num_probes {
            let start = matches.len();
            let end = num_probes.min(start + wave);
            let wave_partitions = &partitions[start..end];
            let counts =
                count_matches(&self.index, wave_partitions, prefilter, memory, metrics).await?;
            for (rank, num_matches) in (start..end).zip(counts) {
                matches.push((ProbePosition::new(&self.q_c_dists, rank), num_matches));
                total += num_matches;
            }
            wave *= 2;
        }
        Ok(matches)
    }

    /// Whether the nearest `num_probes` partitions are enough for the spread of
    /// the `matches` found so far. False until there are `k`.
    ///
    /// More matches only bring the `k`-th one nearer, so this stays true.
    pub(super) fn is_met(&self, matches: &FoundRows, num_probes: usize) -> bool {
        let Some(kth) = matches.kth_row() else {
            return false;
        };
        let mut last = self.last.lock().unwrap();
        let budget = match *last {
            Some((known, budget)) if known == kth => budget,
            last => {
                // A segment holds only a part of the rows around the query. Scaled to
                // the whole index, the budget does not depend on how it is segmented.
                let neighbors = self.rows_up_to(kth) / self.row_share;
                let budget = self.budgets.for_neighbors(neighbors);
                // The profiles cross for some queries. A nearer match must not raise the
                // budget there, or a segment that stopped would have to go on.
                last.map_or(budget, |(_, previous)| budget.min(previous))
            }
        };
        *last = Some((kth, budget));
        num_probes >= budget
    }

    /// The rows of the partitions before `position`, plus `share` of those in the
    /// partition at `position`.
    fn rows_up_to(&self, (position, share): (ProbePosition, f64)) -> f64 {
        let mut num_rows = 0.0;
        for (rank, &partition_id) in self.partitions.values().iter().enumerate() {
            let current = ProbePosition::new(&self.q_c_dists, rank);
            if current > position {
                break;
            }
            let size = self.index.partition_size(partition_id as usize) as f64;
            num_rows += if current == position {
                share * size
            } else {
                size
            };
        }
        num_rows
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use lance_index::metrics::NoOpMetricsCollector;
    use lance_select::RowAddrMask;

    use super::super::tests::{FixedPreFilter, base_query, prepared_index_multi};
    use super::*;

    const NUM_PARTITIONS: usize = 40;
    const PARTITION_ROWS: usize = 10;
    const K: usize = 4;

    fn query() -> Query {
        let mut query = base_query();
        query.k = K;
        query.minimum_nprobes = 1;
        query.maximum_nprobes = None;
        query
    }

    /// The budget of a segment whose nearest partition is at the query.
    fn budget_for(query: &Query, index: Arc<dyn VectorIndex>, row_share: f64) -> SpreadBudget {
        SpreadBudget::try_new(
            index,
            query,
            Arc::new(UInt32Array::from_iter_values(0..NUM_PARTITIONS as u32)),
            Arc::new(distances()),
            row_share,
        )
        .unwrap()
    }

    fn even_index() -> Arc<dyn VectorIndex> {
        prepared_index_multi(vec![vec![0; PARTITION_ROWS]; NUM_PARTITIONS]).0
    }

    fn distances() -> Float32Array {
        Float32Array::from_iter_values((0..NUM_PARTITIONS).map(|rank| rank as f32))
    }

    #[rstest]
    // The filter passes most rows: 4 of the 8 matches are in half a partition.
    #[case::nearest_partition(&[(0, 8)], 1.0, 5.0)]
    #[case::two_partitions(&[(0, 2), (1, 4)], 1.0, 15.0)]
    #[case::other_cluster(&[(9, 8)], 1.0, 95.0)]
    #[case::kth_match_far_away(&[(0, 3), (29, 1)], 1.0, 300.0)]
    #[case::matches_behind_the_kth(&[(9, 8), (12, 8)], 1.0, 95.0)]
    // The other half of the rows is spread alike in another segment.
    #[case::half_of_the_rows(&[(9, 8)], 0.5, 190.0)]
    fn test_covers_the_rows_up_to_the_kth_match(
        #[case] matches: &[(usize, usize)],
        #[case] row_share: f64,
        #[case] neighbors: f64,
    ) {
        let budget = budget_for(&query(), even_index(), row_share);
        let expected = budget.budgets.for_neighbors(neighbors);
        // Matches that are reported later only bring the k-th one nearer.
        let mut found = FoundRows::new(K);
        let mut previous = usize::MAX;
        for &(rank, num_rows) in matches.iter().rev() {
            found.add(ProbePosition::new(&distances(), rank), num_rows);
            let needed = (0..=NUM_PARTITIONS)
                .find(|&num_probes| budget.is_met(&found, num_probes))
                .unwrap_or(usize::MAX);
            assert!(needed <= previous, "{needed} partitions after {previous}");
            previous = needed;
        }
        assert_eq!(previous, expected);
    }

    #[rstest]
    #[case::none_searched(0, None)]
    #[case::fewer_than_k(8, None)]
    #[case::ends_in_the_last_one(9, Some((8, 1.0)))]
    #[case::does_not_depend_on_farther_ones(40, Some((8, 1.0)))]
    #[tokio::test]
    async fn test_counts_the_matches_of_searched_partitions(
        #[case] num_probes: usize,
        #[case] expected: Option<(usize, f64)>,
    ) {
        let (index, ..) = prepared_index_multi((0..40).map(|id| vec![id]).collect());
        // One match in each of these partitions, and k is 4.
        let allowed = [1, 2, 5, 8, 9, 30].iter().collect();
        let prefilter: Arc<dyn PreFilter> =
            Arc::new(FixedPreFilter(Arc::new(RowAddrMask::from_allowed(allowed))));
        let nearest = budget_for(&query(), index, 1.0)
            .count_nearest(num_probes, &prefilter, None, &NoOpMetricsCollector)
            .await
            .unwrap();
        let mut found = FoundRows::new(K);
        found.extend(nearest);
        let expected =
            expected.map(|(rank, share)| (ProbePosition::new(&distances(), rank), share));
        assert_eq!(found.kth_row(), expected);
    }

    /// Neighboring profiles can give fewer neighbors a larger budget. A nearer
    /// match must not reopen a segment that could stop.
    #[test]
    fn test_nearer_match_never_raises_the_budget() {
        let budget_for_matches_at = |ranks: &[usize]| {
            let mut budget = budget_for(&query(), even_index(), 1.0);
            // 30 partitions for up to 200 neighbors, 10 for more.
            budget.budgets = UnfilteredProbeBudgets([1, 30, 30, 10, 10, 10, 10, 10]);
            let mut found = FoundRows::new(K);
            let mut needed = None;
            for &rank in ranks {
                found.add(ProbePosition::new(&distances(), rank), K);
                needed = (0..=NUM_PARTITIONS).find(|&num_probes| budget.is_met(&found, num_probes));
            }
            needed
        };
        assert_eq!(budget_for_matches_at(&[4]), Some(30));
        assert_eq!(budget_for_matches_at(&[24]), Some(10));
        assert_eq!(budget_for_matches_at(&[24, 4]), Some(10));
    }

    #[test]
    fn test_goes_on_below_k_matches() {
        let budget = budget_for(&query(), even_index(), 1.0);
        let mut found = FoundRows::new(K);
        found.add(ProbePosition::new(&distances(), 0), K - 1);
        assert!(!budget.is_met(&found, NUM_PARTITIONS));
    }
}
