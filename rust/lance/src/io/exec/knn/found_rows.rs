// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The rows a query found so far, by how near their partitions are.
//!
//! Late search ends when a query holds enough rows. The segments of an index do
//! not reach the same distance at the same time, so with a plain count a segment
//! that is ahead of the others, or that found its rows far from the query, ends
//! the search while another segment still has nearer partitions to probe. Each
//! segment therefore counts only the rows of partitions that come before its
//! next one.

use std::collections::BTreeMap;

use arrow_array::Float32Array;
use lance_index::vector::graph::OrderedFloat;

/// The place of a partition in the order in which a query probes the partitions
/// of all segments: by centroid distance, then by rank within the segment.
///
/// Segments that share their centroids rank them alike, so the partitions of
/// one centroid have the same position in every segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ProbePosition {
    centroid_distance: OrderedFloat,
    rank: usize,
}

impl ProbePosition {
    /// The position of a segment's partition at `rank`, given the centroid
    /// distances of its ranked partitions.
    pub(super) fn new(centroid_distances: &Float32Array, rank: usize) -> Self {
        let distance = centroid_distances.values().get(rank).copied();
        Self {
            centroid_distance: OrderedFloat(distance.unwrap_or(f32::INFINITY)),
            rank,
        }
    }

    /// The position of the farthest of a segment's `num_probes` nearest partitions.
    pub(super) fn farthest(centroid_distances: &Float32Array, num_probes: usize) -> Self {
        let num_probes = num_probes.min(centroid_distances.values().len());
        Self::new(centroid_distances, num_probes.saturating_sub(1))
    }
}

/// How many rows a query found, by the position of their partition.
#[derive(Debug)]
pub(super) struct FoundRows {
    k: usize,
    /// Partitions beyond the nearest ones that hold `k` rows are dropped, so there
    /// are at most `k`. Segments that share their centroids have partitions at the
    /// same position, whose rows are summed.
    partitions: BTreeMap<ProbePosition, usize>,
    num_rows: usize,
}

impl FoundRows {
    pub(super) fn new(k: usize) -> Self {
        Self {
            k,
            partitions: BTreeMap::new(),
            num_rows: 0,
        }
    }

    pub(super) fn add(&mut self, position: ProbePosition, num_rows: usize) {
        if num_rows == 0 {
            return;
        }
        *self.partitions.entry(position).or_default() += num_rows;
        self.num_rows += num_rows;
        while let Some(farthest) = self.partitions.last_entry()
            && self.num_rows - farthest.get() >= self.k
        {
            self.num_rows -= farthest.remove();
        }
    }

    /// Add the rows of several partitions.
    pub(super) fn extend(&mut self, found: Vec<(ProbePosition, usize)>) {
        for (position, num_rows) in found {
            self.add(position, num_rows);
        }
    }

    /// The number of rows found, exact while it is below `k`.
    pub(super) fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Whether the partitions before `position` hold `k` rows.
    pub(super) fn has_k_before(&self, position: ProbePosition) -> bool {
        self.num_rows >= self.k
            && self
                .partitions
                .last_key_value()
                .is_none_or(|(farthest, _)| *farthest < position)
    }

    /// Where the `k`-th row is: the position of its partition, and the share of
    /// the rows found there that it takes to reach it.
    pub(super) fn kth_row(&self) -> Option<(ProbePosition, f64)> {
        if self.num_rows < self.k {
            return None;
        }
        let (&position, &rows_there) = self.partitions.last_key_value()?;
        let missing = self.k - (self.num_rows - rows_there);
        Some((position, missing as f64 / rows_there as f64))
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn position(centroid_distance: f32, rank: usize) -> ProbePosition {
        ProbePosition {
            centroid_distance: OrderedFloat(centroid_distance),
            rank,
        }
    }

    #[rstest]
    #[case::nothing_found(&[], false)]
    #[case::too_few(&[(1.0, 0, 2)], false)]
    #[case::enough_nearer(&[(1.0, 0, 3)], true)]
    #[case::enough_nearer_in_parts(&[(1.0, 0, 1), (1.5, 1, 2)], true)]
    #[case::enough_but_farther(&[(3.0, 0, 3)], false)]
    #[case::one_of_them_farther(&[(1.0, 0, 2), (3.0, 1, 1)], false)]
    #[case::farther_rows_not_needed(&[(3.0, 1, 5), (1.0, 0, 3)], true)]
    #[case::same_partition_of_another_segment(&[(2.0, 4, 3)], false)]
    #[case::same_distance_earlier_rank(&[(2.0, 3, 3)], true)]
    #[case::same_distance_later_rank(&[(2.0, 5, 3)], false)]
    fn test_has_k_before(#[case] found: &[(f32, usize, usize)], #[case] expected: bool) {
        // The order in which the segments report their rows must not matter.
        for is_reversed in [false, true] {
            let mut rows = FoundRows::new(3);
            let mut found = found.to_vec();
            if is_reversed {
                found.reverse();
            }
            for (distance, rank, num_rows) in found {
                rows.add(position(distance, rank), num_rows);
            }
            assert_eq!(rows.has_k_before(position(2.0, 4)), expected);
        }
    }

    #[rstest]
    #[case::too_few(&[(1.0, 0, 2)], None)]
    #[case::all_rows_of_a_partition(&[(1.0, 0, 3)], Some((1.0, 0, 1.0)))]
    #[case::some_rows_of_a_partition(&[(1.0, 0, 12)], Some((1.0, 0, 0.25)))]
    #[case::after_nearer_rows(&[(1.0, 0, 2), (2.0, 1, 4)], Some((2.0, 1, 0.25)))]
    #[case::farther_rows_not_needed(&[(1.0, 0, 6), (2.0, 1, 1)], Some((1.0, 0, 0.5)))]
    #[case::one_partition_of_two_segments(&[(1.0, 0, 2), (1.0, 0, 4)], Some((1.0, 0, 0.5)))]
    fn test_kth_row(
        #[case] found: &[(f32, usize, usize)],
        #[case] expected: Option<(f32, usize, f64)>,
    ) {
        for is_reversed in [false, true] {
            let mut found: Vec<_> = found
                .iter()
                .map(|&(distance, rank, num_rows)| (position(distance, rank), num_rows))
                .collect();
            if is_reversed {
                found.reverse();
            }
            let mut rows = FoundRows::new(3);
            rows.extend(found);
            assert_eq!(
                rows.kth_row(),
                expected.map(|(distance, rank, share)| (position(distance, rank), share))
            );
        }
    }

    #[test]
    fn test_drops_partitions_that_are_not_needed() {
        let mut rows = FoundRows::new(4);
        for rank in (0..100).rev() {
            rows.add(position(rank as f32, rank), 1);
            rows.add(position(rank as f32, rank), 0);
        }
        assert_eq!(rows.partitions.len(), 4);
        assert_eq!(rows.num_rows(), 4);
        assert!(rows.has_k_before(position(4.0, 4)));
        assert!(!rows.has_k_before(position(3.0, 3)));
    }

    #[test]
    fn test_farthest_position_of_a_segment() {
        let distances = Float32Array::from(vec![1.0, 2.0, 5.0]);
        assert_eq!(ProbePosition::farthest(&distances, 2), position(2.0, 1));
        assert_eq!(
            ProbePosition::farthest(&distances, usize::MAX),
            position(5.0, 2)
        );
        let none = Float32Array::from(Vec::<f32>::new());
        assert_eq!(
            ProbePosition::farthest(&none, 4),
            position(f32::INFINITY, 0)
        );
    }
}
