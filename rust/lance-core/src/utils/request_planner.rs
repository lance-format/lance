// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Workload-aware request planning (WaRP) for remote range reads.
//!
//! A reader that needs several byte intervals of one object must decide how to
//! turn them into range reads. One read per interval pays the fixed per-request
//! latency (and, on object stores, the per-request charge) many times; one read
//! spanning everything pays for every byte in between. This module solves that
//! choice as a per-request optimization, following
//!
//! > Wan, Zeng, Qiao, Zhang. *WaRP: Workload-Aware Request Planning for Vector
//! > Retrieval on Object Storage.* PVLDB 20 (arXiv:2610.29689).
//!
//! # Problem
//!
//! Given sorted, disjoint intervals `[l_i, r_i)`, a plan cuts them into
//! `K <= K_max` contiguous groups; each group becomes one read
//! `[l_first, r_last)`. A [`RequestTimeModel`] `τ(ℓ)` estimates the completion
//! time of one read of `ℓ` bytes. With `W` the sum and `B` the maximum of `τ`
//! over the plan's reads, the planner minimizes
//!
//! ```text
//! T_P = W / P + (1 - 1/P) * B
//! ```
//!
//! where `P` estimates how many reads of the request run concurrently. `P = 1`
//! is the serial objective `W`; `P -> ∞` approaches the parallel objective `B`.
//!
//! # Algorithm
//!
//! * Minimum `W` under a cap `B <= β` (the paper's Algorithm 1): a dynamic
//!   program over prefixes. With a request budget it is layered by request
//!   count and uses the divide-and-conquer optimization, which is exact because
//!   a convex `τ` makes the group cost satisfy the quadrangle inequality. With
//!   no budget the count constraint is vacuous, so the planner runs the same
//!   recurrence without the count dimension.
//! * Minimum `B` (Algorithm 2): binary search on the largest read span with a
//!   greedy feasibility test.
//! * Finite `P` (Algorithm 3): best-first adaptive search over the `(B, W)`
//!   frontier between those two plans, which returns a plan within `1 + ε` of
//!   the optimal `T_P`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::num::NonZeroUsize;
use std::ops::Range;

use crate::{Error, Result};

/// Bound on frontier expansions. The adaptive search terminates for every
/// `ε > 0` (each expansion finds a new frontier point or halves a segment's
/// open interval), but floating point can stall the halving of a segment
/// whose ends nearly coincide; the best plan found so far is returned then.
const MAX_FRONTIER_EXPANSIONS: usize = 1024;

/// One affine piece `overhead_ms + ms_per_byte * ℓ` of a [`RequestTimeModel`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RequestTimeSegment {
    /// Estimated time of a zero-byte read on this piece, in milliseconds.
    pub overhead_ms: f64,
    /// Estimated transfer time per byte on this piece, in milliseconds.
    pub ms_per_byte: f64,
}

/// The request-time surrogate `τ(ℓ)`: the estimated completion time, in
/// milliseconds, of one range read of `ℓ` bytes.
///
/// `τ` is the upper envelope (pointwise maximum) of affine pieces with
/// non-negative slopes, so it is nondecreasing and convex. Both properties are
/// required: monotonicity makes the minimum-`B` search exact and convexity
/// makes the divide-and-conquer dynamic program exact. A convex piecewise-linear
/// fit of measured latencies is the paper's recommended same-region surrogate.
///
/// ```
/// # use lance_core::utils::request_planner::{RequestTimeModel, RequestTimeSegment};
/// let model = RequestTimeModel::try_new(vec![RequestTimeSegment {
///     overhead_ms: 20.0,
///     ms_per_byte: 1e-5,
/// }])?;
/// assert_eq!(model.estimate_ms(1_000_000), 30.0);
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct RequestTimeModel {
    segments: Vec<RequestTimeSegment>,
}

impl RequestTimeModel {
    /// Build a model from its affine pieces. Every piece needs a finite,
    /// non-negative overhead and slope.
    pub fn try_new(segments: Vec<RequestTimeSegment>) -> Result<Self> {
        if segments.is_empty() {
            return Err(Error::invalid_input(
                "a request time model needs at least one segment",
            ));
        }
        for (index, segment) in segments.iter().enumerate() {
            let is_valid = |value: f64| value.is_finite() && value >= 0.0;
            if !is_valid(segment.overhead_ms) || !is_valid(segment.ms_per_byte) {
                return Err(Error::invalid_input(format!(
                    "request time segment {index} must have a finite, non-negative overhead_ms \
                     and ms_per_byte, got overhead_ms={} and ms_per_byte={}",
                    segment.overhead_ms, segment.ms_per_byte
                )));
            }
        }
        Ok(Self { segments })
    }

    /// The paper's convex fit of same-region Amazon S3 range-read latency: a
    /// 28.8 ms fixed cost and 2.8 ms/MiB below 3 MiB, 10.5 ms/MiB above.
    pub fn s3_same_region() -> Self {
        Self {
            segments: vec![
                RequestTimeSegment {
                    overhead_ms: 28.849_557_293_569_053,
                    ms_per_byte: 2.824_569_398_517_584e-6,
                },
                RequestTimeSegment {
                    overhead_ms: 6.266_035_367_002_434,
                    ms_per_byte: 1.000_367_767_697_224_3e-5,
                },
            ],
        }
    }

    /// Parse a model written as comma-separated `overhead_ms:ms_per_mib`
    /// pieces, e.g. `"28.85:2.96,6.27:10.49"`.
    pub fn parse(value: &str) -> Result<Self> {
        let segments = value
            .split(',')
            .map(|piece| {
                let parsed = piece.split_once(':').and_then(|(overhead, rate)| {
                    Some((
                        overhead.trim().parse::<f64>().ok()?,
                        rate.trim().parse::<f64>().ok()?,
                    ))
                });
                let (overhead_ms, ms_per_mib) = parsed.ok_or_else(|| {
                    Error::invalid_input(format!(
                        "request time model piece {piece:?} in {value:?} is not \
                         `overhead_ms:ms_per_mib`"
                    ))
                })?;
                Ok(RequestTimeSegment {
                    overhead_ms,
                    ms_per_byte: ms_per_mib / (1024.0 * 1024.0),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Self::try_new(segments)
    }

    /// The affine pieces whose upper envelope is `τ`, as given to
    /// [`Self::try_new`].
    ///
    /// ```
    /// # use lance_core::utils::request_planner::RequestTimeModel;
    /// let model = RequestTimeModel::parse("20:1,5:4")?;
    /// assert_eq!(model.segments().len(), 2);
    /// assert_eq!(model.segments()[0].overhead_ms, 20.0);
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn segments(&self) -> &[RequestTimeSegment] {
        &self.segments
    }

    /// `τ(bytes)`, the estimated completion time of one read, in milliseconds.
    pub fn estimate_ms(&self, bytes: u64) -> f64 {
        let bytes = bytes as f64;
        self.segments
            .iter()
            .map(|segment| segment.overhead_ms + segment.ms_per_byte * bytes)
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

impl Default for RequestTimeModel {
    fn default() -> Self {
        Self::s3_same_region()
    }
}

/// Parameters of a [`RequestPlanner`].
#[derive(Debug, Clone, PartialEq)]
pub struct RequestPlannerConfig {
    /// `P`: how many reads of one request are expected to run concurrently.
    /// Must be finite and at least 1. The paper's default is the I/O
    /// concurrency limit divided by the number of concurrent queries.
    pub parallelism: f64,
    /// `K_max`: the most reads a plan may use. `None` leaves the count
    /// unbounded (each read still covers whole intervals).
    pub max_requests: Option<NonZeroUsize>,
    /// `ε`: the returned plan's `T_P` is within `1 + ε` of the optimum. Must be
    /// finite and positive; smaller values evaluate more frontier points.
    pub epsilon: f64,
    /// The request-time surrogate `τ`.
    pub request_time: RequestTimeModel,
}

impl Default for RequestPlannerConfig {
    /// `P = 64` (Lance's default cloud I/O parallelism, and the paper's
    /// end-to-end setting), no request budget, `ε = 0.05`, and the paper's
    /// same-region S3 surrogate.
    fn default() -> Self {
        Self {
            parallelism: 64.0,
            max_requests: None,
            epsilon: 0.05,
            request_time: RequestTimeModel::default(),
        }
    }
}

/// A merge plan returned by [`RequestPlanner::plan`].
#[derive(Debug, Clone, PartialEq)]
pub struct RequestPlan {
    /// The reads to issue, sorted and disjoint. Each covers whole input
    /// intervals and every input interval lies in exactly one read.
    pub ranges: Vec<Range<u64>>,
    /// `W`: the sum of the reads' estimated times, in milliseconds.
    pub total_time_ms: f64,
    /// `B`: the largest estimated time of one read, in milliseconds.
    pub slowest_time_ms: f64,
    /// `T_P`: the planning objective, in milliseconds.
    pub objective_ms: f64,
}

/// Plans range reads with WaRP; see the [module documentation](self).
///
/// ```
/// # use lance_core::utils::request_planner::{RequestPlanner, RequestPlannerConfig};
/// let planner = RequestPlanner::try_new(RequestPlannerConfig::default())?;
/// // Two 4 KiB reads 4 KiB apart are one read; a third 1 GiB away is not.
/// let plan = planner.plan(&[0..4096, 8192..12288, (1 << 30)..(1 << 30) + 4096])?;
/// assert_eq!(plan.ranges, vec![0..12288, (1 << 30)..(1 << 30) + 4096]);
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct RequestPlanner {
    config: RequestPlannerConfig,
}

impl RequestPlanner {
    pub fn try_new(config: RequestPlannerConfig) -> Result<Self> {
        if !config.parallelism.is_finite() || config.parallelism < 1.0 {
            return Err(Error::invalid_input(format!(
                "request planner parallelism must be finite and at least 1, got {}",
                config.parallelism
            )));
        }
        if !config.epsilon.is_finite() || config.epsilon <= 0.0 {
            return Err(Error::invalid_input(format!(
                "request planner epsilon must be finite and positive, got {}",
                config.epsilon
            )));
        }
        Ok(Self { config })
    }

    pub fn config(&self) -> &RequestPlannerConfig {
        &self.config
    }

    /// Plan the reads for `intervals`, which must be non-empty ranges sorted
    /// by start with no overlap (touching ranges are allowed).
    pub fn plan(&self, intervals: &[Range<u64>]) -> Result<RequestPlan> {
        for (index, interval) in intervals.iter().enumerate() {
            if interval.start >= interval.end {
                return Err(Error::invalid_input(format!(
                    "request planner interval {index} ({interval:?}) is empty"
                )));
            }
        }
        if let Some(index) = intervals
            .windows(2)
            .position(|pair| pair[0].end > pair[1].start)
        {
            return Err(Error::invalid_input(format!(
                "request planner intervals must be sorted and disjoint, but interval {index} \
                 ({:?}) ends after interval {} ({:?}) starts",
                intervals[index],
                index + 1,
                intervals[index + 1]
            )));
        }
        if intervals.is_empty() {
            return Ok(RequestPlan {
                ranges: Vec::new(),
                total_time_ms: 0.0,
                slowest_time_ms: 0.0,
                objective_ms: 0.0,
            });
        }
        let instance = Instance::new(intervals, &self.config.request_time);
        let plan = self.search_frontier(&instance)?;
        Ok(RequestPlan {
            ranges: plan.ranges(&instance),
            total_time_ms: plan.total,
            slowest_time_ms: plan.slowest,
            objective_ms: self.objective(plan.slowest, plan.total),
        })
    }

    fn objective(&self, slowest: f64, total: f64) -> f64 {
        let parallelism = self.config.parallelism;
        total / parallelism + (1.0 - 1.0 / parallelism) * slowest
    }

    /// The paper's Algorithm 3: best-first search of the `(B, W)` frontier
    /// between the minimum-`B` and minimum-`W` plans.
    fn search_frontier(&self, instance: &Instance<'_>) -> Result<Plan> {
        let num_intervals = instance.len();
        let max_requests = self
            .config
            .max_requests
            .map_or(num_intervals, |max| max.get().min(num_intervals));
        let solve = |cap: f64| {
            if max_requests >= num_intervals {
                min_total_unbounded(instance, cap)
            } else {
                min_total_layered(instance, max_requests, cap)
            }
        };

        let min_slowest = instance.estimate(min_bottleneck_span(instance, max_requests));
        let left = solve(min_slowest).ok_or_else(|| {
            Error::internal(format!(
                "request planner found no plan of at most {max_requests} reads under the \
                 minimum bottleneck {min_slowest} ms for {num_intervals} intervals"
            ))
        })?;
        let right = solve(f64::INFINITY).ok_or_else(|| {
            Error::internal(format!(
                "request planner found no plan of at most {max_requests} reads for \
                 {num_intervals} intervals"
            ))
        })?;

        let mut frontier = BinaryHeap::new();
        frontier.push(Segment::new(
            self,
            min_slowest,
            left.total,
            right.slowest,
            right.total,
        ));
        let mut best = if self.objective(right.slowest, right.total)
            < self.objective(left.slowest, left.total)
        {
            right
        } else {
            left
        };
        let mut best_objective = self.objective(best.slowest, best.total);

        for _ in 0..MAX_FRONTIER_EXPANSIONS {
            let Some(segment) = frontier.pop() else {
                break;
            };
            if best_objective <= (1.0 + self.config.epsilon) * segment.lower_bound {
                break;
            }
            let cap = (segment.left_cap + segment.right_slowest) / 2.0;
            // `cap` is at least the minimum bottleneck, so a plan exists.
            let Some(middle) = solve(cap) else {
                break;
            };
            if middle.slowest > segment.left_cap {
                let middle_objective = self.objective(middle.slowest, middle.total);
                frontier.push(Segment::new(
                    self,
                    segment.left_cap,
                    segment.left_total,
                    middle.slowest,
                    middle.total,
                ));
                frontier.push(Segment::new(
                    self,
                    middle.slowest,
                    middle.total,
                    segment.right_slowest,
                    segment.right_total,
                ));
                if middle_objective < best_objective {
                    best_objective = middle_objective;
                    best = middle;
                }
            } else {
                // The minimum `W` is flat on (left_cap, cap]: no frontier
                // point lies there, so move the left cap up.
                frontier.push(Segment::new(
                    self,
                    cap,
                    segment.left_total,
                    segment.right_slowest,
                    segment.right_total,
                ));
            }
        }
        Ok(best)
    }
}

/// An unexplored stretch of the `(B, W)` frontier: no plan in it has
/// `B < left_cap` or `W < right_total`.
struct Segment {
    lower_bound: f64,
    left_cap: f64,
    left_total: f64,
    right_slowest: f64,
    right_total: f64,
}

impl Segment {
    fn new(
        planner: &RequestPlanner,
        left_cap: f64,
        left_total: f64,
        right_slowest: f64,
        right_total: f64,
    ) -> Self {
        Self {
            lower_bound: planner.objective(left_cap, right_total),
            left_cap,
            left_total,
            right_slowest,
            right_total,
        }
    }
}

// `BinaryHeap` is a max-heap; order segments so the smallest lower bound pops
// first.
impl Ord for Segment {
    fn cmp(&self, other: &Self) -> Ordering {
        other.lower_bound.total_cmp(&self.lower_bound)
    }
}

impl PartialOrd for Segment {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Segment {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Segment {}

/// The intervals of one planning problem, with group costs in prefix form:
/// `cost(t, i)` is one read covering intervals `t..i`.
struct Instance<'a> {
    starts: Vec<u64>,
    ends: Vec<u64>,
    model: &'a RequestTimeModel,
}

impl<'a> Instance<'a> {
    fn new(intervals: &[Range<u64>], model: &'a RequestTimeModel) -> Self {
        Self {
            starts: intervals.iter().map(|interval| interval.start).collect(),
            ends: intervals.iter().map(|interval| interval.end).collect(),
            model,
        }
    }

    fn len(&self) -> usize {
        self.starts.len()
    }

    fn estimate(&self, bytes: u64) -> f64 {
        self.model.estimate_ms(bytes)
    }

    fn cost(&self, first: usize, end: usize) -> f64 {
        self.estimate(self.ends[end - 1] - self.starts[first])
    }

    /// For each prefix end `i` (index `i`, `1..=n`), the smallest `t` whose
    /// read `t..i` costs at most `cap`; `None` when some single interval
    /// exceeds `cap`, which makes every plan infeasible. Entry 0 is unused.
    fn first_feasible_splits(&self, cap: f64) -> Option<Vec<usize>> {
        let num_intervals = self.len();
        let mut first_splits = vec![0; num_intervals + 1];
        let mut split = 0;
        for (end, first_split) in first_splits.iter_mut().enumerate().skip(1) {
            if self.cost(end - 1, end) > cap {
                return None;
            }
            // A longer prefix only lengthens the read from `split`, so the
            // smallest feasible split never moves left.
            while self.cost(split, end) > cap {
                split += 1;
            }
            *first_split = split;
        }
        Some(first_splits)
    }
}

/// A plan as the exclusive interval index each read ends at, with its `W`
/// and `B`.
struct Plan {
    read_ends: Vec<usize>,
    total: f64,
    slowest: f64,
}

impl Plan {
    /// Collect the reads by walking `previous_split` back from `end`.
    fn backtrack(
        instance: &Instance<'_>,
        mut end: usize,
        mut previous_split: impl FnMut(usize) -> usize,
    ) -> Self {
        let mut read_ends = Vec::new();
        while end > 0 {
            read_ends.push(end);
            end = previous_split(end);
        }
        read_ends.reverse();
        let mut total = 0.0;
        let mut slowest: f64 = 0.0;
        let mut first = 0;
        for &end in &read_ends {
            let cost = instance.cost(first, end);
            total += cost;
            slowest = slowest.max(cost);
            first = end;
        }
        Self {
            read_ends,
            total,
            slowest,
        }
    }

    fn ranges(&self, instance: &Instance<'_>) -> Vec<Range<u64>> {
        let mut first = 0;
        self.read_ends
            .iter()
            .map(|&end| {
                let range = instance.starts[first]..instance.ends[end - 1];
                first = end;
                range
            })
            .collect()
    }
}

/// Minimum `W` with every read costing at most `cap` and no bound on the read
/// count.
fn min_total_unbounded(instance: &Instance<'_>, cap: f64) -> Option<Plan> {
    let num_intervals = instance.len();
    let first_splits = instance.first_feasible_splits(cap)?;
    let mut best = vec![f64::INFINITY; num_intervals + 1];
    let mut previous = vec![0; num_intervals + 1];
    best[0] = 0.0;
    for end in 1..=num_intervals {
        let mut end_best = f64::INFINITY;
        let mut end_split = first_splits[end];
        for (split, prefix_best) in best.iter().enumerate().take(end).skip(first_splits[end]) {
            let candidate = prefix_best + instance.cost(split, end);
            if candidate < end_best {
                end_best = candidate;
                end_split = split;
            }
        }
        best[end] = end_best;
        previous[end] = end_split;
    }
    Some(Plan::backtrack(instance, num_intervals, |end| {
        previous[end]
    }))
}

/// Minimum `W` with every read costing at most `cap` and at most
/// `max_requests` reads, `max_requests < n` (the paper's Algorithm 1).
fn min_total_layered(instance: &Instance<'_>, max_requests: usize, cap: f64) -> Option<Plan> {
    let num_intervals = instance.len();
    let first_splits = instance.first_feasible_splits(cap)?;

    // `reach[k]`: the longest prefix some plan of exactly `k` reads covers.
    // Every prefix in `k..=reach[k]` is coverable by exactly `k` reads, since
    // single-interval reads fit under `cap`.
    let mut reach = vec![0; max_requests + 1];
    for count in 1..=max_requests {
        let first = reach[count - 1];
        let mut end = first;
        while end < num_intervals && instance.cost(first, end + 1) <= cap {
            end += 1;
        }
        reach[count] = end;
    }
    if reach[max_requests] < num_intervals {
        return None;
    }

    let mut layers = Layers {
        instance,
        first_splits: &first_splits,
        reach: &reach,
        width: num_intervals + 1,
        best: vec![f64::INFINITY; (max_requests + 1) * (num_intervals + 1)],
        previous: vec![0; (max_requests + 1) * (num_intervals + 1)],
    };
    layers.best[0] = 0.0;
    for count in 1..=max_requests {
        layers.compute(count, count, reach[count], count - 1, reach[count - 1]);
    }

    let mut best_count = 0;
    let mut best_total = f64::INFINITY;
    for count in 1..=max_requests {
        let total = layers.best[layers.index(count, num_intervals)];
        if total < best_total {
            best_total = total;
            best_count = count;
        }
    }
    if best_count == 0 {
        return None;
    }
    let mut count = best_count;
    Some(Plan::backtrack(instance, num_intervals, |end| {
        let split = layers.previous[layers.index(count, end)];
        count -= 1;
        split
    }))
}

/// The dynamic program table of [`min_total_layered`], one row per read
/// count.
struct Layers<'a> {
    instance: &'a Instance<'a>,
    first_splits: &'a [usize],
    reach: &'a [usize],
    width: usize,
    best: Vec<f64>,
    previous: Vec<usize>,
}

impl Layers<'_> {
    fn index(&self, count: usize, end: usize) -> usize {
        count * self.width + end
    }

    /// Fill `count`'s entries for prefix ends `low..=high`, whose optimal
    /// last split lies in `split_low..=split_high`. The quadrangle inequality
    /// makes the smallest optimal split nondecreasing in the prefix end.
    fn compute(
        &mut self,
        count: usize,
        low: usize,
        high: usize,
        split_low: usize,
        split_high: usize,
    ) {
        if low > high {
            return;
        }
        let end = low + (high - low) / 2;
        let first = split_low.max(count - 1).max(self.first_splits[end]);
        let last = split_high.min(end - 1).min(self.reach[count - 1]);
        let mut end_best = f64::INFINITY;
        let mut end_split = first;
        for split in first..=last {
            let previous_best = self.best[self.index(count - 1, split)];
            let candidate = previous_best + self.instance.cost(split, end);
            if candidate < end_best {
                end_best = candidate;
                end_split = split;
            }
        }
        let index = self.index(count, end);
        self.best[index] = end_best;
        self.previous[index] = end_split;
        if end > low {
            self.compute(count, low, end - 1, split_low, end_split);
        }
        self.compute(count, end + 1, high, end_split, split_high);
    }
}

/// The smallest largest-read span of any plan with at most `max_requests`
/// reads (the paper's Algorithm 2). `τ` is nondecreasing, so this span's `τ`
/// is the minimum `B`.
fn min_bottleneck_span(instance: &Instance<'_>, max_requests: usize) -> u64 {
    let num_intervals = instance.len();
    let fits = |span: u64| {
        let mut reads = 0;
        let mut first = 0;
        while first < num_intervals {
            reads += 1;
            if reads > max_requests {
                return false;
            }
            let mut end = first + 1;
            while end < num_intervals && instance.ends[end] - instance.starts[first] <= span {
                end += 1;
            }
            first = end;
        }
        true
    };
    let mut low = (0..num_intervals)
        .map(|index| instance.ends[index] - instance.starts[index])
        .max()
        .unwrap_or(0);
    let mut high = instance.ends[num_intervals - 1] - instance.starts[0];
    while low < high {
        let middle = low + (high - low) / 2;
        if fits(middle) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    low
}

#[cfg(test)]
mod tests {
    use super::*;

    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use rstest::rstest;

    fn random_intervals(rng: &mut StdRng, count: usize) -> Vec<Range<u64>> {
        let mut position = rng.random_range(0..1 << 20);
        (0..count)
            .map(|_| {
                // Mix touching, near and far neighbours, and small and large
                // intervals, so every regime of the surrogate is exercised.
                position += match rng.random_range(0..4) {
                    0 => 0,
                    1 => rng.random_range(1..64 << 10),
                    2 => rng.random_range(64 << 10..4 << 20),
                    _ => rng.random_range(4 << 20..64 << 20),
                };
                let length = if rng.random_bool(0.8) {
                    rng.random_range(1..256 << 10)
                } else {
                    rng.random_range(256 << 10..8 << 20)
                };
                let interval = position..position + length;
                position += length;
                interval
            })
            .collect()
    }

    fn random_model(rng: &mut StdRng) -> RequestTimeModel {
        let segments = (0..rng.random_range(1..4))
            .map(|_| RequestTimeSegment {
                overhead_ms: rng.random_range(0.0..40.0),
                ms_per_byte: rng.random_range(0.0..2e-5),
            })
            .collect();
        RequestTimeModel::try_new(segments).unwrap()
    }

    /// Every plan of `n` intervals, as read ends, with its `(B, W)`.
    fn all_plans(instance: &Instance<'_>) -> Vec<(Vec<usize>, f64, f64)> {
        let num_intervals = instance.len();
        (0..1u32 << (num_intervals - 1))
            .map(|cuts| {
                let mut read_ends: Vec<usize> = (1..num_intervals)
                    .filter(|end| cuts & (1 << (end - 1)) != 0)
                    .collect();
                read_ends.push(num_intervals);
                let mut first = 0;
                let mut total = 0.0;
                let mut slowest: f64 = 0.0;
                for &end in &read_ends {
                    let cost = instance.cost(first, end);
                    total += cost;
                    slowest = slowest.max(cost);
                    first = end;
                }
                (read_ends, slowest, total)
            })
            .collect()
    }

    fn assert_close(actual: f64, expected: f64, context: &str) {
        let tolerance = 1e-9 * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "{context}: got {actual}, expected {expected}"
        );
    }

    #[test]
    fn test_min_total_matches_brute_force() {
        let mut rng = StdRng::seed_from_u64(7);
        for trial in 0..400 {
            let count = rng.random_range(1..=10);
            let intervals = random_intervals(&mut rng, count);
            let model = random_model(&mut rng);
            let instance = Instance::new(&intervals, &model);
            let plans = all_plans(&instance);
            let num_intervals = intervals.len();
            let max_requests = rng.random_range(1..=num_intervals);
            // Caps at every achievable bottleneck, plus none.
            let mut caps: Vec<f64> = plans.iter().map(|(_, slowest, _)| *slowest).collect();
            caps.push(f64::INFINITY);
            for cap in caps {
                let expected = plans
                    .iter()
                    .filter(|(ends, slowest, _)| ends.len() <= max_requests && *slowest <= cap)
                    .map(|(_, _, total)| *total)
                    .fold(f64::INFINITY, f64::min);
                let actual = if max_requests >= num_intervals {
                    min_total_unbounded(&instance, cap)
                } else {
                    min_total_layered(&instance, max_requests, cap)
                };
                let context = format!(
                    "trial {trial}, intervals {intervals:?}, max_requests {max_requests}, cap {cap}"
                );
                match actual {
                    None => assert!(expected.is_infinite(), "{context}: no plan found"),
                    Some(plan) => {
                        assert!(plan.read_ends.len() <= max_requests, "{context}");
                        assert!(plan.slowest <= cap, "{context}");
                        assert_close(plan.total, expected, &context);
                    }
                }
                // The layered program must also agree when the budget is
                // not binding.
                if max_requests == num_intervals && num_intervals > 1 {
                    let layered = min_total_layered(&instance, num_intervals - 1, cap);
                    let expected_layered = plans
                        .iter()
                        .filter(|(ends, slowest, _)| ends.len() < num_intervals && *slowest <= cap)
                        .map(|(_, _, total)| *total)
                        .fold(f64::INFINITY, f64::min);
                    match layered {
                        None => assert!(expected_layered.is_infinite(), "{context}"),
                        Some(plan) => assert_close(plan.total, expected_layered, &context),
                    }
                }
            }
        }
    }

    #[test]
    fn test_min_bottleneck_matches_brute_force() {
        let mut rng = StdRng::seed_from_u64(11);
        for _ in 0..400 {
            let count = rng.random_range(1..=10);
            let intervals = random_intervals(&mut rng, count);
            let model = random_model(&mut rng);
            let instance = Instance::new(&intervals, &model);
            let max_requests = rng.random_range(1..=intervals.len());
            let expected = all_plans(&instance)
                .iter()
                .filter(|(ends, _, _)| ends.len() <= max_requests)
                .map(|(ends, _, _)| {
                    let mut first = 0;
                    ends.iter()
                        .map(|&end| {
                            let span = instance.ends[end - 1] - instance.starts[first];
                            first = end;
                            span
                        })
                        .max()
                        .unwrap()
                })
                .min()
                .unwrap();
            assert_eq!(
                min_bottleneck_span(&instance, max_requests),
                expected,
                "intervals {intervals:?}, max_requests {max_requests}"
            );
        }
    }

    #[test]
    fn test_plan_is_within_epsilon_of_optimum() {
        let mut rng = StdRng::seed_from_u64(13);
        for trial in 0..400 {
            let count = rng.random_range(1..=10);
            let intervals = random_intervals(&mut rng, count);
            let model = random_model(&mut rng);
            let num_intervals = intervals.len();
            let max_requests = rng
                .random_bool(0.5)
                .then(|| NonZeroUsize::new(rng.random_range(1..=num_intervals)).unwrap());
            let parallelism = [1.0, 2.0, 4.0, 16.0, 64.0, 1e6][rng.random_range(0..6)];
            let epsilon = [1e-6, 0.01, 0.05, 0.5][rng.random_range(0..4)];
            let planner = RequestPlanner::try_new(RequestPlannerConfig {
                parallelism,
                max_requests,
                epsilon,
                request_time: model.clone(),
            })
            .unwrap();
            let plan = planner.plan(&intervals).unwrap();

            let instance = Instance::new(&intervals, &model);
            let budget = max_requests.map_or(num_intervals, NonZeroUsize::get);
            let optimum = all_plans(&instance)
                .iter()
                .filter(|(ends, _, _)| ends.len() <= budget)
                .map(|(_, slowest, total)| planner.objective(*slowest, *total))
                .fold(f64::INFINITY, f64::min);
            let context = format!(
                "trial {trial}, intervals {intervals:?}, P {parallelism}, eps {epsilon}, \
                 budget {budget}"
            );
            assert!(plan.ranges.len() <= budget, "{context}");
            assert!(
                plan.objective_ms <= (1.0 + epsilon) * optimum * (1.0 + 1e-12),
                "{context}: objective {} vs optimum {optimum}",
                plan.objective_ms
            );
            assert_plan_covers(&intervals, &plan, &model);
        }
    }

    /// The plan's reads are sorted and disjoint, start and end on interval
    /// boundaries, cover every interval, and report their own `W` and `B`.
    fn assert_plan_covers(intervals: &[Range<u64>], plan: &RequestPlan, model: &RequestTimeModel) {
        let mut next = 0;
        for read in &plan.ranges {
            assert_eq!(read.start, intervals[next].start, "{plan:?}");
            while next < intervals.len() && intervals[next].end <= read.end {
                next += 1;
            }
            assert_eq!(read.end, intervals[next - 1].end, "{plan:?}");
        }
        assert_eq!(next, intervals.len(), "{plan:?}");
        let costs: Vec<f64> = plan
            .ranges
            .iter()
            .map(|read| model.estimate_ms(read.end - read.start))
            .collect();
        assert_close(plan.total_time_ms, costs.iter().sum(), "W");
        assert_close(
            plan.slowest_time_ms,
            costs.iter().copied().fold(0.0, f64::max),
            "B",
        );
    }

    #[test]
    fn test_large_plan_is_valid() {
        let mut rng = StdRng::seed_from_u64(17);
        let intervals = random_intervals(&mut rng, 2000);
        for max_requests in [None, NonZeroUsize::new(64)] {
            let planner = RequestPlanner::try_new(RequestPlannerConfig {
                max_requests,
                ..Default::default()
            })
            .unwrap();
            let plan = planner.plan(&intervals).unwrap();
            assert!(plan.ranges.len() <= max_requests.map_or(2000, NonZeroUsize::get));
            assert_plan_covers(&intervals, &plan, &RequestTimeModel::default());
        }
    }

    #[rstest]
    // One read at a time: every read pays the fixed cost, so the touching
    // pair shares one read (but the 3 MiB gap is not worth reading).
    #[case::serial(1.0, vec![0..1 << 20, (4 << 20)..(6 << 20)])]
    // Ample concurrency: the slowest read dominates, so keep reads small.
    #[case::parallel(64.0, vec![0..1 << 20, (4 << 20)..(5 << 20), (5 << 20)..(6 << 20)])]
    fn test_parallelism_trades_requests_for_latency(
        #[case] parallelism: f64,
        #[case] expected: Vec<Range<u64>>,
    ) {
        let planner = RequestPlanner::try_new(RequestPlannerConfig {
            parallelism,
            ..Default::default()
        })
        .unwrap();
        let intervals = [0..1 << 20, (4 << 20)..(5 << 20), (5 << 20)..(6 << 20)];
        assert_eq!(planner.plan(&intervals).unwrap().ranges, expected);
    }

    #[test]
    fn test_request_budget_is_respected() {
        let planner = RequestPlanner::try_new(RequestPlannerConfig {
            max_requests: NonZeroUsize::new(2),
            ..Default::default()
        })
        .unwrap();
        let intervals: Vec<_> = (0..10u64)
            .map(|index| index * (100 << 20)..index * (100 << 20) + 4096)
            .collect();
        let plan = planner.plan(&intervals).unwrap();
        assert_eq!(plan.ranges.len(), 2);
        assert_plan_covers(&intervals, &plan, &RequestTimeModel::default());
    }

    #[rstest]
    #[case::empty(vec![0..10, 20..20], "interval 1 (20..20) is empty")]
    #[case::unsorted(vec![20..30, 0..10], "interval 0 (20..30) ends after interval 1")]
    #[case::overlapping(vec![0..10, 5..15], "interval 0 (0..10) ends after interval 1")]
    fn test_invalid_intervals(#[case] intervals: Vec<Range<u64>>, #[case] message: &str) {
        let planner = RequestPlanner::try_new(RequestPlannerConfig::default()).unwrap();
        let error = planner.plan(&intervals).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[rstest]
    #[case::parallelism_below_one(0.5, 0.05, "parallelism must be finite and at least 1")]
    #[case::parallelism_nan(f64::NAN, 0.05, "parallelism must be finite and at least 1")]
    #[case::zero_epsilon(4.0, 0.0, "epsilon must be finite and positive")]
    fn test_invalid_config(#[case] parallelism: f64, #[case] epsilon: f64, #[case] message: &str) {
        let error = RequestPlanner::try_new(RequestPlannerConfig {
            parallelism,
            epsilon,
            ..Default::default()
        })
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[rstest]
    #[case::paper_fit("28.849557293569053:2.961779,6.266035367002434:10.489610", None)]
    #[case::missing_rate("28.8", Some("is not `overhead_ms:ms_per_mib`"))]
    #[case::negative("-1:2", Some("finite, non-negative overhead_ms"))]
    fn test_parse_request_time_model(#[case] value: &str, #[case] error: Option<&str>) {
        match (RequestTimeModel::parse(value), error) {
            (Ok(model), None) => {
                // The parsed fit matches the built-in one to the printed precision.
                for bytes in [0, 4096, 3 << 20, 64 << 20] {
                    let expected = RequestTimeModel::s3_same_region().estimate_ms(bytes);
                    assert!((model.estimate_ms(bytes) - expected).abs() < 1e-3 * expected);
                }
            }
            (Err(err), Some(message)) => {
                assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
                assert!(err.to_string().contains(message), "{err}");
            }
            (result, _) => panic!("unexpected result {result:?} for {value:?}"),
        }
    }

    #[test]
    fn test_s3_model_is_continuous_at_break() {
        let model = RequestTimeModel::s3_same_region();
        let [low, high] = model.segments() else {
            panic!("expected two segments");
        };
        let at_break = |segment: &RequestTimeSegment| {
            segment.overhead_ms + segment.ms_per_byte * (3 << 20) as f64
        };
        assert!((at_break(low) - at_break(high)).abs() < 1e-6);
        assert!(model.estimate_ms(1024) > 28.0 && model.estimate_ms(1024) < 29.0);
    }
}
