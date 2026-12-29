// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Centroid-based selection of the initial IVF probe budget.
//!
//! Auto probing is an empirical heuristic, not a recall guarantee. The initial
//! budget does not limit subsequent probing when filters leave fewer than k rows.
//! `LANCE_AUTO_PROBE_MARGIN` overrides the nonnegative relative distance margin;
//! `LANCE_AUTO_MIN_INITIAL_NPROBES` and `LANCE_AUTO_MAX_INITIAL_NPROBES` override
//! the positive learned floor and cap. Each override replaces only that profile
//! field; the resulting floor must not exceed the resulting cap. Override both
//! bounds when an individual change would conflict with the other profile bound.
//! The caller minimum takes precedence over the learned cap, while the caller
//! maximum and available candidate count limit the final initial budget.
//! Explicit fixed nprobes bypasses both the heuristic and these overrides.
//! Queries using L2, cosine, or dot use these profiles across IVF
//! index types, vector types, and refinement factors. The policy selects partitions
//! from centroid distances independently of query values, quantization, or the
//! search within each partition.
//! Explicit maximum bounds limit adaptive probing without disabling it.
//! Beyond the last calibrated k, probe counts follow the growth of the final
//! two calibrated caps. Within the final calibration interval, a countable
//! filter scales additional demand by its segment-local pass rate.
//! For smaller k, [`FilteredProbeBudget`] raises the initial budget after the
//! prefilter is ready, so that filtered queries keep the routing target too.
//! Hamming retains its own heuristic and ignores these overrides.
//! Dot uses the magnitude of the best centroid inner product to scale its gap,
//! rather than the signed `1 - dot` distance. Corpus and query norms are preserved.
//! No extra index statistics or file-format changes are needed.
//! Below default effort, 0.1 and 0.25 target 80% and 90% mean routing recall.
//! Fractions of the metric/k-dependent Auto budget were selected on calibration
//! queries and independently evaluated (benchmarks/auto-ivf-effort). These targets
//! do not account for quantization, filtering, or approximate centroid routing.

use std::env;

use datafusion::error::{DataFusionError, Result as DataFusionResult};
use lance_index::prefilter::PreFilter;
use lance_index::vector::{Query, VectorIndex};
use lance_linalg::distance::DistanceType;

const LAST_CALIBRATED_K: usize = 100_000;
// The top two calibration endpoints define the measured growth in the cap.
const PREVIOUS_CALIBRATED_K: usize = 10_000;
const L2_PREVIOUS_CAP: usize = 238;
/// Largest k of each calibrated profile, where that profile was measured.
const PROFILE_ENDPOINTS: [usize; 8] = [
    1,
    10,
    100,
    200,
    500,
    1_000,
    PREVIOUS_CALIBRATED_K,
    LAST_CALIBRATED_K,
];
const MARGIN_ENV: &str = "LANCE_AUTO_PROBE_MARGIN";
const MIN_INITIAL_NPROBES_ENV: &str = "LANCE_AUTO_MIN_INITIAL_NPROBES";
const MAX_INITIAL_NPROBES_ENV: &str = "LANCE_AUTO_MAX_INITIAL_NPROBES";

/// Metadata-only prefilter summary used by adaptive probing.
///
/// Mirrors `AutoProbePolicy::from_env` without requiring an opened
/// [`VectorIndex`], allowing distributed coordinators to share Lance's exact
/// initial probe policy. Filtered queries need it for every `k`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AutoProbePrefilterContext {
    /// Physical indexed rows in this segment (`VectorIndex::num_rows()`, unless
    /// the index holds several vectors per row and counts each of them).
    pub index_rows: u64,
    /// Equivalent to `!prefilter.is_empty()`.
    pub filter_active: bool,
    /// Equivalent to `prefilter.deletions_only()`.
    pub deletions_only: bool,
    /// Equivalent to `prefilter.mask().max_len()` (`None` for uncountable blocklists).
    pub global_allowed: Option<u64>,
    /// Equivalent to `segment_prefilter.mask().max_len()`.
    pub segment_allowed: Option<u64>,
}

/// Compute Lance's initial IVF probe budget for `query` over ranked centroid
/// distances (`centroid_distances` sorted ascending) without requiring an
/// opened [`VectorIndex`].
///
/// Returns the resolved initial probe budget clamped to
/// `min(query.maximum_nprobes.unwrap_or(len), len)` (or `0` when
/// `centroid_distances` is empty).
pub fn compute_auto_probe_nprobes(
    query: &Query,
    centroid_distances: &[f32],
    metric: DistanceType,
    prefilter: Option<AutoProbePrefilterContext>,
) -> DataFusionResult<usize> {
    let policy = AutoProbePolicy::from_env_with_context(query, metric, prefilter)?;
    if centroid_distances.is_empty() {
        return Ok(0);
    }
    let mut effective = query.clone();
    policy.apply(&mut effective, centroid_distances, metric);
    if let Some(prefilter) = prefilter
        && let Some(budget) = FilteredProbeBudget::try_new(query, metric, prefilter)?
    {
        budget.apply(&mut effective, centroid_distances, metric);
    }
    let upper = centroid_distances.len().min(
        effective
            .maximum_nprobes
            .unwrap_or(centroid_distances.len()),
    );
    Ok(effective.minimum_nprobes.min(upper))
}

/// Select the probing behavior once, before interpreting experimental overrides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum AutoProbePolicy {
    Fixed,
    Legacy,
    Adaptive(AutoProbeConfig),
    DeletionsL2(AutoProbeConfig),
}

impl AutoProbePolicy {
    pub(super) async fn from_env(
        query: &Query,
        index: &dyn VectorIndex,
        prefilter: &dyn PreFilter,
        segment_prefilter: &dyn PreFilter,
    ) -> DataFusionResult<Self> {
        let metric = index.metric_type();
        let prefilter_ctx = if query.k > PREVIOUS_CALIBRATED_K
            && query.maximum_nprobes != Some(query.minimum_nprobes)
            && metric != DistanceType::Hamming
            && !prefilter.is_empty()
        {
            prefilter.wait_for_ready().await?;
            let global_allowed = prefilter.mask().max_len();
            if global_allowed.is_none_or(|rows| rows > query.k as u64) {
                // Late search can emit a small global mask directly. Otherwise
                // estimate the pass rate in the same segment as the row count.
                segment_prefilter.wait_for_ready().await?;
                Some(AutoProbePrefilterContext {
                    index_rows: index.num_rows(),
                    filter_active: true,
                    deletions_only: prefilter.deletions_only(),
                    global_allowed,
                    segment_allowed: segment_prefilter.mask().max_len(),
                })
            } else {
                None
            }
        } else {
            None
        };
        Self::from_env_with_context(query, metric, prefilter_ctx)
    }

    pub(super) fn from_env_with_context(
        query: &Query,
        metric: DistanceType,
        prefilter: Option<AutoProbePrefilterContext>,
    ) -> DataFusionResult<Self> {
        Self::select_with_context(
            query,
            metric,
            prefilter,
            AutoProbeConfig::from_env,
            uses_calibrated_profiles,
        )
    }

    fn select_with_context(
        query: &Query,
        metric: DistanceType,
        prefilter: Option<AutoProbePrefilterContext>,
        read_config: impl FnOnce(&Query, DistanceType) -> DataFusionResult<Option<AutoProbeConfig>>,
        allow_deletions_l2_env: impl FnOnce() -> bool,
    ) -> DataFusionResult<Self> {
        if query.k > PREVIOUS_CALIBRATED_K
            && query.maximum_nprobes != Some(query.minimum_nprobes)
            && metric != DistanceType::Hamming
            && let Some(ctx) = prefilter
            && ctx.filter_active
            && ctx.global_allowed.is_none_or(|rows| rows > query.k as u64)
        {
            let mut profile_query = query.clone();
            profile_query.k = extrapolated_demand(query.k, ctx.index_rows, ctx.segment_allowed);
            let policy = Self::select_with_metric(&profile_query, metric, read_config)?;
            // Approach the previous L2 centroid radius for a deletions-only
            // mask. The density-based policy may still require more probes.
            if ctx.deletions_only
                && metric == DistanceType::L2
                && let Self::Adaptive(config) = policy
                && allow_deletions_l2_env()
            {
                return Ok(Self::DeletionsL2(config));
            }
            return Ok(policy);
        }
        Self::select_with_metric(query, metric, read_config)
    }

    #[cfg(test)]
    pub(super) fn select_with_config(
        query: &Query,
        index: &dyn VectorIndex,
        read_config: impl FnOnce(&Query, DistanceType) -> DataFusionResult<Option<AutoProbeConfig>>,
    ) -> DataFusionResult<Self> {
        Self::select_with_metric(query, index.metric_type(), read_config)
    }

    fn select_with_metric(
        query: &Query,
        metric: DistanceType,
        read_config: impl FnOnce(&Query, DistanceType) -> DataFusionResult<Option<AutoProbeConfig>>,
    ) -> DataFusionResult<Self> {
        query.validate_search_effort()?;
        if query.maximum_nprobes == Some(query.minimum_nprobes) {
            return Ok(Self::Fixed);
        }
        if !matches!(
            metric,
            DistanceType::L2 | DistanceType::Cosine | DistanceType::Dot
        ) {
            return Ok(Self::Legacy);
        }
        Ok(read_config(query, metric)?.map_or(Self::Fixed, Self::Adaptive))
    }

    pub(super) fn apply(self, query: &mut Query, distances: &[f32], metric: DistanceType) {
        let caller_minimum = query.minimum_nprobes;
        match self {
            Self::Fixed => {}
            Self::Legacy => apply_legacy_probes(query, distances),
            Self::Adaptive(config) => config.apply(query, distances, metric),
            Self::DeletionsL2(config) => {
                config.apply(query, distances, metric);
                let endpoint = legacy_prefix(query.k, distances);
                let floor = if query.k >= LAST_CALIBRATED_K || endpoint <= L2_PREVIOUS_CAP {
                    endpoint
                } else {
                    let progress = (query.k as f64 / PREVIOUS_CALIBRATED_K as f64).log10();
                    interpolate_budget(progress, (0.0, L2_PREVIOUS_CAP), (1.0, endpoint))
                };
                query.minimum_nprobes = query
                    .minimum_nprobes
                    .max(floor)
                    .min(query.maximum_nprobes.unwrap_or(distances.len()))
                    .min(distances.len());
            }
        }
        // Preserve the original budget exactly, including legacy rounding and
        // clipping behavior, when the new option is omitted or set to default.
        if query.search_effort == 0.5 {
            return;
        }
        let upper = distances
            .len()
            .min(query.maximum_nprobes.unwrap_or(distances.len()));
        if upper == 0 {
            query.minimum_nprobes = 0;
            return;
        }
        let lower = caller_minimum.max(1).min(upper);
        let auto = query.minimum_nprobes.clamp(lower, upper);
        let effort = query.search_effort;
        // Round-off near 0.5 can move the geometric budget past Auto. Bound
        // each half separately so increasing effort preserves the midpoint.
        query.minimum_nprobes = if effort == 0.0 {
            lower
        } else if effort == 1.0 {
            upper
        } else if effort < 0.5 {
            // Keep the existing metric/k-dependent shape and calibrate only the
            // fraction of its budget. Ordered anchors make probing monotone for
            // each query, including queries clipped by explicit caller bounds.
            let scales = if matches!(self, Self::Adaptive(_) | Self::DeletionsL2(_)) {
                effort_scales(query.k, metric)
            } else {
                None
            };
            if let Some((low_scale, medium_scale)) = scales {
                let low = ((auto as f64 * low_scale).ceil() as usize).clamp(lower, auto);
                let medium = ((auto as f64 * medium_scale).ceil() as usize).clamp(lower, auto);
                if effort <= 0.1 {
                    interpolate_budget(effort, (0.0, lower), (0.1, low))
                } else if effort <= 0.25 {
                    interpolate_budget(effort, (0.1, low), (0.25, medium))
                } else {
                    interpolate_budget(effort, (0.25, medium), (0.5, auto))
                }
            } else {
                interpolate_budget(effort, (0.0, lower), (0.5, auto))
            }
        } else {
            interpolate_budget(effort, (0.5, auto), (1.0, upper))
        };
    }
}

/// Whether the profiles apply as calibrated, without an environment override.
fn uses_calibrated_profiles() -> bool {
    [MARGIN_ENV, MIN_INITIAL_NPROBES_ENV, MAX_INITIAL_NPROBES_ENV]
        .iter()
        .all(|key| env::var_os(key).is_none())
}

/// Whether the profiles are calibrated for `metric`.
pub(super) fn has_profiles(metric: DistanceType) -> bool {
    matches!(
        metric,
        DistanceType::L2 | DistanceType::Cosine | DistanceType::Dot
    )
}

/// Whether a filter raises the budget of `query` beyond the one for its `k`.
pub(super) fn scales_with_filter(query: &Query) -> bool {
    (1..=PREVIOUS_CALIBRATED_K).contains(&query.k)
        && query.maximum_nprobes != Some(query.minimum_nprobes)
        && uses_calibrated_profiles()
}

/// The policy of an unfiltered search for the calibrated k at `endpoint`, with the
/// bounds of `query` except its minimum.
fn profile_at(
    query: &Query,
    metric: DistanceType,
    endpoint: usize,
) -> DataFusionResult<AutoProbePolicy> {
    let mut profile_query = query.clone();
    profile_query.k = PROFILE_ENDPOINTS[endpoint];
    profile_query.minimum_nprobes = 1;
    AutoProbePolicy::from_env_with_context(&profile_query, metric, None)
}

/// The budget `policy` gives an unfiltered search for `k` neighbors.
fn profile_budget(
    query: &Query,
    (k, policy): (usize, AutoProbePolicy),
    distances: &[f32],
    metric: DistanceType,
) -> usize {
    let mut profile_query = query.clone();
    profile_query.k = k;
    profile_query.minimum_nprobes = 1;
    policy.apply(&mut profile_query, distances, metric);
    profile_query.minimum_nprobes
}

/// Interpolate the budget for `demand` neighbors between two calibrated k.
fn interpolate_profiles(demand: f64, lower: (usize, usize), upper: (usize, usize)) -> usize {
    interpolate_budget(
        demand.ln(),
        ((lower.0 as f64).ln(), lower.1),
        // Neighboring profiles can cross for a single query.
        ((upper.0 as f64).ln(), upper.1.max(lower.1)),
    )
}

/// The first calibrated k, after the smallest, that is not below `demand`.
fn endpoint_above(demand: f64) -> usize {
    PROFILE_ENDPOINTS
        .partition_point(|&k| (k as f64) < demand)
        .clamp(1, PROFILE_ENDPOINTS.len() - 1)
}

/// Budgets of unfiltered searches of one ranking of the partitions, for any
/// number of neighbors.
pub(super) struct UnfilteredProbeBudgets(pub(super) [usize; PROFILE_ENDPOINTS.len()]);

impl UnfilteredProbeBudgets {
    pub(super) fn try_new(
        query: &Query,
        distances: &[f32],
        metric: DistanceType,
    ) -> DataFusionResult<Self> {
        debug_assert!(has_profiles(metric), "no profiles for {metric}");
        let mut budgets = [0; PROFILE_ENDPOINTS.len()];
        for (endpoint, (&k, budget)) in PROFILE_ENDPOINTS.iter().zip(&mut budgets).enumerate() {
            let policy = profile_at(query, metric, endpoint)?;
            *budget = profile_budget(query, (k, policy), distances, metric);
        }
        Ok(Self(budgets))
    }

    /// The budget for `demand` neighbors, constant outside the calibrated k.
    pub(super) fn for_neighbors(&self, demand: f64) -> usize {
        let demand = demand.clamp(1.0, LAST_CALIBRATED_K as f64);
        let upper = endpoint_above(demand);
        let at = |endpoint: usize| (PROFILE_ENDPOINTS[endpoint], self.0[endpoint]);
        interpolate_profiles(demand, at(upper - 1), at(upper))
    }
}

/// Initial probe budget of a query whose prefilter is ready and countable.
///
/// The profiles are calibrated without a filter: they cover the partitions of
/// the `k` nearest rows. When a filter passes a fraction `p` of the rows, the
/// `k` nearest matches are spread over the `k / p` nearest rows, so covering
/// them equally well takes the budget of an unfiltered search for `k / p`
/// neighbors. This holds on average for a filter that is independent of the
/// vectors. Matches that lie away from the query can need more, which
/// [`super::match_spread`] finds out during the search.
///
/// The budget interpolates between the two profiles whose calibrated k surround
/// `k / p`, because the profiles jump where one ends and the next begins. It
/// stops growing at the largest calibrated k. An environment override picks the
/// initial budget itself, so it turns this off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FilteredProbeBudget {
    /// `k / p`, at most the largest calibrated k.
    demand: f64,
    lower: (usize, AutoProbePolicy),
    upper: (usize, AutoProbePolicy),
}

impl FilteredProbeBudget {
    /// Wait for the prefilter and return the budget it asks for, or `None` when
    /// the budget [`AutoProbePolicy`] selected without it stands.
    ///
    /// `index_rows` are the rows of the segment, which the prefilter counts too,
    /// not the entries of its index. Without them the pass rate is unknown.
    pub(super) async fn from_prefilter(
        query: &Query,
        index: &dyn VectorIndex,
        index_rows: Option<u64>,
        prefilter: &dyn PreFilter,
        segment_prefilter: &dyn PreFilter,
    ) -> DataFusionResult<Option<Self>> {
        let Some(index_rows) = index_rows else {
            return Ok(None);
        };
        if prefilter.is_empty() || !Self::is_supported(query, index.metric_type()) {
            return Ok(None);
        }
        prefilter.wait_for_ready().await?;
        segment_prefilter.wait_for_ready().await?;
        let context = AutoProbePrefilterContext {
            index_rows,
            filter_active: true,
            deletions_only: prefilter.deletions_only(),
            global_allowed: prefilter.mask().max_len(),
            segment_allowed: segment_prefilter.mask().max_len(),
        };
        Self::try_new(query, index.metric_type(), context)
    }

    /// Larger k already scale with the pass rate in [`AutoProbePolicy::from_env`].
    fn is_supported(query: &Query, metric: DistanceType) -> bool {
        has_profiles(metric) && scales_with_filter(query)
    }

    fn try_new(
        query: &Query,
        metric: DistanceType,
        prefilter: AutoProbePrefilterContext,
    ) -> DataFusionResult<Option<Self>> {
        // Late search returns every match when the filter allows at most k rows.
        if !Self::is_supported(query, metric)
            || !prefilter.filter_active
            || prefilter
                .global_allowed
                .is_some_and(|rows| rows <= query.k as u64)
        {
            return Ok(None);
        }
        let Some(allowed) = prefilter
            .segment_allowed
            .filter(|rows| (1..prefilter.index_rows).contains(rows))
        else {
            return Ok(None);
        };
        let demand = (query.k as f64 * prefilter.index_rows as f64 / allowed as f64)
            .min(LAST_CALIBRATED_K as f64);
        let upper = endpoint_above(demand);
        let policy_at = |endpoint: usize| {
            let policy = profile_at(query, metric, endpoint)?;
            Ok::<_, DataFusionError>((PROFILE_ENDPOINTS[endpoint], policy))
        };
        Ok(Some(Self {
            demand,
            lower: policy_at(upper - 1)?,
            upper: policy_at(upper)?,
        }))
    }

    /// Raise `query.minimum_nprobes`, which holds the budget selected without
    /// the filter, to the filtered budget. Caller bounds still apply.
    pub(super) fn apply(&self, query: &mut Query, distances: &[f32], metric: DistanceType) {
        let lower = profile_budget(query, self.lower, distances, metric);
        let upper = profile_budget(query, self.upper, distances, metric);
        let budget =
            interpolate_profiles(self.demand, (self.lower.0, lower), (self.upper.0, upper));
        query.minimum_nprobes = query.minimum_nprobes.max(budget);
    }
}

/// In the final learned interval, estimate how many unfiltered rows are needed
/// for the additional eligible results. Starting at the lower endpoint lets
/// the extrapolated budget grow continuously as filtered k crosses the upper one.
fn extrapolated_demand(k: usize, index_rows: u64, segment_allowed: Option<u64>) -> usize {
    match segment_allowed {
        Some(rows) if rows > 0 && rows < index_rows && k > PREVIOUS_CALIBRATED_K => {
            let additional = (k - PREVIOUS_CALIBRATED_K) as u128 * u128::from(index_rows);
            let demand = additional.div_ceil(u128::from(rows)) + PREVIOUS_CALIBRATED_K as u128;
            usize::try_from(demand).unwrap_or(usize::MAX)
        }
        _ => k,
    }
}

/// Fractions of Auto fitted independently at each k on calibration queries.
/// Adjacent anchors straddle every Auto-profile boundary; interpolation therefore
/// stays within one profile. The full fit and held-out evidence are recorded in
/// benchmarks/auto-ivf-effort/calibration-by-k.json and routing-by-k-evaluation.json.
fn effort_scales(k: usize, metric: DistanceType) -> Option<(f64, f64)> {
    const K: [usize; 26] = [
        1, 2, 5, 10, 11, 20, 50, 100, 101, 150, 200, 201, 300, 500, 501, 750, 1_000, 1_001, 2_000,
        5_000, 10_000, 10_001, 20_000, 50_000, 75_000, 100_000,
    ];
    let scales = match metric {
        DistanceType::L2 => &[
            (0.264, 0.601),
            (0.209, 0.501),
            (0.251, 0.501),
            (0.286, 0.591),
            (0.182, 0.364),
            (0.182, 0.395),
            (0.211, 0.474),
            (0.264, 0.553),
            (0.179, 0.401),
            (0.201, 0.449),
            (0.201, 0.471),
            (0.161, 0.364),
            (0.182, 0.410),
            (0.209, 0.484),
            (0.162, 0.380),
            (0.176, 0.431),
            (0.207, 0.483),
            (0.068, 0.164),
            (0.092, 0.215),
            (0.143, 0.331),
            (0.212, 0.488),
            (0.057, 0.137),
            (0.089, 0.206),
            (0.172, 0.373),
            (0.232, 0.482),
            (0.288, 0.579),
        ],
        DistanceType::Cosine => &[
            (0.278, 0.563),
            (0.143, 0.383),
            (0.174, 0.442),
            (0.201, 0.530),
            (0.133, 0.308),
            (0.143, 0.352),
            (0.161, 0.429),
            (0.189, 0.501),
            (0.129, 0.348),
            (0.143, 0.388),
            (0.154, 0.412),
            (0.118, 0.322),
            (0.136, 0.360),
            (0.156, 0.422),
            (0.126, 0.342),
            (0.146, 0.388),
            (0.161, 0.432),
            (0.066, 0.184),
            (0.088, 0.240),
            (0.135, 0.352),
            (0.193, 0.481),
            (0.082, 0.209),
            (0.118, 0.286),
            (0.198, 0.437),
            (0.250, 0.526),
            (0.297, 0.601),
        ],
        DistanceType::Dot => &[
            (0.179, 0.465),
            (0.139, 0.341),
            (0.160, 0.417),
            (0.181, 0.473),
            (0.136, 0.356),
            (0.140, 0.381),
            (0.161, 0.436),
            (0.176, 0.481),
            (0.166, 0.455),
            (0.176, 0.484),
            (0.185, 0.503),
            (0.160, 0.435),
            (0.173, 0.468),
            (0.189, 0.509),
            (0.165, 0.445),
            (0.180, 0.477),
            (0.190, 0.506),
            (0.103, 0.273),
            (0.122, 0.320),
            (0.163, 0.414),
            (0.211, 0.525),
            (0.097, 0.229),
            (0.130, 0.298),
            (0.202, 0.434),
            (0.248, 0.517),
            (0.289, 0.584),
        ],
        DistanceType::Hamming => return None,
    };
    match K.binary_search(&k.min(LAST_CALIBRATED_K)) {
        Ok(position) => Some(scales[position]),
        Err(upper) if upper > 0 && upper < K.len() => {
            let lower = upper - 1;
            let weight =
                (k as f64 / K[lower] as f64).ln() / (K[upper] as f64 / K[lower] as f64).ln();
            let interpolate = |start: f64, end: f64| start * (end / start).powf(weight);
            Some((
                interpolate(scales[lower].0, scales[upper].0),
                interpolate(scales[lower].1, scales[upper].1),
            ))
        }
        _ => None,
    }
}

/// Interpolate between positive partition budgets, preserving both anchor bounds
/// when floating-point rounding puts the result just outside the interval.
pub(super) fn interpolate_budget(effort: f64, start: (f64, usize), end: (f64, usize)) -> usize {
    let fraction = (effort - start.0) / (end.0 - start.0);
    let budget = start.1 as f64 * (end.1 as f64 / start.1 as f64).powf(fraction);
    (budget.ceil() as usize).clamp(start.1, end.1)
}

/// Preserve the pre-experiment f32 heuristic, including signed distances and
/// overflow behavior. Available partitions are clipped by the search operators.
fn legacy_prefix(k: usize, distances: &[f32]) -> usize {
    distances.first().map_or(0, |nearest| {
        let factor = match k {
            ..=1 => 0.6,
            2..=10 => 7.0,
            _ => 81.0,
        };
        let threshold = *nearest * factor;
        distances.partition_point(|distance| *distance <= threshold)
    })
}

fn apply_legacy_probes(query: &mut Query, distances: &[f32]) {
    query.minimum_nprobes = query.minimum_nprobes.max(legacy_prefix(query.k, distances));
    if let Some(maximum) = query.maximum_nprobes {
        query.minimum_nprobes = query.minimum_nprobes.min(maximum);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct AutoProbeConfig {
    pub(super) min_initial_nprobes: usize,
    pub(super) margin: f32,
    pub(super) max_initial_nprobes: Option<usize>,
}

impl Default for AutoProbeConfig {
    fn default() -> Self {
        Self {
            min_initial_nprobes: 1,
            margin: 0.0,
            max_initial_nprobes: None,
        }
    }
}

impl AutoProbeConfig {
    pub(super) fn from_env(query: &Query, metric: DistanceType) -> DataFusionResult<Option<Self>> {
        if query.maximum_nprobes == Some(query.minimum_nprobes) {
            return Ok(None);
        }
        if !matches!(
            metric,
            DistanceType::L2 | DistanceType::Cosine | DistanceType::Dot
        ) {
            return Ok(Some(Self::default()));
        }
        fn read_override(name: &str) -> DataFusionResult<Option<String>> {
            match env::var(name) {
                Ok(value) => Ok(Some(value)),
                Err(env::VarError::NotPresent) => Ok(None),
                Err(error) => Err(DataFusionError::Execution(format!(
                    "invalid {name}: {error}"
                ))),
            }
        }
        let margin = read_override(MARGIN_ENV)?;
        let minimum = read_override(MIN_INITIAL_NPROBES_ENV)?;
        let maximum = read_override(MAX_INITIAL_NPROBES_ENV)?;
        Self::parse(
            query,
            metric,
            margin.as_deref(),
            minimum.as_deref(),
            maximum.as_deref(),
        )
    }

    fn parse(
        query: &Query,
        metric: DistanceType,
        margin: Option<&str>,
        minimum: Option<&str>,
        maximum: Option<&str>,
    ) -> DataFusionResult<Option<Self>> {
        if query.maximum_nprobes == Some(query.minimum_nprobes) {
            return Ok(None);
        }
        if !matches!(
            metric,
            DistanceType::L2 | DistanceType::Cosine | DistanceType::Dot
        ) {
            return Ok(Some(Self::default()));
        }
        let bucket = PROFILE_ENDPOINTS
            .partition_point(|&k| k < query.k)
            .min(PROFILE_ENDPOINTS.len() - 1);
        // Profiles depend only on metric and k; every index uses the same values.
        // Larger-k buckets are calibrated at their upper endpoints on separate
        // queries from the native evaluation (benchmarks/auto-ivf-large-k).
        // Each bucket uses its measured upper-endpoint profile; measurements do
        // not establish recall guarantees for every intermediate or extrapolated k.
        let (default_margin, default_minimum, caps) = match metric {
            DistanceType::L2 => (
                [0.2175, 0.265, 0.33, 0.375, 0.3725, 0.4175, 0.57, 0.75][bucket],
                [5, 6, 11, 15, 22, 29, 98, 463][bucket],
                [19, 24, 38, 56, 81, 93, L2_PREVIOUS_CAP, 704],
            ),
            DistanceType::Cosine => (
                [0.235, 0.2875, 0.38, 0.415, 0.45, 0.47, 0.6475, 0.58][bucket],
                [3, 8, 7, 18, 28, 34, 104, 738][bucket],
                [50, 77, 106, 156, 192, 248, 447, 958],
            ),
            // Calibrated on unnormalized Wiki-Cohere and DPR vectors. An initial
            // cap controls overscanning without limiting later filtered search.
            DistanceType::Dot => (
                [0.14, 0.055, 0.0625, 0.0675, 0.07, 0.0725, 0.0825, 0.21][bucket],
                [56, 144, 200, 211, 244, 279, 517, 1009][bucket],
                [112, 432, 768, 833, 971, 1092, 1824, 2528],
            ),
            _ => return Ok(Some(Self::default())),
        };
        // Continue the observed cap growth over the last decade in k. Use the
        // same multiplier for both bounds so the learned interval stays valid.
        let scale = if query.k > LAST_CALIBRATED_K {
            let exponent = (caps[7] as f64 / caps[6] as f64).log10();
            (query.k as f64 / LAST_CALIBRATED_K as f64).powf(exponent)
        } else {
            1.0
        };
        let config = Self {
            min_initial_nprobes: (default_minimum as f64 * scale).ceil() as usize,
            margin: default_margin,
            max_initial_nprobes: Some((caps[bucket] as f64 * scale).ceil() as usize),
        };
        config.with_overrides(margin, minimum, maximum).map(Some)
    }

    fn with_overrides(
        mut self,
        margin: Option<&str>,
        minimum: Option<&str>,
        maximum: Option<&str>,
    ) -> DataFusionResult<Self> {
        fn positive_override(name: &str, value: Option<&str>) -> DataFusionResult<Option<usize>> {
            value
                .map(|value| {
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|value| *value > 0)
                        .ok_or_else(|| {
                            DataFusionError::Execution(format!(
                                "invalid {name} value {value:?}: expected a positive integer"
                            ))
                        })
                })
                .transpose()
        }
        if let Some(value) = margin {
            self.margin = value
                .parse::<f32>()
                .ok()
                .filter(|margin| margin.is_finite() && *margin >= 0.0)
                .ok_or_else(|| {
                    DataFusionError::Execution(format!(
                        "invalid {MARGIN_ENV} value {value:?}: expected a finite number >= 0"
                    ))
                })?;
        }
        if let Some(minimum) = positive_override(MIN_INITIAL_NPROBES_ENV, minimum)? {
            self.min_initial_nprobes = minimum;
        }
        if let Some(maximum) = positive_override(MAX_INITIAL_NPROBES_ENV, maximum)? {
            self.max_initial_nprobes = Some(maximum);
        }
        if let Some(maximum) = self.max_initial_nprobes
            && self.min_initial_nprobes > maximum
        {
            return Err(DataFusionError::Execution(format!(
                "invalid Auto probe interval: {MIN_INITIAL_NPROBES_ENV} effective minimum {} exceeds {MAX_INITIAL_NPROBES_ENV} effective maximum {maximum}",
                self.min_initial_nprobes
            )));
        }
        Ok(self)
    }

    /// Select an initial prefix of sorted centroid distances, honoring caller bounds.
    ///
    /// L2 and normalized-cosine routing use squared L2 distances. At zero
    /// distance only best-distance ties qualify; the caller minimum still applies.
    /// Dot instead scales the gap by `abs(1 - nearest)`, the magnitude of the
    /// best inner product. Its budget is insensitive to positive query scaling
    /// apart from floating-point rounding, including when distances change sign.
    /// f64 arithmetic avoids overflow when subtracting finite f32 distances or
    /// applying a large finite margin.
    pub(super) fn apply(self, query: &mut Query, distances: &[f32], metric: DistanceType) {
        if query.maximum_nprobes == Some(query.minimum_nprobes) {
            return;
        }
        if !matches!(
            metric,
            DistanceType::L2 | DistanceType::Cosine | DistanceType::Dot
        ) {
            apply_legacy_probes(query, distances);
            return;
        }
        let selected = match distances.first().copied() {
            Some(nearest) if nearest.is_finite() => {
                let nearest = f64::from(nearest);
                let scale = if metric == DistanceType::Dot {
                    (1.0 - nearest).abs()
                } else {
                    nearest
                };
                let allowed_gap = f64::from(self.margin) * scale;
                distances.partition_point(|distance| {
                    distance.is_finite() && f64::from(*distance) - nearest <= allowed_gap
                })
            }
            // No finite nearest distance is available to estimate a relative
            // gap. Leave the candidate budget unconstrained by distance pruning.
            Some(_) => distances.len(),
            None => 0,
        };
        let selected = selected
            .max(self.min_initial_nprobes)
            .min(self.max_initial_nprobes.unwrap_or(distances.len()));
        query.minimum_nprobes = query
            .minimum_nprobes
            .max(selected)
            .min(query.maximum_nprobes.unwrap_or(distances.len()))
            .min(distances.len());
        // Keep maximum_nprobes unchanged: late search needs the remaining
        // candidates when filters or deletions exhaust the initial budget.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Float32Array;
    use rstest::rstest;
    use std::sync::Arc;

    fn query() -> Query {
        Query {
            column: "vector".to_string(),
            key: Arc::new(Float32Array::from(vec![1.0, 0.0])),
            k: 10,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 1,
            maximum_nprobes: None,
            search_effort: 0.5,
            ef: None,
            refine_factor: None,
            metric_type: None,
            use_index: true,
            query_parallelism: 0,
            dist_q_c: 0.0,
            approx_mode: Default::default(),
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
        }
    }

    #[rstest]
    #[case::low_start(0.0, (0.0, 1), (0.1, 4), 1)]
    #[case::low_middle(0.05, (0.0, 1), (0.1, 4), 2)]
    #[case::low_end(0.1, (0.0, 1), (0.1, 4), 4)]
    #[case::middle(0.175, (0.1, 4), (0.25, 16), 8)]
    #[case::at_auto(0.5, (0.25, 16), (0.5, 32), 32)]
    #[case::equal_budgets(0.2, (0.1, 8), (0.25, 8), 8)]
    fn test_interpolate_budget(
        #[case] effort: f64,
        #[case] start: (f64, usize),
        #[case] end: (f64, usize),
        #[case] expected: usize,
    ) {
        assert_eq!(interpolate_budget(effort, start, end), expected);
    }

    #[rstest]
    #[case::minimum(0.0, 1)]
    #[case::recall80(0.1, 5)]
    #[case::recall90(0.25, 10)]
    #[case::auto(0.5, 16)]
    #[case::above_auto(0.75, 32)]
    #[case::all(1.0, 64)]
    fn test_search_effort_interpolation(#[case] effort: f64, #[case] expected: usize) {
        let mut query = query();
        query.search_effort = effort;
        AutoProbePolicy::Adaptive(AutoProbeConfig {
            min_initial_nprobes: 16,
            margin: 0.0,
            max_initial_nprobes: Some(16),
        })
        .apply(&mut query, &[1.0; 64], DistanceType::L2);
        // The learned floor/cap must not be reapplied after interpolation.
        assert_eq!(query.minimum_nprobes, expected);
        assert_eq!(query.maximum_nprobes, None);
    }

    #[rstest]
    fn test_search_effort_bounds_and_monotonicity(
        #[values(0, 1, 7, 11, 64, 100)] caller_minimum: usize,
        #[values(None, Some(0), Some(16), Some(128))] maximum: Option<usize>,
        #[values(0, 1, 64)] available: usize,
        #[values(DistanceType::L2, DistanceType::Cosine, DistanceType::Dot)] metric: DistanceType,
        #[values(1, 1500, 100_000)] k: usize,
    ) {
        let config = AutoProbeConfig {
            min_initial_nprobes: 25,
            margin: 0.0,
            max_initial_nprobes: Some(25),
        };
        let distances = vec![1.0; available];
        let upper = available.min(maximum.unwrap_or(available));
        let lower = caller_minimum.max(1).min(upper);
        let mut previous = lower;
        let mut efforts = (0..=100)
            .map(|step| f64::from(step) / 100.0)
            .collect::<Vec<_>>();
        for anchor in [0.1_f64, 0.25, 0.5] {
            efforts.extend([
                f64::from_bits(anchor.to_bits() - 1),
                f64::from_bits(anchor.to_bits() + 1),
            ]);
        }
        efforts.sort_by(f64::total_cmp);
        for (step, effort) in efforts.into_iter().enumerate() {
            let mut query = query();
            query.k = k;
            query.minimum_nprobes = caller_minimum;
            query.maximum_nprobes = maximum;
            query.search_effort = effort;
            // Equal caller bounds select fixed probing, covered separately.
            if maximum == Some(caller_minimum) {
                continue;
            }
            AutoProbePolicy::Adaptive(config).apply(&mut query, &distances, metric);
            assert!((lower..=upper).contains(&query.minimum_nprobes));
            assert!(
                query.minimum_nprobes >= previous,
                "search_effort={effort}, budget={} must be at least previous budget={previous}",
                query.minimum_nprobes,
            );
            assert_eq!(query.maximum_nprobes, maximum);
            previous = query.minimum_nprobes;
            if step == 0 {
                assert_eq!(query.minimum_nprobes, lower);
            }
        }
        if maximum != Some(caller_minimum) {
            assert_eq!(previous, upper);
        }
    }

    #[rstest]
    #[case::l2_small(DistanceType::L2, 1, 27, 61)]
    #[case::l2_ten(DistanceType::L2, 10, 29, 60)]
    #[case::l2_thousand(DistanceType::L2, 1000, 21, 49)]
    #[case::l2_after_thousand(DistanceType::L2, 1001, 7, 17)]
    #[case::l2_interpolated(DistanceType::L2, 1500, 9, 20)]
    #[case::l2_ten_thousand(DistanceType::L2, 10_000, 22, 49)]
    #[case::l2_after_ten_thousand(DistanceType::L2, 10_001, 6, 14)]
    #[case::l2_largest(DistanceType::L2, 100_000, 29, 58)]
    #[case::cosine_small(DistanceType::Cosine, 1, 28, 57)]
    #[case::cosine_ten(DistanceType::Cosine, 10, 21, 53)]
    #[case::cosine_thousand(DistanceType::Cosine, 1000, 17, 44)]
    #[case::cosine_after_thousand(DistanceType::Cosine, 1001, 7, 19)]
    #[case::cosine_interpolated(DistanceType::Cosine, 1500, 8, 22)]
    #[case::cosine_ten_thousand(DistanceType::Cosine, 10_000, 20, 49)]
    #[case::cosine_after_ten_thousand(DistanceType::Cosine, 10_001, 9, 21)]
    #[case::cosine_largest(DistanceType::Cosine, 100_000, 30, 61)]
    #[case::dot_small(DistanceType::Dot, 1, 18, 47)]
    #[case::dot_ten(DistanceType::Dot, 10, 19, 48)]
    #[case::dot_thousand(DistanceType::Dot, 1000, 19, 51)]
    #[case::dot_after_thousand(DistanceType::Dot, 1001, 11, 28)]
    #[case::dot_interpolated(DistanceType::Dot, 1500, 12, 30)]
    #[case::dot_ten_thousand(DistanceType::Dot, 10_000, 22, 53)]
    #[case::dot_after_ten_thousand(DistanceType::Dot, 10_001, 10, 23)]
    #[case::dot_largest(DistanceType::Dot, 100_000, 29, 59)]
    fn test_calibrated_effort_by_k(
        #[case] metric: DistanceType,
        #[case] k: usize,
        #[case] low: usize,
        #[case] medium: usize,
    ) {
        // Hold Auto fixed to isolate the k-dependent fractions. Expected budgets
        // come from the frozen calibration, including both wide-bucket jumps.
        let config = AutoProbeConfig {
            min_initial_nprobes: 100,
            margin: 0.0,
            max_initial_nprobes: Some(100),
        };
        for (effort, expected) in [(0.1, low), (0.25, medium), (0.5, 100)] {
            let mut query = query();
            query.k = k;
            query.search_effort = effort;
            AutoProbePolicy::Adaptive(config).apply(&mut query, &[1.0; 200], metric);
            assert_eq!(query.minimum_nprobes, expected);
            assert_eq!(query.maximum_nprobes, None);
        }
    }

    #[test]
    fn test_hamming_effort_preserves_interpolation() {
        let mut query = query();
        query.search_effort = 0.25;
        AutoProbePolicy::Legacy.apply(&mut query, &[1.0; 64], DistanceType::Hamming);
        assert_eq!(query.minimum_nprobes, 8);
    }

    #[rstest]
    fn test_large_k_extrapolation(
        #[values(DistanceType::L2, DistanceType::Cosine, DistanceType::Dot)] metric: DistanceType,
    ) {
        let config = |k| {
            let mut q = query();
            q.k = k;
            AutoProbeConfig::parse(&q, metric, None, None, None)
                .unwrap()
                .unwrap()
        };
        let anchor = config(100_000);
        let next = config(100_001);
        assert_eq!(next.min_initial_nprobes, anchor.min_initial_nprobes + 1);
        assert_eq!(next.margin, anchor.margin);
        let k = 241_500;
        assert_eq!(extrapolated_demand(k, 100_000_000, None), k);
        assert_eq!(extrapolated_demand(k, 100_000_000, Some(0)), k);
        // Each segment has the same 10% pass rate. The smaller segment alone
        // cannot fill k, but the global mask is too large to return directly.
        assert_eq!(
            extrapolated_demand(k, 2_000_000, Some(200_000)),
            extrapolated_demand(k, 8_000_000, Some(800_000))
        );
        let selective = config(extrapolated_demand(k, 100_000_000, Some(5_000_000)));
        assert!(config(k).min_initial_nprobes > next.min_initial_nprobes);
        assert!(selective.min_initial_nprobes > config(k).min_initial_nprobes);
        let mut q = query();
        q.k = k;
        q.maximum_nprobes = Some(31);
        selective.apply(&mut q, &[1.0; 32], metric);
        assert_eq!(q.minimum_nprobes, 31);
    }

    #[rstest]
    #[case(10_001, None, 0.5, 463)]
    #[case(99_999, None, 0.5, 1_024)]
    #[case(100_000, None, 0.5, 1_024)]
    #[case(100_001, None, 0.5, 1_024)]
    #[case(241_500, Some(800), 0.5, 800)]
    #[case(100_001, Some(800), 0.0, 3)]
    fn deletion_l2_approaches_the_observed_prefix_within_caller_bounds(
        #[case] k: usize,
        #[case] maximum: Option<usize>,
        #[case] effort: f64,
        #[case] expected: usize,
    ) {
        let mut q = query();
        q.k = k;
        q.minimum_nprobes = 3;
        q.maximum_nprobes = maximum;
        q.search_effort = effort;
        let config = AutoProbeConfig::parse(&q, DistanceType::L2, None, None, None)
            .unwrap()
            .unwrap();
        // The first 1,024 centroids are within the previous 81x radius.
        // Only the first centroid falls inside the calibrated 75% margin.
        let mut distances = vec![80.0; 1_024];
        distances[0] = 1.0;
        distances.extend([82.0; 128]);
        AutoProbePolicy::DeletionsL2(config).apply(&mut q, &distances, DistanceType::L2);
        assert_eq!(q.minimum_nprobes, expected);
        assert_eq!(q.maximum_nprobes, maximum);
        assert_eq!(q.k, k);
    }

    #[test]
    fn filtered_demand_is_continuous_at_the_last_calibration_point() {
        let demand = |k| extrapolated_demand(k, 10_000_000, Some(1_000_000));
        assert_eq!(demand(10_000), 10_000);
        assert_eq!(demand(10_001), 10_010);
        assert_eq!(demand(99_999), 909_990);
        assert_eq!(demand(100_000), 910_000);
        assert_eq!(demand(100_001), 910_010);
        assert_eq!(extrapolated_demand(100_001, 10, Some(10)), 100_001);
        assert_eq!(
            extrapolated_demand(usize::MAX, u64::MAX, Some(1)),
            usize::MAX
        );
    }

    #[rstest]
    fn test_search_effort_default_preserves_policy(
        #[values(0, 1, 100)] minimum: usize,
        #[values(None, Some(8))] maximum: Option<usize>,
        #[values(0, 16)] available: usize,
        #[values(AutoProbePolicy::Fixed, AutoProbePolicy::Legacy)] policy: AutoProbePolicy,
    ) {
        let mut actual = query();
        actual.minimum_nprobes = minimum;
        actual.maximum_nprobes = maximum;
        let mut expected = actual.clone();
        let distances = vec![1.0; available];
        if policy == AutoProbePolicy::Legacy {
            apply_legacy_probes(&mut expected, &distances);
        }
        policy.apply(&mut actual, &distances, DistanceType::Hamming);
        assert_eq!(actual.minimum_nprobes, expected.minimum_nprobes);
        assert_eq!(actual.maximum_nprobes, expected.maximum_nprobes);
    }

    #[rstest]
    #[case::negative(-0.01)]
    #[case::too_large(1.01)]
    #[case::nan(f64::NAN)]
    #[case::positive_infinity(f64::INFINITY)]
    #[case::negative_infinity(f64::NEG_INFINITY)]
    fn test_search_effort_invalid(#[case] effort: f64) {
        let mut query = query();
        query.search_effort = effort;
        let error = query.validate_search_effort().unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("search_effort must be finite and in [0, 1]")
        );
    }

    #[rstest]
    fn test_search_effort_equal_explicit_bounds(#[values(0.0, 0.25, 0.5, 0.75, 1.0)] effort: f64) {
        let mut query = query();
        query.minimum_nprobes = 8;
        query.maximum_nprobes = Some(8);
        query.search_effort = effort;
        query.validate_search_effort().unwrap();
        AutoProbePolicy::Fixed.apply(&mut query, &[1.0; 16], DistanceType::L2);
        assert_eq!(query.minimum_nprobes, 8);
        assert_eq!(query.maximum_nprobes, Some(8));
    }

    #[rstest]
    #[case::l2_top1(DistanceType::L2, 1, 0.2175, 5, 19)]
    #[case::l2_top10_lower_boundary(DistanceType::L2, 2, 0.265, 6, 24)]
    #[case::l2_top10_upper_boundary(DistanceType::L2, 10, 0.265, 6, 24)]
    #[case::l2_top100_lower_boundary(DistanceType::L2, 11, 0.33, 11, 38)]
    #[case::l2_top100(DistanceType::L2, 100, 0.33, 11, 38)]
    #[case::l2_top200_lower_boundary(DistanceType::L2, 101, 0.375, 15, 56)]
    #[case::l2_top200(DistanceType::L2, 200, 0.375, 15, 56)]
    #[case::l2_top500_lower_boundary(DistanceType::L2, 201, 0.3725, 22, 81)]
    #[case::l2_top500(DistanceType::L2, 500, 0.3725, 22, 81)]
    #[case::l2_top1000_lower_boundary(DistanceType::L2, 501, 0.4175, 29, 93)]
    #[case::l2_top1000(DistanceType::L2, 1000, 0.4175, 29, 93)]
    #[case::l2_top10000_lower_boundary(DistanceType::L2, 1001, 0.57, 98, 238)]
    #[case::l2_top10000(DistanceType::L2, 10_000, 0.57, 98, 238)]
    #[case::l2_top100000_lower_boundary(DistanceType::L2, 10_001, 0.75, 463, 704)]
    #[case::l2_top100000(DistanceType::L2, 100_000, 0.75, 463, 704)]
    #[case::cosine_top1(DistanceType::Cosine, 1, 0.235, 3, 50)]
    #[case::cosine_top10_lower_boundary(DistanceType::Cosine, 2, 0.2875, 8, 77)]
    #[case::cosine_top10_upper_boundary(DistanceType::Cosine, 10, 0.2875, 8, 77)]
    #[case::cosine_top100_lower_boundary(DistanceType::Cosine, 11, 0.38, 7, 106)]
    #[case::cosine_top100(DistanceType::Cosine, 100, 0.38, 7, 106)]
    #[case::cosine_top200_lower_boundary(DistanceType::Cosine, 101, 0.415, 18, 156)]
    #[case::cosine_top200(DistanceType::Cosine, 200, 0.415, 18, 156)]
    #[case::cosine_top500_lower_boundary(DistanceType::Cosine, 201, 0.45, 28, 192)]
    #[case::cosine_top500(DistanceType::Cosine, 500, 0.45, 28, 192)]
    #[case::cosine_top1000_lower_boundary(DistanceType::Cosine, 501, 0.47, 34, 248)]
    #[case::cosine_top1000(DistanceType::Cosine, 1000, 0.47, 34, 248)]
    #[case::cosine_top10000_lower_boundary(DistanceType::Cosine, 1001, 0.6475, 104, 447)]
    #[case::cosine_top10000(DistanceType::Cosine, 10_000, 0.6475, 104, 447)]
    #[case::cosine_top100000_lower_boundary(DistanceType::Cosine, 10_001, 0.58, 738, 958)]
    #[case::cosine_top100000(DistanceType::Cosine, 100_000, 0.58, 738, 958)]
    #[case::dot_top1(DistanceType::Dot, 1, 0.14, 56, 112)]
    #[case::dot_top10_lower_boundary(DistanceType::Dot, 2, 0.055, 144, 432)]
    #[case::dot_top10_upper_boundary(DistanceType::Dot, 10, 0.055, 144, 432)]
    #[case::dot_top100_lower_boundary(DistanceType::Dot, 11, 0.0625, 200, 768)]
    #[case::dot_top100(DistanceType::Dot, 100, 0.0625, 200, 768)]
    #[case::dot_top200_lower_boundary(DistanceType::Dot, 101, 0.0675, 211, 833)]
    #[case::dot_top200(DistanceType::Dot, 200, 0.0675, 211, 833)]
    #[case::dot_top500_lower_boundary(DistanceType::Dot, 201, 0.07, 244, 971)]
    #[case::dot_top500(DistanceType::Dot, 500, 0.07, 244, 971)]
    #[case::dot_top1000_lower_boundary(DistanceType::Dot, 501, 0.0725, 279, 1092)]
    #[case::dot_top1000(DistanceType::Dot, 1000, 0.0725, 279, 1092)]
    #[case::dot_top10000_lower_boundary(DistanceType::Dot, 1001, 0.0825, 517, 1824)]
    #[case::dot_top10000(DistanceType::Dot, 10_000, 0.0825, 517, 1824)]
    #[case::dot_top100000_lower_boundary(DistanceType::Dot, 10_001, 0.21, 1009, 2528)]
    #[case::dot_top100000(DistanceType::Dot, 100_000, 0.21, 1009, 2528)]
    fn test_auto_probe_metric_profiles(
        #[case] metric: DistanceType,
        #[case] k: usize,
        #[case] margin: f32,
        #[case] minimum: usize,
        #[case] maximum: usize,
    ) {
        let mut query = query();
        query.k = k;
        let config = AutoProbeConfig::parse(&query, metric, None, None, None)
            .unwrap()
            .unwrap();
        assert_eq!(
            config,
            AutoProbeConfig {
                min_initial_nprobes: minimum,
                margin,
                max_initial_nprobes: Some(maximum),
            }
        );

        let mut distances = vec![f32::MAX; maximum + 1];
        distances[0] = 1.0;
        config.apply(&mut query, &distances, metric);
        assert_eq!(query.minimum_nprobes, minimum);

        distances.fill(1.0);
        config.apply(&mut query, &distances, metric);
        assert_eq!(query.minimum_nprobes, maximum);
        assert_eq!(query.maximum_nprobes, None);
    }

    #[rstest]
    #[case::top1_positive(1, &[4.0, 4.0, 5.0], 1, None, 1)]
    #[case::top1_zero_ties(1, &[0.0, 0.0, 1.0], 1, None, 2)]
    #[case::top10_positive(10, &[1.0, 7.0, 8.0], 1, None, 2)]
    #[case::top10_zero_ties(10, &[0.0, 0.0, 1.0], 1, None, 2)]
    #[case::top100_positive(100, &[1.0, 81.0, 82.0], 1, None, 2)]
    #[case::above_learned_cap(10, &[1.0, 1.0, 1.0, 1.0, 1.0], 1, None, 5)]
    #[case::maximum(10, &[1.0, 1.0, 1.0], 1, Some(2), 2)]
    #[case::minimum(1, &[1.0, 1.0], 4, None, 4)]
    fn test_uncalibrated_metrics_preserve_probe_budget(
        #[values(DistanceType::Hamming)] metric: DistanceType,
        #[case] k: usize,
        #[case] distances: &[f32],
        #[case] minimum: usize,
        #[case] maximum: Option<usize>,
        #[case] expected: usize,
    ) {
        let mut query = query();
        query.k = k;
        query.minimum_nprobes = minimum;
        query.maximum_nprobes = maximum;
        // Calibrated Auto overrides must neither reject nor change these metrics.
        assert_eq!(
            AutoProbeConfig::parse(&query, metric, Some("invalid"), Some("0"), Some("0")).unwrap(),
            Some(AutoProbeConfig::default()),
        );
        AutoProbeConfig {
            min_initial_nprobes: 4,
            margin: 80.0,
            max_initial_nprobes: Some(4),
        }
        .apply(&mut query, distances, metric);
        assert_eq!(query.minimum_nprobes, expected);
        assert_eq!(query.maximum_nprobes, maximum);
    }

    #[rstest]
    #[case::l2(DistanceType::L2, &[4.0, 6.0, 6.25], 0.5, 2)]
    #[case::cosine(DistanceType::Cosine, &[0.25, 0.5, 0.75], 1.0, 2)]
    #[case::dot_positive_inner_product(DistanceType::Dot, &[-3.0, -1.0, 0.0], 0.5, 2)]
    #[case::dot_negative_inner_product(DistanceType::Dot, &[3.0, 4.0, 5.0], 0.5, 2)]
    #[case::dot_zero_inner_product(DistanceType::Dot, &[1.0, 1.0, 2.0], 80.0, 2)]
    #[case::dot_zero_distance(DistanceType::Dot, &[0.0, 0.5, 0.75], 0.5, 2)]
    #[case::dot_large_gap(DistanceType::Dot, &[-f32::MAX, 0.0, f32::MAX], 1.0, 2)]
    #[case::dot_nonfinite_tail(DistanceType::Dot, &[-3.0, -1.0, f32::INFINITY], 0.5, 2)]
    #[case::large_l2_gap(DistanceType::L2, &[f32::MAX / 2.0, f32::MAX], 1.0, 2)]
    #[case::zero_l2(DistanceType::L2, &[0.0, 0.0, 0.25], 80.0, 2)]
    #[case::zero_margin(DistanceType::L2, &[1.0, 1.0, 2.0], 0.0, 2)]
    #[case::empty(DistanceType::L2, &[], 1.0, 0)]
    #[case::nonfinite_nearest(DistanceType::L2, &[f32::INFINITY, f32::INFINITY], 1.0, 2)]
    #[case::nan_nearest(DistanceType::L2, &[f32::NAN], 1.0, 1)]
    #[case::nonfinite_tail(DistanceType::L2, &[1.0, 2.0, f32::INFINITY], 1.0, 2)]
    fn test_auto_probe_gap(
        #[case] metric: DistanceType,
        #[case] distances: &[f32],
        #[case] margin: f32,
        #[case] expected: usize,
    ) {
        let mut query = query();
        AutoProbeConfig {
            min_initial_nprobes: 1,
            margin,
            max_initial_nprobes: None,
        }
        .apply(&mut query, distances, metric);
        assert_eq!(query.minimum_nprobes, expected);
        assert_eq!(query.maximum_nprobes, None);
    }

    #[rstest]
    fn test_dot_gap_preserves_positive_query_scaling(
        #[values(0.125, 1.0, 8.0)] scale: f32,
        #[values(1, 10, 100, 101, 200, 500, 1000)] k: usize,
    ) {
        let distances = [4.0, 2.0, 1.0, -1.0].map(|inner_product| 1.0 - scale * inner_product);
        let mut query = query();
        query.k = k;
        AutoProbeConfig {
            min_initial_nprobes: 1,
            margin: 0.5,
            max_initial_nprobes: None,
        }
        .apply(&mut query, &distances, DistanceType::Dot);
        assert_eq!(query.minimum_nprobes, 2);
        assert_eq!(query.maximum_nprobes, None);
    }

    #[rstest]
    #[case::positive_inner_product(&[-3.0, -1.0, 0.0, 1.0], 1, 1)]
    #[case::positive_inner_product_top10(&[-3.0, -1.0, 0.0, 1.0], 10, 1)]
    #[case::negative_inner_product(&[3.0, 4.0, 5.0, 6.0], 10, 4)]
    #[case::zero_inner_product(&[1.0, 1.0, 2.0, 3.0], 100, 4)]
    fn test_legacy_dot_policy_preserves_signed_distances(
        #[case] distances: &[f32],
        #[case] k: usize,
        #[case] expected: usize,
    ) {
        let mut query = query();
        query.k = k;
        AutoProbePolicy::Legacy.apply(&mut query, distances, DistanceType::Dot);
        assert_eq!(query.minimum_nprobes, expected);
        assert_eq!(query.maximum_nprobes, None);
    }

    #[rstest]
    #[case::caller_minimum(1, 10.0, 4, None, Some(2), 4)]
    #[case::caller_maximum(1, 10.0, 1, Some(3), None, 3)]
    #[case::initial_cap(1, 10.0, 1, None, Some(2), 2)]
    #[case::fixed(4, 10.0, 3, Some(3), Some(4), 3)]
    #[case::minimum_exceeds_candidates(1, 10.0, 10, None, None, 5)]
    #[case::learned_floor(4, 0.0, 1, None, None, 4)]
    #[case::learned_floor_limited_by_caller(4, 0.0, 1, Some(2), None, 2)]
    #[case::learned_floor_exceeds_candidates(8, 0.0, 1, None, None, 5)]
    #[case::selected_above_floor(2, 10.0, 1, None, Some(4), 4)]
    #[case::learned_floor_equals_cap(3, 0.0, 1, None, Some(3), 3)]
    fn test_auto_probe_bounds(
        #[values(DistanceType::L2, DistanceType::Dot)] metric: DistanceType,
        #[case] learned_minimum: usize,
        #[case] margin: f32,
        #[case] minimum: usize,
        #[case] maximum: Option<usize>,
        #[case] cap: Option<usize>,
        #[case] expected: usize,
    ) {
        let mut query = query();
        query.minimum_nprobes = minimum;
        query.maximum_nprobes = maximum;
        AutoProbeConfig {
            min_initial_nprobes: learned_minimum,
            margin,
            max_initial_nprobes: cap,
        }
        .apply(&mut query, &[2.0, 3.0, 4.0, 5.0, 6.0], metric);
        assert_eq!(query.minimum_nprobes, expected);
        assert_eq!(query.maximum_nprobes, maximum);
    }

    #[rstest]
    fn test_auto_probe_learned_floor_matches_caller_floor(
        #[values(4, 16, 32)] minimum: usize,
        #[values(0.0, 5.0, 30.0)] margin: f32,
    ) {
        let distances = (1..=64).map(|distance| distance as f32).collect::<Vec<_>>();
        let mut learned = query();
        let mut explicit = query();
        explicit.minimum_nprobes = minimum;
        AutoProbeConfig {
            min_initial_nprobes: minimum,
            margin,
            max_initial_nprobes: Some(48),
        }
        .apply(&mut learned, &distances, DistanceType::L2);
        AutoProbeConfig {
            min_initial_nprobes: 1,
            margin,
            max_initial_nprobes: Some(48),
        }
        .apply(&mut explicit, &distances, DistanceType::L2);
        assert_eq!(learned.minimum_nprobes, explicit.minimum_nprobes);
        assert!(learned.minimum_nprobes >= minimum);
        assert_eq!(learned.maximum_nprobes, None);
    }

    #[rstest]
    #[case::invalid_margin(Some("no"), None, None, MARGIN_ENV)]
    #[case::negative_margin(Some("-1"), None, None, MARGIN_ENV)]
    #[case::nan_margin(Some("NaN"), None, None, MARGIN_ENV)]
    #[case::infinite_margin(Some("inf"), None, None, MARGIN_ENV)]
    #[case::zero_floor(None, Some("0"), None, MIN_INITIAL_NPROBES_ENV)]
    #[case::negative_floor(None, Some("-1"), None, MIN_INITIAL_NPROBES_ENV)]
    #[case::invalid_floor(None, Some("no"), None, MIN_INITIAL_NPROBES_ENV)]
    #[case::nan_floor(None, Some("NaN"), None, MIN_INITIAL_NPROBES_ENV)]
    #[case::infinite_floor(None, Some("inf"), None, MIN_INITIAL_NPROBES_ENV)]
    #[case::zero_cap(None, None, Some("0"), MAX_INITIAL_NPROBES_ENV)]
    #[case::negative_cap(None, None, Some("-1"), MAX_INITIAL_NPROBES_ENV)]
    #[case::invalid_cap(None, None, Some("no"), MAX_INITIAL_NPROBES_ENV)]
    #[case::nan_cap(None, None, Some("NaN"), MAX_INITIAL_NPROBES_ENV)]
    #[case::infinite_cap(None, None, Some("inf"), MAX_INITIAL_NPROBES_ENV)]
    fn test_auto_probe_invalid_overrides(
        #[values(DistanceType::L2, DistanceType::Cosine, DistanceType::Dot)] metric: DistanceType,
        #[case] margin: Option<&str>,
        #[case] minimum: Option<&str>,
        #[case] maximum: Option<&str>,
        #[case] name: &str,
    ) {
        let error = AutoProbeConfig::parse(&query(), metric, margin, minimum, maximum).unwrap_err();
        assert!(matches!(error, DataFusionError::Execution(_)));
        assert!(error.to_string().contains(name));
        let mut fixed = query();
        fixed.maximum_nprobes = Some(fixed.minimum_nprobes);
        assert_eq!(
            AutoProbeConfig::parse(&fixed, metric, margin, minimum, maximum).unwrap(),
            None
        );
    }

    #[rstest]
    #[case::minimum_above_default_cap(Some("9"), None)]
    #[case::maximum_below_default_floor(None, Some("2"))]
    #[case::inverted_overrides(Some("8"), Some("4"))]
    fn test_auto_probe_inverted_interval(
        #[case] minimum: Option<&str>,
        #[case] maximum: Option<&str>,
    ) {
        let config = AutoProbeConfig {
            min_initial_nprobes: 4,
            margin: 0.5,
            max_initial_nprobes: Some(8),
        };
        let error = config.with_overrides(None, minimum, maximum).unwrap_err();
        assert!(matches!(error, DataFusionError::Execution(_)));
        let message = error.to_string();
        assert!(message.contains(MIN_INITIAL_NPROBES_ENV));
        assert!(message.contains(MAX_INITIAL_NPROBES_ENV));
        assert!(message.contains("exceeds"));
    }

    #[test]
    fn test_auto_probe_partial_overrides_preserve_profile_fields() {
        let config = AutoProbeConfig {
            min_initial_nprobes: 4,
            margin: 0.5,
            max_initial_nprobes: Some(8),
        };
        let floor_only = config.with_overrides(None, Some("6"), None).unwrap();
        assert_eq!(floor_only.min_initial_nprobes, 6);
        assert_eq!(floor_only.margin, config.margin);
        assert_eq!(floor_only.max_initial_nprobes, config.max_initial_nprobes);
        let cap_only = config.with_overrides(None, None, Some("6")).unwrap();
        assert_eq!(cap_only.min_initial_nprobes, config.min_initial_nprobes);
        assert_eq!(cap_only.margin, config.margin);
        assert_eq!(cap_only.max_initial_nprobes, Some(6));
        let both = config.with_overrides(None, Some("1"), Some("2")).unwrap();
        assert_eq!(both.min_initial_nprobes, 1);
        assert_eq!(both.max_initial_nprobes, Some(2));
    }

    #[test]
    fn test_auto_probe_valid_overrides() {
        let config = AutoProbeConfig::parse(
            &query(),
            DistanceType::Cosine,
            Some("0"),
            Some("4"),
            Some("7"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            config,
            AutoProbeConfig {
                min_initial_nprobes: 4,
                margin: 0.0,
                max_initial_nprobes: Some(7)
            }
        );
    }

    #[rstest]
    fn test_auto_probe_margin_monotonicity(
        #[values(DistanceType::L2, DistanceType::Cosine, DistanceType::Dot)] metric: DistanceType,
    ) {
        let distances = &[2.0, 3.0, 4.0, 5.0];
        let mut previous = 0;
        for margin in [0.0, 0.25, 0.5, 1.0, 6.0, 80.0] {
            let mut query = query();
            AutoProbeConfig {
                min_initial_nprobes: 1,
                margin,
                max_initial_nprobes: None,
            }
            .apply(&mut query, distances, metric);
            assert!(query.minimum_nprobes >= previous);
            previous = query.minimum_nprobes;
        }
    }

    #[rstest]
    #[case::hamming(DistanceType::Hamming, &[1.0, 2.0, 8.0])]
    fn test_uncalibrated_metrics_preserve_original_auto(
        #[case] metric: DistanceType,
        #[case] distances: &[f32],
        #[values(1, 10, 100)] k: usize,
    ) {
        let mut actual = query();
        actual.k = k;
        let mut expected = actual.clone();
        apply_legacy_probes(&mut expected, distances);
        let config = AutoProbeConfig::parse(&actual, metric, Some("invalid"), Some("0"), Some("0"))
            .unwrap()
            .unwrap();
        config.apply(&mut actual, distances, metric);
        assert_eq!(actual.minimum_nprobes, expected.minimum_nprobes);
        assert_eq!(actual.maximum_nprobes, expected.maximum_nprobes);
    }

    use lance_core::deepsize::DeepSizeOf;

    #[derive(Debug, DeepSizeOf)]
    struct StubVectorIndex {
        metric: DistanceType,
        num_rows: u64,
    }

    #[lance_derive::async_trait]
    impl lance_index::Index for StubVectorIndex {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn as_index(self: Arc<Self>) -> Arc<dyn lance_index::Index> {
            self
        }

        fn statistics(&self) -> lance_core::Result<serde_json::Value> {
            Ok(serde_json::json!({}))
        }

        async fn prewarm(&self) -> lance_core::Result<()> {
            Ok(())
        }

        fn index_type(&self) -> lance_index::IndexType {
            lance_index::IndexType::Vector
        }

        async fn calculate_included_frags(&self) -> lance_core::Result<roaring::RoaringBitmap> {
            Ok(roaring::RoaringBitmap::new())
        }
    }

    #[lance_derive::async_trait]
    impl VectorIndex for StubVectorIndex {
        async fn search(
            &self,
            _query: &Query,
            _pre_filter: Arc<dyn PreFilter>,
            _metrics: &dyn lance_index::metrics::MetricsCollector,
        ) -> lance_core::Result<arrow_array::RecordBatch> {
            unimplemented!()
        }

        fn find_partitions(
            &self,
            _query: &Query,
        ) -> lance_core::Result<(arrow_array::UInt32Array, Float32Array)> {
            unimplemented!()
        }

        fn total_partitions(&self) -> usize {
            0
        }

        async fn search_in_partition(
            &self,
            _partition_id: usize,
            _query: &Query,
            _pre_filter: Arc<dyn PreFilter>,
            _metrics: &dyn lance_index::metrics::MetricsCollector,
        ) -> lance_core::Result<arrow_array::RecordBatch> {
            unimplemented!()
        }

        fn is_loadable(&self) -> bool {
            false
        }

        fn use_residual(&self) -> bool {
            false
        }

        async fn load(
            &self,
            _reader: Arc<dyn lance_io::traits::Reader>,
            _offset: usize,
            _length: usize,
        ) -> lance_core::Result<Box<dyn VectorIndex>> {
            unimplemented!()
        }

        fn num_rows(&self) -> u64 {
            self.num_rows
        }

        fn row_ids(&self) -> Box<dyn Iterator<Item = &'_ u64> + '_> {
            Box::new(std::iter::empty())
        }

        async fn remap(
            &mut self,
            _mapping: &lance_core::utils::row_addr_remap::RowAddrRemap,
        ) -> lance_core::Result<()> {
            Ok(())
        }

        async fn to_batch_stream(
            &self,
            _with_vector: bool,
        ) -> lance_core::Result<datafusion::execution::SendableRecordBatchStream> {
            unimplemented!()
        }

        fn ivf_model(&self) -> &lance_index::vector::ivf::storage::IvfModel {
            unimplemented!()
        }

        fn quantizer(&self) -> lance_index::vector::quantizer::Quantizer {
            unimplemented!()
        }

        fn partition_size(&self, _part_id: usize) -> usize {
            unimplemented!()
        }

        fn sub_index_type(
            &self,
        ) -> (
            lance_index::vector::v3::subindex::SubIndexType,
            lance_index::vector::quantizer::QuantizationType,
        ) {
            (
                lance_index::vector::v3::subindex::SubIndexType::Flat,
                lance_index::vector::quantizer::QuantizationType::Flat,
            )
        }

        fn metric_type(&self) -> DistanceType {
            self.metric
        }
    }

    struct TrackingPreFilter {
        empty: bool,
        deletions_only: bool,
        mask: Arc<lance_select::RowAddrMask>,
        allow_wait: bool,
        wait_calls: std::sync::atomic::AtomicUsize,
    }

    impl TrackingPreFilter {
        fn new(
            empty: bool,
            deletions_only: bool,
            mask: lance_select::RowAddrMask,
            allow_wait: bool,
        ) -> Self {
            Self {
                empty,
                deletions_only,
                mask: Arc::new(mask),
                allow_wait,
                wait_calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn wait_calls(&self) -> usize {
            self.wait_calls.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[lance_derive::async_trait]
    impl PreFilter for TrackingPreFilter {
        async fn wait_for_ready(&self) -> lance_core::Result<()> {
            self.wait_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if !self.allow_wait {
                return Err(lance_core::Error::internal(
                    "unexpected wait_for_ready() call".to_owned(),
                ));
            }
            Ok(())
        }

        fn is_empty(&self) -> bool {
            self.empty
        }

        fn deletions_only(&self) -> bool {
            self.deletions_only
        }

        fn mask(&self) -> Arc<lance_select::RowAddrMask> {
            self.mask.clone()
        }

        fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
            row_ids
                .copied()
                .filter(|id| self.mask.selected(*id))
                .collect()
        }
    }

    #[tokio::test]
    async fn test_from_env_preserves_two_stage_lazy_wait_for_ready() {
        let index = StubVectorIndex {
            metric: DistanceType::L2,
            num_rows: 1_000_000,
        };
        let block_mask =
            lance_select::RowAddrMask::from_block(lance_select::RowAddrTreeMap::from_iter([0_u64]));
        let allow_mask = |n: u64| {
            lance_select::RowAddrMask::from_allowed(lance_select::RowAddrTreeMap::from_iter(0..n))
        };

        // 1. k <= 10_000: neither prefilter may be awaited.
        let mut q = query();
        q.k = PREVIOUS_CALIBRATED_K;
        let g = TrackingPreFilter::new(false, false, allow_mask(500_000), false);
        let s = TrackingPreFilter::new(false, false, allow_mask(100_000), false);
        AutoProbePolicy::from_env(&q, &index, &g, &s).await.unwrap();
        assert_eq!((g.wait_calls(), s.wait_calls()), (0, 0));

        // 2. Fixed mode at k > 10_000: neither prefilter may be awaited.
        let mut q_fixed = query();
        q_fixed.k = 50_000;
        q_fixed.minimum_nprobes = 8;
        q_fixed.maximum_nprobes = Some(8);
        let g = TrackingPreFilter::new(false, false, allow_mask(500_000), false);
        let s = TrackingPreFilter::new(false, false, allow_mask(100_000), false);
        AutoProbePolicy::from_env(&q_fixed, &index, &g, &s)
            .await
            .unwrap();
        assert_eq!((g.wait_calls(), s.wait_calls()), (0, 0));

        // 3. Hamming at k > 10_000: neither prefilter may be awaited.
        let hamming = StubVectorIndex {
            metric: DistanceType::Hamming,
            num_rows: 1_000_000,
        };
        let mut q_ham = query();
        q_ham.k = 50_000;
        let g = TrackingPreFilter::new(false, false, allow_mask(500_000), false);
        let s = TrackingPreFilter::new(false, false, allow_mask(100_000), false);
        AutoProbePolicy::from_env(&q_ham, &hamming, &g, &s)
            .await
            .unwrap();
        assert_eq!((g.wait_calls(), s.wait_calls()), (0, 0));

        // 4. Empty prefilter at k > 10_000: neither prefilter may be awaited.
        let g = TrackingPreFilter::new(true, false, lance_select::RowAddrMask::all_rows(), false);
        let s = TrackingPreFilter::new(true, false, lance_select::RowAddrMask::all_rows(), false);
        AutoProbePolicy::from_env(&q_ham, &index, &g, &s)
            .await
            .unwrap();
        assert_eq!((g.wait_calls(), s.wait_calls()), (0, 0));

        // 5. Second-stage guard: global_allowed <= k awaits global ONLY, never segment.
        for allowed in [50_000_u64, 49_999] {
            let g = TrackingPreFilter::new(false, false, allow_mask(allowed), true);
            let s = TrackingPreFilter::new(false, false, allow_mask(10_000), false);
            AutoProbePolicy::from_env(&q_ham, &index, &g, &s)
                .await
                .unwrap();
            assert_eq!((g.wait_calls(), s.wait_calls()), (1, 0));
        }

        // 6. global_allowed > k and global_allowed == None (BlockList) await both.
        for mask in [allow_mask(50_001), block_mask] {
            let g = TrackingPreFilter::new(false, false, mask, true);
            let s = TrackingPreFilter::new(false, false, allow_mask(25_000), true);
            AutoProbePolicy::from_env(&q_ham, &index, &g, &s)
                .await
                .unwrap();
            assert_eq!((g.wait_calls(), s.wait_calls()), (1, 1));
        }
    }

    #[test]
    fn test_compute_auto_probe_nprobes_independent_golden() {
        let d_pos: Vec<f32> = (0..4096).map(|i| 1.0 + i as f32 * 0.02).collect();
        let d_neg: Vec<f32> = (0..4096).map(|i| -5.0 + i as f32 * 0.02).collect();
        let d_steep: Vec<f32> = (0..1024).map(|i| 1.0 + i as f32 * 10.0).collect();

        let make_q = |k: usize, effort: f64, min_np: usize, max_np: Option<usize>| {
            let mut q = query();
            q.k = k;
            q.search_effort = effort;
            q.minimum_nprobes = min_np;
            q.maximum_nprobes = max_np;
            q
        };

        let ctx = |index_rows, filter_active, deletions_only, global_allowed, segment_allowed| {
            Some(AutoProbePrefilterContext {
                index_rows,
                filter_active,
                deletions_only,
                global_allowed,
                segment_allowed,
            })
        };

        // Hardcoded golden expected values computed independently before refactoring.
        assert_eq!(
            compute_auto_probe_nprobes(&make_q(10, 0.5, 1, None), &d_pos, DistanceType::L2, None)
                .unwrap(),
            14
        );
        assert_eq!(
            compute_auto_probe_nprobes(&make_q(10, 0.1, 1, None), &d_pos, DistanceType::L2, None)
                .unwrap(),
            5
        );
        assert_eq!(
            compute_auto_probe_nprobes(&make_q(10, 0.25, 1, None), &d_pos, DistanceType::L2, None)
                .unwrap(),
            9
        );
        assert_eq!(
            compute_auto_probe_nprobes(&make_q(10, 0.75, 1, None), &d_pos, DistanceType::L2, None)
                .unwrap(),
            240
        );
        assert_eq!(
            compute_auto_probe_nprobes(
                &make_q(100, 0.5, 1, None),
                &d_pos,
                DistanceType::Cosine,
                None
            )
            .unwrap(),
            20
        );
        assert_eq!(
            compute_auto_probe_nprobes(&make_q(10, 0.5, 1, None), &d_pos, DistanceType::Dot, None)
                .unwrap(),
            144
        );
        assert_eq!(
            compute_auto_probe_nprobes(&make_q(10, 0.5, 1, None), &d_neg, DistanceType::Dot, None)
                .unwrap(),
            144
        );
        assert_eq!(
            compute_auto_probe_nprobes(
                &make_q(250_000, 0.25, 1, None),
                &d_neg,
                DistanceType::Dot,
                None
            )
            .unwrap(),
            672
        );
        assert_eq!(
            compute_auto_probe_nprobes(
                &make_q(50_000, 0.25, 1, None),
                &d_pos,
                DistanceType::L2,
                ctx(1_000_000, true, false, Some(200_000), Some(100_000))
            )
            .unwrap(),
            336
        );
        assert_eq!(
            compute_auto_probe_nprobes(
                &make_q(50_000, 0.5, 1, None),
                &d_pos,
                DistanceType::L2,
                ctx(1_000_000, true, false, Some(50_000), Some(10_000))
            )
            .unwrap(),
            463
        );
        assert_eq!(
            compute_auto_probe_nprobes(
                &make_q(50_000, 0.5, 1, None),
                &d_pos,
                DistanceType::L2,
                ctx(1_000_000, true, true, Some(950_000), Some(950_000))
            )
            .unwrap(),
            1711
        );
        assert_eq!(
            compute_auto_probe_nprobes(
                &make_q(50_000, 0.5, 1, None),
                &d_pos,
                DistanceType::L2,
                ctx(1_000_000, true, false, None, None)
            )
            .unwrap(),
            463
        );
        // Density extrapolation at k=20_000 with 144k index rows and 12k segment rows:
        // global 24k > 20k => demand 130_000 => 524 vs global 12k <= 20k => 463.
        assert_eq!(
            compute_auto_probe_nprobes(
                &make_q(20_000, 0.5, 1, None),
                &d_steep,
                DistanceType::L2,
                ctx(144_000, true, false, Some(24_000), Some(12_000))
            )
            .unwrap(),
            524
        );
        assert_eq!(
            compute_auto_probe_nprobes(
                &make_q(20_000, 0.5, 1, None),
                &d_steep,
                DistanceType::L2,
                ctx(144_000, true, false, Some(12_000), Some(12_000))
            )
            .unwrap(),
            463
        );
        assert_eq!(
            compute_auto_probe_nprobes(
                &make_q(10, 0.5, 1, None),
                &d_pos,
                DistanceType::Hamming,
                None
            )
            .unwrap(),
            301
        );
        assert_eq!(
            compute_auto_probe_nprobes(
                &make_q(10, 0.5, 5, Some(5)),
                &d_pos,
                DistanceType::L2,
                None
            )
            .unwrap(),
            5
        );
        assert_eq!(
            compute_auto_probe_nprobes(
                &make_q(1000, 0.5, 5, Some(50)),
                &d_pos,
                DistanceType::Cosine,
                None
            )
            .unwrap(),
            34
        );
        // Empty distances returns 0; invalid search_effort still fails first even for fixed/Hamming/empty.
        assert_eq!(
            compute_auto_probe_nprobes(&make_q(10, 0.5, 1, None), &[], DistanceType::L2, None)
                .unwrap(),
            0
        );
        for (metric, min_np, max_np) in [
            (DistanceType::L2, 5, Some(5)),
            (DistanceType::Hamming, 1, None),
            (DistanceType::Dot, 1, None),
        ] {
            let err = compute_auto_probe_nprobes(
                &make_q(10, f64::NAN, min_np, max_np),
                &[],
                metric,
                None,
            );
            assert!(
                err.is_err(),
                "invalid search_effort must error for {metric:?} ({min_np}, {max_np:?})"
            );
        }
    }

    fn selective_filter(index_rows: u64, allowed: u64) -> AutoProbePrefilterContext {
        AutoProbePrefilterContext {
            index_rows,
            filter_active: true,
            deletions_only: false,
            global_allowed: Some(allowed),
            segment_allowed: Some(allowed),
        }
    }

    /// Equal centroid distances make every profile select its cap, so a budget
    /// identifies the profile it came from.
    #[rstest]
    #[case::l2_10_to_100(DistanceType::L2, 10, 10, 38)]
    #[case::l2_10_to_1_000(DistanceType::L2, 10, 100, 93)]
    #[case::l2_10_to_10_000(DistanceType::L2, 10, 1_000, 238)]
    #[case::l2_10_to_100_000(DistanceType::L2, 10, 10_000, 704)]
    #[case::l2_100_to_10_000(DistanceType::L2, 100, 100, 238)]
    #[case::l2_10_000_to_100_000(DistanceType::L2, 10_000, 10, 704)]
    #[case::l2_stops_at_the_last_profile(DistanceType::L2, 10, 100_000, 704)]
    #[case::cosine_10_to_10_000(DistanceType::Cosine, 10, 1_000, 447)]
    #[case::dot_10_to_10_000(DistanceType::Dot, 10, 1_000, 1_824)]
    // 19 * (24 / 19)^(ln 2 / ln 10), between the profiles of 1 and 10.
    #[case::l2_1_to_2(DistanceType::L2, 1, 2, 21)]
    // 56 * (81 / 56)^(ln 1.5 / ln 2.5), between the profiles of 200 and 500.
    #[case::l2_10_to_300(DistanceType::L2, 10, 30, 66)]
    fn test_filtered_budget_matches_unfiltered_k(
        #[case] metric: DistanceType,
        #[case] k: usize,
        #[case] rows_per_match: u64,
        #[case] expected: usize,
    ) {
        let mut query = query();
        query.k = k;
        let filter = selective_filter(rows_per_match * 1_000_000, 1_000_000);
        assert_eq!(
            compute_auto_probe_nprobes(&query, &[1.0; 4096], metric, Some(filter)).unwrap(),
            expected
        );
    }

    #[rstest]
    fn test_filtered_budget_grows_with_selectivity(
        #[values(DistanceType::L2, DistanceType::Cosine, DistanceType::Dot)] metric: DistanceType,
        #[values(1, 10, 300, 10_000)] k: usize,
        #[values(0.0, 0.1, 0.5, 1.0)] effort: f64,
        #[values(None, Some(50))] maximum: Option<usize>,
    ) {
        let distances: Vec<f32> = if metric == DistanceType::Dot {
            (0..4096).map(|i| -2.5 + i as f32 * 0.0005).collect()
        } else {
            (0..4096).map(|i| 1.0 + i as f32 * 0.002).collect()
        };
        let budget = |k, filter| {
            let mut query = query();
            query.k = k;
            query.search_effort = effort;
            query.maximum_nprobes = maximum;
            compute_auto_probe_nprobes(&query, &distances, metric, filter).unwrap()
        };
        let mut query = query();
        query.k = k;
        query.search_effort = effort;
        query.maximum_nprobes = maximum;
        let budgets = UnfilteredProbeBudgets::try_new(&query, &distances, metric).unwrap();
        let index_rows = 100_000_000;
        let largest = budget(LAST_CALIBRATED_K, None);
        let unfiltered = budget(k, None);
        let mut previous = unfiltered;
        let mut allowed = index_rows;
        while allowed > k as u64 {
            let filtered = budget(k, Some(selective_filter(index_rows, allowed)));
            assert!(
                (previous..=largest).contains(&filtered),
                "{allowed} rows pass: {filtered} not in {previous}..={largest}"
            );
            // Matches that are spread as assumed here do not raise the budget again.
            if allowed < index_rows {
                let demand = k as f64 * index_rows as f64 / allowed as f64;
                assert_eq!(filtered, budgets.for_neighbors(demand).max(unfiltered));
            }
            previous = filtered;
            allowed = allowed * 2 / 3;
        }
        assert_eq!(previous, largest, "the filter reaches the last profile");
    }

    #[rstest]
    #[case::fixed_nprobes(DistanceType::L2, 10, Some(1), selective_filter(1_000_000, 1_000))]
    #[case::hamming(DistanceType::Hamming, 10, None, selective_filter(1_000_000, 1_000))]
    #[case::k_above_10_000(DistanceType::L2, 10_001, None, selective_filter(1_000_000, 20_000))]
    #[case::at_most_k_matches(DistanceType::L2, 10, None, selective_filter(1_000_000, 10))]
    #[case::every_row_passes(DistanceType::L2, 10, None, selective_filter(1_000, 1_000))]
    #[case::segment_without_matches(DistanceType::L2, 10, None, AutoProbePrefilterContext {
        segment_allowed: Some(0),
        ..selective_filter(1_000_000, 1_000)
    })]
    #[case::uncountable_mask(DistanceType::L2, 10, None, AutoProbePrefilterContext {
        global_allowed: None,
        segment_allowed: None,
        ..selective_filter(1_000_000, 1_000)
    })]
    #[case::no_filter(DistanceType::L2, 10, None, AutoProbePrefilterContext {
        filter_active: false,
        ..selective_filter(1_000_000, 1_000)
    })]
    fn test_filter_without_probe_budget(
        #[case] metric: DistanceType,
        #[case] k: usize,
        #[case] maximum: Option<usize>,
        #[case] filter: AutoProbePrefilterContext,
    ) {
        let mut query = query();
        query.k = k;
        query.maximum_nprobes = maximum;
        assert_eq!(
            FilteredProbeBudget::try_new(&query, metric, filter).unwrap(),
            None
        );
    }

    /// The initial cap of 30 lies below the floor of the profiles for larger k,
    /// so combining the two would reject the query.
    #[rstest]
    #[case::margin(MARGIN_ENV, "0.0", 6)]
    #[case::minimum(MIN_INITIAL_NPROBES_ENV, "20", 24)]
    #[case::maximum(MAX_INITIAL_NPROBES_ENV, "30", 30)]
    fn test_env_override_ignores_filter(
        #[case] name: &str,
        #[case] value: &str,
        #[case] expected: usize,
    ) {
        if crate::utils::test::rerun_in_child_process(&[(name, Some(value))]) {
            return;
        }
        let distances: Vec<f32> = (0..4096).map(|i| 1.0 + i as f32 * 0.002).collect();
        let filter = selective_filter(1_000_000, 1_000);
        assert_eq!(
            compute_auto_probe_nprobes(&query(), &distances, DistanceType::L2, Some(filter))
                .unwrap(),
            expected
        );
    }

    #[test]
    fn test_select_with_context_env_overrides_and_original_k_semantics() {
        let mut q = query();
        q.k = 50_000;
        q.search_effort = 0.25;
        let ctx = Some(AutoProbePrefilterContext {
            index_rows: 1_000_000,
            filter_active: true,
            deletions_only: true,
            global_allowed: Some(950_000),
            segment_allowed: Some(500_000),
        });

        let mut seen_profile_k = 0;
        let del_policy = AutoProbePolicy::select_with_context(
            &q,
            DistanceType::L2,
            ctx,
            |pq, m| {
                seen_profile_k = pq.k;
                AutoProbeConfig::parse(pq, m, None, None, None)
            },
            || true,
        )
        .unwrap();
        assert_eq!(
            seen_profile_k,
            extrapolated_demand(50_000, 1_000_000, Some(500_000))
        );
        assert!(matches!(del_policy, AutoProbePolicy::DeletionsL2(_)));

        // Any env override disables DeletionsL2 while preserving extrapolated profile selection.
        let override_policy = AutoProbePolicy::select_with_context(
            &q,
            DistanceType::L2,
            ctx,
            |pq, m| AutoProbeConfig::parse(pq, m, Some("0.5"), None, None),
            || false,
        )
        .unwrap();
        assert!(matches!(override_policy, AutoProbePolicy::Adaptive(_)));

        // Verify apply uses original query.k (50_000) for effort_scales & DeletionsL2 interpolation,
        // NOT extrapolated_demand (90_000).
        let d_pos: Vec<f32> = (0..4096).map(|i| 1.0 + i as f32 * 0.02).collect();
        let mut q_orig = q.clone();
        del_policy.apply(&mut q_orig, &d_pos, DistanceType::L2);
        let mut q_extrap = q.clone();
        q_extrap.k = seen_profile_k;
        del_policy.apply(&mut q_extrap, &d_pos, DistanceType::L2);
        assert_ne!(
            q_orig.minimum_nprobes, q_extrap.minimum_nprobes,
            "DeletionsL2 & effort_scales must use original query.k, not extrapolated_demand"
        );
    }

    #[rstest]
    #[case::no_overrides(None, None, None, 1711)]
    #[case::margin_override(Some("0.75"), None, None, 463)]
    #[case::min_override(None, Some("463"), None, 463)]
    #[case::max_override(None, None, Some("704"), 463)]
    fn test_each_env_override_disables_deletions_l2_in_production_env(
        #[case] margin: Option<&str>,
        #[case] min_np: Option<&str>,
        #[case] max_np: Option<&str>,
        #[case] expected: usize,
    ) {
        if crate::utils::test::rerun_in_child_process(&[
            (MARGIN_ENV, margin),
            (MIN_INITIAL_NPROBES_ENV, min_np),
            (MAX_INITIAL_NPROBES_ENV, max_np),
        ]) {
            return;
        }
        let d_pos: Vec<f32> = (0..4096).map(|i| 1.0 + i as f32 * 0.02).collect();
        let mut q = query();
        q.k = 50_000;
        let ctx = Some(AutoProbePrefilterContext {
            index_rows: 1_000_000,
            filter_active: true,
            deletions_only: true,
            global_allowed: Some(950_000),
            segment_allowed: Some(950_000),
        });
        assert_eq!(
            compute_auto_probe_nprobes(&q, &d_pos, DistanceType::L2, ctx).unwrap(),
            expected
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_compute_auto_probe_nprobes_matches_apply_auto_probe_policy(
        #[values(
            DistanceType::L2,
            DistanceType::Cosine,
            DistanceType::Dot,
            DistanceType::Hamming
        )]
        metric: DistanceType,
        #[values(
            "unfiltered",
            "fixed",
            "explicit_bounds",
            "countable_filter_10pct",
            "uncountable_filter",
            "global_mask_le_k",
            "deletions_only_5pct"
        )]
        scenario: &str,
        #[values(1, 10, 100, 10_000, 50_000, 100_000, 100_001, 250_000)] k: usize,
        #[values(0.0, 0.1, 0.25, 0.5, 0.75, 1.0)] effort: f64,
    ) {
        let index = StubVectorIndex {
            metric,
            num_rows: 1_000_000,
        };
        let distances: Vec<f32> = if metric == DistanceType::Dot {
            (0..2048).map(|i| -2.5 + i as f32 * 0.01).collect()
        } else {
            (0..2048).map(|i| 1.0 + i as f32 * 0.02).collect()
        };

        let mut q = query();
        q.k = k;
        q.search_effort = effort;
        if scenario == "fixed" {
            q.minimum_nprobes = 12;
            q.maximum_nprobes = Some(12);
        } else if scenario == "explicit_bounds" {
            q.minimum_nprobes = 5;
            q.maximum_nprobes = Some(50);
        }

        let allow = |n: u64| {
            lance_select::RowAddrMask::from_allowed(lance_select::RowAddrTreeMap::from_iter(0..n))
        };
        let block =
            lance_select::RowAddrMask::from_block(lance_select::RowAddrTreeMap::from_iter([0_u64]));

        let (global_pf, seg_pf, ctx) = match scenario {
            "unfiltered" | "fixed" | "explicit_bounds" => (
                TrackingPreFilter::new(true, false, lance_select::RowAddrMask::all_rows(), true),
                TrackingPreFilter::new(true, false, lance_select::RowAddrMask::all_rows(), true),
                None,
            ),
            "countable_filter_10pct" => (
                TrackingPreFilter::new(false, false, allow(400_000), true),
                TrackingPreFilter::new(false, false, allow(100_000), true),
                Some(AutoProbePrefilterContext {
                    index_rows: 1_000_000,
                    filter_active: true,
                    deletions_only: false,
                    global_allowed: Some(400_000),
                    segment_allowed: Some(100_000),
                }),
            ),
            "uncountable_filter" => (
                TrackingPreFilter::new(false, false, block.clone(), true),
                TrackingPreFilter::new(false, false, block, true),
                Some(AutoProbePrefilterContext {
                    index_rows: 1_000_000,
                    filter_active: true,
                    deletions_only: false,
                    global_allowed: None,
                    segment_allowed: None,
                }),
            ),
            "global_mask_le_k" => (
                TrackingPreFilter::new(false, false, allow(k as u64), true),
                TrackingPreFilter::new(false, false, allow(10_000), true),
                Some(AutoProbePrefilterContext {
                    index_rows: 1_000_000,
                    filter_active: true,
                    deletions_only: false,
                    global_allowed: Some(k as u64),
                    segment_allowed: Some(10_000),
                }),
            ),
            "deletions_only_5pct" => (
                TrackingPreFilter::new(false, true, allow(950_000), true),
                TrackingPreFilter::new(false, true, allow(950_000), true),
                Some(AutoProbePrefilterContext {
                    index_rows: 1_000_000,
                    filter_active: true,
                    deletions_only: true,
                    global_allowed: Some(950_000),
                    segment_allowed: Some(950_000),
                }),
            ),
            _ => unreachable!(),
        };

        let mut via_apply = q.clone();
        crate::io::exec::knn::apply_auto_probe_policy(
            &mut via_apply,
            &index,
            &global_pf,
            &seg_pf,
            &distances,
        )
        .await
        .unwrap();
        let expected_clamped = via_apply
            .minimum_nprobes
            .min(via_apply.maximum_nprobes.unwrap_or(distances.len()))
            .min(distances.len());

        let via_helper = compute_auto_probe_nprobes(&q, &distances, metric, ctx).unwrap();
        assert_eq!(
            via_helper, expected_clamped,
            "mismatch for metric={metric:?} scenario={scenario} k={k} effort={effort}"
        );
    }
}
