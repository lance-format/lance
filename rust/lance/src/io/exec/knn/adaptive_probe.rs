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

use arrow_array::{
    Array,
    cast::AsArray,
    types::{Float16Type, Float32Type, Float64Type},
};
use arrow_schema::DataType;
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
/// Monotone initial probe floor for certified unit-norm `Dot` segments across
/// `PROFILE_ENDPOINTS`. Chosen so both default (`effort = 0.5`) and scaled
/// (`0.1` / `0.25`) floor budgets are non-decreasing across endpoints while
/// staying well below shipped `Dot` defaults and within `Cosine` caps.
const UNIT_NORM_DOT_MIN_INITIAL_NPROBES: [usize; 8] = [16, 24, 32, 40, 44, 48, 104, 738];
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

/// Index geometry hints used by adaptive probing.
///
/// Separate from [`AutoProbePrefilterContext`] so callers with `prefilter: None`
/// (such as unfiltered `k <= 10_000` queries) can still supply certified
/// per-segment geometry without altering existing prefilter structs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AutoProbeGeometry {
    /// True when the segment is a `DistanceType::Dot` IVF index whose indexed
    /// vectors and centroids are all certified unit-norm (`1.0 ± 1e-3`).
    pub certified_unit_norm_dot: bool,
    /// Exact build-time mean inner product `E[<x, c_hat(x)>]` of indexed vectors
    /// with their assigned unit-sphere `Dot` centroid (equivalent to the
    /// Euclidean norm `r_bar` of the unnormalized L2-KMeans centroid on unit
    /// vectors). Required for certified unit-norm `Dot` alignment; missing or
    /// invalid values fail closed to shipped `Dot`.
    pub mean_centroid_sim: Option<f64>,
}

impl AutoProbeGeometry {
    /// Construct geometry hints with an explicit unit-norm `Dot` certification flag.
    pub const fn new(certified_unit_norm_dot: bool) -> Self {
        Self {
            certified_unit_norm_dot,
            mean_centroid_sim: None,
        }
    }

    /// Set whether the segment is a certified unit-norm `Dot` IVF index.
    pub const fn with_certified_unit_norm_dot(mut self, certified: bool) -> Self {
        self.certified_unit_norm_dot = certified;
        self
    }

    /// Set the segment's exact build-time mean centroid similarity `r_bar`.
    pub const fn with_mean_centroid_sim(mut self, mean_centroid_sim: Option<f64>) -> Self {
        self.mean_centroid_sim = mean_centroid_sim;
        self
    }

    /// Extract geometry hints from an opened [`VectorIndex`].
    fn from_index(index: &dyn VectorIndex) -> Self {
        Self::new(index.is_certified_unit_norm_dot())
            .with_mean_centroid_sim(index.vector_norm_stats().and_then(|s| s.mean_centroid_sim))
    }

    /// Return the validated `mean_centroid_sim` if and only if unit-norm `Dot`
    /// alignment is certified and `r_bar` lies in `(0.0, 1.0 + UNIT_NORM_TOLERANCE]`.
    fn validated_unit_norm_dot_centroid_sim(self) -> Option<f64> {
        if !self.certified_unit_norm_dot {
            return None;
        }
        let r = self.mean_centroid_sim?;
        (r.is_finite()
            && r > 0.0
            && r <= 1.0 + lance_index::vector::ivf::storage::UNIT_NORM_TOLERANCE)
            .then_some(r)
    }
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
    compute_auto_probe_nprobes_with_geometry(
        query,
        centroid_distances,
        metric,
        prefilter,
        AutoProbeGeometry::default(),
    )
}

/// Compute Lance's initial IVF probe budget for `query` over ranked centroid
/// distances (`centroid_distances` sorted ascending) using explicit segment
/// [`AutoProbeGeometry`] hints.
///
/// Returns the resolved initial probe budget clamped to
/// `min(query.maximum_nprobes.unwrap_or(len), len)` (or `0` when
/// `centroid_distances` is empty).
pub fn compute_auto_probe_nprobes_with_geometry(
    query: &Query,
    centroid_distances: &[f32],
    metric: DistanceType,
    prefilter: Option<AutoProbePrefilterContext>,
    geometry: AutoProbeGeometry,
) -> DataFusionResult<usize> {
    let policy =
        AutoProbePolicy::from_env_with_context_and_geometry(query, metric, prefilter, geometry)?;
    if centroid_distances.is_empty() {
        return Ok(0);
    }
    let mut effective = query.clone();
    policy.apply(&mut effective, centroid_distances, metric);
    if let Some(prefilter) = prefilter
        && let Some(budget) = FilteredProbeBudget::try_new(query, metric, prefilter, geometry)?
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
    /// Certified near-unit-norm `Dot` segment aligned to `Cosine`'s calibrated
    /// profile, with pre-resolved shipped `Dot` fallback when an individual
    /// query has an unsupported/invalid norm or out-of-bounds best inner product.
    AdaptiveUnitNormDot {
        cosine: AutoProbeConfig,
        fallback_dot: AutoProbeConfig,
        mean_centroid_sim: f64,
    },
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
        let geometry = AutoProbeGeometry::from_index(index);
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
        Self::from_env_with_context_and_geometry(query, metric, prefilter_ctx, geometry)
    }

    pub(super) fn from_env_with_context_and_geometry(
        query: &Query,
        metric: DistanceType,
        prefilter: Option<AutoProbePrefilterContext>,
        geometry: AutoProbeGeometry,
    ) -> DataFusionResult<Self> {
        Self::select_with_context(
            query,
            metric,
            prefilter,
            geometry,
            AutoProbeConfig::from_env,
            uses_calibrated_profiles,
        )
    }

    fn select_with_context(
        query: &Query,
        metric: DistanceType,
        prefilter: Option<AutoProbePrefilterContext>,
        geometry: AutoProbeGeometry,
        mut read_config: impl FnMut(&Query, DistanceType) -> DataFusionResult<Option<AutoProbeConfig>>,
        no_env_overrides: impl FnOnce() -> bool,
    ) -> DataFusionResult<Self> {
        let allow_env_dependent_modes = no_env_overrides();
        if query.k > PREVIOUS_CALIBRATED_K
            && query.maximum_nprobes != Some(query.minimum_nprobes)
            && metric != DistanceType::Hamming
            && let Some(ctx) = prefilter
            && ctx.filter_active
            && ctx.global_allowed.is_none_or(|rows| rows > query.k as u64)
        {
            let mut profile_query = query.clone();
            profile_query.k = extrapolated_demand(query.k, ctx.index_rows, ctx.segment_allowed);
            let policy = Self::select_with_metric_and_geometry(
                &profile_query,
                metric,
                geometry,
                allow_env_dependent_modes,
                &mut read_config,
            )?;
            // Approach the previous L2 centroid radius for a deletions-only
            // mask. The density-based policy may still require more probes.
            if ctx.deletions_only
                && metric == DistanceType::L2
                && let Self::Adaptive(config) = policy
                && allow_env_dependent_modes
            {
                return Ok(Self::DeletionsL2(config));
            }
            return Ok(policy);
        }
        Self::select_with_metric_and_geometry(
            query,
            metric,
            geometry,
            allow_env_dependent_modes,
            &mut read_config,
        )
    }

    #[cfg(test)]
    pub(super) fn select_with_config(
        query: &Query,
        index: &dyn VectorIndex,
        mut read_config: impl FnMut(&Query, DistanceType) -> DataFusionResult<Option<AutoProbeConfig>>,
    ) -> DataFusionResult<Self> {
        Self::select_with_metric_and_geometry(
            query,
            index.metric_type(),
            AutoProbeGeometry::from_index(index),
            true,
            &mut read_config,
        )
    }

    fn select_with_metric_and_geometry(
        query: &Query,
        metric: DistanceType,
        geometry: AutoProbeGeometry,
        allow_unit_norm_dot: bool,
        read_config: &mut impl FnMut(&Query, DistanceType) -> DataFusionResult<Option<AutoProbeConfig>>,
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
        if metric == DistanceType::Dot
            && allow_unit_norm_dot
            && let Some(mean_centroid_sim) = geometry.validated_unit_norm_dot_centroid_sim()
        {
            let Some(mut cosine) = read_config(query, DistanceType::Cosine)? else {
                return Ok(Self::Fixed);
            };
            let Some(fallback_dot) = read_config(query, DistanceType::Dot)? else {
                return Ok(Self::Fixed);
            };
            let bucket = PROFILE_ENDPOINTS
                .partition_point(|&k| k < query.k)
                .min(PROFILE_ENDPOINTS.len() - 1);
            cosine.min_initial_nprobes = cosine
                .min_initial_nprobes
                .max(UNIT_NORM_DOT_MIN_INITIAL_NPROBES[bucket])
                .min(cosine.max_initial_nprobes.unwrap_or(usize::MAX));
            return Ok(Self::AdaptiveUnitNormDot {
                cosine,
                fallback_dot,
                mean_centroid_sim,
            });
        }
        Ok(read_config(query, metric)?.map_or(Self::Fixed, Self::Adaptive))
    }

    pub(super) fn apply(self, query: &mut Query, distances: &[f32], metric: DistanceType) {
        let caller_minimum = query.minimum_nprobes;
        let effective_metric = match self {
            Self::Fixed => metric,
            Self::Legacy => {
                apply_legacy_probes(query, distances);
                metric
            }
            Self::Adaptive(config) => {
                config.apply(query, distances, metric);
                metric
            }
            Self::AdaptiveUnitNormDot {
                cosine,
                fallback_dot,
                mean_centroid_sim,
            } => {
                if apply_unit_norm_dot_probes(cosine, mean_centroid_sim, query, distances) {
                    DistanceType::Cosine
                } else {
                    fallback_dot.apply(query, distances, DistanceType::Dot);
                    DistanceType::Dot
                }
            }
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
                metric
            }
        };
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
            let scales = if matches!(
                self,
                Self::Adaptive(_) | Self::AdaptiveUnitNormDot { .. } | Self::DeletionsL2(_)
            ) {
                effort_scales(query.k, effective_metric)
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

/// Initial probe budget of a query whose prefilter is ready and countable.
///
/// The profiles are calibrated without a filter: they cover the partitions of
/// the `k` nearest rows. When a filter passes a fraction `p` of the rows, the
/// `k` nearest matches are spread over the `k / p` nearest rows, so covering
/// them equally well takes the budget of an unfiltered search for `k / p`
/// neighbors. This holds on average for a filter that is independent of the
/// vectors. Matches that lie away from the query can need more.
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
    /// For certified unit-norm `Dot` segments (`Some((upper_idx, mean_centroid_sim))`),
    /// `apply` evaluates the running cumulative-max envelope across `0..=upper_idx`
    /// when `unit_norm_dot_query_valid` holds so crossing an interval boundary
    /// under non-default `search_effort` or explicit `maximum_nprobes` caps can
    /// never decrease the budget. Queries that hit runtime fallback evaluate the
    /// exact adjacent `(lower, upper)` pair to match shipped `Dot` bit-for-bit.
    monotone_unit_norm_dot: Option<(usize, f64)>,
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
        Self::try_new(
            query,
            index.metric_type(),
            context,
            AutoProbeGeometry::from_index(index),
        )
    }

    /// Larger k already scale with the pass rate in [`AutoProbePolicy::from_env`].
    fn is_supported(query: &Query, metric: DistanceType) -> bool {
        (1..=PREVIOUS_CALIBRATED_K).contains(&query.k)
            && query.maximum_nprobes != Some(query.minimum_nprobes)
            && matches!(
                metric,
                DistanceType::L2 | DistanceType::Cosine | DistanceType::Dot
            )
            && uses_calibrated_profiles()
    }

    fn try_new(
        query: &Query,
        metric: DistanceType,
        prefilter: AutoProbePrefilterContext,
        geometry: AutoProbeGeometry,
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
        // The demand exceeds 1, the first endpoint, unless it rounds down to it.
        let upper = PROFILE_ENDPOINTS
            .partition_point(|&k| (k as f64) < demand)
            .max(1);
        let policy_at = |endpoint: usize| {
            let mut profile_query = query.clone();
            profile_query.k = PROFILE_ENDPOINTS[endpoint];
            // The caller minimum is applied to the interpolated budget.
            profile_query.minimum_nprobes = 1;
            let policy = AutoProbePolicy::from_env_with_context_and_geometry(
                &profile_query,
                metric,
                None,
                geometry,
            )?;
            Ok::<_, DataFusionError>((profile_query.k, policy))
        };
        let lower = policy_at(upper - 1)?;
        let upper_endpoint = policy_at(upper)?;
        let monotone_unit_norm_dot = (metric == DistanceType::Dot)
            .then(|| geometry.validated_unit_norm_dot_centroid_sim())
            .flatten()
            .map(|mean_centroid_sim| (upper, mean_centroid_sim));
        Ok(Some(Self {
            demand,
            lower,
            upper: upper_endpoint,
            monotone_unit_norm_dot,
        }))
    }

    /// Raise `query.minimum_nprobes`, which holds the budget selected without
    /// the filter, to the filtered budget. Caller bounds still apply.
    pub(super) fn apply(&self, query: &mut Query, distances: &[f32], metric: DistanceType) {
        let budget_of = |(k, policy): (usize, AutoProbePolicy)| {
            let mut profile_query = query.clone();
            profile_query.k = k;
            profile_query.minimum_nprobes = 1;
            policy.apply(&mut profile_query, distances, metric);
            profile_query.minimum_nprobes
        };
        let mut lower = budget_of(self.lower);
        if let Some((upper_idx, mean_centroid_sim)) = self.monotone_unit_norm_dot
            && unit_norm_dot_query_valid(query, distances)
        {
            for (bucket, &k) in PROFILE_ENDPOINTS.iter().enumerate().take(upper_idx - 1) {
                let mut profile_query = query.clone();
                profile_query.k = k;
                profile_query.minimum_nprobes = 1;
                if let Ok(Some(mut cosine)) =
                    AutoProbeConfig::parse(&profile_query, DistanceType::Cosine, None, None, None)
                    && let Ok(Some(fallback_dot)) =
                        AutoProbeConfig::parse(&profile_query, DistanceType::Dot, None, None, None)
                {
                    cosine.min_initial_nprobes = cosine
                        .min_initial_nprobes
                        .max(UNIT_NORM_DOT_MIN_INITIAL_NPROBES[bucket])
                        .min(cosine.max_initial_nprobes.unwrap_or(usize::MAX));
                    let policy = AutoProbePolicy::AdaptiveUnitNormDot {
                        cosine,
                        fallback_dot,
                        mean_centroid_sim,
                    };
                    lower = lower.max(budget_of((k, policy)));
                }
            }
        }
        // Neighboring profiles can cross for a single query.
        let upper = budget_of(self.upper).max(lower);
        let budget = interpolate_budget(
            self.demand.ln(),
            ((self.lower.0 as f64).ln(), lower),
            ((self.upper.0 as f64).ln(), upper),
        );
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

/// Compute the positive finite L2 norm of a single-query float key array
/// (`Float16`, `Float32`, or `Float64`). Returns `None` for unsupported dtypes
/// (e.g., `BFloat16`, integer/binary), empty/null keys, or non-positive/non-finite
/// norms. Called strictly inside [`AutoProbePolicy::apply`] after per-query
/// batch slicing so every batch query uses its own norm.
fn query_l2_norm(key: &dyn Array) -> Option<f64> {
    if key.is_empty() || key.null_count() > 0 {
        return None;
    }
    let norm_sq: f64 = match key.data_type() {
        DataType::Float32 => key
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .map(|&v| {
                let vf = f64::from(v);
                vf * vf
            })
            .sum(),
        DataType::Float16 => key
            .as_primitive::<Float16Type>()
            .values()
            .iter()
            .map(|&v| {
                let vf = f64::from(v.to_f32());
                vf * vf
            })
            .sum(),
        DataType::Float64 => key
            .as_primitive::<Float64Type>()
            .values()
            .iter()
            .map(|&v| v * v)
            .sum(),
        _ => return None,
    };
    let norm = norm_sq.sqrt();
    (norm.is_finite() && norm > 0.0).then_some(norm)
}

/// Return whether `query` and `distances` satisfy the runtime validity
/// preconditions for certified unit-norm `Dot` alignment (positive finite
/// float query norm and `|dot_0| <= ||q|| * 1.01` when `distances[0]` is finite).
fn unit_norm_dot_query_valid(query: &Query, distances: &[f32]) -> bool {
    let Some(q_norm) = query_l2_norm(query.key.as_ref()) else {
        return false;
    };
    match distances.first().copied() {
        Some(nearest) if nearest.is_finite() => {
            let dot_0 = 1.0 - f64::from(nearest);
            dot_0.abs() <= q_norm * 1.01
        }
        _ => true,
    }
}

/// Apply `Cosine`-aligned adaptive probing on a certified unit-norm `Dot`
/// segment using the exact L2-centroid-equivalent scale:
/// `scale = (||q|| - dot_0).max(0.0) + ||q|| * (1 - r_clamped)^2 / (2 * r_clamped)`,
/// where `r_clamped = mean_centroid_sim.clamp(0.05, 1.0)`.
///
/// Returns `true` if the unit-norm `Dot` formula applied, or `false` when the
/// caller should fall back to the shipped `Dot` policy (unsupported/invalid
/// query norm or out-of-bounds `|dot_0| > ||q|| * 1.01`).
fn apply_unit_norm_dot_probes(
    cosine_config: AutoProbeConfig,
    mean_centroid_sim: f64,
    query: &mut Query,
    distances: &[f32],
) -> bool {
    if query.maximum_nprobes == Some(query.minimum_nprobes) {
        return true;
    }
    let Some(q_norm) = query_l2_norm(query.key.as_ref()) else {
        return false;
    };
    let r_clamped = mean_centroid_sim.clamp(0.05, 1.0);
    let one_minus_r = 1.0 - r_clamped;
    let centroid_norm_term = (one_minus_r * one_minus_r) / (2.0 * r_clamped);
    let selected = match distances.first().copied() {
        Some(nearest) if nearest.is_finite() => {
            let nearest = f64::from(nearest);
            let dot_0 = 1.0 - nearest;
            if dot_0.abs() > q_norm * 1.01 {
                return false;
            }
            let scale = (q_norm - dot_0).max(0.0) + q_norm * centroid_norm_term;
            let allowed_gap = f64::from(cosine_config.margin) * scale;
            distances.partition_point(|distance| {
                distance.is_finite() && f64::from(*distance) - nearest <= allowed_gap
            })
        }
        Some(_) => distances.len(),
        None => 0,
    };
    let selected = selected
        .max(cosine_config.min_initial_nprobes)
        .min(cosine_config.max_initial_nprobes.unwrap_or(distances.len()));
    query.minimum_nprobes = query
        .minimum_nprobes
        .max(selected)
        .min(query.maximum_nprobes.unwrap_or(distances.len()))
        .min(distances.len());
    true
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

    #[derive(Debug)]
    struct StubVectorIndex {
        metric: DistanceType,
        num_rows: u64,
        certified_unit_norm_dot: bool,
        norm_stats: Option<lance_index::vector::ivf::storage::VectorNormStats>,
    }

    impl StubVectorIndex {
        fn new(metric: DistanceType, num_rows: u64) -> Self {
            Self {
                metric,
                num_rows,
                certified_unit_norm_dot: false,
                norm_stats: None,
            }
        }

        fn with_certified_unit_norm_dot(mut self, mean_centroid_sim: f64) -> Self {
            self.certified_unit_norm_dot = true;
            self.norm_stats = Some(lance_index::vector::ivf::storage::VectorNormStats {
                version: lance_index::vector::ivf::storage::VECTOR_NORM_STATS_VERSION,
                min_norm: 1.0,
                max_norm: 1.0,
                count: Some(self.num_rows),
                mean_norm: Some(1.0),
                m2_norm: Some(0.0),
                cv_norm: Some(0.0),
                mean_centroid_sim: Some(mean_centroid_sim),
            });
            self
        }
    }

    impl DeepSizeOf for StubVectorIndex {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            0
        }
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

        fn vector_norm_stats(&self) -> Option<&lance_index::vector::ivf::storage::VectorNormStats> {
            self.norm_stats.as_ref()
        }

        fn is_certified_unit_norm_dot(&self) -> bool {
            self.certified_unit_norm_dot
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
        let index = StubVectorIndex::new(DistanceType::L2, 1_000_000);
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
        let hamming = StubVectorIndex::new(DistanceType::Hamming, 1_000_000);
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
        let index_rows = 100_000_000;
        let largest = budget(LAST_CALIBRATED_K, None);
        let mut previous = budget(k, None);
        let mut allowed = index_rows;
        while allowed > k as u64 {
            let filtered = budget(k, Some(selective_filter(index_rows, allowed)));
            assert!(
                (previous..=largest).contains(&filtered),
                "{allowed} rows pass: {filtered} not in {previous}..={largest}"
            );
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
            FilteredProbeBudget::try_new(&query, metric, filter, AutoProbeGeometry::default())
                .unwrap(),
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
            AutoProbeGeometry::default(),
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
            AutoProbeGeometry::default(),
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
        let index = StubVectorIndex::new(metric, 1_000_000);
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

    #[test]
    fn test_unit_norm_dot_ranking_reversal_and_scale_invariance() {
        // Near-unit ranking reversal: q = (1, 0), x = (1, 0), y = (1.0003, 0.03).
        // ||y|| = sqrt(1.0003^2 + 0.03^2) = 1.00075 <= 1.001 (within tolerance),
        // yet Dot ranks y ahead of x because dot(q, y) = 1.0003 > dot(q, x) = 1.0.
        let mut q = query();
        q.key = Arc::new(Float32Array::from(vec![1.0_f32, 0.0]));
        q.k = 10;
        let dot_y = 1.0003_f32;
        let dot_x = 1.0_f32;
        let mut distances = vec![1.0 - dot_y, 1.0 - dot_x];
        for i in 2..128 {
            // Decreasing dot product from 0.99 down to -0.2
            let dot_i = 0.99_f32 - (i as f32) * 0.008;
            distances.push(1.0 - dot_i);
        }
        assert!(distances[0] < distances[1], "y must rank ahead of x in Dot");

        let geom = AutoProbeGeometry::default()
            .with_certified_unit_norm_dot(true)
            .with_mean_centroid_sim(Some(1.0));
        let budget =
            compute_auto_probe_nprobes_with_geometry(&q, &distances, DistanceType::Dot, None, geom)
                .unwrap();
        // dot_0 = 1.0003 <= 1.01, r = 1.0 => scale = (1.0 - 1.0003).max(0.0) = 0.0 -> unit-norm Dot floor (24).
        assert_eq!(budget, UNIT_NORM_DOT_MIN_INITIAL_NPROBES[1]);

        // Exact q -> lambda*q scale invariance across lambda in {0.1, 1.0, 10.0, 100.0},
        // matching Cosine's exact squared-L2 budget on unnormalized L2 centroids of radius r_bar
        // (both r_bar = 1.0 and r_bar = 0.60), including cos_0 < 0 (d_0 > 1.0).
        for (name, r_bar, cos_vals) in [
            (
                "positive_cos_r1",
                1.0_f64,
                (0..256)
                    .map(|i| 0.85_f64 - (i as f64) * 0.004)
                    .collect::<Vec<_>>(),
            ),
            (
                "positive_cos_r060",
                0.60_f64,
                (0..256)
                    .map(|i| 0.60_f64 - (i as f64) * 0.004)
                    .collect::<Vec<_>>(),
            ),
            (
                "negative_cos_r065",
                0.65_f64,
                (0..256)
                    .map(|i| -0.20_f64 - (i as f64) * 0.003)
                    .collect::<Vec<_>>(),
            ),
        ] {
            // Exact squared-L2 distance from unit query to unnormalized centroid r_bar * c_hat:
            // ||q_hat - r_bar * c_hat||^2 = 1 + r_bar^2 - 2 * r_bar * cos(theta).
            let cos_l2_dists: Vec<f32> = cos_vals
                .iter()
                .map(|&c| (1.0 + r_bar * r_bar - 2.0 * r_bar * c) as f32)
                .collect();
            let mut q_cos = query();
            q_cos.k = 10;
            let expected_cos =
                compute_auto_probe_nprobes(&q_cos, &cos_l2_dists, DistanceType::Cosine, None)
                    .unwrap();
            let raw_dot_dists: Vec<f32> = cos_vals.iter().map(|&c| (1.0 - c) as f32).collect();
            let shipped_dot =
                compute_auto_probe_nprobes(&q_cos, &raw_dot_dists, DistanceType::Dot, None)
                    .unwrap();
            assert_ne!(
                expected_cos, shipped_dot,
                "{name}: fixture must distinguish Cosine L2-centroid budget from shipped Dot"
            );

            let expected_unit_norm_dot = expected_cos.max(UNIT_NORM_DOT_MIN_INITIAL_NPROBES[1]);
            if name == "positive_cos_r060" {
                assert!(
                    expected_cos > UNIT_NORM_DOT_MIN_INITIAL_NPROBES[1],
                    "{name}: must exercise above-floor scale invariance"
                );
            }
            let geom_r = AutoProbeGeometry::new(true).with_mean_centroid_sim(Some(r_bar));
            for &lambda in &[0.1_f32, 1.0, 10.0, 100.0] {
                let mut q_scaled = query();
                q_scaled.k = 10;
                q_scaled.key = Arc::new(Float32Array::from(vec![lambda * 0.6, lambda * 0.8]));
                let dot_dists: Vec<f32> = cos_vals
                    .iter()
                    .map(|&c| (1.0 - f64::from(lambda) * c) as f32)
                    .collect();
                let got = compute_auto_probe_nprobes_with_geometry(
                    &q_scaled,
                    &dot_dists,
                    DistanceType::Dot,
                    None,
                    geom_r,
                )
                .unwrap();
                assert_eq!(
                    got, expected_unit_norm_dot,
                    "{name}: certified unit-norm Dot at lambda={lambda} must match floor-adjusted Cosine L2-centroid budget"
                );
            }
        }
    }

    #[test]
    fn test_unit_norm_dot_filtered_large_k_and_bounds() {
        let geom = AutoProbeGeometry::new(true).with_mean_centroid_sim(Some(1.0));
        let cos_vals: Vec<f64> = (0..2048).map(|i| 0.90 - (i as f64) * 0.0005).collect();
        let dists: Vec<f32> = cos_vals.iter().map(|&c| (1.0 - c) as f32).collect();

        // Filtered k > 10_000 density extrapolation matches Cosine's extrapolated profile
        // and uses Cosine's effort_scales at original query.k.
        let mut q = query();
        q.k = 20_000;
        q.search_effort = 0.25;
        let ctx = Some(AutoProbePrefilterContext {
            index_rows: 1_000_000,
            filter_active: true,
            deletions_only: false,
            global_allowed: Some(200_000),
            segment_allowed: Some(100_000),
        });
        let got_dot_unit =
            compute_auto_probe_nprobes_with_geometry(&q, &dists, DistanceType::Dot, ctx, geom)
                .unwrap();
        let expected_cos =
            compute_auto_probe_nprobes(&q, &dists, DistanceType::Cosine, ctx).unwrap();
        let shipped_dot = compute_auto_probe_nprobes(&q, &dists, DistanceType::Dot, ctx).unwrap();
        assert_eq!(got_dot_unit, expected_cos);
        assert_ne!(got_dot_unit, shipped_dot);

        // Bounded probes (maximum_nprobes in {16, 32, 64, 128}) match Cosine exactly.
        for max_np in [16, 32, 64, 128] {
            let mut qb = query();
            qb.k = 100;
            qb.maximum_nprobes = Some(max_np);
            let got = compute_auto_probe_nprobes_with_geometry(
                &qb,
                &dists,
                DistanceType::Dot,
                None,
                geom,
            )
            .unwrap();
            let exp = compute_auto_probe_nprobes(&qb, &dists, DistanceType::Cosine, None).unwrap();
            assert_eq!(got, exp, "bounded max_nprobes={max_np} mismatch");
        }

        // Caller minimum_nprobes exceeding Cosine cap (77 at k=10) takes precedence.
        let mut qmin = query();
        qmin.k = 10;
        qmin.minimum_nprobes = 100;
        let got_min =
            compute_auto_probe_nprobes_with_geometry(&qmin, &dists, DistanceType::Dot, None, geom)
                .unwrap();
        assert_eq!(got_min, 100);
    }

    #[test]
    fn test_unit_norm_dot_runtime_fallbacks_and_dot_effort_scales() {
        let geom = AutoProbeGeometry::new(true).with_mean_centroid_sim(Some(0.65));
        let dists: Vec<f32> = (0..512).map(|i| 0.2 + (i as f32) * 0.002).collect();

        // Unsupported dtype (UInt8), zero-norm, NaN-norm, out-of-bounds |dot_0| > ||q|| * 1.01,
        // and missing/nonpositive/nonfinite/out-of-range mean_centroid_sim must ALL fail closed
        // to shipped Dot config AND DistanceType::Dot effort_scales (never Rev 3 r = 1.0).
        let mut q_base = query();
        q_base.k = 10;
        q_base.search_effort = 0.25;
        let expected_dot =
            compute_auto_probe_nprobes(&q_base, &dists, DistanceType::Dot, None).unwrap();
        let cosine_at_025 =
            compute_auto_probe_nprobes(&q_base, &dists, DistanceType::Cosine, None).unwrap();
        assert_ne!(expected_dot, cosine_at_025);

        // 0. Missing, nonpositive, nonfinite, or out-of-range mean_centroid_sim -> shipped Dot!
        for bad_sim in [
            None,
            Some(0.0),
            Some(-0.2),
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(1.05),
        ] {
            let bad_geom = AutoProbeGeometry::new(true).with_mean_centroid_sim(bad_sim);
            assert_eq!(
                compute_auto_probe_nprobes_with_geometry(
                    &q_base,
                    &dists,
                    DistanceType::Dot,
                    None,
                    bad_geom
                )
                .unwrap(),
                expected_dot,
                "invalid mean_centroid_sim={bad_sim:?} must fail closed to shipped Dot"
            );
        }

        // Very small positive r (e.g., 0.01) clamps to 0.05 and stays bounded by Cosine's cap (77 at k=10).
        let mut q_e05 = query();
        q_e05.k = 10;
        let tiny_r_geom = AutoProbeGeometry::new(true).with_mean_centroid_sim(Some(0.01));
        let tiny_r_budget = compute_auto_probe_nprobes_with_geometry(
            &q_e05,
            &dists,
            DistanceType::Dot,
            None,
            tiny_r_geom,
        )
        .unwrap();
        assert!(
            tiny_r_budget <= 77,
            "tiny r must remain clamped by Cosine cap"
        );

        // 1. Unsupported dtype (e.g. UInt8 / BFloat16)
        let mut q_u8 = q_base.clone();
        q_u8.key = Arc::new(arrow_array::UInt8Array::from(vec![1u8, 0]));
        assert_eq!(
            compute_auto_probe_nprobes_with_geometry(&q_u8, &dists, DistanceType::Dot, None, geom)
                .unwrap(),
            expected_dot
        );

        // 2. Zero-norm query
        let mut q_zero = q_base.clone();
        q_zero.key = Arc::new(Float32Array::from(vec![0.0_f32, 0.0]));
        assert_eq!(
            compute_auto_probe_nprobes_with_geometry(
                &q_zero,
                &dists,
                DistanceType::Dot,
                None,
                geom
            )
            .unwrap(),
            expected_dot
        );

        // 3. Non-finite query
        let mut q_nan = q_base.clone();
        q_nan.key = Arc::new(Float32Array::from(vec![f32::NAN, 1.0]));
        assert_eq!(
            compute_auto_probe_nprobes_with_geometry(&q_nan, &dists, DistanceType::Dot, None, geom)
                .unwrap(),
            expected_dot
        );

        // 4. Out-of-bounds dot_0 (e.g., custom non-unit centroid c_0=(0.8, 1.6) with q=(0.5, 0.866):
        // dot_0 = 0.4 + 1.3856 = 1.7856 > ||q|| * 1.01 = 1.01 => d_0 = 1 - 1.7856 = -0.7856).
        let oob_dists: Vec<f32> = (0..512).map(|i| -0.7856 + (i as f32) * 0.005).collect();
        let mut q_oob = q_base.clone();
        q_oob.key = Arc::new(Float32Array::from(vec![0.5_f32, 0.8660254]));
        let expected_oob_dot =
            compute_auto_probe_nprobes(&q_oob, &oob_dists, DistanceType::Dot, None).unwrap();
        assert_eq!(
            compute_auto_probe_nprobes_with_geometry(
                &q_oob,
                &oob_dists,
                DistanceType::Dot,
                None,
                geom
            )
            .unwrap(),
            expected_oob_dot
        );
    }

    #[test]
    fn test_unit_norm_dot_batch_query_slicing_distinct_norms() {
        // Simulates batch_probe.rs:177 & batch_quantized.rs:502:
        // Policy is resolved once on the concatenated batch key ([q0, q1]) with
        // ||q0|| = 0.5 and ||q1|| = 10.0, then applied to each sliced single query.
        let dim = 2;
        let batch_key = Arc::new(Float32Array::from(vec![0.3_f32, 0.4, 6.0, 8.0]));
        let mut batch_q = query();
        batch_q.k = 10;
        batch_q.key = batch_key.clone();

        let policy = AutoProbePolicy::from_env_with_context_and_geometry(
            &batch_q,
            DistanceType::Dot,
            None,
            AutoProbeGeometry::new(true).with_mean_centroid_sim(Some(1.0)),
        )
        .unwrap();
        assert!(matches!(
            policy,
            AutoProbePolicy::AdaptiveUnitNormDot { .. }
        ));

        // Floor-clamped fixture (expected_cos = 12 < 24) and above-floor fixture
        // (expected_cos > 24 && < 77) that genuinely distinguishes per-slice norms.
        for (fixture, step) in [("floor_clamped", 0.005_f64), ("above_floor", 0.0018_f64)] {
            let cos_vals: Vec<f64> = (0..256).map(|i| 0.80 - (i as f64) * step).collect();
            let cos_dists: Vec<f32> = cos_vals.iter().map(|&c| (1.0 - c) as f32).collect();
            let expected_cos =
                compute_auto_probe_nprobes(&batch_q, &cos_dists, DistanceType::Cosine, None)
                    .unwrap();
            let expected = expected_cos.max(UNIT_NORM_DOT_MIN_INITIAL_NPROBES[1]);
            if fixture == "above_floor" {
                assert!(
                    expected_cos > UNIT_NORM_DOT_MIN_INITIAL_NPROBES[1] && expected_cos < 77,
                    "above_floor batch fixture must sit strictly between floor and cap, got {expected_cos}"
                );
            }

            for (qi, &norm) in [0.5_f64, 10.0_f64].iter().enumerate() {
                let mut single = batch_q.clone();
                single.key = Arc::new(batch_key.slice(qi * dim, dim));
                let dot_dists: Vec<f32> =
                    cos_vals.iter().map(|&c| (1.0 - norm * c) as f32).collect();
                policy.apply(&mut single, &dot_dists, DistanceType::Dot);
                assert_eq!(
                    single.minimum_nprobes, expected,
                    "{fixture}: batch slice {qi} (||q||={norm}) must use its own sliced norm"
                );
                if fixture == "above_floor" {
                    // Applying the other slice's norm to these dot distances must yield a different budget.
                    let mut wrong_norm = batch_q.clone();
                    wrong_norm.key = Arc::new(batch_key.slice((1 - qi) * dim, dim));
                    policy.apply(&mut wrong_norm, &dot_dists, DistanceType::Dot);
                    assert_ne!(
                        wrong_norm.minimum_nprobes, expected,
                        "{fixture}: wrong slice norm must be distinguishable from slice {qi}"
                    );
                }
            }
        }
    }

    #[rstest]
    #[case::no_overrides(None, None, None, 24)]
    #[case::min_100_above_cosine_cap(None, Some("100"), None, 100)]
    #[case::margin_dot_default(Some("0.055"), None, None, 144)]
    #[case::min_dot_default(None, Some("144"), None, 144)]
    #[case::max_dot_default(None, None, Some("432"), 144)]
    fn test_each_env_override_disables_unit_norm_dot_alignment_in_production_env(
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
        let mut q = query();
        q.k = 10;
        let dists: Vec<f32> = (0..512).map(|i| 0.2 + (i as f32) * 0.003).collect();
        let geom = AutoProbeGeometry::new(true).with_mean_centroid_sim(Some(1.0));
        let got =
            compute_auto_probe_nprobes_with_geometry(&q, &dists, DistanceType::Dot, None, geom)
                .unwrap();
        assert_eq!(got, expected);
        // When any override is set, certified unit-norm Dot must match uncertified Dot exactly.
        if margin.is_some() || min_np.is_some() || max_np.is_some() {
            let uncertified =
                compute_auto_probe_nprobes(&q, &dists, DistanceType::Dot, None).unwrap();
            assert_eq!(got, uncertified);
        }
    }

    #[test]
    fn test_unit_norm_dot_filtered_small_k_composes_with_filtered_probe_budget() {
        // Equal distances select profile caps: at k=10 with 0.1% filter (demand=10_000),
        // certified unit-norm Dot must align to Cosine (447) instead of falling back to
        // uncertified Dot (1,824).
        let filter_01pct = selective_filter(1_000_000_000, 1_000_000);
        let mut q_cap = query();
        q_cap.k = 10;
        q_cap.key = Arc::new(Float32Array::from(vec![1.0_f32, 0.0]));
        let geom_r1 = AutoProbeGeometry::new(true).with_mean_centroid_sim(Some(1.0));
        assert_eq!(
            compute_auto_probe_nprobes_with_geometry(
                &q_cap,
                &[1.0; 4096],
                DistanceType::Dot,
                Some(filter_01pct),
                geom_r1,
            )
            .unwrap(),
            447
        );
        assert_eq!(
            compute_auto_probe_nprobes(&q_cap, &[1.0; 4096], DistanceType::Dot, Some(filter_01pct))
                .unwrap(),
            1_824
        );

        // Non-trivial distance curves across r_bar, selectivity, effort, and query scale:
        // certified unit-norm Dot must match Cosine's exact L2-centroid filtered budget.
        // Use non-lattice spacing (0.000503) so no point lands within 1 ULP of a profile margin.
        let cos_vals: Vec<f64> = (0..2048).map(|i| 0.85 - (i as f64) * 0.000503).collect();
        for r_bar in [1.0_f64, 0.65_f64] {
            let cos_l2_dists: Vec<f32> = cos_vals
                .iter()
                .map(|&c| (1.0 + r_bar * r_bar - 2.0 * r_bar * c) as f32)
                .collect();
            let geom = AutoProbeGeometry::new(true).with_mean_centroid_sim(Some(r_bar));
            for (rows_per_match, effort) in [(100_u64, 0.5_f64), (1_000, 0.5), (1_000, 0.25)] {
                let filter = selective_filter(rows_per_match * 1_000_000, 1_000_000);
                let mut q_cos = query();
                q_cos.k = 10;
                q_cos.search_effort = effort;
                let expected_cos = compute_auto_probe_nprobes(
                    &q_cos,
                    &cos_l2_dists,
                    DistanceType::Cosine,
                    Some(filter),
                )
                .unwrap();
                let raw_dot_dists: Vec<f32> = cos_vals.iter().map(|&c| (1.0 - c) as f32).collect();
                let shipped_dot = compute_auto_probe_nprobes(
                    &q_cos,
                    &raw_dot_dists,
                    DistanceType::Dot,
                    Some(filter),
                )
                .unwrap();
                assert_ne!(expected_cos, shipped_dot);

                for lambda in [0.5_f32, 1.0, 10.0] {
                    let mut q_dot = q_cos.clone();
                    q_dot.key = Arc::new(Float32Array::from(vec![lambda * 0.6, lambda * 0.8]));
                    let dot_dists: Vec<f32> = cos_vals
                        .iter()
                        .map(|&c| (1.0 - f64::from(lambda) * c) as f32)
                        .collect();
                    let got = compute_auto_probe_nprobes_with_geometry(
                        &q_dot,
                        &dot_dists,
                        DistanceType::Dot,
                        Some(filter),
                        geom,
                    )
                    .unwrap();
                    assert_eq!(
                        got, expected_cos,
                        "r_bar={r_bar} rows_per_match={rows_per_match} effort={effort} lambda={lambda}"
                    );
                }

                // Invalid query norm or missing r_bar must fail closed to shipped Dot filtered budget.
                let mut q_zero = q_cos.clone();
                q_zero.key = Arc::new(Float32Array::from(vec![0.0_f32, 0.0]));
                assert_eq!(
                    compute_auto_probe_nprobes_with_geometry(
                        &q_zero,
                        &raw_dot_dists,
                        DistanceType::Dot,
                        Some(filter),
                        geom,
                    )
                    .unwrap(),
                    shipped_dot
                );
                assert_eq!(
                    compute_auto_probe_nprobes_with_geometry(
                        &q_cos,
                        &raw_dot_dists,
                        DistanceType::Dot,
                        Some(filter),
                        AutoProbeGeometry::new(true),
                    )
                    .unwrap(),
                    shipped_dot
                );
            }
        }

        // Batch slicing: FilteredProbeBudget built once on concatenated [q0, q1] with
        // ||q0|| = 0.5 and ||q1|| = 10.0 must apply each slice's own norm.
        let dim = 2;
        let batch_key = Arc::new(Float32Array::from(vec![0.3_f32, 0.4, 6.0, 8.0]));
        let mut batch_q = query();
        batch_q.k = 10;
        batch_q.key = batch_key.clone();
        let filter = selective_filter(100_000_000, 1_000_000);
        let policy = AutoProbePolicy::from_env_with_context_and_geometry(
            &batch_q,
            DistanceType::Dot,
            None,
            geom_r1,
        )
        .unwrap();
        let filtered_budget =
            FilteredProbeBudget::try_new(&batch_q, DistanceType::Dot, filter, geom_r1)
                .unwrap()
                .expect("selective filter must produce FilteredProbeBudget");
        let cos_dists: Vec<f32> = cos_vals.iter().map(|&c| (1.0 - c) as f32).collect();
        let expected_cos =
            compute_auto_probe_nprobes(&batch_q, &cos_dists, DistanceType::Cosine, Some(filter))
                .unwrap();
        for (qi, &norm) in [0.5_f64, 10.0_f64].iter().enumerate() {
            let mut single = batch_q.clone();
            single.key = Arc::new(batch_key.slice(qi * dim, dim));
            let dot_dists: Vec<f32> = cos_vals.iter().map(|&c| (1.0 - norm * c) as f32).collect();
            policy.apply(&mut single, &dot_dists, DistanceType::Dot);
            filtered_budget.apply(&mut single, &dot_dists, DistanceType::Dot);
            assert_eq!(
                single.minimum_nprobes, expected_cos,
                "batch filtered slice {qi} (||q||={norm}) must match Cosine filtered budget"
            );
        }
    }

    #[tokio::test]
    async fn test_filtered_probe_budget_from_prefilter_respects_physical_rows_and_unit_norm_dot() {
        // Multivector certified unit-norm Dot segment: 16 vectors/row across 100k physical rows
        // (index.num_rows() = 1.6M vectors), with 1,000 allowed rows (1% row pass rate).
        let certified_index =
            StubVectorIndex::new(DistanceType::Dot, 1_600_000).with_certified_unit_norm_dot(1.0);
        let uncertified_index = StubVectorIndex::new(DistanceType::Dot, 1_600_000);
        let allow_1k = lance_select::RowAddrMask::from_allowed(
            lance_select::RowAddrTreeMap::from_iter(0..1_000_u64),
        );
        let mut q = query();
        q.k = 10;
        q.key = Arc::new(Float32Array::from(vec![1.0_f32, 0.0]));
        let equal_dists = [1.0_f32; 4096];

        // 1. Missing physical row count (`None`) fails closed without awaiting prefilters.
        let g_none = TrackingPreFilter::new(false, false, allow_1k.clone(), false);
        let s_none = TrackingPreFilter::new(false, false, allow_1k.clone(), false);
        assert!(
            FilteredProbeBudget::from_prefilter(&q, &certified_index, None, &g_none, &s_none)
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!((g_none.wait_calls(), s_none.wait_calls()), (0, 0));

        // 2. Physical row count (`Some(100_000)` -> 1% pass rate -> demand=1,000) composes
        // with AutoProbeGeometry::from_index: certified Dot aligns to Cosine k=1,000 cap (248)
        // instead of uncertified Dot (1,092) or miscounted 1.6M-vector demand (> 447).
        let g = TrackingPreFilter::new(false, false, allow_1k.clone(), true);
        let s = TrackingPreFilter::new(false, false, allow_1k.clone(), true);
        let cert_budget =
            FilteredProbeBudget::from_prefilter(&q, &certified_index, Some(100_000), &g, &s)
                .await
                .unwrap()
                .expect("selective filter with physical row count must produce budget");
        let mut q_cert = q.clone();
        cert_budget.apply(&mut q_cert, &equal_dists, DistanceType::Dot);
        assert_eq!(q_cert.minimum_nprobes, 248);

        let uncert_budget =
            FilteredProbeBudget::from_prefilter(&q, &uncertified_index, Some(100_000), &g, &s)
                .await
                .unwrap()
                .expect("uncertified Dot must still produce filtered budget");
        let mut q_uncert = q.clone();
        uncert_budget.apply(&mut q_uncert, &equal_dists, DistanceType::Dot);
        assert_eq!(q_uncert.minimum_nprobes, 1_092);

        let vec_count_budget = FilteredProbeBudget::from_prefilter(
            &q,
            &certified_index,
            Some(certified_index.num_rows()),
            &g,
            &s,
        )
        .await
        .unwrap()
        .expect("vector-count denominator produces larger demand");
        let mut q_vec = q.clone();
        vec_count_budget.apply(&mut q_vec, &equal_dists, DistanceType::Dot);
        assert!(
            q_vec.minimum_nprobes > 447 && q_vec.minimum_nprobes < 958,
            "1.6M vector count gives demand=16,000 between k=10k (447) and k=100k (958), got {}",
            q_vec.minimum_nprobes
        );
    }

    #[test]
    fn test_unit_norm_dot_min_initial_nprobes_buckets_and_large_k_extrapolation() {
        // Separated distances so the floor determines the initial budget at every endpoint.
        let sep_dists: Vec<f32> = (0..4096)
            .map(|i| {
                if i == 0 {
                    0.0
                } else {
                    0.5 + (i as f32) * 0.001
                }
            })
            .collect();
        let geom = AutoProbeGeometry::new(true).with_mean_centroid_sim(Some(1.0));
        let cosine_caps = [50, 77, 106, 156, 192, 248, 447, 958];
        let dot_mins = [56, 144, 200, 211, 244, 279, 517, 1_009];

        let mut prev_floor = 0;
        for (idx, (&k, &expected_floor)) in PROFILE_ENDPOINTS
            .iter()
            .zip(UNIT_NORM_DOT_MIN_INITIAL_NPROBES.iter())
            .enumerate()
        {
            assert!(expected_floor >= prev_floor, "floors must be monotone");
            assert!(
                expected_floor <= cosine_caps[idx],
                "floor {expected_floor} exceeds cosine cap {} at k={k}",
                cosine_caps[idx]
            );
            assert!(
                expected_floor < dot_mins[idx],
                "floor {expected_floor} must remain below shipped Dot min {} at k={k}",
                dot_mins[idx]
            );
            prev_floor = expected_floor;

            let mut q = query();
            q.k = k;
            let got = compute_auto_probe_nprobes_with_geometry(
                &q,
                &sep_dists,
                DistanceType::Dot,
                None,
                geom,
            )
            .unwrap();
            assert_eq!(got, expected_floor, "bucket floor mismatch at k={k}");
        }

        // k > 100_000 extrapolation remains identical to Cosine (>= 738).
        let mut q_large = query();
        q_large.k = 200_000;
        let got_large = compute_auto_probe_nprobes_with_geometry(
            &q_large,
            &sep_dists,
            DistanceType::Dot,
            None,
            geom,
        )
        .unwrap();
        let expected_cos_large =
            compute_auto_probe_nprobes(&q_large, &sep_dists, DistanceType::Cosine, None).unwrap();
        assert_eq!(got_large, expected_cos_large);
        assert!(got_large > UNIT_NORM_DOT_MIN_INITIAL_NPROBES[7]);

        // Unrelated metrics are untouched at k=10 (Cosine floor remains 8).
        let mut q10 = query();
        q10.k = 10;
        assert_eq!(
            compute_auto_probe_nprobes(&q10, &sep_dists, DistanceType::Cosine, None).unwrap(),
            8
        );
        assert_eq!(
            compute_auto_probe_nprobes(&q10, &sep_dists, DistanceType::Dot, None).unwrap(),
            144
        );
    }

    #[test]
    fn test_unit_norm_dot_filtered_monotonicity_across_all_boundaries_efforts_and_caps() {
        let geom = AutoProbeGeometry::new(true).with_mean_centroid_sim(Some(1.0));
        let sep_dists: Vec<f32> = (0..2048)
            .map(|i| {
                if i == 0 {
                    0.0
                } else {
                    0.8 + (i as f32) * 0.001
                }
            })
            .collect();

        // Exact Gate 1 R1 counterexample: k=10, effort=0.25, r=1.0, crossing demand=200
        // (allowed=50_000 -> 49_000 out of 1_000_000 rows) must never decrease.
        let mut q_ce = query();
        q_ce.k = 10;
        q_ce.search_effort = 0.25;
        let b_50k = compute_auto_probe_nprobes_with_geometry(
            &q_ce,
            &sep_dists,
            DistanceType::Dot,
            Some(selective_filter(1_000_000, 50_000)),
            geom,
        )
        .unwrap();
        let b_49k = compute_auto_probe_nprobes_with_geometry(
            &q_ce,
            &sep_dists,
            DistanceType::Dot,
            Some(selective_filter(1_000_000, 49_000)),
            geom,
        )
        .unwrap();
        assert_eq!(b_50k, 17);
        assert!(
            b_49k >= b_50k,
            "crossing demand=200 decreased filtered budget: {b_50k} -> {b_49k}"
        );

        // Exhaustive sweep across all endpoint boundaries, non-default efforts, explicit caps,
        // and three distance regimes (floor-bound, interior, cap-bound).
        let interior_dists: Vec<f32> = (0..2048).map(|i| 0.2 + (i as f32) * 0.0012).collect();
        let cap_dists = vec![0.2_f32; 2048];
        let allowed_counts: &[u64] = &[
            900_000, 500_000, 200_000, 100_000, 99_000, 50_000, 49_000, 20_000, 19_500, 10_000,
            9_900, 2_000, 1_000, 990, 200, 100, 50,
        ];

        for (regime, dists) in [
            ("floor", sep_dists.as_slice()),
            ("interior", interior_dists.as_slice()),
            ("cap", cap_dists.as_slice()),
        ] {
            for max_np in [
                None,
                Some(16),
                Some(32),
                Some(40),
                Some(64),
                Some(128),
                Some(300),
            ] {
                for effort in [0.0, 0.05, 0.1, 0.25, 0.35, 0.5, 0.75, 1.0] {
                    let mut q = query();
                    q.k = 10;
                    q.search_effort = effort;
                    q.maximum_nprobes = max_np;

                    let mut prev = compute_auto_probe_nprobes_with_geometry(
                        &q,
                        dists,
                        DistanceType::Dot,
                        None,
                        geom,
                    )
                    .unwrap();
                    let upper = dists.len().min(max_np.unwrap_or(dists.len()));
                    assert!(prev <= upper);

                    for &allowed in allowed_counts {
                        let got = compute_auto_probe_nprobes_with_geometry(
                            &q,
                            dists,
                            DistanceType::Dot,
                            Some(selective_filter(1_000_000, allowed)),
                            geom,
                        )
                        .unwrap();
                        assert!(
                            got >= prev,
                            "non-monotone filtered budget: regime={regime} max_np={max_np:?} effort={effort} allowed={allowed} prev={prev} got={got}"
                        );
                        assert!(
                            got <= upper,
                            "exceeded cap: regime={regime} max_np={max_np:?} effort={effort} allowed={allowed} got={got} upper={upper}"
                        );
                        prev = got;
                    }
                }
            }
        }
    }

    #[test]
    fn test_unit_norm_dot_filtered_runtime_fallback_matches_shipped_dot_bit_for_bit() {
        let geom = AutoProbeGeometry::new(true).with_mean_centroid_sim(Some(0.75));
        let dists: Vec<f32> = (0..2048).map(|i| 0.2 + (i as f32) * 0.0015).collect();
        let oob_dists: Vec<f32> = (0..2048).map(|i| -0.7856 + (i as f32) * 0.005).collect();

        for effort in [0.1, 0.25, 0.5, 0.75] {
            for max_np in [None, Some(40), Some(400)] {
                for allowed in [50_000_u64, 20_000, 10_000, 1_000] {
                    let filter = Some(selective_filter(1_000_000, allowed));
                    let mut base_q = query();
                    base_q.k = 10;
                    base_q.search_effort = effort;
                    base_q.maximum_nprobes = max_np;

                    // Zero-norm, NaN-norm, and UInt8 fallback queries
                    for (label, key) in [
                        (
                            "zero",
                            Arc::new(Float32Array::from(vec![0.0_f32, 0.0]))
                                as arrow_array::ArrayRef,
                        ),
                        (
                            "nan",
                            Arc::new(Float32Array::from(vec![f32::NAN, 1.0]))
                                as arrow_array::ArrayRef,
                        ),
                        (
                            "u8",
                            Arc::new(arrow_array::UInt8Array::from(vec![1u8, 0]))
                                as arrow_array::ArrayRef,
                        ),
                    ] {
                        let mut q = base_q.clone();
                        q.key = key;
                        let shipped =
                            compute_auto_probe_nprobes(&q, &dists, DistanceType::Dot, filter)
                                .unwrap();
                        let got = compute_auto_probe_nprobes_with_geometry(
                            &q,
                            &dists,
                            DistanceType::Dot,
                            filter,
                            geom,
                        )
                        .unwrap();
                        assert_eq!(
                            got, shipped,
                            "filtered runtime fallback mismatch ({label}) effort={effort} max_np={max_np:?} allowed={allowed}"
                        );
                    }

                    // Out-of-bounds |dot_0| > ||q|| * 1.01 fallback query
                    let mut q_oob = base_q.clone();
                    q_oob.key = Arc::new(Float32Array::from(vec![0.5_f32, 0.8660254]));
                    let shipped_oob =
                        compute_auto_probe_nprobes(&q_oob, &oob_dists, DistanceType::Dot, filter)
                            .unwrap();
                    let got_oob = compute_auto_probe_nprobes_with_geometry(
                        &q_oob,
                        &oob_dists,
                        DistanceType::Dot,
                        filter,
                        geom,
                    )
                    .unwrap();
                    assert_eq!(
                        got_oob, shipped_oob,
                        "filtered OOB fallback mismatch effort={effort} max_np={max_np:?} allowed={allowed}"
                    );
                }
            }
        }
    }
}
