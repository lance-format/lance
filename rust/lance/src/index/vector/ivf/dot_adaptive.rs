// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::VecDeque;
use std::sync::Arc;

use arrow::array::ArrayData;
use arrow_array::{
    Array, FixedSizeListArray,
    cast::AsArray,
    types::{Float16Type, Float32Type, Float64Type, Int8Type},
};
use arrow_buffer::MutableBuffer;
use arrow_schema::DataType;
use lance_arrow::DataTypeExt;
use lance_core::Result;
use lance_index::vector::VectorIndex;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::flat::index::FlatIndex;
use lance_linalg::distance::MetricType;
use lance_linalg::kernels::normalize_fsl_owned;
use log::info;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use roaring::RoaringTreemap;
use tokio::sync::Mutex;

use crate::dataset::Dataset;
use crate::index::vector::builder::ExistingIndex;
use crate::index::vector::utils::{
    filter_finite_training_data, get_vector_type, maybe_sample_ivf_training_data_with_seed,
    sample_unseen_training_data_with_seed,
};

use super::{
    FixedIvfTrainingRanges, FixedIvfTrainingSampler, IvfModel, StreamingCoresetChunk,
    generate_fixed_training_ranges, range_len,
};

/// Minimum Euclidean norm coefficient of variation (`sigma / mu`) required for
/// `FlatIndex + RabitQuantizer(RawQuery) + DistanceType::Dot` builds to switch
/// IVF centroid training and partition assignment from spherical `Dot` to `L2`.
///
/// Below or equal to this threshold, vectors are near-constant-norm and stay on
/// the shipped spherical unit-norm `Dot` path to avoid angular-concentration
/// centroid shrinkage bias (`||c_j|| = R * rho_j`).
pub const DOT_ADAPTIVE_L2_MIN_NORM_CV: f64 = 0.04;

/// Rounding tolerance on [`DOT_ADAPTIVE_L2_MIN_NORM_CV`] so populations with
/// exact `CV == 0.04` (e.g., equal halves at norms `0.75` and `0.8125`) stay
/// on shipped `Dot` regardless of row order or Welford / parallel reduction
/// floating-point rounding.
const DOT_ADAPTIVE_L2_NORM_CV_EPS: f64 = 1e-9;

/// Shared rounding-aware threshold decision for switching
/// `Flat + RQ(RawQuery) + Dot` IVF training and partition assignment to `L2`.
///
/// Returns `true` only when `norm_cv` is finite and strictly exceeds
/// `DOT_ADAPTIVE_L2_MIN_NORM_CV + DOT_ADAPTIVE_L2_NORM_CV_EPS`.
pub fn should_use_dot_adaptive_l2(norm_cv: f64) -> bool {
    norm_cv.is_finite() && norm_cv > DOT_ADAPTIVE_L2_MIN_NORM_CV + DOT_ADAPTIVE_L2_NORM_CV_EPS
}

/// Optional internal Arrow schema metadata key persisted as `"true"` on
/// `index.idx` and `auxiliary.idx` when a `Flat + RQ(RawQuery) + Dot` IVF
/// segment was trained and assigned with adaptive `L2` partitioning.
///
/// Omitted for standard `Dot` segments (including low-CV builds and all legacy
/// pre-adaptive indices), keeping low-CV index files bit-identical on disk and
/// allowing zero-I/O provenance resolution on reopen, append, merge, split,
/// join, remap, cross-table `initialize_index`, and distributed merge.
pub const IVF_DOT_L2_ASSIGNMENT_METADATA_KEY: &str = "lance:ivf_dot_l2_assignment";

fn try_for_each_finite_vector_norm(
    data: &FixedSizeListArray,
    start_row: usize,
    end_row: usize,
    mut on_norm: impl FnMut(usize, f64) -> std::ops::ControlFlow<()>,
) -> std::ops::ControlFlow<()> {
    let dim = data.value_length() as usize;
    let offset = data.offset();
    let values = data.values();
    let has_child_nulls = values.null_count() > 0;

    let mut push_norm_sq = |row: usize, norm_sq: f64| -> std::ops::ControlFlow<()> {
        if !norm_sq.is_finite() {
            return std::ops::ControlFlow::Continue(());
        }
        let norm = norm_sq.sqrt();
        if norm.is_finite() {
            on_norm(row, norm)
        } else {
            std::ops::ControlFlow::Continue(())
        }
    };

    match data.value_type() {
        DataType::Float16 => {
            let vals = values.as_primitive::<Float16Type>().values();
            for row in start_row..end_row {
                if data.is_null(row) {
                    continue;
                }
                let start = (offset + row) * dim;
                let end = start + dim;
                if has_child_nulls && (start..end).any(|i| values.is_null(i)) {
                    continue;
                }
                // IEEE 754: every finite square is >= 0.0 and any NaN/Inf squares
                // to NaN/+Inf, so a single row-level `norm_sq.is_finite()` check
                // in `push_norm_sq` is exact while allowing branchless SIMD FMA.
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                let mut s3 = 0.0_f64;
                let (chunks, remainder) = vals[start..end].as_chunks::<4>();
                for c in chunks {
                    let x0 = c[0].to_f64();
                    let x1 = c[1].to_f64();
                    let x2 = c[2].to_f64();
                    let x3 = c[3].to_f64();
                    s0 += x0 * x0;
                    s1 += x1 * x1;
                    s2 += x2 * x2;
                    s3 += x3 * x3;
                }
                for &v in remainder {
                    let x = v.to_f64();
                    s0 += x * x;
                }
                push_norm_sq(row, (s0 + s1) + (s2 + s3))?;
            }
        }
        DataType::Float32 => {
            let vals = values.as_primitive::<Float32Type>().values();
            for row in start_row..end_row {
                if data.is_null(row) {
                    continue;
                }
                let start = (offset + row) * dim;
                let end = start + dim;
                if has_child_nulls && (start..end).any(|i| values.is_null(i)) {
                    continue;
                }
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                let mut s3 = 0.0_f64;
                let (chunks, remainder) = vals[start..end].as_chunks::<4>();
                for c in chunks {
                    let x0 = c[0] as f64;
                    let x1 = c[1] as f64;
                    let x2 = c[2] as f64;
                    let x3 = c[3] as f64;
                    s0 += x0 * x0;
                    s1 += x1 * x1;
                    s2 += x2 * x2;
                    s3 += x3 * x3;
                }
                for &v in remainder {
                    let x = v as f64;
                    s0 += x * x;
                }
                push_norm_sq(row, (s0 + s1) + (s2 + s3))?;
            }
        }
        DataType::Float64 => {
            let vals = values.as_primitive::<Float64Type>().values();
            for row in start_row..end_row {
                if data.is_null(row) {
                    continue;
                }
                let start = (offset + row) * dim;
                let end = start + dim;
                if has_child_nulls && (start..end).any(|i| values.is_null(i)) {
                    continue;
                }
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                let mut s3 = 0.0_f64;
                let (chunks, remainder) = vals[start..end].as_chunks::<4>();
                for c in chunks {
                    s0 += c[0] * c[0];
                    s1 += c[1] * c[1];
                    s2 += c[2] * c[2];
                    s3 += c[3] * c[3];
                }
                for &x in remainder {
                    s0 += x * x;
                }
                push_norm_sq(row, (s0 + s1) + (s2 + s3))?;
            }
        }
        DataType::Int8 => {
            let vals = values.as_primitive::<Int8Type>().values();
            for row in start_row..end_row {
                if data.is_null(row) {
                    continue;
                }
                let start = (offset + row) * dim;
                let end = start + dim;
                if has_child_nulls && (start..end).any(|i| values.is_null(i)) {
                    continue;
                }
                let mut norm_sq: i64 = 0;
                for &v in &vals[start..end] {
                    let x = v as i64;
                    norm_sq += x * x;
                }
                push_norm_sq(row, norm_sq as f64)?;
            }
        }
        _ => {}
    }
    std::ops::ControlFlow::Continue(())
}

fn accumulate_vector_norm_stats_range(
    data: &FixedSizeListArray,
    start_row: usize,
    end_row: usize,
    count: &mut usize,
    mean: &mut f64,
    m2: &mut f64,
) {
    let _ = try_for_each_finite_vector_norm(data, start_row, end_row, |_row, norm| {
        *count += 1;
        let delta = norm - *mean;
        *mean += delta / (*count as f64);
        let delta2 = norm - *mean;
        *m2 += delta * delta2;
        std::ops::ControlFlow::Continue(())
    });
}

fn merge_norm_stats(
    count: &mut usize,
    mean: &mut f64,
    m2: &mut f64,
    other_count: usize,
    other_mean: f64,
    other_m2: f64,
) {
    if other_count == 0 {
        return;
    }
    if *count == 0 {
        *count = other_count;
        *mean = other_mean;
        *m2 = other_m2;
        return;
    }
    let combined = *count + other_count;
    let delta = other_mean - *mean;
    let other_weight = other_count as f64 / combined as f64;
    *mean += delta * other_weight;
    *m2 += other_m2 + delta * delta * (*count as f64 * other_weight);
    *count = combined;
}

/// Accumulate exact `f64` Euclidean norms into Welford's online mean/M2 state.
fn accumulate_vector_norm_stats(
    data: &FixedSizeListArray,
    count: &mut usize,
    mean: &mut f64,
    m2: &mut f64,
) {
    const PARALLEL_CHUNK_ROWS: usize = 1024;
    let dim_i32 = data.value_length();
    if dim_i32 <= 0 || data.is_empty() {
        return;
    }
    if data.len() <= PARALLEL_CHUNK_ROWS {
        accumulate_vector_norm_stats_range(data, 0, data.len(), count, mean, m2);
        return;
    }
    let num_chunks = data.len().div_ceil(PARALLEL_CHUNK_ROWS);
    let partials: Vec<(usize, f64, f64)> = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start_row = chunk_idx * PARALLEL_CHUNK_ROWS;
            let end_row = (start_row + PARALLEL_CHUNK_ROWS).min(data.len());
            let mut local_count = 0usize;
            let mut local_mean = 0.0_f64;
            let mut local_m2 = 0.0_f64;
            accumulate_vector_norm_stats_range(
                data,
                start_row,
                end_row,
                &mut local_count,
                &mut local_mean,
                &mut local_m2,
            );
            (local_count, local_mean, local_m2)
        })
        .collect();
    for (local_count, local_mean, local_m2) in partials {
        merge_norm_stats(count, mean, m2, local_count, local_mean, local_m2);
    }
}

fn finalize_vector_norm_cv(count: usize, mean: f64, m2: f64) -> f64 {
    if count < 2 || !mean.is_finite() || mean <= 1e-12 {
        return 0.0;
    }
    let variance = (m2 / count as f64).max(0.0);
    let cv = variance.sqrt() / mean;
    if cv.is_finite() { cv } else { 0.0 }
}

/// Compute the population coefficient of variation (`sigma / mu`) of Euclidean
/// vector norms across all valid finite rows in `data`.
///
/// Returns `0.0` when fewer than 2 valid finite rows exist, when `mu <= 1e-12`,
/// or for unsupported vector value types.
pub fn compute_vector_norm_cv(data: &FixedSizeListArray) -> f64 {
    let mut count = 0usize;
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    accumulate_vector_norm_stats(data, &mut count, &mut mean, &mut m2);
    finalize_vector_norm_cv(count, mean, m2)
}

/// Compact a `FixedSizeListArray` whose underlying value buffer retains
/// substantially more allocated capacity than live rows (e.g., an empty or
/// sparse nullable chunk whose `MutableBuffer` was pre-sized for a full step).
pub(super) fn compact_fsl_if_sparse(fsl: FixedSizeListArray) -> Result<FixedSizeListArray> {
    if fsl.is_empty() {
        return Ok(arrow_array::new_empty_array(fsl.data_type())
            .as_fixed_size_list()
            .clone());
    }
    let DataType::FixedSizeList(field, dim_i32) = fsl.data_type().clone() else {
        return Ok(fsl);
    };
    let Some(byte_width) = fsl.data_type().byte_width_opt().filter(|&w| w > 0) else {
        return Ok(fsl);
    };
    let values = fsl.values();
    if fsl.null_count() > 0 || values.null_count() > 0 {
        return Ok(fsl);
    }
    let value_data = values.to_data();
    let Some(buf) = value_data.buffers().first() else {
        return Ok(fsl);
    };
    let live_bytes = fsl.len() * byte_width;
    if buf.capacity() <= live_bytes.saturating_mul(2) {
        return Ok(fsl);
    }
    let dim = dim_i32 as usize;
    let elem_width = byte_width / dim;
    let start_byte = (value_data.offset() + fsl.offset() * dim) * elem_width;
    let end_byte = start_byte + live_bytes;
    let mut tight = MutableBuffer::with_capacity(live_bytes);
    tight.extend_from_slice(&buf.as_slice()[start_byte..end_byte]);
    let child = arrow_array::make_array(
        ArrayData::builder(values.data_type().clone())
            .len(fsl.len() * dim)
            .add_buffer(tight.into())
            .build()?,
    );
    Ok(FixedSizeListArray::try_new(field, dim_i32, child, None)?)
}

/// Classification of Euclidean norms across finite nonzero IVF centroids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CentroidNormRegime {
    /// Every finite nonzero centroid is within the unit-norm tolerance
    /// (or centroids are absent/empty/unsupported dtype).
    AllUnit,
    /// At least one finite nonzero centroid has Euclidean norm strictly above
    /// `1.0 + tol`. Unreachable by streaming-coreset `DotMetricPolicy`
    /// (convex combinations of unit summaries satisfy `||c_j|| <= 1.0 + tol`).
    AboveUnit,
    /// Every finite nonzero centroid satisfies `||c_j|| <= 1.0 + tol`, and at
    /// least one satisfies `||c_j|| < 1.0 - tol`.
    SubUnitOnly,
}

/// Classify finite nonzero centroids into [`CentroidNormRegime`].
///
/// Exact/near-zero centroids (`||c|| <= 1e-12`) are skipped because spherical
/// `Dot` centroid normalization leaves zero vectors at norm `0`.
pub(super) fn classify_centroid_norms(
    centroids: Option<&FixedSizeListArray>,
) -> CentroidNormRegime {
    let Some(centroids) = centroids else {
        return CentroidNormRegime::AllUnit;
    };
    if centroids.value_length() <= 0 || centroids.is_empty() {
        return CentroidNormRegime::AllUnit;
    }

    let tol = match centroids.value_type() {
        DataType::Float16 => 1e-2_f64,
        DataType::Float32 | DataType::Float64 => 1e-3_f64,
        _ => return CentroidNormRegime::AllUnit,
    };

    let mut has_below_unit = false;
    let flow = try_for_each_finite_vector_norm(centroids, 0, centroids.len(), |_row, norm| {
        if norm <= 1e-12 {
            return std::ops::ControlFlow::Continue(());
        }
        if norm > 1.0 + tol {
            return std::ops::ControlFlow::Break(());
        }
        if (norm - 1.0).abs() > tol {
            has_below_unit = true;
        }
        std::ops::ControlFlow::Continue(())
    });

    if flow.is_break() {
        CentroidNormRegime::AboveUnit
    } else if has_below_unit {
        CentroidNormRegime::SubUnitOnly
    } else {
        CentroidNormRegime::AllUnit
    }
}

/// Return `true` iff any finite nonzero centroid in `centroids` has Euclidean
/// norm outside the unit-norm tolerance (`1e-2` for `Float16`, `1e-3` for
/// `Float32`/`Float64`).
///
/// Exact/near-zero centroids (`||c|| <= 1e-12`) are skipped because spherical
/// `Dot` centroid normalization leaves zero vectors at norm `0`.
#[cfg(test)]
pub fn has_non_unit_centroids(centroids: Option<&FixedSizeListArray>) -> bool {
    !matches!(
        classify_centroid_norms(centroids),
        CentroidNormRegime::AllUnit
    )
}

/// Read the persisted adaptive `L2` assignment policy from an opened
/// `IVFIndex<FlatIndex, RabitQuantizer>`, returning `None` for other index
/// types.
pub fn index_uses_dot_l2_assignment(index: &dyn VectorIndex) -> Option<bool> {
    index
        .as_any()
        .downcast_ref::<super::v2::IVFIndex<FlatIndex, RabitQuantizer>>()
        .map(super::v2::IVFIndex::dot_l2_assignment)
}

/// Returns `true` when `existing_sources` contains at least one opened
/// `IVFIndex<FlatIndex, RabitQuantizer>` and every such RQ source shares the
/// exact centroid array of `ivf`.
pub fn ivf_matches_rq_existing_sources(ivf: &IvfModel, existing_sources: &[ExistingIndex]) -> bool {
    let Some(expected) = ivf.centroids_array() else {
        return false;
    };
    let mut saw_rq = false;
    for source in existing_sources {
        if let Some(rq) = source
            .index
            .as_any()
            .downcast_ref::<super::v2::IVFIndex<FlatIndex, RabitQuantizer>>()
        {
            saw_rq = true;
            if rq.ivf_model().centroids_array() != Some(expected) {
                return false;
            }
        }
    }
    saw_rq
}

/// Resolve whether a reopened `Flat + RQ(RawQuery) + Dot` IVF model should use
/// `L2` partition assignment on incremental append / merge / split / join.
///
/// When opened `IVFIndex<FlatIndex, RabitQuantizer>` segments are present in
/// `existing_sources`, reads the persisted optional schema metadata key
/// (`lance:ivf_dot_l2_assignment`) in zero I/O:
/// - adaptive-`L2` segments persist `"true"` -> `Ok(true)`, regardless of
///   centroid norm regime (`AboveUnit`, `SubUnitOnly`, or `AllUnit`) and
///   regardless of subsequent appends, deletes, joins, overlays, or
///   cross-table shifts.
/// - legacy pre-adaptive segments and low-CV `Dot` segments omit the key ->
///   `Ok(false)`, preserving bit-identical `Dot` behavior even when streaming
///   coreset training emitted sub-unit centroids (`k > 256` or shrunk by `join`).
/// - mixed `[L2, Dot]` / `[Dot, L2]` sources return an error rather than
///   silently overriding either segment's assignment provenance.
///
/// When no opened `IVFIndex<FlatIndex, RabitQuantizer>` is provided (e.g.,
/// synthetic in-memory `BuildInput` unit tests), falls back to
/// `CentroidNormRegime::AboveUnit`.
pub fn resolve_reopened_dot_l2_assignment(
    centroids: Option<&FixedSizeListArray>,
    existing_sources: &[ExistingIndex],
) -> Result<bool> {
    let mut resolved: Option<bool> = None;
    for source in existing_sources {
        if let Some(use_l2) = index_uses_dot_l2_assignment(source.index.as_ref()) {
            if let Some(expected) = resolved
                && expected != use_l2
            {
                return Err(lance_core::Error::index(format!(
                    "vector index segments do not share IVF dot L2 assignment policy (expected {expected}, got {use_l2})"
                )));
            }
            resolved = Some(use_l2);
        }
    }
    if let Some(use_l2) = resolved {
        return Ok(use_l2);
    }
    Ok(matches!(
        classify_centroid_norms(centroids),
        CentroidNormRegime::AboveUnit
    ))
}

/// Given `drawn_offsets`, the chunk takes only rows absent from that set and
/// stops drawing once the set holds the paired number of offsets.
pub(super) async fn sample_ivf_training_chunk(
    dataset: &Dataset,
    column: &str,
    sample_size_hint: usize,
    metric_type: MetricType,
    fragment_ids: Option<&[u32]>,
    drawn_offsets: Option<(&Arc<Mutex<RoaringTreemap>>, usize)>,
    rng_seed: Option<u64>,
) -> Result<(FixedSizeListArray, MetricType)> {
    let training_data = match drawn_offsets {
        Some((drawn_offsets, max_drawn)) => {
            sample_unseen_training_data_with_seed(
                dataset,
                column,
                sample_size_hint,
                fragment_ids,
                drawn_offsets.clone(),
                max_drawn,
                rng_seed,
            )
            .await?
        }
        None => {
            maybe_sample_ivf_training_data_with_seed(
                dataset,
                column,
                sample_size_hint,
                fragment_ids,
                rng_seed,
            )
            .await?
        }
    };
    let (training_data, mt) = if metric_type == MetricType::Cosine {
        let training_data = normalize_fsl_owned(training_data)?;
        (training_data, MetricType::L2)
    } else {
        (training_data, metric_type)
    };
    Ok((filter_finite_training_data(training_data)?, mt))
}

// Deterministic per-step RNG seed so a verify-and-replay streaming pass draws
// the exact same sample schedule as Pass 1 across nullable, fragment-filtered,
// standard-streaming, and multivector columns.
#[cfg(test)]
tokio::task_local! {
    pub(crate) static TEST_STREAMING_DOT_ADAPTIVE_SEED: u64;
}

pub(super) fn next_streaming_pass_seed() -> u64 {
    #[cfg(test)]
    if let Ok(seed) = TEST_STREAMING_DOT_ADAPTIVE_SEED.try_with(|seed| *seed) {
        return seed;
    }
    SmallRng::from_os_rng().random()
}

pub fn streaming_step_seed(pass_seed: u64, step: usize) -> u64 {
    // SplitMix64 finalizer derives an independent deterministic seed per step.
    let mut z = pass_seed.wrapping_add((step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub(super) struct StreamingCoresetSampleSchedule<'a> {
    pub(super) fixed_sampler: Option<FixedIvfTrainingSampler<'a>>,
    pub(super) selection_rows: usize,
    pub(super) requested_rows: usize,
    pub(super) fixed_sample_ranges: Option<FixedIvfTrainingRanges>,
    drawn_offsets: Option<Arc<Mutex<RoaringTreemap>>>,
    pub(super) independent_steps: bool,
    remaining_sample_rate: usize,
    sample_offset: usize,
    requested_read: usize,
    pub(super) rows_requested: usize,
    pass_seed: Option<u64>,
    step_index: usize,
}

impl<'a> StreamingCoresetSampleSchedule<'a> {
    pub(super) async fn new(
        dataset: &'a Dataset,
        column: &'a str,
        num_partitions: usize,
        total_sample_rate: usize,
        fragment_ids: Option<&'a [u32]>,
        pass_seed: Option<u64>,
    ) -> Result<Self> {
        let fixed_sampler = if fragment_ids.is_none() {
            FixedIvfTrainingSampler::try_new(dataset, column)?
        } else {
            None
        };
        let selection_rows = match fragment_ids {
            Some(fragment_ids) => dataset.count_rows_in_fragments(fragment_ids).await?,
            None => dataset.count_rows(None).await?,
        };
        let requested_rows = num_partitions * total_sample_rate;
        let fixed_sample_ranges = fixed_sampler.as_ref().map(|sampler| {
            generate_fixed_training_ranges(
                selection_rows,
                selection_rows.min(requested_rows),
                dataset.table_state.storage.as_ref().block_size(),
                sampler.byte_width,
            )
        });
        // A row sampled by two steps can end up as two identical summaries, which
        // the final k-means cannot split, so resampled steps skip drawn rows.
        // Multivector columns, whose rows hold many vectors, keep independent draws.
        let drawn_offsets = (fixed_sampler.is_none()
            && matches!(
                get_vector_type(dataset.schema(), column)?.0,
                DataType::FixedSizeList(_, _)
            ))
        .then(|| Arc::new(Mutex::new(RoaringTreemap::new())));
        let independent_steps = fixed_sampler.is_none() && drawn_offsets.is_none();
        Ok(Self {
            fixed_sampler,
            selection_rows,
            requested_rows,
            fixed_sample_ranges,
            drawn_offsets,
            independent_steps,
            remaining_sample_rate: total_sample_rate,
            sample_offset: 0,
            requested_read: 0,
            rows_requested: 0,
            pass_seed,
            step_index: 0,
        })
    }

    pub(super) async fn next_chunk(
        &mut self,
        dataset: &Dataset,
        column: &str,
        metric_type: MetricType,
        fragment_ids: Option<&[u32]>,
        num_partitions: usize,
        streaming_sample_rate: usize,
    ) -> Result<Option<(usize, usize, FixedSizeListArray, MetricType)>> {
        if self.remaining_sample_rate == 0 {
            return Ok(None);
        }
        self.step_index += 1;
        let step_sample_rate = self.remaining_sample_rate.min(streaming_sample_rate);
        self.remaining_sample_rate -= step_sample_rate;
        let step_sample_size = num_partitions * step_sample_rate;
        self.requested_read += step_sample_size;

        let (training_data, sampled_metric) = if let (Some(sample_ranges), Some(sampler)) =
            (&self.fixed_sample_ranges, &self.fixed_sampler)
        {
            // Each step reads its share of the planned rows, so a selection
            // smaller than the requested sample still reaches every step.
            let chunk_end = (self.requested_read as u128 * sample_ranges.num_rows() as u128
                / self.requested_rows as u128) as usize;
            let ranges = sample_ranges.chunk(self.sample_offset, chunk_end - self.sample_offset);
            let step_rows = ranges.iter().map(range_len).sum::<usize>();
            self.sample_offset += step_rows;
            self.rows_requested += step_rows;
            sampler.sample_ranges(&ranges, metric_type).await?
        } else {
            // Each step draws at most its share of the selection, nulls
            // included, so nulls cannot leave the later steps short of rows.
            let max_drawn = (self.requested_read as u128 * self.selection_rows as u128
                / self.requested_rows as u128) as usize;
            let before_drawn = if let Some(drawn) = &self.drawn_offsets {
                Some(drawn.lock().await.len() as usize)
            } else {
                None
            };
            let res = sample_ivf_training_chunk(
                dataset,
                column,
                step_sample_size,
                metric_type,
                fragment_ids,
                self.drawn_offsets
                    .as_ref()
                    .map(|drawn_offsets| (drawn_offsets, max_drawn)),
                self.pass_seed
                    .map(|seed| streaming_step_seed(seed, self.step_index)),
            )
            .await?;
            if let (Some(drawn), Some(before)) = (&self.drawn_offsets, before_drawn) {
                let after = drawn.lock().await.len() as usize;
                self.rows_requested += after.saturating_sub(before);
            } else {
                self.rows_requested += res.0.len();
            }
            res
        };
        Ok(Some((
            step_sample_rate,
            step_sample_size,
            training_data,
            sampled_metric,
        )))
    }
}

/// Running Welford accumulator for exact full-sample vector norm CV during a
/// single streaming IVF training pass.
#[derive(Default)]
pub(super) struct StreamingDotCvAccumulator {
    count: usize,
    mean: f64,
    m2: f64,
}

impl StreamingDotCvAccumulator {
    pub(super) fn observe(&mut self, vectors: &FixedSizeListArray) {
        accumulate_vector_norm_stats(vectors, &mut self.count, &mut self.mean, &mut self.m2);
    }

    pub(super) fn decide(&self) -> (f64, bool) {
        let cv = finalize_vector_norm_cv(self.count, self.mean, self.m2);
        (cv, should_use_dot_adaptive_l2(cv))
    }

    pub(super) fn assert_replay_matches(&self, expected_l2: bool) {
        let (cv, actual_l2) = self.decide();
        debug_assert_eq!(
            actual_l2, expected_l2,
            "streaming verify-and-replay pass must preserve the exact sample CV decision (replay cv={cv:.6})"
        );
    }
}

/// Result of a single streaming coreset IVF training pass.
pub(super) enum StreamingCoresetPassOutcome {
    Trained(IvfModel),
    ReplayWithMetric { dot_l2: bool, rows_requested: usize },
}

/// Result of a single standard streaming IVF training pass (`k <= 256`).
pub(super) enum StreamingIvfPassOutcome {
    Trained(IvfModel, bool),
    ReplayWithDotL2(bool),
}

/// Peek at most one non-empty scheduled streaming-coreset chunk (strictly within
/// the single-step `streaming_sample_rate * num_partitions` memory contract) to
/// choose Pass 1's initial metric (`Dot` vs `L2`).
///
/// Any leading 0-row chunks (on sparse nullable columns) are compacted to 0-byte
/// empty arrays so step numbering stays unchanged. Full-sample exact norm CV is
/// accumulated across all chunks during Pass 1 and verified before centroid
/// training; if the full-sample exact decision disagrees with Pass 1's initial
/// speculation (non-stationary / ordered distributions), the caller replays once
/// with the confirmed metric.
pub(super) async fn peek_initial_streaming_coreset_dot_l2(
    dataset: &Dataset,
    column: &str,
    fragment_ids: Option<&[u32]>,
    num_partitions: usize,
    streaming_sample_rate: usize,
    schedule: &mut StreamingCoresetSampleSchedule<'_>,
    buffered_chunks: &mut VecDeque<StreamingCoresetChunk>,
) -> Result<(MetricType, bool)> {
    let mut speculated_use_l2 = false;
    while let Some((sr, ss, data, mt)) = schedule
        .next_chunk(
            dataset,
            column,
            MetricType::Dot,
            fragment_ids,
            num_partitions,
            streaming_sample_rate,
        )
        .await?
    {
        let has_rows = !data.is_empty();
        if has_rows {
            let chunk_cv = compute_vector_norm_cv(&data);
            speculated_use_l2 = should_use_dot_adaptive_l2(chunk_cv);
            if speculated_use_l2 {
                info!(
                    "Speculating streaming coreset IVF_RQ Dot training with L2 from initial chunk (norm_cv={chunk_cv:.4} > {})",
                    DOT_ADAPTIVE_L2_MIN_NORM_CV
                );
            }
        }
        buffered_chunks.push_back((sr, ss, compact_fsl_if_sparse(data)?, mt));
        if has_rows {
            break;
        }
    }
    if speculated_use_l2 {
        // `sample_ivf_training_chunk` returns identical unnormalized vectors
        // for Dot and L2; relabel the single peeked chunk for `L2MetricPolicy`.
        for chunk in buffered_chunks.iter_mut() {
            chunk.3 = MetricType::L2;
        }
        Ok((MetricType::L2, true))
    } else {
        Ok((MetricType::Dot, false))
    }
}
