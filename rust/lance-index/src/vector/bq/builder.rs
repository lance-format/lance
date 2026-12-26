// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow::array::AsArray;
use arrow::datatypes::{Float16Type, Float32Type, Float64Type};
use arrow_array::{Array, ArrayRef, FixedSizeListArray, UInt8Array};
use arrow_schema::{DataType, Field};
use bitvec::prelude::{BitVec, Lsb0};
use lance_arrow::{ArrowFloatType, FixedSizeListArrayExt, FloatArray, FloatType};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use ndarray::{Axis, ShapeBuilder, s};
use num_traits::{AsPrimitive, FromPrimitive};
use rand_distr::Distribution;
use rayon::prelude::*;

use crate::vector::bq::storage::{
    RABIT_CODE_COLUMN, RABIT_METADATA_KEY, RabitQuantizationMetadata, RabitQuantizationStorage,
    RabitQueryEstimator, rabit_binary_code_field, rabit_ex_code_field,
};
use crate::vector::bq::transform::{
    ADD_FACTORS_FIELD, ERROR_FACTORS_FIELD, EX_ADD_FACTORS_FIELD, EX_SCALE_FACTORS_FIELD,
    RabitRowFactors, SCALE_FACTORS_FIELD,
};
use crate::vector::bq::{
    RABIT_DEFAULT_NUM_BITS, RQBuildParams, RQRotationType, rabit_binary_code_bytes, rabit_ex_bits,
    rotation::{apply_fast_rotation, fast_rotation_signs_len, random_fast_rotation_signs},
    validate_rq_num_bits,
};
use crate::vector::quantizer::{Quantization, Quantizer, QuantizerBuildParams};

/// Build parameters for RabitQuantizer.
///
/// num_bits: the number of bits per dimension. Defaults to 5.
pub struct RabitBuildParams {
    pub num_bits: u8,
    pub rotation_type: RQRotationType,
}

impl Default for RabitBuildParams {
    fn default() -> Self {
        Self {
            num_bits: RABIT_DEFAULT_NUM_BITS,
            rotation_type: RQRotationType::default(),
        }
    }
}

impl QuantizerBuildParams for RabitBuildParams {
    fn sample_size(&self) -> usize {
        // RabitQ doesn't need to sample any data
        0
    }
}

#[derive(Debug, Clone, DeepSizeOf)]
pub struct RabitQuantizer {
    metadata: RabitQuantizationMetadata,
}

pub(crate) struct RabitQuantizedBatch {
    pub binary_codes: ArrayRef,
    pub ex_codes: Option<ArrayRef>,
    #[cfg(test)]
    pub ex_res_dot_dists: Option<Vec<f32>>,
    #[cfg(test)]
    pub rotated_residuals: Option<Vec<f32>>,
    #[cfg(test)]
    pub ex_code_values: Option<Vec<u8>>,
}

#[inline]
#[doc(hidden)]
pub fn pack_sign_bits(codes: &mut [u8], rotated: &[f32]) {
    codes.fill(0);
    for (bit_idx, value) in rotated.iter().enumerate() {
        if value.is_sign_positive() {
            codes[bit_idx / u8::BITS as usize] |= 1u8 << (bit_idx % u8::BITS as usize);
        }
    }
}

const EX_QUANTIZATION_EPSILON: f32 = 1.0e-5;
const EX_TIGHT_START: [f32; 9] = [0.0, 0.15, 0.20, 0.52, 0.59, 0.71, 0.75, 0.77, 0.81];

#[derive(Default)]
struct ExQuantizationScratch {
    abs_normalized: Vec<f32>,
    current_codes: Vec<usize>,
    thresholds: Vec<u64>,
    radix: Vec<u64>,
    comparison: Vec<(f32, usize)>,
    offsets: Vec<usize>,
}

impl ExQuantizationScratch {
    fn new(dim: usize, ex_bits: u8) -> Self {
        if ex_bits == 0 {
            return Self::default();
        }
        let max_code = (1usize << ex_bits) - 1;
        // Only the tight search interval can emit events. Allow one extra
        // transition per dimension for rounding at either interval boundary.
        let events_per_dim =
            (max_code as f64 * (1.0 - EX_TIGHT_START[ex_bits as usize] as f64)).ceil() as usize + 1;
        let max_events = dim * events_per_dim.min(max_code);
        // Growing buffers on workers can realloc blocks from another malloc
        // arena. Allocate the known bounds once and reuse them across rows.
        Self {
            abs_normalized: Vec::with_capacity(dim),
            current_codes: Vec::with_capacity(dim),
            thresholds: Vec::with_capacity(max_events),
            radix: Vec::with_capacity(max_events),
            comparison: Vec::new(),
            offsets: Vec::with_capacity(dim),
        }
    }
}

/// Reusable per-worker scratch for zero-allocation row-wise RaBitQ quantization.
#[doc(hidden)]
pub struct RabitRowQuantizerScratch {
    rotated: Vec<f32>,
    abs_normalized: Vec<f32>,
    ex_values: Vec<u8>,
}

impl RabitRowQuantizerScratch {
    #[doc(hidden)]
    pub fn new(dim: usize, num_bits: u8) -> Result<Self> {
        let ex_bits = rabit_ex_bits(num_bits)?;
        Ok(Self {
            rotated: vec![0.0f32; dim],
            abs_normalized: vec![0.0f32; if ex_bits == 0 { 0 } else { dim }],
            ex_values: vec![0u8; if ex_bits == 0 { 0 } else { dim }],
        })
    }

    #[doc(hidden)]
    pub fn heap_bytes(&self) -> usize {
        self.rotated.capacity() * std::mem::size_of::<f32>()
            + self.abs_normalized.capacity() * std::mem::size_of::<f32>()
            + self.ex_values.capacity()
    }
}

/// Output raw-query factors produced by [`RabitQuantizer::quantize_residual_row_into`].
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RabitQuantizedRowFactors {
    #[doc(hidden)]
    pub add: f32,
    #[doc(hidden)]
    pub scale: f32,
    #[doc(hidden)]
    pub error: f32,
    #[doc(hidden)]
    pub ex_add: f32,
    #[doc(hidden)]
    pub ex_scale: f32,
}

fn quantization_min_len(num_rows: usize) -> usize {
    // Leave enough jobs for load balancing while bounding scratch creation.
    // A fixed row minimum serializes small and trailing batches.
    (num_rows / (rayon::current_num_threads() * 4)).max(1)
}

/// Sort packed `(positive_f32_bits, index)` values by their floating-point key.
///
/// All thresholds emitted by [`best_ex_rescale_factor_with_scratch`] are positive and finite,
/// so their IEEE-754 bit patterns have the same order as the represented values.
/// Four stable byte-wise passes avoid the comparison-heavy tuple sort on every
/// vector while preserving the exact threshold order.
fn radix_sort_positive_f32_indices(values: &mut [u64], scratch: &mut Vec<u64>) {
    if values.len() < 2 {
        return;
    }

    fn pass(source: &[u64], destination: &mut [u64], shift: u32) {
        let mut offsets = [0usize; 256];
        for &value in source {
            offsets[((value >> shift) & 0xff) as usize] += 1;
        }
        let mut next_offset = 0;
        for offset in &mut offsets {
            let count = *offset;
            *offset = next_offset;
            next_offset += count;
        }
        for &value in source {
            let bucket = ((value >> shift) & 0xff) as usize;
            destination[offsets[bucket]] = value;
            offsets[bucket] += 1;
        }
    }

    // Skip any byte pass whose bits are completely invariant across all keys
    // (common for the top exponent byte when thresholds lie in [0.75*t_end, t_end]).
    let mut or_bits = 0u32;
    let mut and_bits = u32::MAX;
    for &value in values.iter() {
        let key = (value >> 32) as u32;
        or_bits |= key;
        and_bits &= key;
    }
    let varying = or_bits ^ and_bits;
    if varying == 0 {
        return;
    }

    scratch.resize(values.len(), 0);
    let mut in_scratch = false;
    for shift in [32u32, 40, 48, 56] {
        if ((varying >> (shift - 32)) & 0xff) == 0 {
            continue;
        }
        if !in_scratch {
            pass(values, scratch, shift);
        } else {
            pass(scratch, values, shift);
        }
        in_scratch = !in_scratch;
    }
    if in_scratch {
        values.copy_from_slice(scratch);
    }
}

/// Sort RQ threshold events without changing the existing equal-key behavior.
///
/// The quantizer updates its floating-point objective after every event, so the
/// order chosen by the previous unstable comparison sort remains observable when
/// thresholds tie. Radix sort the common unique-key case, but reconstruct the
/// original event order and use the previous sort when duplicate keys are found.
fn sort_ex_thresholds(
    values: &mut [u64],
    radix: &mut Vec<u64>,
    comparison: &mut Vec<(f32, usize)>,
    offsets: &mut Vec<usize>,
    dim: usize,
) {
    radix_sort_positive_f32_indices(values, radix);
    let has_duplicate_keys = values
        .windows(2)
        .any(|pair| pair[0] >> u32::BITS == pair[1] >> u32::BITS);
    if !has_duplicate_keys {
        return;
    }

    // Events were emitted by dimension, then increasing threshold. A stable
    // counting scatter restores that order in linear time. Preserve the exact
    // tuple type and comparison sort because its equal-key order is observable.
    offsets.clear();
    offsets.resize(dim, 0);
    for &value in values.iter() {
        offsets[value as u32 as usize] += 1;
    }
    let mut offset = 0;
    for count in offsets.iter_mut() {
        let next = offset + *count;
        *count = offset;
        offset = next;
    }
    // Allocate the fallback only when needed, but reserve the same event bound
    // as radix scratch so later rows cannot repeatedly grow this buffer.
    if comparison.capacity() < radix.capacity() {
        comparison.reserve(radix.capacity() - comparison.len());
    }
    comparison.resize(values.len(), (0.0, 0));
    for &value in values.iter() {
        let idx = value as u32 as usize;
        comparison[offsets[idx]] = (f32::from_bits((value >> u32::BITS) as u32), idx);
        offsets[idx] += 1;
    }
    comparison.sort_unstable_by(|(left, _), (right, _)| left.total_cmp(right));
    for (value, &(threshold, idx)) in values.iter_mut().zip(comparison.iter()) {
        *value = ((threshold.to_bits() as u64) << u32::BITS) | idx as u64;
    }
}

/// Select the native ex-code rescale factor for normalized magnitudes.
#[doc(hidden)]
pub fn best_ex_rescale_factor(abs_normalized: &[f32], ex_bits: u8) -> f32 {
    let mut scratch = ExQuantizationScratch {
        abs_normalized: abs_normalized.to_vec(),
        ..Default::default()
    };
    best_ex_rescale_factor_with_scratch(&mut scratch, ex_bits)
}

fn best_ex_rescale_factor_with_scratch(scratch: &mut ExQuantizationScratch, ex_bits: u8) -> f32 {
    let ExQuantizationScratch {
        abs_normalized,
        current_codes,
        thresholds,
        radix,
        comparison,
        offsets,
    } = scratch;
    let max_value = abs_normalized
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(0.0f32, f32::max);
    if max_value <= 0.0 {
        return 0.0;
    }

    let max_code = (1usize << ex_bits) - 1;
    let t_end = ((max_code + 10) as f32) / max_value;
    let t_start = t_end * EX_TIGHT_START[ex_bits as usize];

    current_codes.clear();
    let mut squared_denominator = abs_normalized.len() as f32 * 0.25;
    let mut numerator = 0.0f32;
    thresholds.clear();

    for (idx, &value) in abs_normalized.iter().enumerate() {
        if value <= 0.0 || !value.is_finite() {
            current_codes.push(0usize);
            continue;
        }

        let current = ((t_start * value) + EX_QUANTIZATION_EPSILON)
            .floor()
            .clamp(0.0, max_code as f32) as usize;
        current_codes.push(current);
        squared_denominator += (current * current + current) as f32;
        numerator += (current as f32 + 0.5) * value;

        let mut next = current + 1;
        while next <= max_code {
            let threshold = next as f32 / value;
            if threshold >= t_end {
                // Thresholds increase with next, so no later event can enter
                // the search interval. Keep the division unchanged at its edge.
                break;
            }
            debug_assert!(u32::try_from(idx).is_ok());
            thresholds.push(((threshold.to_bits() as u64) << u32::BITS) | idx as u64);
            next += 1;
        }
    }

    sort_ex_thresholds(thresholds, radix, comparison, offsets, abs_normalized.len());

    let mut best_inner_product = numerator / squared_denominator.sqrt();
    let mut best_t = t_start;
    for &packed_threshold in thresholds.iter() {
        let threshold = f32::from_bits((packed_threshold >> u32::BITS) as u32);
        let idx = packed_threshold as u32 as usize;
        current_codes[idx] += 1;
        let updated = current_codes[idx];
        squared_denominator += (2 * updated) as f32;
        numerator += abs_normalized[idx];

        let current_inner_product = numerator / squared_denominator.sqrt();
        if current_inner_product > best_inner_product {
            best_inner_product = current_inner_product;
            best_t = threshold;
        }
    }

    best_t
}

/// `|v_d| / ||v||` for every dimension, or `None` for a zero / non-finite
/// vector (which encodes as all-zero ex codes).
#[doc(hidden)]
pub fn ex_abs_normalized(rotated: &[f32]) -> Option<Vec<f32>> {
    let norm_squared = rotated.iter().map(|value| value * value).sum::<f32>();
    if norm_squared <= f32::EPSILON || !norm_squared.is_finite() {
        return None;
    }
    let norm = norm_squared.sqrt();
    Some(rotated.iter().map(|value| value.abs() / norm).collect())
}

fn quantize_ex_code<F>(
    rotated: &[f32],
    ex_bits: u8,
    ex_code_dst: &mut [u8],
    ex_code_values_dst: &mut [u8],
    scratch: &mut ExQuantizationScratch,
    mut visit: F,
) -> f32
where
    F: FnMut(usize, f32, u8, u8),
{
    debug_assert_eq!(rotated.len(), ex_code_values_dst.len());
    let norm_squared = rotated.iter().map(|value| value * value).sum::<f32>();
    if norm_squared <= f32::EPSILON || !norm_squared.is_finite() {
        ex_code_dst.fill(0);
        ex_code_values_dst.fill(0);
        for (idx, &value) in rotated.iter().enumerate() {
            visit(idx, value, u8::from(value.is_sign_positive()), 0);
        }
        return 0.0;
    }

    let norm = norm_squared.sqrt();
    scratch.abs_normalized.clear();
    scratch
        .abs_normalized
        .extend(rotated.iter().map(|value| value.abs() / norm));
    let t = best_ex_rescale_factor_with_scratch(scratch, ex_bits);
    quantize_ex_code_with_scale_and_visit(
        rotated,
        &scratch.abs_normalized,
        ex_bits,
        t,
        ex_code_dst,
        ex_code_values_dst,
        visit,
    )
}

/// Fast, allocation-free 2-stage SIMD-friendly grid search for the RaBitQ ex-code
/// rescale factor `t` over `[t_start, t_end]`.
///
/// Evaluates `J(t) = (sum_i q_i(t) * a_i)^2 / (sum_i q_i(t)^2)` at 16 coarse grid
/// points followed by 8 refined points around the winning bracket (4 scales per pass
/// over `abs_normalized` for full L1 cache reuse and AVX2/AVX-512 vectorization).
/// Achieves >99.95% of the exact event-sweep objective in <1 us with zero sorting or
/// event-buffer memory, while producing 100% standard unbiased RaBitQ codes & factors.
#[inline]
fn eval_rescale_quad(abs_normalized: &[f32], ts: [f32; 4], max_code: f32) -> [f32; 4] {
    let [t0, t1, t2, t3] = ts;
    let mut num0 = 0.0f32;
    let mut den0 = 0.0f32;
    let mut num1 = 0.0f32;
    let mut den1 = 0.0f32;
    let mut num2 = 0.0f32;
    let mut den2 = 0.0f32;
    let mut num3 = 0.0f32;
    let mut den3 = 0.0f32;

    for &a in abs_normalized {
        let q0 = (t0 * a + EX_QUANTIZATION_EPSILON)
            .floor()
            .clamp(0.0, max_code)
            + 0.5;
        num0 += q0 * a;
        den0 += q0 * q0;

        let q1 = (t1 * a + EX_QUANTIZATION_EPSILON)
            .floor()
            .clamp(0.0, max_code)
            + 0.5;
        num1 += q1 * a;
        den1 += q1 * q1;

        let q2 = (t2 * a + EX_QUANTIZATION_EPSILON)
            .floor()
            .clamp(0.0, max_code)
            + 0.5;
        num2 += q2 * a;
        den2 += q2 * q2;

        let q3 = (t3 * a + EX_QUANTIZATION_EPSILON)
            .floor()
            .clamp(0.0, max_code)
            + 0.5;
        num3 += q3 * a;
        den3 += q3 * q3;
    }

    [
        if den0 > 0.0 {
            (num0 * num0) / den0
        } else {
            0.0
        },
        if den1 > 0.0 {
            (num1 * num1) / den1
        } else {
            0.0
        },
        if den2 > 0.0 {
            (num2 * num2) / den2
        } else {
            0.0
        },
        if den3 > 0.0 {
            (num3 * num3) / den3
        } else {
            0.0
        },
    ]
}

fn best_ex_rescale_factor_fast(abs_normalized: &[f32], ex_bits: u8) -> f32 {
    let max_value = abs_normalized
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(0.0f32, f32::max);
    if max_value <= 0.0 {
        return 0.0;
    }

    let max_code = ((1usize << ex_bits) - 1) as f32;
    let t_end = (max_code + 10.0) / max_value;
    let t_start = t_end * EX_TIGHT_START[ex_bits as usize];
    let span = t_end - t_start;
    if span <= 0.0 {
        return t_start;
    }

    // Coarse pass: 16 evenly spaced points across [t_start, t_end] (4 passes of 4 scales).
    const COARSE_STEPS: usize = 16;
    let coarse_step = span / (COARSE_STEPS - 1) as f32;
    let mut best_score = -1.0f32;
    let mut best_t = t_start;

    for g in (0..COARSE_STEPS).step_by(4) {
        let ts = [
            t_start + (g as f32) * coarse_step,
            t_start + ((g + 1) as f32) * coarse_step,
            t_start + ((g + 2) as f32) * coarse_step,
            t_start + ((g + 3) as f32) * coarse_step,
        ];
        let scores = eval_rescale_quad(abs_normalized, ts, max_code);
        for k in 0..4 {
            if scores[k] > best_score {
                best_score = scores[k];
                best_t = ts[k];
            }
        }
    }

    // Fine pass: 8 points inside [best_t - coarse_step, best_t + coarse_step] clamped to [t_start, t_end].
    let lo = (best_t - coarse_step).max(t_start);
    let hi = (best_t + coarse_step).min(t_end);
    let fine_step = (hi - lo) / 9.0;
    if fine_step > 0.0 {
        for g in [1usize, 5usize] {
            let ts = [
                lo + (g as f32) * fine_step,
                lo + ((g + 1) as f32) * fine_step,
                lo + ((g + 2) as f32) * fine_step,
                lo + ((g + 3) as f32) * fine_step,
            ];
            let scores = eval_rescale_quad(abs_normalized, ts, max_code);
            for k in 0..4 {
                if scores[k] > best_score {
                    best_score = scores[k];
                    best_t = ts[k];
                }
            }
        }
    }

    best_t
}

fn quantize_ex_code_fast<F>(
    rotated: &[f32],
    ex_bits: u8,
    ex_code_dst: &mut [u8],
    abs_normalized: &mut Vec<f32>,
    ex_code_values_dst: &mut [u8],
    mut visit: F,
) -> f32
where
    F: FnMut(usize, f32, u8, u8),
{
    debug_assert_eq!(rotated.len(), ex_code_values_dst.len());
    let norm_squared = rotated.iter().map(|value| value * value).sum::<f32>();
    if norm_squared <= f32::EPSILON || !norm_squared.is_finite() {
        ex_code_dst.fill(0);
        ex_code_values_dst.fill(0);
        for (idx, &value) in rotated.iter().enumerate() {
            visit(idx, value, u8::from(value.is_sign_positive()), 0);
        }
        return 0.0;
    }

    let inv_norm = 1.0f32 / norm_squared.sqrt();
    abs_normalized.clear();
    abs_normalized.extend(rotated.iter().map(|value| value.abs() * inv_norm));
    let t = best_ex_rescale_factor_fast(abs_normalized, ex_bits);
    quantize_ex_code_with_scale_and_visit(
        rotated,
        abs_normalized,
        ex_bits,
        t,
        ex_code_dst,
        ex_code_values_dst,
        visit,
    )
}

/// Quantize the ex codes of one rotated residual with an explicit rescale
/// factor `t` (normally the output of [`best_ex_rescale_factor`]). Writes the
/// blocked-layout codes into `ex_code_dst`, the per-dim code values into
/// `ex_code_values_dst`, and returns `sum_d rotated[d] * (full_code[d] + code_bias)`.
#[doc(hidden)]
pub fn quantize_ex_code_with_scale(
    rotated: &[f32],
    abs_normalized: &[f32],
    ex_bits: u8,
    t: f32,
    ex_code_dst: &mut [u8],
    ex_code_values_dst: &mut [u8],
) -> f32 {
    quantize_ex_code_with_scale_and_visit(
        rotated,
        abs_normalized,
        ex_bits,
        t,
        ex_code_dst,
        ex_code_values_dst,
        |_, _, _, _| {},
    )
}

#[inline]
fn quantize_ex_code_with_scale_and_visit<F>(
    rotated: &[f32],
    abs_normalized: &[f32],
    ex_bits: u8,
    t: f32,
    ex_code_dst: &mut [u8],
    ex_code_values_dst: &mut [u8],
    mut visit: F,
) -> f32
where
    F: FnMut(usize, f32, u8, u8),
{
    debug_assert_eq!(rotated.len(), ex_code_values_dst.len());
    debug_assert_eq!(rotated.len(), abs_normalized.len());
    let max_code = ((1u16 << ex_bits) - 1) as u8;
    let mask = max_code;
    let code_bias = -((1u32 << ex_bits) as f32 - 0.5);
    let mut residual_dot_code = 0.0f32;

    for (idx, ((&value, &abs_value), ex_code_value)) in rotated
        .iter()
        .zip(abs_normalized.iter())
        .zip(ex_code_values_dst.iter_mut())
        .enumerate()
    {
        let mut ex_code = ((t * abs_value) + EX_QUANTIZATION_EPSILON)
            .floor()
            .clamp(0.0, max_code as f32) as u8;
        if value.is_sign_negative() {
            ex_code = (!ex_code) & mask;
        }
        let sign_code = u8::from(value.is_sign_positive());
        let full_code = ((sign_code as u32) << ex_bits) + ex_code as u32;
        residual_dot_code += value * (full_code as f32 + code_bias);
        *ex_code_value = ex_code;
        visit(idx, value, sign_code, ex_code);
    }

    crate::vector::bq::ex_dot::pack_blocked_row(ex_code_values_dst, ex_bits, ex_code_dst);
    residual_dot_code
}

impl RabitQuantizer {
    /// Quantize a single precomputed residual vector `v - c` into `code_dst` (binary sign bits)
    /// and `ex_code_dst` (blocked ex-codes, empty if `num_bits == 1`) using reusable scratch.
    ///
    /// Binary sign codes (`code_dst`) and 1-bit raw-query factors (`add`, `scale`, `error`)
    /// match [`RQTransformer`]. For `num_bits > 1`, extra-bit codes (`ex_code_dst`) and
    /// (`ex_add`, `ex_scale`) use the fast coarse-then-fine grid rescale search rather than
    /// the exact event sweep in [`RQTransformer`], trading exact bit-identity of ex-codes for
    /// single-row throughput while achieving `>= 99.5%` of the optimal quantization objective
    /// and accurate raw-query distance estimates.
    ///
    /// Supports `DistanceType::L2` (used for both L2 and normalized Cosine) and `DistanceType::Dot`
    /// with `RQRotationType::Fast`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_residual_row_into(
        &self,
        residual: &[f32],
        res_norm_square: f32,
        rotated_centroid: &[f32],
        distance_type: lance_linalg::distance::DistanceType,
        code_dst: &mut [u8],
        ex_code_dst: &mut [u8],
        scratch: &mut RabitRowQuantizerScratch,
    ) -> Result<RabitQuantizedRowFactors> {
        let dim = self.code_dim();
        debug_assert_eq!(residual.len(), dim);
        debug_assert_eq!(rotated_centroid.len(), dim);
        debug_assert_eq!(code_dst.len(), rabit_binary_code_bytes(dim));
        if self.rotation_type() != RQRotationType::Fast {
            return Err(Error::invalid_input(
                "quantize_residual_row_into requires RQRotationType::Fast",
            ));
        }
        let ex_bits = rabit_ex_bits(self.num_bits())?;
        let signs = self.fast_rotation_signs();
        if scratch.rotated.len() != dim {
            scratch.rotated.resize(dim, 0.0);
        }
        if ex_bits != 0 {
            if scratch.ex_values.len() != dim {
                scratch.ex_values.resize(dim, 0);
            }
            if scratch.abs_normalized.capacity() < dim {
                scratch
                    .abs_normalized
                    .reserve(dim - scratch.abs_normalized.len());
            }
        }
        apply_fast_rotation(residual, &mut scratch.rotated, signs);

        let mut add = 0.0f32;
        let mut scale = 0.0f32;
        let mut error = 0.0f32;
        let mut ex_add = 0.0f32;
        let mut ex_scale = 0.0f32;
        let extra = if ex_bits == 0 {
            None
        } else {
            Some((&mut ex_add, &mut ex_scale))
        };
        let mut row_factors = RabitRowFactors {
            distance_type,
            norm_square: res_norm_square,
            centroid: rotated_centroid,
            ex_bits,
            ex_code_bias: -((1u32 << ex_bits) as f32 - 0.5),
            binary_res_dot: 0.0,
            binary_cent_dot: 0.0,
            ex_cent_dot: 0.0,
            residual_centroid_dot: 0.0,
            add: &mut add,
            scale: &mut scale,
            error: &mut error,
            extra,
        };
        code_dst.fill(0);
        let mut visit = |idx: usize, value, sign: u8, extra_code| {
            code_dst[idx / 8] |= sign << (idx % 8);
            row_factors.observe(idx, value, sign, extra_code);
        };
        let ex_dot = if ex_bits != 0 {
            quantize_ex_code_fast(
                &scratch.rotated,
                ex_bits,
                ex_code_dst,
                &mut scratch.abs_normalized,
                &mut scratch.ex_values,
                visit,
            )
        } else {
            for (idx, &value) in scratch.rotated.iter().enumerate() {
                visit(idx, value, u8::from(value.is_sign_positive()), 0);
            }
            0.0
        };
        row_factors.finish(ex_dot);
        Ok(RabitQuantizedRowFactors {
            add,
            scale,
            error,
            ex_add,
            ex_scale,
        })
    }

    /// Encode each rotated row and consume its codes before reusing scratch.
    pub(crate) fn quantize_with_factors<'c, 'o, I, F>(
        &self,
        vectors: &FixedSizeListArray,
        destinations: I,
        factors: F,
    ) -> Result<RabitQuantizedBatch>
    where
        I: IndexedParallelIterator,
        F: Fn(usize, I::Item) -> RabitRowFactors<'c, 'o> + Sync,
    {
        match vectors.value_type() {
            DataType::Float16 => {
                self.transform_with_factors::<Float16Type, I, F>(vectors, destinations, factors)
            }
            DataType::Float32 => {
                self.transform_with_factors::<Float32Type, I, F>(vectors, destinations, factors)
            }
            DataType::Float64 => {
                self.transform_with_factors::<Float64Type, I, F>(vectors, destinations, factors)
            }
            value_type => Err(Error::invalid_input(format!(
                "Unsupported data type: {value_type:?}"
            ))),
        }
    }

    fn transform_with_factors<'c, 'o, T, I, F>(
        &self,
        vectors: &FixedSizeListArray,
        destinations: I,
        factors: F,
    ) -> Result<RabitQuantizedBatch>
    where
        T: ArrowFloatType,
        T::Native: AsPrimitive<f32> + Sync,
        I: IndexedParallelIterator,
        F: Fn(usize, I::Item) -> RabitRowFactors<'c, 'o> + Sync,
    {
        debug_assert_eq!(destinations.len(), vectors.len());
        let values = vectors
            .values()
            .as_any()
            .downcast_ref::<T::ArrayType>()
            .ok_or_else(|| Error::invalid_input("RQ vector value type mismatch"))?;
        let values = values.as_slice();
        let dim = self.code_dim();
        let ex_bits = rabit_ex_bits(self.num_bits())?;
        let code_bytes = rabit_binary_code_bytes(dim);
        let ex_code_bytes = if ex_bits == 0 {
            0
        } else {
            crate::vector::bq::ex_dot::blocked_ex_code_bytes(dim, ex_bits)
        };
        // A one-byte stride keeps the same row traversal for one-bit quantizers.
        let ex_stride = ex_code_bytes.max(1);
        let mut codes = vec![0; vectors.len() * code_bytes];
        let mut ex_codes = vec![0; vectors.len() * ex_stride];
        let matrix_rotated = match self.rotation_type() {
            RQRotationType::Matrix => {
                let input = ndarray::ArrayView2::from_shape((vectors.len(), self.dim()), values)
                    .map_err(|error| Error::invalid_input(error.to_string()))?;
                Some(self.rotate_vectors::<T>(input.t()))
            }
            RQRotationType::Fast => None,
        };
        let signs =
            (self.rotation_type() == RQRotationType::Fast).then(|| self.fast_rotation_signs());

        codes
            .par_chunks_mut(code_bytes)
            .zip(ex_codes.par_chunks_mut(ex_stride))
            .zip(destinations)
            .zip(values.par_chunks_exact(self.dim()))
            .enumerate()
            .with_min_len(quantization_min_len(vectors.len()))
            .for_each_init(
                || {
                    (
                        vec![0.0f32; dim],
                        vec![0u8; if ex_bits == 0 { 0 } else { dim }],
                        ExQuantizationScratch::new(dim, ex_bits),
                    )
                },
                |(rotated, ex_values, scratch),
                 (row, (((code_dst, ex_dst), factor_dst), input))| {
                    if let Some(matrix_rotated) = &matrix_rotated {
                        for (dst, &value) in rotated.iter_mut().zip(matrix_rotated.column(row)) {
                            *dst = value;
                        }
                    } else if let Some(signs) = signs {
                        apply_fast_rotation(input, rotated, signs);
                    }
                    let mut row_factors = factors(row, factor_dst);
                    code_dst.fill(0);
                    let mut visit = |idx: usize, value, sign: u8, extra| {
                        code_dst[idx / 8] |= sign << (idx % 8);
                        row_factors.observe(idx, value, sign, extra);
                    };
                    let ex_dot = if ex_bits != 0 {
                        quantize_ex_code(rotated, ex_bits, ex_dst, ex_values, scratch, visit)
                    } else {
                        for (idx, &value) in rotated.iter().enumerate() {
                            visit(idx, value, u8::from(value.is_sign_positive()), 0);
                        }
                        0.0
                    };
                    row_factors.finish(ex_dot);
                },
            );

        Ok(RabitQuantizedBatch {
            binary_codes: Arc::new(FixedSizeListArray::try_new_from_values(
                UInt8Array::from(codes),
                code_bytes as i32,
            )?),
            ex_codes: if ex_bits != 0 {
                Some(Arc::new(FixedSizeListArray::try_new_from_values(
                    UInt8Array::from(ex_codes),
                    ex_code_bytes as i32,
                )?))
            } else {
                None
            },
            #[cfg(test)]
            rotated_residuals: None,
            #[cfg(test)]
            ex_code_values: None,
            #[cfg(test)]
            ex_res_dot_dists: None,
        })
    }

    pub fn new<T: ArrowFloatType>(num_bits: u8, dim: i32) -> Self {
        Self::new_with_rotation::<T>(num_bits, dim, RQRotationType::default())
    }

    pub fn new_with_rotation<T: ArrowFloatType>(
        num_bits: u8,
        dim: i32,
        rotation_type: RQRotationType,
    ) -> Self {
        debug_assert!(dim >= 0, "RabitQ dimension should be non-negative");
        let code_dim = dim as usize;
        let metadata = match rotation_type {
            RQRotationType::Matrix => {
                // we don't need to calculate the inverse of P, just take generated Q as P^{-1}
                let rotate_mat = random_orthogonal::<T>(code_dim);
                let (rotate_mat, _) = rotate_mat.into_raw_vec_and_offset();
                let rotate_mat = match T::FLOAT_TYPE {
                    FloatType::Float16 | FloatType::Float32 | FloatType::Float64 => {
                        let rotate_mat = <T::ArrayType as FloatArray<T>>::from_values(rotate_mat);
                        FixedSizeListArray::try_new_from_values(rotate_mat, code_dim as i32)
                            .unwrap()
                    }
                    _ => unimplemented!("RabitQ does not support data type: {:?}", T::FLOAT_TYPE),
                };
                RabitQuantizationMetadata {
                    rotate_mat: Some(rotate_mat),
                    rotate_mat_position: None,
                    fast_rotation_signs: None,
                    rotation_type,
                    code_dim: code_dim as u32,
                    num_bits,
                    packed: false,
                    query_estimator: RabitQueryEstimator::RawQuery,
                }
            }
            RQRotationType::Fast => RabitQuantizationMetadata {
                rotate_mat: None,
                rotate_mat_position: None,
                fast_rotation_signs: Some(random_fast_rotation_signs(code_dim)),
                rotation_type,
                code_dim: code_dim as u32,
                num_bits,
                packed: false,
                query_estimator: RabitQueryEstimator::RawQuery,
            },
        };
        Self { metadata }
    }

    pub fn num_bits(&self) -> u8 {
        self.metadata.num_bits
    }

    pub fn rotation_type(&self) -> RQRotationType {
        self.metadata.rotation_type
    }

    pub fn metadata_ref(&self) -> &RabitQuantizationMetadata {
        &self.metadata
    }

    fn from_supplied_rotation(params: &RQBuildParams, dim: usize) -> Result<Option<Self>> {
        let Some(metadata) = params.rotation.as_ref() else {
            return Ok(None);
        };

        if metadata.num_bits != params.num_bits {
            return Err(Error::invalid_input(format!(
                "rabitq_model num_bits={} does not match requested num_bits={}",
                metadata.num_bits, params.num_bits
            )));
        }

        if metadata.rotation_type != params.rotation_type {
            return Err(Error::invalid_input(format!(
                "rabitq_model rotation_type={:?} does not match requested rotation_type={:?}",
                metadata.rotation_type, params.rotation_type
            )));
        }

        let rotated_dim = metadata.rotated_dim();
        if rotated_dim != dim {
            return Err(Error::invalid_input(format!(
                "rabitq_model dimension={} does not match vector dimension={}",
                rotated_dim, dim
            )));
        }

        metadata.validate_for_build()?;

        Ok(Some(Self {
            metadata: metadata.clone(),
        }))
    }

    #[inline]
    fn fast_rotation_signs(&self) -> &[u8] {
        self.metadata
            .fast_rotation_signs
            .as_ref()
            .expect("RabitQ fast rotation signs missing")
            .as_slice()
    }

    #[inline]
    fn rotate_mat_flat<T: ArrowFloatType>(&self) -> &[T::Native] {
        let rotate_mat = self.metadata.rotate_mat.as_ref().unwrap();
        rotate_mat
            .values()
            .as_any()
            .downcast_ref::<T::ArrayType>()
            .unwrap()
            .as_slice()
    }

    #[inline]
    fn rotate_mat<T: ArrowFloatType>(&'_ self) -> ndarray::ArrayView2<'_, T::Native> {
        let code_dim = self.code_dim();
        ndarray::ArrayView2::from_shape((code_dim, code_dim), self.rotate_mat_flat::<T>()).unwrap()
    }

    fn rotate_vectors<T: ArrowFloatType>(
        &self,
        vectors: ndarray::ArrayView2<'_, T::Native>,
    ) -> ndarray::Array2<f32>
    where
        T::Native: AsPrimitive<f32>,
    {
        let dim = vectors.nrows();
        let code_dim = self.code_dim();
        match self.rotation_type() {
            RQRotationType::Matrix => {
                let rotate_mat = self.rotate_mat::<T>();
                let rotate_mat = rotate_mat.slice(s![.., 0..dim]);
                rotate_mat.dot(&vectors).mapv(|v| v.as_())
            }
            RQRotationType::Fast => {
                let signs = self.fast_rotation_signs();
                let ncols = vectors.ncols();
                let mut rotated_data = vec![0.0f32; code_dim * ncols];
                rotated_data
                    .par_chunks_mut(code_dim)
                    .enumerate()
                    .for_each_init(
                        || vec![0.0f32; code_dim],
                        |scratch, (col_idx, dst)| {
                            let column = vectors.column(col_idx);
                            let input = column
                                .as_slice()
                                .expect("RabitQ input vectors should be contiguous");
                            apply_fast_rotation(input, scratch, signs);
                            dst.copy_from_slice(scratch);
                        },
                    );

                ndarray::Array2::from_shape_vec((code_dim, ncols).f(), rotated_data).unwrap()
            }
        }
    }

    /// Validate that `centroids` and this quantizer's rotation payload satisfy
    /// every precondition required to rotate any centroid row without error or panic.
    pub fn validate_centroid_rotation(&self, centroids: &FixedSizeListArray) -> Result<()> {
        let dim = self.dim();
        let value_len = centroids.value_length();
        if value_len < 0 || value_len as usize != dim {
            return Err(Error::invalid_input(format!(
                "Vector dimension mismatch: {} != {}",
                value_len, dim
            )));
        }

        let value_type = centroids.value_type();
        let values_len = match value_type {
            DataType::Float16 => centroids
                .values()
                .as_any()
                .downcast_ref::<arrow_array::Float16Array>()
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Vector values have unexpected data type: {}",
                        value_type
                    ))
                })?
                .len(),
            DataType::Float32 => centroids
                .values()
                .as_any()
                .downcast_ref::<arrow_array::Float32Array>()
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Vector values have unexpected data type: {}",
                        value_type
                    ))
                })?
                .len(),
            DataType::Float64 => centroids
                .values()
                .as_any()
                .downcast_ref::<arrow_array::Float64Array>()
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Vector values have unexpected data type: {}",
                        value_type
                    ))
                })?
                .len(),
            other => {
                return Err(Error::invalid_input(format!(
                    "Unsupported data type: {:?}",
                    other
                )));
            }
        };

        let required_values = centroids
            .offset()
            .checked_add(centroids.len())
            .and_then(|end| end.checked_mul(dim))
            .ok_or_else(|| Error::invalid_input("Centroid array dimensions overflow usize"))?;
        if required_values > values_len {
            return Err(Error::invalid_input(format!(
                "Centroid values buffer too short: need {}, got {}",
                required_values, values_len
            )));
        }

        let code_dim = self.code_dim();
        match self.rotation_type() {
            RQRotationType::Fast => {
                let signs = self.metadata.fast_rotation_signs.as_ref().ok_or_else(|| {
                    Error::invalid_input("RabitQ fast rotation is missing fast_rotation_signs")
                })?;
                let expected_len = fast_rotation_signs_len(code_dim);
                if signs.len() != expected_len {
                    return Err(Error::invalid_input(format!(
                        "RabitQ fast_rotation_signs length={} does not match expected length={} for dimension={}",
                        signs.len(),
                        expected_len,
                        code_dim
                    )));
                }
            }
            RQRotationType::Matrix => {
                let rotate_mat = self.metadata.rotate_mat.as_ref().ok_or_else(|| {
                    Error::invalid_input("RabitQ matrix rotation is missing rotate_mat")
                })?;
                if rotate_mat.len() != code_dim || rotate_mat.value_length() != code_dim as i32 {
                    return Err(Error::invalid_input(format!(
                        "RabitQ matrix rotation shape=({}, {}) does not match code_dim={}",
                        rotate_mat.len(),
                        rotate_mat.value_length(),
                        code_dim
                    )));
                }
                if rotate_mat.value_type() != value_type {
                    return Err(Error::invalid_input(format!(
                        "RabitQ matrix rotation value type {} does not match centroid value type {}",
                        rotate_mat.value_type(),
                        value_type
                    )));
                }
                let expected_elems = code_dim.checked_mul(code_dim).ok_or_else(|| {
                    Error::invalid_input("RabitQ matrix rotation dimensions overflow usize")
                })?;
                let mat_values_len = match value_type {
                    DataType::Float16 => rotate_mat
                        .values()
                        .as_any()
                        .downcast_ref::<arrow_array::Float16Array>()
                        .ok_or_else(|| {
                            Error::invalid_input("RabitQ rotate_mat values downcast failed")
                        })?
                        .len(),
                    DataType::Float32 => rotate_mat
                        .values()
                        .as_any()
                        .downcast_ref::<arrow_array::Float32Array>()
                        .ok_or_else(|| {
                            Error::invalid_input("RabitQ rotate_mat values downcast failed")
                        })?
                        .len(),
                    DataType::Float64 => rotate_mat
                        .values()
                        .as_any()
                        .downcast_ref::<arrow_array::Float64Array>()
                        .ok_or_else(|| {
                            Error::invalid_input("RabitQ rotate_mat values downcast failed")
                        })?
                        .len(),
                    _ => unreachable!("value_type validated above"),
                };
                if rotate_mat.offset() != 0 || mat_values_len != expected_elems {
                    return Err(Error::invalid_input(format!(
                        "RabitQ matrix rotation buffer length={} (offset={}) does not match expected {}",
                        mat_values_len,
                        rotate_mat.offset(),
                        expected_elems
                    )));
                }
            }
        }
        Ok(())
    }

    /// Rotate a single centroid row from a `FixedSizeListArray` that has already
    /// passed [`Self::validate_centroid_rotation`].
    ///
    /// # Panics
    /// Panics if `row_idx >= centroids.len()` or if `validate_centroid_rotation`
    /// was not satisfied for `centroids`.
    pub fn rotate_single_fsl_to_f32_validated(
        &self,
        centroids: &FixedSizeListArray,
        row_idx: usize,
    ) -> Box<[f32]> {
        debug_assert!(row_idx < centroids.len());
        match centroids.value_type() {
            DataType::Float16 => {
                self.rotate_single_fsl_to_f32_typed::<Float16Type>(centroids, row_idx)
            }
            DataType::Float32 => {
                self.rotate_single_fsl_to_f32_typed::<Float32Type>(centroids, row_idx)
            }
            DataType::Float64 => {
                self.rotate_single_fsl_to_f32_typed::<Float64Type>(centroids, row_idx)
            }
            dt => unreachable!("validated centroid value type must be float, got {:?}", dt),
        }
    }

    fn rotate_single_fsl_to_f32_typed<T: ArrowFloatType>(
        &self,
        centroids: &FixedSizeListArray,
        row_idx: usize,
    ) -> Box<[f32]>
    where
        T::Native: AsPrimitive<f32>,
    {
        let dim = self.dim();
        let code_dim = self.code_dim();
        let values = centroids
            .values()
            .as_any()
            .downcast_ref::<T::ArrayType>()
            .expect("validated centroid values type")
            .as_slice();
        let start = (centroids.offset() + row_idx) * dim;
        let row = &values[start..start + dim];
        match self.rotation_type() {
            RQRotationType::Fast => {
                let signs = self.fast_rotation_signs();
                let mut out = vec![0.0f32; code_dim];
                apply_fast_rotation(row, &mut out, signs);
                out.into_boxed_slice()
            }
            RQRotationType::Matrix => {
                let rotate_mat = self.rotate_mat::<T>();
                let rotate_mat = rotate_mat.slice(s![.., 0..dim]);
                let vec_col = ndarray::ArrayView2::from_shape((dim, 1), row)
                    .expect("validated centroid row shape");
                let rotated = rotate_mat.dot(&vec_col);
                rotated
                    .iter()
                    .map(|v| v.as_())
                    .collect::<Vec<f32>>()
                    .into_boxed_slice()
            }
        }
    }

    /// Canonical cross-ISA (`CanonicalF32x8NoFma`) centroid rotation isolated from
    /// native SIMD/FMA search caches.
    pub fn canonical_rotate_single_fsl_to_f32_validated(
        &self,
        centroids: &FixedSizeListArray,
        row_idx: usize,
    ) -> Box<[f32]> {
        debug_assert!(row_idx < centroids.len());
        match self.rotation_type() {
            RQRotationType::Fast => self.rotate_single_fsl_to_f32_validated(centroids, row_idx),
            RQRotationType::Matrix => {
                let dim = self.dim();
                let code_dim = self.code_dim();
                let mut row_f32 = Vec::with_capacity(dim);
                crate::vector::canonical::fsl_row_to_f32_buf(centroids, row_idx, &mut row_f32)
                    .expect("validated centroid float values");
                let rotate_mat = self
                    .metadata_ref()
                    .rotate_mat
                    .as_ref()
                    .expect("RabitQ dense rotation metadata not loaded");
                let mut mat_row = Vec::with_capacity(rotate_mat.value_length() as usize);
                let mut out = vec![0.0_f32; code_dim];
                for (r, dst) in out.iter_mut().enumerate() {
                    crate::vector::canonical::fsl_row_to_f32_buf(rotate_mat, r, &mut mat_row)
                        .expect("validated rotation matrix float values");
                    *dst = crate::vector::canonical::canonical_dot_f32_x8_no_fma(
                        &mat_row[..dim],
                        &row_f32[..dim],
                    );
                }
                out.into_boxed_slice()
            }
        }
    }

    pub fn rotate_fsl_to_f32(&self, vectors: &FixedSizeListArray) -> Result<Vec<f32>> {
        match vectors.value_type() {
            DataType::Float16 => self.rotate_fsl_to_f32_typed::<Float16Type>(vectors),
            DataType::Float32 => self.rotate_fsl_to_f32_typed::<Float32Type>(vectors),
            DataType::Float64 => self.rotate_fsl_to_f32_typed::<Float64Type>(vectors),
            value_type => Err(Error::invalid_input(format!(
                "Unsupported data type: {:?}",
                value_type
            ))),
        }
    }

    fn rotate_fsl_to_f32_typed<T: ArrowFloatType>(
        &self,
        vectors: &FixedSizeListArray,
    ) -> Result<Vec<f32>>
    where
        T::Native: AsPrimitive<f32> + Sync,
    {
        let dim = self.dim();
        if vectors.value_length() as usize != dim {
            return Err(Error::invalid_input(format!(
                "Vector dimension mismatch: {} != {}",
                vectors.value_length(),
                dim
            )));
        }
        let values = vectors
            .values()
            .as_any()
            .downcast_ref::<T::ArrayType>()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "Vector values have unexpected data type: {}",
                    vectors.value_type()
                ))
            })?
            .as_slice();
        let vec_mat = ndarray::ArrayView2::from_shape((vectors.len(), dim), values)
            .map_err(|e| Error::invalid_input(e.to_string()))?;
        let rotated = self.rotate_vectors::<T>(vec_mat.t());
        let code_dim = self.code_dim();
        let mut row_major = vec![0.0f32; vectors.len() * code_dim];
        for row_idx in 0..vectors.len() {
            for (dst, value) in row_major[row_idx * code_dim..(row_idx + 1) * code_dim]
                .iter_mut()
                .zip(rotated.column(row_idx).iter())
            {
                *dst = *value;
            }
        }
        Ok(row_major)
    }

    pub fn dim(&self) -> usize {
        self.metadata.vector_dim()
    }

    // compute the dot product of v_q * v_r
    pub fn codes_res_dot_dists<T: ArrowFloatType>(
        &self,
        residual_vectors: &FixedSizeListArray,
    ) -> Result<Vec<f32>>
    where
        T::Native: AsPrimitive<f32> + Sync,
    {
        let dim = self.dim();
        if residual_vectors.value_length() as usize != dim {
            return Err(Error::invalid_input(format!(
                "Vector dimension mismatch: {} != {}",
                residual_vectors.value_length(),
                dim
            )));
        }

        let sqrt_dim = (self.code_dim() as f32).sqrt();
        let values = residual_vectors
            .values()
            .as_any()
            .downcast_ref::<T::ArrayType>()
            .unwrap()
            .as_slice();

        match self.rotation_type() {
            RQRotationType::Matrix => {
                // convert the vector to a dxN matrix
                let vec_mat =
                    ndarray::ArrayView2::from_shape((residual_vectors.len(), dim), values)
                        .map_err(|e| Error::invalid_input(e.to_string()))?;
                let vec_mat = vec_mat.t();
                let rotated_vectors = self.rotate_vectors::<T>(vec_mat);
                let norm_dists = rotated_vectors.mapv(f32::abs).sum_axis(Axis(0)) / sqrt_dim;
                debug_assert_eq!(norm_dists.len(), residual_vectors.len());
                Ok(norm_dists.to_vec())
            }
            RQRotationType::Fast => {
                let code_dim = self.code_dim();
                let signs = self.fast_rotation_signs();
                let mut norm_dists = vec![0.0f32; residual_vectors.len()];
                norm_dists
                    .par_iter_mut()
                    .zip(values.par_chunks_exact(dim))
                    .for_each_init(
                        || vec![0.0f32; code_dim],
                        |scratch, (dst, input)| {
                            apply_fast_rotation(input, scratch, signs);
                            *dst = scratch.iter().map(|v| v.abs()).sum::<f32>() / sqrt_dim;
                        },
                    );
                Ok(norm_dists)
            }
        }
    }

    fn transform<T: ArrowFloatType>(
        &self,
        residual_vectors: &FixedSizeListArray,
    ) -> Result<ArrayRef>
    where
        T::Native: AsPrimitive<f32> + Sync,
    {
        // we don't need to normalize the residual vectors,
        // because the sign of P^{-1} * v_r is the same as P^{-1} * v_r / ||v_r||
        let n = residual_vectors.len();
        let dim = self.dim();
        if residual_vectors.value_length() as usize != dim {
            return Err(Error::invalid_input(format!(
                "Vector dimension mismatch: {} != {}",
                residual_vectors.value_length(),
                dim
            )));
        }
        debug_assert_eq!(residual_vectors.values().len(), n * dim);
        let values = residual_vectors
            .values()
            .as_any()
            .downcast_ref::<T::ArrayType>()
            .unwrap()
            .as_slice();
        let code_dim = self.code_dim();
        let code_bytes = rabit_binary_code_bytes(code_dim);

        match self.rotation_type() {
            RQRotationType::Matrix => {
                let vectors = ndarray::ArrayView2::from_shape((n, dim), values)
                    .map_err(|e| Error::invalid_input(e.to_string()))?;
                let vectors = vectors.t();
                let rotated_vectors = self.rotate_vectors::<T>(vectors);

                let quantized_vectors = rotated_vectors.t().mapv(|v| v.is_sign_positive());
                let bv: BitVec<u8, Lsb0> = BitVec::from_iter(quantized_vectors);

                let codes = UInt8Array::from(bv.into_vec());
                debug_assert_eq!(codes.len(), n * code_bytes);
                Ok(Arc::new(FixedSizeListArray::try_new_from_values(
                    codes,
                    code_bytes as i32,
                )?))
            }
            RQRotationType::Fast => {
                let signs = self.fast_rotation_signs();
                let mut encoded_codes = vec![0u8; n * code_bytes];
                encoded_codes
                    .par_chunks_mut(code_bytes)
                    .zip(values.par_chunks_exact(dim))
                    .for_each_init(
                        || vec![0.0f32; code_dim],
                        |scratch, (code_dst, input)| {
                            apply_fast_rotation(input, scratch, signs);
                            pack_sign_bits(code_dst, scratch);
                        },
                    );
                let codes = UInt8Array::from(encoded_codes);
                debug_assert_eq!(codes.len(), n * code_bytes);
                Ok(Arc::new(FixedSizeListArray::try_new_from_values(
                    codes,
                    code_bytes as i32,
                )?))
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn quantize_split(
        &self,
        vectors: &FixedSizeListArray,
    ) -> Result<RabitQuantizedBatch> {
        match vectors.value_type() {
            DataType::Float16 => self.transform_split::<Float16Type>(vectors),
            DataType::Float32 => self.transform_split::<Float32Type>(vectors),
            DataType::Float64 => self.transform_split::<Float64Type>(vectors),
            value_type => Err(Error::invalid_input(format!(
                "Unsupported data type: {:?}",
                value_type
            ))),
        }
    }

    #[cfg(test)]
    fn transform_split<T: ArrowFloatType>(
        &self,
        residual_vectors: &FixedSizeListArray,
    ) -> Result<RabitQuantizedBatch>
    where
        T::Native: AsPrimitive<f32> + Sync,
    {
        let ex_bits = rabit_ex_bits(self.metadata.num_bits)?;
        let n = residual_vectors.len();
        let dim = self.dim();
        debug_assert_eq!(residual_vectors.values().len(), n * dim);
        let values = residual_vectors
            .values()
            .as_any()
            .downcast_ref::<T::ArrayType>()
            .unwrap()
            .as_slice();
        let code_dim = self.code_dim();
        let code_bytes = rabit_binary_code_bytes(code_dim);
        let ex_code_bytes = if ex_bits == 0 {
            0
        } else {
            crate::vector::bq::ex_dot::blocked_ex_code_bytes(code_dim, ex_bits)
        };

        let mut encoded_codes = vec![0u8; n * code_bytes];
        let mut encoded_ex_codes = (ex_bits != 0).then(|| vec![0u8; n * ex_code_bytes]);
        let mut ex_res_dot_dists = (ex_bits != 0).then(|| vec![0.0f32; n]);
        let mut rotated_residuals = vec![0.0f32; n * code_dim];
        let mut ex_code_values = (ex_bits != 0).then(|| vec![0u8; n * code_dim]);

        match self.rotation_type() {
            RQRotationType::Matrix => {
                let vectors = ndarray::ArrayView2::from_shape((n, dim), values)
                    .map_err(|e| Error::invalid_input(e.to_string()))?;
                let vectors = vectors.t();
                let rotated_vectors = self.rotate_vectors::<T>(vectors);

                encoded_codes
                    .chunks_mut(code_bytes)
                    .zip(rotated_residuals.chunks_mut(code_dim))
                    .enumerate()
                    .for_each(|(row_idx, (code_dst, rotated_dst))| {
                        for (dst, value) in rotated_dst
                            .iter_mut()
                            .zip(rotated_vectors.column(row_idx).iter())
                        {
                            *dst = *value;
                        }
                        pack_sign_bits(code_dst, rotated_dst);
                    });
            }
            RQRotationType::Fast => {
                let signs = self.fast_rotation_signs();
                encoded_codes
                    .par_chunks_mut(code_bytes)
                    .zip(rotated_residuals.par_chunks_mut(code_dim))
                    .zip(values.par_chunks_exact(dim))
                    .for_each(|((code_dst, rotated_dst), input)| {
                        apply_fast_rotation(input, rotated_dst, signs);
                        pack_sign_bits(code_dst, rotated_dst);
                    });
            }
        }

        if ex_bits != 0 {
            let encoded_ex_codes = encoded_ex_codes
                .as_mut()
                .expect("ex-code buffer should exist for multi-bit RQ");
            let ex_res_dot_dists = ex_res_dot_dists
                .as_mut()
                .expect("ex dot buffer should exist for multi-bit RQ");
            let ex_code_values = ex_code_values
                .as_mut()
                .expect("ex-code value buffer should exist for multi-bit RQ");
            encoded_ex_codes
                .par_chunks_mut(ex_code_bytes)
                .zip(ex_code_values.par_chunks_mut(code_dim))
                .zip(ex_res_dot_dists.par_iter_mut())
                .zip(rotated_residuals.par_chunks(code_dim))
                .with_min_len(quantization_min_len(n))
                .for_each_init(
                    || ExQuantizationScratch::new(code_dim, ex_bits),
                    |scratch, (((ex_dst, ex_values_dst), ex_dot_dst), rotated)| {
                        *ex_dot_dst = quantize_ex_code(
                            rotated,
                            ex_bits,
                            ex_dst,
                            ex_values_dst,
                            scratch,
                            |_, _, _, _| {},
                        );
                    },
                );
        }

        let binary_codes = UInt8Array::from(encoded_codes);
        let ex_codes = encoded_ex_codes.map(UInt8Array::from);
        Ok(RabitQuantizedBatch {
            binary_codes: Arc::new(FixedSizeListArray::try_new_from_values(
                binary_codes,
                code_bytes as i32,
            )?),
            ex_codes: ex_codes
                .map(|ex_codes| {
                    FixedSizeListArray::try_new_from_values(ex_codes, ex_code_bytes as i32)
                        .map(|array| Arc::new(array) as ArrayRef)
                })
                .transpose()?,
            #[cfg(test)]
            ex_res_dot_dists,
            #[cfg(test)]
            rotated_residuals: Some(rotated_residuals),
            #[cfg(test)]
            ex_code_values,
        })
    }
}

impl Quantization for RabitQuantizer {
    type BuildParams = RQBuildParams;
    type Metadata = RabitQuantizationMetadata;
    type Storage = RabitQuantizationStorage;

    fn build(
        data: &dyn Array,
        _: lance_linalg::distance::DistanceType,
        params: &Self::BuildParams,
    ) -> Result<Self> {
        validate_rq_num_bits(params.num_bits)?;

        let dim = data.as_fixed_size_list().value_length() as usize;
        if !dim.is_multiple_of(u8::BITS as usize) {
            return Err(Error::invalid_input(
                "vector dimension must be divisible by 8 for IVF_RQ",
            ));
        }
        if let Some(q) = Self::from_supplied_rotation(params, dim)? {
            return Ok(q);
        }

        let q = match data.as_fixed_size_list().value_type() {
            DataType::Float16 => Self::new_with_rotation::<Float16Type>(
                params.num_bits,
                data.as_fixed_size_list().value_length(),
                params.rotation_type,
            ),
            DataType::Float32 => Self::new_with_rotation::<Float32Type>(
                params.num_bits,
                data.as_fixed_size_list().value_length(),
                params.rotation_type,
            ),
            DataType::Float64 => Self::new_with_rotation::<Float64Type>(
                params.num_bits,
                data.as_fixed_size_list().value_length(),
                params.rotation_type,
            ),
            dt => {
                return Err(Error::invalid_input(format!(
                    "Unsupported data type: {:?}",
                    dt
                )));
            }
        };
        Ok(q)
    }

    fn retrain(&mut self, _data: &dyn Array) -> Result<()> {
        Ok(())
    }

    fn code_dim(&self) -> usize {
        if self.metadata.code_dim > 0 {
            self.metadata.code_dim as usize
        } else {
            self.metadata
                .rotate_mat
                .as_ref()
                .map(|rotate_mat| rotate_mat.len())
                .unwrap_or(0)
        }
    }

    fn column(&self) -> &'static str {
        RABIT_CODE_COLUMN
    }

    fn use_residual(_: lance_linalg::distance::DistanceType) -> bool {
        true
    }

    fn quantize(&self, vectors: &dyn Array) -> Result<arrow_array::ArrayRef> {
        let vectors = vectors.as_fixed_size_list();
        match vectors.value_type() {
            DataType::Float16 => self.transform::<Float16Type>(vectors),
            DataType::Float32 => self.transform::<Float32Type>(vectors),
            DataType::Float64 => self.transform::<Float64Type>(vectors),
            value_type => Err(Error::invalid_input(format!(
                "Unsupported data type: {:?}",
                value_type
            ))),
        }
    }

    fn metadata_key() -> &'static str {
        RABIT_METADATA_KEY
    }

    fn quantization_type() -> crate::vector::quantizer::QuantizationType {
        crate::vector::quantizer::QuantizationType::Rabit
    }

    fn metadata(
        &self,
        args: Option<crate::vector::quantizer::QuantizationMetadata>,
    ) -> Self::Metadata {
        let mut metadata = self.metadata.clone();
        metadata.packed = args.map(|args| args.transposed).unwrap_or_default();
        metadata
    }

    fn from_metadata(
        metadata: &Self::Metadata,
        _: lance_linalg::distance::DistanceType,
    ) -> Result<Quantizer> {
        validate_rq_num_bits(metadata.num_bits)?;
        let rotated_dim = metadata.rotated_dim();
        if metadata.is_legacy_expanded_multi_bit()
            && !rotated_dim.is_multiple_of(metadata.num_bits as usize)
        {
            return Err(Error::invalid_input(format!(
                "RabitQ legacy residual-query metadata rotated_dim={} is not divisible by num_bits={}",
                rotated_dim, metadata.num_bits
            )));
        }
        Ok(Quantizer::Rabit(Self {
            metadata: metadata.clone(),
        }))
    }

    fn field(&self) -> Field {
        rabit_binary_code_field(self.code_dim())
    }

    fn extra_fields(&self) -> Vec<Field> {
        let mut fields = vec![ADD_FACTORS_FIELD.clone(), SCALE_FACTORS_FIELD.clone()];
        if self.metadata.query_estimator == RabitQueryEstimator::RawQuery {
            fields.push(ERROR_FACTORS_FIELD.clone());
            if let Some(ex_code_field) =
                rabit_ex_code_field(self.code_dim(), self.metadata.num_bits)
                    .expect("RabitQ num_bits should be validated")
            {
                fields.push(ex_code_field);
                fields.push(EX_ADD_FACTORS_FIELD.clone());
                fields.push(EX_SCALE_FACTORS_FIELD.clone());
            }
        }
        fields
    }
}

impl TryFrom<Quantizer> for RabitQuantizer {
    type Error = Error;

    fn try_from(quantizer: Quantizer) -> Result<Self> {
        match quantizer {
            Quantizer::Rabit(quantizer) => Ok(quantizer),
            _ => Err(Error::invalid_input(
                "Cannot convert non-RabitQuantizer to RabitQuantizer",
            )),
        }
    }
}

impl From<RabitQuantizer> for Quantizer {
    fn from(quantizer: RabitQuantizer) -> Self {
        Self::Rabit(quantizer)
    }
}

fn random_normal_matrix(n: usize) -> ndarray::Array2<f64> {
    let mut rng = rand::rng();
    let normal = rand_distr::Normal::new(0.0, 1.0).expect("standard normal distribution");
    ndarray::Array2::from_shape_simple_fn((n, n), || normal.sample(&mut rng))
}

// implement the householder qr decomposition referenced from https://en.wikipedia.org/wiki/Householder_transformation#QR_decomposition
fn householder_qr(a: ndarray::Array2<f64>) -> (ndarray::Array2<f64>, ndarray::Array2<f64>) {
    let (m, n) = a.dim();
    let mut q = ndarray::Array2::eye(m);
    let mut r = a;

    for k in 0..n.min(m - 1) {
        let mut x = r.slice(s![k.., k]).to_owned();
        let x_norm = x.dot(&x).sqrt();

        if x_norm < f64::EPSILON {
            continue;
        }

        // Create Householder vector
        let sign = if x[0] >= 0.0 { 1.0 } else { -1.0 };
        x[0] += sign * x_norm;
        let u = &x / x.dot(&x).sqrt();

        // Apply Householder transformation to R
        // Compute outer product manually
        let mut u_outer = ndarray::Array2::zeros((m - k, m - k));
        for i in 0..(m - k) {
            for j in 0..(m - k) {
                u_outer[[i, j]] = u[i] * u[j];
            }
        }
        let h = ndarray::Array2::eye(m - k) - 2.0 * u_outer;

        // Apply transformation to R
        let r_block = r.slice(s![k.., k..]).to_owned();
        let h_r = h.dot(&r_block);
        r.slice_mut(s![k.., k..]).assign(&h_r);

        // Apply transformation to Q
        let q_block = q.slice(s![.., k..]).to_owned();
        let q_h = q_block.dot(&h);
        q.slice_mut(s![.., k..]).assign(&q_h);
    }

    (q, r)
}

fn random_orthogonal<T: ArrowFloatType>(n: usize) -> ndarray::Array2<T::Native>
where
    T::Native: FromPrimitive,
{
    let a = random_normal_matrix(n);
    let (q, _) = householder_qr(a);

    // cast f64 matrix to T::Native matrix
    q.mapv(|v| T::Native::from_f64(v).unwrap())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use approx::assert_relative_eq;
    use arrow::datatypes::Float32Type;
    use arrow_array::{FixedSizeListArray, Float32Array};
    use lance_linalg::distance::DistanceType;
    use rstest::rstest;

    use crate::vector::bq::storage::RABIT_BLOCKED_EX_CODE_COLUMN;

    #[rstest::rstest]
    #[case::one(1)]
    #[case::three(3)]
    #[case::five(5)]
    #[case::seven(7)]
    fn test_explicit_ex_scale_matches_native(#[case] ex_bits: u8) {
        let rotated: Vec<f32> = (0..128).map(|i| ((i as f32 + 0.5) * 0.17).sin()).collect();
        let abs_normalized = ex_abs_normalized(&rotated).unwrap();
        let mut native_codes = vec![0; rotated.len() * ex_bits as usize / 8];
        let mut native_values = vec![0; rotated.len()];
        let native_dot = quantize_ex_code(
            &rotated,
            ex_bits,
            &mut native_codes,
            &mut native_values,
            &mut ExQuantizationScratch::new(rotated.len(), ex_bits),
            |_, _, _, _| {},
        );
        let mut explicit_codes = vec![0; native_codes.len()];
        let mut explicit_values = vec![0; native_values.len()];
        let explicit_dot = quantize_ex_code_with_scale(
            &rotated,
            &abs_normalized,
            ex_bits,
            best_ex_rescale_factor(&abs_normalized, ex_bits),
            &mut explicit_codes,
            &mut explicit_values,
        );
        assert_eq!(explicit_codes, native_codes);
        assert_eq!(explicit_values, native_values);
        assert_eq!(explicit_dot, native_dot);
    }

    #[rstest::rstest]
    #[case::zero(0.0)]
    #[case::nan(f32::NAN)]
    #[case::infinite(f32::INFINITY)]
    fn test_ex_abs_normalized_rejects_invalid_norms(#[case] value: f32) {
        assert!(ex_abs_normalized(&[value; 128]).is_none());
    }

    #[test]
    fn test_rabit_build_params_default_num_bits() {
        assert_eq!(RabitBuildParams::default().num_bits, 5);
    }

    fn reference_best_ex_rescale_factor(abs_normalized: &[f32], ex_bits: u8) -> f32 {
        let max_value = abs_normalized
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .fold(0.0f32, f32::max);
        if max_value <= 0.0 {
            return 0.0;
        }

        let max_code = (1usize << ex_bits) - 1;
        let t_end = ((max_code + 10) as f32) / max_value;
        let t_start = t_end * EX_TIGHT_START[ex_bits as usize];
        let mut current_codes = Vec::with_capacity(abs_normalized.len());
        let mut squared_denominator = abs_normalized.len() as f32 * 0.25;
        let mut numerator = 0.0f32;
        let mut thresholds = Vec::with_capacity(abs_normalized.len() * max_code);

        for (idx, &value) in abs_normalized.iter().enumerate() {
            if value <= 0.0 || !value.is_finite() {
                current_codes.push(0usize);
                continue;
            }
            let current = ((t_start * value) + EX_QUANTIZATION_EPSILON)
                .floor()
                .clamp(0.0, max_code as f32) as usize;
            current_codes.push(current);
            squared_denominator += (current * current + current) as f32;
            numerator += (current as f32 + 0.5) * value;

            for next in (current + 1)..=max_code {
                let threshold = next as f32 / value;
                if threshold < t_end {
                    thresholds.push((threshold, idx));
                }
            }
        }

        thresholds.sort_unstable_by(|(left, _), (right, _)| left.total_cmp(right));
        let mut best_inner_product = numerator / squared_denominator.sqrt();
        let mut best_t = t_start;
        for (threshold, idx) in thresholds {
            current_codes[idx] += 1;
            let updated = current_codes[idx];
            squared_denominator += (2 * updated) as f32;
            numerator += abs_normalized[idx];
            let current_inner_product = numerator / squared_denominator.sqrt();
            if current_inner_product > best_inner_product {
                best_inner_product = current_inner_product;
                best_t = threshold;
            }
        }
        best_t
    }

    #[test]
    fn test_radix_sort_positive_f32_indices_matches_float_order() {
        let mut values = (0..4096u32)
            .map(|idx| {
                let key = ((idx.wrapping_mul(2654435761) % 997) + 1) as f32 / 37.0;
                ((key.to_bits() as u64) << u32::BITS) | idx as u64
            })
            .collect::<Vec<_>>();
        let mut expected = values.clone();
        expected.sort_by_key(|value| *value >> u32::BITS);

        radix_sort_positive_f32_indices(&mut values, &mut Vec::new());

        assert_eq!(values, expected);
    }

    #[test]
    fn test_best_ex_rescale_factor_matches_comparison_sort() {
        let mut values = (0..1536u32)
            .map(|idx| {
                let mixed = idx
                    .wrapping_mul(747796405)
                    .wrapping_add(2891336453)
                    .rotate_right((idx % 31) + 1);
                (mixed as f32 / u32::MAX as f32) * 0.1
            })
            .collect::<Vec<_>>();
        values[0] = 0.0;
        values[1] = f32::NAN;
        values[2] = f32::INFINITY;
        values[3] = values[4];

        let mut scratch = ExQuantizationScratch::default();
        for ex_bits in 1..=8 {
            for len in [1536, 0, 8, 768] {
                scratch.abs_normalized.clear();
                scratch.abs_normalized.extend_from_slice(&values[..len]);
                let expected = reference_best_ex_rescale_factor(&values[..len], ex_bits);
                let actual = best_ex_rescale_factor_with_scratch(&mut scratch, ex_bits);
                assert_eq!(best_ex_rescale_factor(&values[..len], ex_bits), actual);
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "ex_bits={ex_bits}, len={len}"
                );
            }
            // Many dimensions exhaust the interval before reaching max_code.
            let sparse = [1.0, f32::MIN_POSITIVE, 0.0, 0.001, 0.01, 0.1, 0.5, 0.9];
            scratch.abs_normalized.clear();
            scratch.abs_normalized.extend_from_slice(&sparse);
            let expected = reference_best_ex_rescale_factor(&sparse, ex_bits);
            let actual = best_ex_rescale_factor_with_scratch(&mut scratch, ex_bits);
            assert_eq!(actual.to_bits(), expected.to_bits(), "ex_bits={ex_bits}");
        }
    }

    #[rstest]
    #[case(8, 1)]
    #[case(768, 15)]
    #[case(32, 255)]
    fn test_threshold_sort_preserves_complete_tie_order(
        #[case] dim: usize,
        #[case] max_code: usize,
    ) {
        let mut scratch = ExQuantizationScratch::default();
        // Reuse buffers across different event counts, including the empty case.
        for rows in [dim, dim / 2, 0, dim] {
            let mut original = Vec::new();
            for idx in 0..rows {
                let value = (idx % 7 + 1) as f32;
                for next in 1..=max_code {
                    original.push((next as f32 / value, idx));
                }
            }
            let mut actual = original
                .iter()
                .map(|&(key, idx)| ((key.to_bits() as u64) << 32) | idx as u64)
                .collect::<Vec<_>>();
            original.sort_unstable_by(|(left, _), (right, _)| left.total_cmp(right));
            sort_ex_thresholds(
                &mut actual,
                &mut scratch.radix,
                &mut scratch.comparison,
                &mut scratch.offsets,
                dim,
            );
            let expected = original
                .iter()
                .map(|&(key, idx)| ((key.to_bits() as u64) << 32) | idx as u64)
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
        }
    }

    #[rstest]
    #[case::one_thread(1)]
    #[case::eight_threads(8)]
    #[case::thirty_two_threads(32)]
    fn test_quantization_grain_preserves_parallel_jobs(#[case] threads: usize) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for rows in [1, 63, 64, 65, 127, 128, 129, 8192] {
            let jobs = AtomicUsize::new(0);
            let mut values = vec![0usize; rows];
            pool.install(|| {
                values
                    .par_iter_mut()
                    .with_min_len(quantization_min_len(rows))
                    .for_each_init(
                        || jobs.fetch_add(1, Ordering::Relaxed),
                        |_, value| *value += 1,
                    );
            });
            assert!(values.iter().all(|&value| value == 1));
            let jobs = jobs.load(Ordering::Relaxed);
            assert!(jobs <= rows.min(threads * 8), "rows={rows}, jobs={jobs}");
            if rows >= threads {
                assert!(jobs >= threads, "rows={rows}, jobs={jobs}");
            }
        }
    }

    #[rstest]
    #[case::one_extra_bit(1)]
    #[case::two_extra_bits(2)]
    #[case::three_extra_bits(3)]
    #[case::four_extra_bits(4)]
    #[case::five_extra_bits(5)]
    #[case::six_extra_bits(6)]
    #[case::seven_extra_bits(7)]
    #[case::eight_extra_bits(8)]
    fn test_quantization_scratch_capacity_at_search_bounds(#[case] ex_bits: u8) {
        let dim = 64;
        let mut scratch = ExQuantizationScratch::new(dim, ex_bits);
        let capacity = scratch.thresholds.capacity();
        assert_eq!(scratch.comparison.capacity(), 0);
        let max_code = (1usize << ex_bits) - 1;
        let edge = max_code as f32 / (max_code + 10) as f32;
        for ratio in [
            0.0,
            f32::MIN_POSITIVE,
            0.01,
            0.1,
            0.5,
            f32::from_bits(edge.to_bits() - 1),
            edge,
            f32::from_bits(edge.to_bits() + 1),
            1.0,
        ] {
            scratch.abs_normalized.fill(ratio);
            scratch.abs_normalized.resize(dim, ratio);
            scratch.abs_normalized[0] = 1.0;
            let expected = reference_best_ex_rescale_factor(&scratch.abs_normalized, ex_bits);
            let actual = best_ex_rescale_factor_with_scratch(&mut scratch, ex_bits);
            assert_eq!(actual.to_bits(), expected.to_bits(), "ratio={ratio}");
            assert_eq!(scratch.thresholds.capacity(), capacity);
            assert_eq!(scratch.radix.capacity(), capacity);
            assert!(scratch.comparison.capacity() <= capacity);
        }
    }

    #[test]
    fn test_best_ex_rescale_factor_preserves_equal_threshold_order() {
        let rotated = [0.75, 1.0, 0.0625, 0.5, 2.0 / 3.0, 0.75, 0.5, 2.0 / 3.0];
        let norm = rotated
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        let abs_normalized = rotated
            .iter()
            .map(|value| value.abs() / norm)
            .collect::<Vec<_>>();

        let expected = reference_best_ex_rescale_factor(&abs_normalized, 7);
        let actual = best_ex_rescale_factor_with_scratch(
            &mut ExQuantizationScratch {
                abs_normalized,
                ..Default::default()
            },
            7,
        );

        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    #[rstest]
    #[case(8)]
    #[case(16)]
    #[case(32)]
    fn test_householder_qr(#[case] n: usize) {
        let a = random_normal_matrix(n);
        let (m, n) = a.dim();

        let (q, r) = householder_qr(a.clone());

        // Check Q is orthogonal: Q^T * Q should be identity
        let q_t_q = q.t().dot(&q);
        for i in 0..m {
            for j in 0..m {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert_relative_eq!(q_t_q[[i, j]], expected, epsilon = 1e-5);
            }
        }

        // Check QR decomposition: Q * R should equal original matrix
        let qr = q.dot(&r);
        for i in 0..m {
            for j in 0..n {
                assert_relative_eq!(qr[[i, j]], a[[i, j]], epsilon = 1e-5);
            }
        }

        // Check R is upper triangular
        for i in 1..n.min(m) {
            for j in 0..i {
                assert_relative_eq!(r[[i, j]], 0.0, epsilon = 1e-5);
            }
        }

        // Additional check: Q should have shape (m, m) and R should have shape (m, n)
        assert_eq!(q.dim(), (m, m));
        assert_eq!(r.dim(), (m, n));
    }

    #[test]
    fn test_rabit_quantizer_rotation_modes() {
        let fast_q = RabitQuantizer::new_with_rotation::<Float32Type>(1, 128, RQRotationType::Fast);
        assert_eq!(fast_q.rotation_type(), RQRotationType::Fast);
        assert_eq!(fast_q.dim(), 128);
        assert_eq!(fast_q.code_dim(), 128);

        let matrix_q =
            RabitQuantizer::new_with_rotation::<Float32Type>(1, 128, RQRotationType::Matrix);
        assert_eq!(matrix_q.rotation_type(), RQRotationType::Matrix);
        assert_eq!(matrix_q.dim(), 128);
        assert_eq!(matrix_q.code_dim(), 128);
    }

    #[test]
    fn test_rabit_quantizer_field_uses_binary_code_size() {
        let q = RabitQuantizer::new_with_rotation::<Float32Type>(1, 128, RQRotationType::Fast);
        let field = q.field();
        let DataType::FixedSizeList(_, code_bytes) = field.data_type() else {
            panic!("RabitQ code field should be FixedSizeList");
        };
        assert_eq!(*code_bytes, 16);
    }

    #[test]
    fn test_rabit_quantizer_extra_fields_include_raw_query_error_factor() {
        let q = RabitQuantizer::new_with_rotation::<Float32Type>(1, 128, RQRotationType::Fast);
        let fields = q.extra_fields();
        assert!(
            fields
                .iter()
                .any(|field| field.name() == ERROR_FACTORS_FIELD.name())
        );
        assert!(
            !fields
                .iter()
                .any(|field| field.name() == RABIT_BLOCKED_EX_CODE_COLUMN)
        );

        let q = RabitQuantizer::new_with_rotation::<Float32Type>(3, 128, RQRotationType::Fast);
        let fields = q.extra_fields();
        for expected in [
            ERROR_FACTORS_FIELD.name().as_str(),
            RABIT_BLOCKED_EX_CODE_COLUMN,
            EX_ADD_FACTORS_FIELD.name().as_str(),
            EX_SCALE_FACTORS_FIELD.name().as_str(),
        ] {
            assert!(
                fields.iter().any(|field| field.name().as_str() == expected),
                "missing {expected}"
            );
        }
    }

    #[test]
    fn test_rabit_quantizer_requires_dim_divisible_by_8() {
        let vectors = Float32Array::from(vec![0.0f32; 4 * 30]);
        let fsl = FixedSizeListArray::try_new_from_values(vectors, 30).unwrap();
        let params = RQBuildParams::new(1);

        let err = RabitQuantizer::build(&fsl, DistanceType::L2, &params).unwrap_err();
        assert!(
            err.to_string()
                .contains("vector dimension must be divisible by 8 for IVF_RQ"),
            "{}",
            err
        );
    }

    #[rstest]
    #[case::raw_query(3, RabitQueryEstimator::RawQuery)]
    #[case::residual_query(1, RabitQueryEstimator::ResidualQuery)]
    fn test_rabit_quantizer_reuses_supplied_rotation(
        #[case] num_bits: u8,
        #[case] query_estimator: RabitQueryEstimator,
    ) {
        let vectors = Float32Array::from(vec![0.0f32; 4 * 32]);
        let fsl = FixedSizeListArray::try_new_from_values(vectors, 32).unwrap();
        let mut supplied =
            RabitQuantizer::new_with_rotation::<Float32Type>(num_bits, 32, RQRotationType::Fast)
                .metadata(None);
        supplied.query_estimator = query_estimator;
        let supplied_signs = supplied.fast_rotation_signs.clone();

        let mut params = RQBuildParams::with_rotation_type(num_bits, RQRotationType::Fast);
        params.rotation = Some(supplied);

        let quantizer = RabitQuantizer::build(&fsl, DistanceType::L2, &params).unwrap();
        let metadata = quantizer.metadata_ref();
        assert_eq!(metadata.num_bits, num_bits);
        assert_eq!(metadata.rotation_type, RQRotationType::Fast);
        assert_eq!(metadata.query_estimator, query_estimator);
        assert_eq!(metadata.fast_rotation_signs, supplied_signs);
    }

    #[test]
    fn test_rabit_quantizer_validates_supplied_rotation() {
        let vectors = Float32Array::from(vec![0.0f32; 4 * 32]);
        let fsl = FixedSizeListArray::try_new_from_values(vectors, 32).unwrap();
        let supplied =
            RabitQuantizer::new_with_rotation::<Float32Type>(3, 32, RQRotationType::Fast)
                .metadata(None);

        let mut wrong_num_bits = supplied.clone();
        wrong_num_bits.num_bits = 1;
        let mut params = RQBuildParams::with_rotation_type(3, RQRotationType::Fast);
        params.rotation = Some(wrong_num_bits);
        let err = RabitQuantizer::build(&fsl, DistanceType::L2, &params).unwrap_err();
        assert!(
            err.to_string()
                .contains("does not match requested num_bits")
        );

        let mut wrong_dim = supplied.clone();
        wrong_dim.code_dim = 64;
        let mut params = RQBuildParams::with_rotation_type(3, RQRotationType::Fast);
        params.rotation = Some(wrong_dim);
        let err = RabitQuantizer::build(&fsl, DistanceType::L2, &params).unwrap_err();
        assert!(err.to_string().contains("does not match vector dimension"));

        let mut params = RQBuildParams::with_rotation_type(3, RQRotationType::Matrix);
        params.rotation = Some(supplied.clone());
        let err = RabitQuantizer::build(&fsl, DistanceType::L2, &params).unwrap_err();
        assert!(matches!(&err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains("rotation_type=Fast does not match requested rotation_type=Matrix")
        );

        let mut residual_query = supplied.clone();
        residual_query.query_estimator = RabitQueryEstimator::ResidualQuery;
        let mut params = RQBuildParams::with_rotation_type(3, RQRotationType::Fast);
        params.rotation = Some(residual_query);
        let err = RabitQuantizer::build(&fsl, DistanceType::L2, &params).unwrap_err();
        assert!(matches!(&err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains("query_estimator=residual_query requires num_bits=1, got 3")
        );

        let mut wrong_sign_len = supplied;
        wrong_sign_len.fast_rotation_signs.as_mut().unwrap().pop();
        let mut params = RQBuildParams::with_rotation_type(3, RQRotationType::Fast);
        params.rotation = Some(wrong_sign_len);
        let err = RabitQuantizer::build(&fsl, DistanceType::L2, &params).unwrap_err();
        assert!(err.to_string().contains("fast_rotation_signs length"));
    }

    #[test]
    fn test_rabit_quantizer_accepts_multi_bit_range() {
        let vectors = Float32Array::from(vec![0.0f32; 4 * 32]);
        let fsl = FixedSizeListArray::try_new_from_values(vectors, 32).unwrap();

        let err =
            RabitQuantizer::build(&fsl, DistanceType::L2, &RQBuildParams::new(0)).unwrap_err();
        assert!(
            err.to_string().contains("IVF_RQ num_bits must be in"),
            "{}",
            err
        );

        for rotation_type in [RQRotationType::Fast, RQRotationType::Matrix] {
            let quantizer = RabitQuantizer::build(
                &fsl,
                DistanceType::L2,
                &RQBuildParams::with_rotation_type(9, rotation_type),
            )
            .unwrap();
            let quantized = quantizer.quantize_split(&fsl).unwrap();
            assert!(quantized.ex_codes.is_some());
            assert_eq!(
                quantized.binary_codes.as_fixed_size_list().value_length(),
                4
            );
            assert_eq!(
                quantized
                    .ex_codes
                    .unwrap()
                    .as_fixed_size_list()
                    .value_length(),
                // dim=32 is padded to one 64-dim block at ex_bits=8.
                64
            );
        }

        let err =
            RabitQuantizer::build(&fsl, DistanceType::L2, &RQBuildParams::new(10)).unwrap_err();
        assert!(
            err.to_string().contains("IVF_RQ num_bits must be in"),
            "{}",
            err
        );
    }

    #[test]
    fn test_validate_centroid_rotation_rejects_malformed_inputs() {
        let dim = 32usize;
        let vectors = Float32Array::from((0..4 * dim).map(|i| i as f32 * 0.01).collect::<Vec<_>>());
        let centroids = FixedSizeListArray::try_new_from_values(vectors, dim as i32).unwrap();

        // Fast rotation: valid succeeds.
        let fast_q = RabitQuantizer::build(
            &centroids,
            DistanceType::Cosine,
            &RQBuildParams::with_rotation_type(3, RQRotationType::Fast),
        )
        .unwrap();
        fast_q.validate_centroid_rotation(&centroids).unwrap();

        // Wrong centroid width fails.
        let bad_width =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32; 4 * 16]), 16)
                .unwrap();
        assert!(fast_q.validate_centroid_rotation(&bad_width).is_err());

        // Non-float centroid type fails.
        let bad_type = FixedSizeListArray::try_new_from_values(
            arrow_array::Int32Array::from(vec![0i32; 4 * dim]),
            dim as i32,
        )
        .unwrap();
        assert!(fast_q.validate_centroid_rotation(&bad_type).is_err());

        // Missing fast_rotation_signs fails.
        let mut missing_signs = fast_q.metadata_ref().clone();
        missing_signs.fast_rotation_signs = None;
        let q_missing_signs = RabitQuantizer {
            metadata: missing_signs,
        };
        assert!(
            q_missing_signs
                .validate_centroid_rotation(&centroids)
                .is_err()
        );

        // Wrong fast_rotation_signs length fails.
        let mut short_signs = fast_q.metadata_ref().clone();
        short_signs.fast_rotation_signs.as_mut().unwrap().pop();
        let q_short_signs = RabitQuantizer {
            metadata: short_signs,
        };
        assert!(
            q_short_signs
                .validate_centroid_rotation(&centroids)
                .is_err()
        );

        // Matrix rotation: valid succeeds.
        let mat_q = RabitQuantizer::build(
            &centroids,
            DistanceType::Dot,
            &RQBuildParams::with_rotation_type(3, RQRotationType::Matrix),
        )
        .unwrap();
        mat_q.validate_centroid_rotation(&centroids).unwrap();

        // Missing rotate_mat fails.
        let mut missing_mat = mat_q.metadata_ref().clone();
        missing_mat.rotate_mat = None;
        let q_missing_mat = RabitQuantizer {
            metadata: missing_mat,
        };
        assert!(
            q_missing_mat
                .validate_centroid_rotation(&centroids)
                .is_err()
        );

        // Wrong rotate_mat shape fails.
        let mut bad_shape_mat = mat_q.metadata_ref().clone();
        bad_shape_mat.rotate_mat = Some(
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32; 16 * 16]), 16)
                .unwrap(),
        );
        let q_bad_shape = RabitQuantizer {
            metadata: bad_shape_mat,
        };
        assert!(q_bad_shape.validate_centroid_rotation(&centroids).is_err());

        // Mismatched rotate_mat element type vs centroids fails.
        let f64_centroids = FixedSizeListArray::try_new_from_values(
            arrow_array::Float64Array::from(vec![0.5f64; 4 * dim]),
            dim as i32,
        )
        .unwrap();
        assert!(mat_q.validate_centroid_rotation(&f64_centroids).is_err());
    }

    #[test]
    fn test_rotate_single_fsl_to_f32_validated_matches_batch_rotate() {
        let dim = 40usize; // non-power-of-two exercises Kac mixing too
        let raw: Vec<f32> = (0..6 * dim)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.13)
            .collect();
        let f32_fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(raw.clone()), dim as i32)
                .unwrap();
        let f16_fsl = FixedSizeListArray::try_new_from_values(
            arrow_array::Float16Array::from_iter_values(
                raw.iter().copied().map(half::f16::from_f32),
            ),
            dim as i32,
        )
        .unwrap();
        let f64_fsl = FixedSizeListArray::try_new_from_values(
            arrow_array::Float64Array::from_iter_values(raw.iter().copied().map(f64::from)),
            dim as i32,
        )
        .unwrap();

        for rotation_type in [RQRotationType::Fast, RQRotationType::Matrix] {
            for fsl in [&f32_fsl, &f16_fsl, &f64_fsl] {
                let q = RabitQuantizer::build(
                    fsl,
                    DistanceType::Dot,
                    &RQBuildParams::with_rotation_type(5, rotation_type),
                )
                .unwrap();
                q.validate_centroid_rotation(fsl).unwrap();
                let batch = q.rotate_fsl_to_f32(fsl).unwrap();
                let code_dim = q.code_dim();
                for row in 0..fsl.len() {
                    let single = q.rotate_single_fsl_to_f32_validated(fsl, row);
                    let expected = &batch[row * code_dim..(row + 1) * code_dim];
                    assert_eq!(single.len(), expected.len());
                    for (a, b) in single.iter().zip(expected.iter()) {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "rotation_type={rotation_type:?} dt={} row={row}: {a} != {b}",
                            fsl.value_type()
                        );
                    }
                }
                // Sliced FixedSizeListArray with non-zero offset also matches.
                let sliced_arr = fsl.slice(2, 3);
                let sliced = sliced_arr
                    .as_any()
                    .downcast_ref::<FixedSizeListArray>()
                    .unwrap();
                q.validate_centroid_rotation(sliced).unwrap();
                for row in 0..sliced.len() {
                    let single = q.rotate_single_fsl_to_f32_validated(sliced, row);
                    let expected = &batch[(row + 2) * code_dim..(row + 3) * code_dim];
                    for (a, b) in single.iter().zip(expected.iter()) {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "sliced rotation_type={rotation_type:?} dt={} row={row}: {a} != {b}",
                            sliced.value_type()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_best_ex_rescale_factor_fast_matches_objective() {
        let eval_obj = |abs_norm: &[f32], ex_bits: u8, t: f32| -> f32 {
            let max_code = ((1usize << ex_bits) - 1) as f32;
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for &a in abs_norm {
                let q = (t * a + EX_QUANTIZATION_EPSILON)
                    .floor()
                    .clamp(0.0, max_code)
                    + 0.5;
                num += q * a;
                den += q * q;
            }
            if den > 0.0 { num / den.sqrt() } else { 0.0 }
        };

        assert_eq!(best_ex_rescale_factor_fast(&[0.0; 128], 6), 0.0);

        for dim in [128usize, 384, 768, 1024, 1536] {
            for dist_kind in 0..3u8 {
                let mut raw = vec![0.0f32; dim];
                for (i, v) in raw.iter_mut().enumerate() {
                    let x = match dist_kind {
                        0 => {
                            ((i as f32) * 0.618_034).sin()
                                + 0.35 * ((i as f32) * std::f32::consts::SQRT_2).cos()
                        }
                        1 => {
                            // Skewed / heavy-tail spikes
                            if i % 17 == 0 {
                                4.0 + (i as f32 % 5.0)
                            } else {
                                ((i as f32) * 0.37).cos() * 0.25
                            }
                        }
                        _ => ((i as f32 + 1.0) * 0.131).sin().abs() + 0.1,
                    };
                    *v = x.abs();
                }
                let norm = raw.iter().map(|v| v * v).sum::<f32>().sqrt();
                for v in &mut raw {
                    *v /= norm;
                }

                for ex_bits in 1u8..=7 {
                    let t_exact = best_ex_rescale_factor(&raw, ex_bits);
                    let t_fast = best_ex_rescale_factor_fast(&raw, ex_bits);
                    let obj_exact = eval_obj(&raw, ex_bits, t_exact);
                    let obj_fast = eval_obj(&raw, ex_bits, t_fast);
                    assert!(
                        obj_fast >= obj_exact * 0.995,
                        "dim={dim} dist={dist_kind} ex_bits={ex_bits}: fast objective {obj_fast} < 99.5% of exact {obj_exact} (t_fast={t_fast}, t_exact={t_exact})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_raw_query_slice_and_row_quantization_reject_matrix_rotation() {
        use crate::vector::bq::ex_dot::blocked_ex_code_bytes;
        // Matrix rotation must fail cleanly (no Float16/Float64 downcast panic).
        {
            let dim = 64usize;
            let raw: Vec<f32> = (0..4 * dim)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
                .collect();
            let f16_fsl = FixedSizeListArray::try_new_from_values(
                arrow_array::Float16Array::from_iter_values(
                    raw.iter().copied().map(half::f16::from_f32),
                ),
                dim as i32,
            )
            .unwrap();
            let f64_fsl = FixedSizeListArray::try_new_from_values(
                arrow_array::Float64Array::from_iter_values(raw.iter().copied().map(f64::from)),
                dim as i32,
            )
            .unwrap();
            let query = vec![0.25f32; dim];
            for fsl in [&f16_fsl, &f64_fsl] {
                let q = RabitQuantizer::build(
                    fsl,
                    DistanceType::L2,
                    &RQBuildParams::with_rotation_type(5, RQRotationType::Matrix),
                )
                .unwrap();
                let err = q
                    .metadata_ref()
                    .prepare_raw_query_context_from_slice(&query)
                    .unwrap_err();
                assert!(matches!(err, Error::InvalidInput { .. }));

                let mut scratch = RabitRowQuantizerScratch::new(dim, 5).unwrap();
                let mut code_dst = vec![0u8; rabit_binary_code_bytes(dim)];
                let mut ex_code_dst =
                    vec![0u8; blocked_ex_code_bytes(dim, rabit_ex_bits(5).unwrap())];
                let err = q
                    .quantize_residual_row_into(
                        &query,
                        1.0,
                        &query,
                        DistanceType::L2,
                        &mut code_dst,
                        &mut ex_code_dst,
                        &mut scratch,
                    )
                    .unwrap_err();
                assert!(matches!(err, Error::InvalidInput { .. }));
            }
        }
    }

    // The grid search and event sweep can round in opposite directions on row 3
    // even when both codes are near optimal for the rotated residual.
    const OPPOSITE_ROUNDING_SIGNS: &[u8] = &[
        241, 245, 243, 115, 209, 24, 102, 153, 202, 164, 111, 75, 234, 93, 237, 19, 72, 226, 94,
        76, 85, 51, 98, 205, 71, 196, 45, 171, 191, 202, 155, 145,
    ];

    #[rstest]
    #[case::parity(
        &[64, 72, 128],
        &[DistanceType::L2, DistanceType::Cosine, DistanceType::Dot],
        &[1, 5, 7, 9],
        None,
    )]
    #[case::opposite_rounding(&[64], &[DistanceType::L2], &[5], Some(OPPOSITE_ROUNDING_SIGNS))]
    fn test_quantize_residual_row_into_and_prepare_raw_query_from_slice(
        #[case] dims: &[usize],
        #[case] metrics: &[DistanceType],
        #[case] widths: &[u8],
        #[case] rotation: Option<&[u8]>,
    ) {
        use arrow_array::types::UInt8Type;
        use arrow_array::{RecordBatch, UInt8Array, UInt32Array};
        use arrow_schema::{Field, Schema};
        use lance_linalg::distance::{cosine_distance, dot, l2};

        use crate::vector::bq::ex_dot::{blocked_ex_code_bytes, unpack_blocked_row};
        use crate::vector::bq::storage::{
            RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_CODE_COLUMN, RabitDistCalculator, pack_codes,
        };
        use crate::vector::bq::transform::{
            ADD_FACTORS_COLUMN, ERROR_FACTORS_COLUMN, EX_ADD_FACTORS_COLUMN,
            EX_SCALE_FACTORS_COLUMN, RQTransformer, SCALE_FACTORS_COLUMN,
        };
        use crate::vector::storage::DistCalculator;
        use crate::vector::transform::Transformer;
        use crate::vector::{ApproxMode, CENTROID_DIST_COLUMN, PART_ID_COLUMN};
        use rand::{RngCore, SeedableRng, rngs::StdRng};

        let num_rows = 12usize;
        for &dim in dims {
            let signs = rotation.map_or_else(
                || {
                    let mut signs = vec![0; fast_rotation_signs_len(dim)];
                    StdRng::seed_from_u64(42).fill_bytes(&mut signs);
                    signs
                },
                <[u8]>::to_vec,
            );
            for &metric in metrics {
                let rq_metric = if metric == DistanceType::Cosine {
                    DistanceType::L2
                } else {
                    metric
                };

                let make_vec = |seed: usize| -> Vec<f32> {
                    let mut v: Vec<f32> = (0..dim)
                        .map(|d| {
                            ((seed * 31 + d * 17) as f32 * 0.137).sin()
                                + 0.4 * ((seed * 7 + d * 3) as f32 * 0.293).cos()
                        })
                        .collect();
                    if metric == DistanceType::Cosine {
                        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                        for x in &mut v {
                            *x /= norm;
                        }
                    }
                    v
                };

                let centroid = make_vec(100);
                let query = make_vec(200);
                let vectors: Vec<Vec<f32>> = (0..num_rows).map(make_vec).collect();
                let residuals: Vec<Vec<f32>> = vectors
                    .iter()
                    .map(|v| v.iter().zip(&centroid).map(|(a, c)| a - c).collect())
                    .collect();
                let flat_residuals: Vec<f32> =
                    residuals.iter().flat_map(|r| r.iter().copied()).collect();
                let residual_fsl = FixedSizeListArray::try_new_from_values(
                    Float32Array::from(flat_residuals),
                    dim as i32,
                )
                .unwrap();
                let centroid_fsl = FixedSizeListArray::try_new_from_values(
                    Float32Array::from(centroid.clone()),
                    dim as i32,
                )
                .unwrap();
                let dist_v_c: Vec<f32> = vectors
                    .iter()
                    .map(|v| match rq_metric {
                        DistanceType::L2 => l2(v, &centroid),
                        DistanceType::Dot => 1.0 - dot(v, &centroid),
                        _ => unreachable!(),
                    })
                    .collect();

                for &num_bits in widths {
                    let params = RQBuildParams::with_rotation_type(num_bits, RQRotationType::Fast);
                    let mut quantizer =
                        RabitQuantizer::build(&residual_fsl, rq_metric, &params).unwrap();
                    quantizer.metadata.fast_rotation_signs = Some(signs.clone());
                    let metadata = quantizer.metadata_ref();
                    let rotated_centroid = quantizer.rotate_fsl_to_f32(&centroid_fsl).unwrap();

                    // 1. `prepare_raw_query_context_from_slice` matches Arrow path bit-for-bit.
                    let q_arr = Float32Array::from(query.clone());
                    let ctx_arrow = metadata.prepare_raw_query_context(&q_arr).unwrap();
                    let ctx_slice = metadata
                        .prepare_raw_query_context_from_slice(&query)
                        .unwrap();
                    assert_eq!(ctx_slice.code_dim, ctx_arrow.code_dim);
                    assert_eq!(ctx_slice.ex_bits, ctx_arrow.ex_bits);
                    assert_eq!(ctx_slice.sum_q.to_bits(), ctx_arrow.sum_q.to_bits());
                    assert_eq!(
                        ctx_slice
                            .rotated_query
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                        ctx_arrow
                            .rotated_query
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                    );
                    assert_eq!(
                        ctx_slice
                            .dist_table()
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                        ctx_arrow
                            .dist_table()
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                    );
                    assert_eq!(
                        ctx_slice
                            .ex_query
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                        ctx_arrow
                            .ex_query
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                    );

                    // 2. Batch `RQTransformer` reference output.
                    let schema = Arc::new(Schema::new(vec![
                        Field::new("vec", residual_fsl.data_type().clone(), false),
                        Field::new(PART_ID_COLUMN, DataType::UInt32, false),
                        Field::new(CENTROID_DIST_COLUMN, DataType::Float32, false),
                    ]));
                    let batch = RecordBatch::try_new(
                        schema,
                        vec![
                            Arc::new(residual_fsl.clone()),
                            Arc::new(UInt32Array::from(vec![0u32; num_rows])),
                            Arc::new(Float32Array::from(dist_v_c.clone())),
                        ],
                    )
                    .unwrap();
                    let transformer = RQTransformer::new(
                        quantizer.clone(),
                        rq_metric,
                        centroid_fsl.clone(),
                        "vec",
                    )
                    .unwrap();
                    let transformed = transformer.transform(&batch).unwrap();

                    let batch_codes_fsl = transformed
                        .column_by_name(RABIT_CODE_COLUMN)
                        .unwrap()
                        .as_fixed_size_list();
                    let batch_codes = batch_codes_fsl
                        .values()
                        .as_primitive::<UInt8Type>()
                        .values();
                    let batch_add = transformed
                        .column_by_name(ADD_FACTORS_COLUMN)
                        .unwrap()
                        .as_primitive::<Float32Type>()
                        .values();
                    let batch_scale = transformed
                        .column_by_name(SCALE_FACTORS_COLUMN)
                        .unwrap()
                        .as_primitive::<Float32Type>()
                        .values();
                    let batch_error = transformed
                        .column_by_name(ERROR_FACTORS_COLUMN)
                        .unwrap()
                        .as_primitive::<Float32Type>()
                        .values();
                    let batch_ex_codes = (num_bits > 1).then(|| {
                        transformed
                            .column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN)
                            .unwrap()
                            .as_fixed_size_list()
                            .values()
                            .as_primitive::<UInt8Type>()
                            .values()
                    });
                    let batch_ex_add = (num_bits > 1).then(|| {
                        transformed
                            .column_by_name(EX_ADD_FACTORS_COLUMN)
                            .unwrap()
                            .as_primitive::<Float32Type>()
                            .values()
                    });
                    let batch_ex_scale = (num_bits > 1).then(|| {
                        transformed
                            .column_by_name(EX_SCALE_FACTORS_COLUMN)
                            .unwrap()
                            .as_primitive::<Float32Type>()
                            .values()
                    });

                    // 3. Row-wise `quantize_residual_row_into` outputs.
                    let code_len = rabit_binary_code_bytes(dim);
                    let ex_bits = rabit_ex_bits(num_bits).unwrap();
                    let ex_code_len = if ex_bits == 0 {
                        0
                    } else {
                        blocked_ex_code_bytes(dim, ex_bits)
                    };
                    let mut row_codes = vec![0u8; num_rows * code_len];
                    let mut row_ex_codes = vec![0u8; num_rows * ex_code_len];
                    let mut row_add = vec![0.0f32; num_rows];
                    let mut row_scale = vec![0.0f32; num_rows];
                    let mut row_error = vec![0.0f32; num_rows];
                    let mut row_ex_add = vec![0.0f32; num_rows];
                    let mut row_ex_scale = vec![0.0f32; num_rows];
                    let mut scratch = RabitRowQuantizerScratch::new(dim, num_bits).unwrap();
                    assert!(scratch.heap_bytes() >= dim * std::mem::size_of::<f32>());

                    for row in 0..num_rows {
                        let res_norm_sq = residuals[row].iter().map(|x| x * x).sum::<f32>();
                        let factors = quantizer
                            .quantize_residual_row_into(
                                &residuals[row],
                                res_norm_sq,
                                &rotated_centroid,
                                rq_metric,
                                &mut row_codes[row * code_len..(row + 1) * code_len],
                                &mut row_ex_codes[row * ex_code_len..(row + 1) * ex_code_len],
                                &mut scratch,
                            )
                            .unwrap();
                        row_add[row] = factors.add;
                        row_scale[row] = factors.scale;
                        row_error[row] = factors.error;
                        row_ex_add[row] = factors.ex_add;
                        row_ex_scale[row] = factors.ex_scale;

                        // Binary sign codes and 1-bit factors must match `RQTransformer`.
                        assert_eq!(
                            &row_codes[row * code_len..(row + 1) * code_len],
                            &batch_codes[row * code_len..(row + 1) * code_len],
                            "binary code mismatch dim={dim} metric={metric:?} bits={num_bits} row={row}"
                        );
                        assert!(
                            (factors.add - batch_add[row]).abs() <= 1e-4,
                            "add mismatch dim={dim} metric={metric:?} bits={num_bits} row={row}: {} vs {}",
                            factors.add,
                            batch_add[row]
                        );
                        assert!(
                            (factors.scale - batch_scale[row]).abs() <= 1e-4,
                            "scale mismatch dim={dim} metric={metric:?} bits={num_bits} row={row}: {} vs {}",
                            factors.scale,
                            batch_scale[row]
                        );
                        assert!(
                            (factors.error - batch_error[row]).abs() <= 1e-4,
                            "error mismatch dim={dim} metric={metric:?} bits={num_bits} row={row}: {} vs {}",
                            factors.error,
                            batch_error[row]
                        );
                        if rotation.is_some() {
                            let range = row * ex_code_len..(row + 1) * ex_code_len;
                            for (path, codes) in [
                                ("row", &row_ex_codes[range.clone()]),
                                ("batch", &batch_ex_codes.unwrap()[range]),
                            ] {
                                let mut values = Vec::new();
                                unpack_blocked_row(codes, ex_bits, dim, &mut values);
                                let midpoint = (1u32 << ex_bits) as f32 - 0.5;
                                let centered: Vec<f32> = values
                                    .iter()
                                    .enumerate()
                                    .map(|(i, &value)| {
                                        let sign =
                                            (batch_codes[row * code_len + i / 8] >> (i % 8)) & 1;
                                        f32::from((sign << ex_bits) | value) - midpoint
                                    })
                                    .collect();
                                // A unit vector bounds the best achievable cosine by one.
                                let objective = 1.0 - cosine_distance(&scratch.rotated, &centered);
                                assert!(
                                    objective >= 0.995,
                                    "{path} row={row} objective={objective}"
                                );
                            }
                        }
                        if num_bits > 1 {
                            assert!(factors.ex_add.is_finite());
                            assert!(factors.ex_scale.is_finite());
                        }
                    }

                    // 4. End-to-end distance estimation via `RabitDistCalculator::from_native_raw_query`.
                    //    `from_native_raw_query` expects FastScan-packed binary codes (`pack_codes`).
                    let packed_row_fsl = pack_codes(
                        &FixedSizeListArray::try_new_from_values(
                            UInt8Array::from(row_codes),
                            code_len as i32,
                        )
                        .unwrap(),
                    );
                    let packed_row_codes =
                        packed_row_fsl.values().as_primitive::<UInt8Type>().values();
                    let packed_batch_fsl = pack_codes(batch_codes_fsl);
                    let packed_batch_codes = packed_batch_fsl
                        .values()
                        .as_primitive::<UInt8Type>()
                        .values();
                    let dist_q_c = match rq_metric {
                        DistanceType::L2 => l2(&query, &centroid),
                        DistanceType::Dot => 1.0 - dot(&query, &centroid),
                        _ => unreachable!(),
                    };
                    let calc_row = RabitDistCalculator::from_native_raw_query(
                        metadata,
                        metric,
                        &ctx_slice,
                        dist_q_c,
                        Some(&rotated_centroid),
                        packed_row_codes,
                        (num_bits > 1).then_some(row_ex_codes.as_slice()),
                        ex_code_len,
                        &row_add,
                        &row_scale,
                        Some(&row_error),
                        (num_bits > 1).then_some(row_ex_add.as_slice()),
                        (num_bits > 1).then_some(row_ex_scale.as_slice()),
                        ApproxMode::Accurate,
                    );
                    let calc_batch = RabitDistCalculator::from_native_raw_query(
                        metadata,
                        metric,
                        &ctx_arrow,
                        dist_q_c,
                        Some(&rotated_centroid),
                        packed_batch_codes,
                        batch_ex_codes.map(|v| &**v),
                        ex_code_len,
                        batch_add,
                        batch_scale,
                        Some(batch_error),
                        batch_ex_add.map(|v| &**v),
                        batch_ex_scale.map(|v| &**v),
                        ApproxMode::Accurate,
                    );

                    for (row, vector) in vectors.iter().enumerate() {
                        let d_row = calc_row.distance(row as u32);
                        let d_batch = calc_batch.distance(row as u32);
                        let d_exact = match rq_metric {
                            DistanceType::L2 => l2(&query, vector),
                            DistanceType::Dot => 1.0 - dot(&query, vector),
                            _ => unreachable!(),
                        };
                        let scale = d_exact.abs().max(1.0);
                        if num_bits == 1 {
                            assert!(
                                (d_row - d_batch).abs() <= 1e-4 * scale,
                                "1-bit dist mismatch dim={dim} metric={metric:?} row={row}: row={d_row} batch={d_batch}"
                            );
                        } else if rotation.is_some() {
                            for (path, estimate) in [("row", d_row), ("batch", d_batch)] {
                                assert!(
                                    (estimate - d_exact).abs() <= 0.05 * scale,
                                    "{path} row={row} estimate={estimate} exact={d_exact}"
                                );
                            }
                        } else {
                            assert!(
                                (d_row - d_batch).abs() <= 0.05 * scale,
                                "multi-bit row vs batch dist drift dim={dim} metric={metric:?} bits={num_bits} row={row}: row={d_row} batch={d_batch} exact={d_exact}"
                            );
                            let exact_tol = if num_bits >= 7 { 0.05 } else { 0.15 };
                            assert!(
                                (d_row - d_exact).abs() <= exact_tol * scale,
                                "multi-bit row vs exact dist error dim={dim} metric={metric:?} bits={num_bits} row={row}: row={d_row} exact={d_exact}"
                            );
                        }
                    }
                }
            }
        }
    }
}
