// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `f16` dot kernels for CPUs with FEAT_FHM.
//!
//! `FMLAL`/`FMLAL2` multiply `f16` lanes and add the product to an `f32` lane
//! with one rounding. The product of two `f16`s is exact in `f32`, so this
//! rounds like the separate multiply and add in `dot_f16_scalar`. The lanes are
//! also folded in the same order, so the results match it bit for bit. Only the
//! payload of a NaN can differ.

use std::arch::aarch64::*;

use half::f16;

use super::DOT_F16_LANES;
use super::f16_neon::TILE_ROWS;
use crate::distance::{BatchKernel, PairKernel, assert_batch_output_layout};

lance_core::target_kernel! {
    #[target_features("neon", "fp16", "fhm")]
    #[candidate(pub(super) DOT_F16_FHM: PairKernel<f16>)]
    fn dot_f16_fhm(x: &[f16], y: &[f16]) -> f32 {
        let dim = x.len().min(y.len());
        // SAFETY: Both slices have `dim` elements.
        let [product] = unsafe { dot_rows::<1, 8>(&x[..dim], [&y[..dim]]) };
        product
    }
}

lance_core::target_kernel! {
    #[target_features("neon", "fp16", "fhm")]
    #[candidate(pub(super) DOT_F16_BATCH_FHM: BatchKernel<f16>)]
    fn dot_batch_f16_fhm(query: &[f16], batch: &[f16], dimension: usize, output: &mut [f32]) {
        assert_batch_output_layout(query.len(), batch.len(), dimension, output.len());
        let (groups, tail) = output.as_chunks_mut::<TILE_ROWS>();
        let (tiles, remaining) = batch.split_at(groups.len() * TILE_ROWS * dimension);
        for (products, tile) in groups.iter_mut().zip(tiles.chunks_exact(TILE_ROWS * dimension)) {
            let rows = std::array::from_fn(|row| &tile[row * dimension..][..dimension]);
            // SAFETY: Layout validation ensures each row and query has dimension elements.
            *products = unsafe { dot_rows::<TILE_ROWS, 4>(query, rows) };
        }
        for (product, row) in tail.iter_mut().zip(remaining.chunks_exact(dimension)) {
            *product = dot_f16_fhm(query, row);
        }
    }
}

/// Dot products of `query` with each row, keeping `ACCUMULATORS` vectors of
/// four `f32` lanes per row in registers. Fewer than eight take several passes
/// to cover the 32 lanes.
///
/// # Safety
/// Each row has the same length as the query.
#[inline]
#[target_feature(enable = "neon", enable = "fp16", enable = "fhm")]
unsafe fn dot_rows<const ROWS: usize, const ACCUMULATORS: usize>(
    query: &[f16],
    rows: [&[f16]; ROWS],
) -> [f32; ROWS] {
    const {
        assert!(ROWS <= TILE_ROWS);
        assert!(ACCUMULATORS.is_multiple_of(2) && DOT_F16_LANES.is_multiple_of(4 * ACCUMULATORS));
    }
    let full = query.len() / DOT_F16_LANES * DOT_F16_LANES;
    let zero = vdupq_n_f32(0.0);

    let mut lane_sums = zero;
    for offset in (0..DOT_F16_LANES).step_by(4 * ACCUMULATORS) {
        let mut accumulators = [[zero; ACCUMULATORS]; ROWS];
        for i in (offset..full).step_by(DOT_F16_LANES) {
            for k in 0..ACCUMULATORS / 2 {
                // SAFETY: The eight lanes are within the 32-element query block.
                let x = unsafe { load_f16x8(query.as_ptr().add(i + 8 * k)) };
                for (row, sums) in rows.iter().zip(&mut accumulators) {
                    // SAFETY: The corresponding block exists in every row.
                    let y = unsafe { load_f16x8(row.as_ptr().add(i + 8 * k)) };
                    sums[2 * k] = vfmlalq_low_f16(sums[2 * k], x, y);
                    sums[2 * k + 1] = vfmlalq_high_f16(sums[2 * k + 1], x, y);
                }
            }
        }
        if full != 0 {
            for k in 0..ACCUMULATORS {
                lane_sums = fold4(lane_sums, accumulators.map(|sums| sums[k]));
            }
        }
    }

    // The pair kernel sums the tail separately, then adds the lanes to it.
    let mut tail_sums = zero;
    let (x_groups, x_rest) = query[full..].as_chunks::<4>();
    let tails = rows.map(|row| row[full..].as_chunks::<4>());
    for (i, x) in x_groups.iter().enumerate() {
        let x = load_f16x4(x);
        let products = tails.map(|(y, _)| vfmlalq_low_f16(zero, x, load_f16x4(&y[i])));
        tail_sums = fold4(tail_sums, products);
    }
    if !x_rest.is_empty() {
        let x = load_f16x4(&pad(x_rest));
        let products = tails.map(|(_, y)| vfmlalq_low_f16(zero, x, load_f16x4(&pad(y))));
        tail_sums = fold4(tail_sums, products);
    }

    let mut output = [0.0; TILE_ROWS];
    // SAFETY: `output` has room for four `f32`s.
    unsafe { vst1q_f32(output.as_mut_ptr(), vaddq_f32(tail_sums, lane_sums)) };
    std::array::from_fn(|row| output[row])
}

/// Adds the four lanes of each row's vector to that row's lane of `sums`, in
/// lane order. Transposing first folds all the rows at once.
#[inline]
#[target_feature(enable = "neon")]
fn fold4<const ROWS: usize>(sums: float32x4_t, rows: [float32x4_t; ROWS]) -> float32x4_t {
    let row = |i: usize| rows.get(i).copied().unwrap_or(vdupq_n_f32(0.0));
    let (even01, odd01) = (vtrn1q_f32(row(0), row(1)), vtrn2q_f32(row(0), row(1)));
    let (even23, odd23) = (vtrn1q_f32(row(2), row(3)), vtrn2q_f32(row(2), row(3)));
    let [even01, odd01, even23, odd23] =
        [even01, odd01, even23, odd23].map(|pairs| vreinterpretq_f64_f32(pairs));
    let sums = vaddq_f32(sums, vreinterpretq_f32_f64(vzip1q_f64(even01, even23)));
    let sums = vaddq_f32(sums, vreinterpretq_f32_f64(vzip1q_f64(odd01, odd23)));
    let sums = vaddq_f32(sums, vreinterpretq_f32_f64(vzip2q_f64(even01, even23)));
    vaddq_f32(sums, vreinterpretq_f32_f64(vzip2q_f64(odd01, odd23)))
}

/// # Safety
/// `ptr` is valid for reading eight `f16`s.
#[inline]
#[target_feature(enable = "neon", enable = "fp16")]
unsafe fn load_f16x8(ptr: *const f16) -> float16x8_t {
    // SAFETY: The caller guarantees eight readable values.
    vreinterpretq_f16_u16(unsafe { vld1q_u16(ptr.cast()) })
}

/// Loads four values into the low half, the one `FMLAL` reads.
#[inline]
#[target_feature(enable = "neon", enable = "fp16")]
fn load_f16x4(values: &[f16; 4]) -> float16x8_t {
    // SAFETY: `values` has four elements, and `f16` has the layout of `u16`.
    let low = unsafe { vld1_u16(values.as_ptr().cast()) };
    vreinterpretq_f16_u16(vcombine_u16(low, vdup_n_u16(0)))
}

/// The up to three values of `rest`, followed by zeros.
#[inline]
fn pad(rest: &[f16]) -> [f16; 4] {
    std::array::from_fn(|i| rest.get(i).copied().unwrap_or(f16::ZERO))
}
