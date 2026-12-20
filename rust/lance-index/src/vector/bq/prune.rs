// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! SIMD kernels for the RaBitQ top-k lower-bound pruning scan.
//!
//! Multi-bit IVF_RQ search gates the exact ex-code rerank with a per-row
//! distance lower bound: after the binary FastScan fills the per-row binary
//! inner products, every row of the partition is classified against the query
//! upper bound and the current top-k heap threshold, and only the survivors
//! (typically well under 1%) are reranked. The classification is the per-row
//! formula of `RabitDistCalculator::raw_query_lower_bound`:
//!
//! ```text
//! lower_bound = (binary_ip - 0.5 * sum_q) * scale_factor
//!             + add_factor_scale * (add_factor - add_factor_offset) + query_factor
//!             - error_factor * query_error
//! ```
//!
//! These kernels evaluate the formula and both comparisons for
//! [`PRUNE_LANES`] rows at a time, returning bit masks instead of values so
//! the caller can skip whole groups (the overwhelmingly common case) and run
//! the existing scalar rerank only for the surviving lanes.
//!
//! Correctness contract:
//!
//! - The lower bound is computed with exactly the operation order of the
//!   scalar helper — multiplies and adds, never FMA. A fused multiply-add
//!   rounds differently, which could prune a row the scalar code would have
//!   kept; with bit-identical lower bounds the masks reproduce the scalar
//!   `>=` decisions exactly, keeping heap contents and prune-stats counters
//!   unchanged.
//! - Comparisons use ordered-quiet GE predicates (`_CMP_GE_OQ`), matching
//!   scalar `>=`: a NaN lower bound is never pruned and falls through to the
//!   exact rerank.
//! - The heap threshold may be a stale snapshot (it only ever tightens); the
//!   caller re-checks surviving lanes against live values, so a stale
//!   threshold can only over-select survivors, never wrongly prune.

use lance_core::utils::cpu::Kernel;

/// Rows classified per kernel invocation.
pub const PRUNE_LANES: usize = 16;

/// Per-query constants of the lower-bound formula, mirroring
/// `RabitDistCalculator::raw_query_lower_bound` term by term.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScaledLowerBoundTerms {
    /// `0.5 * sum_q`, subtracted from the binary inner product.
    pub half_sum_q: f32,
    /// Scales the stored centroid correction for dot queries; one for L2.
    pub add_factor_scale: f32,
    /// Removes the constant one from dot factors before projection scaling.
    pub add_factor_offset: f32,
    pub query_factor: f32,
    pub query_error: f32,
}

/// Classify [`PRUNE_LANES`] rows against the pruning bounds.
///
/// Arguments are the per-row binary inner products, scale factors, add
/// factors, and error factors, followed by the formula constants, the query
/// upper bound, and the heap threshold (`None` while the heap is not full,
/// which disables the heap mask).
///
/// Returns `(pruned_upper_bound, pruned_heap)` masks: bit `i` of
/// `pruned_upper_bound` is set when `lower_bound[i] >= upper_bound`, and bit
/// `i` of `pruned_heap` is set when the row is not already pruned by the
/// upper bound and `lower_bound[i] >= heap_threshold`. Surviving rows are the
/// zero bits of the OR of both masks.
///
/// The formula constants are passed by reference because `Kernel::call`
/// only takes by-value parameters of types lance-core names.
pub(crate) type ScaledPruneMaskFn = unsafe fn(
    &[f32; PRUNE_LANES],
    &[f32; PRUNE_LANES],
    &[f32; PRUNE_LANES],
    &[f32; PRUNE_LANES],
    &ScaledLowerBoundTerms,
    f32,
    Option<f32>,
) -> (u16, u16);

lance_core::dispatch! {
    static SCALED_PRUNE_MASKS: Dispatch<ScaledPruneMaskFn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[x86::PRUNE_MASKS_AVX512, x86::PRUNE_MASKS_AVX2, PRUNE_MASKS_PORTABLE]
        }
        // On little-endian aarch64 the arithmetic auto-vectorizes, but the
        // 16-lane comparison and bit-mask packing lowers to scalar
        // fcmp/csel/orr chains.
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            &[aarch64::PRUNE_MASKS_NEON, PRUNE_MASKS_PORTABLE]
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        )))]
        {
            &[PRUNE_MASKS_PORTABLE]
        }
    };
}

/// The prune-mask kernel for the running CPU; the caller can keep it for
/// per-partition use.
pub(crate) fn scaled_prune_mask_kernel() -> Kernel<ScaledPruneMaskFn> {
    SCALED_PRUNE_MASKS.get()
}

pub(crate) type DequantU16Fn = unsafe fn(&[u16], f32, f32, &mut [f32]);
pub(crate) type DequantU32Fn = unsafe fn(&[u32], f32, f32, &mut [f32]);

lance_core::dispatch! {
    static DEQUANT_U16: Dispatch<DequantU16Fn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[x86::DEQUANT_U16_AVX512, x86::DEQUANT_U16_AVX2, DEQUANT_U16_PORTABLE]
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            &[DEQUANT_U16_PORTABLE]
        }
    };
}

lance_core::dispatch! {
    static DEQUANT_U32: Dispatch<DequantU32Fn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[x86::DEQUANT_U32_AVX512, DEQUANT_U32_PORTABLE]
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            &[DEQUANT_U32_PORTABLE]
        }
    };
}

#[inline]
pub(crate) fn dequant_u16_to_f32(src: &[u16], range: f32, sum_min: f32, dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    DEQUANT_U16.get().call(src, range, sum_min, dst);
}

#[inline]
pub(crate) fn dequant_u32_to_f32(src: &[u32], range: f32, sum_min: f32, dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    DEQUANT_U32.get().call(src, range, sum_min, dst);
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(DEQUANT_U16_PORTABLE: DequantU16Fn)]
    fn dequant_u16_portable(src: &[u16], range: f32, sum_min: f32, dst: &mut [f32]) {
        for (out, &q) in dst.iter_mut().zip(src.iter()) {
            *out = (q as f32) * range + sum_min;
        }
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(DEQUANT_U32_PORTABLE: DequantU32Fn)]
    fn dequant_u32_portable(src: &[u32], range: f32, sum_min: f32, dst: &mut [f32]) {
        for (out, &q) in dst.iter_mut().zip(src.iter()) {
            *out = (q as f32) * range + sum_min;
        }
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(PRUNE_MASKS_PORTABLE: ScaledPruneMaskFn)]
    /// Portable implementation; also the reference for the SIMD kernels.
    fn prune_masks_portable(
        dists: &[f32; PRUNE_LANES],
        scale_factors: &[f32; PRUNE_LANES],
        add_factors: &[f32; PRUNE_LANES],
        error_factors: &[f32; PRUNE_LANES],
        terms: &ScaledLowerBoundTerms,
        upper_bound: f32,
        heap_threshold: Option<f32>,
    ) -> (u16, u16) {
        let mut lower_bounds = [0.0f32; PRUNE_LANES];
        for lane in 0..PRUNE_LANES {
            lower_bounds[lane] = ((dists[lane] - terms.half_sum_q) * scale_factors[lane]
                + terms.add_factor_scale * (add_factors[lane] - terms.add_factor_offset)
                + terms.query_factor)
                - error_factors[lane] * terms.query_error;
        }
        let mut pruned_upper_bound = 0u16;
        for (lane, lower_bound) in lower_bounds.iter().enumerate() {
            pruned_upper_bound |= u16::from(*lower_bound >= upper_bound) << lane;
        }
        let mut pruned_heap = 0u16;
        if let Some(threshold) = heap_threshold {
            for (lane, lower_bound) in lower_bounds.iter().enumerate() {
                pruned_heap |= u16::from(*lower_bound >= threshold) << lane;
            }
            pruned_heap &= !pruned_upper_bound;
        }
        (pruned_upper_bound, pruned_heap)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{
        DequantU16Fn, DequantU32Fn, PRUNE_LANES, ScaledLowerBoundTerms, ScaledPruneMaskFn,
    };
    use std::arch::x86_64::*;

    /// Lower bounds for 8 lanes with the scalar operation order (no FMA).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx")]
    fn lower_bounds_avx(
        dists: __m256,
        scale_factors: __m256,
        add_factors: __m256,
        error_factors: __m256,
        half_sum_q: __m256,
        add_factor_scale: __m256,
        add_factor_offset: __m256,
        query_factor: __m256,
        query_error: __m256,
    ) -> __m256 {
        let binary_distance = _mm256_add_ps(
            _mm256_add_ps(
                _mm256_mul_ps(_mm256_sub_ps(dists, half_sum_q), scale_factors),
                _mm256_mul_ps(
                    add_factor_scale,
                    _mm256_sub_ps(add_factors, add_factor_offset),
                ),
            ),
            query_factor,
        );
        _mm256_sub_ps(binary_distance, _mm256_mul_ps(error_factors, query_error))
    }

    #[inline]
    #[target_feature(enable = "avx")]
    fn ge_mask_avx(lower_bounds_lo: __m256, lower_bounds_hi: __m256, bound: f32) -> u16 {
        let bound = _mm256_set1_ps(bound);
        let lo = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(lower_bounds_lo, bound));
        let hi = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(lower_bounds_hi, bound));
        (lo | (hi << 8)) as u16
    }

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) PRUNE_MASKS_AVX2: ScaledPruneMaskFn)]
        fn prune_masks_avx2(
            dists: &[f32; PRUNE_LANES],
            scale_factors: &[f32; PRUNE_LANES],
            add_factors: &[f32; PRUNE_LANES],
            error_factors: &[f32; PRUNE_LANES],
            terms: &ScaledLowerBoundTerms,
            upper_bound: f32,
            heap_threshold: Option<f32>,
        ) -> (u16, u16) {
            let half_sum_q = _mm256_set1_ps(terms.half_sum_q);
            let query_factor = _mm256_set1_ps(terms.query_factor);
            let query_error = _mm256_set1_ps(terms.query_error);
            // SAFETY: the array references guarantee 16 readable floats each.
            let lower_bounds_lo = unsafe {
                lower_bounds_avx(
                    _mm256_loadu_ps(dists.as_ptr()),
                    _mm256_loadu_ps(scale_factors.as_ptr()),
                    _mm256_loadu_ps(add_factors.as_ptr()),
                    _mm256_loadu_ps(error_factors.as_ptr()),
                    half_sum_q,
                    _mm256_set1_ps(terms.add_factor_scale),
                    _mm256_set1_ps(terms.add_factor_offset),
                    query_factor,
                    query_error,
                )
            };
            // SAFETY: each array contains 16 floats, so its second eight-float
            // half is readable. This function enables AVX2 for the AVX helper.
            let lower_bounds_hi = unsafe {
                lower_bounds_avx(
                    _mm256_loadu_ps(dists.as_ptr().add(8)),
                    _mm256_loadu_ps(scale_factors.as_ptr().add(8)),
                    _mm256_loadu_ps(add_factors.as_ptr().add(8)),
                    _mm256_loadu_ps(error_factors.as_ptr().add(8)),
                    half_sum_q,
                    _mm256_set1_ps(terms.add_factor_scale),
                    _mm256_set1_ps(terms.add_factor_offset),
                    query_factor,
                    query_error,
                )
            };
            let pruned_upper_bound = ge_mask_avx(lower_bounds_lo, lower_bounds_hi, upper_bound);
            let pruned_heap = match heap_threshold {
                Some(threshold) => {
                    ge_mask_avx(lower_bounds_lo, lower_bounds_hi, threshold) & !pruned_upper_bound
                }
                None => 0,
            };
            (pruned_upper_bound, pruned_heap)
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx512f")]
        #[candidate(pub(super) PRUNE_MASKS_AVX512: ScaledPruneMaskFn)]
        fn prune_masks_avx512(
            dists: &[f32; PRUNE_LANES],
            scale_factors: &[f32; PRUNE_LANES],
            add_factors: &[f32; PRUNE_LANES],
            error_factors: &[f32; PRUNE_LANES],
            terms: &ScaledLowerBoundTerms,
            upper_bound: f32,
            heap_threshold: Option<f32>,
        ) -> (u16, u16) {
            // SAFETY: the array references guarantee 16 readable floats each.
            let (dists, scale_factors, add_factors, error_factors) = unsafe {
                (
                    _mm512_loadu_ps(dists.as_ptr()),
                    _mm512_loadu_ps(scale_factors.as_ptr()),
                    _mm512_loadu_ps(add_factors.as_ptr()),
                    _mm512_loadu_ps(error_factors.as_ptr()),
                )
            };
            let binary_distance = _mm512_add_ps(
                _mm512_add_ps(
                    _mm512_mul_ps(
                        _mm512_sub_ps(dists, _mm512_set1_ps(terms.half_sum_q)),
                        scale_factors,
                    ),
                    _mm512_mul_ps(
                        _mm512_set1_ps(terms.add_factor_scale),
                        _mm512_sub_ps(add_factors, _mm512_set1_ps(terms.add_factor_offset)),
                    ),
                ),
                _mm512_set1_ps(terms.query_factor),
            );
            let lower_bounds = _mm512_sub_ps(
                binary_distance,
                _mm512_mul_ps(error_factors, _mm512_set1_ps(terms.query_error)),
            );
            let pruned_upper_bound =
                _mm512_cmp_ps_mask::<_CMP_GE_OQ>(lower_bounds, _mm512_set1_ps(upper_bound));
            let pruned_heap = match heap_threshold {
                Some(threshold) => {
                    _mm512_cmp_ps_mask::<_CMP_GE_OQ>(lower_bounds, _mm512_set1_ps(threshold))
                        & !pruned_upper_bound
                }
                None => 0,
            };
            (pruned_upper_bound, pruned_heap)
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx512f")]
        #[candidate(pub(super) DEQUANT_U16_AVX512: DequantU16Fn)]
        /// Bit-exact `u16 -> f32` affine dequantization (`mul` + `add`, no FMA).
        fn dequant_u16_avx512(src: &[u16], range: f32, sum_min: f32, dst: &mut [f32]) {
            let n = src.len().min(dst.len());
            let vr = _mm512_set1_ps(range);
            let vs = _mm512_set1_ps(sum_min);
            let mut i = 0;
            while i + 16 <= n {
                // SAFETY: n is bounded by both slice lengths and the loop leaves
                // 16 elements for these unaligned loads and exclusive stores.
                unsafe {
                    let raw = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
                    let f = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(raw));
                    let out = _mm512_add_ps(_mm512_mul_ps(f, vr), vs);
                    _mm512_storeu_ps(dst.as_mut_ptr().add(i), out);
                }
                i += 16;
            }
            while i < n {
                dst[i] = (src[i] as f32) * range + sum_min;
                i += 1;
            }
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) DEQUANT_U16_AVX2: DequantU16Fn)]
        /// Bit-exact `u16 -> f32` affine dequantization (`mul` + `add`, no FMA).
        fn dequant_u16_avx2(src: &[u16], range: f32, sum_min: f32, dst: &mut [f32]) {
            let n = src.len().min(dst.len());
            let vr = _mm256_set1_ps(range);
            let vs = _mm256_set1_ps(sum_min);
            let mut i = 0;
            while i + 8 <= n {
                // SAFETY: n is bounded by both slice lengths and the loop leaves
                // 8 elements for these unaligned loads and exclusive stores.
                unsafe {
                    let raw = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
                    let f = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(raw));
                    let out = _mm256_add_ps(_mm256_mul_ps(f, vr), vs);
                    _mm256_storeu_ps(dst.as_mut_ptr().add(i), out);
                }
                i += 8;
            }
            while i < n {
                dst[i] = (src[i] as f32) * range + sum_min;
                i += 1;
            }
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx512f")]
        #[candidate(pub(super) DEQUANT_U32_AVX512: DequantU32Fn)]
        /// Bit-exact `u32 -> f32` affine dequantization (`mul` + `add`, no FMA).
        fn dequant_u32_avx512(src: &[u32], range: f32, sum_min: f32, dst: &mut [f32]) {
            let n = src.len().min(dst.len());
            let vr = _mm512_set1_ps(range);
            let vs = _mm512_set1_ps(sum_min);
            let mut i = 0;
            while i + 16 <= n {
                // SAFETY: n is bounded by both slice lengths and the loop leaves
                // 16 elements for these unaligned loads and exclusive stores.
                unsafe {
                    let raw = _mm512_loadu_si512(src.as_ptr().add(i) as *const __m512i);
                    let f = _mm512_cvtepu32_ps(raw);
                    let out = _mm512_add_ps(_mm512_mul_ps(f, vr), vs);
                    _mm512_storeu_ps(dst.as_mut_ptr().add(i), out);
                }
                i += 16;
            }
            while i < n {
                dst[i] = (src[i] as f32) * range + sum_min;
                i += 1;
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod aarch64 {
    use super::{PRUNE_LANES, ScaledLowerBoundTerms, ScaledPruneMaskFn};
    use std::arch::aarch64::*;

    /// Lower bounds for 4 lanes with the scalar operation order (no FMA).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    fn lower_bounds_neon(
        dists: float32x4_t,
        scale_factors: float32x4_t,
        add_factors: float32x4_t,
        error_factors: float32x4_t,
        half_sum_q: float32x4_t,
        add_factor_scale: float32x4_t,
        add_factor_offset: float32x4_t,
        query_factor: float32x4_t,
        query_error: float32x4_t,
    ) -> float32x4_t {
        let binary_distance = vaddq_f32(
            vaddq_f32(
                vmulq_f32(vsubq_f32(dists, half_sum_q), scale_factors),
                vmulq_f32(add_factor_scale, vsubq_f32(add_factors, add_factor_offset)),
            ),
            query_factor,
        );
        vsubq_f32(binary_distance, vmulq_f32(error_factors, query_error))
    }

    /// Ordered-quiet `>=` bitmask over 16 lanes matching scalar `>=`
    /// (`NaN` lanes clear).
    #[inline]
    #[target_feature(enable = "neon")]
    fn ge_mask_neon(
        lb0: float32x4_t,
        lb1: float32x4_t,
        lb2: float32x4_t,
        lb3: float32x4_t,
        bound: float32x4_t,
        weights_lo: uint16x8_t,
        weights_hi: uint16x8_t,
    ) -> u16 {
        let m01 = vuzp1q_u16(
            vreinterpretq_u16_u32(vcgeq_f32(lb0, bound)),
            vreinterpretq_u16_u32(vcgeq_f32(lb1, bound)),
        );
        let m23 = vuzp1q_u16(
            vreinterpretq_u16_u32(vcgeq_f32(lb2, bound)),
            vreinterpretq_u16_u32(vcgeq_f32(lb3, bound)),
        );
        vaddvq_u16(vorrq_u16(
            vandq_u16(m01, weights_lo),
            vandq_u16(m23, weights_hi),
        ))
    }

    lance_core::target_kernel! {
        #[target_features("neon")]
        #[candidate(pub(super) PRUNE_MASKS_NEON: ScaledPruneMaskFn)]
        fn prune_masks_neon(
            dists: &[f32; PRUNE_LANES],
            scale_factors: &[f32; PRUNE_LANES],
            add_factors: &[f32; PRUNE_LANES],
            error_factors: &[f32; PRUNE_LANES],
            terms: &ScaledLowerBoundTerms,
            upper_bound: f32,
            heap_threshold: Option<f32>,
        ) -> (u16, u16) {
            const WEIGHTS_LO: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
            const WEIGHTS_HI: [u16; 8] = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768];

            let half_sum_q = vdupq_n_f32(terms.half_sum_q);
            let add_factor_scale = vdupq_n_f32(terms.add_factor_scale);
            let add_factor_offset = vdupq_n_f32(terms.add_factor_offset);
            let query_factor = vdupq_n_f32(terms.query_factor);
            let query_error = vdupq_n_f32(terms.query_error);

            // SAFETY: each array reference guarantees 16 readable floats, so
            // all four 4-float chunks are in bounds.
            let (lb0, lb1, lb2, lb3) = unsafe {
                (
                    lower_bounds_neon(
                        vld1q_f32(dists.as_ptr()),
                        vld1q_f32(scale_factors.as_ptr()),
                        vld1q_f32(add_factors.as_ptr()),
                        vld1q_f32(error_factors.as_ptr()),
                        half_sum_q,
                        add_factor_scale,
                        add_factor_offset,
                        query_factor,
                        query_error,
                    ),
                    lower_bounds_neon(
                        vld1q_f32(dists.as_ptr().add(4)),
                        vld1q_f32(scale_factors.as_ptr().add(4)),
                        vld1q_f32(add_factors.as_ptr().add(4)),
                        vld1q_f32(error_factors.as_ptr().add(4)),
                        half_sum_q,
                        add_factor_scale,
                        add_factor_offset,
                        query_factor,
                        query_error,
                    ),
                    lower_bounds_neon(
                        vld1q_f32(dists.as_ptr().add(8)),
                        vld1q_f32(scale_factors.as_ptr().add(8)),
                        vld1q_f32(add_factors.as_ptr().add(8)),
                        vld1q_f32(error_factors.as_ptr().add(8)),
                        half_sum_q,
                        add_factor_scale,
                        add_factor_offset,
                        query_factor,
                        query_error,
                    ),
                    lower_bounds_neon(
                        vld1q_f32(dists.as_ptr().add(12)),
                        vld1q_f32(scale_factors.as_ptr().add(12)),
                        vld1q_f32(add_factors.as_ptr().add(12)),
                        vld1q_f32(error_factors.as_ptr().add(12)),
                        half_sum_q,
                        add_factor_scale,
                        add_factor_offset,
                        query_factor,
                        query_error,
                    ),
                )
            };
            // SAFETY: WEIGHTS_LO and WEIGHTS_HI each contain 8 readable u16s.
            let (weights_lo, weights_hi) = unsafe {
                (
                    vld1q_u16(WEIGHTS_LO.as_ptr()),
                    vld1q_u16(WEIGHTS_HI.as_ptr()),
                )
            };
            let pruned_upper_bound = ge_mask_neon(
                lb0,
                lb1,
                lb2,
                lb3,
                vdupq_n_f32(upper_bound),
                weights_lo,
                weights_hi,
            );
            let pruned_heap = match heap_threshold {
                Some(threshold) => {
                    ge_mask_neon(
                        lb0,
                        lb1,
                        lb2,
                        lb3,
                        vdupq_n_f32(threshold),
                        weights_lo,
                        weights_hi,
                    ) & !pruned_upper_bound
                }
                None => 0,
            };
            (pruned_upper_bound, pruned_heap)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    fn available_kernels() -> impl Iterator<Item = (&'static str, Kernel<ScaledPruneMaskFn>)> {
        SCALED_PRUNE_MASKS
            .candidates()
            .iter()
            .filter_map(|candidate| Some((candidate.name(), candidate.kernel()?)))
    }

    /// Per-lane reference mirroring `raw_query_lower_bound` and the scalar
    /// pruning checks of the top-k scan.
    fn reference_masks(
        dists: &[f32; PRUNE_LANES],
        scale_factors: &[f32; PRUNE_LANES],
        add_factors: &[f32; PRUNE_LANES],
        error_factors: &[f32; PRUNE_LANES],
        terms: ScaledLowerBoundTerms,
        upper_bound: f32,
        heap_threshold: Option<f32>,
    ) -> (u16, u16) {
        let mut pruned_upper_bound = 0u16;
        let mut pruned_heap = 0u16;
        for lane in 0..PRUNE_LANES {
            let lower_bound = (dists[lane] - terms.half_sum_q) * scale_factors[lane]
                + terms.add_factor_scale * (add_factors[lane] - terms.add_factor_offset)
                + terms.query_factor
                - error_factors[lane] * terms.query_error;
            if lower_bound >= upper_bound {
                pruned_upper_bound |= 1 << lane;
            } else if heap_threshold.is_some_and(|threshold| lower_bound >= threshold) {
                pruned_heap |= 1 << lane;
            }
        }
        (pruned_upper_bound, pruned_heap)
    }

    #[allow(clippy::too_many_arguments)]
    fn assert_kernels_match_reference(
        dists: &[f32; PRUNE_LANES],
        scale_factors: &[f32; PRUNE_LANES],
        add_factors: &[f32; PRUNE_LANES],
        error_factors: &[f32; PRUNE_LANES],
        terms: ScaledLowerBoundTerms,
        upper_bound: f32,
        heap_threshold: Option<f32>,
        case: &str,
    ) {
        let expected = reference_masks(
            dists,
            scale_factors,
            add_factors,
            error_factors,
            terms,
            upper_bound,
            heap_threshold,
        );
        for (name, kernel) in available_kernels() {
            let actual = kernel.call(
                dists,
                scale_factors,
                add_factors,
                error_factors,
                &terms,
                upper_bound,
                heap_threshold,
            );
            assert_eq!(
                actual, expected,
                "kernel={name} case={case}: masks {actual:04x?} != {expected:04x?}"
            );
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn test_prune_masks_selects_neon_on_aarch64() {
        assert_eq!(SCALED_PRUNE_MASKS.selected().name(), "prune_masks_neon");
        assert!(std::ptr::fn_addr_eq(
            scaled_prune_mask_kernel().as_fn(),
            aarch64::PRUNE_MASKS_NEON.kernel().unwrap().as_fn(),
        ));
    }

    #[test]
    fn test_prune_masks_edge_floats_lanes_and_no_fma() {
        // Every lane individually triggers upper-bound or heap pruning, so any
        // lane-order or bit-weight mistake fails immediately.
        let identity_terms = ScaledLowerBoundTerms {
            half_sum_q: 0.0,
            add_factor_scale: 1.0,
            add_factor_offset: 0.0,
            query_factor: 0.0,
            query_error: 0.0,
        };
        let ones = [1.0f32; PRUNE_LANES];
        let zeros = [0.0f32; PRUNE_LANES];
        for lane in 0..PRUNE_LANES {
            let mut dists = [-1.0f32; PRUNE_LANES];
            dists[lane] = 2.0;
            assert_eq!(
                reference_masks(
                    &dists,
                    &ones,
                    &zeros,
                    &zeros,
                    identity_terms,
                    2.0,
                    Some(0.0)
                ),
                (1u16 << lane, 0)
            );
            assert_kernels_match_reference(
                &dists,
                &ones,
                &zeros,
                &zeros,
                identity_terms,
                2.0,
                Some(0.0),
                &format!("single upper lane {lane}"),
            );

            dists[lane] = 0.0;
            assert_eq!(
                reference_masks(
                    &dists,
                    &ones,
                    &zeros,
                    &zeros,
                    identity_terms,
                    2.0,
                    Some(0.0)
                ),
                (0, 1u16 << lane)
            );
            assert_kernels_match_reference(
                &dists,
                &ones,
                &zeros,
                &zeros,
                identity_terms,
                2.0,
                Some(0.0),
                &format!("single heap lane {lane}"),
            );
        }

        // Special IEEE 754 values: quiet/negative/signaling NaN, ±Inf, ±0.0,
        // subnormals, and extreme finite values.
        let special: [f32; PRUNE_LANES] = [
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7f80_0001), // signaling NaN
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            f32::from_bits(1),           // smallest positive subnormal
            f32::from_bits(0x8000_0001), // smallest negative subnormal
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            -1.0,
            1.0,
        ];
        for (upper_bound, heap_threshold) in [
            (0.0, Some(-0.0)),
            (-0.0, Some(0.0)),
            (f32::from_bits(1), Some(0.0)),
            (f32::MAX, Some(f32::MIN)),
            (f32::INFINITY, Some(f32::NEG_INFINITY)),
            (f32::NAN, Some(f32::NAN)),
            (0.0, None),
        ] {
            assert_kernels_match_reference(
                &special,
                &ones,
                &zeros,
                &zeros,
                identity_terms,
                upper_bound,
                heap_threshold,
                &format!("special ub={upper_bound} thr={heap_threshold:?}"),
            );
        }
        // Check `Inf - Inf` NaN via error term and NaN via `add_factors`.
        let mut add_factors = zeros;
        add_factors[3] = f32::NAN;
        let mut error_factors = zeros;
        error_factors[4] = f32::INFINITY;
        assert_kernels_match_reference(
            &special,
            &ones,
            &add_factors,
            &error_factors,
            ScaledLowerBoundTerms {
                half_sum_q: 0.0,
                add_factor_scale: 1.0,
                add_factor_offset: 0.0,
                query_factor: 0.0,
                query_error: 1.0,
            },
            0.0,
            Some(-1.0),
            "inf-inf and nan add_factor",
        );

        // No-FMA discriminators: `(1 + eps) * (1 - eps)` rounds to `1.0` in
        // IEEE 754 `mul` + `add`/`sub`, whereas FMA preserves `-eps^2 < 0.0`.
        let a = 1.0f32 + f32::EPSILON;
        let b = 1.0f32 - f32::EPSILON;
        let fma_cases = [
            (
                "mul_add_binary",
                [a; PRUNE_LANES],
                [b; PRUNE_LANES],
                ones,
                zeros,
                ScaledLowerBoundTerms {
                    half_sum_q: 0.0,
                    add_factor_scale: -1.0,
                    add_factor_offset: 0.0,
                    query_factor: 0.0,
                    query_error: 0.0,
                },
            ),
            (
                "mul_add_offset",
                [-1.0; PRUNE_LANES],
                ones,
                [a; PRUNE_LANES],
                zeros,
                ScaledLowerBoundTerms {
                    half_sum_q: 0.0,
                    add_factor_scale: b,
                    add_factor_offset: 0.0,
                    query_factor: 0.0,
                    query_error: 0.0,
                },
            ),
            (
                "mul_sub_error",
                zeros,
                zeros,
                zeros,
                [-a; PRUNE_LANES],
                ScaledLowerBoundTerms {
                    half_sum_q: 0.0,
                    add_factor_scale: 0.0,
                    add_factor_offset: 0.0,
                    query_factor: -1.0,
                    query_error: b,
                },
            ),
        ];
        for (name, dists, scale, add, err, terms) in fma_cases {
            assert_kernels_match_reference(
                &dists,
                &scale,
                &add,
                &err,
                terms,
                0.0,
                Some(-1.0),
                name,
            );
            let (ub, heap) = prune_masks_portable(&dists, &scale, &add, &err, &terms, 0.0, None);
            assert_eq!((ub, heap), (u16::MAX, 0), "{name}");
        }
    }

    #[rstest::rstest]
    fn test_centered_dot_factor_keeps_constant(#[values(-1e8, 1e8)] add_factor_scale: f32) {
        for (name, kernel) in available_kernels() {
            let masks = kernel.call(
                &[0.0; PRUNE_LANES],
                &[0.0; PRUNE_LANES],
                &[1.0; PRUNE_LANES],
                &[0.0; PRUNE_LANES],
                &ScaledLowerBoundTerms {
                    half_sum_q: 0.0,
                    add_factor_scale,
                    add_factor_offset: 1.0,
                    query_factor: 1.0 - 6.4e-7,
                    query_error: 0.0,
                },
                0.5,
                Some(0.5),
            );
            assert_eq!(masks, (u16::MAX, 0), "kernel={name}");
        }
    }

    #[test]
    fn test_prune_masks_match_reference_on_random_inputs() {
        let mut rng = SmallRng::seed_from_u64(42);
        for round in 0..200 {
            let mut dists = [0.0f32; PRUNE_LANES];
            let mut scale_factors = [0.0f32; PRUNE_LANES];
            let mut add_factors = [0.0f32; PRUNE_LANES];
            let mut error_factors = [0.0f32; PRUNE_LANES];
            for lane in 0..PRUNE_LANES {
                dists[lane] = rng.random_range(-100.0f32..100.0);
                scale_factors[lane] = rng.random_range(-2.0f32..2.0);
                add_factors[lane] = rng.random_range(-10.0f32..10.0);
                error_factors[lane] = rng.random_range(0.0f32..5.0);
            }
            let terms = ScaledLowerBoundTerms {
                half_sum_q: rng.random_range(-50.0f32..50.0),
                add_factor_scale: rng.random_range(-3.0f32..3.0),
                add_factor_offset: rng.random_range(-1.0f32..1.0),
                query_factor: rng.random_range(-10.0f32..10.0),
                query_error: rng.random_range(0.0f32..2.0),
            };
            let upper_bound = rng.random_range(-50.0f32..50.0);
            let heap_threshold = if round % 3 == 0 {
                None
            } else {
                Some(rng.random_range(-50.0f32..50.0))
            };
            assert_kernels_match_reference(
                &dists,
                &scale_factors,
                &add_factors,
                &error_factors,
                terms,
                upper_bound,
                heap_threshold,
                &format!("random round {round}"),
            );
        }
    }

    #[test]
    fn test_prune_masks_exact_boundaries() {
        // With scale=1, err=0, half_sum_q=0, query_factor=0 the lower bound
        // is the input itself, so bounds can be placed exactly on lanes.
        let dists: [f32; PRUNE_LANES] = std::array::from_fn(|lane| lane as f32);
        let scale_factors = [1.0f32; PRUNE_LANES];
        let add_factors = [0.0f32; PRUNE_LANES];
        let error_factors = [0.0f32; PRUNE_LANES];
        let terms = ScaledLowerBoundTerms {
            half_sum_q: 0.0,
            add_factor_scale: 1.0,
            add_factor_offset: 0.0,
            query_factor: 0.0,
            query_error: 1.0,
        };
        // Equality must prune (scalar uses `>=`): lanes 3.. hit the upper
        // bound, lanes 1..3 hit only the heap threshold.
        let (pruned_upper_bound, pruned_heap) = prune_masks_portable(
            &dists,
            &scale_factors,
            &add_factors,
            &error_factors,
            &terms,
            3.0,
            Some(1.0),
        );
        assert_eq!(pruned_upper_bound, 0xfff8);
        assert_eq!(pruned_heap, 0x0006);
        assert_kernels_match_reference(
            &dists,
            &scale_factors,
            &add_factors,
            &error_factors,
            terms,
            3.0,
            Some(1.0),
            "exact boundaries",
        );
        // No heap threshold: only the upper-bound mask is set.
        assert_kernels_match_reference(
            &dists,
            &scale_factors,
            &add_factors,
            &error_factors,
            terms,
            3.0,
            None,
            "no heap threshold",
        );
    }

    #[test]
    fn test_prune_masks_nan_and_infinity_semantics() {
        let mut dists = [0.0f32; PRUNE_LANES];
        dists[0] = f32::NAN;
        dists[1] = f32::INFINITY;
        dists[2] = f32::NEG_INFINITY;
        dists[3] = 1.0;
        let mut scale_factors = [1.0f32; PRUNE_LANES];
        scale_factors[4] = f32::NAN;
        let add_factors = [0.0f32; PRUNE_LANES];
        let mut error_factors = [0.0f32; PRUNE_LANES];
        error_factors[5] = f32::INFINITY;
        let terms = ScaledLowerBoundTerms {
            half_sum_q: 0.0,
            add_factor_scale: 1.0,
            add_factor_offset: 0.0,
            query_factor: 0.0,
            query_error: 1.0,
        };
        for (upper_bound, heap_threshold) in [
            (0.5, Some(0.0)),
            (f32::INFINITY, Some(f32::NEG_INFINITY)),
            (f32::NAN, Some(f32::NAN)),
            (0.5, None),
        ] {
            assert_kernels_match_reference(
                &dists,
                &scale_factors,
                &add_factors,
                &error_factors,
                terms,
                upper_bound,
                heap_threshold,
                &format!("special values ub={upper_bound} thr={heap_threshold:?}"),
            );
        }
        // NaN lower bounds (lane 0 via a NaN binary inner product, lane 4 via
        // a NaN scale factor) must never be pruned by either mask.
        let (pruned_upper_bound, pruned_heap) = prune_masks_portable(
            &dists,
            &scale_factors,
            &add_factors,
            &error_factors,
            &terms,
            0.5,
            Some(0.0),
        );
        assert_eq!(pruned_upper_bound & 0b1_0001, 0);
        assert_eq!(pruned_heap & 0b1_0001, 0);
    }

    #[test]
    fn test_dequant_kernels_match_portable_bit_for_bit() {
        let mut rng = SmallRng::seed_from_u64(0xdead_beef);
        for len in [0, 1, 7, 8, 15, 16, 31, 32, 64, 255, 256] {
            let src_u16: Vec<u16> = (0..len).map(|_| rng.random()).collect();
            let src_u32: Vec<u32> = (0..len)
                .map(|i| {
                    if i % 11 == 0 {
                        u32::MAX - (i as u32)
                    } else {
                        rng.random()
                    }
                })
                .collect();
            let range = 0.013_725_49f32;
            let sum_min = -42.125f32;

            let mut expected_u16 = vec![0.0f32; len];
            dequant_u16_portable(&src_u16, range, sum_min, &mut expected_u16);
            for candidate in DEQUANT_U16.candidates() {
                if let Some(kernel) = candidate.kernel() {
                    let mut actual = vec![0.0f32; len];
                    kernel.call(&src_u16, range, sum_min, &mut actual);
                    for (idx, (a, e)) in actual.iter().zip(expected_u16.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            e.to_bits(),
                            "u16 kernel {} len={} idx={}",
                            candidate.name(),
                            len,
                            idx
                        );
                    }
                }
            }

            let mut expected_u32 = vec![0.0f32; len];
            dequant_u32_portable(&src_u32, range, sum_min, &mut expected_u32);
            for candidate in DEQUANT_U32.candidates() {
                if let Some(kernel) = candidate.kernel() {
                    let mut actual = vec![0.0f32; len];
                    kernel.call(&src_u32, range, sum_min, &mut actual);
                    for (idx, (a, e)) in actual.iter().zip(expected_u32.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            e.to_bits(),
                            "u32 kernel {} len={} idx={}",
                            candidate.name(),
                            len,
                            idx
                        );
                    }
                }
            }
        }
    }
}
