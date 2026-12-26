// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! SIMD kernels for quantizing the RaBitQ FastScan distance table.
//!
//! Once per (query, probed partition) the `dim * 4`-entry `f32` distance
//! table is quantized into `u8` (fast/normal approx modes) or `u16`
//! (accurate mode) FastScan LUT entries: a min/max pass over the table
//! followed by an affine quantize-and-narrow pass. Both passes are branchy
//! in scalar form, so they get the same runtime-dispatch treatment as
//! [`super::ex_dot`]: explicit AVX-512/AVX2 kernels on x86_64, explicit NEON
//! kernels on little-endian aarch64 (NEON is part of the aarch64 baseline),
//! and a portable fold elsewhere.
//!
//! Table values are sums of rotated-query components: always finite, never
//! NaN, so lanewise IEEE `min`/`max` matches `total_cmp` ordering. The only
//! divergence is the sign of zero, which callers cannot observe: `d - qmin`
//! and the `qmin == qmax` early-out are arithmetically identical either way.
//!
//! Quantization rounds half-to-even so that the scalar fallback and the SIMD
//! kernels agree bit-exactly. All paths round with fixed-mode rounding,
//! independent of the dynamic MXCSR rounding mode native code may have
//! installed: the SIMD kernels use the converts' static rounding and the
//! scalar path (also the SIMD tails) rounds via `f32::floor` rather than
//! `f32::round_ties_even`, which can lower to an MXCSR-honoring instruction on
//! x86. Relative to the pre-SIMD implementation (`f32::round`,
//! half-away-from-zero) this can move a LUT entry by 1 on exact .5 ties, which
//! is within the table's inherent quantization error.

use std::mem::MaybeUninit;

use super::storage::SEGMENT_NUM_CODES;

type MinMaxFn = unsafe fn(&[f32]) -> (f32, f32);
/// Writes `round_ties_even((value - qmin) * factor)` per value; the slices
/// must have equal lengths.
type QuantizeU8Fn = unsafe fn(&[f32], f32, f32, &mut [MaybeUninit<u8>]);
type QuantizeU16Fn = unsafe fn(&[f32], f32, f32, &mut [MaybeUninit<u16>]);

/// How the caller reconstructs binary inner-product distances from the
/// FastScan accumulator sums computed against the quantized LUT.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DistTableDequant {
    /// Reconstruct each distance with the affine map
    /// `q_sum * ((qmax - qmin) / SCALE) + num_tables * qmin`. Returned whenever
    /// that map is finite, including a zero/sub-resolution range — then the
    /// LUT is zeroed and every distance collapses to the constant
    /// `num_tables * qmin`.
    Affine { qmin: f32, qmax: f32 },
    /// The affine bounds or reconstruction can overflow f32, including
    /// after rounding the LUT step. The LUT is zeroed and the caller must
    /// compute exact distances directly from the f32 table.
    Exact,
}

/// Quantize `dist_table` into `u8` FastScan LUT entries in the caller-owned
/// scratch buffer, returning how the caller must dequantize the FastScan
/// sums (see [`DistTableDequant`]). `dist_table` must be non-empty and all
/// values finite.
pub fn quantize_dist_table_into(
    dist_table: &[f32],
    quantized_dist_table: &mut Vec<u8>,
) -> DistTableDequant {
    debug_assert!(!dist_table.is_empty(), "dist table must be non-empty");
    let (qmin, qmax) = min_max(dist_table);
    if dequant_overflows(dist_table.len(), qmin, qmax, u8::MAX.into()) {
        // The caller's affine reconstruction would be non-finite; it computes
        // exact distances and ignores the LUT, but keep the buffer valid.
        quantized_dist_table.clear();
        quantized_dist_table.resize(dist_table.len(), 0);
        return DistTableDequant::Exact;
    }
    let factor = u8::MAX as f32 / (qmax - qmin);
    if !factor.is_finite() {
        // Zero or sub-u8-resolution range (e.g. an all-zeros query): the LUT
        // carries no information, but the finite affine map sends every sum
        // to the constant `num_tables * qmin`.
        quantized_dist_table.clear();
        quantized_dist_table.resize(dist_table.len(), 0);
        return DistTableDequant::Affine { qmin, qmax };
    }
    quantized_dist_table.clear();
    quantized_dist_table.reserve(dist_table.len());
    quantize_u8(
        dist_table,
        qmin,
        factor,
        &mut quantized_dist_table.spare_capacity_mut()[..dist_table.len()],
    );
    // SAFETY: the kernel initialized every element in the reserved range.
    unsafe {
        quantized_dist_table.set_len(dist_table.len());
    }
    DistTableDequant::Affine { qmin, qmax }
}

/// `u16` variant of [`quantize_dist_table_into`] for the accurate approx
/// mode.
pub fn quantize_dist_table_u16_into(
    dist_table: &[f32],
    quantized_dist_table: &mut Vec<u16>,
) -> DistTableDequant {
    debug_assert!(!dist_table.is_empty(), "dist table must be non-empty");
    let (qmin, qmax) = min_max(dist_table);
    if dequant_overflows(dist_table.len(), qmin, qmax, u16::MAX) {
        quantized_dist_table.clear();
        quantized_dist_table.resize(dist_table.len(), 0);
        return DistTableDequant::Exact;
    }
    let factor = u16::MAX as f32 / (qmax - qmin);
    if !factor.is_finite() {
        quantized_dist_table.clear();
        quantized_dist_table.resize(dist_table.len(), 0);
        return DistTableDequant::Affine { qmin, qmax };
    }
    quantized_dist_table.clear();
    quantized_dist_table.reserve(dist_table.len());
    quantize_u16(
        dist_table,
        qmin,
        factor,
        &mut quantized_dist_table.spare_capacity_mut()[..dist_table.len()],
    );
    // SAFETY: the kernel initialized every element in the reserved range.
    unsafe {
        quantized_dist_table.set_len(dist_table.len());
    }
    DistTableDequant::Affine { qmin, qmax }
}

/// Check both the unquantized bounds and the largest reconstructed sum.
/// FastScan rounds the step to f32 before multiplying by the integer sum.
/// Cancelling `max_code` algebraically misses overflow when the step rounds up.
fn dequant_overflows(table_len: usize, qmin: f32, qmax: f32, max_code: u16) -> bool {
    let num_tables = table_len / SEGMENT_NUM_CODES;
    let max_sum = (num_tables as u128 * u128::from(max_code)) as f32;
    let num_tables = num_tables as f32;
    let sum_min = num_tables * qmin;
    let range = qmax - qmin;
    let step = range / f32::from(max_code);
    !sum_min.is_finite()
        || !(num_tables * qmax).is_finite()
        || !(num_tables * range).is_finite()
        || !(max_sum * step + sum_min).is_finite()
}

lance_core::dispatch! {
    static MIN_MAX: Dispatch<MinMaxFn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[x86::MIN_MAX_AVX512, x86::MIN_MAX_AVX2, MIN_MAX_FOLD]
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            &[aarch64::MIN_MAX_NEON, MIN_MAX_FOLD]
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        )))]
        {
            &[MIN_MAX_FOLD]
        }
    };
}

lance_core::dispatch! {
    static QUANTIZE_U8: Dispatch<QuantizeU8Fn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[x86::QUANTIZE_U8_AVX512, x86::QUANTIZE_U8_AVX2, QUANTIZE_U8_SCALAR]
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            &[aarch64::QUANTIZE_U8_NEON, QUANTIZE_U8_SCALAR]
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        )))]
        {
            &[QUANTIZE_U8_SCALAR]
        }
    };
}

lance_core::dispatch! {
    static QUANTIZE_U16: Dispatch<QuantizeU16Fn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[x86::QUANTIZE_U16_AVX512, x86::QUANTIZE_U16_AVX2, QUANTIZE_U16_SCALAR]
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            &[aarch64::QUANTIZE_U16_NEON, QUANTIZE_U16_SCALAR]
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        )))]
        {
            &[QUANTIZE_U16_SCALAR]
        }
    };
}

fn min_max(values: &[f32]) -> (f32, f32) {
    MIN_MAX.get().call(values)
}

fn quantize_u8(values: &[f32], qmin: f32, factor: f32, out: &mut [MaybeUninit<u8>]) {
    QUANTIZE_U8.get().call(values, qmin, factor, out)
}

fn quantize_u16(values: &[f32], qmin: f32, factor: f32, out: &mut [MaybeUninit<u16>]) {
    QUANTIZE_U16.get().call(values, qmin, factor, out)
}

const FOLD_LANES: usize = 16;

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(MIN_MAX_FOLD: MinMaxFn)]
    /// Portable 16-lane min/max fold; the scalar fallback and the aarch64 path.
    /// The `if` comparisons (rather than `f32::min`/`max`, which carry NaN
    /// bookkeeping) lower to lanewise min/max instructions on targets with
    /// baseline SIMD.
    fn min_max_fold(values: &[f32]) -> (f32, f32) {
        let mut mins = [f32::INFINITY; FOLD_LANES];
        let mut maxs = [f32::NEG_INFINITY; FOLD_LANES];
        let (chunks, remainder) = values.as_chunks::<FOLD_LANES>();
        for chunk in chunks {
            for (i, &v) in chunk.iter().enumerate() {
                mins[i] = if v < mins[i] { v } else { mins[i] };
                maxs[i] = if v > maxs[i] { v } else { maxs[i] };
            }
        }
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for v in mins {
            min = if v < min { v } else { min };
        }
        for v in maxs {
            max = if v > max { v } else { max };
        }
        for &v in remainder {
            min = if v < min { v } else { min };
            max = if v > max { v } else { max };
        }
        (min, max)
    }
}

/// Round `x` to the nearest integer, ties to even — the same rule the SIMD
/// converts use — with fixed-mode operations only, so the result never
/// depends on the dynamic rounding mode native code may have installed.
///
/// On x86, `f32::round_ties_even` can lower to an MXCSR-honoring instruction
/// (outside an SSE4.1 context), and on aarch64 it can lower to `frintx`,
/// which honors `FPCR.RMode` — breaking parity with the NEON kernels'
/// fixed-mode `fcvtnu` on scalar tails. Building nearest-even from
/// `f32::floor` uses fixed-mode instructions (`frintm` on aarch64) on both.
/// `x` is a non-negative quantization product, so only the upward tie case is
/// reachable, but the form is correct for any finite `x` whose floor fits in
/// `i64`. Elsewhere the standard `round_ties_even` is kept.
#[inline(always)]
fn round_ties_even_fixed(x: f32) -> f32 {
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    ))]
    {
        let lower = x.floor();
        let frac = x - lower;
        let round_up = frac > 0.5 || (frac == 0.5 && (lower as i64 & 1) != 0);
        lower + f32::from(round_up)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )))]
    {
        x.round_ties_even()
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(QUANTIZE_U8_SCALAR: QuantizeU8Fn)]
    fn quantize_u8_scalar(values: &[f32], qmin: f32, factor: f32, out: &mut [MaybeUninit<u8>]) {
        debug_assert_eq!(values.len(), out.len());
        for (quantized, &d) in out.iter_mut().zip(values) {
            quantized.write(round_ties_even_fixed((d - qmin) * factor) as u8);
        }
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(QUANTIZE_U16_SCALAR: QuantizeU16Fn)]
    fn quantize_u16_scalar(values: &[f32], qmin: f32, factor: f32, out: &mut [MaybeUninit<u16>]) {
        debug_assert_eq!(values.len(), out.len());
        for (quantized, &d) in out.iter_mut().zip(values) {
            quantized.write(round_ties_even_fixed((d - qmin) * factor) as u16);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    use super::{MinMaxFn, QuantizeU8Fn, QuantizeU16Fn, quantize_u8_scalar, quantize_u16_scalar};

    lance_core::target_kernel! {
        #[target_features("avx512f")]
        #[candidate(pub(super) MIN_MAX_AVX512: MinMaxFn)]
        fn min_max_avx512(values: &[f32]) -> (f32, f32) {
            // Two accumulators per direction break the lanewise min/max latency
            // chain; they are reduced once at the end.
            let mut min0 = _mm512_set1_ps(f32::INFINITY);
            let mut min1 = min0;
            let mut max0 = _mm512_set1_ps(f32::NEG_INFINITY);
            let mut max1 = max0;
            let (chunks, remainder) = values.as_chunks::<32>();
            for chunk in chunks {
                // SAFETY: the chunk holds 32 consecutive floats.
                let (v0, v1) = unsafe {
                    (
                        _mm512_loadu_ps(chunk.as_ptr()),
                        _mm512_loadu_ps(chunk.as_ptr().add(16)),
                    )
                };
                min0 = _mm512_min_ps(min0, v0);
                max0 = _mm512_max_ps(max0, v0);
                min1 = _mm512_min_ps(min1, v1);
                max1 = _mm512_max_ps(max1, v1);
            }
            let mut min = _mm512_reduce_min_ps(_mm512_min_ps(min0, min1));
            let mut max = _mm512_reduce_max_ps(_mm512_max_ps(max0, max1));
            for &v in remainder {
                min = if v < min { v } else { min };
                max = if v > max { v } else { max };
            }
            (min, max)
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) MIN_MAX_AVX2: MinMaxFn)]
        fn min_max_avx2(values: &[f32]) -> (f32, f32) {
            let mut min0 = _mm256_set1_ps(f32::INFINITY);
            let mut min1 = min0;
            let mut max0 = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut max1 = max0;
            let (chunks, remainder) = values.as_chunks::<16>();
            for chunk in chunks {
                // SAFETY: the chunk holds 16 consecutive floats.
                let (v0, v1) = unsafe {
                    (
                        _mm256_loadu_ps(chunk.as_ptr()),
                        _mm256_loadu_ps(chunk.as_ptr().add(8)),
                    )
                };
                min0 = _mm256_min_ps(min0, v0);
                max0 = _mm256_max_ps(max0, v0);
                min1 = _mm256_min_ps(min1, v1);
                max1 = _mm256_max_ps(max1, v1);
            }
            let mut min = reduce_min_avx2(_mm256_min_ps(min0, min1));
            let mut max = reduce_max_avx2(_mm256_max_ps(max0, max1));
            for &v in remainder {
                min = if v < min { v } else { min };
                max = if v > max { v } else { max };
            }
            (min, max)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn reduce_min_avx2(v: __m256) -> f32 {
        let halves = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let pairs = _mm_min_ps(halves, _mm_movehl_ps(halves, halves));
        let single = _mm_min_ss(pairs, _mm_shuffle_ps::<0b01>(pairs, pairs));
        _mm_cvtss_f32(single)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn reduce_max_avx2(v: __m256) -> f32 {
        let halves = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let pairs = _mm_max_ps(halves, _mm_movehl_ps(halves, halves));
        let single = _mm_max_ss(pairs, _mm_shuffle_ps::<0b01>(pairs, pairs));
        _mm_cvtss_f32(single)
    }

    /// Load 16 floats and affine-quantize them into `i32` lanes, rounding to
    /// nearest-even with static rounding (`_MM_FROUND_TO_NEAREST_INT`) so the
    /// result does not depend on the dynamic MXCSR rounding mode and matches
    /// the scalar [`super::round_ties_even_fixed`].
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn quantize16_epi32(src: *const f32, min: __m512, factor: __m512) -> __m512i {
        // SAFETY: the caller guarantees 16 floats are readable at `src`.
        let v = unsafe { _mm512_loadu_ps(src) };
        let scaled = _mm512_mul_ps(_mm512_sub_ps(v, min), factor);
        _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(scaled)
    }

    lance_core::target_kernel! {
        #[target_features("avx512f")]
        #[candidate(pub(super) QUANTIZE_U8_AVX512: QuantizeU8Fn)]
        fn quantize_u8_avx512(
            values: &[f32],
            qmin: f32,
            factor: f32,
            out: &mut [MaybeUninit<u8>],
        ) {
            // A safe kernel writing through raw pointers, so the bound must
            // hold in release builds too.
            assert_eq!(values.len(), out.len());
            let min = _mm512_set1_ps(qmin);
            let factor_v = _mm512_set1_ps(factor);
            let full = values.len() - values.len() % 16;
            let src = values.as_ptr();
            let dst = out.as_mut_ptr().cast::<u8>();
            for i in (0..full).step_by(16) {
                // SAFETY: `i + 16 <= values.len() == out.len()`.
                unsafe {
                    let q = quantize16_epi32(src.add(i), min, factor_v);
                    // Unsigned-saturating i32 -> u8 narrow: lanes are in
                    // [0, 255] plus float epsilon, which saturation clips.
                    _mm_storeu_si128(dst.add(i).cast(), _mm512_cvtusepi32_epi8(q));
                }
            }
            quantize_u8_scalar(&values[full..], qmin, factor, &mut out[full..]);
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx512f")]
        #[candidate(pub(super) QUANTIZE_U16_AVX512: QuantizeU16Fn)]
        fn quantize_u16_avx512(
            values: &[f32],
            qmin: f32,
            factor: f32,
            out: &mut [MaybeUninit<u16>],
        ) {
            // A safe kernel writing through raw pointers, so the bound must
            // hold in release builds too.
            assert_eq!(values.len(), out.len());
            let min = _mm512_set1_ps(qmin);
            let factor_v = _mm512_set1_ps(factor);
            let full = values.len() - values.len() % 16;
            let src = values.as_ptr();
            let dst = out.as_mut_ptr().cast::<u16>();
            for i in (0..full).step_by(16) {
                // SAFETY: `i + 16 <= values.len() == out.len()`.
                unsafe {
                    let q = quantize16_epi32(src.add(i), min, factor_v);
                    _mm256_storeu_si256(dst.add(i).cast(), _mm512_cvtusepi32_epi16(q));
                }
            }
            quantize_u16_scalar(&values[full..], qmin, factor, &mut out[full..]);
        }
    }

    /// Load 8 floats and affine-quantize them into `i32` lanes. AVX2 has no
    /// embedded-rounding convert, so round to nearest-even explicitly with
    /// `_mm256_round_ps` (which ignores MXCSR); the subsequent convert then
    /// sees an integral value, so its dynamic rounding mode cannot change the
    /// result, keeping it bit-identical to the scalar
    /// [`super::round_ties_even_fixed`].
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn quantize8_epi32(src: *const f32, min: __m256, factor: __m256) -> __m256i {
        // SAFETY: the caller guarantees 8 floats are readable at `src`.
        let v = unsafe { _mm256_loadu_ps(src) };
        let scaled = _mm256_mul_ps(_mm256_sub_ps(v, min), factor);
        let rounded = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(scaled);
        _mm256_cvtps_epi32(rounded)
    }

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) QUANTIZE_U8_AVX2: QuantizeU8Fn)]
        fn quantize_u8_avx2(
            values: &[f32],
            qmin: f32,
            factor: f32,
            out: &mut [MaybeUninit<u8>],
        ) {
            // A safe kernel writing through raw pointers, so the bound must
            // hold in release builds too.
            assert_eq!(values.len(), out.len());
            let min = _mm256_set1_ps(qmin);
            let factor_v = _mm256_set1_ps(factor);
            // The 32->16 and 16->8 packs interleave the two 128-bit lanes; this
            // permutation of 32-bit groups restores natural order.
            let restore = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            let full = values.len() - values.len() % 32;
            let src = values.as_ptr();
            let dst = out.as_mut_ptr().cast::<u8>();
            for i in (0..full).step_by(32) {
                // SAFETY: `i + 32 <= values.len() == out.len()`.
                unsafe {
                    let q0 = quantize8_epi32(src.add(i), min, factor_v);
                    let q1 = quantize8_epi32(src.add(i + 8), min, factor_v);
                    let q2 = quantize8_epi32(src.add(i + 16), min, factor_v);
                    let q3 = quantize8_epi32(src.add(i + 24), min, factor_v);
                    // Unsigned-saturating i32 -> u16 -> u8 narrows: lanes are in
                    // [0, 255] plus float epsilon, which saturation clips.
                    let lo = _mm256_packus_epi32(q0, q1);
                    let hi = _mm256_packus_epi32(q2, q3);
                    let bytes = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(lo, hi), restore);
                    _mm256_storeu_si256(dst.add(i).cast(), bytes);
                }
            }
            quantize_u8_scalar(&values[full..], qmin, factor, &mut out[full..]);
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) QUANTIZE_U16_AVX2: QuantizeU16Fn)]
        fn quantize_u16_avx2(
            values: &[f32],
            qmin: f32,
            factor: f32,
            out: &mut [MaybeUninit<u16>],
        ) {
            // A safe kernel writing through raw pointers, so the bound must
            // hold in release builds too.
            assert_eq!(values.len(), out.len());
            let min = _mm256_set1_ps(qmin);
            let factor_v = _mm256_set1_ps(factor);
            let full = values.len() - values.len() % 16;
            let src = values.as_ptr();
            let dst = out.as_mut_ptr().cast::<u16>();
            for i in (0..full).step_by(16) {
                // SAFETY: `i + 16 <= values.len() == out.len()`.
                unsafe {
                    let q0 = quantize8_epi32(src.add(i), min, factor_v);
                    let q1 = quantize8_epi32(src.add(i + 8), min, factor_v);
                    // The pack interleaves the 128-bit lanes as
                    // [q0_lo, q1_lo, q0_hi, q1_hi]; the 64-bit-lane permute
                    // restores [q0_lo, q0_hi, q1_lo, q1_hi].
                    let packed = _mm256_packus_epi32(q0, q1);
                    let words = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
                    _mm256_storeu_si256(dst.add(i).cast(), words);
                }
            }
            quantize_u16_scalar(&values[full..], qmin, factor, &mut out[full..]);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod aarch64 {
    use std::arch::aarch64::*;
    use std::mem::MaybeUninit;

    use super::{MinMaxFn, QuantizeU8Fn, QuantizeU16Fn, quantize_u8_scalar, quantize_u16_scalar};

    lance_core::target_kernel! {
        #[target_features("neon")]
        #[candidate(pub(super) MIN_MAX_NEON: MinMaxFn)]
        fn min_max_neon(values: &[f32]) -> (f32, f32) {
            // Four independent accumulators per direction hide the
            // fminnm/fmaxnm latency chain; they are reduced once at the end.
            let mut min0 = vdupq_n_f32(f32::INFINITY);
            let mut min1 = min0;
            let mut min2 = min0;
            let mut min3 = min0;
            let mut max0 = vdupq_n_f32(f32::NEG_INFINITY);
            let mut max1 = max0;
            let mut max2 = max0;
            let mut max3 = max0;
            let (chunks, remainder) = values.as_chunks::<16>();
            for chunk in chunks {
                let p = chunk.as_ptr();
                // SAFETY: the chunk holds 16 consecutive floats.
                let (v0, v1, v2, v3) = unsafe {
                    (
                        vld1q_f32(p),
                        vld1q_f32(p.add(4)),
                        vld1q_f32(p.add(8)),
                        vld1q_f32(p.add(12)),
                    )
                };
                min0 = vminnmq_f32(min0, v0);
                max0 = vmaxnmq_f32(max0, v0);
                min1 = vminnmq_f32(min1, v1);
                max1 = vmaxnmq_f32(max1, v1);
                min2 = vminnmq_f32(min2, v2);
                max2 = vmaxnmq_f32(max2, v2);
                min3 = vminnmq_f32(min3, v3);
                max3 = vmaxnmq_f32(max3, v3);
            }
            let min01 = vminnmq_f32(min0, min1);
            let min23 = vminnmq_f32(min2, min3);
            let max01 = vmaxnmq_f32(max0, max1);
            let max23 = vmaxnmq_f32(max2, max3);
            let mut min = vminnmvq_f32(vminnmq_f32(min01, min23));
            let mut max = vmaxnmvq_f32(vmaxnmq_f32(max01, max23));
            for &v in remainder {
                min = if v < min { v } else { min };
                max = if v > max { v } else { max };
            }
            (min, max)
        }
    }

    /// Load 4 floats and affine-quantize them into `u32` lanes using static
    /// round-to-nearest-even (`fcvtnu`), independent of the dynamic FPCR
    /// rounding mode. Separate `vsubq_f32` and `vmulq_f32` match the scalar
    /// `(d - qmin) * factor` evaluation order without FMA contraction.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn quantize4_u32(src: *const f32, min: float32x4_t, factor: float32x4_t) -> uint32x4_t {
        // SAFETY: the caller guarantees 4 floats are readable at `src`.
        let v = unsafe { vld1q_f32(src) };
        let scaled = vmulq_f32(vsubq_f32(v, min), factor);
        vcvtnq_u32_f32(scaled)
    }

    lance_core::target_kernel! {
        #[target_features("neon")]
        #[candidate(pub(super) QUANTIZE_U8_NEON: QuantizeU8Fn)]
        fn quantize_u8_neon(
            values: &[f32],
            qmin: f32,
            factor: f32,
            out: &mut [MaybeUninit<u8>],
        ) {
            // A safe kernel writing through raw pointers, so the bound must
            // hold in release builds too.
            assert_eq!(values.len(), out.len());
            let min = vdupq_n_f32(qmin);
            let factor_v = vdupq_n_f32(factor);
            let full = values.len() - values.len() % 16;
            let src = values.as_ptr();
            let dst = out.as_mut_ptr().cast::<u8>();
            for i in (0..full).step_by(16) {
                // SAFETY: `i + 16 <= values.len() == out.len()`.
                unsafe {
                    let q0 = quantize4_u32(src.add(i), min, factor_v);
                    let q1 = quantize4_u32(src.add(i + 4), min, factor_v);
                    let q2 = quantize4_u32(src.add(i + 8), min, factor_v);
                    let q3 = quantize4_u32(src.add(i + 12), min, factor_v);
                    // Unsigned-saturating u32 -> u16 -> u8 narrows match `as u8`.
                    let lo = vcombine_u16(vqmovn_u32(q0), vqmovn_u32(q1));
                    let hi = vcombine_u16(vqmovn_u32(q2), vqmovn_u32(q3));
                    vst1q_u8(dst.add(i), vcombine_u8(vqmovn_u16(lo), vqmovn_u16(hi)));
                }
            }
            quantize_u8_scalar(&values[full..], qmin, factor, &mut out[full..]);
        }
    }

    lance_core::target_kernel! {
        #[target_features("neon")]
        #[candidate(pub(super) QUANTIZE_U16_NEON: QuantizeU16Fn)]
        fn quantize_u16_neon(
            values: &[f32],
            qmin: f32,
            factor: f32,
            out: &mut [MaybeUninit<u16>],
        ) {
            // A safe kernel writing through raw pointers, so the bound must
            // hold in release builds too.
            assert_eq!(values.len(), out.len());
            let min = vdupq_n_f32(qmin);
            let factor_v = vdupq_n_f32(factor);
            let full = values.len() - values.len() % 16;
            let src = values.as_ptr();
            let dst = out.as_mut_ptr().cast::<u16>();
            for i in (0..full).step_by(16) {
                // SAFETY: `i + 16 <= values.len() == out.len()`.
                unsafe {
                    let q0 = quantize4_u32(src.add(i), min, factor_v);
                    let q1 = quantize4_u32(src.add(i + 4), min, factor_v);
                    let q2 = quantize4_u32(src.add(i + 8), min, factor_v);
                    let q3 = quantize4_u32(src.add(i + 12), min, factor_v);
                    vst1q_u16(dst.add(i), vcombine_u16(vqmovn_u32(q0), vqmovn_u32(q1)));
                    vst1q_u16(dst.add(i + 8), vcombine_u16(vqmovn_u32(q2), vqmovn_u32(q3)));
                }
            }
            quantize_u16_scalar(&values[full..], qmin, factor, &mut out[full..]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_core::utils::cpu::Kernel;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};
    use rstest::rstest;

    /// Straightforward scalar reference implementing the documented
    /// semantics: `total_cmp` min/max plus nearest-even rounding.
    fn reference_min_max(values: &[f32]) -> (f32, f32) {
        let min = values
            .iter()
            .copied()
            .min_by(|a, b| a.total_cmp(b))
            .unwrap();
        let max = values
            .iter()
            .copied()
            .max_by(|a, b| a.total_cmp(b))
            .unwrap();
        (min, max)
    }

    fn reference_u8(values: &[f32]) -> (DistTableDequant, Vec<u8>) {
        let (qmin, qmax) = reference_min_max(values);
        if dequant_overflows(values.len(), qmin, qmax, u8::MAX.into()) {
            return (DistTableDequant::Exact, vec![0; values.len()]);
        }
        let factor = u8::MAX as f32 / (qmax - qmin);
        if !factor.is_finite() {
            return (
                DistTableDequant::Affine { qmin, qmax },
                vec![0; values.len()],
            );
        }
        let quantized = values
            .iter()
            .map(|&d| ((d - qmin) * factor).round_ties_even() as u8)
            .collect();
        (DistTableDequant::Affine { qmin, qmax }, quantized)
    }

    fn reference_u16(values: &[f32]) -> (DistTableDequant, Vec<u16>) {
        let (qmin, qmax) = reference_min_max(values);
        if dequant_overflows(values.len(), qmin, qmax, u16::MAX) {
            return (DistTableDequant::Exact, vec![0; values.len()]);
        }
        let factor = u16::MAX as f32 / (qmax - qmin);
        if !factor.is_finite() {
            return (
                DistTableDequant::Affine { qmin, qmax },
                vec![0; values.len()],
            );
        }
        let quantized = values
            .iter()
            .map(|&d| ((d - qmin) * factor).round_ties_even() as u16)
            .collect();
        (DistTableDequant::Affine { qmin, qmax }, quantized)
    }

    /// Host-supported kernels, one tuple per tier: the three operations list
    /// the same tiers in the same order.
    fn available_kernels() -> impl Iterator<
        Item = (
            &'static str,
            Kernel<MinMaxFn>,
            Kernel<QuantizeU8Fn>,
            Kernel<QuantizeU16Fn>,
        ),
    > {
        let (min_max, quantize_u8, quantize_u16) = (
            MIN_MAX.candidates(),
            QUANTIZE_U8.candidates(),
            QUANTIZE_U16.candidates(),
        );
        assert_eq!(min_max.len(), quantize_u8.len());
        assert_eq!(min_max.len(), quantize_u16.len());
        min_max
            .iter()
            .zip(quantize_u8)
            .zip(quantize_u16)
            .filter_map(|((min_max, quantize_u8), quantize_u16)| {
                assert_eq!(min_max.features(), quantize_u8.features());
                assert_eq!(min_max.features(), quantize_u16.features());
                Some((
                    min_max.name(),
                    min_max.kernel()?,
                    quantize_u8.kernel()?,
                    quantize_u16.kernel()?,
                ))
            })
    }

    /// Every available kernel must agree bit-exactly with the reference on
    /// the given input.
    fn check_against_reference(values: &[f32]) {
        let (expected_dequant_u8, expected_u8) = reference_u8(values);
        let (expected_dequant_u16, expected_u16) = reference_u16(values);
        let (expected_min, expected_max) = reference_min_max(values);

        for (name, min_max_fn, quantize_u8_fn, quantize_u16_fn) in available_kernels() {
            let (qmin, qmax) = min_max_fn.call(values);
            assert_eq!(
                (qmin, qmax),
                (expected_min, expected_max),
                "kernel={name} len={}",
                values.len()
            );

            // The quantize kernels are only invoked on the populated path, so
            // mirror that guard before exercising them directly.
            let factor_u8 = u8::MAX as f32 / (qmax - qmin);
            if expected_dequant_u8 != DistTableDequant::Exact && factor_u8.is_finite() {
                let mut out_u8 = Vec::with_capacity(values.len());
                quantize_u8_fn.call(
                    values,
                    qmin,
                    factor_u8,
                    &mut out_u8.spare_capacity_mut()[..values.len()],
                );
                // SAFETY: the kernel initialized every element.
                unsafe { out_u8.set_len(values.len()) };
                assert_eq!(out_u8, expected_u8, "kernel={name} len={}", values.len());
            }

            let factor_u16 = u16::MAX as f32 / (qmax - qmin);
            if expected_dequant_u16 != DistTableDequant::Exact && factor_u16.is_finite() {
                let mut out_u16 = Vec::with_capacity(values.len());
                quantize_u16_fn.call(
                    values,
                    qmin,
                    factor_u16,
                    &mut out_u16.spare_capacity_mut()[..values.len()],
                );
                // SAFETY: the kernel initialized every element.
                unsafe { out_u16.set_len(values.len()) };
                assert_eq!(out_u16, expected_u16, "kernel={name} len={}", values.len());
            }
        }

        // The public entry points exercise the dispatched kernels, the
        // dequantization classification, and the scratch-buffer handling.
        let mut out_u8 = Vec::new();
        assert_eq!(
            quantize_dist_table_into(values, &mut out_u8),
            expected_dequant_u8,
            "len={}",
            values.len()
        );
        assert_eq!(out_u8, expected_u8, "len={}", values.len());
        let mut out_u16 = Vec::new();
        assert_eq!(
            quantize_dist_table_u16_into(values, &mut out_u16),
            expected_dequant_u16,
            "len={}",
            values.len()
        );
        assert_eq!(out_u16, expected_u16, "len={}", values.len());
    }

    #[rstest]
    fn test_quantize_matches_reference(
        #[values(1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 100, 6144, 6160)] len: usize,
        #[values(1.0, 1e-3, 1e4)] scale: f32,
    ) {
        let mut rng = SmallRng::seed_from_u64(42 + len as u64);
        let values = (0..len)
            .map(|_| rng.random_range(-scale..scale))
            .collect::<Vec<_>>();
        check_against_reference(&values);
    }

    /// Integer tables with range 510 (resp. 131070) make `factor` exactly
    /// 0.5, so odd values land on exact .5 ties; all kernels must round them
    /// to even and agree with each other.
    #[test]
    fn test_exact_half_ties_round_to_even() {
        let values = (0..=510).map(|v| v as f32).collect::<Vec<_>>();
        check_against_reference(&values);
        let mut quantized = Vec::new();
        assert_eq!(
            quantize_dist_table_into(&values, &mut quantized),
            DistTableDequant::Affine {
                qmin: 0.0,
                qmax: 510.0
            }
        );
        // Spot-check nearest-even: 0.5 -> 0, 1.5 -> 2, 127.5 -> 128,
        // 254.5 -> 254.
        assert_eq!(&quantized[..6], &[0, 0, 1, 2, 2, 2]);
        assert_eq!(quantized[255], 128);
        assert_eq!(quantized[509], 254);
        assert_eq!(quantized[510], 255);

        // Integers up to 131070 are exactly representable in f32.
        let values = (0..=510).map(|v| (v * 257) as f32).collect::<Vec<_>>();
        check_against_reference(&values);
        let mut quantized = Vec::new();
        assert_eq!(
            quantize_dist_table_u16_into(&values, &mut quantized),
            DistTableDequant::Affine {
                qmin: 0.0,
                qmax: 131070.0
            }
        );
        // value * 0.5 = 128.5 -> 128, 385.5 -> 386 under nearest-even.
        assert_eq!(&quantized[..4], &[0, 128, 257, 386]);
        assert_eq!(quantized[510], u16::MAX);
    }

    #[test]
    fn test_negative_and_mixed_sign_values() {
        let mut rng = SmallRng::seed_from_u64(7);
        let values = (0..1000)
            .map(|_| rng.random_range(-100.0f32..-1.0))
            .collect::<Vec<_>>();
        check_against_reference(&values);
        let values = (0..999)
            .map(|i| (i as f32 - 499.5) * 0.75)
            .collect::<Vec<_>>();
        check_against_reference(&values);
    }

    #[rstest]
    fn test_all_equal_input_zeroes_table(#[values(0.0, -7.25, 3.5)] value: f32) {
        let values = vec![value; 100];
        check_against_reference(&values);
        // Zero range: a zeroed LUT plus the finite affine map (every sum maps
        // to `num_tables * value`).
        let expected = DistTableDequant::Affine {
            qmin: value,
            qmax: value,
        };
        let mut quantized = vec![1u8; 5];
        assert_eq!(quantize_dist_table_into(&values, &mut quantized), expected);
        assert_eq!(quantized, vec![0; 100]);
        let mut quantized = vec![1u16; 5];
        assert_eq!(
            quantize_dist_table_u16_into(&values, &mut quantized),
            expected
        );
        assert_eq!(quantized, vec![0; 100]);
    }

    /// A finite sub-resolution range zeroes the LUT but still dequantizes
    /// with the finite affine map (`Affine`), whereas a range whose
    /// `num_tables`-scaled reconstruction overflows must signal `Exact` so the
    /// caller computes exact distances instead of `0 * inf = NaN`.
    #[test]
    fn test_degenerate_range_classification() {
        // factor = 255 / 1e-38 overflows to +inf, but the reconstruction
        // (num_tables * {0, 1e-38}) stays finite -> Affine, zeroed LUT.
        let mut tiny_range = vec![0.0f32; 32];
        tiny_range[1] = 1e-38;
        // num_tables * (2e38 - (-2e38)) overflows f32 -> Exact.
        let mut huge_range = vec![0.0f32; 32];
        huge_range[0] = -2e38;
        huge_range[1] = 2e38;
        // factor = 65535 / 1e-35 overflows only in the u16 variant; the u8
        // variant still quantizes normally.
        let mut u16_only = vec![0.0f32; 32];
        u16_only[1] = 1e-35;

        for values in [&tiny_range, &huge_range, &u16_only] {
            check_against_reference(values);
        }
        let mut quantized_u8 = Vec::new();
        assert_eq!(
            quantize_dist_table_into(&tiny_range, &mut quantized_u8),
            DistTableDequant::Affine {
                qmin: 0.0,
                qmax: 1e-38
            }
        );
        assert_eq!(quantized_u8, vec![0; 32]);
        assert_eq!(
            quantize_dist_table_into(&huge_range, &mut quantized_u8),
            DistTableDequant::Exact
        );
        assert_eq!(quantized_u8, vec![0; 32]);
        let mut quantized_u16 = Vec::new();
        assert_eq!(
            quantize_dist_table_u16_into(&u16_only, &mut quantized_u16),
            DistTableDequant::Affine {
                qmin: 0.0,
                qmax: 1e-35
            }
        );
        assert_eq!(quantized_u16, vec![0; 32]);
        assert_eq!(
            quantize_dist_table_into(&u16_only, &mut quantized_u8),
            DistTableDequant::Affine {
                qmin: 0.0,
                qmax: 1e-35
            }
        );
        assert_eq!(quantized_u8[1], u8::MAX);
    }

    #[test]
    fn test_rounded_lut_step_overflow_is_scale_dependent() {
        // Two maximum entries sum to f32::MAX. Only the u16 step rounds
        // high enough to overflow when multiplied by the maximum code sum.
        let qmax = f32::MAX / 2.0;
        let values = [0.0, qmax].repeat(SEGMENT_NUM_CODES);
        let mut u8_table = Vec::new();
        let mut u16_table = Vec::new();
        assert_eq!(
            quantize_dist_table_into(&values, &mut u8_table),
            DistTableDequant::Affine { qmin: 0.0, qmax }
        );
        assert_eq!(u8_table, [0, u8::MAX].repeat(SEGMENT_NUM_CODES));
        assert_eq!(
            quantize_dist_table_u16_into(&values, &mut u16_table),
            DistTableDequant::Exact
        );
        assert_eq!(u16_table, vec![0; values.len()]);
    }

    /// `-0.0 == 0.0` must keep taking the zero-range path (zeroed LUT,
    /// `Affine`) even though SIMD min/max may pick either sign for the
    /// extremes.
    #[test]
    fn test_signed_zero_mix_zeroes_table() {
        let mut values = vec![0.0f32; 64];
        values.iter_mut().step_by(2).for_each(|v| *v = -0.0);
        let mut quantized = Vec::new();
        match quantize_dist_table_into(&values, &mut quantized) {
            DistTableDequant::Affine { qmin, qmax } => assert_eq!(qmin, qmax),
            other => panic!("expected Affine, got {other:?}"),
        }
        assert_eq!(quantized, vec![0; 64]);
    }

    /// Every quantizer — scalar, AVX2, AVX-512, including the SIMD kernels'
    /// scalar tails — must round with fixed nearest-even, independent of the
    /// dynamic MXCSR rounding mode. Run each with MXCSR forced to
    /// round-toward-zero and require it still matches the nearest-even
    /// reference (computed under the default mode). `factor == 0.5` puts odd
    /// integers on exact .5 ties, where truncation (1.5 -> 1) and nearest-even
    /// (1.5 -> 2) disagree, so a path that honored MXCSR would fail. The
    /// length (511) is deliberately not a multiple of the SIMD step so the
    /// kernels' scalar tails are exercised too.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[allow(deprecated)] // _mm_getcsr/_mm_setcsr: no stable non-asm replacement.
    fn test_quantize_rounding_ignores_mxcsr() {
        use std::arch::x86_64::{_MM_ROUND_MASK, _MM_ROUND_TOWARD_ZERO, _mm_getcsr, _mm_setcsr};

        let values = (0..=510).map(|v| v as f32).collect::<Vec<_>>();
        // Computed under the default (nearest-even) rounding mode.
        let (_, expected_u8) = reference_u8(&values);
        let (_, expected_u16) = reference_u16(&values);
        let factor_u8 = u8::MAX as f32 / 510.0;
        let factor_u16 = u16::MAX as f32 / 510.0;

        for (name, _, quantize_u8_fn, quantize_u16_fn) in available_kernels() {
            let mut out_u8 = Vec::with_capacity(values.len());
            let mut out_u16 = Vec::with_capacity(values.len());
            // SAFETY: SSE is baseline on x86_64. MXCSR is restored before any
            // assertion so a failure cannot leak the truncating mode.
            let saved = unsafe { _mm_getcsr() };
            // SAFETY: both quantizers fill values.len() output slots before
            // set_len exposes them. MXCSR is restored before any assertion,
            // and SSE is part of the x86_64 baseline.
            unsafe {
                _mm_setcsr((saved & !_MM_ROUND_MASK) | _MM_ROUND_TOWARD_ZERO);
                quantize_u8_fn.call(
                    &values,
                    0.0,
                    factor_u8,
                    &mut out_u8.spare_capacity_mut()[..values.len()],
                );
                quantize_u16_fn.call(
                    &values,
                    0.0,
                    factor_u16,
                    &mut out_u16.spare_capacity_mut()[..values.len()],
                );
                _mm_setcsr(saved);
                out_u8.set_len(values.len());
                out_u16.set_len(values.len());
            }
            assert_eq!(out_u8, expected_u8, "kernel={name} under truncating MXCSR");
            assert_eq!(
                out_u16, expected_u16,
                "kernel={name} under truncating MXCSR"
            );
        }
    }

    /// The scratch buffer must be fully overwritten across reuses with
    /// different lengths.
    #[test]
    fn test_scratch_buffer_reuse() {
        let mut rng = SmallRng::seed_from_u64(11);
        let mut scratch_u8 = vec![7u8; 500];
        let mut scratch_u16 = vec![7u16; 500];
        for len in [48, 512, 16] {
            let values = (0..len)
                .map(|_| rng.random_range(-1.0f32..1.0))
                .collect::<Vec<_>>();
            quantize_dist_table_into(&values, &mut scratch_u8);
            assert_eq!(scratch_u8, reference_u8(&values).1);
            quantize_dist_table_u16_into(&values, &mut scratch_u16);
            assert_eq!(scratch_u16, reference_u16(&values).1);
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn test_aarch64_neon_dispatch_selected() {
        assert_eq!(MIN_MAX.selected().name(), aarch64::MIN_MAX_NEON.name());
        assert_eq!(
            QUANTIZE_U8.selected().name(),
            aarch64::QUANTIZE_U8_NEON.name()
        );
        assert_eq!(
            QUANTIZE_U16.selected().name(),
            aarch64::QUANTIZE_U16_NEON.name()
        );
    }

    /// Both the NEON body (`fcvtnu`) and the scalar tail (`floor`-based
    /// `round_ties_even_fixed`) must ignore `FPCR.RMode` so ties agree across
    /// SIMD and tail elements.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn test_aarch64_quantize_rounding_ignores_fpcr() {
        // Length 17 exercises one full 16-lane NEON block plus a 1-lane tail.
        let mut values = vec![3.0f32; 17];
        values[0] = 0.0;
        values[1] = 510.0;
        let (_, expected_u8) = reference_u8(&values);
        let (_, expected_u16) = reference_u16(&values);
        // Spot-check exact .5 ties: 3 * 0.5 = 1.5 -> 2; 3 * 128.5 = 385.5 -> 386.
        assert_eq!(expected_u8[2], 2);
        assert_eq!(expected_u8[16], 2);
        assert_eq!(expected_u16[2], 386);
        assert_eq!(expected_u16[16], 386);
        let factor_u8 = u8::MAX as f32 / 510.0;
        let factor_u16 = u16::MAX as f32 / 510.0;

        for (name, _, q8_fn, q16_fn) in available_kernels() {
            let mut out_u8: Vec<MaybeUninit<u8>> = expected_u8
                .iter()
                .map(|&v| MaybeUninit::new(v ^ 0xFF))
                .collect();
            let mut out_u16: Vec<MaybeUninit<u16>> = expected_u16
                .iter()
                .map(|&v| MaybeUninit::new(v ^ 0xFFFF))
                .collect();
            let saved: u64;
            // SAFETY: reading and restoring FPCR affects only the current
            // thread's FP rounding mode and is restored before any assertion.
            unsafe {
                std::arch::asm!(
                    "mrs {}, fpcr",
                    out(reg) saved,
                    options(nomem, nostack, preserves_flags),
                );
                let rtz = (saved & !(0b11 << 22)) | (0b11 << 22);
                std::arch::asm!(
                    "msr fpcr, {}",
                    in(reg) rtz,
                    options(nomem, nostack, preserves_flags),
                );
                q8_fn.call(&values, 0.0, factor_u8, &mut out_u8);
                q16_fn.call(&values, 0.0, factor_u16, &mut out_u16);
                std::arch::asm!(
                    "msr fpcr, {}",
                    in(reg) saved,
                    options(nomem, nostack, preserves_flags),
                );
            }
            // SAFETY: every slot was pre-initialized and overwritten.
            let got_u8: Vec<u8> = out_u8
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            // SAFETY: every slot was pre-initialized and overwritten.
            let got_u16: Vec<u16> = out_u16
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            assert_eq!(got_u8, expected_u8, "kernel={name} under RZ FPCR");
            assert_eq!(got_u16, expected_u16, "kernel={name} under RZ FPCR");
        }
    }

    /// Direct edge-case parity between the little-endian aarch64 NEON kernels
    /// and the portable fallback for contract-external inputs (empty slices,
    /// NaN, infinities, signed zeros, subnormals, negatives, out-of-range
    /// saturation, .5 ties, and non-FMA rounding boundaries) across all SIMD
    /// and tail lengths. Scoped to NEON because x86 AVX2 `minps` propagates NaN
    /// and `packusdw`/`packuswb` treat values above `i16::MAX` as negative.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn test_aarch64_neon_edge_case_parity() {
        let portable_min_max = MIN_MAX_FOLD.kernel().unwrap();
        let portable_u8 = QUANTIZE_U8_SCALAR.kernel().unwrap();
        let portable_u16 = QUANTIZE_U16_SCALAR.kernel().unwrap();
        let neon_min_max = aarch64::MIN_MAX_NEON.kernel().unwrap();
        let neon_u8 = aarch64::QUANTIZE_U8_NEON.kernel().unwrap();
        let neon_u16 = aarch64::QUANTIZE_U16_NEON.kernel().unwrap();

        let sub_pos = f32::from_bits(1);
        let sub_neg = -sub_pos;
        let special_values = [
            -0.0f32,
            0.0,
            -0.5,
            0.5,
            1.5,
            2.5,
            254.5,
            255.0,
            255.5,
            256.0,
            65534.5,
            65535.0,
            65535.5,
            65536.0,
            sub_neg,
            sub_pos,
            f32::MIN_POSITIVE,
            f32::MIN_POSITIVE / 2.0,
            -1e20,
            1e20,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ];

        // 1. min_max parity on empty, NaN, +/-Inf, signed-zero, and subnormals.
        assert_eq!(neon_min_max.call(&[]), portable_min_max.call(&[]));
        for len in [1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 512, 1536] {
            let all_nan = vec![f32::NAN; len];
            let (min, max) = neon_min_max.call(&all_nan);
            let (pmin, pmax) = portable_min_max.call(&all_nan);
            assert_eq!(
                (min.to_bits(), max.to_bits()),
                (pmin.to_bits(), pmax.to_bits()),
                "all_nan len={len}"
            );

            let with_nan: Vec<f32> = (0..len)
                .map(|i| {
                    if i == len / 2 || i + 1 == len {
                        f32::NAN
                    } else {
                        (i as f32) - (len as f32 / 2.0)
                    }
                })
                .collect();
            assert_eq!(
                neon_min_max.call(&with_nan),
                portable_min_max.call(&with_nan),
                "with_nan len={len}"
            );

            let sub_and_inf: Vec<f32> = (0..len)
                .map(|i| special_values[i % special_values.len()])
                .collect();
            assert_eq!(
                neon_min_max.call(&sub_and_inf),
                portable_min_max.call(&sub_and_inf),
                "special len={len}"
            );

            let signed_zero: Vec<f32> = (0..len)
                .map(|i| if i % 2 == 0 { -0.0 } else { 0.0 })
                .collect();
            let (zmin, zmax) = neon_min_max.call(&signed_zero);
            assert_eq!(zmin, 0.0, "signed_zero len={len}");
            assert_eq!(zmax, 0.0, "signed_zero len={len}");
        }

        // 2. quantize_u8 / quantize_u16 direct parity on ties, saturation,
        //    negatives, signed zeros, NaN, +/-Inf, subnormals, and all tails.
        //    Pre-fill outputs with inverted sentinels so a skipped write fails
        //    deterministically instead of reading uninitialized memory.
        for len in [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 512, 1536] {
            let values: Vec<f32> = (0..len)
                .map(|i| special_values[i % special_values.len()])
                .collect();
            let mut exp_u8 = vec![MaybeUninit::new(0u8); len];
            let mut exp_u16 = vec![MaybeUninit::new(0u16); len];
            portable_u8.call(&values, 0.0, 1.0, &mut exp_u8);
            portable_u16.call(&values, 0.0, 1.0, &mut exp_u16);
            // SAFETY: portable kernels initialize all `len` slots.
            let exp_u8: Vec<u8> = exp_u8
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            // SAFETY: portable kernels initialize all `len` slots.
            let exp_u16: Vec<u16> = exp_u16
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();

            let mut got_u8: Vec<MaybeUninit<u8>> =
                exp_u8.iter().map(|&v| MaybeUninit::new(v ^ 0xFF)).collect();
            let mut got_u16: Vec<MaybeUninit<u16>> = exp_u16
                .iter()
                .map(|&v| MaybeUninit::new(v ^ 0xFFFF))
                .collect();
            neon_u8.call(&values, 0.0, 1.0, &mut got_u8);
            neon_u16.call(&values, 0.0, 1.0, &mut got_u16);
            // SAFETY: every slot was pre-initialized with a sentinel.
            let got_u8: Vec<u8> = got_u8
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            // SAFETY: every slot was pre-initialized with a sentinel.
            let got_u16: Vec<u16> = got_u16
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            assert_eq!(got_u8, exp_u8, "u8 special len={len}");
            assert_eq!(got_u16, exp_u16, "u16 special len={len}");
        }

        // 3. Non-FMA evaluation order: `(d, qmin, factor)` where unfused
        //    `(d - qmin) * factor` is exact `7.5` (-> 8) while fused
        //    `d.mul_add(factor, -(qmin * factor))` is `7.4999995` (-> 7).
        let d = f32::from_bits(0x4107_fffd);
        let qmin = f32::from_bits(0x3f80_0001);
        let factor = f32::from_bits(0x3f80_0003);
        let values = vec![d; 33];
        let mut got_u8 = vec![MaybeUninit::new(0u8); values.len()];
        let mut got_u16 = vec![MaybeUninit::new(0u16); values.len()];
        neon_u8.call(&values, qmin, factor, &mut got_u8);
        neon_u16.call(&values, qmin, factor, &mut got_u16);
        // SAFETY: every slot was pre-initialized with 0 (distinct from 8).
        let got_u8: Vec<u8> = got_u8
            .into_iter()
            .map(|v| unsafe { v.assume_init() })
            .collect();
        // SAFETY: every slot was pre-initialized with 0 (distinct from 8).
        let got_u16: Vec<u16> = got_u16
            .into_iter()
            .map(|v| unsafe { v.assume_init() })
            .collect();
        assert_eq!(got_u8, vec![8u8; 33]);
        assert_eq!(got_u16, vec![8u16; 33]);
    }
}
