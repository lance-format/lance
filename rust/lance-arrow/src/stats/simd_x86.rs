// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! x86_64 AVX-512 (F+BW) and AVX2 kernels for fused extrema and signed NaN
//! counting on Arrow primitive, float, and bfloat16 arrays.

#![allow(unused_imports)]

use arrow_buffer::NullBuffer;
use half::f16;

use super::NanCounts;
use super::{
    ExtremaResult, find_first_f32_in_block, find_first_f32_in_span, find_first_f64_in_span,
    find_first_u16_key, find_first_val_in_span, fix_signed_zero_f32, fix_signed_zero_f64,
    read_validity_u64, scan_f32_scalar_slice, scan_f64_scalar_slice, scan_i64_range_scalar,
    scan_int_scalar_tail, scan_u16_float_scalar, slice_has_valid_bits_f32,
    slice_has_valid_bits_f64, validity_bytes_and_offset,
};

// ---------------------------------------------------------------------------
// Horizontal reduction helpers
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn hmin_epi16_avx512(v: std::arch::x86_64::__m512i) -> i16 {
    use std::arch::x86_64::*;
    let lo = _mm512_castsi512_si256(v);
    let hi = _mm512_extracti64x4_epi64::<1>(v);
    let m256 = _mm256_min_epi16(lo, hi);
    let m128 = _mm_min_epi16(
        _mm256_castsi256_si128(m256),
        _mm256_extracti128_si256::<1>(m256),
    );
    let m64 = _mm_min_epi16(m128, _mm_srli_si128::<8>(m128));
    let m32 = _mm_min_epi16(m64, _mm_srli_si128::<4>(m64));
    let m16 = _mm_min_epi16(m32, _mm_srli_si128::<2>(m32));
    _mm_extract_epi16::<0>(m16) as i16
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn hmax_epi16_avx512(v: std::arch::x86_64::__m512i) -> i16 {
    use std::arch::x86_64::*;
    let lo = _mm512_castsi512_si256(v);
    let hi = _mm512_extracti64x4_epi64::<1>(v);
    let m256 = _mm256_max_epi16(lo, hi);
    let m128 = _mm_max_epi16(
        _mm256_castsi256_si128(m256),
        _mm256_extracti128_si256::<1>(m256),
    );
    let m64 = _mm_max_epi16(m128, _mm_srli_si128::<8>(m128));
    let m32 = _mm_max_epi16(m64, _mm_srli_si128::<4>(m64));
    let m16 = _mm_max_epi16(m32, _mm_srli_si128::<2>(m32));
    _mm_extract_epi16::<0>(m16) as i16
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmin_epi16_avx2(v: std::arch::x86_64::__m256i) -> i16 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let m128 = _mm_min_epi16(lo, hi);
    let m64 = _mm_min_epi16(m128, _mm_srli_si128::<8>(m128));
    let m32 = _mm_min_epi16(m64, _mm_srli_si128::<4>(m64));
    let m16 = _mm_min_epi16(m32, _mm_srli_si128::<2>(m32));
    _mm_extract_epi16::<0>(m16) as i16
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax_epi16_avx2(v: std::arch::x86_64::__m256i) -> i16 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let m128 = _mm_max_epi16(lo, hi);
    let m64 = _mm_max_epi16(m128, _mm_srli_si128::<8>(m128));
    let m32 = _mm_max_epi16(m64, _mm_srli_si128::<4>(m64));
    let m16 = _mm_max_epi16(m32, _mm_srli_si128::<2>(m32));
    _mm_extract_epi16::<0>(m16) as i16
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn i64_min_avx2(
    a: std::arch::x86_64::__m256i,
    b: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let gt = _mm256_cmpgt_epi64(a, b);
    _mm256_blendv_epi8(a, b, gt)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn i64_max_avx2(
    a: std::arch::x86_64::__m256i,
    b: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let gt = _mm256_cmpgt_epi64(b, a);
    _mm256_blendv_epi8(a, b, gt)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmin_i64_avx2(v: std::arch::x86_64::__m256i) -> i64 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let m128 = _mm_blendv_epi8(lo, hi, _mm_cmpgt_epi64(lo, hi));
    let hi64 = _mm_srli_si128::<8>(m128);
    let m64 = _mm_blendv_epi8(m128, hi64, _mm_cmpgt_epi64(m128, hi64));
    _mm_cvtsi128_si64(m64)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax_i64_avx2(v: std::arch::x86_64::__m256i) -> i64 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let m128 = _mm_blendv_epi8(lo, hi, _mm_cmpgt_epi64(hi, lo));
    let hi64 = _mm_srli_si128::<8>(m128);
    let m64 = _mm_blendv_epi8(m128, hi64, _mm_cmpgt_epi64(hi64, m128));
    _mm_cvtsi128_si64(m64)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn u64_min_avx2(
    a: std::arch::x86_64::__m256i,
    b: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let sign = _mm256_set1_epi64x(i64::MIN);
    let gt = _mm256_cmpgt_epi64(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign));
    _mm256_blendv_epi8(a, b, gt)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn u64_max_avx2(
    a: std::arch::x86_64::__m256i,
    b: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let sign = _mm256_set1_epi64x(i64::MIN);
    let gt = _mm256_cmpgt_epi64(_mm256_xor_si256(b, sign), _mm256_xor_si256(a, sign));
    _mm256_blendv_epi8(a, b, gt)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmin_u64_avx2(v: std::arch::x86_64::__m256i) -> u64 {
    use std::arch::x86_64::*;
    let sign = _mm_set1_epi64x(i64::MIN);
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let m128 = _mm_blendv_epi8(
        lo,
        hi,
        _mm_cmpgt_epi64(_mm_xor_si128(lo, sign), _mm_xor_si128(hi, sign)),
    );
    let hi64 = _mm_srli_si128::<8>(m128);
    let m64 = _mm_blendv_epi8(
        m128,
        hi64,
        _mm_cmpgt_epi64(_mm_xor_si128(m128, sign), _mm_xor_si128(hi64, sign)),
    );
    _mm_cvtsi128_si64(m64) as u64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax_u64_avx2(v: std::arch::x86_64::__m256i) -> u64 {
    use std::arch::x86_64::*;
    let sign = _mm_set1_epi64x(i64::MIN);
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let m128 = _mm_blendv_epi8(
        lo,
        hi,
        _mm_cmpgt_epi64(_mm_xor_si128(hi, sign), _mm_xor_si128(lo, sign)),
    );
    let hi64 = _mm_srli_si128::<8>(m128);
    let m64 = _mm_blendv_epi8(
        m128,
        hi64,
        _mm_cmpgt_epi64(_mm_xor_si128(hi64, sign), _mm_xor_si128(m128, sign)),
    );
    _mm_cvtsi128_si64(m64) as u64
}

// ---------------------------------------------------------------------------
// f32 / f64 AVX-512 full-slice fused `(min, max, NanCounts)` (no indices)
// ---------------------------------------------------------------------------

/// Generates full-slice AVX-512 `(min, max, NanCounts)` kernels for `f32` and
/// `f64`. Both dense and nullable loops accumulate directly into vector
/// registers with a single horizontal reduction at the end (zero per-block
/// reductions in the nullable loop).
macro_rules! define_float_avx512_values_and_nans {
    ($fn_name:ident, $fix_zero:ident, $ty:ty, $vec:ident, $load:ident, $set1:ident,
     $min_op:ident, $mask_min:ident, $max_op:ident, $mask_max:ident,
     $cmp_fn:ident, $mask_cmp_fn:ident, $cast_si:ident, $set1_epi:ident, $test_epi:ident,
     $red_min:ident, $red_max:ident, $lanes:expr, $super_elems:expr, $null_elems:expr,
     $mask_ty:ty, $null_mask_all:expr, $sign_bit:expr) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f,avx512bw")]
        pub(super) unsafe fn $fn_name(
            values: &[$ty],
            nulls: Option<&NullBuffer>,
        ) -> (Option<$ty>, Option<$ty>, NanCounts) {
            use std::arch::x86_64::*;

            let n = values.len();
            let mut counts = NanCounts::default();
            let pos_inf = $set1(<$ty>::INFINITY);
            let neg_inf = $set1(<$ty>::NEG_INFINITY);
            let sign_mask = $set1_epi($sign_bit);

            if nulls.is_none_or(|nb| nb.null_count() == 0) {
                let mut acc_min0 = pos_inf;
                let mut acc_min1 = pos_inf;
                let mut acc_max0 = neg_inf;
                let mut acc_max1 = neg_inf;
                let mut has_valid = false;

                let mut chunks = values.chunks_exact($super_elems);
                for ch in &mut chunks {
                    let mut cmin0 = pos_inf;
                    let mut cmin1 = pos_inf;
                    let mut cmax0 = neg_inf;
                    let mut cmax1 = neg_inf;
                    let mut c_total = 0u64;
                    let mut c_neg = 0u64;
                    let ptr = ch.as_ptr();
                    let mut off = 0usize;
                    while off < $super_elems {
                        // SAFETY: `off + 2 * $lanes <= $super_elems == ch.len()`.
                        unsafe {
                            let v0 = $load(ptr.add(off));
                            let v1 = $load(ptr.add(off + $lanes));
                            let m0 = $cmp_fn::<_CMP_UNORD_Q>(v0, v0);
                            let m1 = $cmp_fn::<_CMP_UNORD_Q>(v1, v1);
                            if (m0 | m1) == 0 {
                                cmin0 = $min_op(cmin0, v0);
                                cmin1 = $min_op(cmin1, v1);
                                cmax0 = $max_op(cmax0, v0);
                                cmax1 = $max_op(cmax1, v1);
                            } else {
                                if m0 != 0 {
                                    c_total += u64::from(m0.count_ones());
                                    let neg0 = $test_epi($cast_si(v0), sign_mask);
                                    c_neg += u64::from((m0 & neg0).count_ones());
                                }
                                if m1 != 0 {
                                    c_total += u64::from(m1.count_ones());
                                    let neg1 = $test_epi($cast_si(v1), sign_mask);
                                    c_neg += u64::from((m1 & neg1).count_ones());
                                }
                                let ok0 = !m0;
                                let ok1 = !m1;
                                cmin0 = $mask_min(cmin0, ok0, cmin0, v0);
                                cmin1 = $mask_min(cmin1, ok1, cmin1, v1);
                                cmax0 = $mask_max(cmax0, ok0, cmax0, v0);
                                cmax1 = $mask_max(cmax1, ok1, cmax1, v1);
                            }
                        }
                        off += $lanes * 2;
                    }
                    acc_min0 = $min_op(acc_min0, cmin0);
                    acc_min1 = $min_op(acc_min1, cmin1);
                    acc_max0 = $max_op(acc_max0, cmax0);
                    acc_max1 = $max_op(acc_max1, cmax1);
                    has_valid = true;
                    counts.total += c_total;
                    counts.negative += c_neg;
                }

                let mut pos = n - (n % $super_elems);
                let mut acc_min = $min_op(acc_min0, acc_min1);
                let mut acc_max = $max_op(acc_max0, acc_max1);
                while pos + $lanes <= n {
                    // SAFETY: `pos + $lanes <= n == values.len()`.
                    unsafe {
                        let v = $load(values.as_ptr().add(pos));
                        let nan_m = $cmp_fn::<_CMP_UNORD_Q>(v, v);
                        if nan_m == 0 {
                            acc_min = $min_op(acc_min, v);
                            acc_max = $max_op(acc_max, v);
                        } else {
                            counts.total += u64::from(nan_m.count_ones());
                            let neg_m = $test_epi($cast_si(v), sign_mask);
                            counts.negative += u64::from((nan_m & neg_m).count_ones());
                            let ok = !nan_m;
                            acc_min = $mask_min(acc_min, ok, acc_min, v);
                            acc_max = $mask_max(acc_max, ok, acc_max, v);
                        }
                        has_valid = true;
                    }
                    pos += $lanes;
                }
                let mut min_opt = has_valid.then(|| $red_min(acc_min));
                let mut max_opt = has_valid.then(|| $red_max(acc_max));
                for &v in &values[pos..] {
                    if v.is_nan() {
                        counts.total += 1;
                        counts.negative += u64::from(v.is_sign_negative());
                    } else {
                        if min_opt.is_none_or(|c| v.total_cmp(&c) == std::cmp::Ordering::Less) {
                            min_opt = Some(v);
                        }
                        if max_opt.is_none_or(|c| v.total_cmp(&c) == std::cmp::Ordering::Greater) {
                            max_opt = Some(v);
                        }
                    }
                }
                $fix_zero(values, None, &mut min_opt, &mut max_opt);
                if min_opt == Some(<$ty>::INFINITY) && max_opt == Some(<$ty>::NEG_INFINITY) {
                    (None, None, counts)
                } else {
                    (min_opt, max_opt, counts)
                }
            } else if let Some(nb) = nulls {
                let bitmap = nb.inner().inner().as_slice();
                let bit_offset = nb.inner().offset();
                let mut acc_min = pos_inf;
                let mut acc_max = neg_inf;
                let mut has_valid = false;
                let mut pos = 0usize;
                let null_quads = $null_elems / $lanes;

                while pos < n {
                    let chunk = (n - pos).min($null_elems);
                    let valid_word = read_validity_u64(bitmap, bit_offset + pos, chunk);
                    if valid_word == 0 {
                        pos += chunk;
                        continue;
                    }
                    if chunk < $null_elems {
                        let mut min_opt = has_valid.then(|| $red_min(acc_min));
                        let mut max_opt = has_valid.then(|| $red_max(acc_max));
                        let mut m = valid_word;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            let v = values[pos + lane];
                            if v.is_nan() {
                                counts.total += 1;
                                counts.negative += u64::from(v.is_sign_negative());
                            } else {
                                if min_opt
                                    .is_none_or(|c| v.total_cmp(&c) == std::cmp::Ordering::Less)
                                {
                                    min_opt = Some(v);
                                }
                                if max_opt
                                    .is_none_or(|c| v.total_cmp(&c) == std::cmp::Ordering::Greater)
                                {
                                    max_opt = Some(v);
                                }
                            }
                            m &= m - 1;
                        }
                        $fix_zero(
                            values,
                            Some((bitmap, bit_offset)),
                            &mut min_opt,
                            &mut max_opt,
                        );
                        if min_opt == Some(<$ty>::INFINITY) && max_opt == Some(<$ty>::NEG_INFINITY)
                        {
                            return (None, None, counts);
                        }
                        return (min_opt, max_opt, counts);
                    }
                    // SAFETY: `pos + $null_elems <= n == values.len()`.
                    unsafe {
                        let ptr = values.as_ptr().add(pos);
                        for q in 0..null_quads {
                            let bits = (valid_word >> (q * $lanes)) as $mask_ty;
                            if bits == 0 {
                                continue;
                            }
                            let v = $load(ptr.add(q * $lanes));
                            let nan_m = if bits == $null_mask_all {
                                $cmp_fn::<_CMP_UNORD_Q>(v, v)
                            } else {
                                $mask_cmp_fn::<_CMP_UNORD_Q>(bits, v, v)
                            };
                            let vn = bits & !nan_m;
                            if vn == $null_mask_all {
                                acc_min = $min_op(acc_min, v);
                                acc_max = $max_op(acc_max, v);
                                has_valid = true;
                            } else {
                                if nan_m != 0 {
                                    counts.total += u64::from(nan_m.count_ones());
                                    let neg_m = $test_epi($cast_si(v), sign_mask);
                                    counts.negative += u64::from((nan_m & neg_m).count_ones());
                                }
                                if vn != 0 {
                                    acc_min = $mask_min(acc_min, vn, acc_min, v);
                                    acc_max = $mask_max(acc_max, vn, acc_max, v);
                                    has_valid = true;
                                }
                            }
                        }
                    }
                    pos += $null_elems;
                }
                let mut min_opt = has_valid.then(|| $red_min(acc_min));
                let mut max_opt = has_valid.then(|| $red_max(acc_max));
                $fix_zero(
                    values,
                    Some((bitmap, bit_offset)),
                    &mut min_opt,
                    &mut max_opt,
                );
                if min_opt == Some(<$ty>::INFINITY) && max_opt == Some(<$ty>::NEG_INFINITY) {
                    (None, None, counts)
                } else {
                    (min_opt, max_opt, counts)
                }
            } else {
                (None, None, counts)
            }
        }
    };
}

define_float_avx512_values_and_nans!(
    f32_values_and_nans_avx512,
    fix_signed_zero_f32,
    f32,
    __m512,
    _mm512_loadu_ps,
    _mm512_set1_ps,
    _mm512_min_ps,
    _mm512_mask_min_ps,
    _mm512_max_ps,
    _mm512_mask_max_ps,
    _mm512_cmp_ps_mask,
    _mm512_mask_cmp_ps_mask,
    _mm512_castps_si512,
    _mm512_set1_epi32,
    _mm512_test_epi32_mask,
    _mm512_reduce_min_ps,
    _mm512_reduce_max_ps,
    16,
    256,
    64,
    u16,
    u16::MAX,
    i32::MIN
);

define_float_avx512_values_and_nans!(
    f64_values_and_nans_avx512,
    fix_signed_zero_f64,
    f64,
    __m512d,
    _mm512_loadu_pd,
    _mm512_set1_pd,
    _mm512_min_pd,
    _mm512_mask_min_pd,
    _mm512_max_pd,
    _mm512_mask_max_pd,
    _mm512_cmp_pd_mask,
    _mm512_mask_cmp_pd_mask,
    _mm512_castpd_si512,
    _mm512_set1_epi64,
    _mm512_test_epi64_mask,
    _mm512_reduce_min_pd,
    _mm512_reduce_max_pd,
    8,
    128,
    32,
    u8,
    0xFFu8,
    i64::MIN
);

// ---------------------------------------------------------------------------
// f32 / f64 AVX-512 & AVX2 + scalar extrema-with-indices kernels
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn f32_extrema_avx512(
    values: &[f32],
    null_bits: Option<(&[u8], usize)>,
    count_nans: bool,
) -> ExtremaResult<f32> {
    use std::arch::x86_64::*;

    const BLOCK_LEN: usize = 256;
    let n = values.len();
    let mut min_state: Option<(f32, usize)> = None;
    let mut max_state: Option<(f32, usize)> = None;
    let mut counts = NanCounts::default();
    let pos_inf = _mm512_set1_ps(f32::INFINITY);
    let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    let sign_mask = _mm512_set1_epi32(0x8000_0000u32 as i32);

    let mut pos = 0usize;
    while pos < n {
        let chunk = (n - pos).min(64);
        let (valid_word, has_nulls) = match null_bits {
            None => (u64::MAX, false),
            Some((bitmap, bit_offset)) => {
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                (w, true)
            }
        };
        if valid_word == 0 {
            pos += chunk;
            continue;
        }
        if chunk < 64 {
            scan_f32_scalar_slice(
                &values[pos..pos + chunk],
                pos,
                has_nulls.then_some(valid_word),
                count_nans,
                &mut min_state,
                &mut max_state,
                &mut counts,
            );
            pos += chunk;
            continue;
        }

        let span = if n - pos >= BLOCK_LEN { BLOCK_LEN } else { 64 };
        let (mut block_min, mut block_max) = (pos_inf, neg_inf);
        let mut block_has_valid = false;
        let mut block_counts = NanCounts::default();

        // SAFETY: `pos + span <= n == values.len()`.
        unsafe {
            let ptr = values.as_ptr().add(pos);
            if !has_nulls {
                let mut off = 0usize;
                while off + 32 <= span {
                    let v0 = _mm512_loadu_ps(ptr.add(off));
                    let v1 = _mm512_loadu_ps(ptr.add(off + 16));
                    let m0 = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v0, v0);
                    let m1 = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v1, v1);
                    if (m0 | m1) == 0 {
                        block_min = _mm512_min_ps(block_min, _mm512_min_ps(v0, v1));
                        block_max = _mm512_max_ps(block_max, _mm512_max_ps(v0, v1));
                        block_has_valid = true;
                    } else {
                        if count_nans {
                            if m0 != 0 {
                                block_counts.total += u64::from(m0.count_ones());
                                let neg0 =
                                    _mm512_test_epi32_mask(_mm512_castps_si512(v0), sign_mask);
                                block_counts.negative += u64::from((m0 & neg0).count_ones());
                            }
                            if m1 != 0 {
                                block_counts.total += u64::from(m1.count_ones());
                                let neg1 =
                                    _mm512_test_epi32_mask(_mm512_castps_si512(v1), sign_mask);
                                block_counts.negative += u64::from((m1 & neg1).count_ones());
                            }
                        }
                        let ok0 = !m0;
                        let ok1 = !m1;
                        if (ok0 | ok1) != 0 {
                            block_min = _mm512_mask_min_ps(block_min, ok0, block_min, v0);
                            block_min = _mm512_mask_min_ps(block_min, ok1, block_min, v1);
                            block_max = _mm512_mask_max_ps(block_max, ok0, block_max, v0);
                            block_max = _mm512_mask_max_ps(block_max, ok1, block_max, v1);
                            block_has_valid = true;
                        }
                    }
                    off += 32;
                }
            } else {
                let bitmap = null_bits.unwrap().0;
                let bit_offset = null_bits.unwrap().1;
                for sub in (0..span).step_by(64) {
                    let w = if sub == 0 {
                        valid_word
                    } else {
                        read_validity_u64(bitmap, bit_offset + pos + sub, 64)
                    };
                    if w == 0 {
                        continue;
                    }
                    for q in 0..4usize {
                        let m16 = (w >> (q * 16)) as u16;
                        if m16 == 0 {
                            continue;
                        }
                        let v = _mm512_loadu_ps(ptr.add(sub + q * 16));
                        let nan_m = if m16 == u16::MAX {
                            _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v)
                        } else {
                            _mm512_mask_cmp_ps_mask::<_CMP_UNORD_Q>(m16, v, v)
                        };
                        let vn = m16 & !nan_m;
                        if vn == u16::MAX {
                            block_min = _mm512_min_ps(block_min, v);
                            block_max = _mm512_max_ps(block_max, v);
                            block_has_valid = true;
                        } else {
                            if count_nans && nan_m != 0 {
                                block_counts.total += u64::from(nan_m.count_ones());
                                let neg = _mm512_test_epi32_mask(_mm512_castps_si512(v), sign_mask);
                                block_counts.negative += u64::from((nan_m & neg).count_ones());
                            }
                            if vn != 0 {
                                block_min = _mm512_mask_min_ps(block_min, vn, block_min, v);
                                block_max = _mm512_mask_max_ps(block_max, vn, block_max, v);
                                block_has_valid = true;
                            }
                        }
                    }
                }
            }
        }
        if count_nans {
            counts.total += block_counts.total;
            counts.negative += block_counts.negative;
        }
        if block_has_valid {
            let block_slice = &values[pos..pos + span];
            let block_nulls = has_nulls.then(|| (null_bits.unwrap().0, null_bits.unwrap().1 + pos));
            let mut bmin = _mm512_reduce_min_ps(block_min);
            if bmin.to_bits() == 0.0_f32.to_bits()
                && slice_has_valid_bits_f32(block_slice, block_nulls, (-0.0_f32).to_bits())
            {
                bmin = -0.0;
            }
            let mut bmax = _mm512_reduce_max_ps(block_max);
            if bmax.to_bits() == (-0.0_f32).to_bits()
                && slice_has_valid_bits_f32(block_slice, block_nulls, 0.0_f32.to_bits())
            {
                bmax = 0.0;
            }
            if min_state.is_none_or(|(cur, _)| bmin.total_cmp(&cur) == std::cmp::Ordering::Less) {
                let idx = find_first_f32_in_span(block_slice, pos, block_nulls, bmin);
                min_state = Some((bmin, idx));
            }
            if max_state.is_none_or(|(cur, _)| bmax.total_cmp(&cur) == std::cmp::Ordering::Greater)
            {
                let idx = find_first_f32_in_span(block_slice, pos, block_nulls, bmax);
                max_state = Some((bmax, idx));
            }
        }
        pos += span;
    }

    (min_state, max_state, counts)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn f64_extrema_avx512(
    values: &[f64],
    null_bits: Option<(&[u8], usize)>,
    count_nans: bool,
) -> ExtremaResult<f64> {
    use std::arch::x86_64::*;

    const BLOCK_LEN: usize = 128;
    let n = values.len();
    let mut min_state: Option<(f64, usize)> = None;
    let mut max_state: Option<(f64, usize)> = None;
    let mut counts = NanCounts::default();
    let pos_inf = _mm512_set1_pd(f64::INFINITY);
    let neg_inf = _mm512_set1_pd(f64::NEG_INFINITY);
    let sign_mask = _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64);

    let mut pos = 0usize;
    while pos < n {
        let chunk = (n - pos).min(32);
        let (valid_u32, has_nulls) = match null_bits {
            None => (u32::MAX, false),
            Some((bitmap, bit_offset)) => {
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk) as u32;
                (w, true)
            }
        };
        if valid_u32 == 0 {
            pos += chunk;
            continue;
        }
        if chunk < 32 {
            scan_f64_scalar_slice(
                &values[pos..pos + chunk],
                pos,
                has_nulls.then_some(u64::from(valid_u32)),
                count_nans,
                &mut min_state,
                &mut max_state,
                &mut counts,
            );
            pos += chunk;
            continue;
        }

        let span = if n - pos >= BLOCK_LEN { BLOCK_LEN } else { 32 };
        let (mut block_min, mut block_max) = (pos_inf, neg_inf);
        let mut block_has_valid = false;
        let mut block_counts = NanCounts::default();

        // SAFETY: `pos + span <= n == values.len()`.
        unsafe {
            let ptr = values.as_ptr().add(pos);
            if !has_nulls {
                let mut off = 0usize;
                while off + 16 <= span {
                    let v0 = _mm512_loadu_pd(ptr.add(off));
                    let v1 = _mm512_loadu_pd(ptr.add(off + 8));
                    let m0 = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(v0, v0);
                    let m1 = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(v1, v1);
                    if (m0 | m1) == 0 {
                        block_min = _mm512_min_pd(block_min, _mm512_min_pd(v0, v1));
                        block_max = _mm512_max_pd(block_max, _mm512_max_pd(v0, v1));
                        block_has_valid = true;
                    } else {
                        if count_nans {
                            if m0 != 0 {
                                block_counts.total += u64::from(m0.count_ones());
                                let neg0 =
                                    _mm512_test_epi64_mask(_mm512_castpd_si512(v0), sign_mask);
                                block_counts.negative += u64::from((m0 & neg0).count_ones());
                            }
                            if m1 != 0 {
                                block_counts.total += u64::from(m1.count_ones());
                                let neg1 =
                                    _mm512_test_epi64_mask(_mm512_castpd_si512(v1), sign_mask);
                                block_counts.negative += u64::from((m1 & neg1).count_ones());
                            }
                        }
                        let ok0 = !m0;
                        let ok1 = !m1;
                        if (ok0 | ok1) != 0 {
                            block_min = _mm512_mask_min_pd(block_min, ok0, block_min, v0);
                            block_min = _mm512_mask_min_pd(block_min, ok1, block_min, v1);
                            block_max = _mm512_mask_max_pd(block_max, ok0, block_max, v0);
                            block_max = _mm512_mask_max_pd(block_max, ok1, block_max, v1);
                            block_has_valid = true;
                        }
                    }
                    off += 16;
                }
            } else {
                let bitmap = null_bits.unwrap().0;
                let bit_offset = null_bits.unwrap().1;
                for sub in (0..span).step_by(32) {
                    let w = if sub == 0 {
                        valid_u32
                    } else {
                        read_validity_u64(bitmap, bit_offset + pos + sub, 32) as u32
                    };
                    if w == 0 {
                        continue;
                    }
                    for q in 0..4usize {
                        let m8 = (w >> (q * 8)) as u8;
                        if m8 == 0 {
                            continue;
                        }
                        let v = _mm512_loadu_pd(ptr.add(sub + q * 8));
                        let nan_m = if m8 == u8::MAX {
                            _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(v, v)
                        } else {
                            _mm512_mask_cmp_pd_mask::<_CMP_UNORD_Q>(m8, v, v)
                        };
                        let vn = m8 & !nan_m;
                        if vn == u8::MAX {
                            block_min = _mm512_min_pd(block_min, v);
                            block_max = _mm512_max_pd(block_max, v);
                            block_has_valid = true;
                        } else {
                            if count_nans && nan_m != 0 {
                                block_counts.total += u64::from(nan_m.count_ones());
                                let neg = _mm512_test_epi64_mask(_mm512_castpd_si512(v), sign_mask);
                                block_counts.negative += u64::from((nan_m & neg).count_ones());
                            }
                            if vn != 0 {
                                block_min = _mm512_mask_min_pd(block_min, vn, block_min, v);
                                block_max = _mm512_mask_max_pd(block_max, vn, block_max, v);
                                block_has_valid = true;
                            }
                        }
                    }
                }
            }
        }
        if count_nans {
            counts.total += block_counts.total;
            counts.negative += block_counts.negative;
        }
        if block_has_valid {
            let block_slice = &values[pos..pos + span];
            let block_nulls = has_nulls.then(|| (null_bits.unwrap().0, null_bits.unwrap().1 + pos));
            let mut bmin = _mm512_reduce_min_pd(block_min);
            if bmin.to_bits() == 0.0_f64.to_bits()
                && slice_has_valid_bits_f64(block_slice, block_nulls, (-0.0_f64).to_bits())
            {
                bmin = -0.0;
            }
            let mut bmax = _mm512_reduce_max_pd(block_max);
            if bmax.to_bits() == (-0.0_f64).to_bits()
                && slice_has_valid_bits_f64(block_slice, block_nulls, 0.0_f64.to_bits())
            {
                bmax = 0.0;
            }
            if min_state.is_none_or(|(cur, _)| bmin.total_cmp(&cur) == std::cmp::Ordering::Less) {
                let idx = find_first_f64_in_span(block_slice, pos, block_nulls, bmin);
                min_state = Some((bmin, idx));
            }
            if max_state.is_none_or(|(cur, _)| bmax.total_cmp(&cur) == std::cmp::Ordering::Greater)
            {
                let idx = find_first_f64_in_span(block_slice, pos, block_nulls, bmax);
                max_state = Some((bmax, idx));
            }
        }
        pos += span;
    }

    (min_state, max_state, counts)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn f32_extrema_avx2(
    values: &[f32],
    nulls: Option<(&[u8], usize)>,
    count_nans: bool,
) -> ExtremaResult<f32> {
    use std::arch::x86_64::*;

    let n = values.len();
    let mut min_state: Option<(f32, usize)> = None;
    let mut max_state: Option<(f32, usize)> = None;
    let mut counts = NanCounts::default();

    let pos_inf = _mm256_set1_ps(f32::INFINITY);
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    let bit_select = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let zero = _mm256_setzero_si256();

    let process_8 = |v: __m256,
                     valid_mask: u8,
                     block_min: &mut __m256,
                     block_max: &mut __m256,
                     block_has_valid: &mut bool,
                     block_counts: &mut NanCounts| {
        let cmp = _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v);
        let nan_mask = _mm256_movemask_ps(cmp) as u8;
        let valid_nan = nan_mask & valid_mask;
        let valid_non_nan = valid_mask & !nan_mask;
        if valid_non_nan == u8::MAX {
            *block_min = _mm256_min_ps(*block_min, v);
            *block_max = _mm256_max_ps(*block_max, v);
            *block_has_valid = true;
        } else {
            if count_nans && valid_nan != 0 {
                block_counts.total += u64::from(valid_nan.count_ones());
                let neg = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_srai_epi32::<31>(
                    _mm256_castps_si256(v),
                ))) as u8;
                block_counts.negative += u64::from((valid_nan & neg).count_ones());
            }
            if valid_non_nan != 0 {
                if valid_mask == u8::MAX {
                    let safe_min = _mm256_blendv_ps(v, pos_inf, cmp);
                    let safe_max = _mm256_blendv_ps(v, neg_inf, cmp);
                    *block_min = _mm256_min_ps(*block_min, safe_min);
                    *block_max = _mm256_max_ps(*block_max, safe_max);
                } else {
                    let vb = _mm256_set1_epi32(i32::from(valid_mask));
                    let is_null = _mm256_cmpeq_epi32(_mm256_and_si256(vb, bit_select), zero);
                    let is_skip = _mm256_or_ps(_mm256_castsi256_ps(is_null), cmp);
                    let safe_min = _mm256_blendv_ps(v, pos_inf, is_skip);
                    let safe_max = _mm256_blendv_ps(v, neg_inf, is_skip);
                    *block_min = _mm256_min_ps(*block_min, safe_min);
                    *block_max = _mm256_max_ps(*block_max, safe_max);
                }
                *block_has_valid = true;
            }
        }
    };

    let mut pos = 0usize;
    while pos < n {
        let chunk = (n - pos).min(32);
        let (valid_u32, has_nulls) = match nulls {
            None => (u32::MAX, false),
            Some((bitmap, bit_offset)) => {
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk) as u32;
                (w, true)
            }
        };
        if valid_u32 == 0 {
            pos += chunk;
            continue;
        }
        if chunk < 32 {
            scan_f32_scalar_slice(
                &values[pos..pos + chunk],
                pos,
                has_nulls.then_some(u64::from(valid_u32)),
                count_nans,
                &mut min_state,
                &mut max_state,
                &mut counts,
            );
            pos += chunk;
            continue;
        }

        let mut block_min = pos_inf;
        let mut block_max = neg_inf;
        let mut block_has_valid = false;
        let mut block_counts = NanCounts::default();
        // SAFETY: `pos + 32 <= n == values.len()`.
        unsafe {
            let ptr = values.as_ptr().add(pos);
            if !has_nulls {
                let v0 = _mm256_loadu_ps(ptr);
                let v1 = _mm256_loadu_ps(ptr.add(8));
                let v2 = _mm256_loadu_ps(ptr.add(16));
                let v3 = _mm256_loadu_ps(ptr.add(24));
                let m = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0))
                    | _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1))
                    | _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v2, v2))
                    | _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v3, v3));
                if m == 0 {
                    block_min = _mm256_min_ps(_mm256_min_ps(v0, v1), _mm256_min_ps(v2, v3));
                    block_max = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
                    block_has_valid = true;
                } else {
                    for q in 0..4usize {
                        process_8(
                            _mm256_loadu_ps(ptr.add(q * 8)),
                            u8::MAX,
                            &mut block_min,
                            &mut block_max,
                            &mut block_has_valid,
                            &mut block_counts,
                        );
                    }
                }
            } else {
                for q in 0..4usize {
                    let vb = ((valid_u32 >> (q * 8)) & 0xFF) as u8;
                    if vb != 0 {
                        process_8(
                            _mm256_loadu_ps(ptr.add(q * 8)),
                            vb,
                            &mut block_min,
                            &mut block_max,
                            &mut block_has_valid,
                            &mut block_counts,
                        );
                    }
                }
            }
        }
        if count_nans {
            counts.total += block_counts.total;
            counts.negative += block_counts.negative;
        }
        if block_has_valid {
            let block_slice = &values[pos..pos + 32];
            let block_nulls = has_nulls.then(|| (nulls.unwrap().0, nulls.unwrap().1 + pos));
            let lo128 = _mm256_castps256_ps128(block_min);
            let hi128 = _mm256_extractf128_ps(block_min, 1);
            let min128 = _mm_min_ps(lo128, hi128);
            let min64 = _mm_min_ps(min128, _mm_movehl_ps(min128, min128));
            let min32 = _mm_min_ss(min64, _mm_shuffle_ps(min64, min64, 1));
            let mut bmin = _mm_cvtss_f32(min32);
            if bmin.to_bits() == 0.0_f32.to_bits()
                && slice_has_valid_bits_f32(block_slice, block_nulls, (-0.0_f32).to_bits())
            {
                bmin = -0.0;
            }

            let lo128 = _mm256_castps256_ps128(block_max);
            let hi128 = _mm256_extractf128_ps(block_max, 1);
            let max128 = _mm_max_ps(lo128, hi128);
            let max64 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
            let max32 = _mm_max_ss(max64, _mm_shuffle_ps(max64, max64, 1));
            let mut bmax = _mm_cvtss_f32(max32);
            if bmax.to_bits() == (-0.0_f32).to_bits()
                && slice_has_valid_bits_f32(block_slice, block_nulls, 0.0_f32.to_bits())
            {
                bmax = 0.0;
            }

            if min_state.is_none_or(|(cur, _)| bmin.total_cmp(&cur) == std::cmp::Ordering::Less) {
                let idx = find_first_f32_in_span(block_slice, pos, block_nulls, bmin);
                min_state = Some((bmin, idx));
            }
            if max_state.is_none_or(|(cur, _)| bmax.total_cmp(&cur) == std::cmp::Ordering::Greater)
            {
                let idx = find_first_f32_in_span(block_slice, pos, block_nulls, bmax);
                max_state = Some((bmax, idx));
            }
        }
        pos += 32;
    }

    (min_state, max_state, counts)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn f64_extrema_avx2(
    values: &[f64],
    nulls: Option<(&[u8], usize)>,
    count_nans: bool,
) -> ExtremaResult<f64> {
    use std::arch::x86_64::*;

    let n = values.len();
    let mut min_state: Option<(f64, usize)> = None;
    let mut max_state: Option<(f64, usize)> = None;
    let mut counts = NanCounts::default();

    let pos_inf = _mm256_set1_pd(f64::INFINITY);
    let neg_inf = _mm256_set1_pd(f64::NEG_INFINITY);
    let bit_select = _mm256_setr_epi64x(1, 2, 4, 8);
    let zero = _mm256_setzero_si256();

    let process_4 = |v: __m256d,
                     valid_mask: u8,
                     block_min: &mut __m256d,
                     block_max: &mut __m256d,
                     block_has_valid: &mut bool,
                     block_counts: &mut NanCounts| {
        let cmp = _mm256_cmp_pd::<_CMP_UNORD_Q>(v, v);
        let nan_mask = _mm256_movemask_pd(cmp) as u8;
        let valid_nan = nan_mask & valid_mask;
        let valid_non_nan = valid_mask & !nan_mask;
        if valid_non_nan == 0xF {
            *block_min = _mm256_min_pd(*block_min, v);
            *block_max = _mm256_max_pd(*block_max, v);
            *block_has_valid = true;
        } else {
            if count_nans && valid_nan != 0 {
                block_counts.total += u64::from(valid_nan.count_ones());
                let neg = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(
                    zero,
                    _mm256_castpd_si256(v),
                ))) as u8;
                block_counts.negative += u64::from((valid_nan & neg).count_ones());
            }
            if valid_non_nan != 0 {
                if valid_mask == 0xF {
                    let safe_min = _mm256_blendv_pd(v, pos_inf, cmp);
                    let safe_max = _mm256_blendv_pd(v, neg_inf, cmp);
                    *block_min = _mm256_min_pd(*block_min, safe_min);
                    *block_max = _mm256_max_pd(*block_max, safe_max);
                } else {
                    let vb = _mm256_set1_epi64x(i64::from(valid_mask));
                    let is_null = _mm256_cmpeq_epi64(_mm256_and_si256(vb, bit_select), zero);
                    let is_skip = _mm256_or_pd(_mm256_castsi256_pd(is_null), cmp);
                    let safe_min = _mm256_blendv_pd(v, pos_inf, is_skip);
                    let safe_max = _mm256_blendv_pd(v, neg_inf, is_skip);
                    *block_min = _mm256_min_pd(*block_min, safe_min);
                    *block_max = _mm256_max_pd(*block_max, safe_max);
                }
                *block_has_valid = true;
            }
        }
    };

    let mut pos = 0usize;
    while pos < n {
        let chunk = (n - pos).min(32);
        let (valid_u32, has_nulls) = match nulls {
            None => (u32::MAX, false),
            Some((bitmap, bit_offset)) => {
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk) as u32;
                (w, true)
            }
        };
        if valid_u32 == 0 {
            pos += chunk;
            continue;
        }
        if chunk < 32 {
            scan_f64_scalar_slice(
                &values[pos..pos + chunk],
                pos,
                has_nulls.then_some(u64::from(valid_u32)),
                count_nans,
                &mut min_state,
                &mut max_state,
                &mut counts,
            );
            pos += chunk;
            continue;
        }

        let mut block_min = pos_inf;
        let mut block_max = neg_inf;
        let mut block_has_valid = false;
        let mut block_counts = NanCounts::default();
        // SAFETY: `pos + 32 <= n == values.len()`.
        unsafe {
            let ptr = values.as_ptr().add(pos);
            if !has_nulls {
                let v0 = _mm256_loadu_pd(ptr);
                let v1 = _mm256_loadu_pd(ptr.add(4));
                let v2 = _mm256_loadu_pd(ptr.add(8));
                let v3 = _mm256_loadu_pd(ptr.add(12));
                let v4 = _mm256_loadu_pd(ptr.add(16));
                let v5 = _mm256_loadu_pd(ptr.add(20));
                let v6 = _mm256_loadu_pd(ptr.add(24));
                let v7 = _mm256_loadu_pd(ptr.add(28));
                let m = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(v0, v0))
                    | _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(v1, v1))
                    | _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(v2, v2))
                    | _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(v3, v3))
                    | _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(v4, v4))
                    | _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(v5, v5))
                    | _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(v6, v6))
                    | _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(v7, v7));
                if m == 0 {
                    block_min = _mm256_min_pd(
                        _mm256_min_pd(_mm256_min_pd(v0, v1), _mm256_min_pd(v2, v3)),
                        _mm256_min_pd(_mm256_min_pd(v4, v5), _mm256_min_pd(v6, v7)),
                    );
                    block_max = _mm256_max_pd(
                        _mm256_max_pd(_mm256_max_pd(v0, v1), _mm256_max_pd(v2, v3)),
                        _mm256_max_pd(_mm256_max_pd(v4, v5), _mm256_max_pd(v6, v7)),
                    );
                    block_has_valid = true;
                } else {
                    for q in 0..8usize {
                        process_4(
                            _mm256_loadu_pd(ptr.add(q * 4)),
                            0xF,
                            &mut block_min,
                            &mut block_max,
                            &mut block_has_valid,
                            &mut block_counts,
                        );
                    }
                }
            } else {
                for q in 0..8usize {
                    let vb = ((valid_u32 >> (q * 4)) & 0xF) as u8;
                    if vb != 0 {
                        process_4(
                            _mm256_loadu_pd(ptr.add(q * 4)),
                            vb,
                            &mut block_min,
                            &mut block_max,
                            &mut block_has_valid,
                            &mut block_counts,
                        );
                    }
                }
            }
        }
        if count_nans {
            counts.total += block_counts.total;
            counts.negative += block_counts.negative;
        }
        if block_has_valid {
            let block_slice = &values[pos..pos + 32];
            let block_nulls = has_nulls.then(|| (nulls.unwrap().0, nulls.unwrap().1 + pos));
            let lo128 = _mm256_castpd256_pd128(block_min);
            let hi128 = _mm256_extractf128_pd(block_min, 1);
            let min128 = _mm_min_pd(lo128, hi128);
            let mut bmin = _mm_cvtsd_f64(_mm_min_sd(min128, _mm_unpackhi_pd(min128, min128)));
            if bmin.to_bits() == 0.0_f64.to_bits()
                && slice_has_valid_bits_f64(block_slice, block_nulls, (-0.0_f64).to_bits())
            {
                bmin = -0.0;
            }

            let lo128 = _mm256_castpd256_pd128(block_max);
            let hi128 = _mm256_extractf128_pd(block_max, 1);
            let max128 = _mm_max_pd(lo128, hi128);
            let mut bmax = _mm_cvtsd_f64(_mm_max_sd(max128, _mm_unpackhi_pd(max128, max128)));
            if bmax.to_bits() == (-0.0_f64).to_bits()
                && slice_has_valid_bits_f64(block_slice, block_nulls, 0.0_f64.to_bits())
            {
                bmax = 0.0;
            }

            if min_state.is_none_or(|(cur, _)| bmin.total_cmp(&cur) == std::cmp::Ordering::Less) {
                let idx = find_first_f64_in_span(block_slice, pos, block_nulls, bmin);
                min_state = Some((bmin, idx));
            }
            if max_state.is_none_or(|(cur, _)| bmax.total_cmp(&cur) == std::cmp::Ordering::Greater)
            {
                let idx = find_first_f64_in_span(block_slice, pos, block_nulls, bmax);
                max_state = Some((bmax, idx));
            }
        }
        pos += 32;
    }

    (min_state, max_state, counts)
}

// ---------------------------------------------------------------------------
// f16 / bf16 fused integer-key SIMD kernels (AVX-512BW & AVX2)
// ---------------------------------------------------------------------------

/// Full-slice fused `(min_bits, max_bits, NanCounts)` for IEEE-754 16-bit float
/// encodings (`f16` with `inf_bits = 0x7C00`, `bf16` with `inf_bits = 0x7F80`).
/// Single-pass, single horizontal reduction at the end for both dense and
/// nullable inputs.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn u16_float_values_and_nans_avx512(
    bits_slice: &[u16],
    inf_bits: u16,
    nulls: Option<&NullBuffer>,
) -> (Option<u16>, Option<u16>, NanCounts) {
    use std::arch::x86_64::*;

    let n = bits_slice.len();
    let mut counts = NanCounts::default();
    let abs_mask = _mm512_set1_epi16(0x7FFF);
    let inf_v = _mm512_set1_epi16(inf_bits as i16);
    let xor_mask_const = _mm512_set1_epi16(0x7FFF);
    let key_max_sentinel = _mm512_set1_epi16(i16::MAX);
    let key_min_sentinel = _mm512_set1_epi16(i16::MIN);

    let mut acc_min0 = key_max_sentinel;
    let mut acc_min1 = key_max_sentinel;
    let mut acc_max0 = key_min_sentinel;
    let mut acc_max1 = key_min_sentinel;
    let mut pos = 0usize;

    if nulls.is_none_or(|nb| nb.null_count() == 0) {
        let (chunks, _) = bits_slice.as_chunks::<256>();
        for ch in chunks {
            let mut cmin0 = key_max_sentinel;
            let mut cmin1 = key_max_sentinel;
            let mut cmax0 = key_min_sentinel;
            let mut cmax1 = key_min_sentinel;
            let mut c_total = 0u64;
            let mut c_neg = 0u64;
            let ptr = ch.as_ptr();
            let mut off = 0usize;
            while off < 256 {
                // SAFETY: `off + 64 <= 256 == ch.len()`.
                unsafe {
                    let v0 = _mm512_loadu_si512(ptr.add(off).cast());
                    let v1 = _mm512_loadu_si512(ptr.add(off + 32).cast());
                    let m0 = _mm512_cmpgt_epu16_mask(_mm512_and_si512(v0, abs_mask), inf_v);
                    let m1 = _mm512_cmpgt_epu16_mask(_mm512_and_si512(v1, abs_mask), inf_v);
                    let s0 = _mm512_srai_epi16::<15>(v0);
                    let k0 = _mm512_xor_si512(v0, _mm512_and_si512(s0, xor_mask_const));
                    let s1 = _mm512_srai_epi16::<15>(v1);
                    let k1 = _mm512_xor_si512(v1, _mm512_and_si512(s1, xor_mask_const));
                    if (m0 | m1) == 0 {
                        cmin0 = _mm512_min_epi16(cmin0, k0);
                        cmin1 = _mm512_min_epi16(cmin1, k1);
                        cmax0 = _mm512_max_epi16(cmax0, k0);
                        cmax1 = _mm512_max_epi16(cmax1, k1);
                    } else {
                        if m0 != 0 {
                            c_total += u64::from(m0.count_ones());
                            let neg0 = _mm512_movepi16_mask(v0);
                            c_neg += u64::from((m0 & neg0).count_ones());
                        }
                        if m1 != 0 {
                            c_total += u64::from(m1.count_ones());
                            let neg1 = _mm512_movepi16_mask(v1);
                            c_neg += u64::from((m1 & neg1).count_ones());
                        }
                        let ok0 = !m0;
                        let ok1 = !m1;
                        cmin0 = _mm512_mask_min_epi16(cmin0, ok0, cmin0, k0);
                        cmin1 = _mm512_mask_min_epi16(cmin1, ok1, cmin1, k1);
                        cmax0 = _mm512_mask_max_epi16(cmax0, ok0, cmax0, k0);
                        cmax1 = _mm512_mask_max_epi16(cmax1, ok1, cmax1, k1);
                    }
                }
                off += 64;
            }
            acc_min0 = _mm512_min_epi16(acc_min0, cmin0);
            acc_min1 = _mm512_min_epi16(acc_min1, cmin1);
            acc_max0 = _mm512_max_epi16(acc_max0, cmax0);
            acc_max1 = _mm512_max_epi16(acc_max1, cmax1);
            counts.total += c_total;
            counts.negative += c_neg;
        }
        pos = n - (n % 256);
        let mut acc_min = _mm512_min_epi16(acc_min0, acc_min1);
        let mut acc_max = _mm512_max_epi16(acc_max0, acc_max1);
        while pos + 32 <= n {
            // SAFETY: `pos + 32 <= n == bits_slice.len()`.
            unsafe {
                let v = _mm512_loadu_si512(bits_slice.as_ptr().add(pos).cast());
                let m = _mm512_cmpgt_epu16_mask(_mm512_and_si512(v, abs_mask), inf_v);
                let s = _mm512_srai_epi16::<15>(v);
                let k = _mm512_xor_si512(v, _mm512_and_si512(s, xor_mask_const));
                if m == 0 {
                    acc_min = _mm512_min_epi16(acc_min, k);
                    acc_max = _mm512_max_epi16(acc_max, k);
                } else {
                    counts.total += u64::from(m.count_ones());
                    let neg = _mm512_movepi16_mask(v);
                    counts.negative += u64::from((m & neg).count_ones());
                    let ok = !m;
                    acc_min = _mm512_mask_min_epi16(acc_min, ok, acc_min, k);
                    acc_max = _mm512_mask_max_epi16(acc_max, ok, acc_max, k);
                }
            }
            pos += 32;
        }
        let min_key = hmin_epi16_avx512(acc_min);
        let max_key = hmax_epi16_avx512(acc_max);
        let mut min_opt = (min_key != i16::MAX).then_some(min_key);
        let mut max_opt = (max_key != i16::MIN).then_some(max_key);
        for &bits in &bits_slice[pos..] {
            if (bits & 0x7FFF) > inf_bits {
                counts.total += 1;
                counts.negative += u64::from(bits >> 15);
            } else {
                let key = super::float16_total_order_key(bits);
                if min_opt.is_none_or(|c| key < c) {
                    min_opt = Some(key);
                }
                if max_opt.is_none_or(|c| key > c) {
                    max_opt = Some(key);
                }
            }
        }
        let min_bits = min_opt.map(super::float16_key_to_bits);
        let max_bits = max_opt.map(super::float16_key_to_bits);
        if min_bits == Some(inf_bits) && max_bits == Some(inf_bits | 0x8000) {
            (None, None, counts)
        } else {
            (min_bits, max_bits, counts)
        }
    } else if let Some(nb) = nulls {
        let bitmap = nb.inner().inner().as_slice();
        let bit_offset = nb.inner().offset();
        let mut acc_min = key_max_sentinel;
        let mut acc_max = key_min_sentinel;
        while pos < n {
            let chunk = (n - pos).min(64);
            let valid_word = read_validity_u64(bitmap, bit_offset + pos, chunk);
            if valid_word == 0 {
                pos += chunk;
                continue;
            }
            if chunk < 64 {
                let min_k = hmin_epi16_avx512(acc_min);
                let max_k = hmax_epi16_avx512(acc_max);
                let mut min_opt = (min_k != i16::MAX).then_some(min_k);
                let mut max_opt = (max_k != i16::MIN).then_some(max_k);
                let mut m = valid_word;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    let bits = bits_slice[pos + lane];
                    if (bits & 0x7FFF) > inf_bits {
                        counts.total += 1;
                        counts.negative += u64::from(bits >> 15);
                    } else {
                        let key = super::float16_total_order_key(bits);
                        if min_opt.is_none_or(|c| key < c) {
                            min_opt = Some(key);
                        }
                        if max_opt.is_none_or(|c| key > c) {
                            max_opt = Some(key);
                        }
                    }
                    m &= m - 1;
                }
                let min_bits = min_opt.map(super::float16_key_to_bits);
                let max_bits = max_opt.map(super::float16_key_to_bits);
                if min_bits == Some(inf_bits) && max_bits == Some(inf_bits | 0x8000) {
                    return (None, None, counts);
                }
                return (min_bits, max_bits, counts);
            }
            // SAFETY: `pos + 64 <= n == bits_slice.len()`.
            unsafe {
                let ptr = bits_slice.as_ptr().add(pos);
                for (m32, off) in [
                    (valid_word as u32, 0usize),
                    ((valid_word >> 32) as u32, 32usize),
                ] {
                    if m32 == 0 {
                        continue;
                    }
                    let v = _mm512_loadu_si512(ptr.add(off).cast());
                    let nan_m = if m32 == u32::MAX {
                        _mm512_cmpgt_epu16_mask(_mm512_and_si512(v, abs_mask), inf_v)
                    } else {
                        _mm512_mask_cmpgt_epu16_mask(m32, _mm512_and_si512(v, abs_mask), inf_v)
                    };
                    let vn = m32 & !nan_m;
                    if vn == u32::MAX {
                        let s = _mm512_srai_epi16::<15>(v);
                        let k = _mm512_xor_si512(v, _mm512_and_si512(s, xor_mask_const));
                        acc_min = _mm512_min_epi16(acc_min, k);
                        acc_max = _mm512_max_epi16(acc_max, k);
                    } else {
                        if nan_m != 0 {
                            counts.total += u64::from(nan_m.count_ones());
                            let neg = _mm512_movepi16_mask(v);
                            counts.negative += u64::from((nan_m & neg).count_ones());
                        }
                        if vn != 0 {
                            let s = _mm512_srai_epi16::<15>(v);
                            let k = _mm512_xor_si512(v, _mm512_and_si512(s, xor_mask_const));
                            acc_min = _mm512_mask_min_epi16(acc_min, vn, acc_min, k);
                            acc_max = _mm512_mask_max_epi16(acc_max, vn, acc_max, k);
                        }
                    }
                }
            }
            pos += 64;
        }
        let min_k = hmin_epi16_avx512(acc_min);
        let max_k = hmax_epi16_avx512(acc_max);
        if min_k == i16::MAX {
            (None, None, counts)
        } else {
            let min_bits = super::float16_key_to_bits(min_k);
            let max_bits = super::float16_key_to_bits(max_k);
            if min_bits == inf_bits && max_bits == (inf_bits | 0x8000) {
                (None, None, counts)
            } else {
                (Some(min_bits), Some(max_bits), counts)
            }
        }
    } else {
        (None, None, counts)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn u16_float_extrema_avx512(
    bits_slice: &[u16],
    inf_bits: u16,
    nulls: Option<(&[u8], usize)>,
    count_nans: bool,
) -> ExtremaResult<i16> {
    use std::arch::x86_64::*;

    let n = bits_slice.len();
    let mut min_state: Option<(i16, usize)> = None;
    let mut max_state: Option<(i16, usize)> = None;
    let mut counts = NanCounts::default();

    let abs_mask = _mm512_set1_epi16(0x7FFF);
    let inf_v = _mm512_set1_epi16(inf_bits as i16);
    let xor_mask_const = _mm512_set1_epi16(0x7FFF);
    let key_max_sentinel = _mm512_set1_epi16(i16::MAX);
    let key_min_sentinel = _mm512_set1_epi16(i16::MIN);

    let process_32 = |v: __m512i,
                      valid_mask: u32,
                      block_min: &mut __m512i,
                      block_max: &mut __m512i,
                      block_counts: &mut NanCounts| {
        let nan_mask = if valid_mask == u32::MAX {
            _mm512_cmpgt_epu16_mask(_mm512_and_si512(v, abs_mask), inf_v)
        } else {
            _mm512_mask_cmpgt_epu16_mask(valid_mask, _mm512_and_si512(v, abs_mask), inf_v)
        };
        let valid_non_nan = valid_mask & !nan_mask;
        if valid_non_nan == u32::MAX {
            let sign = _mm512_srai_epi16::<15>(v);
            let key = _mm512_xor_si512(v, _mm512_and_si512(sign, xor_mask_const));
            *block_min = _mm512_min_epi16(*block_min, key);
            *block_max = _mm512_max_epi16(*block_max, key);
        } else {
            if count_nans && nan_mask != 0 {
                block_counts.total += u64::from(nan_mask.count_ones());
                let neg_mask = _mm512_movepi16_mask(v);
                block_counts.negative += u64::from((nan_mask & neg_mask).count_ones());
            }
            if valid_non_nan != 0 {
                let sign = _mm512_srai_epi16::<15>(v);
                let key = _mm512_xor_si512(v, _mm512_and_si512(sign, xor_mask_const));
                *block_min = _mm512_mask_min_epi16(*block_min, valid_non_nan, *block_min, key);
                *block_max = _mm512_mask_max_epi16(*block_max, valid_non_nan, *block_max, key);
            }
        }
    };

    let mut pos = 0usize;
    while pos < n {
        let chunk = (n - pos).min(64);
        let (valid_word, has_nulls) = match nulls {
            None => (u64::MAX, false),
            Some((bitmap, bit_offset)) => {
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                (w, true)
            }
        };
        if valid_word == 0 {
            pos += chunk;
            continue;
        }
        if chunk < 64 {
            scan_u16_float_scalar(
                &bits_slice[pos..pos + chunk],
                inf_bits,
                pos,
                has_nulls.then_some(valid_word),
                count_nans,
                &mut min_state,
                &mut max_state,
                &mut counts,
            );
            pos += chunk;
            continue;
        }

        let mut block_min = key_max_sentinel;
        let mut block_max = key_min_sentinel;
        let mut block_counts = NanCounts::default();
        // SAFETY: `pos + 64 <= n == bits_slice.len()`.
        unsafe {
            let ptr = bits_slice.as_ptr().add(pos);
            if !has_nulls {
                let v0 = _mm512_loadu_si512(ptr.cast());
                let v1 = _mm512_loadu_si512(ptr.add(32).cast());
                let m0 = _mm512_cmpgt_epu16_mask(_mm512_and_si512(v0, abs_mask), inf_v);
                let m1 = _mm512_cmpgt_epu16_mask(_mm512_and_si512(v1, abs_mask), inf_v);
                if (m0 | m1) == 0 {
                    let s0 = _mm512_srai_epi16::<15>(v0);
                    let k0 = _mm512_xor_si512(v0, _mm512_and_si512(s0, xor_mask_const));
                    let s1 = _mm512_srai_epi16::<15>(v1);
                    let k1 = _mm512_xor_si512(v1, _mm512_and_si512(s1, xor_mask_const));
                    block_min = _mm512_min_epi16(k0, k1);
                    block_max = _mm512_max_epi16(k0, k1);
                } else {
                    process_32(
                        v0,
                        u32::MAX,
                        &mut block_min,
                        &mut block_max,
                        &mut block_counts,
                    );
                    process_32(
                        v1,
                        u32::MAX,
                        &mut block_min,
                        &mut block_max,
                        &mut block_counts,
                    );
                }
            } else {
                process_32(
                    _mm512_loadu_si512(ptr.cast()),
                    valid_word as u32,
                    &mut block_min,
                    &mut block_max,
                    &mut block_counts,
                );
                process_32(
                    _mm512_loadu_si512(ptr.add(32).cast()),
                    (valid_word >> 32) as u32,
                    &mut block_min,
                    &mut block_max,
                    &mut block_counts,
                );
            }
        }
        if count_nans {
            counts.total += block_counts.total;
            counts.negative += block_counts.negative;
        }
        let bmin = hmin_epi16_avx512(block_min);
        let bmax = hmax_epi16_avx512(block_max);
        if bmin != i16::MAX && min_state.is_none_or(|(cur, _)| bmin < cur) {
            let idx = find_first_u16_key(
                &bits_slice[pos..pos + 64],
                pos,
                has_nulls.then_some(valid_word),
                bmin,
            );
            min_state = Some((bmin, idx));
        }
        if bmax != i16::MIN && max_state.is_none_or(|(cur, _)| bmax > cur) {
            let idx = find_first_u16_key(
                &bits_slice[pos..pos + 64],
                pos,
                has_nulls.then_some(valid_word),
                bmax,
            );
            max_state = Some((bmax, idx));
        }
        pos += 64;
    }

    (min_state, max_state, counts)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn u16_float_extrema_avx2(
    bits_slice: &[u16],
    inf_bits: u16,
    nulls: Option<(&[u8], usize)>,
    count_nans: bool,
) -> ExtremaResult<i16> {
    use std::arch::x86_64::*;

    let n = bits_slice.len();
    let mut min_state: Option<(i16, usize)> = None;
    let mut max_state: Option<(i16, usize)> = None;
    let mut counts = NanCounts::default();

    let abs_mask = _mm256_set1_epi16(0x7FFF);
    let inf_v = _mm256_set1_epi16(inf_bits as i16);
    let xor_mask_const = _mm256_set1_epi16(0x7FFF);
    let key_max_sentinel = _mm256_set1_epi16(i16::MAX);
    let key_min_sentinel = _mm256_set1_epi16(i16::MIN);
    let bit_select = _mm256_setr_epi16(
        0x0001, 0x0002, 0x0004, 0x0008, 0x0010, 0x0020, 0x0040, 0x0080, 0x0100, 0x0200, 0x0400,
        0x0800, 0x1000, 0x2000, 0x4000, -32768,
    );
    let zero = _mm256_setzero_si256();

    let process_16 = |v: __m256i,
                      valid_mask: u16,
                      block_min: &mut __m256i,
                      block_max: &mut __m256i,
                      block_counts: &mut NanCounts| {
        let is_nan = _mm256_cmpgt_epi16(_mm256_and_si256(v, abs_mask), inf_v);
        let nan_mask = _mm_movemask_epi8(_mm_packs_epi16(
            _mm256_castsi256_si128(is_nan),
            _mm256_extracti128_si256::<1>(is_nan),
        )) as u16;
        let valid_nan = nan_mask & valid_mask;
        let valid_non_nan = valid_mask & !nan_mask;
        if valid_non_nan == u16::MAX {
            let sign = _mm256_srai_epi16::<15>(v);
            let key = _mm256_xor_si256(v, _mm256_and_si256(sign, xor_mask_const));
            *block_min = _mm256_min_epi16(*block_min, key);
            *block_max = _mm256_max_epi16(*block_max, key);
        } else {
            if count_nans && valid_nan != 0 {
                block_counts.total += u64::from(valid_nan.count_ones());
                let sign = _mm256_srai_epi16::<15>(v);
                let neg_lanes = _mm_movemask_epi8(_mm_packs_epi16(
                    _mm256_castsi256_si128(sign),
                    _mm256_extracti128_si256::<1>(sign),
                )) as u16;
                block_counts.negative += u64::from((valid_nan & neg_lanes).count_ones());
            }
            if valid_non_nan != 0 {
                let sign = _mm256_srai_epi16::<15>(v);
                let key = _mm256_xor_si256(v, _mm256_and_si256(sign, xor_mask_const));
                let valid_bits =
                    _mm256_and_si256(_mm256_set1_epi16(valid_non_nan as i16), bit_select);
                let is_invalid = _mm256_cmpeq_epi16(valid_bits, zero);
                let v_min = _mm256_blendv_epi8(key, key_max_sentinel, is_invalid);
                let v_max = _mm256_blendv_epi8(key, key_min_sentinel, is_invalid);
                *block_min = _mm256_min_epi16(*block_min, v_min);
                *block_max = _mm256_max_epi16(*block_max, v_max);
            }
        }
    };

    let mut pos = 0usize;
    while pos < n {
        let chunk = (n - pos).min(64);
        let (valid_word, has_nulls) = match nulls {
            None => (u64::MAX, false),
            Some((bitmap, bit_offset)) => {
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                (w, true)
            }
        };
        if valid_word == 0 {
            pos += chunk;
            continue;
        }
        if chunk < 64 {
            scan_u16_float_scalar(
                &bits_slice[pos..pos + chunk],
                inf_bits,
                pos,
                has_nulls.then_some(valid_word),
                count_nans,
                &mut min_state,
                &mut max_state,
                &mut counts,
            );
            pos += chunk;
            continue;
        }

        let mut block_min = key_max_sentinel;
        let mut block_max = key_min_sentinel;
        let mut block_counts = NanCounts::default();
        // SAFETY: `pos + 64 <= n == bits_slice.len()`.
        unsafe {
            let ptr = bits_slice.as_ptr().add(pos);
            if !has_nulls {
                let v0 = _mm256_loadu_si256(ptr.cast());
                let v1 = _mm256_loadu_si256(ptr.add(16).cast());
                let v2 = _mm256_loadu_si256(ptr.add(32).cast());
                let v3 = _mm256_loadu_si256(ptr.add(48).cast());
                let n0 = _mm256_cmpgt_epi16(_mm256_and_si256(v0, abs_mask), inf_v);
                let n1 = _mm256_cmpgt_epi16(_mm256_and_si256(v1, abs_mask), inf_v);
                let n2 = _mm256_cmpgt_epi16(_mm256_and_si256(v2, abs_mask), inf_v);
                let n3 = _mm256_cmpgt_epi16(_mm256_and_si256(v3, abs_mask), inf_v);
                let m = _mm_movemask_epi8(_mm_packs_epi16(
                    _mm256_castsi256_si128(n0),
                    _mm256_extracti128_si256::<1>(n0),
                )) | _mm_movemask_epi8(_mm_packs_epi16(
                    _mm256_castsi256_si128(n1),
                    _mm256_extracti128_si256::<1>(n1),
                )) | _mm_movemask_epi8(_mm_packs_epi16(
                    _mm256_castsi256_si128(n2),
                    _mm256_extracti128_si256::<1>(n2),
                )) | _mm_movemask_epi8(_mm_packs_epi16(
                    _mm256_castsi256_si128(n3),
                    _mm256_extracti128_si256::<1>(n3),
                ));
                if m == 0 {
                    let k0 = _mm256_xor_si256(
                        v0,
                        _mm256_and_si256(_mm256_srai_epi16::<15>(v0), xor_mask_const),
                    );
                    let k1 = _mm256_xor_si256(
                        v1,
                        _mm256_and_si256(_mm256_srai_epi16::<15>(v1), xor_mask_const),
                    );
                    let k2 = _mm256_xor_si256(
                        v2,
                        _mm256_and_si256(_mm256_srai_epi16::<15>(v2), xor_mask_const),
                    );
                    let k3 = _mm256_xor_si256(
                        v3,
                        _mm256_and_si256(_mm256_srai_epi16::<15>(v3), xor_mask_const),
                    );
                    block_min =
                        _mm256_min_epi16(_mm256_min_epi16(k0, k1), _mm256_min_epi16(k2, k3));
                    block_max =
                        _mm256_max_epi16(_mm256_max_epi16(k0, k1), _mm256_max_epi16(k2, k3));
                } else {
                    for q in 0..4usize {
                        process_16(
                            _mm256_loadu_si256(ptr.add(q * 16).cast()),
                            u16::MAX,
                            &mut block_min,
                            &mut block_max,
                            &mut block_counts,
                        );
                    }
                }
            } else {
                for q in 0..4usize {
                    let vm = ((valid_word >> (q * 16)) & 0xFFFF) as u16;
                    if vm != 0 {
                        process_16(
                            _mm256_loadu_si256(ptr.add(q * 16).cast()),
                            vm,
                            &mut block_min,
                            &mut block_max,
                            &mut block_counts,
                        );
                    }
                }
            }
        }
        if count_nans {
            counts.total += block_counts.total;
            counts.negative += block_counts.negative;
        }
        let bmin = hmin_epi16_avx2(block_min);
        let bmax = hmax_epi16_avx2(block_max);
        if bmin != i16::MAX && min_state.is_none_or(|(cur, _)| bmin < cur) {
            let idx = find_first_u16_key(
                &bits_slice[pos..pos + 64],
                pos,
                has_nulls.then_some(valid_word),
                bmin,
            );
            min_state = Some((bmin, idx));
        }
        if bmax != i16::MIN && max_state.is_none_or(|(cur, _)| bmax > cur) {
            let idx = find_first_u16_key(
                &bits_slice[pos..pos + 64],
                pos,
                has_nulls.then_some(valid_word),
                bmax,
            );
            max_state = Some((bmax, idx));
        }
        pos += 64;
    }

    (min_state, max_state, counts)
}

// ---------------------------------------------------------------------------
// 32-bit / 64-bit integer AVX-512 & AVX2 kernels (generated via macros)
// ---------------------------------------------------------------------------

macro_rules! define_int_avx512_extrema {
    ($fn_name:ident, $ty:ty, $load:ident, $min_op:ident, $mask_mov:ident,
     $max_op:ident, $red_min:ident, $red_max:ident,
     $set1_lane:ident, $lanes:expr, $mask_ty:ty, $mask_all:expr) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f,avx512bw")]
        pub(super) unsafe fn $fn_name(
            values: &[$ty],
            nulls: Option<(&[u8], usize)>,
        ) -> (Option<usize>, Option<usize>) {
            use std::arch::x86_64::*;

            const BLOCK_LEN: usize = 256;
            let n = values.len();
            let mut min_state: Option<($ty, usize)> = None;
            let mut max_state: Option<($ty, usize)> = None;

            let mut pos = 0usize;
            while pos < n {
                let chunk = (n - pos).min(64);
                let (valid_word, has_nulls) = match nulls {
                    None => (u64::MAX, false),
                    Some((bitmap, bit_offset)) => {
                        let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                        (w, true)
                    }
                };
                if valid_word == 0 {
                    pos += chunk;
                    continue;
                }
                if chunk < 64 {
                    scan_int_scalar_tail(
                        &values[pos..pos + chunk],
                        pos,
                        has_nulls.then_some(valid_word),
                        &mut min_state,
                        &mut max_state,
                    );
                    pos += chunk;
                    continue;
                }

                let span = if n - pos >= BLOCK_LEN { BLOCK_LEN } else { 64 };
                // SAFETY: `pos + span <= n == values.len()`.
                let (bmin, bmax) = unsafe {
                    let ptr = values.as_ptr().add(pos);
                    if !has_nulls {
                        let mut bmin0 = $load(ptr.cast());
                        let mut bmax0 = bmin0;
                        let mut bmin1 = $load(ptr.add($lanes).cast());
                        let mut bmax1 = bmin1;
                        let mut off = $lanes * 2;
                        while off < span {
                            let va = $load(ptr.add(off).cast());
                            let vb = $load(ptr.add(off + $lanes).cast());
                            bmin0 = $min_op(bmin0, va);
                            bmin1 = $min_op(bmin1, vb);
                            bmax0 = $max_op(bmax0, va);
                            bmax1 = $max_op(bmax1, vb);
                            off += $lanes * 2;
                        }
                        (
                            $red_min($min_op(bmin0, bmin1)),
                            $red_max($max_op(bmax0, bmax1)),
                        )
                    } else {
                        let bitmap = nulls.unwrap().0;
                        let bit_offset = nulls.unwrap().1;
                        let mut acc_min = $set1_lane(<$ty>::MAX as _);
                        let mut acc_max = $set1_lane(<$ty>::MIN as _);
                        for sub in (0..span).step_by(64) {
                            let w = if sub == 0 {
                                valid_word
                            } else {
                                read_validity_u64(bitmap, bit_offset + pos + sub, 64)
                            };
                            if w == 0 {
                                continue;
                            }
                            let quads = 64 / $lanes;
                            for q in 0..quads {
                                let raw_m = (w >> (q * $lanes)) as $mask_ty;
                                if raw_m == 0 {
                                    continue;
                                }
                                let v = $load(ptr.add(sub + q * $lanes).cast());
                                if raw_m == $mask_all {
                                    acc_min = $min_op(acc_min, v);
                                    acc_max = $max_op(acc_max, v);
                                } else {
                                    let v_min = $mask_mov($set1_lane(<$ty>::MAX as _), raw_m, v);
                                    let v_max = $mask_mov($set1_lane(<$ty>::MIN as _), raw_m, v);
                                    acc_min = $min_op(acc_min, v_min);
                                    acc_max = $max_op(acc_max, v_max);
                                }
                            }
                        }
                        ($red_min(acc_min), $red_max(acc_max))
                    }
                };

                if min_state.is_none_or(|(cur, _)| bmin < cur) {
                    let idx = find_first_val_in_span(values, pos, span, nulls, bmin);
                    min_state = Some((bmin, idx));
                }
                if max_state.is_none_or(|(cur, _)| bmax > cur) {
                    let idx = find_first_val_in_span(values, pos, span, nulls, bmax);
                    max_state = Some((bmax, idx));
                }
                pos += span;
            }

            (min_state.map(|(_, i)| i), max_state.map(|(_, i)| i))
        }
    };
}

define_int_avx512_extrema!(
    i32_extrema_avx512,
    i32,
    _mm512_loadu_si512,
    _mm512_min_epi32,
    _mm512_mask_mov_epi32,
    _mm512_max_epi32,
    _mm512_reduce_min_epi32,
    _mm512_reduce_max_epi32,
    _mm512_set1_epi32,
    16,
    u16,
    u16::MAX
);

define_int_avx512_extrema!(
    u32_extrema_avx512,
    u32,
    _mm512_loadu_si512,
    _mm512_min_epu32,
    _mm512_mask_mov_epi32,
    _mm512_max_epu32,
    _mm512_reduce_min_epu32,
    _mm512_reduce_max_epu32,
    _mm512_set1_epi32,
    16,
    u16,
    u16::MAX
);

define_int_avx512_extrema!(
    i64_extrema_avx512,
    i64,
    _mm512_loadu_si512,
    _mm512_min_epi64,
    _mm512_mask_mov_epi64,
    _mm512_max_epi64,
    _mm512_reduce_min_epi64,
    _mm512_reduce_max_epi64,
    _mm512_set1_epi64,
    8,
    u8,
    u8::MAX
);

define_int_avx512_extrema!(
    u64_extrema_avx512,
    u64,
    _mm512_loadu_si512,
    _mm512_min_epu64,
    _mm512_mask_mov_epi64,
    _mm512_max_epu64,
    _mm512_reduce_min_epu64,
    _mm512_reduce_max_epu64,
    _mm512_set1_epi64,
    8,
    u8,
    u8::MAX
);

macro_rules! define_int32_avx2_extrema {
    ($fn_name:ident, $ty:ty, $min_op:ident, $max_op:ident, $hmin_fn:ident, $hmax_fn:ident) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn $fn_name(
            values: &[$ty],
            nulls: Option<(&[u8], usize)>,
        ) -> (Option<usize>, Option<usize>) {
            use std::arch::x86_64::*;

            const BLOCK_LEN: usize = 256;
            let n = values.len();
            let mut min_state: Option<($ty, usize)> = None;
            let mut max_state: Option<($ty, usize)> = None;
            let bit_select = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let pos_inf = _mm256_set1_epi32(<$ty>::MAX as i32);
            let neg_inf = _mm256_set1_epi32(<$ty>::MIN as i32);

            let mut pos = 0usize;
            while pos < n {
                let chunk = (n - pos).min(64);
                let (valid_word, has_nulls) = match nulls {
                    None => (u64::MAX, false),
                    Some((bitmap, bit_offset)) => {
                        let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                        (w, true)
                    }
                };
                if valid_word == 0 {
                    pos += chunk;
                    continue;
                }
                if chunk < 64 {
                    scan_int_scalar_tail(
                        &values[pos..pos + chunk],
                        pos,
                        has_nulls.then_some(valid_word),
                        &mut min_state,
                        &mut max_state,
                    );
                    pos += chunk;
                    continue;
                }

                let span = if n - pos >= BLOCK_LEN { BLOCK_LEN } else { 64 };
                // SAFETY: `pos + span <= n == values.len()`.
                let (bmin, bmax) = unsafe {
                    let ptr = values.as_ptr().add(pos);
                    if !has_nulls {
                        let mut bmin0 = _mm256_loadu_si256(ptr.cast());
                        let mut bmax0 = bmin0;
                        let mut bmin1 = _mm256_loadu_si256(ptr.add(8).cast());
                        let mut bmax1 = bmin1;
                        let mut off = 16usize;
                        while off < span {
                            let va = _mm256_loadu_si256(ptr.add(off).cast());
                            let vb = _mm256_loadu_si256(ptr.add(off + 8).cast());
                            bmin0 = $min_op(bmin0, va);
                            bmin1 = $min_op(bmin1, vb);
                            bmax0 = $max_op(bmax0, va);
                            bmax1 = $max_op(bmax1, vb);
                            off += 16;
                        }
                        (
                            $hmin_fn($min_op(bmin0, bmin1)),
                            $hmax_fn($max_op(bmax0, bmax1)),
                        )
                    } else {
                        let bitmap = nulls.unwrap().0;
                        let bit_offset = nulls.unwrap().1;
                        let mut bmin = pos_inf;
                        let mut bmax = neg_inf;
                        for sub in (0..span).step_by(64) {
                            let w = if sub == 0 {
                                valid_word
                            } else {
                                read_validity_u64(bitmap, bit_offset + pos + sub, 64)
                            };
                            if w == 0 {
                                continue;
                            }
                            for q in 0..8usize {
                                let vb = (w >> (q * 8)) as u8;
                                if vb == 0 {
                                    continue;
                                }
                                let v = _mm256_loadu_si256(ptr.add(sub + q * 8).cast());
                                if vb == u8::MAX {
                                    bmin = $min_op(bmin, v);
                                    bmax = $max_op(bmax, v);
                                } else {
                                    let bv = _mm256_set1_epi32(i32::from(vb));
                                    let is_valid = _mm256_cmpeq_epi32(
                                        _mm256_and_si256(bv, bit_select),
                                        bit_select,
                                    );
                                    let v_min = _mm256_blendv_epi8(pos_inf, v, is_valid);
                                    let v_max = _mm256_blendv_epi8(neg_inf, v, is_valid);
                                    bmin = $min_op(bmin, v_min);
                                    bmax = $max_op(bmax, v_max);
                                }
                            }
                        }
                        ($hmin_fn(bmin), $hmax_fn(bmax))
                    }
                };

                if min_state.is_none_or(|(cur, _)| bmin < cur) {
                    let idx = find_first_val_in_span(values, pos, span, nulls, bmin);
                    min_state = Some((bmin, idx));
                }
                if max_state.is_none_or(|(cur, _)| bmax > cur) {
                    let idx = find_first_val_in_span(values, pos, span, nulls, bmax);
                    max_state = Some((bmax, idx));
                }
                pos += span;
            }

            (min_state.map(|(_, i)| i), max_state.map(|(_, i)| i))
        }
    };
}

define_int32_avx2_extrema!(
    i32_extrema_avx2,
    i32,
    _mm256_min_epi32,
    _mm256_max_epi32,
    hmin_i32_avx2,
    hmax_i32_avx2
);
define_int32_avx2_extrema!(
    u32_extrema_avx2,
    u32,
    _mm256_min_epu32,
    _mm256_max_epu32,
    hmin_u32_avx2,
    hmax_u32_avx2
);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmin_i32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let m128 = _mm_min_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let m64 = _mm_min_epi32(m128, _mm_srli_si128::<8>(m128));
    _mm_cvtsi128_si32(_mm_min_epi32(m64, _mm_srli_si128::<4>(m64)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax_i32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let m128 = _mm_max_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let m64 = _mm_max_epi32(m128, _mm_srli_si128::<8>(m128));
    _mm_cvtsi128_si32(_mm_max_epi32(m64, _mm_srli_si128::<4>(m64)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmin_u32_avx2(v: std::arch::x86_64::__m256i) -> u32 {
    use std::arch::x86_64::*;
    let m128 = _mm_min_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let m64 = _mm_min_epu32(m128, _mm_srli_si128::<8>(m128));
    _mm_cvtsi128_si32(_mm_min_epu32(m64, _mm_srli_si128::<4>(m64))) as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax_u32_avx2(v: std::arch::x86_64::__m256i) -> u32 {
    use std::arch::x86_64::*;
    let m128 = _mm_max_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let m64 = _mm_max_epu32(m128, _mm_srli_si128::<8>(m128));
    _mm_cvtsi128_si32(_mm_max_epu32(m64, _mm_srli_si128::<4>(m64))) as u32
}

macro_rules! define_int64_avx2_extrema {
    ($fn_name:ident, $ty:ty, $min_op:ident, $max_op:ident, $hmin_fn:ident, $hmax_fn:ident) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn $fn_name(
            values: &[$ty],
            nulls: Option<(&[u8], usize)>,
        ) -> (Option<usize>, Option<usize>) {
            use std::arch::x86_64::*;

            const BLOCK_LEN: usize = 256;
            let n = values.len();
            let mut min_state: Option<($ty, usize)> = None;
            let mut max_state: Option<($ty, usize)> = None;
            let bit_select = _mm256_setr_epi64x(1, 2, 4, 8);
            let pos_inf = _mm256_set1_epi64x(<$ty>::MAX as i64);
            let neg_inf = _mm256_set1_epi64x(<$ty>::MIN as i64);

            let mut pos = 0usize;
            while pos < n {
                let chunk = (n - pos).min(64);
                let (valid_word, has_nulls) = match nulls {
                    None => (u64::MAX, false),
                    Some((bitmap, bit_offset)) => {
                        let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                        (w, true)
                    }
                };
                if valid_word == 0 {
                    pos += chunk;
                    continue;
                }
                if chunk < 64 {
                    scan_int_scalar_tail(
                        &values[pos..pos + chunk],
                        pos,
                        has_nulls.then_some(valid_word),
                        &mut min_state,
                        &mut max_state,
                    );
                    pos += chunk;
                    continue;
                }

                let span = if n - pos >= BLOCK_LEN { BLOCK_LEN } else { 64 };
                // SAFETY: `pos + span <= n == values.len()`.
                let (bmin, bmax) = unsafe {
                    let ptr = values.as_ptr().add(pos);
                    if !has_nulls {
                        let mut bmin0 = _mm256_loadu_si256(ptr.cast());
                        let mut bmax0 = bmin0;
                        let mut bmin1 = _mm256_loadu_si256(ptr.add(4).cast());
                        let mut bmax1 = bmin1;
                        let mut off = 8usize;
                        while off < span {
                            let va = _mm256_loadu_si256(ptr.add(off).cast());
                            let vb = _mm256_loadu_si256(ptr.add(off + 4).cast());
                            bmin0 = $min_op(bmin0, va);
                            bmin1 = $min_op(bmin1, vb);
                            bmax0 = $max_op(bmax0, va);
                            bmax1 = $max_op(bmax1, vb);
                            off += 8;
                        }
                        (
                            $hmin_fn($min_op(bmin0, bmin1)),
                            $hmax_fn($max_op(bmax0, bmax1)),
                        )
                    } else {
                        let bitmap = nulls.unwrap().0;
                        let bit_offset = nulls.unwrap().1;
                        let mut bmin = pos_inf;
                        let mut bmax = neg_inf;
                        for sub in (0..span).step_by(64) {
                            let w = if sub == 0 {
                                valid_word
                            } else {
                                read_validity_u64(bitmap, bit_offset + pos + sub, 64)
                            };
                            if w == 0 {
                                continue;
                            }
                            for q in 0..16usize {
                                let vb = (w >> (q * 4)) as u8;
                                if vb == 0 {
                                    continue;
                                }
                                let v = _mm256_loadu_si256(ptr.add(sub + q * 4).cast());
                                if vb == 0xF {
                                    bmin = $min_op(bmin, v);
                                    bmax = $max_op(bmax, v);
                                } else {
                                    let bv = _mm256_set1_epi64x(i64::from(vb));
                                    let is_valid = _mm256_cmpeq_epi64(
                                        _mm256_and_si256(bv, bit_select),
                                        bit_select,
                                    );
                                    let v_min = _mm256_blendv_epi8(pos_inf, v, is_valid);
                                    let v_max = _mm256_blendv_epi8(neg_inf, v, is_valid);
                                    bmin = $min_op(bmin, v_min);
                                    bmax = $max_op(bmax, v_max);
                                }
                            }
                        }
                        ($hmin_fn(bmin), $hmax_fn(bmax))
                    }
                };

                if min_state.is_none_or(|(cur, _)| bmin < cur) {
                    let idx = find_first_val_in_span(values, pos, span, nulls, bmin);
                    min_state = Some((bmin, idx));
                }
                if max_state.is_none_or(|(cur, _)| bmax > cur) {
                    let idx = find_first_val_in_span(values, pos, span, nulls, bmax);
                    max_state = Some((bmax, idx));
                }
                pos += span;
            }

            (min_state.map(|(_, i)| i), max_state.map(|(_, i)| i))
        }
    };
}

define_int64_avx2_extrema!(
    i64_extrema_avx2,
    i64,
    i64_min_avx2,
    i64_max_avx2,
    hmin_i64_avx2,
    hmax_i64_avx2
);
define_int64_avx2_extrema!(
    u64_extrema_avx2,
    u64,
    u64_min_avx2,
    u64_max_avx2,
    hmin_u64_avx2,
    hmax_u64_avx2
);

#[allow(dead_code)]
fn _keep_imports() {
    let _ = (f16::ZERO, scan_i64_range_scalar, validity_bytes_and_offset);
}
