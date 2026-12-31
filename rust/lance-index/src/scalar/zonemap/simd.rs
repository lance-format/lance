// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Portable branchless SIMD and zero-allocation slice kernels for [`super::soa::ZoneMapSoa`].

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{
    vandq_u32, vandq_u64, vcgeq_s32, vcgeq_s64, vcgeq_u32, vcgeq_u64, vcleq_s32, vcleq_s64,
    vcleq_u32, vcleq_u64, vdupq_n_s32, vdupq_n_s64, vdupq_n_u32, vdupq_n_u64, vgetq_lane_u32,
    vgetq_lane_u64, vld1q_s32, vld1q_s64, vld1q_u32, vld1q_u64,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256i, _mm256_andnot_si256, _mm256_castsi256_pd, _mm256_castsi256_ps, _mm256_cmpgt_epi32,
    _mm256_cmpgt_epi64, _mm256_loadu_si256, _mm256_movemask_pd, _mm256_movemask_ps,
    _mm256_or_si256, _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_xor_si256,
};

/// Maximum probe count for running direct passes in `IsIn`; larger lists use
/// sort + dedup + single envelope + binary search.
pub(super) const IS_IN_DIRECT_SIMD_LIMIT: usize = 16;

/// Evaluate `(maxs[i] >= lo) & (mins[i] <= hi)` independently (NO `lo > hi`
/// short-circuit!) and merge `(hit & has_both) | missing_comp` into `matched`.
pub(super) fn eval_i64_independent_simd(
    mins: &[i64],
    maxs: &[i64],
    lo: Option<i64>,
    hi: Option<i64>,
    has_both: &[u64],
    missing_comp: &[u64],
    matched: &mut [u64],
) {
    let (Some(lo_v), Some(hi_v)) = (lo, hi) else {
        for (m, &mc) in matched.iter_mut().zip(missing_comp) {
            *m |= mc;
        }
        return;
    };
    let n_words = mins.len().min(maxs.len()).div_ceil(64);
    eval_i64_raw_simd_words(mins, maxs, lo_v, hi_v, |w, hits| {
        matched[w] |= (hits & has_both[w]) | missing_comp[w];
    });
    for w in n_words..matched.len() {
        matched[w] |= missing_comp[w];
    }
}

pub(super) fn eval_u64_independent_simd(
    mins: &[u64],
    maxs: &[u64],
    lo: Option<u64>,
    hi: Option<u64>,
    has_both: &[u64],
    missing_comp: &[u64],
    matched: &mut [u64],
) {
    let (Some(lo_v), Some(hi_v)) = (lo, hi) else {
        for (m, &mc) in matched.iter_mut().zip(missing_comp) {
            *m |= mc;
        }
        return;
    };
    let n_words = mins.len().min(maxs.len()).div_ceil(64);
    eval_u64_raw_simd_words(mins, maxs, lo_v, hi_v, |w, hits| {
        matched[w] |= (hits & has_both[w]) | missing_comp[w];
    });
    for w in n_words..matched.len() {
        matched[w] |= missing_comp[w];
    }
}

pub(super) fn eval_u64_stage1_bounded_simd(
    mins: &[u64],
    maxs: &[u64],
    lo_v: u64,
    hi_v: u64,
    has_both: &[u64],
    out_candidates: &mut [u64],
) {
    let n_words = mins.len().min(maxs.len()).div_ceil(64);
    eval_u64_raw_simd_words(mins, maxs, lo_v, hi_v, |w, hits| {
        out_candidates[w] =
            (out_candidates[w] | hits) & has_both.get(w).copied().unwrap_or(u64::MAX);
    });
    for w in n_words..out_candidates.len().min(has_both.len()) {
        out_candidates[w] &= has_both[w];
    }
}

pub(super) fn eval_i32_independent_simd(
    mins: &[i32],
    maxs: &[i32],
    lo: Option<i32>,
    hi: Option<i32>,
    has_both: &[u64],
    missing_comp: &[u64],
    matched: &mut [u64],
) {
    let (Some(lo_v), Some(hi_v)) = (lo, hi) else {
        for (m, &mc) in matched.iter_mut().zip(missing_comp) {
            *m |= mc;
        }
        return;
    };
    let n_words = mins.len().min(maxs.len()).div_ceil(64);
    eval_i32_raw_simd_words(mins, maxs, lo_v, hi_v, |w, hits| {
        matched[w] |= (hits & has_both[w]) | missing_comp[w];
    });
    for w in n_words..matched.len() {
        matched[w] |= missing_comp[w];
    }
}

pub(super) fn eval_u32_independent_simd(
    mins: &[u32],
    maxs: &[u32],
    lo: Option<u32>,
    hi: Option<u32>,
    has_both: &[u64],
    missing_comp: &[u64],
    matched: &mut [u64],
) {
    let (Some(lo_v), Some(hi_v)) = (lo, hi) else {
        for (m, &mc) in matched.iter_mut().zip(missing_comp) {
            *m |= mc;
        }
        return;
    };
    let n_words = mins.len().min(maxs.len()).div_ceil(64);
    eval_u32_raw_simd_words(mins, maxs, lo_v, hi_v, |w, hits| {
        matched[w] |= (hits & has_both[w]) | missing_comp[w];
    });
    for w in n_words..matched.len() {
        matched[w] |= missing_comp[w];
    }
}

/// Zero-allocation independent bound evaluator for `Ord` primitive buffers
/// (`i8`, `i16`, `u8`, `u16`, `i128` / `Decimal128`, `i256` / `Decimal256`).
/// Evaluates lower and upper bounds independently (NO `lo > hi` short-circuit)
/// and always ORs `missing_comp`.
pub(super) fn eval_ord_independent<T: Copy + Ord>(
    mins: &[T],
    maxs: &[T],
    lo: Option<(T, bool /*inclusive*/)>,
    hi: Option<(T, bool /*inclusive*/)>,
    has_both: &[u64],
    missing_comp: &[u64],
    matched: &mut [u64],
) {
    for (m, &mc) in matched.iter_mut().zip(missing_comp) {
        *m |= mc;
    }
    let z = mins.len().min(maxs.len());
    for (word_idx, &hb) in has_both.iter().enumerate() {
        let mut bits = hb;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let i = word_idx * 64 + tz;
            if i < z {
                let above_lo = match lo {
                    None => true,
                    Some((v, true)) => maxs[i] >= v,
                    Some((v, false)) => maxs[i] > v,
                };
                if above_lo {
                    let below_hi = match hi {
                        None => true,
                        Some((v, true)) => mins[i] <= v,
                        Some((v, false)) => mins[i] < v,
                    };
                    if below_hi {
                        matched[word_idx] |= 1u64 << tz;
                    }
                }
            }
            bits &= bits - 1;
        }
    }
}

/// Zero-allocation `IsIn` evaluator for `Ord` primitive buffers (`i8`, `i16`,
/// `u8`, `u16`, `i128`, `i256`).
pub(super) fn eval_ord_in<T: Copy + Ord>(
    mins: &[T],
    maxs: &[T],
    probes: &mut Vec<T>,
    has_both: &[u64],
    matched: &mut [u64],
) {
    if probes.is_empty() {
        return;
    }
    let z = mins.len().min(maxs.len());
    probes.sort_unstable();
    probes.dedup();
    let lo_p = probes[0];
    let hi_p = *probes.last().unwrap();
    for (word_idx, &hb) in has_both.iter().enumerate() {
        let mut bits = hb;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let i = word_idx * 64 + tz;
            if i < z && maxs[i] >= lo_p && mins[i] <= hi_p {
                let idx = probes.partition_point(|&p| p < mins[i]);
                if idx < probes.len() && probes[idx] <= maxs[i] {
                    matched[word_idx] |= 1u64 << tz;
                }
            }
            bits &= bits - 1;
        }
    }
}

pub(super) fn eval_i64_in_simd(
    mins: &[i64],
    maxs: &[i64],
    probes: &mut Vec<i64>,
    has_both: &[u64],
    matched: &mut [u64],
) {
    if probes.is_empty() {
        return;
    }
    if probes.len() <= IS_IN_DIRECT_SIMD_LIMIT {
        for &v in probes.iter() {
            eval_i64_raw_simd_words(mins, maxs, v, v, |w, hits| {
                matched[w] |= hits & has_both[w];
            });
        }
        return;
    }
    let z = mins.len();
    probes.sort_unstable();
    probes.dedup();
    let lo_p = probes[0];
    let hi_p = *probes.last().unwrap();
    eval_i64_raw_simd_words(mins, maxs, lo_p, hi_p, |word_idx, cand| {
        if word_idx >= has_both.len() {
            return;
        }
        let mut bits = cand & has_both[word_idx];
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let i = word_idx * 64 + tz;
            if i < z {
                let idx = probes.partition_point(|&p| p < mins[i]);
                if idx < probes.len() && probes[idx] <= maxs[i] {
                    matched[word_idx] |= 1u64 << tz;
                }
            }
            bits &= bits - 1;
        }
    });
}

pub(super) fn eval_u64_in_simd(
    mins: &[u64],
    maxs: &[u64],
    probes: &mut Vec<u64>,
    has_both: &[u64],
    matched: &mut [u64],
) {
    if probes.is_empty() {
        return;
    }
    if probes.len() <= IS_IN_DIRECT_SIMD_LIMIT {
        for &v in probes.iter() {
            eval_u64_raw_simd_words(mins, maxs, v, v, |w, hits| {
                matched[w] |= hits & has_both[w];
            });
        }
        return;
    }
    let z = mins.len();
    probes.sort_unstable();
    probes.dedup();
    let lo_p = probes[0];
    let hi_p = *probes.last().unwrap();
    eval_u64_raw_simd_words(mins, maxs, lo_p, hi_p, |word_idx, cand| {
        if word_idx >= has_both.len() {
            return;
        }
        let mut bits = cand & has_both[word_idx];
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let i = word_idx * 64 + tz;
            if i < z {
                let idx = probes.partition_point(|&p| p < mins[i]);
                if idx < probes.len() && probes[idx] <= maxs[i] {
                    matched[word_idx] |= 1u64 << tz;
                }
            }
            bits &= bits - 1;
        }
    });
}

pub(super) fn eval_i32_in_simd(
    mins: &[i32],
    maxs: &[i32],
    probes: &mut Vec<i32>,
    has_both: &[u64],
    matched: &mut [u64],
) {
    if probes.is_empty() {
        return;
    }
    if probes.len() <= IS_IN_DIRECT_SIMD_LIMIT {
        for &v in probes.iter() {
            eval_i32_raw_simd_words(mins, maxs, v, v, |w, hits| {
                matched[w] |= hits & has_both[w];
            });
        }
        return;
    }
    let z = mins.len();
    probes.sort_unstable();
    probes.dedup();
    let lo_p = probes[0];
    let hi_p = *probes.last().unwrap();
    eval_i32_raw_simd_words(mins, maxs, lo_p, hi_p, |word_idx, cand| {
        if word_idx >= has_both.len() {
            return;
        }
        let mut bits = cand & has_both[word_idx];
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let i = word_idx * 64 + tz;
            if i < z {
                let idx = probes.partition_point(|&p| p < mins[i]);
                if idx < probes.len() && probes[idx] <= maxs[i] {
                    matched[word_idx] |= 1u64 << tz;
                }
            }
            bits &= bits - 1;
        }
    });
}

pub(super) fn eval_u32_in_simd(
    mins: &[u32],
    maxs: &[u32],
    probes: &mut Vec<u32>,
    has_both: &[u64],
    matched: &mut [u64],
) {
    if probes.is_empty() {
        return;
    }
    if probes.len() <= IS_IN_DIRECT_SIMD_LIMIT {
        for &v in probes.iter() {
            eval_u32_raw_simd_words(mins, maxs, v, v, |w, hits| {
                matched[w] |= hits & has_both[w];
            });
        }
        return;
    }
    let z = mins.len();
    probes.sort_unstable();
    probes.dedup();
    let lo_p = probes[0];
    let hi_p = *probes.last().unwrap();
    eval_u32_raw_simd_words(mins, maxs, lo_p, hi_p, |word_idx, cand| {
        if word_idx >= has_both.len() {
            return;
        }
        let mut bits = cand & has_both[word_idx];
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let i = word_idx * 64 + tz;
            if i < z {
                let idx = probes.partition_point(|&p| p < mins[i]);
                if idx < probes.len() && probes[idx] <= maxs[i] {
                    matched[word_idx] |= 1u64 << tz;
                }
            }
            bits &= bits - 1;
        }
    });
}

fn eval_raw_scalar_words<T: Copy + Ord, F: FnMut(usize, u64)>(
    mins: &[T],
    maxs: &[T],
    lo_v: T,
    hi_v: T,
    mut on_word: F,
) {
    let z = mins.len().min(maxs.len());
    let full_words = z / 64;
    for w in 0..full_words {
        let base = w * 64;
        let mut word = 0u64;
        for bit in 0..64 {
            let i = base + bit;
            if maxs[i] >= lo_v && mins[i] <= hi_v {
                word |= 1u64 << bit;
            }
        }
        on_word(w, word);
    }
    let rem = z % 64;
    if rem > 0 {
        let base = full_words * 64;
        let mut word = 0u64;
        for bit in 0..rem {
            let i = base + bit;
            if maxs[i] >= lo_v && mins[i] <= hi_v {
                word |= 1u64 << bit;
            }
        }
        on_word(full_words, word);
    }
}

#[cfg(test)]
pub(super) fn eval_i64_raw_simd(mins: &[i64], maxs: &[i64], lo_v: i64, hi_v: i64, out: &mut [u64]) {
    eval_i64_raw_simd_words(mins, maxs, lo_v, hi_v, |w, hits| {
        out[w] |= hits;
    });
}

#[inline]
fn eval_i64_raw_simd_words<F: FnMut(usize, u64)>(
    mins: &[i64],
    maxs: &[i64],
    lo_v: i64,
    hi_v: i64,
    on_word: F,
) {
    debug_assert_eq!(mins.len(), maxs.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { eval_i64_raw_neon_words(mins, maxs, lo_v, hi_v, on_word) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified above.
            unsafe { eval_i64_raw_avx2_words(mins, maxs, lo_v, hi_v, on_word) };
            return;
        }
    }
    #[allow(unreachable_code)]
    eval_raw_scalar_words(mins, maxs, lo_v, hi_v, on_word);
}

#[cfg(test)]
pub(super) fn eval_i64_raw_scalar(
    mins: &[i64],
    maxs: &[i64],
    lo_v: i64,
    hi_v: i64,
    out: &mut [u64],
) {
    eval_raw_scalar_words(mins, maxs, lo_v, hi_v, |w, hits| {
        out[w] |= hits;
    });
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_i64_raw_neon_words<F: FnMut(usize, u64)>(
    mins: &[i64],
    maxs: &[i64],
    lo_v: i64,
    hi_v: i64,
    mut on_word: F,
) {
    let z = mins.len().min(maxs.len());
    let full_words = z / 64;
    let vlo = vdupq_n_s64(lo_v);
    let vhi = vdupq_n_s64(hi_v);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    for w in 0..full_words {
        let base = w * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit < 64 {
            // SAFETY: `base + bit + 2 <= (w + 1) * 64 <= z <= min(mins.len(), maxs.len())`
            // guarantees both 16-byte loads lie within `mins` and `maxs`; `vld1q_s64` allows
            // arbitrary alignment.
            let (mn, mx) = unsafe {
                (
                    vld1q_s64(min_ptr.add(base + bit)),
                    vld1q_s64(max_ptr.add(base + bit)),
                )
            };
            let hit = vandq_u64(vcgeq_s64(mx, vlo), vcleq_s64(mn, vhi));
            let mask = (vgetq_lane_u64(hit, 0) & 1) | ((vgetq_lane_u64(hit, 1) & 1) << 1);
            word |= mask << bit;
            bit += 2;
        }
        on_word(w, word);
    }
    let rem = z % 64;
    if rem > 0 {
        let base = full_words * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit + 2 <= rem {
            // SAFETY: `base + bit + 2 <= z <= min(mins.len(), maxs.len())`.
            let (mn, mx) = unsafe {
                (
                    vld1q_s64(min_ptr.add(base + bit)),
                    vld1q_s64(max_ptr.add(base + bit)),
                )
            };
            let hit = vandq_u64(vcgeq_s64(mx, vlo), vcleq_s64(mn, vhi));
            let mask = (vgetq_lane_u64(hit, 0) & 1) | ((vgetq_lane_u64(hit, 1) & 1) << 1);
            word |= mask << bit;
            bit += 2;
        }
        while bit < rem {
            let i = base + bit;
            if maxs[i] >= lo_v && mins[i] <= hi_v {
                word |= 1u64 << bit;
            }
            bit += 1;
        }
        on_word(full_words, word);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_i64_raw_avx2_words<F: FnMut(usize, u64)>(
    mins: &[i64],
    maxs: &[i64],
    lo_v: i64,
    hi_v: i64,
    mut on_word: F,
) {
    let z = mins.len().min(maxs.len());
    let full_words = z / 64;
    let vlo = _mm256_set1_epi64x(lo_v);
    let vhi = _mm256_set1_epi64x(hi_v);
    let all_ones = _mm256_set1_epi64x(-1);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    for w in 0..full_words {
        let base = w * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit < 64 {
            // SAFETY: `base + bit + 4 <= (w + 1) * 64 <= z <= min(mins.len(), maxs.len())`
            // guarantees both 32-byte unaligned loads lie within `mins` and `maxs`.
            let (mn, mx) = unsafe {
                (
                    _mm256_loadu_si256(min_ptr.add(base + bit) as *const __m256i),
                    _mm256_loadu_si256(max_ptr.add(base + bit) as *const __m256i),
                )
            };
            // hit <=> !(lo > mx) & !(mn > hi) <=> !((lo > mx) | (mn > hi))
            let fail = _mm256_or_si256(_mm256_cmpgt_epi64(vlo, mx), _mm256_cmpgt_epi64(mn, vhi));
            let hit = _mm256_andnot_si256(fail, all_ones);
            let mask = (_mm256_movemask_pd(_mm256_castsi256_pd(hit)) as u32) as u64;
            word |= mask << bit;
            bit += 4;
        }
        on_word(w, word);
    }
    let rem = z % 64;
    if rem > 0 {
        let base = full_words * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit + 4 <= rem {
            // SAFETY: `base + bit + 4 <= z <= min(mins.len(), maxs.len())`.
            let (mn, mx) = unsafe {
                (
                    _mm256_loadu_si256(min_ptr.add(base + bit) as *const __m256i),
                    _mm256_loadu_si256(max_ptr.add(base + bit) as *const __m256i),
                )
            };
            let fail = _mm256_or_si256(_mm256_cmpgt_epi64(vlo, mx), _mm256_cmpgt_epi64(mn, vhi));
            let hit = _mm256_andnot_si256(fail, all_ones);
            let mask = (_mm256_movemask_pd(_mm256_castsi256_pd(hit)) as u32) as u64;
            word |= mask << bit;
            bit += 4;
        }
        while bit < rem {
            let i = base + bit;
            if maxs[i] >= lo_v && mins[i] <= hi_v {
                word |= 1u64 << bit;
            }
            bit += 1;
        }
        on_word(full_words, word);
    }
}

#[cfg(test)]
pub(super) fn eval_u64_raw_simd(mins: &[u64], maxs: &[u64], lo_v: u64, hi_v: u64, out: &mut [u64]) {
    eval_u64_raw_simd_words(mins, maxs, lo_v, hi_v, |w, hits| {
        out[w] |= hits;
    });
}

#[inline]
fn eval_u64_raw_simd_words<F: FnMut(usize, u64)>(
    mins: &[u64],
    maxs: &[u64],
    lo_v: u64,
    hi_v: u64,
    on_word: F,
) {
    debug_assert_eq!(mins.len(), maxs.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { eval_u64_raw_neon_words(mins, maxs, lo_v, hi_v, on_word) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified above.
            unsafe { eval_u64_raw_avx2_words(mins, maxs, lo_v, hi_v, on_word) };
            return;
        }
    }
    #[allow(unreachable_code)]
    eval_raw_scalar_words(mins, maxs, lo_v, hi_v, on_word);
}

#[cfg(test)]
pub(super) fn eval_u64_raw_scalar(
    mins: &[u64],
    maxs: &[u64],
    lo_v: u64,
    hi_v: u64,
    out: &mut [u64],
) {
    eval_raw_scalar_words(mins, maxs, lo_v, hi_v, |w, hits| {
        out[w] |= hits;
    });
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_u64_raw_neon_words<F: FnMut(usize, u64)>(
    mins: &[u64],
    maxs: &[u64],
    lo_v: u64,
    hi_v: u64,
    mut on_word: F,
) {
    let z = mins.len().min(maxs.len());
    let full_words = z / 64;
    let vlo = vdupq_n_u64(lo_v);
    let vhi = vdupq_n_u64(hi_v);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    for w in 0..full_words {
        let base = w * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit < 64 {
            // SAFETY: `base + bit + 2 <= (w + 1) * 64 <= z <= min(mins.len(), maxs.len())`
            // guarantees both 16-byte unaligned loads lie within `mins` and `maxs`.
            let (mn, mx) = unsafe {
                (
                    vld1q_u64(min_ptr.add(base + bit)),
                    vld1q_u64(max_ptr.add(base + bit)),
                )
            };
            let hit = vandq_u64(vcgeq_u64(mx, vlo), vcleq_u64(mn, vhi));
            let mask = (vgetq_lane_u64(hit, 0) & 1) | ((vgetq_lane_u64(hit, 1) & 1) << 1);
            word |= mask << bit;
            bit += 2;
        }
        on_word(w, word);
    }
    let rem = z % 64;
    if rem > 0 {
        let base = full_words * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit + 2 <= rem {
            // SAFETY: `base + bit + 2 <= z <= min(mins.len(), maxs.len())`.
            let (mn, mx) = unsafe {
                (
                    vld1q_u64(min_ptr.add(base + bit)),
                    vld1q_u64(max_ptr.add(base + bit)),
                )
            };
            let hit = vandq_u64(vcgeq_u64(mx, vlo), vcleq_u64(mn, vhi));
            let mask = (vgetq_lane_u64(hit, 0) & 1) | ((vgetq_lane_u64(hit, 1) & 1) << 1);
            word |= mask << bit;
            bit += 2;
        }
        while bit < rem {
            let i = base + bit;
            if maxs[i] >= lo_v && mins[i] <= hi_v {
                word |= 1u64 << bit;
            }
            bit += 1;
        }
        on_word(full_words, word);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_u64_raw_avx2_words<F: FnMut(usize, u64)>(
    mins: &[u64],
    maxs: &[u64],
    lo_v: u64,
    hi_v: u64,
    mut on_word: F,
) {
    let z = mins.len().min(maxs.len());
    let full_words = z / 64;
    let sign_bit = _mm256_set1_epi64x(i64::MIN);
    let vlo = _mm256_set1_epi64x((lo_v ^ (1u64 << 63)) as i64);
    let vhi = _mm256_set1_epi64x((hi_v ^ (1u64 << 63)) as i64);
    let all_ones = _mm256_set1_epi64x(-1);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    for w in 0..full_words {
        let base = w * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit < 64 {
            // SAFETY: `base + bit + 4 <= (w + 1) * 64 <= z <= min(mins.len(), maxs.len())`
            // guarantees both 32-byte unaligned loads lie within `mins` and `maxs`.
            let (mn_raw, mx_raw) = unsafe {
                (
                    _mm256_loadu_si256(min_ptr.add(base + bit) as *const __m256i),
                    _mm256_loadu_si256(max_ptr.add(base + bit) as *const __m256i),
                )
            };
            let mn = _mm256_xor_si256(mn_raw, sign_bit);
            let mx = _mm256_xor_si256(mx_raw, sign_bit);
            let fail = _mm256_or_si256(_mm256_cmpgt_epi64(vlo, mx), _mm256_cmpgt_epi64(mn, vhi));
            let hit = _mm256_andnot_si256(fail, all_ones);
            let mask = (_mm256_movemask_pd(_mm256_castsi256_pd(hit)) as u32) as u64;
            word |= mask << bit;
            bit += 4;
        }
        on_word(w, word);
    }
    let rem = z % 64;
    if rem > 0 {
        let base = full_words * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit + 4 <= rem {
            // SAFETY: `base + bit + 4 <= z <= min(mins.len(), maxs.len())`.
            let (mn_raw, mx_raw) = unsafe {
                (
                    _mm256_loadu_si256(min_ptr.add(base + bit) as *const __m256i),
                    _mm256_loadu_si256(max_ptr.add(base + bit) as *const __m256i),
                )
            };
            let mn = _mm256_xor_si256(mn_raw, sign_bit);
            let mx = _mm256_xor_si256(mx_raw, sign_bit);
            let fail = _mm256_or_si256(_mm256_cmpgt_epi64(vlo, mx), _mm256_cmpgt_epi64(mn, vhi));
            let hit = _mm256_andnot_si256(fail, all_ones);
            let mask = (_mm256_movemask_pd(_mm256_castsi256_pd(hit)) as u32) as u64;
            word |= mask << bit;
            bit += 4;
        }
        while bit < rem {
            let i = base + bit;
            if maxs[i] >= lo_v && mins[i] <= hi_v {
                word |= 1u64 << bit;
            }
            bit += 1;
        }
        on_word(full_words, word);
    }
}

#[cfg(test)]
pub(super) fn eval_i32_raw_simd(mins: &[i32], maxs: &[i32], lo_v: i32, hi_v: i32, out: &mut [u64]) {
    eval_i32_raw_simd_words(mins, maxs, lo_v, hi_v, |w, hits| {
        out[w] |= hits;
    });
}

#[inline]
fn eval_i32_raw_simd_words<F: FnMut(usize, u64)>(
    mins: &[i32],
    maxs: &[i32],
    lo_v: i32,
    hi_v: i32,
    on_word: F,
) {
    debug_assert_eq!(mins.len(), maxs.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { eval_i32_raw_neon_words(mins, maxs, lo_v, hi_v, on_word) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified above.
            unsafe { eval_i32_raw_avx2_words(mins, maxs, lo_v, hi_v, on_word) };
            return;
        }
    }
    #[allow(unreachable_code)]
    eval_raw_scalar_words(mins, maxs, lo_v, hi_v, on_word);
}

#[cfg(test)]
pub(super) fn eval_i32_raw_scalar(
    mins: &[i32],
    maxs: &[i32],
    lo_v: i32,
    hi_v: i32,
    out: &mut [u64],
) {
    eval_raw_scalar_words(mins, maxs, lo_v, hi_v, |w, hits| {
        out[w] |= hits;
    });
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_i32_raw_neon_words<F: FnMut(usize, u64)>(
    mins: &[i32],
    maxs: &[i32],
    lo_v: i32,
    hi_v: i32,
    mut on_word: F,
) {
    let z = mins.len().min(maxs.len());
    let full_words = z / 64;
    let vlo = vdupq_n_s32(lo_v);
    let vhi = vdupq_n_s32(hi_v);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    for w in 0..full_words {
        let base = w * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit < 64 {
            // SAFETY: `base + bit + 4 <= (w + 1) * 64 <= z <= min(mins.len(), maxs.len())`
            // guarantees both 16-byte unaligned loads lie within `mins` and `maxs`.
            let (mn, mx) = unsafe {
                (
                    vld1q_s32(min_ptr.add(base + bit)),
                    vld1q_s32(max_ptr.add(base + bit)),
                )
            };
            let hit = vandq_u32(vcgeq_s32(mx, vlo), vcleq_s32(mn, vhi));
            let m = ((vgetq_lane_u32(hit, 0) & 1)
                | ((vgetq_lane_u32(hit, 1) & 1) << 1)
                | ((vgetq_lane_u32(hit, 2) & 1) << 2)
                | ((vgetq_lane_u32(hit, 3) & 1) << 3)) as u64;
            word |= m << bit;
            bit += 4;
        }
        on_word(w, word);
    }
    let rem = z % 64;
    if rem > 0 {
        let base = full_words * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit + 4 <= rem {
            // SAFETY: `base + bit + 4 <= z <= min(mins.len(), maxs.len())`.
            let (mn, mx) = unsafe {
                (
                    vld1q_s32(min_ptr.add(base + bit)),
                    vld1q_s32(max_ptr.add(base + bit)),
                )
            };
            let hit = vandq_u32(vcgeq_s32(mx, vlo), vcleq_s32(mn, vhi));
            let m = ((vgetq_lane_u32(hit, 0) & 1)
                | ((vgetq_lane_u32(hit, 1) & 1) << 1)
                | ((vgetq_lane_u32(hit, 2) & 1) << 2)
                | ((vgetq_lane_u32(hit, 3) & 1) << 3)) as u64;
            word |= m << bit;
            bit += 4;
        }
        while bit < rem {
            let i = base + bit;
            if maxs[i] >= lo_v && mins[i] <= hi_v {
                word |= 1u64 << bit;
            }
            bit += 1;
        }
        on_word(full_words, word);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_i32_raw_avx2_words<F: FnMut(usize, u64)>(
    mins: &[i32],
    maxs: &[i32],
    lo_v: i32,
    hi_v: i32,
    mut on_word: F,
) {
    let z = mins.len().min(maxs.len());
    let full_words = z / 64;
    let vlo = _mm256_set1_epi32(lo_v);
    let vhi = _mm256_set1_epi32(hi_v);
    let all_ones = _mm256_set1_epi32(-1);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    for w in 0..full_words {
        let base = w * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit < 64 {
            // SAFETY: `base + bit + 8 <= (w + 1) * 64 <= z <= min(mins.len(), maxs.len())`
            // guarantees both 32-byte unaligned loads lie within `mins` and `maxs`.
            let (mn, mx) = unsafe {
                (
                    _mm256_loadu_si256(min_ptr.add(base + bit) as *const __m256i),
                    _mm256_loadu_si256(max_ptr.add(base + bit) as *const __m256i),
                )
            };
            let fail = _mm256_or_si256(_mm256_cmpgt_epi32(vlo, mx), _mm256_cmpgt_epi32(mn, vhi));
            let hit = _mm256_andnot_si256(fail, all_ones);
            let mask = (_mm256_movemask_ps(_mm256_castsi256_ps(hit)) as u32) as u64;
            word |= mask << bit;
            bit += 8;
        }
        on_word(w, word);
    }
    let rem = z % 64;
    if rem > 0 {
        let base = full_words * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit + 8 <= rem {
            // SAFETY: `base + bit + 8 <= z <= min(mins.len(), maxs.len())`.
            let (mn, mx) = unsafe {
                (
                    _mm256_loadu_si256(min_ptr.add(base + bit) as *const __m256i),
                    _mm256_loadu_si256(max_ptr.add(base + bit) as *const __m256i),
                )
            };
            let fail = _mm256_or_si256(_mm256_cmpgt_epi32(vlo, mx), _mm256_cmpgt_epi32(mn, vhi));
            let hit = _mm256_andnot_si256(fail, all_ones);
            let mask = (_mm256_movemask_ps(_mm256_castsi256_ps(hit)) as u32) as u64;
            word |= mask << bit;
            bit += 8;
        }
        while bit < rem {
            let i = base + bit;
            if maxs[i] >= lo_v && mins[i] <= hi_v {
                word |= 1u64 << bit;
            }
            bit += 1;
        }
        on_word(full_words, word);
    }
}

#[cfg(test)]
pub(super) fn eval_u32_raw_simd(mins: &[u32], maxs: &[u32], lo_v: u32, hi_v: u32, out: &mut [u64]) {
    eval_u32_raw_simd_words(mins, maxs, lo_v, hi_v, |w, hits| {
        out[w] |= hits;
    });
}

#[inline]
fn eval_u32_raw_simd_words<F: FnMut(usize, u64)>(
    mins: &[u32],
    maxs: &[u32],
    lo_v: u32,
    hi_v: u32,
    on_word: F,
) {
    debug_assert_eq!(mins.len(), maxs.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { eval_u32_raw_neon_words(mins, maxs, lo_v, hi_v, on_word) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified above.
            unsafe { eval_u32_raw_avx2_words(mins, maxs, lo_v, hi_v, on_word) };
            return;
        }
    }
    #[allow(unreachable_code)]
    eval_raw_scalar_words(mins, maxs, lo_v, hi_v, on_word);
}

#[cfg(test)]
pub(super) fn eval_u32_raw_scalar(
    mins: &[u32],
    maxs: &[u32],
    lo_v: u32,
    hi_v: u32,
    out: &mut [u64],
) {
    eval_raw_scalar_words(mins, maxs, lo_v, hi_v, |w, hits| {
        out[w] |= hits;
    });
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_u32_raw_neon_words<F: FnMut(usize, u64)>(
    mins: &[u32],
    maxs: &[u32],
    lo_v: u32,
    hi_v: u32,
    mut on_word: F,
) {
    let z = mins.len().min(maxs.len());
    let full_words = z / 64;
    let vlo = vdupq_n_u32(lo_v);
    let vhi = vdupq_n_u32(hi_v);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    for w in 0..full_words {
        let base = w * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit < 64 {
            // SAFETY: `base + bit + 4 <= (w + 1) * 64 <= z <= min(mins.len(), maxs.len())`
            // guarantees both 16-byte unaligned loads lie within `mins` and `maxs`.
            let (mn, mx) = unsafe {
                (
                    vld1q_u32(min_ptr.add(base + bit)),
                    vld1q_u32(max_ptr.add(base + bit)),
                )
            };
            let hit = vandq_u32(vcgeq_u32(mx, vlo), vcleq_u32(mn, vhi));
            let m = ((vgetq_lane_u32(hit, 0) & 1)
                | ((vgetq_lane_u32(hit, 1) & 1) << 1)
                | ((vgetq_lane_u32(hit, 2) & 1) << 2)
                | ((vgetq_lane_u32(hit, 3) & 1) << 3)) as u64;
            word |= m << bit;
            bit += 4;
        }
        on_word(w, word);
    }
    let rem = z % 64;
    if rem > 0 {
        let base = full_words * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit + 4 <= rem {
            // SAFETY: `base + bit + 4 <= z <= min(mins.len(), maxs.len())`.
            let (mn, mx) = unsafe {
                (
                    vld1q_u32(min_ptr.add(base + bit)),
                    vld1q_u32(max_ptr.add(base + bit)),
                )
            };
            let hit = vandq_u32(vcgeq_u32(mx, vlo), vcleq_u32(mn, vhi));
            let m = ((vgetq_lane_u32(hit, 0) & 1)
                | ((vgetq_lane_u32(hit, 1) & 1) << 1)
                | ((vgetq_lane_u32(hit, 2) & 1) << 2)
                | ((vgetq_lane_u32(hit, 3) & 1) << 3)) as u64;
            word |= m << bit;
            bit += 4;
        }
        while bit < rem {
            let i = base + bit;
            if maxs[i] >= lo_v && mins[i] <= hi_v {
                word |= 1u64 << bit;
            }
            bit += 1;
        }
        on_word(full_words, word);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_u32_raw_avx2_words<F: FnMut(usize, u64)>(
    mins: &[u32],
    maxs: &[u32],
    lo_v: u32,
    hi_v: u32,
    mut on_word: F,
) {
    let z = mins.len().min(maxs.len());
    let full_words = z / 64;
    let sign_bit = _mm256_set1_epi32(i32::MIN);
    let vlo = _mm256_set1_epi32((lo_v ^ (1u32 << 31)) as i32);
    let vhi = _mm256_set1_epi32((hi_v ^ (1u32 << 31)) as i32);
    let all_ones = _mm256_set1_epi32(-1);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    for w in 0..full_words {
        let base = w * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit < 64 {
            // SAFETY: `base + bit + 8 <= (w + 1) * 64 <= z <= min(mins.len(), maxs.len())`
            // guarantees both 32-byte unaligned loads lie within `mins` and `maxs`.
            let (mn_raw, mx_raw) = unsafe {
                (
                    _mm256_loadu_si256(min_ptr.add(base + bit) as *const __m256i),
                    _mm256_loadu_si256(max_ptr.add(base + bit) as *const __m256i),
                )
            };
            let mn = _mm256_xor_si256(mn_raw, sign_bit);
            let mx = _mm256_xor_si256(mx_raw, sign_bit);
            let fail = _mm256_or_si256(_mm256_cmpgt_epi32(vlo, mx), _mm256_cmpgt_epi32(mn, vhi));
            let hit = _mm256_andnot_si256(fail, all_ones);
            let mask = (_mm256_movemask_ps(_mm256_castsi256_ps(hit)) as u32) as u64;
            word |= mask << bit;
            bit += 8;
        }
        on_word(w, word);
    }
    let rem = z % 64;
    if rem > 0 {
        let base = full_words * 64;
        let mut word = 0u64;
        let mut bit = 0usize;
        while bit + 8 <= rem {
            // SAFETY: `base + bit + 8 <= z <= min(mins.len(), maxs.len())`.
            let (mn_raw, mx_raw) = unsafe {
                (
                    _mm256_loadu_si256(min_ptr.add(base + bit) as *const __m256i),
                    _mm256_loadu_si256(max_ptr.add(base + bit) as *const __m256i),
                )
            };
            let mn = _mm256_xor_si256(mn_raw, sign_bit);
            let mx = _mm256_xor_si256(mx_raw, sign_bit);
            let fail = _mm256_or_si256(_mm256_cmpgt_epi32(vlo, mx), _mm256_cmpgt_epi32(mn, vhi));
            let hit = _mm256_andnot_si256(fail, all_ones);
            let mask = (_mm256_movemask_ps(_mm256_castsi256_ps(hit)) as u32) as u64;
            word |= mask << bit;
            bit += 8;
        }
        while bit < rem {
            let i = base + bit;
            if maxs[i] >= lo_v && mins[i] <= hi_v {
                word |= 1u64 << bit;
            }
            bit += 1;
        }
        on_word(full_words, word);
    }
}

#[inline]
pub(super) fn set_all_zones(matched: &mut [u64], z: usize) {
    let full = z / 64;
    for w in &mut matched[..full] {
        *w = u64::MAX;
    }
    let rem = z % 64;
    if rem > 0 {
        matched[full] = (1u64 << rem) - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZONE_LENGTHS: &[usize] = &[0, 1, 2, 3, 4, 7, 15, 16, 63, 64, 65, 127, 128, 131];

    fn make_masks(z: usize) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
        let words = z.div_ceil(64);
        let mut has_both = Vec::with_capacity(words);
        let mut missing_comp = Vec::with_capacity(words);
        let mut init_matched = Vec::with_capacity(words);
        for w in 0..words {
            // Mix of set and cleared bits, including tail bits >= z.
            has_both.push(0xD5AA_55F0_0FF0_33CCu64.rotate_left((w * 7) as u32));
            missing_comp.push(0x0102_0408_1020_4080u64.rotate_left((w * 11) as u32));
            init_matched.push(0xA000_0000_0001_0005u64.rotate_left((w * 5) as u32));
        }
        (has_both, missing_comp, init_matched)
    }

    fn ref_independent<T: Copy + Ord>(
        mins: &[T],
        maxs: &[T],
        lo: Option<T>,
        hi: Option<T>,
        has_both: &[u64],
        missing_comp: &[u64],
        matched: &mut [u64],
    ) {
        let (Some(lo_v), Some(hi_v)) = (lo, hi) else {
            for (m, &mc) in matched.iter_mut().zip(missing_comp) {
                *m |= mc;
            }
            return;
        };
        let mut hits = vec![0u64; matched.len()];
        for i in 0..mins.len() {
            if maxs[i] >= lo_v && mins[i] <= hi_v {
                hits[i / 64] |= 1u64 << (i % 64);
            }
        }
        for w in 0..matched.len() {
            matched[w] |= (hits[w] & has_both[w]) | missing_comp[w];
        }
    }

    fn ref_in<T: Copy + Ord>(
        mins: &[T],
        maxs: &[T],
        probes: &[T],
        has_both: &[u64],
        matched: &mut [u64],
    ) {
        for &p in probes {
            for i in 0..mins.len() {
                let w = i / 64;
                let bit = 1u64 << (i % 64);
                if (has_both[w] & bit) != 0 && maxs[i] >= p && mins[i] <= p {
                    matched[w] |= bit;
                }
            }
        }
    }

    fn ref_raw<T: Copy + Ord>(mins: &[T], maxs: &[T], lo: T, hi: T, out: &mut [u64]) {
        for i in 0..mins.len() {
            if maxs[i] >= lo && mins[i] <= hi {
                out[i / 64] |= 1u64 << (i % 64);
            }
        }
    }

    #[test]
    fn test_i64_simd_matches_reference() {
        let edge = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
        for &z in ZONE_LENGTHS {
            let mins: Vec<i64> = (0..z).map(|i| edge[i % edge.len()]).collect();
            let maxs: Vec<i64> = (0..z)
                .map(|i| {
                    let mn = mins[i];
                    if i % 3 == 0 {
                        mn
                    } else {
                        edge[(i + 2) % edge.len()].max(mn)
                    }
                })
                .collect();
            let (has_both, missing_comp, init_matched) = make_masks(z);

            for &(lo, hi) in &[
                (None, None),
                (Some(0), None),
                (None, Some(0)),
                (Some(i64::MIN), Some(i64::MAX)),
                (Some(i64::MIN), Some(i64::MIN)),
                (Some(i64::MAX), Some(i64::MAX)),
                (Some(-1), Some(0)),
                (Some(1), Some(-1)), // inverted
                (Some(i64::MAX), Some(i64::MIN)),
            ] {
                let mut got = init_matched.clone();
                let mut exp = init_matched.clone();
                eval_i64_independent_simd(&mins, &maxs, lo, hi, &has_both, &missing_comp, &mut got);
                ref_independent(&mins, &maxs, lo, hi, &has_both, &missing_comp, &mut exp);
                assert_eq!(got, exp, "i64 independent z={z} lo={lo:?} hi={hi:?}");

                if let (Some(lo_v), Some(hi_v)) = (lo, hi) {
                    let mut got_raw = init_matched.clone();
                    let mut exp_raw = init_matched.clone();
                    eval_i64_raw_simd(&mins, &maxs, lo_v, hi_v, &mut got_raw);
                    ref_raw(&mins, &maxs, lo_v, hi_v, &mut exp_raw);
                    assert_eq!(got_raw, exp_raw, "i64 raw z={z} lo={lo_v} hi={hi_v}");
                }
            }

            let small_probes: Vec<i64> = vec![i64::MIN, -1, 0, i64::MAX, -1];
            let large_probes: Vec<i64> = (0..20)
                .map(|i| edge[i % edge.len()].saturating_add(i as i64 - 10))
                .collect();
            for probes in [vec![], small_probes, large_probes] {
                let mut got = init_matched.clone();
                let mut exp = init_matched.clone();
                let mut p_mut = probes.clone();
                eval_i64_in_simd(&mins, &maxs, &mut p_mut, &has_both, &mut got);
                ref_in(&mins, &maxs, &probes, &has_both, &mut exp);
                assert_eq!(got, exp, "i64 in z={z} probes_len={}", probes.len());
            }
        }
    }

    #[test]
    fn test_u64_simd_matches_reference() {
        let edge = [
            0u64,
            1,
            (1u64 << 63) - 1,
            1u64 << 63,
            u64::MAX - 1,
            u64::MAX,
        ];
        for &z in ZONE_LENGTHS {
            let mins: Vec<u64> = (0..z).map(|i| edge[i % edge.len()]).collect();
            let maxs: Vec<u64> = (0..z)
                .map(|i| {
                    let mn = mins[i];
                    if i % 3 == 0 {
                        mn
                    } else {
                        edge[(i + 2) % edge.len()].max(mn)
                    }
                })
                .collect();
            let (has_both, missing_comp, init_matched) = make_masks(z);

            for &(lo, hi) in &[
                (None, None),
                (Some(0), None),
                (None, Some(u64::MAX)),
                (Some(0), Some(u64::MAX)),
                (Some(0), Some(0)),
                (Some(u64::MAX), Some(u64::MAX)),
                (Some((1u64 << 63) - 1), Some(1u64 << 63)),
                (Some(1u64 << 63), Some(1)), // inverted across sign bit
                (Some(u64::MAX), Some(0)),
            ] {
                let mut got = init_matched.clone();
                let mut exp = init_matched.clone();
                eval_u64_independent_simd(&mins, &maxs, lo, hi, &has_both, &missing_comp, &mut got);
                ref_independent(&mins, &maxs, lo, hi, &has_both, &missing_comp, &mut exp);
                assert_eq!(got, exp, "u64 independent z={z} lo={lo:?} hi={hi:?}");

                if let (Some(lo_v), Some(hi_v)) = (lo, hi) {
                    let mut got_raw = init_matched.clone();
                    let mut exp_raw = init_matched.clone();
                    eval_u64_raw_simd(&mins, &maxs, lo_v, hi_v, &mut got_raw);
                    ref_raw(&mins, &maxs, lo_v, hi_v, &mut exp_raw);
                    assert_eq!(got_raw, exp_raw, "u64 raw z={z} lo={lo_v} hi={hi_v}");

                    let mut got_s1 = init_matched.clone();
                    let mut exp_s1 = init_matched.clone();
                    eval_u64_stage1_bounded_simd(&mins, &maxs, lo_v, hi_v, &has_both, &mut got_s1);
                    ref_raw(&mins, &maxs, lo_v, hi_v, &mut exp_s1);
                    for (c, &hb) in exp_s1.iter_mut().zip(&has_both) {
                        *c &= hb;
                    }
                    assert_eq!(got_s1, exp_s1, "u64 stage1 z={z} lo={lo_v} hi={hi_v}");
                }
            }

            let small_probes = vec![0u64, 1u64 << 63, u64::MAX, 0];
            let large_probes: Vec<u64> = (0..20)
                .map(|i| edge[i % edge.len()].saturating_add(i as u64))
                .collect();
            for probes in [vec![], small_probes, large_probes] {
                let mut got = init_matched.clone();
                let mut exp = init_matched.clone();
                let mut p_mut = probes.clone();
                eval_u64_in_simd(&mins, &maxs, &mut p_mut, &has_both, &mut got);
                ref_in(&mins, &maxs, &probes, &has_both, &mut exp);
                assert_eq!(got, exp, "u64 in z={z} probes_len={}", probes.len());
            }
        }
    }

    #[test]
    fn test_i32_simd_matches_reference() {
        let edge = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
        for &z in ZONE_LENGTHS {
            let mins: Vec<i32> = (0..z).map(|i| edge[i % edge.len()]).collect();
            let maxs: Vec<i32> = (0..z)
                .map(|i| {
                    let mn = mins[i];
                    if i % 3 == 0 {
                        mn
                    } else {
                        edge[(i + 2) % edge.len()].max(mn)
                    }
                })
                .collect();
            let (has_both, missing_comp, init_matched) = make_masks(z);

            for &(lo, hi) in &[
                (None, None),
                (Some(0), None),
                (None, Some(0)),
                (Some(i32::MIN), Some(i32::MAX)),
                (Some(i32::MIN), Some(i32::MIN)),
                (Some(i32::MAX), Some(i32::MAX)),
                (Some(-1), Some(0)),
                (Some(1), Some(-1)), // inverted
                (Some(i32::MAX), Some(i32::MIN)),
            ] {
                let mut got = init_matched.clone();
                let mut exp = init_matched.clone();
                eval_i32_independent_simd(&mins, &maxs, lo, hi, &has_both, &missing_comp, &mut got);
                ref_independent(&mins, &maxs, lo, hi, &has_both, &missing_comp, &mut exp);
                assert_eq!(got, exp, "i32 independent z={z} lo={lo:?} hi={hi:?}");

                if let (Some(lo_v), Some(hi_v)) = (lo, hi) {
                    let mut got_raw = init_matched.clone();
                    let mut exp_raw = init_matched.clone();
                    eval_i32_raw_simd(&mins, &maxs, lo_v, hi_v, &mut got_raw);
                    ref_raw(&mins, &maxs, lo_v, hi_v, &mut exp_raw);
                    assert_eq!(got_raw, exp_raw, "i32 raw z={z} lo={lo_v} hi={hi_v}");
                }
            }

            let small_probes = vec![i32::MIN, -1, 0, i32::MAX, 0];
            let large_probes: Vec<i32> = (0..20)
                .map(|i| edge[i % edge.len()].saturating_add(i as i32 - 10))
                .collect();
            for probes in [vec![], small_probes, large_probes] {
                let mut got = init_matched.clone();
                let mut exp = init_matched.clone();
                let mut p_mut = probes.clone();
                eval_i32_in_simd(&mins, &maxs, &mut p_mut, &has_both, &mut got);
                ref_in(&mins, &maxs, &probes, &has_both, &mut exp);
                assert_eq!(got, exp, "i32 in z={z} probes_len={}", probes.len());
            }
        }
    }

    #[test]
    fn test_u32_simd_matches_reference() {
        let edge = [
            0u32,
            1,
            (1u32 << 31) - 1,
            1u32 << 31,
            u32::MAX - 1,
            u32::MAX,
        ];
        for &z in ZONE_LENGTHS {
            let mins: Vec<u32> = (0..z).map(|i| edge[i % edge.len()]).collect();
            let maxs: Vec<u32> = (0..z)
                .map(|i| {
                    let mn = mins[i];
                    if i % 3 == 0 {
                        mn
                    } else {
                        edge[(i + 2) % edge.len()].max(mn)
                    }
                })
                .collect();
            let (has_both, missing_comp, init_matched) = make_masks(z);

            for &(lo, hi) in &[
                (None, None),
                (Some(0), None),
                (None, Some(u32::MAX)),
                (Some(0), Some(u32::MAX)),
                (Some(0), Some(0)),
                (Some(u32::MAX), Some(u32::MAX)),
                (Some((1u32 << 31) - 1), Some(1u32 << 31)),
                (Some(1u32 << 31), Some(1)), // inverted across sign bit
                (Some(u32::MAX), Some(0)),
            ] {
                let mut got = init_matched.clone();
                let mut exp = init_matched.clone();
                eval_u32_independent_simd(&mins, &maxs, lo, hi, &has_both, &missing_comp, &mut got);
                ref_independent(&mins, &maxs, lo, hi, &has_both, &missing_comp, &mut exp);
                assert_eq!(got, exp, "u32 independent z={z} lo={lo:?} hi={hi:?}");

                if let (Some(lo_v), Some(hi_v)) = (lo, hi) {
                    let mut got_raw = init_matched.clone();
                    let mut exp_raw = init_matched.clone();
                    eval_u32_raw_simd(&mins, &maxs, lo_v, hi_v, &mut got_raw);
                    ref_raw(&mins, &maxs, lo_v, hi_v, &mut exp_raw);
                    assert_eq!(got_raw, exp_raw, "u32 raw z={z} lo={lo_v} hi={hi_v}");
                }
            }

            let small_probes = vec![0u32, 1u32 << 31, u32::MAX, u32::MAX];
            let large_probes: Vec<u32> = (0..20)
                .map(|i| edge[i % edge.len()].saturating_add(i as u32))
                .collect();
            for probes in [vec![], small_probes, large_probes] {
                let mut got = init_matched.clone();
                let mut exp = init_matched.clone();
                let mut p_mut = probes.clone();
                eval_u32_in_simd(&mins, &maxs, &mut p_mut, &has_both, &mut got);
                ref_in(&mins, &maxs, &probes, &has_both, &mut exp);
                assert_eq!(got, exp, "u32 in z={z} probes_len={}", probes.len());
            }
        }
    }

    #[test]
    fn test_extra_trailing_matched_words() {
        let mins = vec![10i64, 20, 30];
        let maxs = vec![15i64, 25, 35];
        let has_both = vec![0b111u64, u64::MAX];
        let missing_comp = vec![0b1000u64, 0xDEAD_BEEFu64];
        let mut got = vec![0b1_0000u64, 0x0100u64];
        let mut exp = got.clone();
        eval_i64_independent_simd(
            &mins,
            &maxs,
            Some(12),
            Some(22),
            &has_both,
            &missing_comp,
            &mut got,
        );
        ref_independent(
            &mins,
            &maxs,
            Some(12),
            Some(22),
            &has_both,
            &missing_comp,
            &mut exp,
        );
        assert_eq!(got, exp);
    }

    #[test]
    fn test_stage1_bounded_short_has_both() {
        let mins = vec![7u64; 65];
        let maxs = vec![7u64; 65];
        let has_both = vec![u64::MAX];
        let mut out_candidates = vec![0u64; 2];
        eval_u64_stage1_bounded_simd(&mins, &maxs, 7, 7, &has_both, &mut out_candidates);
        assert_eq!(out_candidates, vec![u64::MAX, 1]);
    }
}
