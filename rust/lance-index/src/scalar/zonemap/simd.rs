// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Portable branchless SIMD and zero-allocation slice kernels for [`super::soa::ZoneMapSoa`].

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
    let mut hits = vec![0u64; matched.len()];
    eval_i64_raw_simd(mins, maxs, lo_v, hi_v, &mut hits);
    for w in 0..matched.len() {
        matched[w] |= (hits[w] & has_both[w]) | missing_comp[w];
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
    let mut hits = vec![0u64; matched.len()];
    eval_u64_raw_simd(mins, maxs, lo_v, hi_v, &mut hits);
    for w in 0..matched.len() {
        matched[w] |= (hits[w] & has_both[w]) | missing_comp[w];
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
    eval_u64_raw_simd(mins, maxs, lo_v, hi_v, out_candidates);
    for (c, &hb) in out_candidates.iter_mut().zip(has_both) {
        *c &= hb;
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
    let mut hits = vec![0u64; matched.len()];
    eval_i32_raw_simd(mins, maxs, lo_v, hi_v, &mut hits);
    for w in 0..matched.len() {
        matched[w] |= (hits[w] & has_both[w]) | missing_comp[w];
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
    let mut hits = vec![0u64; matched.len()];
    eval_u32_raw_simd(mins, maxs, lo_v, hi_v, &mut hits);
    for w in 0..matched.len() {
        matched[w] |= (hits[w] & has_both[w]) | missing_comp[w];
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
    let z = mins.len();
    if probes.len() <= IS_IN_DIRECT_SIMD_LIMIT {
        let mut hits = vec![0u64; matched.len()];
        for &v in probes.iter() {
            hits.fill(0);
            eval_i64_raw_simd(mins, maxs, v, v, &mut hits);
            for w in 0..matched.len() {
                matched[w] |= hits[w] & has_both[w];
            }
        }
        return;
    }
    probes.sort_unstable();
    probes.dedup();
    let mut candidates = vec![0u64; matched.len()];
    eval_i64_raw_simd(
        mins,
        maxs,
        probes[0],
        *probes.last().unwrap(),
        &mut candidates,
    );
    for (word_idx, (&cand, &hb)) in candidates.iter().zip(has_both).enumerate() {
        let mut bits = cand & hb;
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
    }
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
    let z = mins.len();
    if probes.len() <= IS_IN_DIRECT_SIMD_LIMIT {
        let mut hits = vec![0u64; matched.len()];
        for &v in probes.iter() {
            hits.fill(0);
            eval_u64_raw_simd(mins, maxs, v, v, &mut hits);
            for w in 0..matched.len() {
                matched[w] |= hits[w] & has_both[w];
            }
        }
        return;
    }
    probes.sort_unstable();
    probes.dedup();
    let mut candidates = vec![0u64; matched.len()];
    eval_u64_raw_simd(
        mins,
        maxs,
        probes[0],
        *probes.last().unwrap(),
        &mut candidates,
    );
    for (word_idx, (&cand, &hb)) in candidates.iter().zip(has_both).enumerate() {
        let mut bits = cand & hb;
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
    }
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
    let z = mins.len();
    if probes.len() <= IS_IN_DIRECT_SIMD_LIMIT {
        let mut hits = vec![0u64; matched.len()];
        for &v in probes.iter() {
            hits.fill(0);
            eval_i32_raw_simd(mins, maxs, v, v, &mut hits);
            for w in 0..matched.len() {
                matched[w] |= hits[w] & has_both[w];
            }
        }
        return;
    }
    probes.sort_unstable();
    probes.dedup();
    let mut candidates = vec![0u64; matched.len()];
    eval_i32_raw_simd(
        mins,
        maxs,
        probes[0],
        *probes.last().unwrap(),
        &mut candidates,
    );
    for (word_idx, (&cand, &hb)) in candidates.iter().zip(has_both).enumerate() {
        let mut bits = cand & hb;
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
    }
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
    let z = mins.len();
    if probes.len() <= IS_IN_DIRECT_SIMD_LIMIT {
        let mut hits = vec![0u64; matched.len()];
        for &v in probes.iter() {
            hits.fill(0);
            eval_u32_raw_simd(mins, maxs, v, v, &mut hits);
            for w in 0..matched.len() {
                matched[w] |= hits[w] & has_both[w];
            }
        }
        return;
    }
    probes.sort_unstable();
    probes.dedup();
    let mut candidates = vec![0u64; matched.len()];
    eval_u32_raw_simd(
        mins,
        maxs,
        probes[0],
        *probes.last().unwrap(),
        &mut candidates,
    );
    for (word_idx, (&cand, &hb)) in candidates.iter().zip(has_both).enumerate() {
        let mut bits = cand & hb;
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
    }
}

pub(super) fn eval_i64_raw_simd(mins: &[i64], maxs: &[i64], lo_v: i64, hi_v: i64, out: &mut [u64]) {
    debug_assert_eq!(mins.len(), maxs.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { eval_i64_raw_neon(mins, maxs, lo_v, hi_v, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified above.
            unsafe { eval_i64_raw_avx2(mins, maxs, lo_v, hi_v, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    eval_i64_raw_scalar(mins, maxs, lo_v, hi_v, out);
}

pub(super) fn eval_i64_raw_scalar(
    mins: &[i64],
    maxs: &[i64],
    lo_v: i64,
    hi_v: i64,
    out: &mut [u64],
) {
    for i in 0..mins.len() {
        if maxs[i] >= lo_v && mins[i] <= hi_v {
            out[i / 64] |= 1u64 << (i % 64);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_i64_raw_neon(mins: &[i64], maxs: &[i64], lo_v: i64, hi_v: i64, out: &mut [u64]) {
    use std::arch::aarch64::{
        vandq_u64, vcgeq_s64, vcleq_s64, vdupq_n_s64, vgetq_lane_u64, vld1q_s64,
    };
    let z = mins.len().min(maxs.len());
    let vlo = vdupq_n_s64(lo_v);
    let vhi = vdupq_n_s64(hi_v);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    let mut i = 0usize;
    while i + 2 <= z {
        // SAFETY: `i + 2 <= z <= min(mins.len(), maxs.len())` guarantees both 16-byte loads lie
        // within `mins` and `maxs`; `vld1q_s64` allows arbitrary alignment.
        let (mn, mx) = unsafe { (vld1q_s64(min_ptr.add(i)), vld1q_s64(max_ptr.add(i))) };
        let hit = vandq_u64(vcgeq_s64(mx, vlo), vcleq_s64(mn, vhi));
        let mask = ((vgetq_lane_u64(hit, 0) & 1) | ((vgetq_lane_u64(hit, 1) & 1) << 1)) << (i % 64);
        out[i / 64] |= mask;
        i += 2;
    }
    while i < z {
        if maxs[i] >= lo_v && mins[i] <= hi_v {
            out[i / 64] |= 1u64 << (i % 64);
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_i64_raw_avx2(mins: &[i64], maxs: &[i64], lo_v: i64, hi_v: i64, out: &mut [u64]) {
    use std::arch::x86_64::{
        __m256i, _mm256_andnot_si256, _mm256_castsi256_pd, _mm256_cmpgt_epi64, _mm256_loadu_si256,
        _mm256_movemask_pd, _mm256_or_si256, _mm256_set1_epi64x,
    };
    let z = mins.len().min(maxs.len());
    let vlo = _mm256_set1_epi64x(lo_v);
    let vhi = _mm256_set1_epi64x(hi_v);
    let all_ones = _mm256_set1_epi64x(-1);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    let mut i = 0usize;
    while i + 4 <= z {
        // SAFETY: `i + 4 <= z <= min(mins.len(), maxs.len())` guarantees both 32-byte unaligned
        // loads lie within `mins` and `maxs`.
        let (mn, mx) = unsafe {
            (
                _mm256_loadu_si256(min_ptr.add(i) as *const __m256i),
                _mm256_loadu_si256(max_ptr.add(i) as *const __m256i),
            )
        };
        // hit <=> !(lo > mx) & !(mn > hi) <=> !((lo > mx) | (mn > hi))
        let fail = _mm256_or_si256(_mm256_cmpgt_epi64(vlo, mx), _mm256_cmpgt_epi64(mn, vhi));
        let hit = _mm256_andnot_si256(fail, all_ones);
        let mask = (_mm256_movemask_pd(_mm256_castsi256_pd(hit)) as u32) as u64;
        out[i / 64] |= mask << (i % 64);
        i += 4;
    }
    while i < z {
        if maxs[i] >= lo_v && mins[i] <= hi_v {
            out[i / 64] |= 1u64 << (i % 64);
        }
        i += 1;
    }
}

pub(super) fn eval_u64_raw_simd(mins: &[u64], maxs: &[u64], lo_v: u64, hi_v: u64, out: &mut [u64]) {
    debug_assert_eq!(mins.len(), maxs.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { eval_u64_raw_neon(mins, maxs, lo_v, hi_v, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified above.
            unsafe { eval_u64_raw_avx2(mins, maxs, lo_v, hi_v, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    eval_u64_raw_scalar(mins, maxs, lo_v, hi_v, out);
}

pub(super) fn eval_u64_raw_scalar(
    mins: &[u64],
    maxs: &[u64],
    lo_v: u64,
    hi_v: u64,
    out: &mut [u64],
) {
    for i in 0..mins.len() {
        if maxs[i] >= lo_v && mins[i] <= hi_v {
            out[i / 64] |= 1u64 << (i % 64);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_u64_raw_neon(mins: &[u64], maxs: &[u64], lo_v: u64, hi_v: u64, out: &mut [u64]) {
    use std::arch::aarch64::{
        vandq_u64, vcgeq_u64, vcleq_u64, vdupq_n_u64, vgetq_lane_u64, vld1q_u64,
    };
    let z = mins.len().min(maxs.len());
    let vlo = vdupq_n_u64(lo_v);
    let vhi = vdupq_n_u64(hi_v);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    let mut i = 0usize;
    while i + 2 <= z {
        // SAFETY: `i + 2 <= z <= min(mins.len(), maxs.len())` guarantees both 16-byte unaligned
        // loads lie within `mins` and `maxs`.
        let (mn, mx) = unsafe { (vld1q_u64(min_ptr.add(i)), vld1q_u64(max_ptr.add(i))) };
        let hit = vandq_u64(vcgeq_u64(mx, vlo), vcleq_u64(mn, vhi));
        let mask = ((vgetq_lane_u64(hit, 0) & 1) | ((vgetq_lane_u64(hit, 1) & 1) << 1)) << (i % 64);
        out[i / 64] |= mask;
        i += 2;
    }
    while i < z {
        if maxs[i] >= lo_v && mins[i] <= hi_v {
            out[i / 64] |= 1u64 << (i % 64);
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_u64_raw_avx2(mins: &[u64], maxs: &[u64], lo_v: u64, hi_v: u64, out: &mut [u64]) {
    use std::arch::x86_64::{
        __m256i, _mm256_andnot_si256, _mm256_castsi256_pd, _mm256_cmpgt_epi64, _mm256_loadu_si256,
        _mm256_movemask_pd, _mm256_or_si256, _mm256_set1_epi64x, _mm256_xor_si256,
    };
    let z = mins.len().min(maxs.len());
    let sign_bit = _mm256_set1_epi64x(i64::MIN);
    let vlo = _mm256_set1_epi64x((lo_v ^ (1u64 << 63)) as i64);
    let vhi = _mm256_set1_epi64x((hi_v ^ (1u64 << 63)) as i64);
    let all_ones = _mm256_set1_epi64x(-1);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    let mut i = 0usize;
    while i + 4 <= z {
        // SAFETY: `i + 4 <= z <= min(mins.len(), maxs.len())` guarantees both 32-byte unaligned
        // loads lie within `mins` and `maxs`.
        let (mn_raw, mx_raw) = unsafe {
            (
                _mm256_loadu_si256(min_ptr.add(i) as *const __m256i),
                _mm256_loadu_si256(max_ptr.add(i) as *const __m256i),
            )
        };
        let mn = _mm256_xor_si256(mn_raw, sign_bit);
        let mx = _mm256_xor_si256(mx_raw, sign_bit);
        let fail = _mm256_or_si256(_mm256_cmpgt_epi64(vlo, mx), _mm256_cmpgt_epi64(mn, vhi));
        let hit = _mm256_andnot_si256(fail, all_ones);
        let mask = (_mm256_movemask_pd(_mm256_castsi256_pd(hit)) as u32) as u64;
        out[i / 64] |= mask << (i % 64);
        i += 4;
    }
    while i < z {
        if maxs[i] >= lo_v && mins[i] <= hi_v {
            out[i / 64] |= 1u64 << (i % 64);
        }
        i += 1;
    }
}

pub(super) fn eval_i32_raw_simd(mins: &[i32], maxs: &[i32], lo_v: i32, hi_v: i32, out: &mut [u64]) {
    debug_assert_eq!(mins.len(), maxs.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { eval_i32_raw_neon(mins, maxs, lo_v, hi_v, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified above.
            unsafe { eval_i32_raw_avx2(mins, maxs, lo_v, hi_v, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    eval_i32_raw_scalar(mins, maxs, lo_v, hi_v, out);
}

pub(super) fn eval_i32_raw_scalar(
    mins: &[i32],
    maxs: &[i32],
    lo_v: i32,
    hi_v: i32,
    out: &mut [u64],
) {
    for i in 0..mins.len() {
        if maxs[i] >= lo_v && mins[i] <= hi_v {
            out[i / 64] |= 1u64 << (i % 64);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_i32_raw_neon(mins: &[i32], maxs: &[i32], lo_v: i32, hi_v: i32, out: &mut [u64]) {
    use std::arch::aarch64::{
        vandq_u32, vcgeq_s32, vcleq_s32, vdupq_n_s32, vgetq_lane_u32, vld1q_s32,
    };
    let z = mins.len().min(maxs.len());
    let vlo = vdupq_n_s32(lo_v);
    let vhi = vdupq_n_s32(hi_v);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    let mut i = 0usize;
    while i + 4 <= z {
        // SAFETY: `i + 4 <= z <= min(mins.len(), maxs.len())` guarantees both 16-byte unaligned
        // loads lie within `mins` and `maxs`.
        let (mn, mx) = unsafe { (vld1q_s32(min_ptr.add(i)), vld1q_s32(max_ptr.add(i))) };
        let hit = vandq_u32(vcgeq_s32(mx, vlo), vcleq_s32(mn, vhi));
        let m = ((vgetq_lane_u32(hit, 0) & 1)
            | ((vgetq_lane_u32(hit, 1) & 1) << 1)
            | ((vgetq_lane_u32(hit, 2) & 1) << 2)
            | ((vgetq_lane_u32(hit, 3) & 1) << 3)) as u64;
        out[i / 64] |= m << (i % 64);
        i += 4;
    }
    while i < z {
        if maxs[i] >= lo_v && mins[i] <= hi_v {
            out[i / 64] |= 1u64 << (i % 64);
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_i32_raw_avx2(mins: &[i32], maxs: &[i32], lo_v: i32, hi_v: i32, out: &mut [u64]) {
    use std::arch::x86_64::{
        __m256i, _mm256_andnot_si256, _mm256_castsi256_ps, _mm256_cmpgt_epi32, _mm256_loadu_si256,
        _mm256_movemask_ps, _mm256_or_si256, _mm256_set1_epi32,
    };
    let z = mins.len().min(maxs.len());
    let vlo = _mm256_set1_epi32(lo_v);
    let vhi = _mm256_set1_epi32(hi_v);
    let all_ones = _mm256_set1_epi32(-1);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    let mut i = 0usize;
    while i + 8 <= z {
        // SAFETY: `i + 8 <= z <= min(mins.len(), maxs.len())` guarantees both 32-byte unaligned
        // loads lie within `mins` and `maxs`.
        let (mn, mx) = unsafe {
            (
                _mm256_loadu_si256(min_ptr.add(i) as *const __m256i),
                _mm256_loadu_si256(max_ptr.add(i) as *const __m256i),
            )
        };
        let fail = _mm256_or_si256(_mm256_cmpgt_epi32(vlo, mx), _mm256_cmpgt_epi32(mn, vhi));
        let hit = _mm256_andnot_si256(fail, all_ones);
        let mask = (_mm256_movemask_ps(_mm256_castsi256_ps(hit)) as u32) as u64;
        out[i / 64] |= mask << (i % 64);
        i += 8;
    }
    while i < z {
        if maxs[i] >= lo_v && mins[i] <= hi_v {
            out[i / 64] |= 1u64 << (i % 64);
        }
        i += 1;
    }
}

pub(super) fn eval_u32_raw_simd(mins: &[u32], maxs: &[u32], lo_v: u32, hi_v: u32, out: &mut [u64]) {
    debug_assert_eq!(mins.len(), maxs.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { eval_u32_raw_neon(mins, maxs, lo_v, hi_v, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified above.
            unsafe { eval_u32_raw_avx2(mins, maxs, lo_v, hi_v, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    eval_u32_raw_scalar(mins, maxs, lo_v, hi_v, out);
}

pub(super) fn eval_u32_raw_scalar(
    mins: &[u32],
    maxs: &[u32],
    lo_v: u32,
    hi_v: u32,
    out: &mut [u64],
) {
    for i in 0..mins.len() {
        if maxs[i] >= lo_v && mins[i] <= hi_v {
            out[i / 64] |= 1u64 << (i % 64);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_u32_raw_neon(mins: &[u32], maxs: &[u32], lo_v: u32, hi_v: u32, out: &mut [u64]) {
    use std::arch::aarch64::{
        vandq_u32, vcgeq_u32, vcleq_u32, vdupq_n_u32, vgetq_lane_u32, vld1q_u32,
    };
    let z = mins.len().min(maxs.len());
    let vlo = vdupq_n_u32(lo_v);
    let vhi = vdupq_n_u32(hi_v);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    let mut i = 0usize;
    while i + 4 <= z {
        // SAFETY: `i + 4 <= z <= min(mins.len(), maxs.len())` guarantees both 16-byte unaligned
        // loads lie within `mins` and `maxs`.
        let (mn, mx) = unsafe { (vld1q_u32(min_ptr.add(i)), vld1q_u32(max_ptr.add(i))) };
        let hit = vandq_u32(vcgeq_u32(mx, vlo), vcleq_u32(mn, vhi));
        let m = ((vgetq_lane_u32(hit, 0) & 1)
            | ((vgetq_lane_u32(hit, 1) & 1) << 1)
            | ((vgetq_lane_u32(hit, 2) & 1) << 2)
            | ((vgetq_lane_u32(hit, 3) & 1) << 3)) as u64;
        out[i / 64] |= m << (i % 64);
        i += 4;
    }
    while i < z {
        if maxs[i] >= lo_v && mins[i] <= hi_v {
            out[i / 64] |= 1u64 << (i % 64);
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_u32_raw_avx2(mins: &[u32], maxs: &[u32], lo_v: u32, hi_v: u32, out: &mut [u64]) {
    use std::arch::x86_64::{
        __m256i, _mm256_andnot_si256, _mm256_castsi256_ps, _mm256_cmpgt_epi32, _mm256_loadu_si256,
        _mm256_movemask_ps, _mm256_or_si256, _mm256_set1_epi32, _mm256_xor_si256,
    };
    let z = mins.len().min(maxs.len());
    let sign_bit = _mm256_set1_epi32(i32::MIN);
    let vlo = _mm256_set1_epi32((lo_v ^ (1u32 << 31)) as i32);
    let vhi = _mm256_set1_epi32((hi_v ^ (1u32 << 31)) as i32);
    let all_ones = _mm256_set1_epi32(-1);
    let min_ptr = mins.as_ptr();
    let max_ptr = maxs.as_ptr();
    let mut i = 0usize;
    while i + 8 <= z {
        // SAFETY: `i + 8 <= z <= min(mins.len(), maxs.len())` guarantees both 32-byte unaligned
        // loads lie within `mins` and `maxs`.
        let (mn_raw, mx_raw) = unsafe {
            (
                _mm256_loadu_si256(min_ptr.add(i) as *const __m256i),
                _mm256_loadu_si256(max_ptr.add(i) as *const __m256i),
            )
        };
        let mn = _mm256_xor_si256(mn_raw, sign_bit);
        let mx = _mm256_xor_si256(mx_raw, sign_bit);
        let fail = _mm256_or_si256(_mm256_cmpgt_epi32(vlo, mx), _mm256_cmpgt_epi32(mn, vhi));
        let hit = _mm256_andnot_si256(fail, all_ones);
        let mask = (_mm256_movemask_ps(_mm256_castsi256_ps(hit)) as u32) as u64;
        out[i / 64] |= mask << (i % 64);
        i += 8;
    }
    while i < z {
        if maxs[i] >= lo_v && mins[i] <= hi_v {
            out[i / 64] |= 1u64 << (i % 64);
        }
        i += 1;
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
