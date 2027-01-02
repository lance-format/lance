// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Signed int8 batch distance kernels (`L2`, `Cosine`, `Dot`) with runtime-dispatched SIMD.
//!
//! Accumulates exact integer sums over `i8` vectors in `[-128, 127]`, avoiding
//! widening the entire vector matrix to `f32` before scoring:
//!
//! - `Dot`: computes exact `Σ(q_i · y_i)` in `i64` and returns `(1.0 - dot as f64) as f32`.
//! - `L2`: precomputes exact `Σ(q_i²)` once per batch, computes fused `(Σ(q_i · y_i), Σ(y_i²))`
//!   in a single pass per row, and combines `Σ(q_i²) + Σ(y_i²) - 2·Σ(q_i · y_i)` in exact
//!   integer arithmetic (zero cancellation error).
//! - `Cosine`: shares the same precomputed `Σ(q_i²)` and fused `(Σ(q_i · y_i), Σ(y_i²))` pass,
//!   returning `NaN` when either vector has zero norm to match the `f32` cosine convention.
//!
//! Each inner `i32` accumulation chunk is bounded to [`I8_I32_ACCUMULATOR_MAX_LEN`]
//! (`65_536`) elements and widened into `i64`, so signed `i32` lanes and horizontal
//! reductions cannot overflow for any vector dimension.

use super::{BatchKernel, assert_batch_output_layout};

/// Maximum elements accumulated into `i32` before widening to `i64`.
///
/// Since `|a[i] * b[i]| <= 128 * 128 = 16_384`, `65_536` terms sum to at most
/// `1_073_741_824` (`2^30 <= i32::MAX / 2`), leaving 2x headroom against signed
/// overflow while staying a multiple of the 64-byte SIMD unroll width.
const I8_I32_ACCUMULATOR_MAX_LEN: usize = 65_536;

/// Single-pass `i32`/`u32` accumulators for one chunk of `(Σ(a·b), Σ(b²))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DotAndNorm {
    dot: i32,
    norm_b_sq: u32,
}

lance_core::dispatch! {
    static DOT_I8_BATCH: Dispatch<BatchKernel<i8>> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[
                x86::DOT_I8_BATCH_AVX512_VNNI,
                x86::DOT_I8_BATCH_AVX2,
                DOT_I8_BATCH_SCALAR,
            ]
        }
        #[cfg(target_arch = "aarch64")]
        {
            &[arm::DOT_I8_BATCH_DOTPROD, DOT_I8_BATCH_SCALAR]
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            &[DOT_I8_BATCH_SCALAR]
        }
    };
}

lance_core::dispatch! {
    static L2_I8_BATCH: Dispatch<BatchKernel<i8>> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[
                x86::L2_I8_BATCH_AVX512_VNNI,
                x86::L2_I8_BATCH_AVX2,
                L2_I8_BATCH_SCALAR,
            ]
        }
        #[cfg(target_arch = "aarch64")]
        {
            &[arm::L2_I8_BATCH_DOTPROD, L2_I8_BATCH_SCALAR]
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            &[L2_I8_BATCH_SCALAR]
        }
    };
}

lance_core::dispatch! {
    static COSINE_I8_BATCH: Dispatch<BatchKernel<i8>> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[
                x86::COSINE_I8_BATCH_AVX512_VNNI,
                x86::COSINE_I8_BATCH_AVX2,
                COSINE_I8_BATCH_SCALAR,
            ]
        }
        #[cfg(target_arch = "aarch64")]
        {
            &[arm::COSINE_I8_BATCH_DOTPROD, COSINE_I8_BATCH_SCALAR]
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            &[COSINE_I8_BATCH_SCALAR]
        }
    };
}

#[inline]
fn dot_from_sum(dot_xy: i64) -> f32 {
    (1.0 - dot_xy as f64) as f32
}

#[inline]
fn l2_from_terms(q_norm_sq: i64, dot_xy: i64, y_norm_sq: i64) -> f32 {
    // `Σ(q_i - y_i)² = Σq_i² + Σy_i² - 2·Σ(q_i·y_i)`.
    // For Arrow `FixedSizeListArray` dimensions (`dim <= i32::MAX`), every term
    // and the final squared distance are strictly below `2^47 << i64::MAX`.
    (q_norm_sq + y_norm_sq - 2 * dot_xy) as f32
}

#[inline]
fn cosine_from_terms(q_norm_sq: f64, dot_xy: i64, y_norm_sq: i64) -> f32 {
    let denom = (q_norm_sq * y_norm_sq as f64).sqrt();
    (1.0 - dot_xy as f64 / denom) as f32
}

/// Portable scalar `i8` dot chunk (wrapping mod 2^32), also used for SIMD tails.
#[inline]
fn dot_i8_chunk_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b)
        .fold(0i32, |sum, (&x, &y)| sum.wrapping_add(x as i32 * y as i32))
}

/// Portable scalar fused `(Σ(a·b), Σ(b²))` chunk (wrapping mod 2^32), also used for SIMD tails.
#[inline]
fn dot_and_norm_i8_chunk_scalar(a: &[i8], b: &[i8]) -> DotAndNorm {
    let mut dot = 0i32;
    let mut norm_b_sq = 0u32;
    for (&x, &y) in a.iter().zip(b) {
        let (xi, yi) = (x as i32, y as i32);
        dot = dot.wrapping_add(xi * yi);
        norm_b_sq = norm_b_sq.wrapping_add((yi * yi) as u32);
    }
    DotAndNorm { dot, norm_b_sq }
}

/// Expands the chunked/unchunked batch loop directly inside each `#[target_feature]`
/// kernel so the chunk function inlines without crossing a target-feature boundary.
macro_rules! dot_batch_body {
    ($query:expr, $batch:expr, $dim:expr, $out:expr, $dot_chunk:path) => {{
        if $out.is_empty() {
            return;
        }
        if $dim <= I8_I32_ACCUMULATOR_MAX_LEN {
            for (score, row) in $out.iter_mut().zip($batch.chunks_exact($dim)) {
                *score = dot_from_sum($dot_chunk($query, row) as i64);
            }
        } else {
            for (score, row) in $out.iter_mut().zip($batch.chunks_exact($dim)) {
                let mut dot = 0i64;
                for (q_chunk, y_chunk) in $query
                    .chunks(I8_I32_ACCUMULATOR_MAX_LEN)
                    .zip(row.chunks(I8_I32_ACCUMULATOR_MAX_LEN))
                {
                    dot += $dot_chunk(q_chunk, y_chunk) as i64;
                }
                *score = dot_from_sum(dot);
            }
        }
    }};
}

macro_rules! l2_batch_body {
    ($query:expr, $batch:expr, $dim:expr, $out:expr, $dot_chunk:path, $dot_and_norm_chunk:path) => {{
        if $out.is_empty() {
            return;
        }
        if $dim <= I8_I32_ACCUMULATOR_MAX_LEN {
            let q_norm_sq = $dot_chunk($query, $query) as u32 as i64;
            for (score, row) in $out.iter_mut().zip($batch.chunks_exact($dim)) {
                let acc = $dot_and_norm_chunk($query, row);
                *score = l2_from_terms(q_norm_sq, acc.dot as i64, acc.norm_b_sq as i64);
            }
        } else {
            let mut q_norm_sq = 0i64;
            for q_chunk in $query.chunks(I8_I32_ACCUMULATOR_MAX_LEN) {
                q_norm_sq += $dot_chunk(q_chunk, q_chunk) as u32 as i64;
            }
            for (score, row) in $out.iter_mut().zip($batch.chunks_exact($dim)) {
                let mut dot = 0i64;
                let mut y_norm_sq = 0i64;
                for (q_chunk, y_chunk) in $query
                    .chunks(I8_I32_ACCUMULATOR_MAX_LEN)
                    .zip(row.chunks(I8_I32_ACCUMULATOR_MAX_LEN))
                {
                    let acc = $dot_and_norm_chunk(q_chunk, y_chunk);
                    dot += acc.dot as i64;
                    y_norm_sq += acc.norm_b_sq as i64;
                }
                *score = l2_from_terms(q_norm_sq, dot, y_norm_sq);
            }
        }
    }};
}

macro_rules! cosine_batch_body {
    ($query:expr, $batch:expr, $dim:expr, $out:expr, $dot_chunk:path, $dot_and_norm_chunk:path) => {{
        if $out.is_empty() {
            return;
        }
        if $dim <= I8_I32_ACCUMULATOR_MAX_LEN {
            let q_norm_sq = $dot_chunk($query, $query) as u32 as i64;
            if q_norm_sq == 0 {
                $out.fill(f32::NAN);
                return;
            }
            let q_norm_sq = q_norm_sq as f64;
            for (score, row) in $out.iter_mut().zip($batch.chunks_exact($dim)) {
                let acc = $dot_and_norm_chunk($query, row);
                *score = cosine_from_terms(q_norm_sq, acc.dot as i64, acc.norm_b_sq as i64);
            }
        } else {
            let mut q_norm_sq = 0i64;
            for q_chunk in $query.chunks(I8_I32_ACCUMULATOR_MAX_LEN) {
                q_norm_sq += $dot_chunk(q_chunk, q_chunk) as u32 as i64;
            }
            if q_norm_sq == 0 {
                $out.fill(f32::NAN);
                return;
            }
            let q_norm_sq = q_norm_sq as f64;
            for (score, row) in $out.iter_mut().zip($batch.chunks_exact($dim)) {
                let mut dot = 0i64;
                let mut y_norm_sq = 0i64;
                for (q_chunk, y_chunk) in $query
                    .chunks(I8_I32_ACCUMULATOR_MAX_LEN)
                    .zip(row.chunks(I8_I32_ACCUMULATOR_MAX_LEN))
                {
                    let acc = $dot_and_norm_chunk(q_chunk, y_chunk);
                    dot += acc.dot as i64;
                    y_norm_sq += acc.norm_b_sq as i64;
                }
                *score = cosine_from_terms(q_norm_sq, dot, y_norm_sq);
            }
        }
    }};
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(DOT_I8_BATCH_SCALAR: BatchKernel<i8>)]
    fn dot_i8_batch_scalar(query: &[i8], batch: &[i8], dim: usize, out: &mut [f32]) {
        dot_batch_body!(query, batch, dim, out, dot_i8_chunk_scalar);
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(L2_I8_BATCH_SCALAR: BatchKernel<i8>)]
    fn l2_i8_batch_scalar(query: &[i8], batch: &[i8], dim: usize, out: &mut [f32]) {
        l2_batch_body!(query, batch, dim, out, dot_i8_chunk_scalar, dot_and_norm_i8_chunk_scalar);
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(COSINE_I8_BATCH_SCALAR: BatchKernel<i8>)]
    fn cosine_i8_batch_scalar(query: &[i8], batch: &[i8], dim: usize, out: &mut [f32]) {
        cosine_batch_body!(query, batch, dim, out, dot_i8_chunk_scalar, dot_and_norm_i8_chunk_scalar);
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{
        BatchKernel, DotAndNorm, I8_I32_ACCUMULATOR_MAX_LEN, cosine_from_terms,
        dot_and_norm_i8_chunk_scalar, dot_from_sum, dot_i8_chunk_scalar, l2_from_terms,
    };

    /// Horizontal sum of all 8 x i32 lanes in a `__m256i`.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn hsum_epi32_avx2(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256(v, 1);
        let sum128 = _mm_add_epi32(lo, hi);
        let hi64 = _mm_unpackhi_epi64(sum128, sum128);
        let sum64 = _mm_add_epi32(sum128, hi64);
        let hi32 = _mm_shuffle_epi32::<0x01>(sum64);
        _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32))
    }

    /// Vectorized `cosine_from_terms` for 4 rows in exact IEEE-754 `f64`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn store_cosine_4_avx2(
        q_norm_sq: f64,
        dots: [i64; 4],
        y_norms: [i64; 4],
        out: &mut [f32],
    ) {
        let qv = _mm256_set1_pd(q_norm_sq);
        let yv = _mm256_set_pd(
            y_norms[3] as f64,
            y_norms[2] as f64,
            y_norms[1] as f64,
            y_norms[0] as f64,
        );
        let dv = _mm256_set_pd(
            dots[3] as f64,
            dots[2] as f64,
            dots[1] as f64,
            dots[0] as f64,
        );
        let denom = _mm256_sqrt_pd(_mm256_mul_pd(qv, yv));
        let res = _mm256_sub_pd(_mm256_set1_pd(1.0), _mm256_div_pd(dv, denom));
        let res_f32 = _mm256_cvtpd_ps(res);
        // SAFETY: Caller passes a 4-element output slice.
        unsafe { _mm_storeu_ps(out.as_mut_ptr(), res_f32) };
    }

    /// AVX2 path: sign-extend `i8 -> i16` (`vpmovsxbw`) and accumulate with `vpmaddwd`.
    /// 64 elements/iter (2x unrolled), then 16 elements/iter, then scalar tail.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) fn dot_i8_chunk_avx2(a: &[i8], b: &[i8]) -> i32 {
        let len = a.len().min(b.len());
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let mut i = 0usize;

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();

        while i + 64 <= len {
            // SAFETY: `i + 64 <= len <= a.len().min(b.len())`.
            unsafe {
                let a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(i) as *const __m128i));
                let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(i) as *const __m128i));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));

                let a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(i + 16) as *const __m128i));
                let b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(i + 16) as *const __m128i));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b1));

                let a2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(i + 32) as *const __m128i));
                let b2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(i + 32) as *const __m128i));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a2, b2));

                let a3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(i + 48) as *const __m128i));
                let b3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(i + 48) as *const __m128i));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a3, b3));
            }
            i += 64;
        }

        acc0 = _mm256_add_epi32(acc0, acc1);

        while i + 16 <= len {
            // SAFETY: `i + 16 <= len <= a.len().min(b.len())`.
            unsafe {
                let av = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(i) as *const __m128i));
                let bv = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(i) as *const __m128i));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(av, bv));
            }
            i += 16;
        }

        hsum_epi32_avx2(acc0).wrapping_add(dot_i8_chunk_scalar(&a[i..len], &b[i..len]))
    }

    /// AVX2 fused `(Σ(a·b), Σ(b²))` path: reuses sign-extended `b` registers for `b²`.
    /// 32 elements/iter, then 16 elements/iter, then scalar tail.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) fn dot_and_norm_i8_chunk_avx2(a: &[i8], b: &[i8]) -> DotAndNorm {
        let len = a.len().min(b.len());
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let mut i = 0usize;

        let mut dot0 = _mm256_setzero_si256();
        let mut dot1 = _mm256_setzero_si256();
        let mut nb0 = _mm256_setzero_si256();
        let mut nb1 = _mm256_setzero_si256();

        while i + 32 <= len {
            // SAFETY: `i + 32 <= len <= a.len().min(b.len())`.
            unsafe {
                let a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(i) as *const __m128i));
                let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(i) as *const __m128i));
                dot0 = _mm256_add_epi32(dot0, _mm256_madd_epi16(a0, b0));
                nb0 = _mm256_add_epi32(nb0, _mm256_madd_epi16(b0, b0));

                let a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(i + 16) as *const __m128i));
                let b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(i + 16) as *const __m128i));
                dot1 = _mm256_add_epi32(dot1, _mm256_madd_epi16(a1, b1));
                nb1 = _mm256_add_epi32(nb1, _mm256_madd_epi16(b1, b1));
            }
            i += 32;
        }

        dot0 = _mm256_add_epi32(dot0, dot1);
        nb0 = _mm256_add_epi32(nb0, nb1);

        while i + 16 <= len {
            // SAFETY: `i + 16 <= len <= a.len().min(b.len())`.
            unsafe {
                let av = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(i) as *const __m128i));
                let bv = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(i) as *const __m128i));
                dot0 = _mm256_add_epi32(dot0, _mm256_madd_epi16(av, bv));
                nb0 = _mm256_add_epi32(nb0, _mm256_madd_epi16(bv, bv));
            }
            i += 16;
        }

        let tail = dot_and_norm_i8_chunk_scalar(&a[i..len], &b[i..len]);
        DotAndNorm {
            dot: hsum_epi32_avx2(dot0).wrapping_add(tail.dot),
            norm_b_sq: (hsum_epi32_avx2(nb0) as u32).wrapping_add(tail.norm_b_sq),
        }
    }

    /// 4-row AVX2 dot kernel sharing `query` sign-extension across 4 batch rows.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn dot_i8_chunk_4rows_avx2(q: &[i8], rows: [&[i8]; 4]) -> [i32; 4] {
        let len = q.len();
        let qp = q.as_ptr();
        let p0 = rows[0].as_ptr();
        let p1 = rows[1].as_ptr();
        let p2 = rows[2].as_ptr();
        let p3 = rows[3].as_ptr();
        let mut i = 0usize;

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        while i + 16 <= len {
            // SAFETY: Caller guarantees `q` and all 4 rows have length `len`.
            unsafe {
                let qv = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp.add(i) as *const __m128i));
                let r0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(i) as *const __m128i));
                let r1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(i) as *const __m128i));
                let r2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(i) as *const __m128i));
                let r3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(i) as *const __m128i));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(qv, r0));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(qv, r1));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(qv, r2));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(qv, r3));
            }
            i += 16;
        }

        [
            hsum_epi32_avx2(acc0).wrapping_add(dot_i8_chunk_scalar(&q[i..], &rows[0][i..])),
            hsum_epi32_avx2(acc1).wrapping_add(dot_i8_chunk_scalar(&q[i..], &rows[1][i..])),
            hsum_epi32_avx2(acc2).wrapping_add(dot_i8_chunk_scalar(&q[i..], &rows[2][i..])),
            hsum_epi32_avx2(acc3).wrapping_add(dot_i8_chunk_scalar(&q[i..], &rows[3][i..])),
        ]
    }

    /// 2-row AVX2 fused `(Σ(q·y), Σ(y²))` kernel sharing `query` sign-extension across 2 rows.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn dot_and_norm_i8_chunk_2rows_avx2(q: &[i8], r0: &[i8], r1: &[i8]) -> [DotAndNorm; 2] {
        let len = q.len();
        let qp = q.as_ptr();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let mut i = 0usize;

        let mut d0 = _mm256_setzero_si256();
        let mut d1 = _mm256_setzero_si256();
        let mut n0 = _mm256_setzero_si256();
        let mut n1 = _mm256_setzero_si256();

        while i + 16 <= len {
            // SAFETY: Caller guarantees `q`, `r0`, and `r1` have length `len`.
            unsafe {
                let qv = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp.add(i) as *const __m128i));
                let y0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(i) as *const __m128i));
                let y1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(i) as *const __m128i));
                d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(qv, y0));
                n0 = _mm256_add_epi32(n0, _mm256_madd_epi16(y0, y0));
                d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(qv, y1));
                n1 = _mm256_add_epi32(n1, _mm256_madd_epi16(y1, y1));
            }
            i += 16;
        }

        let t0 = dot_and_norm_i8_chunk_scalar(&q[i..], &r0[i..]);
        let t1 = dot_and_norm_i8_chunk_scalar(&q[i..], &r1[i..]);
        [
            DotAndNorm {
                dot: hsum_epi32_avx2(d0).wrapping_add(t0.dot),
                norm_b_sq: (hsum_epi32_avx2(n0) as u32).wrapping_add(t0.norm_b_sq),
            },
            DotAndNorm {
                dot: hsum_epi32_avx2(d1).wrapping_add(t1.dot),
                norm_b_sq: (hsum_epi32_avx2(n1) as u32).wrapping_add(t1.norm_b_sq),
            },
        ]
    }

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) DOT_I8_BATCH_AVX2: BatchKernel<i8>)]
        pub(super) fn dot_i8_batch_avx2(query: &[i8], batch: &[i8], dim: usize, out: &mut [f32]) {
            if out.is_empty() {
                return;
            }
            if dim <= I8_I32_ACCUMULATOR_MAX_LEN {
                let mut row_idx = 0usize;
                let n_rows = out.len();
                while row_idx + 4 <= n_rows {
                    let base = row_idx * dim;
                    let dots = dot_i8_chunk_4rows_avx2(
                        query,
                        [
                            &batch[base..base + dim],
                            &batch[base + dim..base + 2 * dim],
                            &batch[base + 2 * dim..base + 3 * dim],
                            &batch[base + 3 * dim..base + 4 * dim],
                        ],
                    );
                    out[row_idx] = dot_from_sum(dots[0] as i64);
                    out[row_idx + 1] = dot_from_sum(dots[1] as i64);
                    out[row_idx + 2] = dot_from_sum(dots[2] as i64);
                    out[row_idx + 3] = dot_from_sum(dots[3] as i64);
                    row_idx += 4;
                }
                for (score, row) in out[row_idx..]
                    .iter_mut()
                    .zip(batch[row_idx * dim..].chunks_exact(dim))
                {
                    *score = dot_from_sum(dot_i8_chunk_avx2(query, row) as i64);
                }
            } else {
                dot_batch_body!(query, batch, dim, out, dot_i8_chunk_avx2);
            }
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) L2_I8_BATCH_AVX2: BatchKernel<i8>)]
        pub(super) fn l2_i8_batch_avx2(query: &[i8], batch: &[i8], dim: usize, out: &mut [f32]) {
            if out.is_empty() {
                return;
            }
            if dim <= I8_I32_ACCUMULATOR_MAX_LEN {
                let q_norm_sq = dot_i8_chunk_avx2(query, query) as u32 as i64;
                let mut row_idx = 0usize;
                let n_rows = out.len();
                while row_idx + 2 <= n_rows {
                    let base = row_idx * dim;
                    let accs = dot_and_norm_i8_chunk_2rows_avx2(
                        query,
                        &batch[base..base + dim],
                        &batch[base + dim..base + 2 * dim],
                    );
                    out[row_idx] =
                        l2_from_terms(q_norm_sq, accs[0].dot as i64, accs[0].norm_b_sq as i64);
                    out[row_idx + 1] =
                        l2_from_terms(q_norm_sq, accs[1].dot as i64, accs[1].norm_b_sq as i64);
                    row_idx += 2;
                }
                if row_idx < n_rows {
                    let acc = dot_and_norm_i8_chunk_avx2(query, &batch[row_idx * dim..]);
                    out[row_idx] = l2_from_terms(q_norm_sq, acc.dot as i64, acc.norm_b_sq as i64);
                }
            } else {
                l2_batch_body!(
                    query,
                    batch,
                    dim,
                    out,
                    dot_i8_chunk_avx2,
                    dot_and_norm_i8_chunk_avx2
                );
            }
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) COSINE_I8_BATCH_AVX2: BatchKernel<i8>)]
        pub(super) fn cosine_i8_batch_avx2(query: &[i8], batch: &[i8], dim: usize, out: &mut [f32]) {
            if out.is_empty() {
                return;
            }
            if dim <= I8_I32_ACCUMULATOR_MAX_LEN {
                let q_norm_sq = dot_i8_chunk_avx2(query, query) as u32 as i64;
                if q_norm_sq == 0 {
                    out.fill(f32::NAN);
                    return;
                }
                let q_norm_sq = q_norm_sq as f64;
                let mut row_idx = 0usize;
                let n_rows = out.len();
                while row_idx + 4 <= n_rows {
                    let base = row_idx * dim;
                    let a01 = dot_and_norm_i8_chunk_2rows_avx2(
                        query,
                        &batch[base..base + dim],
                        &batch[base + dim..base + 2 * dim],
                    );
                    let a23 = dot_and_norm_i8_chunk_2rows_avx2(
                        query,
                        &batch[base + 2 * dim..base + 3 * dim],
                        &batch[base + 3 * dim..base + 4 * dim],
                    );
                    // SAFETY: `row_idx + 4 <= out.len()` and `avx2` is enabled.
                    unsafe {
                        store_cosine_4_avx2(
                            q_norm_sq,
                            [
                                a01[0].dot as i64,
                                a01[1].dot as i64,
                                a23[0].dot as i64,
                                a23[1].dot as i64,
                            ],
                            [
                                a01[0].norm_b_sq as i64,
                                a01[1].norm_b_sq as i64,
                                a23[0].norm_b_sq as i64,
                                a23[1].norm_b_sq as i64,
                            ],
                            &mut out[row_idx..row_idx + 4],
                        );
                    }
                    row_idx += 4;
                }
                for (score, row) in out[row_idx..]
                    .iter_mut()
                    .zip(batch[row_idx * dim..].chunks_exact(dim))
                {
                    let acc = dot_and_norm_i8_chunk_avx2(query, row);
                    *score = cosine_from_terms(q_norm_sq, acc.dot as i64, acc.norm_b_sq as i64);
                }
            } else {
                cosine_batch_body!(
                    query,
                    batch,
                    dim,
                    out,
                    dot_i8_chunk_avx2,
                    dot_and_norm_i8_chunk_avx2
                );
            }
        }
    }

    /// Computes `128 * Σ(q_i)` (mod `2^32`) once per batch for the AVX-512 VNNI dot bias correction.
    ///
    /// For every signed `i8` element `x`, `(x ^ 0x80) as u8 == x as i32 + 128`.
    /// Over `n_vecs = len.div_ceil(64)` zero-padded 64-byte vectors, `vpsadbw(q ^ 0x80, 0)`
    /// accumulates `Σ(q_i) + n_vecs * 64 * 128`, so `(sad << 7) - (n_vecs << 20)` yields exact
    /// `128 * Σ(q_i)` mod `2^32` with zero scalar tail.
    #[target_feature(enable = "avx512f", enable = "avx512bw")]
    #[inline]
    fn sum_i8_x128_avx512(a: &[i8]) -> u32 {
        let len = a.len();
        if len == 0 {
            return 0;
        }
        let ptr = a.as_ptr();
        let sign_flip = _mm512_set1_epi8(0x80u8 as i8);
        let zeros = _mm512_setzero_si512();
        let mut sad = _mm512_setzero_si512();
        let mut i = 0usize;

        while i + 64 <= len {
            // SAFETY: `i + 64 <= len == a.len()`.
            let v = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
            sad = _mm512_add_epi32(sad, _mm512_sad_epu8(_mm512_xor_si512(v, sign_flip), zeros));
            i += 64;
        }
        if i < len {
            let mask = (1u64 << (len - i)) - 1;
            // SAFETY: `mask` enables only the `len - i` in-bounds lanes.
            let v = unsafe { _mm512_maskz_loadu_epi8(mask, ptr.add(i)) };
            sad = _mm512_add_epi32(sad, _mm512_sad_epu8(_mm512_xor_si512(v, sign_flip), zeros));
        }

        let n_vecs = len.div_ceil(64) as u32;
        (_mm512_reduce_add_epi32(sad) as u32)
            .wrapping_shl(7)
            .wrapping_sub(n_vecs.wrapping_shl(20))
    }

    /// AVX-512 VNNI path (Ice Lake+, Sapphire Rapids+, Zen 4/5):
    /// `vpdpbusd(a ^ 0x80, b) - 128 * Σ(b)`, 128 elements/iter with masked 64-byte tail.
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vnni")]
    #[inline]
    pub(super) fn dot_i8_chunk_avx512_vnni(a: &[i8], b: &[i8]) -> i32 {
        let len = a.len().min(b.len());
        if len == 0 {
            return 0;
        }
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let sign_flip = _mm512_set1_epi8(0x80u8 as i8);
        let zeros = _mm512_setzero_si512();

        let mut dot0 = _mm512_setzero_si512();
        let mut dot1 = _mm512_setzero_si512();
        let mut sumb0 = _mm512_setzero_si512();
        let mut sumb1 = _mm512_setzero_si512();
        let mut i = 0usize;

        while i + 128 <= len {
            // SAFETY: `i + 128 <= len <= a.len().min(b.len())`.
            unsafe {
                let a0 = _mm512_loadu_si512(a_ptr.add(i) as *const __m512i);
                let b0 = _mm512_loadu_si512(b_ptr.add(i) as *const __m512i);
                dot0 = _mm512_dpbusd_epi32(dot0, _mm512_xor_si512(a0, sign_flip), b0);
                sumb0 = _mm512_add_epi32(
                    sumb0,
                    _mm512_sad_epu8(_mm512_xor_si512(b0, sign_flip), zeros),
                );

                let a1 = _mm512_loadu_si512(a_ptr.add(i + 64) as *const __m512i);
                let b1 = _mm512_loadu_si512(b_ptr.add(i + 64) as *const __m512i);
                dot1 = _mm512_dpbusd_epi32(dot1, _mm512_xor_si512(a1, sign_flip), b1);
                sumb1 = _mm512_add_epi32(
                    sumb1,
                    _mm512_sad_epu8(_mm512_xor_si512(b1, sign_flip), zeros),
                );
            }
            i += 128;
        }

        dot0 = _mm512_add_epi32(dot0, dot1);
        sumb0 = _mm512_add_epi32(sumb0, sumb1);

        if i + 64 <= len {
            // SAFETY: `i + 64 <= len <= a.len().min(b.len())`.
            unsafe {
                let av = _mm512_loadu_si512(a_ptr.add(i) as *const __m512i);
                let bv = _mm512_loadu_si512(b_ptr.add(i) as *const __m512i);
                dot0 = _mm512_dpbusd_epi32(dot0, _mm512_xor_si512(av, sign_flip), bv);
                sumb0 = _mm512_add_epi32(
                    sumb0,
                    _mm512_sad_epu8(_mm512_xor_si512(bv, sign_flip), zeros),
                );
            }
            i += 64;
        }

        if i < len {
            let mask = (1u64 << (len - i)) - 1;
            // SAFETY: `mask` enables only the `len - i` in-bounds lanes; masked zero lanes
            // contribute `(0 ^ 0x80) * 0 = 0` to `dpbusd` and `+128` to `sad_epu8`, matching
            // a full 64-byte iteration's constant offset.
            unsafe {
                let av = _mm512_maskz_loadu_epi8(mask, a_ptr.add(i));
                let bv = _mm512_maskz_loadu_epi8(mask, b_ptr.add(i));
                dot0 = _mm512_dpbusd_epi32(dot0, _mm512_xor_si512(av, sign_flip), bv);
                sumb0 = _mm512_add_epi32(
                    sumb0,
                    _mm512_sad_epu8(_mm512_xor_si512(bv, sign_flip), zeros),
                );
            }
        }

        let bias = (len.div_ceil(64) as u32).wrapping_shl(20);
        let adj = _mm512_sub_epi32(dot0, _mm512_slli_epi32(sumb0, 7));
        (_mm512_reduce_add_epi32(adj) as u32).wrapping_add(bias) as i32
    }

    /// AVX-512 VNNI fused `(Σ(a·b), Σ(b²))` path.
    ///
    /// Both `vpdpbusd(a ^ 0x80, b)` and `vpdpbusd(b ^ 0x80, b)` share the exact same
    /// `128 * Σ(b)` bias correction (including exact handling of `i8::MIN = -128` without
    /// saturation). 128 elements/iter with masked 64-byte tail.
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vnni")]
    #[inline]
    pub(super) fn dot_and_norm_i8_chunk_avx512_vnni(a: &[i8], b: &[i8]) -> DotAndNorm {
        let len = a.len().min(b.len());
        if len == 0 {
            return DotAndNorm {
                dot: 0,
                norm_b_sq: 0,
            };
        }
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let sign_flip = _mm512_set1_epi8(0x80u8 as i8);
        let zeros = _mm512_setzero_si512();

        let mut dot0 = _mm512_setzero_si512();
        let mut dot1 = _mm512_setzero_si512();
        let mut nb0 = _mm512_setzero_si512();
        let mut nb1 = _mm512_setzero_si512();
        let mut sumb0 = _mm512_setzero_si512();
        let mut sumb1 = _mm512_setzero_si512();
        let mut i = 0usize;

        while i + 128 <= len {
            // SAFETY: `i + 128 <= len <= a.len().min(b.len())`.
            unsafe {
                let a0 = _mm512_loadu_si512(a_ptr.add(i) as *const __m512i);
                let b0 = _mm512_loadu_si512(b_ptr.add(i) as *const __m512i);
                let b0_u = _mm512_xor_si512(b0, sign_flip);
                dot0 = _mm512_dpbusd_epi32(dot0, _mm512_xor_si512(a0, sign_flip), b0);
                nb0 = _mm512_dpbusd_epi32(nb0, b0_u, b0);
                sumb0 = _mm512_add_epi32(sumb0, _mm512_sad_epu8(b0_u, zeros));

                let a1 = _mm512_loadu_si512(a_ptr.add(i + 64) as *const __m512i);
                let b1 = _mm512_loadu_si512(b_ptr.add(i + 64) as *const __m512i);
                let b1_u = _mm512_xor_si512(b1, sign_flip);
                dot1 = _mm512_dpbusd_epi32(dot1, _mm512_xor_si512(a1, sign_flip), b1);
                nb1 = _mm512_dpbusd_epi32(nb1, b1_u, b1);
                sumb1 = _mm512_add_epi32(sumb1, _mm512_sad_epu8(b1_u, zeros));
            }
            i += 128;
        }

        dot0 = _mm512_add_epi32(dot0, dot1);
        nb0 = _mm512_add_epi32(nb0, nb1);
        sumb0 = _mm512_add_epi32(sumb0, sumb1);

        if i + 64 <= len {
            // SAFETY: `i + 64 <= len <= a.len().min(b.len())`.
            unsafe {
                let av = _mm512_loadu_si512(a_ptr.add(i) as *const __m512i);
                let bv = _mm512_loadu_si512(b_ptr.add(i) as *const __m512i);
                let b_u = _mm512_xor_si512(bv, sign_flip);
                dot0 = _mm512_dpbusd_epi32(dot0, _mm512_xor_si512(av, sign_flip), bv);
                nb0 = _mm512_dpbusd_epi32(nb0, b_u, bv);
                sumb0 = _mm512_add_epi32(sumb0, _mm512_sad_epu8(b_u, zeros));
            }
            i += 64;
        }

        if i < len {
            let mask = (1u64 << (len - i)) - 1;
            // SAFETY: `mask` enables only the `len - i` in-bounds lanes.
            unsafe {
                let av = _mm512_maskz_loadu_epi8(mask, a_ptr.add(i));
                let bv = _mm512_maskz_loadu_epi8(mask, b_ptr.add(i));
                let b_u = _mm512_xor_si512(bv, sign_flip);
                dot0 = _mm512_dpbusd_epi32(dot0, _mm512_xor_si512(av, sign_flip), bv);
                nb0 = _mm512_dpbusd_epi32(nb0, b_u, bv);
                sumb0 = _mm512_add_epi32(sumb0, _mm512_sad_epu8(b_u, zeros));
            }
        }

        let bias = (len.div_ceil(64) as u32).wrapping_shl(20);
        let corr = _mm512_slli_epi32(sumb0, 7);
        DotAndNorm {
            dot: (_mm512_reduce_add_epi32(_mm512_sub_epi32(dot0, corr)) as u32).wrapping_add(bias)
                as i32,
            norm_b_sq: (_mm512_reduce_add_epi32(_mm512_sub_epi32(nb0, corr)) as u32)
                .wrapping_add(bias),
        }
    }

    /// 4-row AVX-512 VNNI dot kernel using precomputed `q_corr = 128 * Σ(q_i)`.
    ///
    /// Computing `vpdpbusd(y ^ 0x80, q)` puts the constant bias on `q`, eliminating
    /// per-row `vpsadbw` instructions completely while sharing `q` loads across 4 rows.
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vnni")]
    #[inline]
    fn dot_i8_chunk_4rows_avx512_vnni(q: &[i8], q_corr: u32, rows: [&[i8]; 4]) -> [i32; 4] {
        let len = q.len();
        if len == 0 {
            return [0; 4];
        }
        let qp = q.as_ptr();
        let p0 = rows[0].as_ptr();
        let p1 = rows[1].as_ptr();
        let p2 = rows[2].as_ptr();
        let p3 = rows[3].as_ptr();
        let sign_flip = _mm512_set1_epi8(0x80u8 as i8);

        let mut d0 = _mm512_setzero_si512();
        let mut d1 = _mm512_setzero_si512();
        let mut d2 = _mm512_setzero_si512();
        let mut d3 = _mm512_setzero_si512();
        let mut i = 0usize;

        while i + 64 <= len {
            // SAFETY: Caller guarantees `q` and all 4 rows have length `len`.
            unsafe {
                let qv = _mm512_loadu_si512(qp.add(i) as *const __m512i);
                let y0 = _mm512_loadu_si512(p0.add(i) as *const __m512i);
                let y1 = _mm512_loadu_si512(p1.add(i) as *const __m512i);
                let y2 = _mm512_loadu_si512(p2.add(i) as *const __m512i);
                let y3 = _mm512_loadu_si512(p3.add(i) as *const __m512i);
                d0 = _mm512_dpbusd_epi32(d0, _mm512_xor_si512(y0, sign_flip), qv);
                d1 = _mm512_dpbusd_epi32(d1, _mm512_xor_si512(y1, sign_flip), qv);
                d2 = _mm512_dpbusd_epi32(d2, _mm512_xor_si512(y2, sign_flip), qv);
                d3 = _mm512_dpbusd_epi32(d3, _mm512_xor_si512(y3, sign_flip), qv);
            }
            i += 64;
        }
        if i < len {
            let mask = (1u64 << (len - i)) - 1;
            // SAFETY: `mask` enables only the `len - i` in-bounds lanes.
            unsafe {
                let qv = _mm512_maskz_loadu_epi8(mask, qp.add(i));
                let y0 = _mm512_maskz_loadu_epi8(mask, p0.add(i));
                let y1 = _mm512_maskz_loadu_epi8(mask, p1.add(i));
                let y2 = _mm512_maskz_loadu_epi8(mask, p2.add(i));
                let y3 = _mm512_maskz_loadu_epi8(mask, p3.add(i));
                d0 = _mm512_dpbusd_epi32(d0, _mm512_xor_si512(y0, sign_flip), qv);
                d1 = _mm512_dpbusd_epi32(d1, _mm512_xor_si512(y1, sign_flip), qv);
                d2 = _mm512_dpbusd_epi32(d2, _mm512_xor_si512(y2, sign_flip), qv);
                d3 = _mm512_dpbusd_epi32(d3, _mm512_xor_si512(y3, sign_flip), qv);
            }
        }

        [
            (_mm512_reduce_add_epi32(d0) as u32).wrapping_sub(q_corr) as i32,
            (_mm512_reduce_add_epi32(d1) as u32).wrapping_sub(q_corr) as i32,
            (_mm512_reduce_add_epi32(d2) as u32).wrapping_sub(q_corr) as i32,
            (_mm512_reduce_add_epi32(d3) as u32).wrapping_sub(q_corr) as i32,
        ]
    }

    /// 4-row AVX-512 VNNI fused `(Σ(q·y), Σ(y²))` kernel sharing `q` and `q ^ 0x80` across 4 rows.
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vnni")]
    #[inline]
    fn dot_and_norm_i8_chunk_4rows_avx512_vnni(q: &[i8], rows: [&[i8]; 4]) -> [DotAndNorm; 4] {
        let len = q.len();
        if len == 0 {
            return [DotAndNorm {
                dot: 0,
                norm_b_sq: 0,
            }; 4];
        }
        let qp = q.as_ptr();
        let p0 = rows[0].as_ptr();
        let p1 = rows[1].as_ptr();
        let p2 = rows[2].as_ptr();
        let p3 = rows[3].as_ptr();
        let sign_flip = _mm512_set1_epi8(0x80u8 as i8);
        let zeros = _mm512_setzero_si512();

        let mut d0 = _mm512_setzero_si512();
        let mut d1 = _mm512_setzero_si512();
        let mut d2 = _mm512_setzero_si512();
        let mut d3 = _mm512_setzero_si512();
        let mut n0 = _mm512_setzero_si512();
        let mut n1 = _mm512_setzero_si512();
        let mut n2 = _mm512_setzero_si512();
        let mut n3 = _mm512_setzero_si512();
        let mut s0 = _mm512_setzero_si512();
        let mut s1 = _mm512_setzero_si512();
        let mut s2 = _mm512_setzero_si512();
        let mut s3 = _mm512_setzero_si512();
        let mut i = 0usize;

        while i + 64 <= len {
            // SAFETY: Caller guarantees `q` and all 4 rows have length `len`.
            unsafe {
                let q_u =
                    _mm512_xor_si512(_mm512_loadu_si512(qp.add(i) as *const __m512i), sign_flip);

                let y0 = _mm512_loadu_si512(p0.add(i) as *const __m512i);
                let y0_u = _mm512_xor_si512(y0, sign_flip);
                d0 = _mm512_dpbusd_epi32(d0, q_u, y0);
                n0 = _mm512_dpbusd_epi32(n0, y0_u, y0);
                s0 = _mm512_add_epi32(s0, _mm512_sad_epu8(y0_u, zeros));

                let y1 = _mm512_loadu_si512(p1.add(i) as *const __m512i);
                let y1_u = _mm512_xor_si512(y1, sign_flip);
                d1 = _mm512_dpbusd_epi32(d1, q_u, y1);
                n1 = _mm512_dpbusd_epi32(n1, y1_u, y1);
                s1 = _mm512_add_epi32(s1, _mm512_sad_epu8(y1_u, zeros));

                let y2 = _mm512_loadu_si512(p2.add(i) as *const __m512i);
                let y2_u = _mm512_xor_si512(y2, sign_flip);
                d2 = _mm512_dpbusd_epi32(d2, q_u, y2);
                n2 = _mm512_dpbusd_epi32(n2, y2_u, y2);
                s2 = _mm512_add_epi32(s2, _mm512_sad_epu8(y2_u, zeros));

                let y3 = _mm512_loadu_si512(p3.add(i) as *const __m512i);
                let y3_u = _mm512_xor_si512(y3, sign_flip);
                d3 = _mm512_dpbusd_epi32(d3, q_u, y3);
                n3 = _mm512_dpbusd_epi32(n3, y3_u, y3);
                s3 = _mm512_add_epi32(s3, _mm512_sad_epu8(y3_u, zeros));
            }
            i += 64;
        }
        if i < len {
            let mask = (1u64 << (len - i)) - 1;
            // SAFETY: `mask` enables only the `len - i` in-bounds lanes.
            unsafe {
                let q_u = _mm512_xor_si512(_mm512_maskz_loadu_epi8(mask, qp.add(i)), sign_flip);

                let y0 = _mm512_maskz_loadu_epi8(mask, p0.add(i));
                let y0_u = _mm512_xor_si512(y0, sign_flip);
                d0 = _mm512_dpbusd_epi32(d0, q_u, y0);
                n0 = _mm512_dpbusd_epi32(n0, y0_u, y0);
                s0 = _mm512_add_epi32(s0, _mm512_sad_epu8(y0_u, zeros));

                let y1 = _mm512_maskz_loadu_epi8(mask, p1.add(i));
                let y1_u = _mm512_xor_si512(y1, sign_flip);
                d1 = _mm512_dpbusd_epi32(d1, q_u, y1);
                n1 = _mm512_dpbusd_epi32(n1, y1_u, y1);
                s1 = _mm512_add_epi32(s1, _mm512_sad_epu8(y1_u, zeros));

                let y2 = _mm512_maskz_loadu_epi8(mask, p2.add(i));
                let y2_u = _mm512_xor_si512(y2, sign_flip);
                d2 = _mm512_dpbusd_epi32(d2, q_u, y2);
                n2 = _mm512_dpbusd_epi32(n2, y2_u, y2);
                s2 = _mm512_add_epi32(s2, _mm512_sad_epu8(y2_u, zeros));

                let y3 = _mm512_maskz_loadu_epi8(mask, p3.add(i));
                let y3_u = _mm512_xor_si512(y3, sign_flip);
                d3 = _mm512_dpbusd_epi32(d3, q_u, y3);
                n3 = _mm512_dpbusd_epi32(n3, y3_u, y3);
                s3 = _mm512_add_epi32(s3, _mm512_sad_epu8(y3_u, zeros));
            }
        }

        let bias = (len.div_ceil(64) as u32).wrapping_shl(20);
        let c0 = _mm512_slli_epi32(s0, 7);
        let c1 = _mm512_slli_epi32(s1, 7);
        let c2 = _mm512_slli_epi32(s2, 7);
        let c3 = _mm512_slli_epi32(s3, 7);
        [
            DotAndNorm {
                dot: (_mm512_reduce_add_epi32(_mm512_sub_epi32(d0, c0)) as u32).wrapping_add(bias)
                    as i32,
                norm_b_sq: (_mm512_reduce_add_epi32(_mm512_sub_epi32(n0, c0)) as u32)
                    .wrapping_add(bias),
            },
            DotAndNorm {
                dot: (_mm512_reduce_add_epi32(_mm512_sub_epi32(d1, c1)) as u32).wrapping_add(bias)
                    as i32,
                norm_b_sq: (_mm512_reduce_add_epi32(_mm512_sub_epi32(n1, c1)) as u32)
                    .wrapping_add(bias),
            },
            DotAndNorm {
                dot: (_mm512_reduce_add_epi32(_mm512_sub_epi32(d2, c2)) as u32).wrapping_add(bias)
                    as i32,
                norm_b_sq: (_mm512_reduce_add_epi32(_mm512_sub_epi32(n2, c2)) as u32)
                    .wrapping_add(bias),
            },
            DotAndNorm {
                dot: (_mm512_reduce_add_epi32(_mm512_sub_epi32(d3, c3)) as u32).wrapping_add(bias)
                    as i32,
                norm_b_sq: (_mm512_reduce_add_epi32(_mm512_sub_epi32(n3, c3)) as u32)
                    .wrapping_add(bias),
            },
        ]
    }

    lance_core::target_kernel! {
        #[target_features("avx512f", "avx512bw", "avx512vnni")]
        #[candidate(pub(super) DOT_I8_BATCH_AVX512_VNNI: BatchKernel<i8>)]
        pub(super) fn dot_i8_batch_avx512_vnni(
            query: &[i8],
            batch: &[i8],
            dim: usize,
            out: &mut [f32],
        ) {
            if out.is_empty() {
                return;
            }
            if dim <= I8_I32_ACCUMULATOR_MAX_LEN {
                let q_corr = sum_i8_x128_avx512(query);
                let mut row_idx = 0usize;
                let n_rows = out.len();
                while row_idx + 4 <= n_rows {
                    let base = row_idx * dim;
                    let dots = dot_i8_chunk_4rows_avx512_vnni(
                        query,
                        q_corr,
                        [
                            &batch[base..base + dim],
                            &batch[base + dim..base + 2 * dim],
                            &batch[base + 2 * dim..base + 3 * dim],
                            &batch[base + 3 * dim..base + 4 * dim],
                        ],
                    );
                    out[row_idx] = dot_from_sum(dots[0] as i64);
                    out[row_idx + 1] = dot_from_sum(dots[1] as i64);
                    out[row_idx + 2] = dot_from_sum(dots[2] as i64);
                    out[row_idx + 3] = dot_from_sum(dots[3] as i64);
                    row_idx += 4;
                }
                for (score, row) in out[row_idx..]
                    .iter_mut()
                    .zip(batch[row_idx * dim..].chunks_exact(dim))
                {
                    *score = dot_from_sum(dot_i8_chunk_avx512_vnni(query, row) as i64);
                }
            } else {
                dot_batch_body!(query, batch, dim, out, dot_i8_chunk_avx512_vnni);
            }
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx512f", "avx512bw", "avx512vnni")]
        #[candidate(pub(super) L2_I8_BATCH_AVX512_VNNI: BatchKernel<i8>)]
        pub(super) fn l2_i8_batch_avx512_vnni(
            query: &[i8],
            batch: &[i8],
            dim: usize,
            out: &mut [f32],
        ) {
            if out.is_empty() {
                return;
            }
            if dim <= I8_I32_ACCUMULATOR_MAX_LEN {
                let q_norm_sq = dot_i8_chunk_avx512_vnni(query, query) as u32 as i64;
                let mut row_idx = 0usize;
                let n_rows = out.len();
                while row_idx + 4 <= n_rows {
                    let base = row_idx * dim;
                    let accs = dot_and_norm_i8_chunk_4rows_avx512_vnni(
                        query,
                        [
                            &batch[base..base + dim],
                            &batch[base + dim..base + 2 * dim],
                            &batch[base + 2 * dim..base + 3 * dim],
                            &batch[base + 3 * dim..base + 4 * dim],
                        ],
                    );
                    out[row_idx] =
                        l2_from_terms(q_norm_sq, accs[0].dot as i64, accs[0].norm_b_sq as i64);
                    out[row_idx + 1] =
                        l2_from_terms(q_norm_sq, accs[1].dot as i64, accs[1].norm_b_sq as i64);
                    out[row_idx + 2] =
                        l2_from_terms(q_norm_sq, accs[2].dot as i64, accs[2].norm_b_sq as i64);
                    out[row_idx + 3] =
                        l2_from_terms(q_norm_sq, accs[3].dot as i64, accs[3].norm_b_sq as i64);
                    row_idx += 4;
                }
                for (score, row) in out[row_idx..]
                    .iter_mut()
                    .zip(batch[row_idx * dim..].chunks_exact(dim))
                {
                    let acc = dot_and_norm_i8_chunk_avx512_vnni(query, row);
                    *score = l2_from_terms(q_norm_sq, acc.dot as i64, acc.norm_b_sq as i64);
                }
            } else {
                l2_batch_body!(
                    query,
                    batch,
                    dim,
                    out,
                    dot_i8_chunk_avx512_vnni,
                    dot_and_norm_i8_chunk_avx512_vnni
                );
            }
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx512f", "avx512bw", "avx512vnni")]
        #[candidate(pub(super) COSINE_I8_BATCH_AVX512_VNNI: BatchKernel<i8>)]
        pub(super) fn cosine_i8_batch_avx512_vnni(
            query: &[i8],
            batch: &[i8],
            dim: usize,
            out: &mut [f32],
        ) {
            if out.is_empty() {
                return;
            }
            if dim <= I8_I32_ACCUMULATOR_MAX_LEN {
                let q_norm_sq = dot_i8_chunk_avx512_vnni(query, query) as u32 as i64;
                if q_norm_sq == 0 {
                    out.fill(f32::NAN);
                    return;
                }
                let q_norm_sq = q_norm_sq as f64;
                let mut row_idx = 0usize;
                let n_rows = out.len();
                while row_idx + 4 <= n_rows {
                    let base = row_idx * dim;
                    let accs = dot_and_norm_i8_chunk_4rows_avx512_vnni(
                        query,
                        [
                            &batch[base..base + dim],
                            &batch[base + dim..base + 2 * dim],
                            &batch[base + 2 * dim..base + 3 * dim],
                            &batch[base + 3 * dim..base + 4 * dim],
                        ],
                    );
                    // SAFETY: `row_idx + 4 <= out.len()` and `avx512f` implies `avx2`.
                    unsafe {
                        store_cosine_4_avx2(
                            q_norm_sq,
                            [
                                accs[0].dot as i64,
                                accs[1].dot as i64,
                                accs[2].dot as i64,
                                accs[3].dot as i64,
                            ],
                            [
                                accs[0].norm_b_sq as i64,
                                accs[1].norm_b_sq as i64,
                                accs[2].norm_b_sq as i64,
                                accs[3].norm_b_sq as i64,
                            ],
                            &mut out[row_idx..row_idx + 4],
                        );
                    }
                    row_idx += 4;
                }
                for (score, row) in out[row_idx..]
                    .iter_mut()
                    .zip(batch[row_idx * dim..].chunks_exact(dim))
                {
                    let acc = dot_and_norm_i8_chunk_avx512_vnni(query, row);
                    *score = cosine_from_terms(q_norm_sq, acc.dot as i64, acc.norm_b_sq as i64);
                }
            } else {
                cosine_batch_body!(
                    query,
                    batch,
                    dim,
                    out,
                    dot_i8_chunk_avx512_vnni,
                    dot_and_norm_i8_chunk_avx512_vnni
                );
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    use super::{
        BatchKernel, DotAndNorm, I8_I32_ACCUMULATOR_MAX_LEN, cosine_from_terms,
        dot_and_norm_i8_chunk_scalar, dot_from_sum, dot_i8_chunk_scalar, l2_from_terms,
    };

    /// NEON SDOT path: 64 elements/iter with four accumulators, then 16 elements/iter.
    #[target_feature(enable = "dotprod")]
    #[inline]
    pub(super) fn dot_i8_chunk_dotprod(a: &[i8], b: &[i8]) -> i32 {
        let len = a.len().min(b.len());
        let (left, left_rest) = a[..len].as_chunks::<64>();
        let (right, right_rest) = b[..len].as_chunks::<64>();

        let mut sum = vdupq_n_s32(0);
        // Rows shorter than 64 elements skip folding the unused accumulators.
        if !left.is_empty() {
            let mut sums = [vdupq_n_s32(0); 4];
            for (left, right) in left.iter().zip(right) {
                // SAFETY: Each chunk contains 64 bytes and NEON loads can be unaligned.
                let (x, y) = unsafe { (vld1q_s8_x4(left.as_ptr()), vld1q_s8_x4(right.as_ptr())) };
                sums[0] = vdotq_s32(sums[0], x.0, y.0);
                sums[1] = vdotq_s32(sums[1], x.1, y.1);
                sums[2] = vdotq_s32(sums[2], x.2, y.2);
                sums[3] = vdotq_s32(sums[3], x.3, y.3);
            }
            sum = vaddq_s32(vaddq_s32(sums[0], sums[1]), vaddq_s32(sums[2], sums[3]));
        }

        let (left, left_tail) = left_rest.as_chunks::<16>();
        let (right, right_tail) = right_rest.as_chunks::<16>();
        for (left, right) in left.iter().zip(right) {
            // SAFETY: Each chunk contains 16 bytes and NEON loads can be unaligned.
            let (x, y) = unsafe { (vld1q_s8(left.as_ptr()), vld1q_s8(right.as_ptr())) };
            sum = vdotq_s32(sum, x, y);
        }

        vaddvq_s32(sum).wrapping_add(dot_i8_chunk_scalar(left_tail, right_tail))
    }

    /// NEON SDOT fused `(Σ(a·b), Σ(b²))` path: 64 elements/iter with four
    /// accumulators per term, then 16 elements/iter.
    #[target_feature(enable = "dotprod")]
    #[inline]
    pub(super) fn dot_and_norm_i8_chunk_dotprod(a: &[i8], b: &[i8]) -> DotAndNorm {
        let len = a.len().min(b.len());
        let (left, left_rest) = a[..len].as_chunks::<64>();
        let (right, right_rest) = b[..len].as_chunks::<64>();

        let mut acc_dot = vdupq_n_s32(0);
        let mut acc_nb = vdupq_n_s32(0);

        // Rows shorter than 64 elements skip folding the unused accumulators.
        if !left.is_empty() {
            let mut dot = [vdupq_n_s32(0); 4];
            let mut nb = [vdupq_n_s32(0); 4];
            for (left, right) in left.iter().zip(right) {
                // SAFETY: Each chunk contains 64 bytes and NEON loads can be unaligned.
                let (x, y) = unsafe { (vld1q_s8_x4(left.as_ptr()), vld1q_s8_x4(right.as_ptr())) };
                dot[0] = vdotq_s32(dot[0], x.0, y.0);
                nb[0] = vdotq_s32(nb[0], y.0, y.0);

                dot[1] = vdotq_s32(dot[1], x.1, y.1);
                nb[1] = vdotq_s32(nb[1], y.1, y.1);

                dot[2] = vdotq_s32(dot[2], x.2, y.2);
                nb[2] = vdotq_s32(nb[2], y.2, y.2);

                dot[3] = vdotq_s32(dot[3], x.3, y.3);
                nb[3] = vdotq_s32(nb[3], y.3, y.3);
            }
            acc_dot = vaddq_s32(vaddq_s32(dot[0], dot[1]), vaddq_s32(dot[2], dot[3]));
            acc_nb = vaddq_s32(vaddq_s32(nb[0], nb[1]), vaddq_s32(nb[2], nb[3]));
        }

        let (left, left_tail) = left_rest.as_chunks::<16>();
        let (right, right_tail) = right_rest.as_chunks::<16>();
        for (left, right) in left.iter().zip(right) {
            // SAFETY: Each chunk contains 16 bytes and NEON loads can be unaligned.
            let (x, y) = unsafe { (vld1q_s8(left.as_ptr()), vld1q_s8(right.as_ptr())) };
            acc_dot = vdotq_s32(acc_dot, x, y);
            acc_nb = vdotq_s32(acc_nb, y, y);
        }

        let tail = dot_and_norm_i8_chunk_scalar(left_tail, right_tail);
        DotAndNorm {
            dot: vaddvq_s32(acc_dot).wrapping_add(tail.dot),
            norm_b_sq: (vaddvq_s32(acc_nb) as u32).wrapping_add(tail.norm_b_sq),
        }
    }

    lance_core::target_kernel! {
        #[target_features("dotprod")]
        #[candidate(pub(super) DOT_I8_BATCH_DOTPROD: BatchKernel<i8>)]
        pub(super) fn dot_i8_batch_dotprod(query: &[i8], batch: &[i8], dim: usize, out: &mut [f32]) {
            dot_batch_body!(query, batch, dim, out, dot_i8_chunk_dotprod);
        }
    }

    lance_core::target_kernel! {
        #[target_features("dotprod")]
        #[candidate(pub(super) L2_I8_BATCH_DOTPROD: BatchKernel<i8>)]
        pub(super) fn l2_i8_batch_dotprod(query: &[i8], batch: &[i8], dim: usize, out: &mut [f32]) {
            l2_batch_body!(
                query,
                batch,
                dim,
                out,
                dot_i8_chunk_dotprod,
                dot_and_norm_i8_chunk_dotprod
            );
        }
    }

    lance_core::target_kernel! {
        #[target_features("dotprod")]
        #[candidate(pub(super) COSINE_I8_BATCH_DOTPROD: BatchKernel<i8>)]
        pub(super) fn cosine_i8_batch_dotprod(query: &[i8], batch: &[i8], dim: usize, out: &mut [f32]) {
            cosine_batch_body!(
                query,
                batch,
                dim,
                out,
                dot_i8_chunk_dotprod,
                dot_and_norm_i8_chunk_dotprod
            );
        }
    }
}

/// Writes signed `i8` dot distances (`1.0 - dot`) from `query` to each `dim`-sized
/// row of `batch` into `out`.
pub(super) fn dot_distance_batch_into(query: &[i8], batch: &[i8], dim: usize, out: &mut [f32]) {
    assert_batch_output_layout(query.len(), batch.len(), dim, out.len());
    DOT_I8_BATCH.get().call(query, batch, dim, out);
}

/// Writes signed `i8` squared L2 distances from `query` to each `dim`-sized
/// row of `batch` into `out`.
pub(super) fn l2_distance_batch_into(query: &[i8], batch: &[i8], dim: usize, out: &mut [f32]) {
    assert_batch_output_layout(query.len(), batch.len(), dim, out.len());
    L2_I8_BATCH.get().call(query, batch, dim, out);
}

/// Writes signed `i8` cosine distances from `query` to each `dim`-sized
/// row of `batch` into `out`.
pub(super) fn cosine_distance_batch_into(query: &[i8], batch: &[i8], dim: usize, out: &mut [f32]) {
    assert_batch_output_layout(query.len(), batch.len(), dim, out.len());
    COSINE_I8_BATCH.get().call(query, batch, dim, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::{
        cosine_distance_batch_into as f32_cosine_batch, dot_distance_batch_into as f32_dot_batch,
        l2_distance_batch_into as f32_l2_batch,
    };

    fn random_i8(len: usize, seed: u32) -> Vec<i8> {
        let mut state = 0xC0FFEE_u32.wrapping_add(seed.wrapping_mul(7919));
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1103515245).wrapping_add(12345);
                (state >> 16) as i8
            })
            .collect()
    }

    fn ref_dot_distance(q: &[i8], y: &[i8]) -> f32 {
        let dot: i128 = q.iter().zip(y).map(|(&a, &b)| a as i128 * b as i128).sum();
        (1.0 - dot as f64) as f32
    }

    fn ref_l2_distance(q: &[i8], y: &[i8]) -> f32 {
        let l2: i128 = q
            .iter()
            .zip(y)
            .map(|(&a, &b)| {
                let d = a as i128 - b as i128;
                d * d
            })
            .sum();
        l2 as f32
    }

    fn ref_cosine_distance(q: &[i8], y: &[i8]) -> f32 {
        let mut dot = 0i128;
        let mut q2 = 0i128;
        let mut y2 = 0i128;
        for (&a, &b) in q.iter().zip(y) {
            let (a, b) = (a as i128, b as i128);
            dot += a * b;
            q2 += a * a;
            y2 += b * b;
        }
        (1.0 - dot as f64 / ((q2 as f64) * (y2 as f64)).sqrt()) as f32
    }

    fn assert_score_close(got: f32, want: f32, eps: f32, label: &str) {
        if want.is_nan() {
            assert!(got.is_nan(), "{label}: expected NaN, got {got}");
        } else {
            let tol = eps.max(want.abs() * eps);
            assert!(
                (got - want).abs() <= tol,
                "{label}: got={got}, want={want}, diff={}, tol={tol}",
                (got - want).abs()
            );
        }
    }

    #[test]
    fn rejects_invalid_batch_layout() {
        let q = [1i8, 2];
        let b = [1i8, 2, 3, 4];
        for f in [
            dot_distance_batch_into,
            l2_distance_batch_into,
            cosine_distance_batch_into,
        ] {
            assert!(
                std::panic::catch_unwind(|| {
                    let mut out = [0.0; 2];
                    f(&q, &b, 0, &mut out);
                })
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(|| {
                    let mut out = [0.0; 2];
                    f(&[1i8], &b, 2, &mut out);
                })
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(|| {
                    let mut out = [0.0; 2];
                    f(&q, &[1i8, 2, 3], 2, &mut out);
                })
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(|| {
                    let mut out = [0.0; 1];
                    f(&q, &b, 2, &mut out);
                })
                .is_err()
            );
        }
    }

    #[test]
    fn empty_batch_is_noop() {
        let q = [1i8, -2, 3];
        let mut out = [];
        for dispatch in [&DOT_I8_BATCH, &L2_I8_BATCH, &COSINE_I8_BATCH] {
            for candidate in dispatch.candidates() {
                let Some(kernel) = candidate.kernel() else {
                    continue;
                };
                kernel.call(&q, &[], 3, &mut out);
            }
        }
        dot_distance_batch_into(&q, &[], 3, &mut out);
        l2_distance_batch_into(&q, &[], 3, &mut out);
        cosine_distance_batch_into(&q, &[], 3, &mut out);
    }

    #[test]
    fn batch_kernels_match_reference_and_f32_across_dims_and_patterns() {
        const DIMS: &[usize] = &[
            1, 3, 7, 15, 16, 31, 32, 50, 63, 64, 65, 127, 128, 130, 255, 256, 384, 1024, 1536,
        ];
        for &dim in DIMS {
            let alt = |first: i8, second: i8| {
                (0..dim)
                    .map(|i| if i % 2 == 0 { first } else { second })
                    .collect::<Vec<_>>()
            };
            let q_rand = random_i8(dim, dim as u32);
            let q_neg: Vec<i8> = q_rand.iter().map(|&v| v.saturating_neg()).collect();
            let rows: Vec<Vec<i8>> = vec![
                random_i8(dim, dim as u32 + 100),
                random_i8(dim, dim as u32 + 200),
                q_rand.clone(),
                q_neg,
                vec![0; dim],
                vec![i8::MIN; dim],
                vec![i8::MAX; dim],
                alt(i8::MIN, i8::MAX),
                alt(i8::MAX, i8::MIN),
                vec![1; dim],
                vec![-1; dim],
            ];
            let queries: Vec<(&str, Vec<i8>)> = vec![
                ("rand", q_rand),
                ("min", vec![i8::MIN; dim]),
                ("max", vec![i8::MAX; dim]),
                ("zero", vec![0; dim]),
                ("alt", alt(i8::MIN, i8::MAX)),
            ];
            let flat: Vec<i8> = rows.iter().flatten().copied().collect();
            let flat_f32: Vec<f32> = flat.iter().map(|&v| v as f32).collect();

            for (q_label, q) in &queries {
                let q_f32: Vec<f32> = q.iter().map(|&v| v as f32).collect();

                let mut f32_dot = vec![0.0; rows.len()];
                let mut f32_l2 = vec![0.0; rows.len()];
                let mut f32_cos = vec![0.0; rows.len()];
                f32_dot_batch(&q_f32, &flat_f32, dim, &mut f32_dot);
                f32_l2_batch(&q_f32, &flat_f32, dim, &mut f32_l2);
                f32_cosine_batch(&q_f32, &flat_f32, dim, &mut f32_cos);

                let ref_dot: Vec<f32> = rows.iter().map(|r| ref_dot_distance(q, r)).collect();
                let ref_l2: Vec<f32> = rows.iter().map(|r| ref_l2_distance(q, r)).collect();
                let ref_cos: Vec<f32> = rows.iter().map(|r| ref_cosine_distance(q, r)).collect();

                let mut got = vec![f32::NEG_INFINITY; rows.len()];

                for candidate in DOT_I8_BATCH.candidates() {
                    let Some(kernel) = candidate.kernel() else {
                        continue;
                    };
                    got.fill(f32::NEG_INFINITY);
                    kernel.call(q, &flat, dim, &mut got);
                    for i in 0..rows.len() {
                        assert_eq!(
                            got[i].to_bits(),
                            ref_dot[i].to_bits(),
                            "{} dim={dim} q={q_label} row={i}",
                            candidate.name()
                        );
                        assert_score_close(got[i], f32_dot[i], 1e-5, "dot vs f32");
                    }
                }

                for candidate in L2_I8_BATCH.candidates() {
                    let Some(kernel) = candidate.kernel() else {
                        continue;
                    };
                    got.fill(f32::NEG_INFINITY);
                    kernel.call(q, &flat, dim, &mut got);
                    for i in 0..rows.len() {
                        assert_eq!(
                            got[i].to_bits(),
                            ref_l2[i].to_bits(),
                            "{} dim={dim} q={q_label} row={i}",
                            candidate.name()
                        );
                        assert_score_close(got[i], f32_l2[i], 1e-5, "l2 vs f32");
                    }
                }

                for candidate in COSINE_I8_BATCH.candidates() {
                    let Some(kernel) = candidate.kernel() else {
                        continue;
                    };
                    got.fill(f32::NEG_INFINITY);
                    kernel.call(q, &flat, dim, &mut got);
                    for i in 0..rows.len() {
                        assert_score_close(
                            got[i],
                            ref_cos[i],
                            1e-6,
                            &format!("{} dim={dim} q={q_label} row={i}", candidate.name()),
                        );
                        assert_score_close(
                            got[i],
                            f32_cos[i],
                            1e-5,
                            &format!("cos vs f32 dim={dim} q={q_label} row={i}"),
                        );
                    }
                }
            }
        }
    }

    /// Dimensions above `I8_I32_ACCUMULATOR_MAX_LEN` (and especially 140_000,
    /// where `140_000 * (-128)^2 = 2_293_760_000 > i32::MAX`) must match exact
    /// i128 references without signed `i32` overflow.
    #[test]
    fn chunk_flushing_prevents_i32_overflow() {
        for &dim in &[
            I8_I32_ACCUMULATOR_MAX_LEN - 1,
            I8_I32_ACCUMULATOR_MAX_LEN,
            I8_I32_ACCUMULATOR_MAX_LEN + 1,
            131_072,
            140_000,
        ] {
            let q = vec![i8::MIN; dim];
            let r_same = vec![i8::MIN; dim];
            // Change the sign on the tail chunk so dropping or incorrectly accumulating
            // the final chunk alters the cosine angle as well as Dot and L2.
            let mut r_mixed_tail = vec![i8::MAX; dim];
            let tail_start = (dim / 2).min(I8_I32_ACCUMULATOR_MAX_LEN);
            for (idx, val) in r_mixed_tail[tail_start..].iter_mut().enumerate() {
                *val = if idx % 3 == 0 { -64 } else { 127 };
            }
            let r_zero = vec![0i8; dim];
            let mut batch = Vec::with_capacity(dim * 3);
            batch.extend_from_slice(&r_same);
            batch.extend_from_slice(&r_mixed_tail);
            batch.extend_from_slice(&r_zero);

            let want_dot = [
                ref_dot_distance(&q, &r_same),
                ref_dot_distance(&q, &r_mixed_tail),
                ref_dot_distance(&q, &r_zero),
            ];
            let want_l2 = [
                ref_l2_distance(&q, &r_same),
                ref_l2_distance(&q, &r_mixed_tail),
                ref_l2_distance(&q, &r_zero),
            ];
            let want_cos = [
                ref_cosine_distance(&q, &r_same),
                ref_cosine_distance(&q, &r_mixed_tail),
                ref_cosine_distance(&q, &r_zero),
            ];

            let mut out = [f32::NEG_INFINITY; 3];
            for candidate in DOT_I8_BATCH.candidates() {
                let Some(kernel) = candidate.kernel() else {
                    continue;
                };
                out.fill(f32::NEG_INFINITY);
                kernel.call(&q, &batch, dim, &mut out);
                for i in 0..3 {
                    assert_eq!(
                        out[i].to_bits(),
                        want_dot[i].to_bits(),
                        "{} dim={dim} row={i}",
                        candidate.name()
                    );
                }
            }
            for candidate in L2_I8_BATCH.candidates() {
                let Some(kernel) = candidate.kernel() else {
                    continue;
                };
                out.fill(f32::NEG_INFINITY);
                kernel.call(&q, &batch, dim, &mut out);
                for i in 0..3 {
                    assert_eq!(
                        out[i].to_bits(),
                        want_l2[i].to_bits(),
                        "{} dim={dim} row={i}",
                        candidate.name()
                    );
                }
            }
            for candidate in COSINE_I8_BATCH.candidates() {
                let Some(kernel) = candidate.kernel() else {
                    continue;
                };
                out.fill(f32::NEG_INFINITY);
                kernel.call(&q, &batch, dim, &mut out);
                for i in 0..3 {
                    assert_score_close(
                        out[i],
                        want_cos[i],
                        1e-6,
                        &format!("{} dim={dim} row={i}", candidate.name()),
                    );
                }
            }
        }
    }

    /// Guards against tests silently skipping the NEON dotprod kernels and
    /// checks every length 0..=1100 (including unaligned slices and unequal lengths).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aarch64_dotprod_selection_and_chunk_parity() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        assert_eq!(
            DOT_I8_BATCH.selected().name(),
            arm::DOT_I8_BATCH_DOTPROD.name()
        );
        assert_eq!(
            L2_I8_BATCH.selected().name(),
            arm::L2_I8_BATCH_DOTPROD.name()
        );
        assert_eq!(
            COSINE_I8_BATCH.selected().name(),
            arm::COSINE_I8_BATCH_DOTPROD.name()
        );

        let min_buf = vec![i8::MIN; 1104];
        let max_buf = vec![i8::MAX; 1104];
        for len in 0..=1100 {
            let a_raw = random_i8(len + 3, 2 * len as u32);
            let b_raw = random_i8(len + 5, 2 * len as u32 + 1);
            // Deliberately unaligned slice starts to exercise unaligned NEON loads.
            let a = &a_raw[1..1 + len];
            let b = &b_raw[3..3 + len];
            // SAFETY: dotprod feature was checked above.
            unsafe {
                assert_eq!(
                    arm::dot_i8_chunk_dotprod(a, b),
                    dot_i8_chunk_scalar(a, b),
                    "dot random len={len}"
                );
                assert_eq!(
                    arm::dot_and_norm_i8_chunk_dotprod(a, b),
                    dot_and_norm_i8_chunk_scalar(a, b),
                    "dot_and_norm random len={len}"
                );
                assert_eq!(
                    arm::dot_and_norm_i8_chunk_dotprod(&min_buf[1..1 + len], &max_buf[3..3 + len]),
                    dot_and_norm_i8_chunk_scalar(&min_buf[1..1 + len], &max_buf[3..3 + len]),
                    "dot_and_norm min-max len={len}"
                );
            }
        }

        // Unequal lengths crossing both 64-byte and 16-byte SIMD strides use the common prefix.
        for (a_len, b_len) in [(129usize, 65usize), (65, 129)] {
            let a = random_i8(a_len, 7);
            let b = random_i8(b_len, 11);
            let n = a_len.min(b_len);
            // SAFETY: dotprod feature was checked above.
            unsafe {
                assert_eq!(
                    arm::dot_i8_chunk_dotprod(&a, &b),
                    dot_i8_chunk_scalar(&a[..n], &b[..n])
                );
                assert_eq!(
                    arm::dot_and_norm_i8_chunk_dotprod(&a, &b),
                    dot_and_norm_i8_chunk_scalar(&a[..n], &b[..n])
                );
            }
        }
    }

    /// Guards against tests silently skipping the x86 SIMD kernels and checks every
    /// length 0..=1100 (including unaligned slices, extremes, and unequal lengths).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_simd_selection_and_chunk_parity() {
        let has_avx512_vnni = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni");
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");

        if has_avx512_vnni {
            assert_eq!(
                DOT_I8_BATCH.selected().name(),
                x86::DOT_I8_BATCH_AVX512_VNNI.name()
            );
            assert_eq!(
                L2_I8_BATCH.selected().name(),
                x86::L2_I8_BATCH_AVX512_VNNI.name()
            );
            assert_eq!(
                COSINE_I8_BATCH.selected().name(),
                x86::COSINE_I8_BATCH_AVX512_VNNI.name()
            );
        } else if has_avx2 {
            assert_eq!(
                DOT_I8_BATCH.selected().name(),
                x86::DOT_I8_BATCH_AVX2.name()
            );
            assert_eq!(L2_I8_BATCH.selected().name(), x86::L2_I8_BATCH_AVX2.name());
            assert_eq!(
                COSINE_I8_BATCH.selected().name(),
                x86::COSINE_I8_BATCH_AVX2.name()
            );
        }

        let min_buf = vec![i8::MIN; 1104];
        let max_buf = vec![i8::MAX; 1104];
        for len in 0..=1100 {
            let a_raw = random_i8(len + 3, 2 * len as u32);
            let b_raw = random_i8(len + 5, 2 * len as u32 + 1);
            let a = &a_raw[1..1 + len];
            let b = &b_raw[3..3 + len];
            if has_avx2 {
                // SAFETY: `avx2` was checked above.
                unsafe {
                    assert_eq!(
                        x86::dot_i8_chunk_avx2(a, b),
                        dot_i8_chunk_scalar(a, b),
                        "avx2 dot random len={len}"
                    );
                    assert_eq!(
                        x86::dot_and_norm_i8_chunk_avx2(a, b),
                        dot_and_norm_i8_chunk_scalar(a, b),
                        "avx2 dot_and_norm random len={len}"
                    );
                    assert_eq!(
                        x86::dot_and_norm_i8_chunk_avx2(&min_buf[1..1 + len], &min_buf[3..3 + len]),
                        dot_and_norm_i8_chunk_scalar(&min_buf[1..1 + len], &min_buf[3..3 + len]),
                        "avx2 dot_and_norm min-min len={len}"
                    );
                    assert_eq!(
                        x86::dot_and_norm_i8_chunk_avx2(&min_buf[1..1 + len], &max_buf[3..3 + len]),
                        dot_and_norm_i8_chunk_scalar(&min_buf[1..1 + len], &max_buf[3..3 + len]),
                        "avx2 dot_and_norm min-max len={len}"
                    );
                }
            }
            if has_avx512_vnni {
                // SAFETY: `avx512f`, `avx512bw`, and `avx512vnni` were checked above.
                unsafe {
                    assert_eq!(
                        x86::dot_i8_chunk_avx512_vnni(a, b),
                        dot_i8_chunk_scalar(a, b),
                        "avx512vnni dot random len={len}"
                    );
                    assert_eq!(
                        x86::dot_and_norm_i8_chunk_avx512_vnni(a, b),
                        dot_and_norm_i8_chunk_scalar(a, b),
                        "avx512vnni dot_and_norm random len={len}"
                    );
                    assert_eq!(
                        x86::dot_and_norm_i8_chunk_avx512_vnni(
                            &min_buf[1..1 + len],
                            &min_buf[3..3 + len]
                        ),
                        dot_and_norm_i8_chunk_scalar(&min_buf[1..1 + len], &min_buf[3..3 + len]),
                        "avx512vnni dot_and_norm min-min len={len}"
                    );
                    assert_eq!(
                        x86::dot_and_norm_i8_chunk_avx512_vnni(
                            &min_buf[1..1 + len],
                            &max_buf[3..3 + len]
                        ),
                        dot_and_norm_i8_chunk_scalar(&min_buf[1..1 + len], &max_buf[3..3 + len]),
                        "avx512vnni dot_and_norm min-max len={len}"
                    );
                }
            }
        }

        // Unequal lengths crossing 128/64/32/16-byte SIMD strides use the common prefix.
        for (a_len, b_len) in [(193usize, 65usize), (65, 193)] {
            let a = random_i8(a_len, 7);
            let b = random_i8(b_len, 11);
            let n = a_len.min(b_len);
            if has_avx2 {
                // SAFETY: `avx2` was checked above.
                unsafe {
                    assert_eq!(
                        x86::dot_i8_chunk_avx2(&a, &b),
                        dot_i8_chunk_scalar(&a[..n], &b[..n])
                    );
                    assert_eq!(
                        x86::dot_and_norm_i8_chunk_avx2(&a, &b),
                        dot_and_norm_i8_chunk_scalar(&a[..n], &b[..n])
                    );
                }
            }
            if has_avx512_vnni {
                // SAFETY: `avx512f`, `avx512bw`, and `avx512vnni` were checked above.
                unsafe {
                    assert_eq!(
                        x86::dot_i8_chunk_avx512_vnni(&a, &b),
                        dot_i8_chunk_scalar(&a[..n], &b[..n])
                    );
                    assert_eq!(
                        x86::dot_and_norm_i8_chunk_avx512_vnni(&a, &b),
                        dot_and_norm_i8_chunk_scalar(&a[..n], &b[..n])
                    );
                }
            }
        }
    }
}
