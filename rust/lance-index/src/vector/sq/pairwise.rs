// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Symmetric SQ code-to-code scoring with exact integer kernels.
//!
//! A code reconstructs `x̃ = lower + value_scale * code`, so squared L2 is the
//! integer `Σ(a − b)²` times `value_scale²`, and the dot product expands into
//! the integer `Σ a·b` plus per-row code sums staged once.
//!
//! On x86-64 with AVX-512 VNNI and on aarch64 with NEON dotprod, one anchor
//! row is scored against eight candidate rows per pass, with squared L2 in its
//! dot form `Σa² + Σb² − 2Σa·b` over staged per-row code statistics. Every
//! integer is exact, so each distance is bit-identical to the portable
//! per-pair kernels. Baseline NEON shares an anchor across four rows and
//! computes squared differences directly, without staging L2 statistics.

use std::{ops::Range, sync::Arc};

use arrow_array::{
    ArrayRef, Float64Array, RecordBatch, UInt64Array,
    cast::AsArray,
    types::{Float64Type, UInt8Type, UInt64Type},
};
use arrow_schema::{DataType, Field};
use lance_core::utils::cpu::{CpuFeatures, Kernel};
use lance_core::{Error, Result};
use lance_linalg::distance::{DistanceType, dot_u8::dot_u8_u64, l2_u8::l2_u8_u64};

use super::{
    ScalarQuantizer,
    storage::{sq_distance_scale, sq_value_scale},
};
use crate::vector::SQ_CODE_COLUMN;
use crate::vector::pairwise::{
    NORM_COLUMN, PairKernel, PairScorer, column_values, l2_to_cosine, list_values, norm_field,
};
use crate::vector::quantizer::Quantization;

/// Staged `Σ code` per row, for dot and for L2 via dot products.
const CODE_SUM_COLUMN: &str = "__pairwise_sq_code_sum";
/// Staged `Σ code²` per row, for L2 via dot products.
const CODE_SQUARES_COLUMN: &str = "__pairwise_sq_code_squares";

/// Largest dimension whose code statistics, `Σ a·b` and squared L2 all fit
/// in an i32 (`dim · 255² < 2³¹`), as the batched SIMD kernels require.
const MAX_BATCHED_DIM: usize = 32768;

pub struct SQPairScorer {
    dim: usize,
    metric: DistanceType,
    lower_bound: f32,
    value_scale: f32,
    /// `value_scale²`, the factor from integer to reconstructed squared L2.
    distance_scale: f32,
    /// Staged batches, including spills, stay within the process. Staging and
    /// scoring use the same selection to agree on the columns required by L2.
    batch_features: CpuFeatures,
}

impl SQPairScorer {
    pub(crate) fn new(sq: &ScalarQuantizer, metric: DistanceType) -> Result<Self> {
        if sq.num_bits() != 8 {
            return Err(Error::not_supported(format!(
                "SQ pair scoring requires 8-bit codes, got {}",
                sq.num_bits()
            )));
        }
        if !matches!(
            metric,
            DistanceType::L2 | DistanceType::Cosine | DistanceType::Dot
        ) {
            return Err(Error::not_supported(format!(
                "SQ pair scoring with {metric} distance"
            )));
        }
        let bounds = sq.bounds();
        Ok(Self {
            dim: sq.code_dim(),
            metric,
            lower_bound: bounds.start as f32,
            value_scale: sq_value_scale(&bounds),
            distance_scale: sq_distance_scale(&bounds),
            batch_features: batch_features(sq.code_dim()),
        })
    }

    fn batched(&self) -> bool {
        !self.batch_features.is_empty()
    }

    fn needs_l2_stats(&self) -> bool {
        self.batched() && self.batch_features != CpuFeatures::NEON
    }
}

impl PairScorer for SQPairScorer {
    type Kernel<'a> = SQKernel<'a>;

    fn row_bytes(&self) -> usize {
        let is_dot = self.metric == DistanceType::Dot;
        let sums = if is_dot || self.needs_l2_stats() {
            8
        } else {
            0
        };
        let squares = if !is_dot && self.needs_l2_stats() {
            8
        } else {
            0
        };
        let norms = if self.metric == DistanceType::Cosine {
            8
        } else {
            0
        };
        self.dim + sums + squares + norms
    }

    fn stage(&self, source: &RecordBatch, rows: Range<usize>) -> Result<Vec<(Field, ArrayRef)>> {
        let (index, field) = source
            .schema()
            .column_with_name(SQ_CODE_COLUMN)
            .map(|(index, field)| (index, field.clone()))
            .ok_or_else(|| Error::internal(format!("SQ batch missing {SQ_CODE_COLUMN}")))?;
        let codes = source.column(index).slice(rows.start, rows.len());
        let values = codes
            .as_fixed_size_list_opt()
            .and_then(|codes| codes.values().as_primitive_opt::<UInt8Type>())
            .ok_or_else(|| Error::internal("SQ codes must be a fixed-size list of u8"))?
            .values();
        let is_dot = self.metric == DistanceType::Dot;
        let row_stat = |name: &str, stat: fn(u64) -> u64| -> (Field, ArrayRef) {
            let stats: Vec<u64> = values
                .chunks_exact(self.dim)
                .map(|codes| codes.iter().map(|&code| stat(u64::from(code))).sum())
                .collect();
            (
                Field::new(name, DataType::UInt64, false),
                Arc::new(UInt64Array::from(stats)),
            )
        };
        let mut columns = vec![(field, codes.clone())];
        if is_dot || self.needs_l2_stats() {
            columns.push(row_stat(CODE_SUM_COLUMN, |code| code));
        }
        if !is_dot && self.needs_l2_stats() {
            columns.push(row_stat(CODE_SQUARES_COLUMN, |code| code * code));
        }
        if self.metric == DistanceType::Cosine {
            let lower = f64::from(self.lower_bound);
            let scale = f64::from(self.value_scale);
            let squares: Vec<f64> = (0..=255u8)
                .map(|code| (lower + scale * f64::from(code)).powi(2))
                .collect();
            let norms: Float64Array = values
                .chunks_exact(self.dim)
                .map(|codes| {
                    codes
                        .iter()
                        .map(|&code| squares[usize::from(code)])
                        .sum::<f64>()
                        .sqrt()
                })
                .collect::<Vec<_>>()
                .into();
            columns.push((norm_field(), Arc::new(norms)));
        }
        Ok(columns)
    }

    fn kernel<'a>(
        &'a self,
        anchor: &'a RecordBatch,
        candidates: &'a RecordBatch,
    ) -> Result<Self::Kernel<'a>> {
        let is_dot = self.metric == DistanceType::Dot;
        let rows = |batch: &'a RecordBatch| -> Result<StagedRows<'a>> {
            let staged = StagedRows {
                codes: list_values::<UInt8Type>(batch, SQ_CODE_COLUMN)?,
                sums: if is_dot || self.needs_l2_stats() {
                    column_values::<UInt64Type>(batch, CODE_SUM_COLUMN)?
                } else {
                    &[]
                },
                squares: if !is_dot && self.needs_l2_stats() {
                    column_values::<UInt64Type>(batch, CODE_SQUARES_COLUMN)?
                } else {
                    &[]
                },
                norms: if self.metric == DistanceType::Cosine {
                    column_values::<Float64Type>(batch, NORM_COLUMN)?
                } else {
                    &[]
                },
            };
            if staged.codes.len() != batch.num_rows() * self.dim {
                return Err(Error::internal(format!(
                    "SQ pairwise batch has {} code bytes for {} rows of dim {}",
                    staged.codes.len(),
                    batch.num_rows(),
                    self.dim
                )));
            }
            Ok(staged)
        };
        Ok(SQKernel {
            scorer: self,
            anchor: rows(anchor)?,
            candidates: rows(candidates)?,
            l2: if self.batched() {
                SQ_L2.get()
            } else {
                SQ_L2.fallback()
            },
            dot: if self.batched() {
                SQ_DOT.get()
            } else {
                SQ_DOT.fallback()
            },
        })
    }
}

/// Squared L2 times `scale` of the anchor against every candidate row,
/// given the anchor's `Σ code²` and the candidates' staged `Σ code` and
/// `Σ code²`, which only dot-based L2 kernels read.
type L2Fn = unsafe fn(
    anchor: &[u8],
    anchor_squares: u64,
    codes: &[u8],
    sums: &[u64],
    squares: &[u64],
    scale: f32,
    out: &mut [f32],
);
/// Dot distances of the anchor against every candidate row.
type DotFn =
    unsafe fn(anchor: &[u8], codes: &[u8], sums: &[u64], terms: &DotTerms, out: &mut [f32]);

// The features selected by SQ_L2 determine staging and dispatch for both
// metrics. Keep both candidate lists in the same feature order.
lance_core::dispatch! {
    static SQ_L2: Dispatch<L2Fn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[x86::L2_AVX512_VNNI, L2_PORTABLE]
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            &[aarch64::L2_NEON_DOTPROD, aarch64::L2_NEON, L2_PORTABLE]
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        )))]
        {
            &[L2_PORTABLE]
        }
    };
}

lance_core::dispatch! {
    static SQ_DOT: Dispatch<DotFn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[x86::DOT_AVX512_VNNI, DOT_PORTABLE]
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            &[aarch64::DOT_NEON_DOTPROD, aarch64::DOT_NEON, DOT_PORTABLE]
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        )))]
        {
            &[DOT_PORTABLE]
        }
    };
}

fn batch_features(dim: usize) -> CpuFeatures {
    if dim > MAX_BATCHED_DIM {
        return CpuFeatures::empty();
    }
    let features = SQ_L2.selected().features();
    // Baseline NEON only amortizes the anchor load for whole 16-byte blocks.
    // Keep the pair kernels for other widths and their optimized tails.
    if features == CpuFeatures::NEON && !dim.is_multiple_of(16) {
        return CpuFeatures::empty();
    }
    features
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(L2_PORTABLE: L2Fn)]
    fn l2_portable(
        anchor: &[u8],
        _anchor_squares: u64,
        codes: &[u8],
        _sums: &[u64],
        _squares: &[u64],
        scale: f32,
        out: &mut [f32],
    ) {
        for (out, b) in out.iter_mut().zip(codes.chunks_exact(anchor.len())) {
            *out = l2_u8_u64(b, anchor) as f32 * scale;
        }
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(DOT_PORTABLE: DotFn)]
    fn dot_portable(anchor: &[u8], codes: &[u8], sums: &[u64], terms: &DotTerms, out: &mut [f32]) {
        for ((out, b), &b_sum) in out.iter_mut().zip(codes.chunks_exact(anchor.len())).zip(sums) {
            *out = terms.distance(dot_u8_u64(b, anchor), b_sum);
        }
    }
}

/// One staged batch's rows as raw slices.
#[derive(Clone, Copy)]
struct StagedRows<'a> {
    codes: &'a [u8],
    /// For dot or dot-based L2; empty otherwise.
    sums: &'a [u64],
    /// For dot-based L2; empty otherwise.
    squares: &'a [u64],
    /// Cosine only.
    norms: &'a [f64],
}

/// The float terms of the reconstructed dot product
/// `dim·lower² + lower·value_scale·(Sa + Sb) + value_scale²·Σa·b`, in the
/// expression order of search's code-to-code SQ dot distance.
#[derive(Clone, Copy)]
struct DotTerms {
    constant: f32,
    lower_scale: f32,
    distance_scale: f32,
    anchor_sum: f32,
}

impl DotTerms {
    #[inline]
    fn distance(&self, dot: u64, candidate_sum: u64) -> f32 {
        let dot = self.constant
            + self.lower_scale * (candidate_sum as f32 + self.anchor_sum)
            + self.distance_scale * dot as f32;
        1.0 - dot
    }
}

pub struct SQKernel<'a> {
    scorer: &'a SQPairScorer,
    anchor: StagedRows<'a>,
    candidates: StagedRows<'a>,
    /// Resolved kernels for the staged dimensions and host.
    l2: Kernel<L2Fn>,
    dot: Kernel<DotFn>,
}

impl PairKernel for SQKernel<'_> {
    fn distances(&self, anchor_row: usize, candidates: Range<usize>, out: &mut [f32]) {
        let scorer = self.scorer;
        let dim = scorer.dim;
        let a = &self.anchor.codes[anchor_row * dim..(anchor_row + 1) * dim];
        let codes = &self.candidates.codes[candidates.start * dim..candidates.end * dim];
        let out = &mut out[..candidates.len()];
        if scorer.metric == DistanceType::Dot {
            let sums = &self.candidates.sums[candidates];
            let lower = scorer.lower_bound;
            let terms = DotTerms {
                constant: dim as f32 * lower * lower,
                lower_scale: lower * scorer.value_scale,
                distance_scale: scorer.distance_scale,
                anchor_sum: self.anchor.sums[anchor_row] as f32,
            };
            self.dot.call(a, codes, sums, &terms, out);
            return;
        }
        // Direct squared differences need no staged statistics.
        let anchor_squares = self.anchor.squares.get(anchor_row).copied();
        self.l2.call(
            a,
            anchor_squares.unwrap_or_default(),
            codes,
            self.candidates
                .sums
                .get(candidates.clone())
                .unwrap_or_default(),
            self.candidates
                .squares
                .get(candidates.clone())
                .unwrap_or_default(),
            scorer.distance_scale,
            out,
        );
        if scorer.metric == DistanceType::Cosine {
            l2_to_cosine(
                out,
                self.anchor.norms[anchor_row],
                &self.candidates.norms[candidates],
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    //! AVX-512 VNNI kernels scoring one anchor row against 8 candidate rows
    //! per pass: each 64-byte anchor block is loaded once for all 8 rows, and
    //! the 8 accumulators are reduced together.
    //!
    //! `VPDPBUSD` multiplies unsigned by signed bytes, so the anchor is
    //! biased into the signed domain (`a ⊕ 0x80 = a − 128`) and
    //! `D = Σ b·(a − 128) = Σ a·b − 128·Sb` is corrected with the staged
    //! candidate code sum `Sb`. For `dim <= MAX_BATCHED_DIM` every lane, `D`,
    //! `Σ a·b` and the squared L2 fit in an i32; intermediate sums wrap
    //! modulo 2³², which leaves the in-range final value exact.

    use std::arch::x86_64::*;

    use super::{DotFn, DotTerms, L2Fn, MAX_BATCHED_DIM};

    const ROWS: usize = 8;

    /// Biased dots `D` of the anchor against `ROWS` consecutive candidate rows
    /// starting at `rows`, in row order.
    ///
    /// # Safety
    /// `anchor` points at `dim` bytes and `rows` at `ROWS * dim` bytes.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    #[inline]
    unsafe fn biased_dots(anchor: *const u8, rows: *const u8, dim: usize) -> __m256i {
        let flip = _mm512_set1_epi8(i8::MIN);
        let mut acc = [_mm512_setzero_si512(); ROWS];
        let full = dim / 64 * 64;
        let mut k = 0;
        while k < full {
            // SAFETY: `k + 64 <= dim` for the anchor and every row.
            unsafe {
                let a = _mm512_xor_si512(_mm512_loadu_si512(anchor.add(k).cast()), flip);
                for (r, acc) in acc.iter_mut().enumerate() {
                    let b = _mm512_loadu_si512(rows.add(r * dim + k).cast());
                    *acc = _mm512_dpbusd_epi32(*acc, b, a);
                }
            }
            k += 64;
        }
        if k < dim {
            // Masked-out candidate bytes load as zero, so they add nothing.
            let mask = u64::MAX >> (64 - (dim - k));
            // SAFETY: masked loads touch only the `dim - k` in-bounds bytes.
            unsafe {
                let a = _mm512_xor_si512(_mm512_maskz_loadu_epi8(mask, anchor.add(k).cast()), flip);
                for (r, acc) in acc.iter_mut().enumerate() {
                    let b = _mm512_maskz_loadu_epi8(mask, rows.add(r * dim + k).cast());
                    *acc = _mm512_dpbusd_epi32(*acc, b, a);
                }
            }
        }
        reduce(acc)
    }

    /// Horizontal sums of 8 accumulators as one vector, in accumulator order.
    #[target_feature(enable = "avx512f")]
    #[inline]
    fn reduce(acc: [__m512i; ROWS]) -> __m256i {
        // Per 128-bit lane: [x y x y] partial sums, then [w x y z].
        let pair = |x: __m512i, y: __m512i| {
            _mm512_add_epi32(_mm512_unpacklo_epi32(x, y), _mm512_unpackhi_epi32(x, y))
        };
        let quad = |x: __m512i, y: __m512i| {
            _mm512_add_epi32(_mm512_unpacklo_epi64(x, y), _mm512_unpackhi_epi64(x, y))
        };
        let low = quad(pair(acc[0], acc[1]), pair(acc[2], acc[3]));
        let high = quad(pair(acc[4], acc[5]), pair(acc[6], acc[7]));
        // 128-bit lanes [low0 + low1, low2 + low3, high0 + high1, high2 + high3].
        let halves = _mm512_add_epi32(
            _mm512_shuffle_i32x4::<0b10_00_10_00>(low, high),
            _mm512_shuffle_i32x4::<0b11_01_11_01>(low, high),
        );
        let sums = _mm512_add_epi32(
            _mm512_shuffle_i32x4::<0b00_00_10_00>(halves, halves),
            _mm512_shuffle_i32x4::<0b00_00_11_01>(halves, halves),
        );
        _mm512_castsi512_si256(sums)
    }

    /// The exact `Σ a·b` of the anchor and one candidate row, for fewer than
    /// `ROWS` candidates.
    ///
    /// # Safety
    /// Both pointers point at `dim` bytes.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    #[inline]
    unsafe fn dot(anchor: *const u8, row: *const u8, dim: usize, row_sum: u64) -> u64 {
        let flip = _mm512_set1_epi8(i8::MIN);
        let mut acc = _mm512_setzero_si512();
        let mut k = 0;
        while k < dim {
            let mask = u64::MAX >> (64 - (dim - k).min(64));
            // SAFETY: masked loads touch only in-bounds bytes.
            unsafe {
                let a = _mm512_xor_si512(_mm512_maskz_loadu_epi8(mask, anchor.add(k).cast()), flip);
                let b = _mm512_maskz_loadu_epi8(mask, row.add(k).cast());
                acc = _mm512_dpbusd_epi32(acc, b, a);
            }
            k += 64;
        }
        (i64::from(_mm512_reduce_add_epi32(acc)) + 128 * row_sum as i64) as u64
    }

    /// Low 32 bits of 8 staged u64 statistics.
    ///
    /// # Safety
    /// `values` points at 8 u64s.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn load_low32(values: *const u64) -> __m256i {
        // SAFETY: the caller guarantees 8 readable u64s.
        _mm512_cvtepi64_epi32(unsafe { _mm512_loadu_si512(values.cast()) })
    }

    /// First rows of the 8-row groups covering `num_rows >= ROWS` rows. A
    /// partial tail is covered by one more group ending at the last row: it
    /// rescores a few rows, whose exact values are rewritten unchanged.
    fn groups(num_rows: usize) -> impl Iterator<Item = usize> {
        let tail = (!num_rows.is_multiple_of(ROWS)).then(|| num_rows - ROWS);
        (0..num_rows / ROWS).map(|g| g * ROWS).chain(tail)
    }

    /// Checks the slice shapes every unchecked access relies on; returns `dim`.
    fn check_shapes(anchor: &[u8], codes: &[u8], sums: &[u64], out: &[f32]) -> usize {
        let dim = anchor.len();
        assert!(
            (1..=MAX_BATCHED_DIM).contains(&dim),
            "SQ batched kernel dim={dim} must be in 1..={MAX_BATCHED_DIM}"
        );
        assert_eq!(codes.len(), sums.len() * dim);
        assert_eq!(out.len(), sums.len());
        dim
    }

    lance_core::target_kernel! {
        #[target_features("avx512f", "avx512bw", "avx512vnni")]
        #[candidate(pub(super) L2_AVX512_VNNI: L2Fn)]
        /// Squared L2 times `scale` of the anchor against every candidate row.
        fn l2_distances_avx512_vnni(
            anchor: &[u8],
            anchor_squares: u64,
            codes: &[u8],
            sums: &[u64],
            squares: &[u64],
            scale: f32,
            out: &mut [f32],
        ) {
            let dim = check_shapes(anchor, codes, sums, out);
            assert_eq!(squares.len(), sums.len());
            let num_rows = sums.len();
            if num_rows < ROWS {
                for (i, out) in out.iter_mut().enumerate() {
                    // SAFETY: row `i` is in bounds.
                    let row = unsafe { codes.as_ptr().add(i * dim) };
                    // SAFETY: check_shapes guarantees dim bytes in every row and
                    // sums[i] is the matching row sum; this function enables dot's features.
                    let dot = unsafe { dot(anchor.as_ptr(), row, dim, sums[i]) };
                    *out = (anchor_squares + squares[i] - 2 * dot) as f32 * scale;
                }
                return;
            }
            let anchor_squares = _mm256_set1_epi32(anchor_squares as i32);
            let scale = _mm256_set1_ps(scale);
            for i in groups(num_rows) {
                // SAFETY: rows `i..i + ROWS` are in bounds of every slice.
                unsafe {
                    let dots = biased_dots(anchor.as_ptr(), codes.as_ptr().add(i * dim), dim);
                    let sums = load_low32(sums.as_ptr().add(i));
                    let squares = load_low32(squares.as_ptr().add(i));
                    // Σa² + Σb² − 2(D + 128·Sb), wrapping.
                    let l2 = _mm256_sub_epi32(
                        _mm256_sub_epi32(
                            _mm256_add_epi32(anchor_squares, squares),
                            _mm256_slli_epi32::<1>(dots),
                        ),
                        _mm256_slli_epi32::<8>(sums),
                    );
                    let distances = _mm256_mul_ps(_mm256_cvtepi32_ps(l2), scale);
                    _mm256_storeu_ps(out.as_mut_ptr().add(i), distances);
                }
            }
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx512f", "avx512bw", "avx512vnni")]
        #[candidate(pub(super) DOT_AVX512_VNNI: DotFn)]
        /// Dot distances of the anchor against every candidate row.
        fn dot_distances_avx512_vnni(
            anchor: &[u8],
            codes: &[u8],
            sums: &[u64],
            terms: &DotTerms,
            out: &mut [f32],
        ) {
            let dim = check_shapes(anchor, codes, sums, out);
            let num_rows = sums.len();
            if num_rows < ROWS {
                for (i, out) in out.iter_mut().enumerate() {
                    // SAFETY: row `i` is in bounds.
                    let row = unsafe { codes.as_ptr().add(i * dim) };
                    // SAFETY: check_shapes guarantees dim bytes in every row and
                    // sums[i] is the matching row sum; this function enables dot's features.
                    let dot = unsafe { dot(anchor.as_ptr(), row, dim, sums[i]) };
                    *out = terms.distance(dot, sums[i]);
                }
                return;
            }
            let one = _mm256_set1_ps(1.0);
            let constant = _mm256_set1_ps(terms.constant);
            let lower_scale = _mm256_set1_ps(terms.lower_scale);
            let distance_scale = _mm256_set1_ps(terms.distance_scale);
            let anchor_sum = _mm256_set1_ps(terms.anchor_sum);
            for i in groups(num_rows) {
                // SAFETY: rows `i..i + ROWS` are in bounds of every slice.
                unsafe {
                    let dots = biased_dots(anchor.as_ptr(), codes.as_ptr().add(i * dim), dim);
                    let sums = load_low32(sums.as_ptr().add(i));
                    let dot = _mm256_add_epi32(dots, _mm256_slli_epi32::<7>(sums));
                    // Separate multiplies and adds in `DotTerms::distance` order.
                    let sum_term = _mm256_mul_ps(
                        lower_scale,
                        _mm256_add_ps(_mm256_cvtepi32_ps(sums), anchor_sum),
                    );
                    let code_term = _mm256_mul_ps(distance_scale, _mm256_cvtepi32_ps(dot));
                    let dot = _mm256_add_ps(_mm256_add_ps(constant, sum_term), code_term);
                    _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_sub_ps(one, dot));
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod aarch64 {
    //! The NEON dotprod kernels score one anchor row against 8
    //! candidate rows per pass: each 16-byte anchor block is loaded once for
    //! all 8 rows, and the 8 accumulators are reduced together.
    //!
    //! `UDOT` (`vdotq_u32`) multiplies unsigned bytes directly into u32 lanes,
    //! so no 128-bias XOR or candidate-sum correction is needed for L2. For
    //! `dim <= MAX_BATCHED_DIM`, every lane, `Σ a·b` (max `32768 * 255² =
    //! 2,130,739,200 < i32::MAX`), `Σa² + Σb²` (max `4,261,478,400 < u32::MAX`),
    //! `2·Σa·b` (max `4,261,478,400 < u32::MAX`), and the final squared L2 all
    //! fit in `u32` without overflow on valid staged statistics.

    use std::arch::aarch64::*;

    use super::{DotFn, DotTerms, L2Fn, MAX_BATCHED_DIM, dot_u8_u64, l2_u8_u64};

    const ROWS: usize = 8;

    // Four independent accumulators share each anchor load. Products fit in
    // u16, but adjacent products must be widened before addition. At most
    // MAX_BATCHED_DIM * 255² contributes to any one result.
    #[target_feature(enable = "neon")]
    #[inline]
    fn score_four<const DOT: bool>(
        anchor: &[u8],
        codes: &[u8],
        out: &mut [f32],
        score: impl Fn(usize, u64) -> f32,
    ) {
        let dim = anchor.len();
        if out.is_empty() && codes.is_empty() {
            return;
        }
        assert!((1..=MAX_BATCHED_DIM).contains(&dim));
        assert_eq!(out.len().checked_mul(dim), Some(codes.len()));

        // Avoid a scalar coordinate tail on each of the four rows.
        let grouped = if dim.is_multiple_of(16) {
            out.len() / 4 * 4
        } else {
            0
        };
        let (full, rest) = out.split_at_mut(grouped);
        for (group, dst) in full.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let start = group * 4;
            let mut acc = [vdupq_n_u32(0); 4];
            for i in (0..dim).step_by(16) {
                // SAFETY: Grouped rows have a positive multiple of 16 bytes.
                let a = unsafe { vld1q_u8(anchor.as_ptr().add(i)) };
                for (r, sum) in acc.iter_mut().enumerate() {
                    // SAFETY: The shape check covers all four complete rows.
                    // Each load stays within its row and may be unaligned.
                    let b = unsafe { vld1q_u8(codes.as_ptr().add((start + r) * dim + i)) };
                    let (x, y) = if DOT {
                        (a, b)
                    } else {
                        let d = vabdq_u8(a, b);
                        (d, d)
                    };
                    *sum = vpadalq_u16(*sum, vmull_u8(vget_low_u8(x), vget_low_u8(y)));
                    *sum = vpadalq_u16(*sum, vmull_high_u8(x, y));
                }
            }
            for (r, value) in dst.iter_mut().enumerate() {
                *value = score(start + r, u64::from(vaddvq_u32(acc[r])));
            }
        }
        for (r, (value, row)) in rest
            .iter_mut()
            .zip(codes[grouped * dim..].chunks_exact(dim))
            .enumerate()
        {
            let total = if DOT {
                dot_u8_u64(row, anchor)
            } else {
                l2_u8_u64(row, anchor)
            };
            *value = score(grouped + r, total);
        }
    }

    lance_core::target_kernel! {
        #[target_features("neon")]
        #[candidate(pub(super) L2_NEON: L2Fn)]
        fn l2_distances_neon(
            anchor: &[u8],
            _anchor_squares: u64,
            codes: &[u8],
            _sums: &[u64],
            _squares: &[u64],
            scale: f32,
            out: &mut [f32],
        ) {
            score_four::<false>(anchor, codes, out, |_, l2| l2 as f32 * scale);
        }
    }

    lance_core::target_kernel! {
        #[target_features("neon")]
        #[candidate(pub(super) DOT_NEON: DotFn)]
        fn dot_distances_neon(
            anchor: &[u8],
            codes: &[u8],
            sums: &[u64],
            terms: &DotTerms,
            out: &mut [f32],
        ) {
            assert_eq!(sums.len(), out.len());
            score_four::<true>(anchor, codes, out, |i, dot| terms.distance(dot, sums[i]));
        }
    }

    /// Unsigned dots `Σ a·b` of the anchor against `ROWS` consecutive candidate
    /// rows starting at `rows`, returned in row order as `[0..4, 4..8]`.
    ///
    /// # Safety
    /// The CPU supports `dotprod`, `anchor` points at `dim` bytes, `rows`
    /// points at `ROWS * dim` bytes, and `dim <= MAX_BATCHED_DIM`.
    #[target_feature(enable = "dotprod")]
    #[inline]
    unsafe fn dots_8(anchor: *const u8, rows: *const u8, dim: usize) -> [uint32x4_t; 2] {
        let mut acc = [vdupq_n_u32(0); ROWS];
        let mut k = 0;
        while k + 64 <= dim {
            // SAFETY: `k + 64 <= dim` for the anchor and every row.
            unsafe {
                let a = vld1q_u8_x4(anchor.add(k));
                for (r, acc) in acc.iter_mut().enumerate() {
                    let b = vld1q_u8_x4(rows.add(r * dim + k));
                    let mut s = *acc;
                    s = vdotq_u32(s, a.0, b.0);
                    s = vdotq_u32(s, a.1, b.1);
                    s = vdotq_u32(s, a.2, b.2);
                    s = vdotq_u32(s, a.3, b.3);
                    *acc = s;
                }
            }
            k += 64;
        }
        while k + 16 <= dim {
            // SAFETY: `k + 16 <= dim` for the anchor and every row.
            unsafe {
                let a = vld1q_u8(anchor.add(k));
                for (r, acc) in acc.iter_mut().enumerate() {
                    let b = vld1q_u8(rows.add(r * dim + k));
                    *acc = vdotq_u32(*acc, a, b);
                }
            }
            k += 16;
        }
        let [mut lo, mut hi] = reduce(acc);
        if k < dim {
            let mut tail = [0u32; ROWS];
            for d in k..dim {
                // SAFETY: `d < dim` for the anchor and every row.
                let a = unsafe { u32::from(*anchor.add(d)) };
                for (r, slot) in tail.iter_mut().enumerate() {
                    // SAFETY: `d < dim` for every row.
                    let b = unsafe { u32::from(*rows.add(r * dim + d)) };
                    *slot += a * b;
                }
            }
            // SAFETY: `tail` holds 8 contiguous u32s.
            unsafe {
                lo = vaddq_u32(lo, vld1q_u32(tail.as_ptr()));
                hi = vaddq_u32(hi, vld1q_u32(tail.as_ptr().add(4)));
            }
        }
        [lo, hi]
    }

    /// Horizontal sums of 8 accumulators as two vectors, in accumulator order.
    #[target_feature(enable = "dotprod")]
    #[inline]
    fn reduce(acc: [uint32x4_t; ROWS]) -> [uint32x4_t; 2] {
        let lo = vpaddq_u32(vpaddq_u32(acc[0], acc[1]), vpaddq_u32(acc[2], acc[3]));
        let hi = vpaddq_u32(vpaddq_u32(acc[4], acc[5]), vpaddq_u32(acc[6], acc[7]));
        [lo, hi]
    }

    /// Low 32 bits of 8 staged u64 statistics, in little-endian lane order.
    ///
    /// # Safety
    /// The CPU supports `dotprod` and `values` points at 8 readable u64s.
    #[target_feature(enable = "dotprod")]
    #[inline]
    unsafe fn load_low32(values: *const u64) -> [uint32x4_t; 2] {
        // SAFETY: the caller guarantees 8 readable u64s.
        unsafe {
            let lo = vcombine_u32(
                vmovn_u64(vld1q_u64(values)),
                vmovn_u64(vld1q_u64(values.add(2))),
            );
            let hi = vcombine_u32(
                vmovn_u64(vld1q_u64(values.add(4))),
                vmovn_u64(vld1q_u64(values.add(6))),
            );
            [lo, hi]
        }
    }

    /// First rows of the 8-row groups covering `num_rows >= ROWS` rows. A
    /// partial tail is covered by one more group ending at the last row: it
    /// rescores a few rows, whose exact values are rewritten unchanged.
    fn groups(num_rows: usize) -> impl Iterator<Item = usize> {
        let tail = (!num_rows.is_multiple_of(ROWS)).then(|| num_rows - ROWS);
        (0..num_rows / ROWS).map(|g| g * ROWS).chain(tail)
    }

    /// Checks the slice shapes every unchecked access relies on; returns `dim`.
    fn check_shapes(anchor: &[u8], codes: &[u8], sums: &[u64], out: &[f32]) -> usize {
        let dim = anchor.len();
        assert!(
            (1..=MAX_BATCHED_DIM).contains(&dim),
            "SQ batched kernel dim={dim} must be in 1..={MAX_BATCHED_DIM}"
        );
        assert_eq!(sums.len().checked_mul(dim), Some(codes.len()));
        assert_eq!(out.len(), sums.len());
        dim
    }

    lance_core::target_kernel! {
        #[target_features("dotprod")]
        #[candidate(pub(super) L2_NEON_DOTPROD: L2Fn)]
        /// Squared L2 times `scale` of the anchor against every candidate row.
        fn l2_distances_neon_dotprod(
            anchor: &[u8],
            anchor_squares: u64,
            codes: &[u8],
            sums: &[u64],
            squares: &[u64],
            scale: f32,
            out: &mut [f32],
        ) {
            if out.is_empty() && sums.is_empty() && codes.is_empty() && squares.is_empty() {
                return;
            }
            let dim = check_shapes(anchor, codes, sums, out);
            assert_eq!(squares.len(), sums.len());
            let num_rows = sums.len();
            if num_rows < ROWS {
                for ((out, row), &row_squares) in
                    out.iter_mut().zip(codes.chunks_exact(dim)).zip(squares)
                {
                    let dot = dot_u8_u64(row, anchor);
                    *out = (anchor_squares + row_squares - 2 * dot) as f32 * scale;
                }
                return;
            }
            let anchor_squares = vdupq_n_u32(anchor_squares as u32);
            let scale = vdupq_n_f32(scale);
            for i in groups(num_rows) {
                // SAFETY: rows `i..i + ROWS` are in bounds of every slice, and
                // this function enables `dotprod`.
                unsafe {
                    let [dot_lo, dot_hi] =
                        dots_8(anchor.as_ptr(), codes.as_ptr().add(i * dim), dim);
                    let [sq_lo, sq_hi] = load_low32(squares.as_ptr().add(i));
                    // Σa² + Σb² − 2Σa·b fits in `u32` without overflow on valid
                    // staged statistics (`<= MAX_BATCHED_DIM * 255² = 2,130,739,200`).
                    let l2_lo = vsubq_u32(
                        vaddq_u32(anchor_squares, sq_lo),
                        vshlq_n_u32::<1>(dot_lo),
                    );
                    let l2_hi = vsubq_u32(
                        vaddq_u32(anchor_squares, sq_hi),
                        vshlq_n_u32::<1>(dot_hi),
                    );
                    let out_ptr = out.as_mut_ptr().add(i);
                    vst1q_f32(out_ptr, vmulq_f32(vcvtq_f32_u32(l2_lo), scale));
                    vst1q_f32(out_ptr.add(4), vmulq_f32(vcvtq_f32_u32(l2_hi), scale));
                }
            }
        }
    }

    lance_core::target_kernel! {
        #[target_features("dotprod")]
        #[candidate(pub(super) DOT_NEON_DOTPROD: DotFn)]
        /// Dot distances of the anchor against every candidate row.
        fn dot_distances_neon_dotprod(
            anchor: &[u8],
            codes: &[u8],
            sums: &[u64],
            terms: &DotTerms,
            out: &mut [f32],
        ) {
            if out.is_empty() && sums.is_empty() && codes.is_empty() {
                return;
            }
            let dim = check_shapes(anchor, codes, sums, out);
            let num_rows = sums.len();
            if num_rows < ROWS {
                for ((out, row), &row_sum) in out.iter_mut().zip(codes.chunks_exact(dim)).zip(sums)
                {
                    *out = terms.distance(dot_u8_u64(row, anchor), row_sum);
                }
                return;
            }
            let one = vdupq_n_f32(1.0);
            let constant = vdupq_n_f32(terms.constant);
            let lower_scale = vdupq_n_f32(terms.lower_scale);
            let distance_scale = vdupq_n_f32(terms.distance_scale);
            let anchor_sum = vdupq_n_f32(terms.anchor_sum);
            for i in groups(num_rows) {
                // SAFETY: rows `i..i + ROWS` are in bounds of every slice, and
                // this function enables `dotprod`.
                unsafe {
                    let [dot_lo, dot_hi] =
                        dots_8(anchor.as_ptr(), codes.as_ptr().add(i * dim), dim);
                    let [sum_lo, sum_hi] = load_low32(sums.as_ptr().add(i));
                    let out_ptr = out.as_mut_ptr().add(i);
                    for (offset, (dots, sums)) in [(0, (dot_lo, sum_lo)), (4, (dot_hi, sum_hi))] {
                        // Separate multiplies and adds in `DotTerms::distance` order.
                        let sum_term =
                            vmulq_f32(lower_scale, vaddq_f32(vcvtq_f32_u32(sums), anchor_sum));
                        let code_term = vmulq_f32(distance_scale, vcvtq_f32_u32(dots));
                        let dot = vaddq_f32(vaddq_f32(constant, sum_term), code_term);
                        vst1q_f32(out_ptr.add(offset), vsubq_f32(one, dot));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{FixedSizeListArray, UInt8Array};
    use arrow_schema::Schema;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::ROW_ID;
    use lance_core::utils::cpu::Candidate;
    use rstest::rstest;

    fn stage(scorer: &SQPairScorer, codes: &[u8], rows: Range<usize>) -> RecordBatch {
        let dim = scorer.dim;
        let num_rows = codes.len() / dim;
        let source = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(ROW_ID, DataType::UInt64, false),
                Field::new(
                    SQ_CODE_COLUMN,
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::UInt8, true)),
                        dim as i32,
                    ),
                    false,
                ),
            ])),
            vec![
                Arc::new(UInt64Array::from_iter_values(0..num_rows as u64)),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        UInt8Array::from(codes.to_vec()),
                        dim as i32,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        RecordBatch::try_from_iter(
            scorer
                .stage(&source, rows)
                .unwrap()
                .into_iter()
                .map(|(field, column)| (field.name().clone(), column)),
        )
        .unwrap()
    }

    /// Distances from the dispatched kernels. Every host-supported candidate
    /// must agree bit for bit with the portable one.
    fn distances(kernel: &SQKernel, anchor: usize, candidates: Range<usize>) -> Vec<f32> {
        let run = |kernel: &SQKernel| {
            let mut out = vec![f32::NAN; candidates.len()];
            kernel.distances(anchor, candidates.clone(), &mut out);
            out.iter().map(|d| d.to_bits()).collect::<Vec<_>>()
        };
        let expected = run(&SQKernel {
            l2: SQ_L2.fallback(),
            dot: SQ_DOT.fallback(),
            ..*kernel
        });
        // Only exercise batch candidates when the scorer selected batching.
        if kernel.scorer.batched() {
            for (l2, dot) in SQ_L2.candidates().iter().zip(SQ_DOT.candidates()) {
                let (Some(l2_kernel), Some(dot_kernel)) = (l2.kernel(), dot.kernel()) else {
                    continue;
                };
                let actual = run(&SQKernel {
                    l2: l2_kernel,
                    dot: dot_kernel,
                    ..*kernel
                });
                assert_eq!(actual, expected, "{} / {}", l2.name(), dot.name());
            }
        }
        let out = run(kernel);
        assert_eq!(out, expected, "dispatched");
        out.into_iter().map(f32::from_bits).collect()
    }

    // Dimensions cover a tail-only row, whole 64-byte blocks, and blocks plus
    // a tail; 20 rows cover full 8-row groups plus a partial one.
    #[rstest]
    fn test_sq_distances(
        #[values(DistanceType::L2, DistanceType::Cosine, DistanceType::Dot)] metric: DistanceType,
        #[values(19, 64, 131)] dim: usize,
    ) {
        let rows = 20;
        let sq = ScalarQuantizer::with_bounds(8, dim, -1.0..1.5);
        let scorer = SQPairScorer::new(&sq, metric).unwrap();
        let mut codes: Vec<u8> = (0..rows * dim)
            .map(|i| ((i * 37 + 11) % 256) as u8)
            .collect();
        // Row 1 repeats row 0.
        codes.copy_within(0..dim, dim);
        let staged = stage(&scorer, &codes, 0..rows);
        // Codes plus one 8-byte statistic or norm per extra column.
        assert_eq!(scorer.row_bytes(), dim + 8 * (staged.num_columns() - 1));
        // Stage a slice so offsets into the source are exercised.
        let tail = stage(&scorer, &codes, 4..rows);
        let reconstruct = |r: usize| -> Vec<f64> {
            codes[r * dim..(r + 1) * dim]
                .iter()
                .map(|&c| {
                    f64::from(scorer.lower_bound) + f64::from(scorer.value_scale) * f64::from(c)
                })
                .collect()
        };
        let kernel = scorer.kernel(&staged, &staged).unwrap();
        let tail_kernel = scorer.kernel(&staged, &tail).unwrap();
        for a in 0..rows {
            let out = distances(&kernel, a, 0..rows);
            // Other candidate ranges shift the 8-row groups or fall below one
            // group; values must not change.
            assert_eq!(distances(&tail_kernel, a, 0..rows - 4), out[4..]);
            assert_eq!(distances(&kernel, a, 3..rows), out[3..]);
            assert_eq!(distances(&kernel, a, 13..rows), out[13..]);
            for (b, &distance) in out.iter().enumerate() {
                let (x, y) = (reconstruct(a), reconstruct(b));
                let dot: f64 = x.iter().zip(&y).map(|(x, y)| x * y).sum();
                let norm = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
                let expected = match metric {
                    DistanceType::L2 => x.iter().zip(&y).map(|(x, y)| (x - y).powi(2)).sum(),
                    DistanceType::Dot => 1.0 - dot,
                    _ => 1.0 - dot / (norm(&x) * norm(&y)),
                };
                // f32 roundoff scales with the per-dimension terms.
                let tolerance = 1e-5 * expected.abs().max(dim as f64 * 0.25);
                assert!(
                    (f64::from(distance) - expected).abs() <= tolerance,
                    "{metric} dim={dim} a={a} b={b} actual={distance} expected={expected}"
                );
            }
            if metric != DistanceType::Dot {
                assert_eq!(out[a], 0.0);
            }
        }
        if metric != DistanceType::Dot {
            assert_eq!(distances(&kernel, 0, 1..2), [0.0]);
        }
    }

    /// Extreme codes at the largest batched dimension reach the i32 limits of
    /// the batched kernels, which must still match the u64 portable kernels.
    #[rstest]
    fn test_sq_batched_limits(
        #[values(DistanceType::L2, DistanceType::Cosine, DistanceType::Dot)] metric: DistanceType,
    ) {
        let dim = MAX_BATCHED_DIM;
        let rows = 11;
        let sq = ScalarQuantizer::with_bounds(8, dim, 0.0..1.0);
        let scorer = SQPairScorer::new(&sq, metric).unwrap();
        // Hosts with the batched kernels' features must use them.
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vnni")
        {
            assert!(scorer.batched());
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            assert!(scorer.batched());
        }
        let codes: Vec<u8> = (0..rows)
            .flat_map(|r| {
                (0..dim).map(move |i| match r % 4 {
                    0 => 0,
                    1 => 255,
                    2 => (i * 131 + r) as u8,
                    _ => 255 - (i % 2) as u8,
                })
            })
            .collect();
        let staged = stage(&scorer, &codes, 0..rows);
        let kernel = scorer.kernel(&staged, &staged).unwrap();
        for a in 0..rows {
            let out = distances(&kernel, a, 0..rows);
            if metric == DistanceType::L2 {
                // All-zero vs all-255 codes: the largest squared L2.
                let expected = (dim as u64 * 255 * 255) as f32 * scorer.distance_scale;
                match a % 4 {
                    0 => assert_eq!(out[1], expected),
                    1 => assert_eq!(out[0], expected),
                    _ => {}
                }
            }
        }
        assert!(batch_features(MAX_BATCHED_DIM + 1).is_empty());
    }

    /// Past `MAX_BATCHED_DIM` the scorer stages no batched statistics and
    /// scores with the portable kernels, in u64 where i32 would overflow.
    #[rstest]
    fn test_sq_unbatched_dim(
        #[values(DistanceType::L2, DistanceType::Cosine, DistanceType::Dot)] metric: DistanceType,
    ) {
        let dim = MAX_BATCHED_DIM + 1;
        let rows = 3;
        let sq = ScalarQuantizer::with_bounds(8, dim, -1.0..1.5);
        let scorer = SQPairScorer::new(&sq, metric).unwrap();
        assert!(!scorer.batched());
        let codes: Vec<u8> = (0..rows)
            .flat_map(|r| (0..dim).map(move |i| [0, 255, (i * 131 + 7) as u8][r]))
            .collect();
        let staged = stage(&scorer, &codes, 0..rows);
        let expected_columns = match metric {
            DistanceType::L2 => vec![SQ_CODE_COLUMN],
            DistanceType::Dot => vec![SQ_CODE_COLUMN, CODE_SUM_COLUMN],
            _ => vec![SQ_CODE_COLUMN, NORM_COLUMN],
        };
        let schema = staged.schema();
        let columns: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(columns, expected_columns);
        let kernel = scorer.kernel(&staged, &staged).unwrap();
        for a in 0..rows {
            let out = distances(&kernel, a, 0..rows);
            if metric != DistanceType::Dot {
                assert_eq!(out[a], 0.0, "{metric} a={a}");
            }
        }
        if metric == DistanceType::L2 {
            let expected = (dim as u64 * 255 * 255) as f32 * scorer.distance_scale;
            assert_eq!(distances(&kernel, 0, 1..2), [expected]);
        }
    }

    /// One feature selection controls staging and both dispatches.
    #[test]
    fn test_sq_dispatches_list_the_same_features() {
        fn features<F: Copy>(candidates: &[Candidate<F>]) -> Vec<CpuFeatures> {
            candidates.iter().map(|c| c.features()).collect()
        }
        assert_eq!(features(SQ_L2.candidates()), features(SQ_DOT.candidates()));
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[rstest]
    fn test_sq_aarch64_neon_parity(#[values(false, true)] dotprod: bool) {
        let (l2, dot) = if dotprod {
            (aarch64::L2_NEON_DOTPROD, aarch64::DOT_NEON_DOTPROD)
        } else {
            (aarch64::L2_NEON, aarch64::DOT_NEON)
        };
        let Some(l2_neon) = l2.kernel() else {
            return;
        };
        let dot_neon = dot.kernel().unwrap();
        let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
        if dotprod == has_dotprod {
            assert_eq!(SQ_L2.selected().name(), l2.name());
            assert_eq!(SQ_DOT.selected().name(), dot.name());
        }
        let l2_portable = SQ_L2.fallback();
        let dot_portable = SQ_DOT.fallback();

        let dims = [1, 7, 15, 16, 17, 24, 31, 32, 33, 63, 64, 65, 127, 128, 1536];
        let row_counts = [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33];
        let max_rows = *row_counts.iter().max().unwrap();

        for &dim in &dims {
            // Mix extreme, non-exact f32 rounding (all-255 with one 254 ->
            // dot=99,878,145 at dim=1536 rounds to 99,878,144), and varied rows.
            let codes: Vec<u8> = (0..max_rows)
                .flat_map(|r| {
                    (0..dim).map(move |i| match r % 5 {
                        0 => 0,
                        1 => 255,
                        2 => {
                            if i == 0 {
                                254
                            } else {
                                255
                            }
                        }
                        3 => {
                            if i % 2 == 0 {
                                255
                            } else {
                                0
                            }
                        }
                        _ => ((i * 131 + r * 37 + 11) % 256) as u8,
                    })
                })
                .collect();
            let sq = ScalarQuantizer::with_bounds(8, dim, -1.0..1.5);
            for metric in [DistanceType::L2, DistanceType::Cosine, DistanceType::Dot] {
                let scorer = SQPairScorer::new(&sq, metric).unwrap();
                assert_eq!(scorer.batched(), has_dotprod || dim.is_multiple_of(16));
                let staged = stage(&scorer, &codes, 0..max_rows);
                if !has_dotprod {
                    let extra = if metric == DistanceType::L2 { 0 } else { 8 };
                    assert_eq!(scorer.row_bytes(), dim + extra);
                    assert_eq!(staged.num_columns(), 1 + extra / 8);
                }
                let neon_kernel = SQKernel {
                    l2: l2_neon,
                    dot: dot_neon,
                    ..scorer.kernel(&staged, &staged).unwrap()
                };
                let portable_kernel = SQKernel {
                    l2: l2_portable,
                    dot: dot_portable,
                    ..scorer.kernel(&staged, &staged).unwrap()
                };
                for anchor in [0, 1, 2, 4] {
                    for &num_rows in &row_counts {
                        let mut actual = vec![f32::NAN; num_rows];
                        let mut expected = vec![f32::NAN; num_rows];
                        neon_kernel.distances(anchor, 0..num_rows, &mut actual);
                        portable_kernel.distances(anchor, 0..num_rows, &mut expected);
                        assert_eq!(
                            actual.iter().map(|d| d.to_bits()).collect::<Vec<_>>(),
                            expected.iter().map(|d| d.to_bits()).collect::<Vec<_>>(),
                            "{metric} dim={dim} anchor={anchor} num_rows={num_rows}"
                        );
                    }
                }
            }
        }

        // Empty batch (including dim == 0) is a safe no-op; dim > MAX_BATCHED_DIM panics.
        let mut empty = [];
        let terms = DotTerms {
            constant: 0.0,
            lower_scale: 1.0,
            distance_scale: 1.0,
            anchor_sum: 0.0,
        };
        l2_neon.call(&[], 0, &[], &[], &[], 1.0, &mut empty);
        dot_neon.call(&[], &[], &[], &terms, &mut empty);
        let over_dim = MAX_BATCHED_DIM + 1;
        let anchor = vec![255u8; over_dim];
        let row = vec![255u8; over_dim];
        let sum = [over_dim as u64 * 255];
        let sqs = [over_dim as u64 * 255 * 255];
        let mut out = [0.0f32; 1];
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                l2_neon.call(&anchor, sqs[0], &row, &sum, &sqs, 1.0, &mut out);
            }))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                dot_neon.call(&anchor, &row, &sum, &terms, &mut out);
            }))
            .is_err()
        );
    }
}
