// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Canonical deterministic Float32 compute profile (`CanonicalF32x8NoFma`) for
//! cross-ISA reproducible vector search pagination (`CursorState::VectorFrontier`).
//!
//! Uses fixed 8-lane `[f32; 8]` non-FMA IEEE-754 `mul + add` with a fixed binary-tree
//! reduction so distance scores and matrix rotations produce bit-for-bit identical
//! `f32` outputs across x86-SSE/AVX2/AVX-512 and ARM64-NEON hosts.

use arrow_array::{Array, FixedSizeListArray, Float16Array, Float32Array, Float64Array};
use arrow_schema::DataType;
use lance_core::{Error, Result};
use lance_linalg::distance::MetricType;

/// Map an IEEE-754 `f32` (with `-0.0` normalized to `+0.0`) onto a monotonically
/// ascending `u32` total-order key.
#[inline]
pub fn f32_to_total_order_u32(value: f32) -> u32 {
    let normalized = if value == 0.0 { 0.0 } else { value };
    let bits = normalized.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// Inverse of [`f32_to_total_order_u32`].
#[inline]
pub fn total_order_u32_to_f32(key: u32) -> f32 {
    let bits = if (key & 0x8000_0000) != 0 {
        key ^ 0x8000_0000
    } else {
        !key
    };
    f32::from_bits(bits)
}

#[inline(never)]
fn reduce8(acc: [f32; 8]) -> f32 {
    let s01 = acc[0] + acc[1];
    let s23 = acc[2] + acc[3];
    let s45 = acc[4] + acc[5];
    let s67 = acc[6] + acc[7];
    let s03 = s01 + s23;
    let s47 = s45 + s67;
    s03 + s47
}

/// Canonical squared L2 distance (`CanonicalF32x8NoFma`): 8-lane non-FMA `mul + add`
/// with fixed binary-tree reduction.
#[inline(never)]
pub fn canonical_l2_f32_x8_no_fma(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0_f32; 8];
    let mut i = 0usize;
    let len = a.len();
    while i + 8 <= len {
        for lane in 0..8 {
            let d = a[i + lane] - b[i + lane];
            let sq = d * d;
            acc[lane] += sq;
        }
        i += 8;
    }
    let mut lane = 0usize;
    while i < len {
        let d = a[i] - b[i];
        let sq = d * d;
        acc[lane] += sq;
        i += 1;
        lane += 1;
    }
    reduce8(acc)
}

/// Canonical inner product (`CanonicalF32x8NoFma`): 8-lane non-FMA `mul + add`
/// with fixed binary-tree reduction.
#[inline(never)]
pub fn canonical_dot_f32_x8_no_fma(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0_f32; 8];
    let mut i = 0usize;
    let len = a.len();
    while i + 8 <= len {
        for lane in 0..8 {
            let prod = a[i + lane] * b[i + lane];
            acc[lane] += prod;
        }
        i += 8;
    }
    let mut lane = 0usize;
    while i < len {
        let prod = a[i] * b[i];
        acc[lane] += prod;
        i += 1;
        lane += 1;
    }
    reduce8(acc)
}

/// Canonical squared L2 norm (`CanonicalF32x8NoFma`).
#[inline(never)]
pub fn canonical_norm_sq_f32_x8_no_fma(a: &[f32]) -> f32 {
    let mut acc = [0.0_f32; 8];
    let mut i = 0usize;
    let len = a.len();
    while i + 8 <= len {
        for lane in 0..8 {
            let v = a[i + lane];
            let sq = v * v;
            acc[lane] += sq;
        }
        i += 8;
    }
    let mut lane = 0usize;
    while i < len {
        let v = a[i];
        let sq = v * v;
        acc[lane] += sq;
        i += 1;
        lane += 1;
    }
    reduce8(acc)
}

/// Canonical distance for `L2`, `Cosine`, or `Dot` under `CanonicalF32x8NoFma`.
/// The cosine distance to a zero vector is `NaN`.
pub fn canonical_distance_f32_x8_no_fma(metric: MetricType, a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(Error::invalid_input(format!(
            "vector dimension mismatch: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    match metric {
        MetricType::L2 => Ok(canonical_l2_f32_x8_no_fma(a, b)),
        MetricType::Dot => Ok(1.0_f32 - canonical_dot_f32_x8_no_fma(a, b)),
        MetricType::Cosine => {
            let na = canonical_norm_sq_f32_x8_no_fma(a).sqrt();
            let nb = canonical_norm_sq_f32_x8_no_fma(b).sqrt();
            let denom = na * nb;
            if denom == 0.0_f32 {
                // The norm of a tiny vector can round to zero too.
                let is_zero = |v: &[f32]| v.iter().all(|x| *x == 0.0);
                Ok(if is_zero(a) || is_zero(b) {
                    f32::NAN
                } else {
                    1.0
                })
            } else {
                Ok((1.0_f32 - (canonical_dot_f32_x8_no_fma(a, b) / denom)).clamp(0.0_f32, 2.0_f32))
            }
        }
        other => Err(Error::not_supported(format!(
            "canonical vector pagination does not support metric {other:?}"
        ))),
    }
}

#[inline(never)]
fn reduce8_f64(acc: [f64; 8]) -> f64 {
    let s01 = acc[0] + acc[1];
    let s23 = acc[2] + acc[3];
    let s45 = acc[4] + acc[5];
    let s67 = acc[6] + acc[7];
    let s03 = s01 + s23;
    let s47 = s45 + s67;
    s03 + s47
}

/// Canonical squared L2 distance in `f64` (8-lane non-FMA `mul + add` with fixed
/// binary-tree reduction, preserving full `Float64` precision before the final `f32` score).
#[inline(never)]
pub fn canonical_l2_f64_x8_no_fma(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0_f64; 8];
    let mut i = 0usize;
    let len = a.len();
    while i + 8 <= len {
        for lane in 0..8 {
            let d = a[i + lane] - b[i + lane];
            let sq = d * d;
            acc[lane] += sq;
        }
        i += 8;
    }
    let mut lane = 0usize;
    while i < len {
        let d = a[i] - b[i];
        let sq = d * d;
        acc[lane] += sq;
        i += 1;
        lane += 1;
    }
    reduce8_f64(acc)
}

/// Canonical inner product in `f64` (8-lane non-FMA `mul + add` with fixed binary-tree reduction).
#[inline(never)]
pub fn canonical_dot_f64_x8_no_fma(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0_f64; 8];
    let mut i = 0usize;
    let len = a.len();
    while i + 8 <= len {
        for lane in 0..8 {
            let prod = a[i + lane] * b[i + lane];
            acc[lane] += prod;
        }
        i += 8;
    }
    let mut lane = 0usize;
    while i < len {
        let prod = a[i] * b[i];
        acc[lane] += prod;
        i += 1;
        lane += 1;
    }
    reduce8_f64(acc)
}

/// Canonical squared L2 norm in `f64` (8-lane non-FMA `mul + add` with fixed binary-tree reduction).
#[inline(never)]
pub fn canonical_norm_sq_f64_x8_no_fma(a: &[f64]) -> f64 {
    let mut acc = [0.0_f64; 8];
    let mut i = 0usize;
    let len = a.len();
    while i + 8 <= len {
        for lane in 0..8 {
            let v = a[i + lane];
            let sq = v * v;
            acc[lane] += sq;
        }
        i += 8;
    }
    let mut lane = 0usize;
    while i < len {
        let v = a[i];
        let sq = v * v;
        acc[lane] += sq;
        i += 1;
        lane += 1;
    }
    reduce8_f64(acc)
}

/// Canonical distance for `L2`, `Cosine`, or `Dot` in `f64`, casting only the final
/// scalar distance to `f32` so `Float64` subtraction/accumulation retains full precision.
/// The cosine distance to a zero vector is `NaN`.
pub fn canonical_distance_f64_x8_no_fma(metric: MetricType, a: &[f64], b: &[f64]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(Error::invalid_input(format!(
            "vector dimension mismatch: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    match metric {
        MetricType::L2 => Ok(canonical_l2_f64_x8_no_fma(a, b) as f32),
        MetricType::Dot => Ok((1.0_f64 - canonical_dot_f64_x8_no_fma(a, b)) as f32),
        MetricType::Cosine => {
            let na = canonical_norm_sq_f64_x8_no_fma(a).sqrt();
            let nb = canonical_norm_sq_f64_x8_no_fma(b).sqrt();
            let denom = na * nb;
            if denom == 0.0_f64 {
                // The norm of a tiny vector can round to zero too.
                let is_zero = |v: &[f64]| v.iter().all(|x| *x == 0.0);
                Ok(if is_zero(a) || is_zero(b) {
                    f32::NAN
                } else {
                    1.0
                })
            } else {
                Ok(
                    (1.0_f64 - (canonical_dot_f64_x8_no_fma(a, b) / denom)).clamp(0.0_f64, 2.0_f64)
                        as f32,
                )
            }
        }
        other => Err(Error::not_supported(format!(
            "canonical vector pagination does not support metric {other:?}"
        ))),
    }
}

/// Convert a float Arrow array (`Float16`, `Float32`, `Float64`) into `Vec<f64>`.
pub fn array_to_f64_vec(array: &dyn Array) -> Result<Vec<f64>> {
    match array.data_type() {
        DataType::Float64 => {
            let arr = array
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| Error::internal("expected Float64Array".to_owned()))?;
            Ok(arr.values().to_vec())
        }
        DataType::Float32 => {
            let arr = array
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| Error::internal("expected Float32Array".to_owned()))?;
            Ok(arr.values().iter().map(|&v| v as f64).collect())
        }
        DataType::Float16 => {
            let arr = array
                .as_any()
                .downcast_ref::<Float16Array>()
                .ok_or_else(|| Error::internal("expected Float16Array".to_owned()))?;
            Ok(arr.values().iter().map(|v| v.to_f32() as f64).collect())
        }
        other => Err(Error::not_supported(format!(
            "canonical vector pagination requires Float16/Float32/Float64 vectors, got {other:?}"
        ))),
    }
}

/// Score a single `Float64` row of `fsl` against `query_f64` using canonical non-FMA `f64`
/// accumulation, casting only the final scalar distance to `f32`.
/// Returns `Ok(None)` when the row is null or yields a non-finite distance.
pub fn canonical_score_fsl_row_f64(
    metric: MetricType,
    query_f64: &[f64],
    fsl: &FixedSizeListArray,
    row: usize,
) -> Result<Option<f32>> {
    if fsl.is_null(row) {
        return Ok(None);
    }
    let dim = fsl.value_length() as usize;
    let arr = fsl
        .values()
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| Error::internal("expected Float64Array values".to_owned()))?;
    let start = (fsl.offset() + row) * dim;
    let dist = if arr.null_count() == 0 {
        canonical_distance_f64_x8_no_fma(metric, query_f64, &arr.values()[start..start + dim])?
    } else {
        let row_values: Vec<f64> = (start..start + dim)
            .map(|i| if arr.is_valid(i) { arr.value(i) } else { 0.0 })
            .collect();
        canonical_distance_f64_x8_no_fma(metric, query_f64, &row_values)?
    };
    if dist.is_finite() {
        Ok(Some(dist))
    } else {
        Ok(None)
    }
}

/// Convert a float Arrow array (`Float16`, `Float32`, `Float64`) into `Vec<f32>`.
pub fn array_to_f32_vec(array: &dyn Array) -> Result<Vec<f32>> {
    match array.data_type() {
        DataType::Float32 => {
            let arr = array
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| Error::internal("expected Float32Array".to_owned()))?;
            Ok(arr.values().to_vec())
        }
        DataType::Float16 => {
            let arr = array
                .as_any()
                .downcast_ref::<Float16Array>()
                .ok_or_else(|| Error::internal("expected Float16Array".to_owned()))?;
            Ok(arr.values().iter().map(|v| v.to_f32()).collect())
        }
        DataType::Float64 => {
            let arr = array
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| Error::internal("expected Float64Array".to_owned()))?;
            Ok(arr.values().iter().map(|&v| v as f32).collect())
        }
        other => Err(Error::not_supported(format!(
            "canonical vector pagination requires Float16/Float32/Float64 vectors, got {other:?}"
        ))),
    }
}

/// Copy one row of a float `FixedSizeListArray` into `buf` as `f32`.
pub fn fsl_row_to_f32_buf(fsl: &FixedSizeListArray, row: usize, buf: &mut Vec<f32>) -> Result<()> {
    let dim = fsl.value_length() as usize;
    let start = (fsl.offset() + row) * dim;
    let end = start + dim;
    buf.clear();
    match fsl.value_type() {
        DataType::Float32 => {
            let arr = fsl
                .values()
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| Error::internal("expected Float32Array values".to_owned()))?;
            if arr.null_count() == 0 {
                buf.extend_from_slice(&arr.values()[start..end]);
            } else {
                buf.extend((start..end).map(|i| if arr.is_valid(i) { arr.value(i) } else { 0.0 }));
            }
            Ok(())
        }
        DataType::Float16 => {
            let arr = fsl
                .values()
                .as_any()
                .downcast_ref::<Float16Array>()
                .ok_or_else(|| Error::internal("expected Float16Array values".to_owned()))?;
            if arr.null_count() == 0 {
                buf.extend(arr.values()[start..end].iter().map(|v| v.to_f32()));
            } else {
                buf.extend((start..end).map(|i| {
                    if arr.is_valid(i) {
                        arr.value(i).to_f32()
                    } else {
                        0.0
                    }
                }));
            }
            Ok(())
        }
        DataType::Float64 => {
            let arr = fsl
                .values()
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| Error::internal("expected Float64Array values".to_owned()))?;
            if arr.null_count() == 0 {
                buf.extend(arr.values()[start..end].iter().map(|&v| v as f32));
            } else {
                buf.extend((start..end).map(|i| {
                    if arr.is_valid(i) {
                        arr.value(i) as f32
                    } else {
                        0.0
                    }
                }));
            }
            Ok(())
        }
        other => Err(Error::not_supported(format!(
            "canonical vector pagination requires Float16/Float32/Float64 vectors, got {other:?}"
        ))),
    }
}

/// Score a single row of `fsl` against `query` under `CanonicalF32x8NoFma`.
/// Returns `Ok(None)` when the row is null or yields a non-finite distance.
pub fn canonical_score_fsl_row(
    metric: MetricType,
    query: &[f32],
    fsl: &FixedSizeListArray,
    row: usize,
    scratch: &mut Vec<f32>,
) -> Result<Option<f32>> {
    if fsl.is_null(row) {
        return Ok(None);
    }
    let dim = fsl.value_length() as usize;
    let dist = if fsl.value_type() == DataType::Float32 && fsl.values().null_count() == 0 {
        let arr = fsl
            .values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| Error::internal("expected Float32Array values".to_owned()))?;
        let start = (fsl.offset() + row) * dim;
        canonical_distance_f32_x8_no_fma(metric, query, &arr.values()[start..start + dim])?
    } else {
        fsl_row_to_f32_buf(fsl, row, scratch)?;
        canonical_distance_f32_x8_no_fma(metric, query, scratch)?
    };
    if dist.is_finite() {
        Ok(Some(dist))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn total_order_key_monotonic_and_signed_zero_normalized() {
        assert_eq!(f32_to_total_order_u32(-0.0), f32_to_total_order_u32(0.0));
        let samples = [
            f32::NEG_INFINITY,
            -1e10_f32,
            -1.0,
            -1e-10,
            0.0,
            1e-10,
            1.0,
            1e10,
            f32::INFINITY,
        ];
        for win in samples.windows(2) {
            assert!(f32_to_total_order_u32(win[0]) < f32_to_total_order_u32(win[1]));
            assert_eq!(
                total_order_u32_to_f32(f32_to_total_order_u32(win[0])),
                win[0]
            );
        }
    }

    #[test]
    fn canonical_l2_dot_cosine_values() {
        let a = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let b = vec![9.0_f32, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        assert_eq!(canonical_l2_f32_x8_no_fma(&a, &b), 240.0);
        assert_eq!(canonical_dot_f32_x8_no_fma(&a, &b), 165.0);
        assert_eq!(
            canonical_distance_f32_x8_no_fma(MetricType::Dot, &a, &b).unwrap(),
            -164.0
        );
        assert!(
            canonical_distance_f32_x8_no_fma(MetricType::Cosine, &a, &a)
                .unwrap()
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn canonical_l2_and_pq_table_use_exact_non_fma_rounding() {
        // Differences `[0.1f32, 0.06f32]` diverge between fused FMA (`0.01360000111`)
        // and separately rounded IEEE-754 `mul + add` (`0.01360000018`).
        let q = [0.1_f32, 0.06_f32];
        let z = [0.0_f32, 0.0_f32];
        let expected_no_fma = (0.1_f32 * 0.1_f32) + (0.06_f32 * 0.06_f32);
        let fused = 0.1_f32.mul_add(0.1_f32, 0.06_f32 * 0.06_f32);
        assert_ne!(expected_no_fma.to_bits(), fused.to_bits());

        let got = canonical_l2_f32_x8_no_fma(&q, &z);
        assert_eq!(got.to_bits(), expected_no_fma.to_bits());

        // PQ canonical L2 distance table must preserve the exact same non-FMA bits.
        let mut codebook = vec![0.0_f32; 16 * 2];
        codebook[2] = 0.0_f32;
        codebook[3] = 0.0_f32;
        let table =
            crate::vector::pq::distance::build_distance_table_l2_canonical(&codebook, 4, 1, &q);
        assert_eq!(table[0].to_bits(), expected_no_fma.to_bits());
    }

    #[test]
    fn canonical_f64_preserves_large_offset_precision() {
        let q = [100_000_000.0_f64];
        let r = [100_000_001.0_f64];
        // Casting to f32 before subtraction collapses both values to the same f32 (distance 0.0),
        // whereas f64 canonical scoring preserves the exact squared distance of 1.0.
        assert_eq!(
            canonical_l2_f32_x8_no_fma(&[q[0] as f32], &[r[0] as f32]),
            0.0
        );
        assert_eq!(
            canonical_distance_f64_x8_no_fma(MetricType::L2, &q, &r).unwrap(),
            1.0_f32
        );

        // Self-match Cosine on [1.0_f32, 1.0_f32] where sqrt(2)^2 rounds below 2 in f32 must
        // clamp to 0.0 rather than producing -1.1920929e-7 (which fails distance_range(0.0, ..)).
        let c32 = [1.0_f32, 1.0_f32];
        let raw_unclamped_f32 = 1.0_f32 - (2.0_f32 / (2.0_f32.sqrt() * 2.0_f32.sqrt()));
        assert!(raw_unclamped_f32 < 0.0_f32);
        assert_eq!(
            canonical_distance_f32_x8_no_fma(MetricType::Cosine, &c32, &c32).unwrap(),
            0.0_f32
        );

        // Self-match Cosine on [1.0, 5.0] where sqrt(26)^2 rounds below 26 must clamp to 0.0
        // rather than producing a negative distance (-2.22e-16) that fails distance_range(0.0, ..).
        let c = [1.0_f64, 5.0_f64];
        let raw_unclamped = 1.0_f64 - (26.0_f64 / (26.0_f64.sqrt() * 26.0_f64.sqrt()));
        assert!(raw_unclamped < 0.0_f64);
        assert_eq!(
            canonical_distance_f64_x8_no_fma(MetricType::Cosine, &c, &c).unwrap(),
            0.0_f32
        );
    }

    #[test]
    fn canonical_cosine_has_no_score_for_a_zero_row() {
        use lance_arrow::FixedSizeListArrayExt;

        // A zero row, and a row whose norm rounds to zero.
        let f32_rows = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0_f32, -0.0, 1e-30, 0.0]),
            2,
        )
        .unwrap();
        let f64_rows = FixedSizeListArray::try_new_from_values(
            Float64Array::from(vec![0.0_f64, -0.0, 1e-200, 0.0]),
            2,
        )
        .unwrap();
        for (row, cosine) in [(0, None), (1, Some(1.0))] {
            for (metric, expected) in [(MetricType::Cosine, cosine), (MetricType::Dot, Some(1.0))] {
                let got =
                    canonical_score_fsl_row(metric, &[3.0, 4.0], &f32_rows, row, &mut Vec::new());
                assert_eq!(got.unwrap(), expected, "f32 {metric:?} row {row}");
                let got = canonical_score_fsl_row_f64(metric, &[3.0, 4.0], &f64_rows, row);
                assert_eq!(got.unwrap(), expected, "f64 {metric:?} row {row}");
            }
        }
    }

    #[test]
    fn canonical_score_fsl_row_treats_child_nulls_as_zero() {
        use arrow::buffer::NullBuffer;
        use half::f16;
        use lance_arrow::FixedSizeListArrayExt;

        let unsliced_nulls = Some(NullBuffer::from(vec![true, true, true, false]));
        let f16_unsliced = FixedSizeListArray::try_new_from_values(
            Float16Array::new(
                vec![
                    f16::from_f32(0.0),
                    f16::from_f32(1.0),
                    f16::from_f32(1.0),
                    f16::from_f32(2.0),
                ]
                .into(),
                unsliced_nulls.clone(),
            ),
            2,
        )
        .unwrap();
        let f32_unsliced = FixedSizeListArray::try_new_from_values(
            Float32Array::new(vec![0.0_f32, 1.0, 1.0, 2.0].into(), unsliced_nulls.clone()),
            2,
        )
        .unwrap();
        let f64_unsliced = FixedSizeListArray::try_new_from_values(
            Float64Array::new(vec![0.0_f64, 1.0, 1.0, 2.0].into(), unsliced_nulls),
            2,
        )
        .unwrap();

        let mut scratch = Vec::new();
        for (label, fsl) in [("f16", &f16_unsliced), ("f32", &f32_unsliced)] {
            for (metric, expected) in [
                (MetricType::Cosine, 1.0_f32),
                (MetricType::L2, 2.0_f32),
                (MetricType::Dot, 1.0_f32),
            ] {
                let got = canonical_score_fsl_row(metric, &[0.0, 1.0], fsl, 1, &mut scratch)
                    .unwrap()
                    .unwrap();
                assert!(
                    (got - expected).abs() < 1e-5,
                    "{label} {metric:?}: expected {expected}, got {got}"
                );
            }
        }
        for (metric, expected) in [
            (MetricType::Cosine, 1.0_f32),
            (MetricType::L2, 2.0_f32),
            (MetricType::Dot, 1.0_f32),
        ] {
            let got = canonical_score_fsl_row_f64(metric, &[0.0, 1.0], &f64_unsliced, 1)
                .unwrap()
                .unwrap();
            assert!(
                (got - expected).abs() < 1e-5,
                "f64 {metric:?}: expected {expected}, got {got}"
            );
        }

        // Sliced dim = 3, slice(1, 2) starts at non-byte-aligned bit offset 3.
        let odd_nulls = Some(NullBuffer::from(vec![
            true, true, true, true, false, true, true, true, false,
        ]));
        let f16_odd = FixedSizeListArray::try_new_from_values(
            Float16Array::new(
                vec![
                    99.0_f32,
                    99.0,
                    99.0,
                    3.0,
                    f32::NAN,
                    4.0,
                    3.0,
                    4.0,
                    f32::INFINITY,
                ]
                .into_iter()
                .map(f16::from_f32)
                .collect::<Vec<_>>()
                .into(),
                odd_nulls.clone(),
            ),
            3,
        )
        .unwrap()
        .slice(1, 2);
        let f32_odd = FixedSizeListArray::try_new_from_values(
            Float32Array::new(
                vec![
                    99.0_f32,
                    99.0,
                    99.0,
                    3.0,
                    f32::NAN,
                    4.0,
                    3.0,
                    4.0,
                    f32::INFINITY,
                ]
                .into(),
                odd_nulls.clone(),
            ),
            3,
        )
        .unwrap()
        .slice(1, 2);
        let f64_odd = FixedSizeListArray::try_new_from_values(
            Float64Array::new(
                vec![
                    99.0_f64,
                    99.0,
                    99.0,
                    3.0,
                    f64::NAN,
                    4.0,
                    3.0,
                    4.0,
                    f64::INFINITY,
                ]
                .into(),
                odd_nulls,
            ),
            3,
        )
        .unwrap()
        .slice(1, 2);

        for (label, fsl) in [("f16", &f16_odd), ("f32", &f32_odd)] {
            for (metric, expected) in [
                (MetricType::Cosine, 0.64_f32),
                (MetricType::L2, 32.0_f32),
                (MetricType::Dot, -8.0_f32),
            ] {
                let got = canonical_score_fsl_row(metric, &[3.0, 0.0, 4.0], fsl, 1, &mut scratch)
                    .unwrap()
                    .unwrap();
                assert!(
                    (got - expected).abs() < 1e-4,
                    "{label} odd {metric:?}: expected {expected}, got {got}"
                );
            }
        }
        for (metric, expected) in [
            (MetricType::Cosine, 0.64_f32),
            (MetricType::L2, 32.0_f32),
            (MetricType::Dot, -8.0_f32),
        ] {
            let got = canonical_score_fsl_row_f64(metric, &[3.0, 0.0, 4.0], &f64_odd, 1)
                .unwrap()
                .unwrap();
            assert!(
                (got - expected).abs() < 1e-4,
                "f64 odd {metric:?}: expected {expected}, got {got}"
            );
        }
    }
}
