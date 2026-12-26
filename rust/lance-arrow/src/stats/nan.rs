// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::cast::AsArray;
use arrow_array::types::{Float16Type, Float32Type, Float64Type};
use arrow_array::{Array, ArrayRef};
use half::f16;

use crate::scalar::ArrowScalar;

/// Exact NaN counts for one array: every NaN, and the subset whose sign bit
/// is set. Negative NaNs sort below negative infinity under Arrow Rust
/// ordering, positive NaNs above positive infinity, so consumers that prune
/// by bounds need the split, not just the total.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NanCounts {
    pub total: u64,
    pub negative: u64,
}

/// Chunk size for branchless inner accumulation so LLVM auto-vectorizes the
/// scan with lane-width-matched counters (`u16`/`u32`/`u64`) before widening
/// into `u64`.
const CHUNK_LEN: usize = 256;

/// Map an IEEE-754 bit pattern into a signed total-order key matching
/// `total_cmp` (including `-0.0 < +0.0` and `-Inf < finite < +Inf`).
///
/// Every non-NaN falls strictly inside `(SIGNED::MIN, SIGNED::MAX)`, so those
/// two extremes act as branchless NaN sentinels. Applying the same XOR mask a
/// second time recovers the original float bits.
#[inline]
pub(super) fn float_total_order_key_u16(bits: u16) -> i16 {
    let signed = bits as i16;
    let mask = ((signed >> 15) as u16) >> 1;
    signed ^ (mask as i16)
}

#[inline]
pub(super) fn float_bits_from_key_u16(key: i16) -> u16 {
    let mask = ((key >> 15) as u16) >> 1;
    (key as u16) ^ mask
}

#[inline]
pub(super) fn float_total_order_key_u32(bits: u32) -> i32 {
    let signed = bits as i32;
    let mask = ((signed >> 31) as u32) >> 1;
    signed ^ (mask as i32)
}

#[inline]
pub(super) fn float_bits_from_key_u32(key: i32) -> u32 {
    let mask = ((key >> 31) as u32) >> 1;
    (key as u32) ^ mask
}

#[inline]
pub(super) fn float_total_order_key_u64(bits: u64) -> i64 {
    let signed = bits as i64;
    let mask = ((signed >> 63) as u64) >> 1;
    signed ^ (mask as i64)
}

#[inline]
pub(super) fn float_bits_from_key_u64(key: i64) -> u64 {
    let mask = ((key >> 63) as u64) >> 1;
    (key as u64) ^ mask
}

/// Scan a contiguous slice of float values for NaNs and negative NaNs using
/// IEEE-754 bit patterns.
///
/// Shifting left by 1 drops the sign bit, so `(bits << 1) > (exp_mask << 1)`
/// holds iff all exponent bits are 1 and the mantissa is non-zero (both quiet
/// and signaling NaNs, excluding ±Inf).
macro_rules! scan_nans_bits {
    ($slice:expr, $counts:expr, $acc_ty:ty, $shifted_exp_mask:expr, $sign_mask:expr) => {{
        let mut total = 0u64;
        let mut negative = 0u64;
        let (chunks, remainder) = $slice.as_chunks::<CHUNK_LEN>();
        for chunk in chunks {
            let mut chunk_total: $acc_ty = 0;
            let mut chunk_negative: $acc_ty = 0;
            for &value in chunk {
                let bits = value.to_bits();
                let is_nan = (bits << 1) > $shifted_exp_mask;
                chunk_total += <$acc_ty>::from(is_nan);
                chunk_negative += <$acc_ty>::from(is_nan & ((bits & $sign_mask) != 0));
            }
            total += u64::from(chunk_total);
            negative += u64::from(chunk_negative);
        }
        for &value in remainder {
            let bits = value.to_bits();
            let is_nan = (bits << 1) > $shifted_exp_mask;
            total += u64::from(is_nan);
            negative += u64::from(is_nan & ((bits & $sign_mask) != 0));
        }
        $counts.total += total;
        $counts.negative += negative;
    }};
}

macro_rules! scan_float_stats_bits {
    (
        $slice:expr,
        $counts:expr,
        $min_key:expr,
        $max_key:expr,
        $acc_ty:ty,
        $signed_ty:ty,
        $shifted_exp_mask:expr,
        $sign_mask:expr,
        $key_fn:ident
    ) => {{
        let mut total = 0u64;
        let mut negative = 0u64;
        let mut min_k: $signed_ty = $min_key;
        let mut max_k: $signed_ty = $max_key;
        let (chunks, remainder) = $slice.as_chunks::<CHUNK_LEN>();
        for chunk in chunks {
            let mut chunk_total: $acc_ty = 0;
            let mut chunk_negative: $acc_ty = 0;
            for &value in chunk {
                let bits = value.to_bits();
                let is_nan = (bits << 1) > $shifted_exp_mask;
                chunk_total += <$acc_ty>::from(is_nan);
                chunk_negative += <$acc_ty>::from(is_nan & ((bits & $sign_mask) != 0));
                let key = $key_fn(bits);
                let k_min = if is_nan { <$signed_ty>::MAX } else { key };
                let k_max = if is_nan { <$signed_ty>::MIN } else { key };
                min_k = min_k.min(k_min);
                max_k = max_k.max(k_max);
            }
            total += u64::from(chunk_total);
            negative += u64::from(chunk_negative);
        }
        for &value in remainder {
            let bits = value.to_bits();
            let is_nan = (bits << 1) > $shifted_exp_mask;
            total += u64::from(is_nan);
            negative += u64::from(is_nan & ((bits & $sign_mask) != 0));
            let key = $key_fn(bits);
            let k_min = if is_nan { <$signed_ty>::MAX } else { key };
            let k_max = if is_nan { <$signed_ty>::MIN } else { key };
            min_k = min_k.min(k_min);
            max_k = max_k.max(k_max);
        }
        $counts.total += total;
        $counts.negative += negative;
        $min_key = min_k;
        $max_key = max_k;
    }};
}

macro_rules! count_nans_typed_ranges {
    ($array:expr, $ranges:expr, $arrow_type:ty, $acc_ty:ty, $shifted_exp_mask:expr, $sign_mask:expr) => {{
        let typed = $array.as_primitive::<$arrow_type>();
        let values = typed.values().as_ref();
        let mut counts = NanCounts::default();
        super::for_each_valid_subrange(
            typed.nulls(),
            typed.null_count(),
            typed.len(),
            $ranges,
            |start, end| {
                scan_nans_bits!(
                    &values[start..end],
                    counts,
                    $acc_ty,
                    $shifted_exp_mask,
                    $sign_mask
                );
            },
        );
        counts
    }};
}

macro_rules! scan_float_stats_typed_ranges {
    (
        $array:expr,
        $ranges:expr,
        $arrow_type:ty,
        $native_ty:ty,
        $acc_ty:ty,
        $signed_ty:ty,
        $shifted_exp_mask:expr,
        $sign_mask:expr,
        $key_fn:ident,
        $bits_fn:ident
    ) => {{
        let typed = $array.as_primitive::<$arrow_type>();
        let values = typed.values().as_ref();
        let mut counts = NanCounts::default();
        let mut min_key = <$signed_ty>::MAX;
        let mut max_key = <$signed_ty>::MIN;
        super::for_each_valid_subrange(
            typed.nulls(),
            typed.null_count(),
            typed.len(),
            $ranges,
            |start, end| {
                scan_float_stats_bits!(
                    &values[start..end],
                    counts,
                    min_key,
                    max_key,
                    $acc_ty,
                    $signed_ty,
                    $shifted_exp_mask,
                    $sign_mask,
                    $key_fn
                );
            },
        );
        let min_scalar = (min_key != <$signed_ty>::MAX)
            .then(|| ArrowScalar::from(<$native_ty>::from_bits($bits_fn(min_key))));
        let max_scalar = (max_key != <$signed_ty>::MIN)
            .then(|| ArrowScalar::from(<$native_ty>::from_bits($bits_fn(max_key))));
        (counts, min_scalar, max_scalar)
    }};
}

/// Compute signed NaN counts and non-NaN `(min, max)` scalars in a single
/// branchless pass over `ranges` of a `Float16`, `Float32`, or `Float64` array.
pub(super) fn scan_float_stats_in_ranges(
    array: &ArrayRef,
    ranges: &[(usize, usize)],
) -> (NanCounts, Option<ArrowScalar>, Option<ArrowScalar>) {
    use arrow_schema::DataType::*;
    match array.data_type() {
        Float16 => scan_float_stats_typed_ranges!(
            array,
            ranges,
            Float16Type,
            f16,
            u16,
            i16,
            0xF800,
            0x8000,
            float_total_order_key_u16,
            float_bits_from_key_u16
        ),
        Float32 => scan_float_stats_typed_ranges!(
            array,
            ranges,
            Float32Type,
            f32,
            u32,
            i32,
            0xFF00_0000,
            0x8000_0000,
            float_total_order_key_u32,
            float_bits_from_key_u32
        ),
        Float64 => scan_float_stats_typed_ranges!(
            array,
            ranges,
            Float64Type,
            f64,
            u64,
            i64,
            0xFFE0_0000_0000_0000,
            0x8000_0000_0000_0000,
            float_total_order_key_u64,
            float_bits_from_key_u64
        ),
        _ => (NanCounts::default(), None, None),
    }
}

/// Count the non-null NaN values within `ranges` of `array`, split by sign bit.
pub(super) fn count_nans_signed_in_ranges(
    array: &ArrayRef,
    ranges: &[(usize, usize)],
) -> NanCounts {
    use arrow_schema::DataType::*;
    match array.data_type() {
        Float16 => count_nans_typed_ranges!(array, ranges, Float16Type, u16, 0xF800, 0x8000),
        Float32 => {
            count_nans_typed_ranges!(array, ranges, Float32Type, u32, 0xFF00_0000, 0x8000_0000)
        }
        Float64 => count_nans_typed_ranges!(
            array,
            ranges,
            Float64Type,
            u64,
            0xFFE0_0000_0000_0000,
            0x8000_0000_0000_0000
        ),
        _ => NanCounts::default(),
    }
}

/// Count the non-null NaN values in an array, split by sign bit.
///
/// Returns zero counts for non-float types.
pub fn count_nans_signed(array: &ArrayRef) -> NanCounts {
    count_nans_signed_in_ranges(array, &[(0, array.len())])
}

/// Count the number of non-null NaN values in an array.
///
/// Returns 0 for non-float types.
pub fn count_nans(array: &ArrayRef) -> u64 {
    count_nans_signed(array).total
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::types::ArrowPrimitiveType;
    use arrow_array::{Int32Array, PrimitiveArray};
    use arrow_buffer::NullBuffer;
    use half::f16;

    use super::*;

    fn reference_count<T: ArrowPrimitiveType>(
        array: &PrimitiveArray<T>,
        is_nan: impl Fn(T::Native) -> bool,
        is_neg: impl Fn(T::Native) -> bool,
    ) -> NanCounts {
        let mut counts = NanCounts::default();
        for i in 0..array.len() {
            if !array.is_null(i) {
                let value = array.value(i);
                if is_nan(value) {
                    counts.total += 1;
                    if is_neg(value) {
                        counts.negative += 1;
                    }
                }
            }
        }
        counts
    }

    #[test]
    fn test_non_float_returns_zero() {
        let arr: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None, Some(3)]));
        assert_eq!(count_nans_signed(&arr), NanCounts::default());
        assert_eq!(count_nans(&arr), 0);
    }

    #[test]
    fn test_empty_and_all_null() {
        let empty_f32: ArrayRef = Arc::new(PrimitiveArray::<Float32Type>::from(Vec::<f32>::new()));
        assert_eq!(count_nans_signed(&empty_f32), NanCounts::default());

        let all_null_f16: ArrayRef = Arc::new(PrimitiveArray::<Float16Type>::new(
            vec![f16::NAN, f16::from_bits(0xFE00), f16::from_f32(1.0)].into(),
            Some(NullBuffer::new_null(3)),
        ));
        assert_eq!(count_nans_signed(&all_null_f16), NanCounts::default());

        let all_null_f64: ArrayRef = Arc::new(PrimitiveArray::<Float64Type>::new(
            vec![f64::NAN, -f64::NAN].into(),
            Some(NullBuffer::new_null(2)),
        ));
        assert_eq!(count_nans_signed(&all_null_f64), NanCounts::default());
    }

    #[test]
    fn test_special_bit_patterns_f16() {
        let values = vec![
            f16::from_bits(0x0000), // +0.0
            f16::from_bits(0x8000), // -0.0
            f16::from_bits(0x7BFF), // max finite
            f16::from_bits(0xFBFF), // min finite
            f16::from_bits(0x7C00), // +Inf
            f16::from_bits(0xFC00), // -Inf
            f16::from_bits(0x7C01), // smallest +sNaN
            f16::from_bits(0x7E00), // +qNaN
            f16::from_bits(0x7FFF), // +qNaN all 1s
            f16::from_bits(0xFC01), // smallest -sNaN
            f16::from_bits(0xFE00), // -qNaN
            f16::from_bits(0xFFFF), // -qNaN all 1s
        ];
        let arr: ArrayRef = Arc::new(PrimitiveArray::<Float16Type>::new(values.into(), None));
        assert_eq!(
            count_nans_signed(&arr),
            NanCounts {
                total: 6,
                negative: 3,
            }
        );
        assert_eq!(count_nans(&arr), 6);
    }

    #[test]
    fn test_special_bit_patterns_f32() {
        let values = vec![
            0.0_f32,
            -0.0_f32,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7F80_0001), // smallest +sNaN
            f32::from_bits(0x7FC0_0000), // +qNaN
            f32::from_bits(0x7FFF_FFFF), // +qNaN all 1s
            f32::from_bits(0xFF80_0001), // smallest -sNaN
            f32::from_bits(0xFFC0_0000), // -qNaN
            f32::from_bits(0xFFFF_FFFF), // -qNaN all 1s
        ];
        let arr: ArrayRef = Arc::new(PrimitiveArray::<Float32Type>::new(values.into(), None));
        assert_eq!(
            count_nans_signed(&arr),
            NanCounts {
                total: 6,
                negative: 3,
            }
        );
    }

    #[test]
    fn test_special_bit_patterns_f64() {
        let values = vec![
            0.0_f64,
            -0.0_f64,
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7FF0_0000_0000_0001), // smallest +sNaN
            f64::from_bits(0x7FF8_0000_0000_0000), // +qNaN
            f64::from_bits(0x7FFF_FFFF_FFFF_FFFF), // +qNaN all 1s
            f64::from_bits(0xFFF0_0000_0000_0001), // smallest -sNaN
            f64::from_bits(0xFFF8_0000_0000_0000), // -qNaN
            f64::from_bits(0xFFFF_FFFF_FFFF_FFFF), // -qNaN all 1s
        ];
        let arr: ArrayRef = Arc::new(PrimitiveArray::<Float64Type>::new(values.into(), None));
        assert_eq!(
            count_nans_signed(&arr),
            NanCounts {
                total: 6,
                negative: 3,
            }
        );
    }

    #[test]
    fn test_null_slots_with_nans_are_ignored() {
        let arr: ArrayRef = Arc::new(PrimitiveArray::<Float32Type>::new(
            vec![
                f32::NAN,  // null
                1.0,       // valid
                -f32::NAN, // null
                f32::NAN,  // valid (+NaN)
                -f32::NAN, // valid (-NaN)
                f32::NAN,  // null
            ]
            .into(),
            Some(NullBuffer::from(vec![
                false, true, false, true, true, false,
            ])),
        ));
        assert_eq!(
            count_nans_signed(&arr),
            NanCounts {
                total: 2,
                negative: 1,
            }
        );
    }

    #[test]
    fn test_zero_null_count_buffer_path() {
        let arr: ArrayRef = Arc::new(PrimitiveArray::<Float64Type>::new(
            vec![1.0, f64::NAN, -f64::NAN, f64::INFINITY].into(),
            Some(NullBuffer::new_valid(4)),
        ));
        assert_eq!(
            count_nans_signed(&arr),
            NanCounts {
                total: 2,
                negative: 1,
            }
        );
    }

    #[test]
    fn test_sliced_arrays_with_and_without_nulls() {
        let values = vec![
            f32::NAN,  // 0: before slice
            -f32::NAN, // 1: before slice
            1.0,       // 2: valid
            f32::NAN,  // 3: null
            -f32::NAN, // 4: valid (-NaN)
            f32::NAN,  // 5: valid (+NaN)
            -f32::NAN, // 6: null
            2.0,       // 7: valid
            f32::NAN,  // 8: after slice
            -f32::NAN, // 9: after slice
        ];
        let nulls = NullBuffer::from(vec![
            true, true, true, false, true, true, false, true, true, true,
        ]);

        let with_nulls = PrimitiveArray::<Float32Type>::new(values.clone().into(), Some(nulls));
        let sliced_nulls: ArrayRef = Arc::new(with_nulls.slice(2, 6));
        assert_eq!(
            count_nans_signed(&sliced_nulls),
            NanCounts {
                total: 2,
                negative: 1,
            }
        );

        let without_nulls = PrimitiveArray::<Float32Type>::new(values.into(), None);
        let sliced_no_nulls: ArrayRef = Arc::new(without_nulls.slice(3, 4));
        assert_eq!(
            count_nans_signed(&sliced_no_nulls),
            NanCounts {
                total: 4,
                negative: 2,
            }
        );
    }

    #[test]
    fn test_matches_reference_across_chunks_and_slices() {
        let n = CHUNK_LEN * 3 + 37;
        let mut seed = 0x1234_5678_9ABC_DEF0_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let vals_f16: Vec<f16> = (0..n)
            .map(|_| {
                let r = next();
                match r % 10 {
                    0 => f16::from_bits(0x7C01),
                    1 => f16::from_bits(0xFE00),
                    2 => f16::from_bits(0x7C00),
                    3 => f16::from_bits(0xFC00),
                    _ => f16::from_f32((r as f32) * 0.001),
                }
            })
            .collect();
        let vals_f32: Vec<f32> = (0..n)
            .map(|_| {
                let r = next();
                match r % 10 {
                    0 => f32::from_bits(0x7F80_0001),
                    1 => f32::from_bits(0xFFC0_0001),
                    2 => f32::INFINITY,
                    3 => f32::NEG_INFINITY,
                    _ => (r % 1000) as f32,
                }
            })
            .collect();
        let vals_f64: Vec<f64> = (0..n)
            .map(|_| {
                let r = next();
                match r % 10 {
                    0 => f64::from_bits(0x7FF0_0000_0000_0001),
                    1 => f64::from_bits(0xFFF8_0000_0000_0001),
                    2 => f64::INFINITY,
                    3 => f64::NEG_INFINITY,
                    _ => (r % 1000) as f64,
                }
            })
            .collect();
        let nulls = NullBuffer::from((0..n).map(|_| (next() >> 32) % 64 != 0).collect::<Vec<_>>());

        let arr16 = PrimitiveArray::<Float16Type>::new(vals_f16.into(), Some(nulls.clone()));
        let arr32 = PrimitiveArray::<Float32Type>::new(vals_f32.into(), Some(nulls.clone()));
        let arr64 = PrimitiveArray::<Float64Type>::new(vals_f64.into(), Some(nulls));

        for &(offset, len) in &[(0, n), (1, n - 1), (13, CHUNK_LEN + 5), (CHUNK_LEN, 19)] {
            let s16 = arr16.slice(offset, len);
            let s32 = arr32.slice(offset, len);
            let s64 = arr64.slice(offset, len);
            let a16: ArrayRef = Arc::new(s16.clone());
            let a32: ArrayRef = Arc::new(s32.clone());
            let a64: ArrayRef = Arc::new(s64.clone());

            assert_eq!(
                count_nans_signed(&a16),
                reference_count(&s16, f16::is_nan, f16::is_sign_negative)
            );
            assert_eq!(
                count_nans_signed(&a32),
                reference_count(&s32, f32::is_nan, f32::is_sign_negative)
            );
            assert_eq!(
                count_nans_signed(&a64),
                reference_count(&s64, f64::is_nan, f64::is_sign_negative)
            );
        }
    }

    #[test]
    fn test_chunk_boundary_with_valid_slice_offset() {
        let run_len = CHUNK_LEN + 1;
        let expected = NanCounts {
            total: run_len as u64,
            negative: run_len as u64,
        };

        // Layout: [before: +NaN (valid)] [null: +NaN] [run_len x -NaN (valid)] [null: +NaN] [after: +NaN (valid)]
        let mut valid = Vec::with_capacity(run_len + 4);
        valid.push(true);
        valid.push(false);
        valid.extend(std::iter::repeat_n(true, run_len));
        valid.push(false);
        valid.push(true);
        let nulls = NullBuffer::from(valid);

        let mut v16 = Vec::with_capacity(run_len + 4);
        v16.push(f16::NAN);
        v16.push(f16::NAN);
        v16.extend(std::iter::repeat_n(f16::from_bits(0xFE00), run_len));
        v16.push(f16::NAN);
        v16.push(f16::NAN);
        let a16 = PrimitiveArray::<Float16Type>::new(v16.into(), Some(nulls.clone()))
            .slice(1, run_len + 2);
        let a16_ref: ArrayRef = Arc::new(a16.clone());
        assert_eq!(count_nans_signed(&a16_ref), expected);
        assert_eq!(
            count_nans_signed(&a16_ref),
            reference_count(&a16, f16::is_nan, f16::is_sign_negative)
        );

        let mut v32 = Vec::with_capacity(run_len + 4);
        v32.push(f32::NAN);
        v32.push(f32::NAN);
        v32.extend(std::iter::repeat_n(-f32::NAN, run_len));
        v32.push(f32::NAN);
        v32.push(f32::NAN);
        let a32 = PrimitiveArray::<Float32Type>::new(v32.into(), Some(nulls.clone()))
            .slice(1, run_len + 2);
        let a32_ref: ArrayRef = Arc::new(a32.clone());
        assert_eq!(count_nans_signed(&a32_ref), expected);
        assert_eq!(
            count_nans_signed(&a32_ref),
            reference_count(&a32, f32::is_nan, f32::is_sign_negative)
        );

        let mut v64 = Vec::with_capacity(run_len + 4);
        v64.push(f64::NAN);
        v64.push(f64::NAN);
        v64.extend(std::iter::repeat_n(-f64::NAN, run_len));
        v64.push(f64::NAN);
        v64.push(f64::NAN);
        let a64 = PrimitiveArray::<Float64Type>::new(v64.into(), Some(nulls)).slice(1, run_len + 2);
        let a64_ref: ArrayRef = Arc::new(a64.clone());
        assert_eq!(count_nans_signed(&a64_ref), expected);
        assert_eq!(
            count_nans_signed(&a64_ref),
            reference_count(&a64, f64::is_nan, f64::is_sign_negative)
        );
    }

    #[test]
    fn test_float_total_order_key_roundtrip_and_ordering() {
        for bits in 0u16..=u16::MAX {
            let key = float_total_order_key_u16(bits);
            assert_eq!(float_bits_from_key_u16(key), bits);
            let f = f16::from_bits(bits);
            if !f.is_nan() {
                assert!(key > i16::MIN && key < i16::MAX);
            }
        }
        let ordered_f16 = [
            f16::NEG_INFINITY,
            f16::MIN,
            f16::from_f32(-1.0),
            f16::from_bits(0x8001),
            f16::from_bits(0x8000), // -0.0
            f16::from_bits(0x0000), // +0.0
            f16::from_bits(0x0001),
            f16::from_f32(1.0),
            f16::MAX,
            f16::INFINITY,
        ];
        for pair in ordered_f16.windows(2) {
            assert!(
                float_total_order_key_u16(pair[0].to_bits())
                    < float_total_order_key_u16(pair[1].to_bits())
            );
        }

        let ordered_f32 = [
            f32::NEG_INFINITY,
            f32::MIN,
            -1.0_f32,
            f32::from_bits(0x8000_0001),
            -0.0_f32,
            0.0_f32,
            f32::from_bits(0x0000_0001),
            1.0_f32,
            f32::MAX,
            f32::INFINITY,
        ];
        for &v in &ordered_f32 {
            let key = float_total_order_key_u32(v.to_bits());
            assert!(key > i32::MIN && key < i32::MAX);
            assert_eq!(float_bits_from_key_u32(key), v.to_bits());
        }
        for pair in ordered_f32.windows(2) {
            assert!(
                float_total_order_key_u32(pair[0].to_bits())
                    < float_total_order_key_u32(pair[1].to_bits())
            );
        }

        let ordered_f64 = [
            f64::NEG_INFINITY,
            f64::MIN,
            -1.0_f64,
            f64::from_bits(0x8000_0000_0000_0001),
            -0.0_f64,
            0.0_f64,
            f64::from_bits(0x0000_0000_0000_0001),
            1.0_f64,
            f64::MAX,
            f64::INFINITY,
        ];
        for &v in &ordered_f64 {
            let key = float_total_order_key_u64(v.to_bits());
            assert!(key > i64::MIN && key < i64::MAX);
            assert_eq!(float_bits_from_key_u64(key), v.to_bits());
        }
        for pair in ordered_f64.windows(2) {
            assert!(
                float_total_order_key_u64(pair[0].to_bits())
                    < float_total_order_key_u64(pair[1].to_bits())
            );
        }
    }
}
