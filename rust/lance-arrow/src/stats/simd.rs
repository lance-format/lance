// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Runtime-dispatched SIMD kernels for single-pass fused extrema and signed NaN
//! counting on Arrow primitive, float, and bfloat16 arrays.
//!
//! All kernels preserve exact IEEE-754 `totalOrder` semantics (distinguishing
//! `-0.0 < +0.0` and excluding all quiet/signaling NaNs from extrema), report
//! exact `(total, negative)` non-null NaN counts in the same pass, and return
//! the exact first-occurrence indices matching the scalar oracle.

#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float16Type, Float32Type, Float64Type};
use arrow_array::{Array, ArrayRef};
use arrow_buffer::NullBuffer;
use half::{bf16, f16};

use super::NanCounts;

pub(super) type ExtremaState<T> = Option<(T, usize)>;
pub(super) type ExtremaResult<T> = (ExtremaState<T>, ExtremaState<T>, NanCounts);

#[cfg(target_arch = "x86_64")]
#[path = "simd_x86.rs"]
mod simd_x86;

#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone, Copy)]
enum X86SimdTier {
    Avx512,
    Avx2,
    Scalar,
}

#[cfg(target_arch = "x86_64")]
fn x86_tier() -> X86SimdTier {
    static TIER: OnceLock<X86SimdTier> = OnceLock::new();
    *TIER.get_or_init(|| {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            X86SimdTier::Avx512
        } else if std::arch::is_x86_feature_detected!("avx2") {
            X86SimdTier::Avx2
        } else {
            X86SimdTier::Scalar
        }
    })
}

/// Read up to 64 validity bits starting at `bit_offset` in an LSB-first Arrow
/// validity bitmap. Bits at index `>= remaining` are guaranteed zero.
#[inline]
pub(super) fn read_validity_u64(bitmap: &[u8], bit_offset: usize, remaining: usize) -> u64 {
    debug_assert!(remaining > 0 && remaining <= 64);
    let byte_idx = bit_offset >> 3;
    let bit_shift = bit_offset & 7;
    let lo = if byte_idx + 8 <= bitmap.len() {
        u64::from_le_bytes([
            bitmap[byte_idx],
            bitmap[byte_idx + 1],
            bitmap[byte_idx + 2],
            bitmap[byte_idx + 3],
            bitmap[byte_idx + 4],
            bitmap[byte_idx + 5],
            bitmap[byte_idx + 6],
            bitmap[byte_idx + 7],
        ])
    } else {
        let mut w = 0u64;
        for (k, &b) in bitmap[byte_idx..].iter().enumerate() {
            w |= u64::from(b) << (k * 8);
        }
        w
    };
    let word = if bit_shift == 0 {
        lo
    } else {
        let hi = u64::from(bitmap.get(byte_idx + 8).copied().unwrap_or(0));
        (lo >> bit_shift) | (hi << (64 - bit_shift))
    };
    if remaining == 64 {
        word
    } else {
        word & ((1u64 << remaining) - 1)
    }
}

#[inline]
pub(super) fn validity_bytes_and_offset(nulls: Option<&NullBuffer>) -> Option<(&[u8], usize)> {
    nulls
        .filter(|n| n.null_count() != 0)
        .map(|n| (n.inner().inner().as_slice(), n.inner().offset()))
}

/// Total-order bijection mapping every non-NaN 16-bit float bit pattern
/// (`f16` or `bf16`) into `(-32767..=32767)` so `i16::MIN` and `i16::MAX` act
/// as exact SIMD sentinels while preserving `-0.0 < +0.0`.
#[inline]
pub(super) fn float16_total_order_key(bits: u16) -> i16 {
    let signed = bits as i16;
    let mask = signed >> 15;
    signed ^ (mask & 0x7FFF)
}

/// Inverse of [`float16_total_order_key`].
#[inline]
pub(super) fn float16_key_to_bits(key: i16) -> u16 {
    if key < 0 {
        0x7FFF_u16.wrapping_sub(key as u16)
    } else {
        key as u16
    }
}

/// Restore exact IEEE-754 `totalOrder` `-0.0 < +0.0` tie-breaking when SIMD
/// horizontal min/max reductions land on either signed zero.
#[inline]
fn fix_signed_zero_f32(
    values: &[f32],
    nulls: Option<(&[u8], usize)>,
    min_opt: &mut Option<f32>,
    max_opt: &mut Option<f32>,
) {
    let need_min = min_opt.is_some_and(|v| v.to_bits() == 0.0_f32.to_bits());
    let need_max = max_opt.is_some_and(|v| v.to_bits() == (-0.0_f32).to_bits());
    if !need_min && !need_max {
        return;
    }
    let mut saw_neg_zero = false;
    let mut saw_pos_zero = false;
    let mut check = |v: f32| {
        let b = v.to_bits();
        if b == (-0.0_f32).to_bits() {
            saw_neg_zero = true;
        } else if b == 0.0_f32.to_bits() {
            saw_pos_zero = true;
        }
        (!need_min || saw_neg_zero) && (!need_max || saw_pos_zero)
    };
    if let Some((bitmap, bit_offset)) = nulls {
        let n = values.len();
        let mut pos = 0usize;
        'outer: while pos < n {
            let chunk = (n - pos).min(64);
            let mut m = read_validity_u64(bitmap, bit_offset + pos, chunk);
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                if check(values[pos + lane]) {
                    break 'outer;
                }
                m &= m - 1;
            }
            pos += chunk;
        }
    } else {
        for &v in values {
            if check(v) {
                break;
            }
        }
    }
    if need_min && saw_neg_zero {
        *min_opt = Some(-0.0);
    }
    if need_max && saw_pos_zero {
        *max_opt = Some(0.0);
    }
}

#[inline]
fn fix_signed_zero_f64(
    values: &[f64],
    nulls: Option<(&[u8], usize)>,
    min_opt: &mut Option<f64>,
    max_opt: &mut Option<f64>,
) {
    let need_min = min_opt.is_some_and(|v| v.to_bits() == 0.0_f64.to_bits());
    let need_max = max_opt.is_some_and(|v| v.to_bits() == (-0.0_f64).to_bits());
    if !need_min && !need_max {
        return;
    }
    let mut saw_neg_zero = false;
    let mut saw_pos_zero = false;
    let mut check = |v: f64| {
        let b = v.to_bits();
        if b == (-0.0_f64).to_bits() {
            saw_neg_zero = true;
        } else if b == 0.0_f64.to_bits() {
            saw_pos_zero = true;
        }
        (!need_min || saw_neg_zero) && (!need_max || saw_pos_zero)
    };
    if let Some((bitmap, bit_offset)) = nulls {
        let n = values.len();
        let mut pos = 0usize;
        'outer: while pos < n {
            let chunk = (n - pos).min(64);
            let mut m = read_validity_u64(bitmap, bit_offset + pos, chunk);
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                if check(values[pos + lane]) {
                    break 'outer;
                }
                m &= m - 1;
            }
            pos += chunk;
        }
    } else {
        for &v in values {
            if check(v) {
                break;
            }
        }
    }
    if need_min && saw_neg_zero {
        *min_opt = Some(-0.0);
    }
    if need_max && saw_pos_zero {
        *max_opt = Some(0.0);
    }
}

// ---------------------------------------------------------------------------
// Scalar helpers (also used for tail elements on all architectures)
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn scan_f32_scalar_slice(
    values: &[f32],
    base_offset: usize,
    valid_mask: Option<u64>,
    count_nans: bool,
    min_state: &mut Option<(f32, usize)>,
    max_state: &mut Option<(f32, usize)>,
    counts: &mut NanCounts,
) {
    let n = values.len();
    let mut i = 0usize;
    while i < n {
        if let Some(mask) = valid_mask {
            let rem = (mask >> i).trailing_zeros() as usize;
            if rem >= n - i {
                break;
            }
            i += rem;
        }
        let run_end = match valid_mask {
            Some(mask) => (i + (!(mask >> i)).trailing_zeros() as usize).min(n),
            None => n,
        };
        for (off, &v) in values[i..run_end].iter().enumerate() {
            if v.is_nan() {
                if count_nans {
                    counts.total += 1;
                    counts.negative += u64::from(v.is_sign_negative());
                }
                continue;
            }
            let idx = base_offset + i + off;
            match *min_state {
                None => *min_state = Some((v, idx)),
                Some((cur, _)) if v.total_cmp(&cur) == std::cmp::Ordering::Less => {
                    *min_state = Some((v, idx))
                }
                _ => {}
            }
            match *max_state {
                None => *max_state = Some((v, idx)),
                Some((cur, _)) if v.total_cmp(&cur) == std::cmp::Ordering::Greater => {
                    *max_state = Some((v, idx))
                }
                _ => {}
            }
        }
        i = run_end;
    }
}

#[inline]
pub(super) fn scan_f64_scalar_slice(
    values: &[f64],
    base_offset: usize,
    valid_mask: Option<u64>,
    count_nans: bool,
    min_state: &mut Option<(f64, usize)>,
    max_state: &mut Option<(f64, usize)>,
    counts: &mut NanCounts,
) {
    let n = values.len();
    let mut i = 0usize;
    while i < n {
        if let Some(mask) = valid_mask {
            let rem = (mask >> i).trailing_zeros() as usize;
            if rem >= n - i {
                break;
            }
            i += rem;
        }
        let run_end = match valid_mask {
            Some(mask) => (i + (!(mask >> i)).trailing_zeros() as usize).min(n),
            None => n,
        };
        for (off, &v) in values[i..run_end].iter().enumerate() {
            if v.is_nan() {
                if count_nans {
                    counts.total += 1;
                    counts.negative += u64::from(v.is_sign_negative());
                }
                continue;
            }
            let idx = base_offset + i + off;
            match *min_state {
                None => *min_state = Some((v, idx)),
                Some((cur, _)) if v.total_cmp(&cur) == std::cmp::Ordering::Less => {
                    *min_state = Some((v, idx))
                }
                _ => {}
            }
            match *max_state {
                None => *max_state = Some((v, idx)),
                Some((cur, _)) if v.total_cmp(&cur) == std::cmp::Ordering::Greater => {
                    *max_state = Some((v, idx))
                }
                _ => {}
            }
        }
        i = run_end;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn scan_u16_float_scalar(
    bits_slice: &[u16],
    inf_bits: u16,
    base_offset: usize,
    valid_mask: Option<u64>,
    count_nans: bool,
    min_state: &mut Option<(i16, usize)>,
    max_state: &mut Option<(i16, usize)>,
    counts: &mut NanCounts,
) {
    let n = bits_slice.len();
    let mut i = 0usize;
    while i < n {
        if let Some(mask) = valid_mask {
            let rem = (mask >> i).trailing_zeros() as usize;
            if rem >= n - i {
                break;
            }
            i += rem;
        }
        let run_end = match valid_mask {
            Some(mask) => (i + (!(mask >> i)).trailing_zeros() as usize).min(n),
            None => n,
        };
        for (off, &bits) in bits_slice[i..run_end].iter().enumerate() {
            if (bits & 0x7FFF) > inf_bits {
                if count_nans {
                    counts.total += 1;
                    counts.negative += u64::from(bits >> 15);
                }
                continue;
            }
            let key = float16_total_order_key(bits);
            let idx = base_offset + i + off;
            if min_state.is_none_or(|(cur, _)| key < cur) {
                *min_state = Some((key, idx));
            }
            if max_state.is_none_or(|(cur, _)| key > cur) {
                *max_state = Some((key, idx));
            }
        }
        i = run_end;
    }
}

#[inline]
pub(super) fn scan_int_scalar_tail<T: Copy + Ord>(
    values: &[T],
    base_offset: usize,
    valid_mask: Option<u64>,
    min_state: &mut Option<(T, usize)>,
    max_state: &mut Option<(T, usize)>,
) {
    let n = values.len();
    let mut i = 0usize;
    while i < n {
        if let Some(mask) = valid_mask {
            let rem = (mask >> i).trailing_zeros() as usize;
            if rem >= n - i {
                break;
            }
            i += rem;
        }
        let run_end = match valid_mask {
            Some(mask) => (i + (!(mask >> i)).trailing_zeros() as usize).min(n),
            None => n,
        };
        for (off, &v) in values[i..run_end].iter().enumerate() {
            let idx = base_offset + i + off;
            if min_state.is_none_or(|(cur, _)| v < cur) {
                *min_state = Some((v, idx));
            }
            if max_state.is_none_or(|(cur, _)| v > cur) {
                *max_state = Some((v, idx));
            }
        }
        i = run_end;
    }
}

#[allow(dead_code)]
#[inline]
fn scan_i64_range_scalar(
    values: &[i64],
    nulls: Option<(&[u8], usize)>,
) -> (Option<usize>, Option<usize>) {
    let mut min_state = None;
    let mut max_state = None;
    match nulls {
        None => scan_int_scalar_tail(values, 0, None, &mut min_state, &mut max_state),
        Some((bitmap, bit_offset)) => {
            let n = values.len();
            let mut pos = 0usize;
            while pos < n {
                let chunk = (n - pos).min(64);
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                if w != 0 {
                    scan_int_scalar_tail(
                        &values[pos..pos + chunk],
                        pos,
                        Some(w),
                        &mut min_state,
                        &mut max_state,
                    );
                }
                pos += chunk;
            }
        }
    }
    (min_state.map(|(_, i)| i), max_state.map(|(_, i)| i))
}

#[inline]
pub(super) fn slice_has_valid_bits_f32(
    slice: &[f32],
    null_word_and_offset: Option<(&[u8], usize)>,
    wanted_bits: u32,
) -> bool {
    if let Some((bitmap, bit_offset)) = null_word_and_offset {
        let n = slice.len();
        let mut sub = 0usize;
        while sub < n {
            let chunk = (n - sub).min(64);
            let mut m = read_validity_u64(bitmap, bit_offset + sub, chunk);
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                if slice[sub + lane].to_bits() == wanted_bits {
                    return true;
                }
                m &= m - 1;
            }
            sub += chunk;
        }
        false
    } else {
        slice.iter().any(|&v| v.to_bits() == wanted_bits)
    }
}

#[inline]
pub(super) fn slice_has_valid_bits_f64(
    slice: &[f64],
    null_word_and_offset: Option<(&[u8], usize)>,
    wanted_bits: u64,
) -> bool {
    if let Some((bitmap, bit_offset)) = null_word_and_offset {
        let n = slice.len();
        let mut sub = 0usize;
        while sub < n {
            let chunk = (n - sub).min(64);
            let mut m = read_validity_u64(bitmap, bit_offset + sub, chunk);
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                if slice[sub + lane].to_bits() == wanted_bits {
                    return true;
                }
                m &= m - 1;
            }
            sub += chunk;
        }
        false
    } else {
        slice.iter().any(|&v| v.to_bits() == wanted_bits)
    }
}

#[inline]
pub(super) fn find_first_f32_in_block(
    slice: &[f32],
    base_offset: usize,
    valid_mask: Option<u64>,
    target: f32,
) -> usize {
    let target_bits = target.to_bits();
    if let Some(mask) = valid_mask {
        let mut m = mask;
        let mut zero_fallback: Option<usize> = None;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            let b = slice[lane].to_bits();
            if b == target_bits {
                return base_offset + lane;
            }
            if target == 0.0
                && zero_fallback.is_none()
                && (b == 0.0_f32.to_bits() || b == (-0.0_f32).to_bits())
            {
                zero_fallback = Some(base_offset + lane);
            }
            m &= m - 1;
        }
        zero_fallback.expect("target must exist in valid block")
    } else {
        if target == 0.0
            && (slice[0].to_bits() == 0.0_f32.to_bits()
                || slice[0].to_bits() == (-0.0_f32).to_bits())
            && slice[0].to_bits() == target_bits
        {
            return base_offset;
        }
        let mut zero_fallback: Option<usize> = None;
        for (lane, &v) in slice.iter().enumerate() {
            let b = v.to_bits();
            if b == target_bits {
                return base_offset + lane;
            }
            if target == 0.0
                && zero_fallback.is_none()
                && (b == 0.0_f32.to_bits() || b == (-0.0_f32).to_bits())
            {
                zero_fallback = Some(base_offset + lane);
            }
        }
        zero_fallback.expect("target must exist in valid block")
    }
}

#[inline]
pub(super) fn find_first_f32_in_span(
    slice: &[f32],
    base_offset: usize,
    null_word_and_offset: Option<(&[u8], usize)>,
    target: f32,
) -> usize {
    let target_bits = target.to_bits();
    if let Some((bitmap, bit_offset)) = null_word_and_offset {
        let n = slice.len();
        let mut zero_fallback: Option<usize> = None;
        let mut sub = 0usize;
        while sub < n {
            let chunk = (n - sub).min(64);
            let mut m = read_validity_u64(bitmap, bit_offset + sub, chunk);
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                let b = slice[sub + lane].to_bits();
                if b == target_bits {
                    return base_offset + sub + lane;
                }
                if target == 0.0
                    && zero_fallback.is_none()
                    && (b == 0.0_f32.to_bits() || b == (-0.0_f32).to_bits())
                {
                    zero_fallback = Some(base_offset + sub + lane);
                }
                m &= m - 1;
            }
            sub += chunk;
        }
        zero_fallback.expect("target must exist in valid span")
    } else {
        find_first_f32_in_block(slice, base_offset, None, target)
    }
}

#[inline]
pub(super) fn find_first_f64_in_span(
    slice: &[f64],
    base_offset: usize,
    null_word_and_offset: Option<(&[u8], usize)>,
    target: f64,
) -> usize {
    let target_bits = target.to_bits();
    if let Some((bitmap, bit_offset)) = null_word_and_offset {
        let n = slice.len();
        let mut zero_fallback: Option<usize> = None;
        let mut sub = 0usize;
        while sub < n {
            let chunk = (n - sub).min(64);
            let mut m = read_validity_u64(bitmap, bit_offset + sub, chunk);
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                let b = slice[sub + lane].to_bits();
                if b == target_bits {
                    return base_offset + sub + lane;
                }
                if target == 0.0
                    && zero_fallback.is_none()
                    && (b == 0.0_f64.to_bits() || b == (-0.0_f64).to_bits())
                {
                    zero_fallback = Some(base_offset + sub + lane);
                }
                m &= m - 1;
            }
            sub += chunk;
        }
        zero_fallback.expect("target must exist in valid span")
    } else {
        let mut zero_fallback: Option<usize> = None;
        for (lane, &v) in slice.iter().enumerate() {
            let b = v.to_bits();
            if b == target_bits {
                return base_offset + lane;
            }
            if target == 0.0
                && zero_fallback.is_none()
                && (b == 0.0_f64.to_bits() || b == (-0.0_f64).to_bits())
            {
                zero_fallback = Some(base_offset + lane);
            }
        }
        zero_fallback.expect("target must exist in valid span")
    }
}

#[inline]
pub(super) fn find_first_u16_key(
    bits_slice: &[u16],
    base_offset: usize,
    valid_mask: Option<u64>,
    target_key: i16,
) -> usize {
    if let Some(mask) = valid_mask {
        let mut m = mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            if float16_total_order_key(bits_slice[lane]) == target_key {
                return base_offset + lane;
            }
            m &= m - 1;
        }
        unreachable!("target_key must exist in valid block")
    } else {
        for (lane, &bits) in bits_slice.iter().enumerate() {
            if float16_total_order_key(bits) == target_key {
                return base_offset + lane;
            }
        }
        unreachable!("target_key must exist in valid block")
    }
}

#[inline]
pub(super) fn find_first_val_in_span<T: Copy + PartialEq>(
    values: &[T],
    pos: usize,
    span: usize,
    nulls: Option<(&[u8], usize)>,
    target: T,
) -> usize {
    if let Some((bitmap, bit_offset)) = nulls {
        for sub in (0..span).step_by(64) {
            let mut m = read_validity_u64(bitmap, bit_offset + pos + sub, 64);
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                if values[pos + sub + lane] == target {
                    return pos + sub + lane;
                }
                m &= m - 1;
            }
        }
        unreachable!("target must exist in valid superblock")
    } else {
        values[pos..pos + span]
            .iter()
            .position(|&v| v == target)
            .unwrap()
            + pos
    }
}

// ---------------------------------------------------------------------------
// Fused full-slice `(min, max, NanCounts)` entry points
// ---------------------------------------------------------------------------

pub(super) enum FusedFloatLeaf {
    Float16 {
        min: Option<f16>,
        max: Option<f16>,
        nans: NanCounts,
    },
    Float32 {
        min: Option<f32>,
        max: Option<f32>,
        nans: NanCounts,
    },
    Float64 {
        min: Option<f64>,
        max: Option<f64>,
        nans: NanCounts,
    },
    BFloat16 {
        min: Option<bf16>,
        max: Option<bf16>,
        nans: NanCounts,
    },
}

/// Full-slice fused `(min, max, NanCounts)` for `Float16`, `Float32`,
/// `Float64`, and `bfloat16`, avoiding per-block horizontal reductions and
/// double passes in [`super::StatisticsAccumulator`].
pub(super) fn try_fused_float_leaf(array: &ArrayRef, bfloat16: bool) -> Option<FusedFloatLeaf> {
    use arrow_schema::DataType::*;
    match array.data_type() {
        Float16 => {
            let typed = array.as_primitive::<Float16Type>();
            let values = typed.values().as_ref();
            let nulls = typed.nulls();
            let (min, max, nans) = f16_values_and_nans(values, nulls);
            Some(FusedFloatLeaf::Float16 { min, max, nans })
        }
        Float32 => {
            let typed = array.as_primitive::<Float32Type>();
            let values = typed.values().as_ref();
            let nulls = typed.nulls();
            let (min, max, nans) = f32_values_and_nans(values, nulls);
            Some(FusedFloatLeaf::Float32 { min, max, nans })
        }
        Float64 => {
            let typed = array.as_primitive::<Float64Type>();
            let values = typed.values().as_ref();
            let nulls = typed.nulls();
            let (min, max, nans) = f64_values_and_nans(values, nulls);
            Some(FusedFloatLeaf::Float64 { min, max, nans })
        }
        FixedSizeBinary(2) if bfloat16 => {
            let typed = array.as_fixed_size_binary();
            let start = typed.offset() * 2;
            let end = start + typed.len() * 2;
            let raw = &typed.value_data()[start..end];
            let (min, max, nans) = bf16_values_and_nans(raw, typed.nulls());
            Some(FusedFloatLeaf::BFloat16 { min, max, nans })
        }
        _ => None,
    }
}

#[allow(unused_variables)]
pub(super) fn f16_values_and_nans(
    values: &[f16],
    nulls: Option<&NullBuffer>,
) -> (Option<f16>, Option<f16>, NanCounts) {
    if values.is_empty() || nulls.is_some_and(|n| n.null_count() == values.len()) {
        return (None, None, NanCounts::default());
    }
    // SAFETY: `f16` is `#[repr(transparent)]` over `u16` (`size_of::<f16>() == 2`,
    // `align_of::<f16>() == 2`), so any `&[f16]` is layout-identical to `&[u16]`.
    let bits_slice: &[u16] =
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u16>(), values.len()) };
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    let (mn, mx, nans) = match x86_tier() {
        X86SimdTier::Avx512 => {
            // SAFETY: `x86_tier()` verified AVX-512F+BW support.
            unsafe { simd_x86::u16_float_values_and_nans_avx512(bits_slice, 0x7C00, nulls) }
        }
        _ => {
            let (min_idx, max_idx, nans) =
                u16_float_extrema_and_nans(bits_slice, 0x7C00, nulls, true);
            (
                min_idx.map(|i| bits_slice[i]),
                max_idx.map(|i| bits_slice[i]),
                nans,
            )
        }
    };
    #[cfg(not(all(target_arch = "x86_64", target_endian = "little")))]
    let (mn, mx, nans) = {
        let (min_idx, max_idx, nans) = u16_float_extrema_and_nans(bits_slice, 0x7C00, nulls, true);
        (
            min_idx.map(|i| bits_slice[i]),
            max_idx.map(|i| bits_slice[i]),
            nans,
        )
    };
    if mn == Some(0x7C00) && mx == Some(0xFC00) {
        (None, None, nans)
    } else {
        (mn.map(f16::from_bits), mx.map(f16::from_bits), nans)
    }
}

#[allow(unused_variables)]
pub(super) fn f32_values_and_nans(
    values: &[f32],
    nulls: Option<&NullBuffer>,
) -> (Option<f32>, Option<f32>, NanCounts) {
    if values.is_empty() || nulls.is_some_and(|n| n.null_count() == values.len()) {
        return (None, None, NanCounts::default());
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(x86_tier(), X86SimdTier::Avx512) {
        // SAFETY: `x86_tier()` verified AVX-512F+BW support.
        return unsafe { simd_x86::f32_values_and_nans_avx512(values, nulls) };
    }
    let (min_idx, max_idx, nans) = f32_extrema_and_nans(values, nulls, true);
    let (mn, mx) = match (min_idx, max_idx) {
        (Some(a), Some(b)) if values[a] == f32::INFINITY && values[b] == f32::NEG_INFINITY => {
            (None, None)
        }
        _ => (min_idx.map(|i| values[i]), max_idx.map(|i| values[i])),
    };
    (mn, mx, nans)
}

#[allow(unused_variables)]
pub(super) fn f64_values_and_nans(
    values: &[f64],
    nulls: Option<&NullBuffer>,
) -> (Option<f64>, Option<f64>, NanCounts) {
    if values.is_empty() || nulls.is_some_and(|n| n.null_count() == values.len()) {
        return (None, None, NanCounts::default());
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(x86_tier(), X86SimdTier::Avx512) {
        // SAFETY: `x86_tier()` verified AVX-512F+BW support.
        return unsafe { simd_x86::f64_values_and_nans_avx512(values, nulls) };
    }
    let (min_idx, max_idx, nans) = f64_extrema_and_nans(values, nulls, true);
    let (mn, mx) = match (min_idx, max_idx) {
        (Some(a), Some(b)) if values[a] == f64::INFINITY && values[b] == f64::NEG_INFINITY => {
            (None, None)
        }
        _ => (min_idx.map(|i| values[i]), max_idx.map(|i| values[i])),
    };
    (mn, mx, nans)
}

#[allow(unused_variables)]
pub(super) fn bf16_values_and_nans(
    raw_bytes: &[u8],
    nulls: Option<&NullBuffer>,
) -> (Option<bf16>, Option<bf16>, NanCounts) {
    if raw_bytes.is_empty() || nulls.is_some_and(|n| n.null_count() == raw_bytes.len() / 2) {
        return (None, None, NanCounts::default());
    }
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        // SAFETY: `align_to::<u16>()` only reinterprets properly aligned 2-byte
        // prefixes/suffixes as native-endian `u16` (verified little-endian above).
        let (prefix, bits_slice, suffix) = unsafe { raw_bytes.align_to::<u16>() };
        if prefix.is_empty() && suffix.is_empty() && matches!(x86_tier(), X86SimdTier::Avx512) {
            // SAFETY: `x86_tier()` verified AVX-512F+BW support.
            let (mn, mx, nans) =
                unsafe { simd_x86::u16_float_values_and_nans_avx512(bits_slice, 0x7F80, nulls) };
            if mn == Some(0x7F80) && mx == Some(0xFF80) {
                return (None, None, nans);
            }
            return (mn.map(bf16::from_bits), mx.map(bf16::from_bits), nans);
        }
    }
    let (min_idx, max_idx, nans) = bf16_extrema_and_nans(raw_bytes, nulls, true);
    let to_bits = |i: usize| {
        let b = &raw_bytes[i * 2..i * 2 + 2];
        u16::from_le_bytes([b[0], b[1]])
    };
    let mn = min_idx.map(to_bits);
    let mx = max_idx.map(to_bits);
    if mn == Some(0x7F80) && mx == Some(0xFF80) {
        (None, None, nans)
    } else {
        (mn.map(bf16::from_bits), mx.map(bf16::from_bits), nans)
    }
}

pub(super) fn count_nans_signed_simd(array: &ArrayRef, bfloat16: bool) -> Option<NanCounts> {
    use arrow_schema::DataType::*;
    match array.data_type() {
        Float16 if !bfloat16 => {
            let typed = array.as_primitive::<Float16Type>();
            let (_, _, counts) = f16_extrema_and_nans(typed.values().as_ref(), typed.nulls(), true);
            Some(counts)
        }
        Float32 if !bfloat16 => {
            let typed = array.as_primitive::<Float32Type>();
            let (_, _, counts) = f32_extrema_and_nans(typed.values().as_ref(), typed.nulls(), true);
            Some(counts)
        }
        Float64 if !bfloat16 => {
            let typed = array.as_primitive::<Float64Type>();
            let (_, _, counts) = f64_extrema_and_nans(typed.values().as_ref(), typed.nulls(), true);
            Some(counts)
        }
        FixedSizeBinary(2) if bfloat16 => {
            let typed = array.as_fixed_size_binary();
            let start = typed.offset() * 2;
            let end = start + typed.len() * 2;
            let raw = &typed.value_data()[start..end];
            let (_, _, counts) = bf16_extrema_and_nans(raw, typed.nulls(), true);
            Some(counts)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Extrema-with-indices entry points
// ---------------------------------------------------------------------------

pub(super) fn f32_extrema_and_nans(
    values: &[f32],
    nulls: Option<&NullBuffer>,
    count_nans: bool,
) -> (Option<usize>, Option<usize>, NanCounts) {
    if values.is_empty() || nulls.is_some_and(|n| n.null_count() == values.len()) {
        return (None, None, NanCounts::default());
    }
    let null_bits = validity_bytes_and_offset(nulls);
    #[cfg(target_arch = "x86_64")]
    let (min_s, max_s, counts) = match x86_tier() {
        // SAFETY: `x86_tier()` verified AVX-512F+BW support.
        X86SimdTier::Avx512 => unsafe {
            simd_x86::f32_extrema_avx512(values, null_bits, count_nans)
        },
        // SAFETY: `x86_tier()` verified AVX2 support.
        X86SimdTier::Avx2 => unsafe { simd_x86::f32_extrema_avx2(values, null_bits, count_nans) },
        X86SimdTier::Scalar => scan_f32_range_scalar(values, null_bits, count_nans),
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (min_s, max_s, counts) = scan_f32_range_scalar(values, null_bits, count_nans);
    (min_s.map(|(_, idx)| idx), max_s.map(|(_, idx)| idx), counts)
}

pub(super) fn f64_extrema_and_nans(
    values: &[f64],
    nulls: Option<&NullBuffer>,
    count_nans: bool,
) -> (Option<usize>, Option<usize>, NanCounts) {
    if values.is_empty() || nulls.is_some_and(|n| n.null_count() == values.len()) {
        return (None, None, NanCounts::default());
    }
    let null_bits = validity_bytes_and_offset(nulls);
    #[cfg(target_arch = "x86_64")]
    let (min_s, max_s, counts) = match x86_tier() {
        // SAFETY: `x86_tier()` verified AVX-512F+BW support.
        X86SimdTier::Avx512 => unsafe {
            simd_x86::f64_extrema_avx512(values, null_bits, count_nans)
        },
        // SAFETY: `x86_tier()` verified AVX2 support.
        X86SimdTier::Avx2 => unsafe { simd_x86::f64_extrema_avx2(values, null_bits, count_nans) },
        X86SimdTier::Scalar => scan_f64_range_scalar(values, null_bits, count_nans),
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (min_s, max_s, counts) = scan_f64_range_scalar(values, null_bits, count_nans);
    (min_s.map(|(_, idx)| idx), max_s.map(|(_, idx)| idx), counts)
}

pub(super) fn f16_extrema_and_nans(
    values: &[f16],
    nulls: Option<&NullBuffer>,
    count_nans: bool,
) -> (Option<usize>, Option<usize>, NanCounts) {
    // SAFETY: `f16` is `#[repr(transparent)]` over `u16`.
    let bits_slice: &[u16] =
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u16>(), values.len()) };
    u16_float_extrema_and_nans(bits_slice, 0x7C00, nulls, count_nans)
}

pub(super) fn bf16_extrema_and_nans(
    raw_bytes: &[u8],
    nulls: Option<&NullBuffer>,
    count_nans: bool,
) -> (Option<usize>, Option<usize>, NanCounts) {
    // SAFETY: `align_to::<u16>()` guarantees aligned prefix/middle/suffix slices.
    let (prefix, bits_slice, suffix) = unsafe { raw_bytes.align_to::<u16>() };
    if prefix.is_empty() && suffix.is_empty() {
        #[cfg(target_endian = "little")]
        return u16_float_extrema_and_nans(bits_slice, 0x7F80, nulls, count_nans);
    }
    let mut buf = Vec::with_capacity(raw_bytes.len() / 2);
    for &chunk in raw_bytes.as_chunks::<2>().0 {
        buf.push(u16::from_le_bytes(chunk));
    }
    u16_float_extrema_and_nans(&buf, 0x7F80, nulls, count_nans)
}

fn u16_float_extrema_and_nans(
    bits_slice: &[u16],
    inf_bits: u16,
    nulls: Option<&NullBuffer>,
    count_nans: bool,
) -> (Option<usize>, Option<usize>, NanCounts) {
    if bits_slice.is_empty() || nulls.is_some_and(|n| n.null_count() == bits_slice.len()) {
        return (None, None, NanCounts::default());
    }
    let null_bits = validity_bytes_and_offset(nulls);
    #[cfg(target_arch = "x86_64")]
    let (min_s, max_s, counts) = match x86_tier() {
        // SAFETY: `x86_tier()` verified AVX-512F+BW support.
        X86SimdTier::Avx512 => unsafe {
            simd_x86::u16_float_extrema_avx512(bits_slice, inf_bits, null_bits, count_nans)
        },
        // SAFETY: `x86_tier()` verified AVX2 support.
        X86SimdTier::Avx2 => unsafe {
            simd_x86::u16_float_extrema_avx2(bits_slice, inf_bits, null_bits, count_nans)
        },
        X86SimdTier::Scalar => {
            scan_u16_float_range_scalar(bits_slice, inf_bits, null_bits, count_nans)
        }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (min_s, max_s, counts) =
        scan_u16_float_range_scalar(bits_slice, inf_bits, null_bits, count_nans);
    (min_s.map(|(_, idx)| idx), max_s.map(|(_, idx)| idx), counts)
}

#[allow(dead_code)]
fn scan_f32_range_scalar(
    values: &[f32],
    nulls: Option<(&[u8], usize)>,
    count_nans: bool,
) -> ExtremaResult<f32> {
    let mut min_state = None;
    let mut max_state = None;
    let mut counts = NanCounts::default();
    match nulls {
        None => scan_f32_scalar_slice(
            values,
            0,
            None,
            count_nans,
            &mut min_state,
            &mut max_state,
            &mut counts,
        ),
        Some((bitmap, bit_offset)) => {
            let n = values.len();
            let mut pos = 0usize;
            while pos < n {
                let chunk = (n - pos).min(64);
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                if w != 0 {
                    scan_f32_scalar_slice(
                        &values[pos..pos + chunk],
                        pos,
                        Some(w),
                        count_nans,
                        &mut min_state,
                        &mut max_state,
                        &mut counts,
                    );
                }
                pos += chunk;
            }
        }
    }
    (min_state, max_state, counts)
}

#[allow(dead_code)]
fn scan_f64_range_scalar(
    values: &[f64],
    nulls: Option<(&[u8], usize)>,
    count_nans: bool,
) -> ExtremaResult<f64> {
    let mut min_state = None;
    let mut max_state = None;
    let mut counts = NanCounts::default();
    match nulls {
        None => scan_f64_scalar_slice(
            values,
            0,
            None,
            count_nans,
            &mut min_state,
            &mut max_state,
            &mut counts,
        ),
        Some((bitmap, bit_offset)) => {
            let n = values.len();
            let mut pos = 0usize;
            while pos < n {
                let chunk = (n - pos).min(64);
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                if w != 0 {
                    scan_f64_scalar_slice(
                        &values[pos..pos + chunk],
                        pos,
                        Some(w),
                        count_nans,
                        &mut min_state,
                        &mut max_state,
                        &mut counts,
                    );
                }
                pos += chunk;
            }
        }
    }
    (min_state, max_state, counts)
}

#[allow(dead_code)]
fn scan_u16_float_range_scalar(
    bits_slice: &[u16],
    inf_bits: u16,
    nulls: Option<(&[u8], usize)>,
    count_nans: bool,
) -> ExtremaResult<i16> {
    let mut min_state = None;
    let mut max_state = None;
    let mut counts = NanCounts::default();
    match nulls {
        None => scan_u16_float_scalar(
            bits_slice,
            inf_bits,
            0,
            None,
            count_nans,
            &mut min_state,
            &mut max_state,
            &mut counts,
        ),
        Some((bitmap, bit_offset)) => {
            let n = bits_slice.len();
            let mut pos = 0usize;
            while pos < n {
                let chunk = (n - pos).min(64);
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                if w != 0 {
                    scan_u16_float_scalar(
                        &bits_slice[pos..pos + chunk],
                        inf_bits,
                        pos,
                        Some(w),
                        count_nans,
                        &mut min_state,
                        &mut max_state,
                        &mut counts,
                    );
                }
                pos += chunk;
            }
        }
    }
    (min_state, max_state, counts)
}

// ---------------------------------------------------------------------------
// Primitive extrema dispatch (32/64-bit integers, temporal & decimal types)
// ---------------------------------------------------------------------------

pub(super) fn try_find_primitive_extrema_indices(
    array: &ArrayRef,
) -> Option<(Option<usize>, Option<usize>)> {
    use arrow_array::types::*;
    use arrow_schema::DataType::*;
    match array.data_type() {
        Int32 => {
            let a = array.as_primitive::<Int32Type>();
            Some(find_i32_extrema(a.values().as_ref(), a.nulls()))
        }
        Date32 => {
            let a = array.as_primitive::<Date32Type>();
            Some(find_i32_extrema(a.values().as_ref(), a.nulls()))
        }
        Time32(arrow_schema::TimeUnit::Second) => {
            let a = array.as_primitive::<Time32SecondType>();
            Some(find_i32_extrema(a.values().as_ref(), a.nulls()))
        }
        Time32(arrow_schema::TimeUnit::Millisecond) => {
            let a = array.as_primitive::<Time32MillisecondType>();
            Some(find_i32_extrema(a.values().as_ref(), a.nulls()))
        }
        Decimal32(_, _) => {
            let a = array.as_primitive::<Decimal32Type>();
            Some(find_i32_extrema(a.values().as_ref(), a.nulls()))
        }
        UInt32 => {
            let a = array.as_primitive::<UInt32Type>();
            Some(find_u32_extrema(a.values().as_ref(), a.nulls()))
        }
        Int64 => {
            let a = array.as_primitive::<Int64Type>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        Date64 => {
            let a = array.as_primitive::<Date64Type>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        Time64(arrow_schema::TimeUnit::Microsecond) => {
            let a = array.as_primitive::<Time64MicrosecondType>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        Time64(arrow_schema::TimeUnit::Nanosecond) => {
            let a = array.as_primitive::<Time64NanosecondType>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        Timestamp(arrow_schema::TimeUnit::Second, _) => {
            let a = array.as_primitive::<TimestampSecondType>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        Timestamp(arrow_schema::TimeUnit::Millisecond, _) => {
            let a = array.as_primitive::<TimestampMillisecondType>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        Timestamp(arrow_schema::TimeUnit::Microsecond, _) => {
            let a = array.as_primitive::<TimestampMicrosecondType>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        Timestamp(arrow_schema::TimeUnit::Nanosecond, _) => {
            let a = array.as_primitive::<TimestampNanosecondType>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        Duration(arrow_schema::TimeUnit::Second) => {
            let a = array.as_primitive::<DurationSecondType>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        Duration(arrow_schema::TimeUnit::Millisecond) => {
            let a = array.as_primitive::<DurationMillisecondType>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        Duration(arrow_schema::TimeUnit::Microsecond) => {
            let a = array.as_primitive::<DurationMicrosecondType>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        Duration(arrow_schema::TimeUnit::Nanosecond) => {
            let a = array.as_primitive::<DurationNanosecondType>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        Decimal64(_, _) => {
            let a = array.as_primitive::<Decimal64Type>();
            Some(find_i64_extrema(a.values().as_ref(), a.nulls()))
        }
        UInt64 => {
            let a = array.as_primitive::<UInt64Type>();
            Some(find_u64_extrema(a.values().as_ref(), a.nulls()))
        }
        Float16 => {
            let a = array.as_primitive::<Float16Type>();
            let (mn, mx, _) = f16_extrema_and_nans(a.values().as_ref(), a.nulls(), false);
            Some((mn, mx))
        }
        Float32 => {
            let a = array.as_primitive::<Float32Type>();
            let (mn, mx, _) = f32_extrema_and_nans(a.values().as_ref(), a.nulls(), false);
            Some((mn, mx))
        }
        Float64 => {
            let a = array.as_primitive::<Float64Type>();
            let (mn, mx, _) = f64_extrema_and_nans(a.values().as_ref(), a.nulls(), false);
            Some((mn, mx))
        }
        _ => None,
    }
}

pub(super) fn find_i32_extrema(
    values: &[i32],
    nulls: Option<&NullBuffer>,
) -> (Option<usize>, Option<usize>) {
    if values.is_empty() || nulls.is_some_and(|n| n.null_count() == values.len()) {
        return (None, None);
    }
    let null_bits = validity_bytes_and_offset(nulls);
    #[cfg(target_arch = "x86_64")]
    match x86_tier() {
        // SAFETY: `x86_tier()` verified AVX-512F+BW support.
        X86SimdTier::Avx512 => unsafe { simd_x86::i32_extrema_avx512(values, null_bits) },
        // SAFETY: `x86_tier()` verified AVX2 support.
        X86SimdTier::Avx2 => unsafe { simd_x86::i32_extrema_avx2(values, null_bits) },
        X86SimdTier::Scalar => scan_i32_range_scalar(values, null_bits),
    }
    #[cfg(not(target_arch = "x86_64"))]
    scan_i32_range_scalar(values, null_bits)
}

pub(super) fn find_u32_extrema(
    values: &[u32],
    nulls: Option<&NullBuffer>,
) -> (Option<usize>, Option<usize>) {
    if values.is_empty() || nulls.is_some_and(|n| n.null_count() == values.len()) {
        return (None, None);
    }
    let null_bits = validity_bytes_and_offset(nulls);
    #[cfg(target_arch = "x86_64")]
    match x86_tier() {
        // SAFETY: `x86_tier()` verified AVX-512F+BW support.
        X86SimdTier::Avx512 => unsafe { simd_x86::u32_extrema_avx512(values, null_bits) },
        // SAFETY: `x86_tier()` verified AVX2 support.
        X86SimdTier::Avx2 => unsafe { simd_x86::u32_extrema_avx2(values, null_bits) },
        X86SimdTier::Scalar => scan_u32_range_scalar(values, null_bits),
    }
    #[cfg(not(target_arch = "x86_64"))]
    scan_u32_range_scalar(values, null_bits)
}

pub(super) fn find_i64_extrema(
    values: &[i64],
    nulls: Option<&NullBuffer>,
) -> (Option<usize>, Option<usize>) {
    if values.is_empty() || nulls.is_some_and(|n| n.null_count() == values.len()) {
        return (None, None);
    }
    let null_bits = validity_bytes_and_offset(nulls);
    #[cfg(target_arch = "x86_64")]
    match x86_tier() {
        // SAFETY: `x86_tier()` verified AVX-512F+BW support.
        X86SimdTier::Avx512 => unsafe { simd_x86::i64_extrema_avx512(values, null_bits) },
        // SAFETY: `x86_tier()` verified AVX2 support.
        X86SimdTier::Avx2 => unsafe { simd_x86::i64_extrema_avx2(values, null_bits) },
        X86SimdTier::Scalar => scan_i64_range_scalar(values, null_bits),
    }
    #[cfg(not(target_arch = "x86_64"))]
    scan_i64_range_scalar(values, null_bits)
}

pub(super) fn find_u64_extrema(
    values: &[u64],
    nulls: Option<&NullBuffer>,
) -> (Option<usize>, Option<usize>) {
    if values.is_empty() || nulls.is_some_and(|n| n.null_count() == values.len()) {
        return (None, None);
    }
    let null_bits = validity_bytes_and_offset(nulls);
    #[cfg(target_arch = "x86_64")]
    match x86_tier() {
        // SAFETY: `x86_tier()` verified AVX-512F+BW support.
        X86SimdTier::Avx512 => unsafe { simd_x86::u64_extrema_avx512(values, null_bits) },
        // SAFETY: `x86_tier()` verified AVX2 support.
        X86SimdTier::Avx2 => unsafe { simd_x86::u64_extrema_avx2(values, null_bits) },
        X86SimdTier::Scalar => scan_u64_range_scalar(values, null_bits),
    }
    #[cfg(not(target_arch = "x86_64"))]
    scan_u64_range_scalar(values, null_bits)
}

#[allow(dead_code)]
fn scan_i32_range_scalar(
    values: &[i32],
    nulls: Option<(&[u8], usize)>,
) -> (Option<usize>, Option<usize>) {
    let (mut mn, mut mx) = (None, None);
    match nulls {
        None => scan_int_scalar_tail(values, 0, None, &mut mn, &mut mx),
        Some((bitmap, bit_offset)) => {
            let mut pos = 0;
            while pos < values.len() {
                let chunk = (values.len() - pos).min(64);
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                if w != 0 {
                    scan_int_scalar_tail(&values[pos..pos + chunk], pos, Some(w), &mut mn, &mut mx);
                }
                pos += chunk;
            }
        }
    }
    (mn.map(|(_, i)| i), mx.map(|(_, i)| i))
}

#[allow(dead_code)]
fn scan_u32_range_scalar(
    values: &[u32],
    nulls: Option<(&[u8], usize)>,
) -> (Option<usize>, Option<usize>) {
    let (mut mn, mut mx) = (None, None);
    match nulls {
        None => scan_int_scalar_tail(values, 0, None, &mut mn, &mut mx),
        Some((bitmap, bit_offset)) => {
            let mut pos = 0;
            while pos < values.len() {
                let chunk = (values.len() - pos).min(64);
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                if w != 0 {
                    scan_int_scalar_tail(&values[pos..pos + chunk], pos, Some(w), &mut mn, &mut mx);
                }
                pos += chunk;
            }
        }
    }
    (mn.map(|(_, i)| i), mx.map(|(_, i)| i))
}

#[allow(dead_code)]
fn scan_u64_range_scalar(
    values: &[u64],
    nulls: Option<(&[u8], usize)>,
) -> (Option<usize>, Option<usize>) {
    let (mut mn, mut mx) = (None, None);
    match nulls {
        None => scan_int_scalar_tail(values, 0, None, &mut mn, &mut mx),
        Some((bitmap, bit_offset)) => {
            let mut pos = 0;
            while pos < values.len() {
                let chunk = (values.len() - pos).min(64);
                let w = read_validity_u64(bitmap, bit_offset + pos, chunk);
                if w != 0 {
                    scan_int_scalar_tail(&values[pos..pos + chunk], pos, Some(w), &mut mn, &mut mx);
                }
                pos += chunk;
            }
        }
    }
    (mn.map(|(_, i)| i), mx.map(|(_, i)| i))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{
        Array, ArrayRef, BooleanArray, Decimal32Array, Decimal64Array, Float16Array, Float32Array,
        Float64Array, Int32Array, Int64Array, UInt32Array, UInt64Array,
    };
    use arrow_buffer::{BooleanBuffer, NullBuffer};
    use arrow_schema::{DataType, Field};

    use crate::{
        ARROW_EXT_NAME_KEY,
        bfloat16::{BFLOAT16_EXT_NAME, BFloat16Array},
        stats::{
            NanCounts, StatisticsAccumulator, count_nans_signed, find_min_max, find_min_max_indices,
        },
    };

    fn make_sliced_nulls(len: usize, null_every: usize, slice_offset: usize) -> NullBuffer {
        let total = len + slice_offset;
        let bits: Vec<bool> = (0..total)
            .map(|i| i < slice_offset || !(i - slice_offset).is_multiple_of(null_every))
            .collect();
        BooleanBuffer::from(bits).slice(slice_offset, len).into()
    }

    #[test]
    fn test_signed_zero_all_simd_tiers_and_bit_offsets() {
        for len in [
            1usize, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 513,
        ] {
            // [-0.0, 0.0, -0.0, ...] for len >= 2; [-0.0] for len == 1
            let f32_vals: Vec<f32> = (0..len)
                .map(|i| if i % 2 == 0 { -0.0 } else { 0.0 })
                .collect();
            let arr: ArrayRef = Arc::new(Float32Array::from(f32_vals.clone()));
            let (mn, mx) = find_min_max(&arr).unwrap();
            assert_eq!(mn.unwrap().to_string(), "-0.0", "f32 min len={len}");
            assert_eq!(
                mx.unwrap().to_string(),
                if len == 1 { "-0.0" } else { "0.0" },
                "f32 max len={len}"
            );

            // f16 / bf16 single-pass values_and_nans
            let (mn16, mx16, nans16) = super::f16_values_and_nans(
                &f32_vals
                    .iter()
                    .map(|&v| half::f16::from_f32(v))
                    .collect::<Vec<_>>(),
                None,
            );
            assert_eq!(mn16.unwrap().to_bits(), 0x8000, "f16 min len={len}");
            assert_eq!(
                mx16.unwrap().to_bits(),
                if len == 1 { 0x8000 } else { 0x0000 },
                "f16 max len={len}"
            );
            assert_eq!(nans16.total, 0);

            let raw: Vec<u8> = f32_vals
                .iter()
                .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                .collect();
            let (mnbf, mxbf, nansbf) = super::bf16_values_and_nans(&raw, None);
            assert_eq!(mnbf.unwrap().to_bits(), 0x8000, "bf16 min len={len}");
            assert_eq!(
                mxbf.unwrap().to_bits(),
                if len == 1 { 0x8000 } else { 0x0000 },
                "bf16 max len={len}"
            );
            assert_eq!(nansbf.total, 0);

            // f64 with sliced nulls across bit offsets 0..17
            if len >= 2 {
                for off in [0usize, 1, 3, 7, 13, 19] {
                    let f64_vals: Vec<f64> = (0..len)
                        .map(|i| match i % 5 {
                            0 => 0.0,
                            1 => -0.0,
                            2 => f64::NAN,
                            3 => -f64::NAN,
                            _ => 0.0,
                        })
                        .collect();
                    let nb = make_sliced_nulls(len, 4, off);
                    let (mn64, mx64, nc) = super::f64_values_and_nans(&f64_vals, Some(&nb));
                    assert!(mn64.is_some());
                    assert!(mx64.is_some());
                    // Compare against scalar oracle
                    let (mut s_mn, mut s_mx, mut s_nc) = (None, None, super::NanCounts::default());
                    for (i, &v) in f64_vals.iter().enumerate() {
                        if nb.is_valid(i) {
                            if v.is_nan() {
                                s_nc.total += 1;
                                s_nc.negative += u64::from(v.is_sign_negative());
                            } else {
                                s_mn = Some(match s_mn {
                                    None => v,
                                    Some(c) if v.total_cmp(&c) == std::cmp::Ordering::Less => v,
                                    Some(c) => c,
                                });
                                s_mx = Some(match s_mx {
                                    None => v,
                                    Some(c) if v.total_cmp(&c) == std::cmp::Ordering::Greater => v,
                                    Some(c) => c,
                                });
                            }
                        }
                    }
                    assert_eq!(
                        mn64.map(f64::to_bits),
                        s_mn.map(f64::to_bits),
                        "f64 min len={len} off={off}"
                    );
                    assert_eq!(
                        mx64.map(f64::to_bits),
                        s_mx.map(f64::to_bits),
                        "f64 max len={len} off={off}"
                    );
                    assert_eq!(nc, s_nc, "f64 nans len={len} off={off}");
                }
            }
        }
    }

    #[test]
    fn test_integer_extremes_and_sentinels_across_block_boundaries() {
        for len in [65usize, 129, 255, 256, 257, 520] {
            let mut i32_v = vec![0i32; len];
            i32_v[len - 1] = i32::MIN;
            i32_v[len - 2] = i32::MAX;
            let arr: ArrayRef = Arc::new(Int32Array::from(i32_v));
            assert_eq!(
                find_min_max_indices(&arr).unwrap(),
                (Some(len - 1), Some(len - 2)),
                "i32 len={len}"
            );

            let mut u32_v = vec![100u32; len];
            let mid = len / 2;
            u32_v[mid] = 0;
            u32_v[len - 1] = u32::MAX;
            let arr: ArrayRef = Arc::new(UInt32Array::from(u32_v));
            assert_eq!(
                find_min_max_indices(&arr).unwrap(),
                (Some(mid), Some(len - 1)),
                "u32 len={len}"
            );

            let mut i64_v = vec![5i64; len];
            i64_v[len - 1] = i64::MIN;
            i64_v[len - 2] = i64::MAX;
            let arr: ArrayRef = Arc::new(Int64Array::from(i64_v));
            assert_eq!(
                find_min_max_indices(&arr).unwrap(),
                (Some(len - 1), Some(len - 2)),
                "i64 len={len}"
            );

            let mut u64_v = vec![5u64; len];
            u64_v[len - 1] = u64::MAX;
            u64_v[len - 2] = 0;
            let arr: ArrayRef = Arc::new(UInt64Array::from(u64_v));
            assert_eq!(
                find_min_max_indices(&arr).unwrap(),
                (Some(len - 2), Some(len - 1)),
                "u64 len={len}"
            );
        }

        // Verify Decimal32 and Decimal64 dispatch cleanly without panic.
        let d32: ArrayRef = Arc::new(
            Decimal32Array::from(vec![Some(100), None, Some(-250)])
                .with_precision_and_scale(9, 2)
                .unwrap(),
        );
        assert_eq!(find_min_max_indices(&d32).unwrap(), (Some(2), Some(0)));
        let d64: ArrayRef = Arc::new(
            Decimal64Array::from(vec![Some(100), None, Some(500)])
                .with_precision_and_scale(18, 4)
                .unwrap(),
        );
        assert_eq!(find_min_max_indices(&d64).unwrap(), (Some(0), Some(2)));
    }

    #[test]
    fn test_f16_and_bf16_signed_nans_and_nulls() {
        let f16_arr: ArrayRef = Arc::new(Float16Array::from(vec![
            Some(half::f16::from_f32(-1.5)),
            Some(half::f16::NAN),
            Some(-half::f16::NAN),
            None,
            Some(half::f16::from_f32(2.5)),
            Some(-half::f16::from_bits(0x7E01)), // negative sNaN
            Some(half::f16::from_bits(0x7E01)),  // positive sNaN
        ]));
        let (mn, mx) = find_min_max_indices(&f16_arr).unwrap();
        assert_eq!(mn, Some(0));
        assert_eq!(mx, Some(4));
        let nc = count_nans_signed(&f16_arr);
        assert_eq!(nc.total, 4);
        assert_eq!(nc.negative, 2);

        let bf_field = Field::new("x", DataType::FixedSizeBinary(2), true).with_metadata(
            [(
                ARROW_EXT_NAME_KEY.to_string(),
                BFLOAT16_EXT_NAME.to_string(),
            )]
            .into(),
        );
        let bf_arr: ArrayRef = Arc::new(
            BFloat16Array::from_iter([
                Some(half::bf16::from_f32(-3.0)),
                Some(half::bf16::NAN),
                Some(-half::bf16::NAN),
                None,
                Some(half::bf16::from_f32(4.0)),
            ])
            .into_inner(),
        );
        let mut acc = StatisticsAccumulator::new_for_field(&bf_field);
        acc.update_for_field(&bf_arr, &bf_field).unwrap();
        let st = acc.finish();
        assert_eq!(st.nan_count, Some(2));
        assert_eq!(st.negative_nan_count, Some(1));
        assert_eq!(st.null_count, 1);
        assert!(st.min.is_some() && st.max.is_some());
    }

    #[test]
    fn test_boolean_word_scan_early_exit_and_sliced_offsets() {
        for off in [0usize, 1, 7, 15, 63] {
            let vals: Vec<bool> = (0..200).map(|i| i == 195 || i == 10).collect();
            let nulls = make_sliced_nulls(200, 13, off);
            let expected_min = (0..200).find(|&i| nulls.is_valid(i) && !vals[i]);
            let expected_max = (0..200).find(|&i| nulls.is_valid(i) && vals[i]);
            let arr: ArrayRef = Arc::new(BooleanArray::new(vals.into(), Some(nulls)));
            let (mn, mx) = find_min_max_indices(&arr).unwrap();
            assert_eq!(
                mn,
                expected_min,
                "bool min off={off} is_valid0={}",
                arr.nulls().unwrap().is_valid(0)
            );
            assert_eq!(mx, expected_max, "bool max off={off}");
        }

        // All true with nulls
        let vals = vec![true; 130];
        let nulls = make_sliced_nulls(130, 5, 3);
        let first_valid = (0..130).find(|&i| nulls.is_valid(i));
        let arr: ArrayRef = Arc::new(BooleanArray::new(vals.into(), Some(nulls)));
        let (mn, mx) = find_min_max_indices(&arr).unwrap();
        assert_eq!(mn, first_valid);
        assert_eq!(mx, first_valid);

        // All false with nulls
        let vals = vec![false; 130];
        let nulls = make_sliced_nulls(130, 5, 3);
        let first_valid = (0..130).find(|&i| nulls.is_valid(i));
        let arr: ArrayRef = Arc::new(BooleanArray::new(vals.into(), Some(nulls)));
        let (mn, mx) = find_min_max_indices(&arr).unwrap();
        assert_eq!(mn, first_valid);
        assert_eq!(mx, first_valid);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_avx2_kernels_directly_against_scalar_oracle() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let len = 317usize;
        let nb = make_sliced_nulls(len, 5, 11);
        let null_bits = super::validity_bytes_and_offset(Some(&nb));

        // f32 AVX2 direct vs scalar
        let f32_v: Vec<f32> = (0..len)
            .map(|i| match i % 11 {
                0 => f32::NAN,
                1 => -f32::NAN,
                2 => f32::NEG_INFINITY,
                3 => f32::INFINITY,
                _ => ((i as i32 % 97) as f32 - 48.0) * 0.25,
            })
            .collect();
        // SAFETY: AVX2 feature check above verified AVX2 support.
        let (a_mn, a_mx, a_nc) =
            unsafe { super::simd_x86::f32_extrema_avx2(&f32_v, null_bits, true) };
        let (s_mn, s_mx, s_nc) = super::scan_f32_range_scalar(&f32_v, null_bits, true);
        assert_eq!((a_mn, a_mx, a_nc), (s_mn, s_mx, s_nc));

        // f64 AVX2 direct vs scalar
        let f64_v: Vec<f64> = (0..len)
            .map(|i| match i % 13 {
                0 => f64::NAN,
                1 => -f64::NAN,
                2 => f64::NEG_INFINITY,
                3 => f64::INFINITY,
                _ => ((i as i64 % 97) as f64 - 48.0) * 0.25,
            })
            .collect();
        // SAFETY: AVX2 feature check above verified AVX2 support.
        let (a_mn, a_mx, a_nc) =
            unsafe { super::simd_x86::f64_extrema_avx2(&f64_v, null_bits, true) };
        let (s_mn, s_mx, s_nc) = super::scan_f64_range_scalar(&f64_v, null_bits, true);
        assert_eq!((a_mn, a_mx, a_nc), (s_mn, s_mx, s_nc));

        // f16 / u16 AVX2 direct vs scalar
        let u16_v: Vec<u16> = (0..len)
            .map(|i| match i % 9 {
                0 => 0x7E00, // +qNaN
                1 => 0xFE00, // -qNaN
                2 => 0xFC00, // -inf
                3 => 0x7C00, // +inf
                4 => 0x8000, // -0.0
                5 => 0x0000, // +0.0
                _ => ((i * 37) % 1000) as u16,
            })
            .collect();
        // SAFETY: AVX2 feature check above verified AVX2 support.
        let (a_mn, a_mx, a_nc) =
            unsafe { super::simd_x86::u16_float_extrema_avx2(&u16_v, 0x7C00, null_bits, true) };
        let (s_mn, s_mx, s_nc) =
            super::scan_u16_float_range_scalar(&u16_v, 0x7C00, null_bits, true);
        assert_eq!((a_mn, a_mx, a_nc), (s_mn, s_mx, s_nc));

        // i32 / u32 / i64 / u64 AVX2 direct vs scalar
        let i32_v: Vec<i32> = (0..len).map(|i| ((i as i32 * 17) - 2500) ^ 0x55).collect();
        assert_eq!(
            // SAFETY: AVX2 feature check above verified AVX2 support.
            unsafe { super::simd_x86::i32_extrema_avx2(&i32_v, null_bits) },
            super::scan_i32_range_scalar(&i32_v, null_bits)
        );
        let u32_v: Vec<u32> = (0..len)
            .map(|i| (i as u32).wrapping_mul(2654435761) ^ 0x8000_0001)
            .collect();
        assert_eq!(
            // SAFETY: AVX2 feature check above verified AVX2 support.
            unsafe { super::simd_x86::u32_extrema_avx2(&u32_v, null_bits) },
            super::scan_u32_range_scalar(&u32_v, null_bits)
        );
        let i64_v: Vec<i64> = (0..len)
            .map(|i| (i as i64 - 160).wrapping_mul(1_000_000_007))
            .collect();
        assert_eq!(
            // SAFETY: AVX2 feature check above verified AVX2 support.
            unsafe { super::simd_x86::i64_extrema_avx2(&i64_v, null_bits) },
            super::scan_i64_range_scalar(&i64_v, null_bits)
        );
        let u64_v: Vec<u64> = (0..len)
            .map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .collect();
        assert_eq!(
            // SAFETY: AVX2 feature check above verified AVX2 support.
            unsafe { super::simd_x86::u64_extrema_avx2(&u64_v, null_bits) },
            super::scan_u64_range_scalar(&u64_v, null_bits)
        );
    }

    #[test]
    fn test_small_int_extrema_dispatch_regression() {
        use arrow_array::{Int8Array, Int16Array, UInt8Array, UInt16Array};

        for (array, expected_min) in [
            (
                Arc::new(Int8Array::from(vec![Some(3), Some(-1), Some(2)])) as ArrayRef,
                1usize,
            ),
            (
                Arc::new(Int16Array::from(vec![Some(3), None, Some(-1), Some(2)])),
                2usize,
            ),
            (
                Arc::new(UInt8Array::from(vec![Some(3), Some(1), Some(2)])),
                1usize,
            ),
            (
                Arc::new(UInt16Array::from(vec![Some(3), None, Some(1), Some(2)])),
                2usize,
            ),
        ] {
            let mut acc = StatisticsAccumulator::new(array.data_type());
            acc.update(&array).unwrap();
            let stats = acc.finish();
            assert!(stats.min.is_some() && stats.max.is_some());
            let (mn, mx) = find_min_max_indices(&array).unwrap();
            assert_eq!(mn, Some(expected_min));
            assert_eq!(mx, Some(0));
        }
    }

    #[test]
    fn test_all_nan_dense_blocks_and_nullable_wide_spans() {
        // All-NaN dense blocks must not panic and must report exact signed NaN counts.
        let f32s: ArrayRef = Arc::new(Float32Array::from(vec![f32::NAN; 64]));
        let c32 = count_nans_signed(&f32s);
        assert_eq!((c32.total, c32.negative), (64, 0));
        assert_eq!(find_min_max_indices(&f32s).unwrap(), (None, None));

        let f64s: ArrayRef = Arc::new(Float64Array::from(vec![-f64::NAN; 32]));
        let c64 = count_nans_signed(&f64s);
        assert_eq!((c64.total, c64.negative), (32, 32));
        assert_eq!(find_min_max_indices(&f64s).unwrap(), (None, None));

        // Nullable 256-element f32 and 128-element f64 spans with unique extrema beyond lane 64/32.
        let f32_null: ArrayRef = Arc::new(Float32Array::from(
            (0..256)
                .map(|i| match i {
                    1 => None,
                    200 => Some(-9.0),
                    210 => Some(9.0),
                    _ => Some(1.0),
                })
                .collect::<Vec<_>>(),
        ));
        assert_eq!(count_nans_signed(&f32_null), NanCounts::default());
        assert_eq!(
            find_min_max_indices(&f32_null).unwrap(),
            (Some(200), Some(210))
        );

        let f64_null: ArrayRef = Arc::new(Float64Array::from(
            (0..128)
                .map(|i| match i {
                    1 => None,
                    100 => Some(-7.0),
                    110 => Some(7.0),
                    _ => Some(1.0),
                })
                .collect::<Vec<_>>(),
        ));
        assert_eq!(count_nans_signed(&f64_null), NanCounts::default());
        assert_eq!(
            find_min_max_indices(&f64_null).unwrap(),
            (Some(100), Some(110))
        );
    }

    #[test]
    fn test_signed_zero_max_preserves_positive_zero_across_tiers() {
        let mut f32_vals = vec![-0.0_f32; 256];
        f32_vals[0] = 0.0;
        let f32_arr: ArrayRef = Arc::new(Float32Array::from(f32_vals.clone()));
        let (mn32, mx32) = find_min_max_indices(&f32_arr).unwrap();
        assert_eq!(mn32, Some(1));
        assert_eq!(mx32, Some(0));
        let mut acc32 = StatisticsAccumulator::new(&DataType::Float32);
        acc32.update(&f32_arr).unwrap();
        let st32 = acc32.finish();
        assert_eq!(st32.min.unwrap().to_string(), "-0.0");
        assert_eq!(st32.max.unwrap().to_string(), "0.0");

        let mut f64_vals = vec![-0.0_f64; 128];
        f64_vals[0] = 0.0;
        let f64_arr: ArrayRef = Arc::new(Float64Array::from(f64_vals.clone()));
        let (mn64, mx64) = find_min_max_indices(&f64_arr).unwrap();
        assert_eq!(mn64, Some(1));
        assert_eq!(mx64, Some(0));

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // Finite + NaN dense block under AVX2 must not panic.
                let mut v32 = vec![1.0_f32; 32];
                v32[0] = f32::NAN;
                // SAFETY: AVX2 feature check above verified AVX2 support.
                let (mn, mx, nc) = unsafe { super::simd_x86::f32_extrema_avx2(&v32, None, true) };
                assert_eq!(mn.map(|(v, _)| v), Some(1.0));
                assert_eq!(mx.map(|(v, _)| v), Some(1.0));
                assert_eq!(nc.total, 1);

                // Mixed +0.0 followed by -0.0 under AVX2 must return +0.0 at index 0.
                let mut z32 = vec![-0.0_f32; 32];
                z32[0] = 0.0;
                // SAFETY: AVX2 feature check above verified AVX2 support.
                let (_, mx_z32, _) = unsafe { super::simd_x86::f32_extrema_avx2(&z32, None, true) };
                assert_eq!(mx_z32.map(|(v, i)| (v.to_bits(), i)), Some((0, 0)));

                let mut v64 = vec![1.0_f64; 32];
                v64[0] = f64::NAN;
                // SAFETY: AVX2 feature check above verified AVX2 support.
                let (mn64, mx64, nc64) =
                    unsafe { super::simd_x86::f64_extrema_avx2(&v64, None, true) };
                assert_eq!(mn64.map(|(v, _)| v), Some(1.0));
                assert_eq!(mx64.map(|(v, _)| v), Some(1.0));
                assert_eq!(nc64.total, 1);

                let mut z64 = vec![-0.0_f64; 32];
                z64[0] = 0.0;
                // SAFETY: AVX2 feature check above verified AVX2 support.
                let (_, mx_z64, _) = unsafe { super::simd_x86::f64_extrema_avx2(&z64, None, true) };
                assert_eq!(mx_z64.map(|(v, i)| (v.to_bits(), i)), Some((0, 0)));
            }
        }
    }
}
