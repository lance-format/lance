// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use std::arch::aarch64::{
    uint32x4_t, vandq_u32, vld1q_u8, vminvq_u32, vreinterpretq_u32_u8, vtstq_u32,
};
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
use std::arch::x86_64::{
    _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_setzero_si256,
    _mm256_testz_si256,
};
use std::ops::ControlFlow;

use arrow_array::{Array, ArrayRef, cast::AsArray, types};
use arrow_schema::{DataType, TimeUnit};
use datafusion_common::ScalarValue;
use lance_core::utils::bloomfilter::as_bytes::AsBytes;
use lance_core::{Error, Result};
use smallvec::SmallVec;
use twox_hash::XxHash64;

use super::BloomFilterStatistics;
use crate::scalar::BloomFilterQuery;

/// Bound scratch memory even when a query supplies a very large IN list.
pub(super) const MAX_CACHED_IN_VALUES: usize = 256;
type InHashes = SmallVec<[Option<u64>; 4]>;

/// Salt constants defined by the Apache Parquet Split-Block Bloom Filter specification.
/// Identical to `lance_core::utils::bloomfilter::sbbf::SALT`.
const SBBF_SALT: [u32; 8] = [
    0x47b6137b_u32,
    0x44974d91_u32,
    0x8824ad5b_u32,
    0xa2b7289d_u32,
    0x705495c7_u32,
    0x2df1424b_u32,
    0x9efc4947_u32,
    0x5c6bfb31_u32,
];

/// Map a 64-bit xxHash64 digest to a 256-bit block index in `0..num_blocks`,
/// matching `Sbbf::hash_to_block_index`.
#[inline]
pub(super) fn block_index_for_hash(hash: u64, num_blocks: usize) -> usize {
    (((hash >> 32).saturating_mul(num_blocks as u64)) >> 32) as usize
}

/// Compute the 8 single-bit word masks for a 256-bit Split-Block Bloom Filter block,
/// matching `Block::mask`.
#[inline]
pub(super) fn block_mask_words(hash_lo: u32) -> [u32; 8] {
    let mut result = [0_u32; 8];
    for i in 0..8 {
        let y = hash_lo.wrapping_mul(SBBF_SALT[i]) >> 27;
        result[i] = 1_u32 << y;
    }
    result
}

/// Scalar reference check: returns `true` iff `(word & m) != 0` for all 8 little-endian `u32`
/// words in the first 32 bytes of `block`.
#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
#[inline]
fn block_bytes_match_mask_scalar(block: &[u8], mask: &[u32; 8]) -> bool {
    debug_assert!(block.len() >= 32);
    for (i, &m) in mask.iter().enumerate() {
        let off = i * 4;
        let word = u32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        if (word & m) == 0 {
            return false;
        }
    }
    true
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
fn load_mask_neon(mask: &[u32; 8]) -> (uint32x4_t, uint32x4_t) {
    // SAFETY: `mask` has 8 `u32` values (32 bytes); `vld1q_u8` permits unaligned loads.
    unsafe {
        let ptr = mask.as_ptr().cast::<u8>();
        let m0 = vreinterpretq_u32_u8(vld1q_u8(ptr));
        let m1 = vreinterpretq_u32_u8(vld1q_u8(ptr.add(16)));
        (m0, m1)
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
unsafe fn block_matches_neon_preloaded(ptr: *const u8, m0: uint32x4_t, m1: uint32x4_t) -> bool {
    // SAFETY: caller guarantees at least 32 readable bytes at `ptr`.
    // `vld1q_u8` permits arbitrary byte alignment, and `vtstq_u32` yields all-1s iff
    // `(word & mask) != 0`, matching `block_bytes_match_mask_scalar` for every `u32` mask
    // including single-bit, multi-bit, and zero masks.
    unsafe {
        let lo = vreinterpretq_u32_u8(vld1q_u8(ptr));
        let hi = vreinterpretq_u32_u8(vld1q_u8(ptr.add(16)));
        let nz0 = vtstq_u32(lo, m0);
        let nz1 = vtstq_u32(hi, m1);
        vminvq_u32(vandq_u32(nz0, nz1)) != 0
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2")]
unsafe fn block_bytes_match_mask_avx2(block: &[u8], mask: &[u32; 8]) -> bool {
    // SAFETY: caller guarantees AVX2 support and `block.len() >= 32`.
    // `_mm256_loadu_si256` allows unaligned loads. Checking `testz(cmpeq(block & mask, 0))`
    // returns true iff `(word & mask) != 0` in all 8 lanes, matching the scalar oracle for
    // single-bit, multi-bit, and zero masks.
    unsafe {
        let blk = _mm256_loadu_si256(block.as_ptr().cast());
        let msk = _mm256_loadu_si256(mask.as_ptr().cast());
        let zero = _mm256_setzero_si256();
        let any_zero = _mm256_cmpeq_epi32(_mm256_and_si256(blk, msk), zero);
        _mm256_testz_si256(any_zero, any_zero) != 0
    }
}

/// Check a single 32-byte little-endian SBBF block against a precomputed 8-word mask.
#[inline]
pub(super) fn block_bytes_match_mask(block: &[u8], mask: &[u32; 8]) -> bool {
    assert!(
        block.len() >= 32,
        "SBBF block must be at least 32 bytes, got {}",
        block.len()
    );
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        let (m0, m1) = load_mask_neon(mask);
        // SAFETY: asserted `block.len() >= 32` above.
        unsafe { block_matches_neon_preloaded(block.as_ptr(), m0, m1) }
    }
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: checked `is_x86_feature_detected!("avx2")` and `block.len() >= 32`.
            return unsafe { block_bytes_match_mask_avx2(block, mask) };
        }
        block_bytes_match_mask_scalar(block, mask)
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_endian = "little"),
        all(target_arch = "x86_64", target_endian = "little"),
    )))]
    {
        block_bytes_match_mask_scalar(block, mask)
    }
}

/// Probe a raw serialized row-major SBBF bitset (`num_blocks * 32` bytes) directly in-place
/// without allocating a `Vec<Block>`.
#[inline]
pub(super) fn check_raw_filter_hash(raw_filter: &[u8], hash: u64) -> bool {
    let num_blocks = raw_filter.len() / 32;
    debug_assert!(num_blocks > 0 && raw_filter.len().is_multiple_of(32));
    let block_idx = block_index_for_hash(hash, num_blocks);
    let mask = block_mask_words(hash as u32);
    let off = block_idx * 32;
    block_bytes_match_mask(&raw_filter[off..off + 32], &mask)
}

/// Probe a contiguous transposed block slice (`num_zones * 32` bytes) for one or more
/// 8-word masks, OR-ing matching zone bits into `matched` (a bitset of `num_zones.div_ceil(8)` bytes).
#[inline]
pub(super) fn probe_transposed_slice(
    slice_bytes: &[u8],
    num_zones: usize,
    masks: &[[u32; 8]],
    matched: &mut [u8],
) {
    assert!(
        num_zones <= slice_bytes.len() / 32,
        "transposed slice holds {} zones, need {num_zones}",
        slice_bytes.len() / 32
    );
    assert!(
        matched.len() >= num_zones.div_ceil(8),
        "matched bitmap too short: {} < {}",
        matched.len(),
        num_zones.div_ceil(8)
    );
    if num_zones == 0 || masks.is_empty() {
        return;
    }

    let full_bytes = num_zones / 8;
    let rem_start = full_bytes * 8;

    if masks.len() == 1 {
        let mask = masks[0];
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            let (m0, m1) = load_mask_neon(&mask);
            let base_ptr = slice_bytes.as_ptr();
            // SAFETY: asserted `slice_bytes.len() >= num_zones * 32`, so every
            // zone index `< num_zones` has 32 readable bytes at `base_ptr.add(z * 32)`.
            unsafe {
                for (byte_idx, dst) in matched.iter_mut().take(full_bytes).enumerate() {
                    let mut acc = 0_u8;
                    let group_ptr = base_ptr.add(byte_idx * 8 * 32);
                    for bit in 0..8 {
                        if block_matches_neon_preloaded(group_ptr.add(bit * 32), m0, m1) {
                            acc |= 1_u8 << bit;
                        }
                    }
                    if acc != 0 {
                        *dst |= acc;
                    }
                }
                if rem_start < num_zones {
                    let mut acc = 0_u8;
                    for z in rem_start..num_zones {
                        if block_matches_neon_preloaded(base_ptr.add(z * 32), m0, m1) {
                            acc |= 1_u8 << (z - rem_start);
                        }
                    }
                    if acc != 0 {
                        matched[full_bytes] |= acc;
                    }
                }
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            for (byte_idx, dst) in matched.iter_mut().take(full_bytes).enumerate() {
                let mut acc = 0_u8;
                let base = byte_idx * 8;
                for bit in 0..8 {
                    let off = (base + bit) * 32;
                    if block_bytes_match_mask(&slice_bytes[off..off + 32], &mask) {
                        acc |= 1_u8 << bit;
                    }
                }
                if acc != 0 {
                    *dst |= acc;
                }
            }
            if rem_start < num_zones {
                let mut acc = 0_u8;
                for z in rem_start..num_zones {
                    let off = z * 32;
                    if block_bytes_match_mask(&slice_bytes[off..off + 32], &mask) {
                        acc |= 1_u8 << (z - rem_start);
                    }
                }
                if acc != 0 {
                    matched[full_bytes] |= acc;
                }
            }
        }
    } else {
        for (byte_idx, dst) in matched.iter_mut().take(full_bytes).enumerate() {
            let existing = *dst;
            if existing == 0xFF {
                continue;
            }
            let mut acc = 0_u8;
            let base = byte_idx * 8;
            for bit in 0..8 {
                let bit_mask = 1_u8 << bit;
                if (existing & bit_mask) != 0 {
                    continue;
                }
                let off = (base + bit) * 32;
                let blk = &slice_bytes[off..off + 32];
                if masks.iter().any(|mask| block_bytes_match_mask(blk, mask)) {
                    acc |= bit_mask;
                }
            }
            if acc != 0 {
                *dst = existing | acc;
            }
        }
        if rem_start < num_zones {
            let existing = matched[full_bytes];
            let mut acc = 0_u8;
            for z in rem_start..num_zones {
                let bit_mask = 1_u8 << (z - rem_start);
                if (existing & bit_mask) != 0 {
                    continue;
                }
                let off = z * 32;
                let blk = &slice_bytes[off..off + 32];
                if masks.iter().any(|mask| block_bytes_match_mask(blk, mask)) {
                    acc |= bit_mask;
                }
            }
            if acc != 0 {
                matched[full_bytes] = existing | acc;
            }
        }
    }
}

/// Hash a supported `ScalarValue` identically to `BloomFilterProbe`.
/// Returns `Ok(None)` when `target.is_null()`, `Ok(Some(hash))` for supported non-null values,
/// and `Err(InvalidInput)` for unsupported data types.
pub(super) fn hash_scalar_value(target: &ScalarValue) -> Result<Option<u64>> {
    if target.is_null() {
        return Ok(None);
    }
    let hash = match target {
        // Signed integers
        ScalarValue::Int8(Some(val)) => hash_value(val),
        ScalarValue::Int16(Some(val)) => hash_value(val),
        ScalarValue::Int32(Some(val)) => hash_value(val),
        ScalarValue::Int64(Some(val)) => hash_value(val),
        // Unsigned integers
        ScalarValue::UInt8(Some(val)) => hash_value(val),
        ScalarValue::UInt16(Some(val)) => hash_value(val),
        ScalarValue::UInt32(Some(val)) => hash_value(val),
        ScalarValue::UInt64(Some(val)) => hash_value(val),
        // Floating point
        ScalarValue::Float32(Some(val)) => hash_value(val),
        ScalarValue::Float64(Some(val)) => hash_value(val),
        // String types
        ScalarValue::Utf8(Some(val)) => hash_value(val.as_str()),
        ScalarValue::LargeUtf8(Some(val)) => hash_value(val.as_str()),
        // Binary types
        ScalarValue::Binary(Some(val)) => hash_value(val.as_slice()),
        ScalarValue::LargeBinary(Some(val)) => hash_value(val.as_slice()),
        // Date and time types
        ScalarValue::Date32(Some(val)) => hash_value(val),
        ScalarValue::Date64(Some(val)) => hash_value(val),
        ScalarValue::Time32Second(Some(val)) => hash_value(val),
        ScalarValue::Time32Millisecond(Some(val)) => hash_value(val),
        ScalarValue::Time64Microsecond(Some(val)) => hash_value(val),
        ScalarValue::Time64Nanosecond(Some(val)) => hash_value(val),
        ScalarValue::TimestampSecond(Some(val), _) => hash_value(val),
        ScalarValue::TimestampMillisecond(Some(val), _) => hash_value(val),
        ScalarValue::TimestampMicrosecond(Some(val), _) => hash_value(val),
        ScalarValue::TimestampNanosecond(Some(val), _) => hash_value(val),
        _ => {
            return Err(Error::invalid_input_source(
                format!("Unsupported data type in bloom filter query: {target:?}").into(),
            ));
        }
    };
    Ok(Some(hash))
}

/// Whether an Arrow `DataType` is directly hashable for `IsIn` queries (cannot produce
/// an unsupported-type error regardless of value order or zone nulls).
pub(super) fn is_supported_in_data_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(TimeUnit::Second | TimeUnit::Millisecond)
            | DataType::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
            | DataType::Timestamp(
                TimeUnit::Second
                    | TimeUnit::Millisecond
                    | TimeUnit::Microsecond
                    | TimeUnit::Nanosecond,
                _
            )
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Binary
            | DataType::LargeBinary
    )
}

/// Visit each element of a supported `IsIn` array in encounter order, computing its
/// xxHash64 on demand (`None` for nulls, `Some(hash)` for non-nulls) and stopping
/// immediately if `on_item` returns `ControlFlow::Break(())`.
///
/// Callers MUST verify `is_supported_in_data_type(values.data_type())` first.
pub(super) fn for_each_supported_in_item(
    values: &ArrayRef,
    mut on_item: impl FnMut(Option<u64>) -> ControlFlow<()>,
) {
    debug_assert!(is_supported_in_data_type(values.data_type()));

    macro_rules! visit_values {
        ($array:expr, $hash:expr) => {
            for val in $array.iter() {
                let item = val.map($hash);
                if on_item(item).is_break() {
                    return;
                }
            }
        };
    }
    macro_rules! visit_primitive {
        ($ty:ty) => {
            visit_values!(values.as_primitive::<$ty>(), |v| hash_value(&v))
        };
    }

    match values.data_type() {
        DataType::Int8 => visit_primitive!(types::Int8Type),
        DataType::Int16 => visit_primitive!(types::Int16Type),
        DataType::Int32 => visit_primitive!(types::Int32Type),
        DataType::Int64 => visit_primitive!(types::Int64Type),
        DataType::UInt8 => visit_primitive!(types::UInt8Type),
        DataType::UInt16 => visit_primitive!(types::UInt16Type),
        DataType::UInt32 => visit_primitive!(types::UInt32Type),
        DataType::UInt64 => visit_primitive!(types::UInt64Type),
        DataType::Float32 => visit_primitive!(types::Float32Type),
        DataType::Float64 => visit_primitive!(types::Float64Type),
        DataType::Date32 => visit_primitive!(types::Date32Type),
        DataType::Date64 => visit_primitive!(types::Date64Type),
        DataType::Time32(TimeUnit::Second) => visit_primitive!(types::Time32SecondType),
        DataType::Time32(TimeUnit::Millisecond) => visit_primitive!(types::Time32MillisecondType),
        DataType::Time64(TimeUnit::Microsecond) => visit_primitive!(types::Time64MicrosecondType),
        DataType::Time64(TimeUnit::Nanosecond) => visit_primitive!(types::Time64NanosecondType),
        DataType::Timestamp(TimeUnit::Second, _) => visit_primitive!(types::TimestampSecondType),
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            visit_primitive!(types::TimestampMillisecondType)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            visit_primitive!(types::TimestampMicrosecondType)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            visit_primitive!(types::TimestampNanosecondType)
        }
        DataType::Utf8 => visit_values!(values.as_string::<i32>(), hash_value),
        DataType::LargeUtf8 => visit_values!(values.as_string::<i64>(), hash_value),
        DataType::Binary => visit_values!(values.as_binary::<i32>(), hash_value),
        DataType::LargeBinary => visit_values!(values.as_binary::<i64>(), hash_value),
        other => unreachable!("unsupported IsIn data type {other} passed to fast path"),
    }
}

/// Reuse hashes only within a search or fragment-pruning invocation.
pub(super) enum BloomFilterProbe<'a> {
    ZoneHasNull,
    PrepareEquals(&'a ScalarValue),
    Equals(u64),
    In {
        values: &'a ArrayRef,
        hashes: InHashes,
    },
}

impl<'a> BloomFilterProbe<'a> {
    pub(super) fn new(query: &'a BloomFilterQuery) -> Self {
        match query {
            BloomFilterQuery::IsNull() => Self::ZoneHasNull,
            BloomFilterQuery::Equals(target) => Self::PrepareEquals(target),
            BloomFilterQuery::IsIn(values) => Self::In {
                values,
                hashes: SmallVec::new(),
            },
        }
    }

    pub(super) fn matches(&mut self, block: &BloomFilterStatistics) -> Result<bool> {
        let sbbf = &block.bloom_filter;
        self.matches_with(block.has_null, |hash| sbbf.check_hash(hash))
    }

    /// Streaming in-place probe against a validated raw serialized SBBF slice (`len > 0 && len % 32 == 0`).
    pub(super) fn matches_raw(&mut self, has_null: bool, raw_filter: &[u8]) -> Result<bool> {
        self.matches_with(has_null, |hash| check_raw_filter_hash(raw_filter, hash))
    }

    /// Zone-order probe against a transposed `[num_blocks][num_zones * 32]` slab (used for
    /// unsupported types or `IsIn` lists exceeding `MAX_CACHED_IN_VALUES` so encounter-order
    /// validation and bounded scratch space remain 100% identical to Stock).
    pub(super) fn matches_transposed(
        &mut self,
        has_null: bool,
        slab: &[u8],
        num_zones: usize,
        num_blocks: usize,
        zone_idx: usize,
    ) -> Result<bool> {
        let slice_bytes = num_zones * 32;
        let zone_off = zone_idx * 32;
        self.matches_with(has_null, |hash| {
            let block_idx = block_index_for_hash(hash, num_blocks);
            let mask = block_mask_words(hash as u32);
            let off = block_idx * slice_bytes + zone_off;
            block_bytes_match_mask(&slab[off..off + 32], &mask)
        })
    }

    fn matches_with(&mut self, has_null: bool, check_hash: impl Fn(u64) -> bool) -> Result<bool> {
        match self {
            Self::ZoneHasNull => Ok(has_null),
            Self::Equals(hash) => Ok(check_hash(*hash)),
            Self::PrepareEquals(target) => {
                let target = *target;
                match hash_scalar_value(target)? {
                    None => {
                        *self = Self::ZoneHasNull;
                        Ok(has_null)
                    }
                    Some(hash) => {
                        *self = Self::Equals(hash);
                        Ok(check_hash(hash))
                    }
                }
            }
            Self::In { values, hashes } => {
                let matches = |hash: Option<u64>| hash.map_or(has_null, &check_hash);
                if hashes.iter().copied().any(matches) {
                    return Ok(true);
                }
                let start = hashes.len();
                if start == values.len() {
                    return Ok(false);
                }

                macro_rules! check_values {
                    ($array:expr, $hash:expr) => {
                        check_remaining(
                            hashes,
                            $array.iter().skip(start).map(|value| value.map($hash)),
                            matches,
                        )
                    };
                }
                macro_rules! check_primitive {
                    ($ty:ty) => {
                        check_values!(values.as_primitive::<$ty>(), |value| hash_value(&value))
                    };
                }

                Ok(match values.data_type() {
                    DataType::Int8 => check_primitive!(types::Int8Type),
                    DataType::Int16 => check_primitive!(types::Int16Type),
                    DataType::Int32 => check_primitive!(types::Int32Type),
                    DataType::Int64 => check_primitive!(types::Int64Type),
                    DataType::UInt8 => check_primitive!(types::UInt8Type),
                    DataType::UInt16 => check_primitive!(types::UInt16Type),
                    DataType::UInt32 => check_primitive!(types::UInt32Type),
                    DataType::UInt64 => check_primitive!(types::UInt64Type),
                    DataType::Float32 => check_primitive!(types::Float32Type),
                    DataType::Float64 => check_primitive!(types::Float64Type),
                    DataType::Date32 => check_primitive!(types::Date32Type),
                    DataType::Date64 => check_primitive!(types::Date64Type),
                    DataType::Time32(TimeUnit::Second) => check_primitive!(types::Time32SecondType),
                    DataType::Time32(TimeUnit::Millisecond) => {
                        check_primitive!(types::Time32MillisecondType)
                    }
                    DataType::Time64(TimeUnit::Microsecond) => {
                        check_primitive!(types::Time64MicrosecondType)
                    }
                    DataType::Time64(TimeUnit::Nanosecond) => {
                        check_primitive!(types::Time64NanosecondType)
                    }
                    DataType::Timestamp(TimeUnit::Second, _) => {
                        check_primitive!(types::TimestampSecondType)
                    }
                    DataType::Timestamp(TimeUnit::Millisecond, _) => {
                        check_primitive!(types::TimestampMillisecondType)
                    }
                    DataType::Timestamp(TimeUnit::Microsecond, _) => {
                        check_primitive!(types::TimestampMicrosecondType)
                    }
                    DataType::Timestamp(TimeUnit::Nanosecond, _) => {
                        check_primitive!(types::TimestampNanosecondType)
                    }
                    DataType::Utf8 => check_values!(values.as_string::<i32>(), hash_value),
                    DataType::LargeUtf8 => check_values!(values.as_string::<i64>(), hash_value),
                    DataType::Binary => check_values!(values.as_binary::<i32>(), hash_value),
                    DataType::LargeBinary => check_values!(values.as_binary::<i64>(), hash_value),
                    DataType::Null => has_null && !values.is_empty(),
                    data_type => {
                        // A matching NULL short-circuits the list, but only if it
                        // occurs before the first unsupported non-null value.
                        let nulls = values.logical_nulls();
                        for i in 0..values.len() {
                            if nulls.as_ref().is_none_or(|n| n.is_valid(i)) {
                                return Err(Error::invalid_input(format!(
                                    "Unsupported data type in bloom filter query: {data_type}"
                                )));
                            }
                            if has_null {
                                return Ok(true);
                            }
                        }
                        false
                    }
                })
            }
        }
    }
}

#[inline]
fn hash_value<T: AsBytes + ?Sized>(value: &T) -> u64 {
    // Match Sbbf::insert: the on-disk format uses xxHash64 with seed zero.
    XxHash64::oneshot(0, value.as_bytes().as_ref())
}

#[inline]
fn check_remaining(
    hashes: &mut InHashes,
    mut remaining: impl Iterator<Item = Option<u64>>,
    matches: impl Fn(Option<u64>) -> bool,
) -> bool {
    // Cache only values the probe reaches. A hit can skip the rest of the list,
    // and a later zone resumes at the first value we have yet to hash.
    let capacity = MAX_CACHED_IN_VALUES - hashes.len();
    remaining.by_ref().take(capacity).any(|hash| {
        hashes.push(hash);
        matches(hash)
    }) || remaining.any(matches)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::Int64Array;
    use lance_core::utils::bloomfilter::sbbf::Sbbf;
    use rstest::rstest;

    use super::*;
    use crate::scalar::bloomfilter::ZoneBound;

    #[rstest]
    #[case::before_cap(Some(MAX_CACHED_IN_VALUES - 1))]
    #[case::after_cap(Some(MAX_CACHED_IN_VALUES + 1))]
    #[case::no_hit(None)]
    fn in_list_with_sliced_arrays_and_a_bounded_prefix(#[case] match_at: Option<usize>) {
        let mut filter = Sbbf::with_log2_num_bytes(5);
        filter.insert(&42_i64);
        assert!(!filter.check(&-1_i64));
        let zone = BloomFilterStatistics {
            bound: ZoneBound {
                fragment_id: 0,
                start: 0,
                length: 1,
            },
            has_null: false,
            bloom_filter: filter,
        };

        // The first value must be ignored by even a warm probe.
        let mut values = vec![Some(-1_i64); MAX_CACHED_IN_VALUES + 4];
        values[0] = Some(42);
        values[1] = None;
        if let Some(i) = match_at {
            values[i + 1] = Some(42);
        }
        let values = Int64Array::from(values);
        let query = BloomFilterQuery::IsIn(Arc::new(values.slice(1, values.len() - 1)));
        let mut probe = BloomFilterProbe::new(&query);

        // The first zone stops immediately on its leading null. A second
        // zone cannot use that result, but can use the cached null position.
        let mut first = zone.clone();
        first.has_null = true;
        assert!(probe.matches(&first).unwrap());
        let BloomFilterProbe::In { hashes, .. } = &probe else {
            panic!("expected an IN probe");
        };
        assert_eq!(hashes.as_slice(), &[None]);
        assert_eq!(probe.matches(&zone).unwrap(), match_at.is_some());
        let BloomFilterProbe::In { hashes, .. } = &probe else {
            panic!("expected an IN probe");
        };
        assert_eq!(hashes.len(), MAX_CACHED_IN_VALUES);
        assert_eq!(probe.matches(&zone).unwrap(), match_at.is_some());
    }

    #[test]
    fn raw_and_transposed_helpers_match_sbbf_check_hash() {
        let mut filter = Sbbf::with_log2_num_bytes(10);
        for v in 0..200_i64 {
            filter.insert(&v);
        }
        let raw = filter.to_bytes();
        let num_blocks = filter.num_blocks();
        for v in 0..500_i64 {
            let h = hash_value(&v);
            assert_eq!(
                check_raw_filter_hash(&raw, h),
                filter.check_hash(h),
                "raw parity mismatch on {v}"
            );
            let mut matched = [0_u8; 1];
            let b = block_index_for_hash(h, num_blocks);
            let mask = block_mask_words(h as u32);
            probe_transposed_slice(&raw[b * 32..(b + 1) * 32], 1, &[mask], &mut matched);
            assert_eq!(
                (matched[0] & 1) != 0,
                filter.check_hash(h),
                "transposed parity mismatch on {v}"
            );
        }
    }

    fn probe_transposed_slice_scalar_oracle(
        slice_bytes: &[u8],
        num_zones: usize,
        masks: &[[u32; 8]],
        matched: &mut [u8],
    ) {
        for z in 0..num_zones {
            let byte_idx = z / 8;
            let bit = 1_u8 << (z % 8);
            if (matched[byte_idx] & bit) != 0 {
                continue;
            }
            let off = z * 32;
            let blk = &slice_bytes[off..off + 32];
            if masks
                .iter()
                .any(|mask| block_bytes_match_mask_scalar(blk, mask))
            {
                matched[byte_idx] |= bit;
            }
        }
    }

    #[test]
    fn block_mask_matches_scalar_oracle_on_adversarial_masks() {
        let single_bit = block_mask_words(0xdead_beef);
        let multi_bit = [
            0b1010_0101_u32,
            0x0000_0003,
            0x8000_0001,
            0x0f0f_0f0f,
            0xffff_0000,
            0x0000_ffff,
            0x1234_5678,
            0x89ab_cdef,
        ];
        let all_zero = [0_u32; 8];
        let all_ones = [u32::MAX; 8];
        let masks = [single_bit, multi_bit, all_zero, all_ones];

        for (mi, mask) in masks.iter().enumerate() {
            // Full match block (and unaligned slice offset +1).
            let mut buf = [0x00_u8; 33];
            for w in 0..8 {
                buf[1 + w * 4..1 + w * 4 + 4].copy_from_slice(&mask[w].to_le_bytes());
            }
            assert_eq!(
                block_bytes_match_mask(&buf[1..33], mask),
                block_bytes_match_mask_scalar(&buf[1..33], mask),
                "full-match mismatch for mask {mi}"
            );

            // Partial 7/8-word match failing in each of the 8 u32 lane positions.
            for fail_lane in 0..8 {
                let mut partial = [0_u8; 32];
                for w in 0..8 {
                    let word = if w == fail_lane { 0 } else { mask[w] };
                    partial[w * 4..w * 4 + 4].copy_from_slice(&word.to_le_bytes());
                }
                assert_eq!(
                    block_bytes_match_mask(&partial, mask),
                    block_bytes_match_mask_scalar(&partial, mask),
                    "partial-match mismatch for mask {mi} fail_lane {fail_lane}"
                );
            }

            // Multi-bit subset match (only one bit of mask set in each word).
            let mut one_bit_each = [0_u8; 32];
            for w in 0..8 {
                let word = if mask[w] == 0 {
                    0
                } else {
                    1_u32 << mask[w].trailing_zeros()
                };
                one_bit_each[w * 4..w * 4 + 4].copy_from_slice(&word.to_le_bytes());
            }
            assert_eq!(
                block_bytes_match_mask(&one_bit_each, mask),
                block_bytes_match_mask_scalar(&one_bit_each, mask),
                "single-bit-of-multi-mask mismatch for mask {mi}"
            );
        }
    }

    #[test]
    fn probe_transposed_slice_matches_scalar_oracle_adversarial() {
        let zone_counts = [0, 1, 2, 7, 8, 9, 15, 16, 31, 32, 63, 64, 65, 127, 128, 131];
        let single_bit = block_mask_words(0x1357_9bdf);
        let multi_bit = [
            0b1010_u32,
            0b1100,
            0x8000_0001,
            0x00ff_0000,
            0x0f0f,
            0xf0f0,
            0x0101,
            0x8080,
        ];
        let all_zero = [0_u32; 8];
        let all_ones = [u32::MAX; 8];
        let mask_sets: &[&[[u32; 8]]] = &[
            &[],
            &[single_bit],
            &[multi_bit],
            &[all_zero],
            &[all_ones],
            &[single_bit, multi_bit, block_mask_words(0x2468_ace0)],
        ];
        let init_patterns = [0x00_u8, 0xAA, 0x55, 0xFF, 0x80];

        // Deterministic synthetic blocks covering full matches, 7/8 partial matches failing
        // in every lane 0..8, all-zero blocks, and all-ones blocks.
        let max_zones = *zone_counts.last().unwrap();
        let mut slab = vec![0_u8; max_zones * 32 + 1];
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for z in 0..max_zones {
            let base = 1 + z * 32; // intentionally unaligned by 1 byte
            match z % 11 {
                0 => {
                    for w in 0..8 {
                        slab[base + w * 4..base + w * 4 + 4]
                            .copy_from_slice(&single_bit[w].to_le_bytes());
                    }
                }
                1..=8 => {
                    let fail_lane = (z % 11) - 1;
                    for w in 0..8 {
                        let word = if w == fail_lane { 0 } else { single_bit[w] };
                        slab[base + w * 4..base + w * 4 + 4].copy_from_slice(&word.to_le_bytes());
                    }
                }
                9 => {
                    for w in 0..8 {
                        slab[base + w * 4..base + w * 4 + 4]
                            .copy_from_slice(&u32::MAX.to_le_bytes());
                    }
                }
                _ => {
                    for w in 0..8 {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        slab[base + w * 4..base + w * 4 + 4]
                            .copy_from_slice(&(seed as u32).to_le_bytes());
                    }
                }
            }
        }
        let unaligned_slab = &slab[1..];

        for &num_zones in &zone_counts {
            let min_bytes = num_zones.div_ceil(8);
            for (mi, &masks) in mask_sets.iter().enumerate() {
                for &pat in &init_patterns {
                    // Add 2 extra trailing guard bytes to ensure they are never modified.
                    let mut actual = vec![pat; min_bytes + 2];
                    let mut expected = actual.clone();
                    // Flip tail bits inside the last used byte if any.
                    if min_bytes > 0 {
                        actual[min_bytes - 1] ^= 0xC0;
                        expected[min_bytes - 1] ^= 0xC0;
                    }
                    probe_transposed_slice(unaligned_slab, num_zones, masks, &mut actual);
                    probe_transposed_slice_scalar_oracle(
                        unaligned_slab,
                        num_zones,
                        masks,
                        &mut expected,
                    );
                    assert_eq!(
                        actual, expected,
                        "mismatch for num_zones={num_zones} mask_set={mi} pat={pat:#04x}"
                    );
                }
            }
        }
    }
}
