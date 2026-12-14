// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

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

/// Check a single 32-byte little-endian SBBF block against a precomputed 8-word mask.
#[inline]
pub(super) fn block_bytes_match_mask(block: &[u8], mask: &[u32; 8]) -> bool {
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
    debug_assert!(slice_bytes.len() >= num_zones * 32);
    debug_assert!(matched.len() >= num_zones.div_ceil(8));
    if masks.len() == 1 {
        let mask = masks[0];
        for z in 0..num_zones {
            let off = z * 32;
            if block_bytes_match_mask(&slice_bytes[off..off + 32], &mask) {
                matched[z / 8] |= 1_u8 << (z % 8);
            }
        }
    } else {
        for z in 0..num_zones {
            let byte_idx = z / 8;
            let bit = 1_u8 << (z % 8);
            if (matched[byte_idx] & bit) != 0 {
                continue;
            }
            let off = z * 32;
            let blk = &slice_bytes[off..off + 32];
            if masks.iter().any(|mask| block_bytes_match_mask(blk, mask)) {
                matched[byte_idx] |= bit;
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

/// Collect `(has_null, hashes)` for a supported `IsIn` array with `values.len() <= MAX_CACHED_IN_VALUES`.
/// Callers MUST verify `is_supported_in_data_type(values.data_type())` and bounded length first.
pub(super) fn collect_supported_in_hashes(values: &ArrayRef) -> (bool, SmallVec<[u64; 16]>) {
    debug_assert!(is_supported_in_data_type(values.data_type()));
    debug_assert!(values.len() <= MAX_CACHED_IN_VALUES);

    let mut has_null = false;
    let mut hashes = SmallVec::with_capacity(values.len());

    macro_rules! collect_values {
        ($array:expr, $hash:expr) => {
            for val in $array.iter() {
                match val {
                    Some(v) => hashes.push($hash(v)),
                    None => has_null = true,
                }
            }
        };
    }
    macro_rules! collect_primitive {
        ($ty:ty) => {
            collect_values!(values.as_primitive::<$ty>(), |v| hash_value(&v))
        };
    }

    match values.data_type() {
        DataType::Int8 => collect_primitive!(types::Int8Type),
        DataType::Int16 => collect_primitive!(types::Int16Type),
        DataType::Int32 => collect_primitive!(types::Int32Type),
        DataType::Int64 => collect_primitive!(types::Int64Type),
        DataType::UInt8 => collect_primitive!(types::UInt8Type),
        DataType::UInt16 => collect_primitive!(types::UInt16Type),
        DataType::UInt32 => collect_primitive!(types::UInt32Type),
        DataType::UInt64 => collect_primitive!(types::UInt64Type),
        DataType::Float32 => collect_primitive!(types::Float32Type),
        DataType::Float64 => collect_primitive!(types::Float64Type),
        DataType::Date32 => collect_primitive!(types::Date32Type),
        DataType::Date64 => collect_primitive!(types::Date64Type),
        DataType::Time32(TimeUnit::Second) => collect_primitive!(types::Time32SecondType),
        DataType::Time32(TimeUnit::Millisecond) => collect_primitive!(types::Time32MillisecondType),
        DataType::Time64(TimeUnit::Microsecond) => collect_primitive!(types::Time64MicrosecondType),
        DataType::Time64(TimeUnit::Nanosecond) => collect_primitive!(types::Time64NanosecondType),
        DataType::Timestamp(TimeUnit::Second, _) => collect_primitive!(types::TimestampSecondType),
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            collect_primitive!(types::TimestampMillisecondType)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            collect_primitive!(types::TimestampMicrosecondType)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            collect_primitive!(types::TimestampNanosecondType)
        }
        DataType::Utf8 => collect_values!(values.as_string::<i32>(), hash_value),
        DataType::LargeUtf8 => collect_values!(values.as_string::<i64>(), hash_value),
        DataType::Binary => collect_values!(values.as_binary::<i32>(), hash_value),
        DataType::LargeBinary => collect_values!(values.as_binary::<i64>(), hash_value),
        other => unreachable!("unsupported IsIn data type {other} passed to fast path"),
    }

    (has_null, hashes)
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
}
