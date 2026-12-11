// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{Array, cast::AsArray, types};
use arrow_schema::{DataType, TimeUnit};
use datafusion_common::ScalarValue;
use lance_core::utils::bloomfilter::as_bytes::AsBytes;
use lance_core::{Error, Result};
use smallvec::SmallVec;
use twox_hash::XxHash64;

use super::BloomFilterStatistics;
use crate::scalar::BloomFilterQuery;

/// Bound scratch memory even when a query supplies a very large IN list.
const MAX_CACHED_IN_VALUES: usize = 256;
type InHashes = SmallVec<[Option<u64>; 4]>;

/// Reuse hashes only within a search or fragment-pruning invocation.
pub(super) struct BloomFilterProbe<'a> {
    query: &'a BloomFilterQuery,
    equals_hash: Option<u64>,
    in_hashes: InHashes,
}

impl<'a> BloomFilterProbe<'a> {
    pub(super) fn new(query: &'a BloomFilterQuery) -> Self {
        Self {
            query,
            equals_hash: None,
            in_hashes: SmallVec::new(),
        }
    }

    pub(super) fn matches(&mut self, block: &BloomFilterStatistics) -> Result<bool> {
        let sbbf = &block.bloom_filter;

        match self.query {
            BloomFilterQuery::IsNull() => {
                // Use the has_null information to determine if this block contains nulls
                Ok(block.has_null)
            }
            BloomFilterQuery::Equals(target) => {
                if let Some(hash) = self.equals_hash {
                    return Ok(sbbf.check_hash(hash));
                }
                if target.is_null() {
                    return Ok(block.has_null);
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
                            format!("Unsupported data type in bloom filter query: {target:?}")
                                .into(),
                        ));
                    }
                };
                self.equals_hash = Some(hash);
                Ok(sbbf.check_hash(hash))
            }
            BloomFilterQuery::IsIn(values) => {
                let matches =
                    |hash: Option<u64>| hash.map_or(block.has_null, |hash| sbbf.check_hash(hash));
                if self.in_hashes.iter().copied().any(matches) {
                    return Ok(true);
                }
                let start = self.in_hashes.len();
                if start == values.len() {
                    return Ok(false);
                }

                macro_rules! check_values {
                    ($array:expr, $hash:expr) => {
                        check_remaining(
                            &mut self.in_hashes,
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
                    DataType::Null => block.has_null && !values.is_empty(),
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
                            if block.has_null {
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

    use arrow_array::{Array, Int64Array};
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
        assert_eq!(probe.in_hashes.as_slice(), &[None]);
        assert_eq!(probe.matches(&zone).unwrap(), match_at.is_some());
        assert_eq!(probe.in_hashes.len(), MAX_CACHED_IN_VALUES);
        assert_eq!(probe.matches(&zone).unwrap(), match_at.is_some());
    }
}
