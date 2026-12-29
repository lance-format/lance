// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! In-memory Structure-of-Arrays (SoA) storage and SIMD query evaluator for
//! [`ZoneMapIndex`](super::ZoneMapIndex).
//!
//! Keeps Arrow column buffers loaded from `zonemap.lance` directly without
//! materializing `2 × Z` `ScalarValue` heap objects, and evaluates predicates
//! using portable NEON / AVX2 SIMD kernels and two-stage 8-byte big-endian
//! prefix pruning (`prefix8_be`) with exact semantic parity to the Stock
//! scalar evaluator.

use std::collections::HashMap;
use std::ops::Bound;
use std::sync::{Arc, OnceLock};

use arrow::buffer::ScalarBuffer;
use arrow::datatypes::i256;
use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, RecordBatch, UInt32Array, UInt64Array, new_null_array, types};
use arrow_schema::{DataType, Field, FieldRef, Schema, TimeUnit};
use datafusion_common::ScalarValue;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_select::RowAddrTreeMap;
use roaring::RoaringBitmap;

use super::super::in_list_bytes::BorrowedBytes;
use super::super::zoned::ZoneBound;
use super::super::{MetricsCollector, SargableQuery, SearchResult, compute_next_prefix};
use super::simd::{
    IS_IN_DIRECT_SIMD_LIMIT, eval_i32_in_simd, eval_i32_independent_simd, eval_i64_in_simd,
    eval_i64_independent_simd, eval_ord_in, eval_ord_independent, eval_u32_in_simd,
    eval_u32_independent_simd, eval_u64_in_simd, eval_u64_independent_simd,
    eval_u64_stage1_bounded_simd, set_all_zones,
};
use super::{ZONEMAP_FILENAME, ZoneMapIndex, ZoneMapIndexVersion, ZoneMapStatistics, ZoneSummary};

#[cfg(test)]
pub(super) use super::simd::{
    eval_i32_raw_scalar, eval_i32_raw_simd, eval_i64_raw_scalar, eval_i64_raw_simd,
    eval_u32_raw_scalar, eval_u32_raw_simd, eval_u64_raw_scalar, eval_u64_raw_simd,
};

/// First up to 8 bytes packed as big-endian `u64` (zero-padded on the right).
///
/// Order-preserving under strict inequality: `prefix8_be(a) < prefix8_be(b)`
/// guarantees `a < b` lexicographically for all byte slices (including short
/// slices and embedded NUL bytes). Prefix ties always fall through to exact
/// slice comparison.
#[inline]
pub(super) fn prefix8_be(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let n = bytes.len().min(8);
    buf[..n].copy_from_slice(&bytes[..n]);
    u64::from_be_bytes(buf)
}

/// Order-preserving bijection from IEEE 754 `f64` to signed `i64` matching `f64::total_cmp`.
#[inline]
pub(super) fn f64_to_sortable_i64(v: f64) -> i64 {
    let b = v.to_bits() as i64;
    b ^ (((b >> 63) as u64) >> 1) as i64
}

/// Order-preserving bijection from IEEE 754 `f32` to signed `i32` matching `f32::total_cmp`.
#[inline]
pub(super) fn f32_to_sortable_i32(v: f32) -> i32 {
    let b = v.to_bits() as i32;
    b ^ (((b >> 31) as u32) >> 1) as i32
}

/// Order-preserving bijection from IEEE 754 `half::f16` to signed `i32` matching `f16::total_cmp`.
#[inline]
pub(super) fn f16_to_sortable_i32(v: half::f16) -> i32 {
    let b = v.to_bits() as i16;
    (b ^ (((b >> 15) as u16) >> 1) as i16) as i32
}

#[derive(Debug, Clone)]
enum ZoneBoundsSoa {
    I64 {
        mins: ScalarBuffer<i64>,
        maxs: ScalarBuffer<i64>,
    },
    U64 {
        mins: ScalarBuffer<u64>,
        maxs: ScalarBuffer<u64>,
    },
    I32 {
        mins: ScalarBuffer<i32>,
        maxs: ScalarBuffer<i32>,
    },
    U32 {
        mins: ScalarBuffer<u32>,
        maxs: ScalarBuffer<u32>,
    },
    I16 {
        mins: ScalarBuffer<i16>,
        maxs: ScalarBuffer<i16>,
    },
    U16 {
        mins: ScalarBuffer<u16>,
        maxs: ScalarBuffer<u16>,
    },
    I8 {
        mins: ScalarBuffer<i8>,
        maxs: ScalarBuffer<i8>,
    },
    U8 {
        mins: ScalarBuffer<u8>,
        maxs: ScalarBuffer<u8>,
    },
    Decimal128 {
        mins: ScalarBuffer<i128>,
        maxs: ScalarBuffer<i128>,
        precision: u8,
        scale: i8,
    },
    Decimal256 {
        mins: ScalarBuffer<i256>,
        maxs: ScalarBuffer<i256>,
        precision: u8,
        scale: i8,
    },
    Bool,
    F64 {
        mins_sortable: Vec<i64>,
        maxs_sortable: Vec<i64>,
        has_any_nan_bound: bool,
    },
    F32 {
        mins_sortable: Vec<i32>,
        maxs_sortable: Vec<i32>,
        has_any_nan_bound: bool,
    },
    F16 {
        mins_sortable: Vec<i32>,
        maxs_sortable: Vec<i32>,
        has_any_nan_bound: bool,
    },
    VarLen {
        min_prefixes: Vec<u64>,
        max_prefixes: Vec<u64>,
    },
    Generic,
}

impl ZoneBoundsSoa {
    fn extra_memory_bytes(&self) -> usize {
        match self {
            // Primitive/Decimal/Bool variants share the underlying Arrow buffers already
            // accounted for by `min_col.get_array_memory_size() + max_col.get_array_memory_size()`.
            Self::I64 { .. }
            | Self::U64 { .. }
            | Self::I32 { .. }
            | Self::U32 { .. }
            | Self::I16 { .. }
            | Self::U16 { .. }
            | Self::I8 { .. }
            | Self::U8 { .. }
            | Self::Decimal128 { .. }
            | Self::Decimal256 { .. }
            | Self::Bool => 0,
            Self::F64 {
                mins_sortable,
                maxs_sortable,
                ..
            } => (mins_sortable.capacity() + maxs_sortable.capacity()) * std::mem::size_of::<i64>(),
            Self::F32 {
                mins_sortable,
                maxs_sortable,
                ..
            }
            | Self::F16 {
                mins_sortable,
                maxs_sortable,
                ..
            } => (mins_sortable.capacity() + maxs_sortable.capacity()) * std::mem::size_of::<i32>(),
            Self::VarLen {
                min_prefixes,
                max_prefixes,
            } => (min_prefixes.capacity() + max_prefixes.capacity()) * std::mem::size_of::<u64>(),
            Self::Generic => 0,
        }
    }
}

/// Columnar in-memory representation of a [`ZoneMapIndex`](super::ZoneMapIndex) segment.
#[derive(Debug)]
pub(super) struct ZoneMapSoa {
    num_zones: usize,
    data_type: DataType,
    min_col: ArrayRef,
    max_col: ArrayRef,
    fragment_ids: ScalarBuffer<u64>,
    zone_starts: ScalarBuffer<u64>,
    zone_lengths: ScalarBuffer<u64>,
    null_counts: ScalarBuffer<u32>,
    nan_counts: ScalarBuffer<u32>,
    /// `Some` for V1 files (persisted sign split); `None` for V0 files (where
    /// `nan_count == 0` implies `Some(0)` and `nan_count > 0` implies `None`).
    negative_nan_counts: Option<ScalarBuffer<u32>>,
    /// Bit `i` is set iff `!data_type.is_nested()` and both `min[i]` and `max[i]`
    /// are logically non-null. Unused tail bits `>= num_zones` are always `0`.
    has_both_bounds: Vec<u64>,
    /// Bit `i` is set iff `!has_both_bounds(i)` and `zone_length[i] > null_count[i] + nan_count[i]`.
    /// Unused tail bits `>= num_zones` are always `0`.
    missing_bounds_comparable: Vec<u64>,
    /// True iff any zone has `nan_count[i] > 0`.
    has_any_nan: bool,
    bounds: ZoneBoundsSoa,
}

impl DeepSizeOf for ZoneMapSoa {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        let meta_bytes =
            (self.fragment_ids.len() + self.zone_starts.len() + self.zone_lengths.len())
                * std::mem::size_of::<u64>()
                + (self.null_counts.len()
                    + self.nan_counts.len()
                    + self.negative_nan_counts.as_ref().map_or(0, |b| b.len()))
                    * std::mem::size_of::<u32>();
        let bitset_bytes = (self.has_both_bounds.capacity()
            + self.missing_bounds_comparable.capacity())
            * std::mem::size_of::<u64>();
        self.min_col.get_array_memory_size()
            + self.max_col.get_array_memory_size()
            + meta_bytes
            + bitset_bytes
            + self.bounds.extra_memory_bytes()
    }
}

impl ZoneMapSoa {
    /// Decode and validate a persisted `zonemap.lance` `RecordBatch` directly into SoA storage.
    pub(super) fn from_record_batch(
        data: &RecordBatch,
        version: ZoneMapIndexVersion,
    ) -> Result<Self> {
        let min_col = data
            .column_by_name("min")
            .ok_or_else(|| Error::invalid_input("ZoneMapIndex: missing 'min' column"))?
            .clone();
        let max_col = data
            .column_by_name("max")
            .ok_or_else(|| Error::invalid_input("ZoneMapIndex: missing 'max' column"))?
            .clone();
        let null_count_col = data
            .column_by_name("null_count")
            .ok_or_else(|| Error::invalid_input("ZoneMapIndex: missing 'null_count' column"))?
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| {
                Error::invalid_input("ZoneMapIndex: 'null_count' column is not UInt32")
            })?;
        let nan_count_col = data
            .column_by_name("nan_count")
            .ok_or_else(|| Error::invalid_input("ZoneMapIndex: missing 'nan_count' column"))?
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| {
                Error::invalid_input("ZoneMapIndex: 'nan_count' column is not UInt32")
            })?;
        let zone_length_col = data
            .column_by_name("zone_length")
            .ok_or_else(|| Error::invalid_input("ZoneMapIndex: missing 'zone_length' column"))?
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                Error::invalid_input("ZoneMapIndex: 'zone_length' column is not UInt64")
            })?;
        let fragment_id_col = data
            .column_by_name("fragment_id")
            .ok_or_else(|| Error::invalid_input("ZoneMapIndex: missing 'fragment_id' column"))?
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                Error::invalid_input("ZoneMapIndex: 'fragment_id' column is not UInt64")
            })?;
        let zone_start_col = data
            .column_by_name("zone_start")
            .ok_or_else(|| Error::invalid_input("ZoneMapIndex: missing 'zone_start' column"))?
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                Error::invalid_input("ZoneMapIndex: 'zone_start' column is not UInt64")
            })?;

        let negative_nan_counts = match version {
            ZoneMapIndexVersion::V1 => Some(
                data.column_by_name("negative_nan_count")
                    .ok_or_else(|| {
                        Error::corrupt_file_named(
                            ZONEMAP_FILENAME,
                            "ZoneMapIndex: version 1 file has no 'negative_nan_count' column",
                        )
                    })?
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .ok_or_else(|| {
                        Error::corrupt_file_named(
                            ZONEMAP_FILENAME,
                            "ZoneMapIndex: 'negative_nan_count' column is not UInt32",
                        )
                    })?
                    .values()
                    .clone(),
            ),
            ZoneMapIndexVersion::V0 => None,
        };

        let num_zones = data.num_rows();
        let data_type = min_col.data_type().clone();
        let is_nested = data_type.is_nested();
        let (min_col, max_col) = if is_nested {
            (
                new_null_array(&data_type, num_zones),
                new_null_array(&data_type, num_zones),
            )
        } else {
            (min_col, max_col)
        };

        let null_counts = null_count_col.values().clone();
        let nan_counts = nan_count_col.values().clone();
        let zone_lengths = zone_length_col.values().clone();
        let fragment_ids = fragment_id_col.values().clone();
        let zone_starts = zone_start_col.values().clone();

        // Validate V1 invariants directly on the columnar buffers without allocating
        // per-zone ScalarValue instances.
        if let Some(neg_counts) = &negative_nan_counts {
            for i in 0..num_zones {
                let min_is_nan = !is_nested && array_value_is_nan(min_col.as_ref(), i);
                let max_is_nan = !is_nested && array_value_is_nan(max_col.as_ref(), i);
                let violation = if neg_counts[i] > nan_counts[i] {
                    Some(format!(
                        "negative_nan_count {} above nan_count {}",
                        neg_counts[i], nan_counts[i]
                    ))
                } else if u64::from(null_counts[i]) + u64::from(nan_counts[i]) > zone_lengths[i] {
                    Some(format!(
                        "null_count {} plus nan_count {} above its length {}",
                        null_counts[i], nan_counts[i], zone_lengths[i]
                    ))
                } else if min_is_nan || max_is_nan {
                    Some("a NaN bound".to_string())
                } else {
                    None
                };
                if let Some(v) = violation {
                    return Err(Error::corrupt_file_named(
                        ZONEMAP_FILENAME,
                        format!("ZoneMapIndex: version 1 zone {i} has {v}"),
                    ));
                }
            }
        }

        Ok(Self::from_validated_columns(
            num_zones,
            data_type,
            min_col,
            max_col,
            fragment_ids,
            zone_starts,
            zone_lengths,
            null_counts,
            nan_counts,
            negative_nan_counts,
        ))
    }

    #[cfg(test)]
    pub(super) fn from_zones(
        data_type: &DataType,
        zones: &[ZoneMapStatistics],
        version: ZoneMapIndexVersion,
    ) -> Result<Self> {
        let num_zones = zones.len();
        let is_nested = data_type.is_nested();
        let (min_col, max_col) = if is_nested {
            (
                new_null_array(data_type, num_zones),
                new_null_array(data_type, num_zones),
            )
        } else {
            (
                super::zone_scalar_column(data_type, zones.iter().map(|z| z.min.clone()))?,
                super::zone_scalar_column(data_type, zones.iter().map(|z| z.max.clone()))?,
            )
        };
        let fragment_ids = ScalarBuffer::from(
            zones
                .iter()
                .map(|z| z.bound.fragment_id)
                .collect::<Vec<_>>(),
        );
        let zone_starts =
            ScalarBuffer::from(zones.iter().map(|z| z.bound.start).collect::<Vec<_>>());
        let zone_lengths = ScalarBuffer::from(
            zones
                .iter()
                .map(|z| z.bound.length as u64)
                .collect::<Vec<_>>(),
        );
        let null_counts =
            ScalarBuffer::from(zones.iter().map(|z| z.null_count).collect::<Vec<_>>());
        let nan_counts = ScalarBuffer::from(zones.iter().map(|z| z.nan_count).collect::<Vec<_>>());
        let negative_nan_counts = match version {
            ZoneMapIndexVersion::V1 => Some(ScalarBuffer::from(
                zones
                    .iter()
                    .map(|z| z.negative_nan_count.unwrap_or(0))
                    .collect::<Vec<_>>(),
            )),
            ZoneMapIndexVersion::V0 => {
                // If any zone explicitly carries `Some(neg)` when `nan_count > 0`
                // (e.g., synthetic test setup), preserve via Some only if ALL zones
                // with nan_count > 0 have Some; otherwise V0 unknown semantics apply.
                let all_known = zones
                    .iter()
                    .all(|z| z.nan_count == 0 || z.negative_nan_count.is_some());
                if all_known && zones.iter().any(|z| z.nan_count > 0) {
                    Some(ScalarBuffer::from(
                        zones
                            .iter()
                            .map(|z| z.negative_nan_count.unwrap_or(0))
                            .collect::<Vec<_>>(),
                    ))
                } else {
                    None
                }
            }
        };

        Ok(Self::from_validated_columns(
            num_zones,
            data_type.clone(),
            min_col,
            max_col,
            fragment_ids,
            zone_starts,
            zone_lengths,
            null_counts,
            nan_counts,
            negative_nan_counts,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn from_validated_columns(
        num_zones: usize,
        data_type: DataType,
        min_col: ArrayRef,
        max_col: ArrayRef,
        fragment_ids: ScalarBuffer<u64>,
        zone_starts: ScalarBuffer<u64>,
        zone_lengths: ScalarBuffer<u64>,
        null_counts: ScalarBuffer<u32>,
        nan_counts: ScalarBuffer<u32>,
        negative_nan_counts: Option<ScalarBuffer<u32>>,
    ) -> Self {
        let words = num_zones.div_ceil(64);
        let mut has_both_bounds = vec![0u64; words];
        let mut missing_bounds_comparable = vec![0u64; words];

        let min_logical = min_col.logical_nulls();
        let max_logical = max_col.logical_nulls();
        let is_nested = data_type.is_nested();
        let has_any_nan = nan_counts.iter().any(|&c| c > 0);

        for i in 0..num_zones {
            let min_ok = !is_nested && min_logical.as_ref().is_none_or(|n| n.is_valid(i));
            let max_ok = !is_nested && max_logical.as_ref().is_none_or(|n| n.is_valid(i));
            if min_ok && max_ok {
                has_both_bounds[i / 64] |= 1u64 << (i % 64);
            } else if (zone_lengths[i] as u128)
                > u128::from(null_counts[i]) + u128::from(nan_counts[i])
            {
                missing_bounds_comparable[i / 64] |= 1u64 << (i % 64);
            }
        }

        let bounds = build_typed_bounds(&data_type, min_col.as_ref(), max_col.as_ref(), num_zones);

        Self {
            num_zones,
            data_type,
            min_col,
            max_col,
            fragment_ids,
            zone_starts,
            zone_lengths,
            null_counts,
            nan_counts,
            negative_nan_counts,
            has_both_bounds,
            missing_bounds_comparable,
            has_any_nan,
            bounds,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.num_zones
    }

    #[inline]
    pub(super) fn data_type(&self) -> &DataType {
        &self.data_type
    }

    #[inline]
    pub(super) fn fragment_ids(&self) -> &[u64] {
        &self.fragment_ids
    }

    pub(super) fn remap_fragment_ids(
        &mut self,
        aliases: &std::collections::BTreeMap<u32, u32>,
    ) -> Result<()> {
        if aliases.is_empty() {
            return Ok(());
        }
        let mut remapped = Vec::with_capacity(self.fragment_ids.len());
        for &fragment_id in self.fragment_ids.iter() {
            let frag_id = u32::try_from(fragment_id).map_err(|_| {
                Error::corrupt_file_named(
                    ZONEMAP_FILENAME,
                    format!("zone fragment id {} overflows u32", fragment_id),
                )
            })?;
            remapped.push(
                aliases
                    .get(&frag_id)
                    .copied()
                    .map(u64::from)
                    .unwrap_or(fragment_id),
            );
        }
        self.fragment_ids = ScalarBuffer::from(remapped);
        Ok(())
    }

    pub(super) fn zone_bounds(&self) -> impl Iterator<Item = ZoneBound> + '_ {
        (0..self.fragment_ids.len()).map(|i| ZoneBound {
            fragment_id: self.fragment_ids[i],
            start: self.zone_starts[i],
            length: self.zone_lengths[i] as usize,
        })
    }

    #[inline]
    pub(super) fn null_counts(&self) -> &[u32] {
        &self.null_counts
    }

    #[inline]
    pub(super) fn nan_counts(&self) -> &[u32] {
        &self.nan_counts
    }

    pub(super) fn is_all_null(&self) -> bool {
        if matches!(
            self.data_type,
            DataType::Boolean | DataType::Int64 | DataType::Float64 | DataType::Utf8
        ) {
            // A zone spans deleted offsets too. For JSON scalar types, missing
            // extrema and no NaNs prove that every value actually read was null.
            return self.min_col.null_count() == self.num_zones
                && self.max_col.null_count() == self.num_zones
                && !self.has_any_nan;
        }
        self.zone_bounds()
            .zip(self.null_counts())
            .all(|(bound, &count)| bound.length as u64 == u64::from(count))
    }

    #[inline]
    fn has_both(&self, i: usize) -> bool {
        (self.has_both_bounds[i / 64] & (1u64 << (i % 64))) != 0
    }

    #[inline]
    fn zone_has_comparable_values(&self, i: usize) -> bool {
        (self.zone_lengths[i] as u128)
            > u128::from(self.null_counts[i]) + u128::from(self.nan_counts[i])
    }

    #[inline]
    fn zone_non_null_possible(&self, i: usize) -> bool {
        self.has_both(i) || self.zone_lengths[i] > u64::from(self.null_counts[i])
    }

    #[inline]
    fn neg_nan_count(&self, i: usize) -> Option<u32> {
        match &self.negative_nan_counts {
            Some(buf) => Some(buf[i]),
            None if self.nan_counts[i] == 0 => Some(0),
            None => None,
        }
    }

    #[inline]
    fn zone_positive_nan_possible(&self, i: usize) -> bool {
        match self.neg_nan_count(i) {
            Some(neg) => self.nan_counts[i] > neg,
            None => self.nan_counts[i] > 0,
        }
    }

    #[inline]
    fn zone_negative_nan_possible(&self, i: usize) -> bool {
        match self.neg_nan_count(i) {
            Some(neg) => neg > 0,
            None => self.nan_counts[i] > 0,
        }
    }

    /// Reconstruct the persisted Arrow `RecordBatch` with exact Stock schema
    /// (`negative_nan_count` nullable on both V0 and V1; metadata carries `rows_per_zone`).
    pub(super) fn to_record_batch(&self, rows_per_zone: u64) -> Result<RecordBatch> {
        let negative_nan_count: ArrayRef = match &self.negative_nan_counts {
            Some(buf) => Arc::new(UInt32Array::new(buf.clone(), None)),
            None => Arc::new(UInt32Array::from_iter(
                (0..self.num_zones).map(|i| self.neg_nan_count(i)),
            )),
        };

        let min_out = normalize_column_for_batch(&self.min_col, &self.data_type, self.num_zones)?;
        let max_out = normalize_column_for_batch(&self.max_col, &self.data_type, self.num_zones)?;

        static FIXED_ZONE_FIELDS: OnceLock<[FieldRef; 6]> = OnceLock::new();
        let fixed = FIXED_ZONE_FIELDS.get_or_init(|| {
            [
                Arc::new(Field::new("null_count", DataType::UInt32, false)),
                Arc::new(Field::new("nan_count", DataType::UInt32, false)),
                Arc::new(Field::new("negative_nan_count", DataType::UInt32, true)),
                Arc::new(Field::new("fragment_id", DataType::UInt64, false)),
                Arc::new(Field::new("zone_start", DataType::UInt64, false)),
                Arc::new(Field::new("zone_length", DataType::UInt64, false)),
            ]
        });

        let mut metadata = HashMap::with_capacity(1);
        metadata.insert("rows_per_zone".to_string(), rows_per_zone.to_string());
        let schema = Arc::new(Schema::new_with_metadata(
            vec![
                Arc::new(Field::new("min", min_out.data_type().clone(), true)),
                Arc::new(Field::new("max", max_out.data_type().clone(), true)),
                Arc::clone(&fixed[0]),
                Arc::clone(&fixed[1]),
                Arc::clone(&fixed[2]),
                Arc::clone(&fixed[3]),
                Arc::clone(&fixed[4]),
                Arc::clone(&fixed[5]),
            ],
            metadata,
        ));

        RecordBatch::try_new(
            schema,
            vec![
                min_out,
                max_out,
                Arc::new(UInt32Array::new(self.null_counts.clone(), None)),
                Arc::new(UInt32Array::new(self.nan_counts.clone(), None)),
                negative_nan_count,
                Arc::new(UInt64Array::new(self.fragment_ids.clone(), None)),
                Arc::new(UInt64Array::new(self.zone_starts.clone(), None)),
                Arc::new(UInt64Array::new(self.zone_lengths.clone(), None)),
            ],
        )
        .map_err(|err| {
            Error::invalid_input(format!("failed to build zone statistics batch: {err}"))
        })
    }

    /// Materialize `Vec<ZoneMapStatistics>` lazily (used only for cold maintenance
    /// paths like `update` / `merge_zonemap_indices*` and `#[cfg(test)]`).
    pub(super) fn to_zone_statistics(&self) -> Result<Vec<ZoneMapStatistics>> {
        let mut zones = Vec::with_capacity(self.num_zones);
        let is_nested = self.data_type.is_nested();
        for i in 0..self.num_zones {
            let (min, max) = if is_nested {
                (
                    ScalarValue::try_new_null(&self.data_type)?,
                    ScalarValue::try_new_null(&self.data_type)?,
                )
            } else {
                (
                    ScalarValue::try_from_array(self.min_col.as_ref(), i)?,
                    ScalarValue::try_from_array(self.max_col.as_ref(), i)?,
                )
            };
            zones.push(ZoneMapStatistics {
                min,
                max,
                null_count: self.null_counts[i],
                nan_count: self.nan_counts[i],
                negative_nan_count: self.neg_nan_count(i),
                bound: ZoneBound {
                    fragment_id: self.fragment_ids[i],
                    start: self.zone_starts[i],
                    length: self.zone_lengths[i] as usize,
                },
            });
        }
        Ok(zones)
    }

    pub(super) fn zone_summaries(&self) -> Vec<ZoneSummary> {
        let is_nested = self.data_type.is_nested();
        (0..self.num_zones)
            .map(|i| {
                let (min, max) = if is_nested {
                    (
                        ScalarValue::try_new_null(&self.data_type)
                            .expect("null scalar for nested type"),
                        ScalarValue::try_new_null(&self.data_type)
                            .expect("null scalar for nested type"),
                    )
                } else {
                    (
                        ScalarValue::try_from_array(self.min_col.as_ref(), i)
                            .expect("valid min scalar"),
                        ScalarValue::try_from_array(self.max_col.as_ref(), i)
                            .expect("valid max scalar"),
                    )
                };
                ZoneSummary {
                    bound: ZoneBound {
                        fragment_id: self.fragment_ids[i],
                        start: self.zone_starts[i],
                        length: self.zone_lengths[i] as usize,
                    },
                    min,
                    max,
                    null_count: self.null_counts[i],
                    nan_count: self.nan_counts[i],
                }
            })
            .collect()
    }

    /// Global `[min, max]` folded across one or more `ZoneMapSoa` segments with
    /// exact Stock `ZoneMapIndex::value_range_over` semantics.
    pub(super) fn value_range_over<'a>(
        segments: impl IntoIterator<Item = &'a Self>,
    ) -> Option<(ScalarValue, ScalarValue)> {
        let mut min: Option<ScalarValue> = None;
        let mut max: Option<ScalarValue> = None;

        for seg in segments {
            if seg.data_type.is_nested()
                || seg.has_any_nan
                || matches!(
                    seg.bounds,
                    ZoneBoundsSoa::F64 {
                        has_any_nan_bound: true,
                        ..
                    } | ZoneBoundsSoa::F32 {
                        has_any_nan_bound: true,
                        ..
                    } | ZoneBoundsSoa::F16 {
                        has_any_nan_bound: true,
                        ..
                    }
                )
                || seg.missing_bounds_comparable.iter().any(|&w| w != 0)
            {
                return None;
            }
            for i in 0..seg.num_zones {
                if seg.min_col.is_valid(i) {
                    let z_min = ScalarValue::try_from_array(seg.min_col.as_ref(), i).ok()?;
                    if !z_min.is_null()
                        && min
                            .as_ref()
                            .is_none_or(|cur| z_min.partial_cmp(cur).is_some_and(|o| o.is_lt()))
                    {
                        min = Some(z_min);
                    }
                }
                if seg.max_col.is_valid(i) {
                    let z_max = ScalarValue::try_from_array(seg.max_col.as_ref(), i).ok()?;
                    if !z_max.is_null()
                        && max
                            .as_ref()
                            .is_none_or(|cur| z_max.partial_cmp(cur).is_some_and(|o| o.is_gt()))
                    {
                        max = Some(z_max);
                    }
                }
            }
        }
        min.zip(max)
    }

    /// Evaluate `query` over all zones and materialize matching row ranges into
    /// `SearchResult::AtMost` (exact parity with `search_zones`).
    pub(super) fn search_zones(
        &self,
        query: &SargableQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        metrics.record_comparisons(self.num_zones);
        let matched = self.evaluate_zones_mask(query)?;
        let mut row_addr_tree_map = RowAddrTreeMap::new();
        for (word_idx, mut bits) in matched.into_iter().enumerate() {
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let i = word_idx * 64 + tz;
                if i < self.num_zones {
                    let start = (self.fragment_ids[i] << 32) + self.zone_starts[i];
                    let end = start + self.zone_lengths[i];
                    row_addr_tree_map.insert_range(start..end);
                }
                bits &= bits - 1;
            }
        }
        Ok(SearchResult::at_most(row_addr_tree_map))
    }

    /// Materialize all zone row spans unconditionally (used for `DataType::Null` `IS NULL`).
    pub(super) fn all_zone_spans(&self, metrics: &dyn MetricsCollector) -> RowAddrTreeMap {
        metrics.record_comparisons(self.num_zones);
        let mut row_addr_tree_map = RowAddrTreeMap::new();
        for i in 0..self.num_zones {
            let start = (self.fragment_ids[i] << 32) + self.zone_starts[i];
            let end = start + self.zone_lengths[i];
            row_addr_tree_map.insert_range(start..end);
        }
        row_addr_tree_map
    }

    /// Collect candidate fragment IDs with exact `matching_zone_fragments` error
    /// and zero-length short-circuit parity.
    pub(super) fn candidate_fragment_ids(
        &self,
        query: &SargableQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<RoaringBitmap> {
        if self.num_zones == 0 {
            metrics.record_comparisons(0);
            return Ok(RoaringBitmap::new());
        }

        // Exact Stock traversal order for `FullTextSearch` on ordinary columns:
        // check `u32::try_from(fragment_id)` per zone; only return `NotSupported`
        // once a non-empty zone is actually reached (so an all-zero-length column
        // with valid fragment IDs returns `Ok(empty)`).
        if self.data_type != DataType::Null
            && !self.data_type.is_nested()
            && matches!(query, SargableQuery::FullTextSearch(_))
        {
            for i in 0..self.num_zones {
                let _ = u32::try_from(self.fragment_ids[i]).map_err(|_| {
                    Error::invalid_input(format!(
                        "Invalid zone fragment ID {}",
                        self.fragment_ids[i]
                    ))
                })?;
                if self.zone_lengths[i] != 0 {
                    return Err(Error::not_supported_source(
                        "full text search is not supported for zonemap indexes".into(),
                    ));
                }
            }
            metrics.record_comparisons(0);
            return Ok(RoaringBitmap::new());
        }

        // Validate every fragment ID up front (matching `matching_zone_fragments`
        // error behavior even for non-matching or zero-length zones) and check
        // whether any non-empty zone exists.
        let mut has_non_empty = false;
        for i in 0..self.num_zones {
            let _ = u32::try_from(self.fragment_ids[i]).map_err(|_| {
                Error::invalid_input(format!("Invalid zone fragment ID {}", self.fragment_ids[i]))
            })?;
            if self.zone_lengths[i] != 0 {
                has_non_empty = true;
            }
        }
        if !has_non_empty {
            metrics.record_comparisons(0);
            return Ok(RoaringBitmap::new());
        }

        let matched = self.evaluate_zones_mask(query)?;
        metrics.record_comparisons(self.num_zones);
        let mut fragments = RoaringBitmap::new();
        for (word_idx, mut bits) in matched.into_iter().enumerate() {
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let i = word_idx * 64 + tz;
                if i < self.num_zones && self.zone_lengths[i] != 0 {
                    fragments.insert(self.fragment_ids[i] as u32);
                }
                bits &= bits - 1;
            }
        }
        Ok(fragments)
    }

    /// Evaluate `query` over all `num_zones` zones, returning a bitmask (`1` bit per zone)
    /// with unused tail bits `>= num_zones` guaranteed to be `0`.
    pub(super) fn evaluate_zones_mask(&self, query: &SargableQuery) -> Result<Vec<u64>> {
        let z = self.num_zones;
        let mut matched = vec![0u64; z.div_ceil(64)];
        if z == 0 {
            return Ok(matched);
        }

        // Special case 1: DataType::Null (exact Stock order, before FullTextSearch)
        if self.data_type == DataType::Null {
            let keep_all = match query {
                SargableQuery::IsNull() => true,
                SargableQuery::Equals(target) => target.is_null(),
                SargableQuery::IsIn(values) => values.logical_null_count() > 0,
                _ => false,
            };
            if keep_all {
                set_all_zones(&mut matched, z);
            }
            return Ok(matched);
        }

        // Special case 2: Nested types (exact Stock order, before FullTextSearch)
        if self.data_type.is_nested() {
            for i in 0..z {
                let nc = self.null_counts[i];
                let all_null = u64::from(nc) == self.zone_lengths[i];
                let hit = match query {
                    SargableQuery::IsNull() => nc > 0,
                    SargableQuery::Equals(target) => {
                        if target.is_null() {
                            nc > 0
                        } else {
                            !all_null
                        }
                    }
                    SargableQuery::IsIn(values) => {
                        if values.logical_null_count() < values.len() {
                            !all_null
                        } else {
                            nc > 0
                        }
                    }
                    _ => !all_null,
                };
                if hit {
                    matched[i / 64] |= 1u64 << (i % 64);
                }
            }
            return Ok(matched);
        }

        match query {
            SargableQuery::FullTextSearch(_) => Err(Error::not_supported_source(
                "full text search is not supported for zonemap indexes".into(),
            )),
            SargableQuery::IsNull() => {
                self.or_null_zones(&mut matched);
                Ok(matched)
            }
            SargableQuery::Equals(target) => {
                self.eval_equals(target, &mut matched)?;
                Ok(matched)
            }
            SargableQuery::Range(start, end) => {
                self.eval_range(start, end, &mut matched)?;
                Ok(matched)
            }
            SargableQuery::IsIn(values) => {
                self.eval_is_in(values, &mut matched)?;
                Ok(matched)
            }
            SargableQuery::LikePrefix(prefix) => {
                self.eval_like_prefix(prefix, &mut matched)?;
                Ok(matched)
            }
        }
    }

    #[inline]
    fn or_null_zones(&self, matched: &mut [u64]) {
        for (i, &nc) in self.null_counts.iter().enumerate() {
            if nc > 0 {
                matched[i / 64] |= 1u64 << (i % 64);
            }
        }
    }

    #[inline]
    fn or_missing_comparable(&self, matched: &mut [u64]) {
        for (m, &mc) in matched.iter_mut().zip(&self.missing_bounds_comparable) {
            *m |= mc;
        }
    }

    #[inline]
    fn or_positive_nan_zones(&self, matched: &mut [u64]) {
        for i in 0..self.num_zones {
            if self.zone_positive_nan_possible(i) {
                matched[i / 64] |= 1u64 << (i % 64);
            }
        }
    }

    #[inline]
    fn or_negative_nan_zones(&self, matched: &mut [u64]) {
        for i in 0..self.num_zones {
            if self.zone_negative_nan_possible(i) {
                matched[i / 64] |= 1u64 << (i % 64);
            }
        }
    }

    fn eval_equals(&self, target: &ScalarValue, matched: &mut [u64]) -> Result<()> {
        if target.is_null() {
            self.or_null_zones(matched);
            return Ok(());
        }
        if ZoneMapIndex::scalar_is_nan(target) {
            if ZoneMapIndex::scalar_is_negative_nan(target) {
                self.or_negative_nan_zones(matched);
            } else {
                self.or_positive_nan_zones(matched);
            }
            return Ok(());
        }

        match &self.bounds {
            ZoneBoundsSoa::I64 { mins, maxs } => {
                if let Some(v) = extract_i64_bound(target, &self.data_type) {
                    eval_i64_independent_simd(
                        mins,
                        maxs,
                        Some(v),
                        Some(v),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::U64 { mins, maxs } => {
                if let ScalarValue::UInt64(Some(v)) = target {
                    eval_u64_independent_simd(
                        mins,
                        maxs,
                        Some(*v),
                        Some(*v),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::I32 { mins, maxs } => {
                if let Some(v) = extract_i32_bound(target, &self.data_type) {
                    eval_i32_independent_simd(
                        mins,
                        maxs,
                        Some(v),
                        Some(v),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::U32 { mins, maxs } => {
                if let ScalarValue::UInt32(Some(v)) = target {
                    eval_u32_independent_simd(
                        mins,
                        maxs,
                        Some(*v),
                        Some(*v),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::F64 {
                mins_sortable,
                maxs_sortable,
                has_any_nan_bound,
            } if !*has_any_nan_bound => {
                if let ScalarValue::Float64(Some(v)) = target {
                    let k = f64_to_sortable_i64(*v);
                    eval_i64_independent_simd(
                        mins_sortable,
                        maxs_sortable,
                        Some(k),
                        Some(k),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::F32 {
                mins_sortable,
                maxs_sortable,
                has_any_nan_bound,
            } if !*has_any_nan_bound => {
                if let ScalarValue::Float32(Some(v)) = target {
                    let k = f32_to_sortable_i32(*v);
                    eval_i32_independent_simd(
                        mins_sortable,
                        maxs_sortable,
                        Some(k),
                        Some(k),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::F16 {
                mins_sortable,
                maxs_sortable,
                has_any_nan_bound,
            } if !*has_any_nan_bound => {
                if let ScalarValue::Float16(Some(v)) = target {
                    let k = f16_to_sortable_i32(*v);
                    eval_i32_independent_simd(
                        mins_sortable,
                        maxs_sortable,
                        Some(k),
                        Some(k),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::I16 { mins, maxs } => {
                if let ScalarValue::Int16(Some(v)) = target {
                    eval_ord_independent(
                        mins,
                        maxs,
                        Some((*v, true)),
                        Some((*v, true)),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::U16 { mins, maxs } => {
                if let ScalarValue::UInt16(Some(v)) = target {
                    eval_ord_independent(
                        mins,
                        maxs,
                        Some((*v, true)),
                        Some((*v, true)),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::I8 { mins, maxs } => {
                if let ScalarValue::Int8(Some(v)) = target {
                    eval_ord_independent(
                        mins,
                        maxs,
                        Some((*v, true)),
                        Some((*v, true)),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::U8 { mins, maxs } => {
                if let ScalarValue::UInt8(Some(v)) = target {
                    eval_ord_independent(
                        mins,
                        maxs,
                        Some((*v, true)),
                        Some((*v, true)),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::Decimal128 {
                mins,
                maxs,
                precision,
                scale,
            } => {
                if let ScalarValue::Decimal128(Some(v), p, s) = target
                    && *p == *precision
                    && *s == *scale
                {
                    eval_ord_independent(
                        mins,
                        maxs,
                        Some((*v, true)),
                        Some((*v, true)),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::Decimal256 {
                mins,
                maxs,
                precision,
                scale,
            } => {
                if let ScalarValue::Decimal256(Some(v), p, s) = target
                    && *p == *precision
                    && *s == *scale
                {
                    eval_ord_independent(
                        mins,
                        maxs,
                        Some((*v, true)),
                        Some((*v, true)),
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    return Ok(());
                }
            }
            ZoneBoundsSoa::Bool => {
                if let ScalarValue::Boolean(Some(v)) = target {
                    self.eval_bool_range(Some((*v, true)), Some((*v, true)), matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::VarLen {
                min_prefixes,
                max_prefixes,
            } => {
                if let Some(tb) = extract_var_bound(target, &self.data_type) {
                    self.eval_varlen_range(
                        min_prefixes,
                        max_prefixes,
                        Some((tb, true)),
                        Some((tb, true)),
                        matched,
                    );
                    return Ok(());
                }
            }
            _ => {}
        }

        // General fallback (Generic types, legacy V0 NaN-bound floats, or variant mismatch)
        for i in 0..self.num_zones {
            if !self.has_both(i) {
                if self.zone_has_comparable_values(i) {
                    matched[i / 64] |= 1u64 << (i % 64);
                }
                continue;
            }
            let mn = ScalarValue::try_from_array(self.min_col.as_ref(), i)?;
            let mx = ScalarValue::try_from_array(self.max_col.as_ref(), i)?;
            if target >= &mn && target <= &mx {
                matched[i / 64] |= 1u64 << (i % 64);
            }
        }
        Ok(())
    }

    fn eval_range(
        &self,
        start: &Bound<ScalarValue>,
        end: &Bound<ScalarValue>,
        matched: &mut [u64],
    ) -> Result<()> {
        // Exact Stock NaN range-bound short-circuits (zonemap.rs:795-847)
        match start {
            Bound::Included(s) | Bound::Excluded(s) if ZoneMapIndex::scalar_is_nan(s) => {
                let neg = ZoneMapIndex::scalar_is_negative_nan(s);
                for i in 0..self.num_zones {
                    let hit = if neg {
                        self.zone_non_null_possible(i)
                    } else {
                        self.zone_positive_nan_possible(i)
                    };
                    if hit {
                        matched[i / 64] |= 1u64 << (i % 64);
                    }
                }
                return Ok(());
            }
            _ => {}
        }
        match end {
            Bound::Included(e) | Bound::Excluded(e) if ZoneMapIndex::scalar_is_nan(e) => {
                let neg = ZoneMapIndex::scalar_is_negative_nan(e);
                for i in 0..self.num_zones {
                    let hit = if neg {
                        self.zone_negative_nan_possible(i)
                    } else {
                        self.zone_non_null_possible(i)
                    };
                    if hit {
                        matched[i / 64] |= 1u64 << (i % 64);
                    }
                }
                return Ok(());
            }
            _ => {}
        }

        let start_unbounded = matches!(start, Bound::Unbounded);
        let end_unbounded = matches!(end, Bound::Unbounded);

        let apply_unbounded_nans = |matched: &mut [u64]| {
            if self.has_any_nan {
                if end_unbounded {
                    self.or_positive_nan_zones(matched);
                }
                if start_unbounded {
                    self.or_negative_nan_zones(matched);
                }
            }
        };

        match &self.bounds {
            ZoneBoundsSoa::I64 { mins, maxs } => {
                if let Some((lo, hi)) = parse_i64_range_bounds(start, end, &self.data_type) {
                    eval_i64_independent_simd(
                        mins,
                        maxs,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::U64 { mins, maxs } => {
                if let Some((lo, hi)) = parse_u64_range_bounds(start, end) {
                    eval_u64_independent_simd(
                        mins,
                        maxs,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::I32 { mins, maxs } => {
                if let Some((lo, hi)) = parse_i32_range_bounds(start, end, &self.data_type) {
                    eval_i32_independent_simd(
                        mins,
                        maxs,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::U32 { mins, maxs } => {
                if let Some((lo, hi)) = parse_u32_range_bounds(start, end) {
                    eval_u32_independent_simd(
                        mins,
                        maxs,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::F64 {
                mins_sortable,
                maxs_sortable,
                has_any_nan_bound,
            } if !*has_any_nan_bound => {
                if let Some((lo, hi)) = parse_f64_sortable_range_bounds(start, end) {
                    eval_i64_independent_simd(
                        mins_sortable,
                        maxs_sortable,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::F32 {
                mins_sortable,
                maxs_sortable,
                has_any_nan_bound,
            } if !*has_any_nan_bound => {
                if let Some((lo, hi)) = parse_f32_sortable_range_bounds(start, end) {
                    eval_i32_independent_simd(
                        mins_sortable,
                        maxs_sortable,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::F16 {
                mins_sortable,
                maxs_sortable,
                has_any_nan_bound,
            } if !*has_any_nan_bound => {
                if let Some((lo, hi)) = parse_f16_sortable_range_bounds(start, end) {
                    eval_i32_independent_simd(
                        mins_sortable,
                        maxs_sortable,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::I16 { mins, maxs } => {
                if let Some((lo, hi)) = parse_ord_range_bounds(start, end, |s| match s {
                    ScalarValue::Int16(Some(v)) => Some(*v),
                    _ => None,
                }) {
                    eval_ord_independent(
                        mins,
                        maxs,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::U16 { mins, maxs } => {
                if let Some((lo, hi)) = parse_ord_range_bounds(start, end, |s| match s {
                    ScalarValue::UInt16(Some(v)) => Some(*v),
                    _ => None,
                }) {
                    eval_ord_independent(
                        mins,
                        maxs,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::I8 { mins, maxs } => {
                if let Some((lo, hi)) = parse_ord_range_bounds(start, end, |s| match s {
                    ScalarValue::Int8(Some(v)) => Some(*v),
                    _ => None,
                }) {
                    eval_ord_independent(
                        mins,
                        maxs,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::U8 { mins, maxs } => {
                if let Some((lo, hi)) = parse_ord_range_bounds(start, end, |s| match s {
                    ScalarValue::UInt8(Some(v)) => Some(*v),
                    _ => None,
                }) {
                    eval_ord_independent(
                        mins,
                        maxs,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::Decimal128 {
                mins,
                maxs,
                precision,
                scale,
            } => {
                if let Some((lo, hi)) = parse_ord_range_bounds(start, end, |s| match s {
                    ScalarValue::Decimal128(Some(v), p, sc)
                        if *p == *precision && *sc == *scale =>
                    {
                        Some(*v)
                    }
                    _ => None,
                }) {
                    eval_ord_independent(
                        mins,
                        maxs,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::Decimal256 {
                mins,
                maxs,
                precision,
                scale,
            } => {
                if let Some((lo, hi)) = parse_ord_range_bounds(start, end, |s| match s {
                    ScalarValue::Decimal256(Some(v), p, sc)
                        if *p == *precision && *sc == *scale =>
                    {
                        Some(*v)
                    }
                    _ => None,
                }) {
                    eval_ord_independent(
                        mins,
                        maxs,
                        lo,
                        hi,
                        &self.has_both_bounds,
                        &self.missing_bounds_comparable,
                        matched,
                    );
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::Bool => {
                if let Some((lo, hi)) = parse_ord_range_bounds(start, end, |s| match s {
                    ScalarValue::Boolean(Some(v)) => Some(*v),
                    _ => None,
                }) {
                    self.eval_bool_range(lo, hi, matched);
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            ZoneBoundsSoa::VarLen {
                min_prefixes,
                max_prefixes,
            } => {
                let lo = match start {
                    Bound::Unbounded => Some(None),
                    Bound::Included(s) => {
                        extract_var_bound(s, &self.data_type).map(|b| Some((b, true)))
                    }
                    Bound::Excluded(s) => {
                        extract_var_bound(s, &self.data_type).map(|b| Some((b, false)))
                    }
                };
                let hi = match end {
                    Bound::Unbounded => Some(None),
                    Bound::Included(e) => {
                        extract_var_bound(e, &self.data_type).map(|b| Some((b, true)))
                    }
                    Bound::Excluded(e) => {
                        extract_var_bound(e, &self.data_type).map(|b| Some((b, false)))
                    }
                };
                if let (Some(lo), Some(hi)) = (lo, hi) {
                    self.eval_varlen_range(min_prefixes, max_prefixes, lo, hi, matched);
                    apply_unbounded_nans(matched);
                    return Ok(());
                }
            }
            _ => {}
        }

        // General fallback (Generic types, legacy V0 NaN-bound floats, or variant mismatch / null bounds)
        for i in 0..self.num_zones {
            let ordinary_possible = if !self.has_both(i) {
                self.zone_has_comparable_values(i)
            } else {
                let mn = ScalarValue::try_from_array(self.min_col.as_ref(), i)?;
                let mx = ScalarValue::try_from_array(self.max_col.as_ref(), i)?;
                let above_start = match start {
                    Bound::Unbounded => true,
                    Bound::Included(s) => !ZoneMapIndex::scalar_is_finite_bound(&mx) || &mx >= s,
                    Bound::Excluded(s) => !ZoneMapIndex::scalar_is_finite_bound(&mx) || &mx > s,
                };
                let below_end = match end {
                    Bound::Unbounded => true,
                    Bound::Included(e) => !ZoneMapIndex::scalar_is_finite_bound(&mn) || &mn <= e,
                    Bound::Excluded(e) => !ZoneMapIndex::scalar_is_finite_bound(&mn) || &mn < e,
                };
                above_start && below_end
            };
            let pos_nan = end_unbounded && self.zone_positive_nan_possible(i);
            let neg_nan = start_unbounded && self.zone_negative_nan_possible(i);
            if ordinary_possible || pos_nan || neg_nan {
                matched[i / 64] |= 1u64 << (i % 64);
            }
        }
        Ok(())
    }

    fn eval_is_in(&self, values: &ArrayRef, matched: &mut [u64]) -> Result<()> {
        let nulls = values.logical_null_count();
        if nulls > 0 {
            self.or_null_zones(matched);
        }
        if nulls == values.len() {
            return Ok(());
        }

        // Exact Stock non-floating missing-extrema rule (`zonemap.rs:902-904`):
        // checked BEFORE BorrowedBytes variant-mismatch early return.
        if !values.data_type().is_floating() {
            self.or_missing_comparable(matched);
        }

        if values.data_type() == &self.data_type {
            match &self.bounds {
                ZoneBoundsSoa::I64 { mins, maxs } => {
                    let mut probes = collect_i64_probes(values, &self.data_type);
                    eval_i64_in_simd(mins, maxs, &mut probes, &self.has_both_bounds, matched);
                    return Ok(());
                }
                ZoneBoundsSoa::U64 { mins, maxs } => {
                    let mut probes: Vec<u64> = values
                        .as_primitive::<types::UInt64Type>()
                        .iter()
                        .flatten()
                        .collect();
                    eval_u64_in_simd(mins, maxs, &mut probes, &self.has_both_bounds, matched);
                    return Ok(());
                }
                ZoneBoundsSoa::I32 { mins, maxs } => {
                    let mut probes = collect_i32_probes(values, &self.data_type);
                    eval_i32_in_simd(mins, maxs, &mut probes, &self.has_both_bounds, matched);
                    return Ok(());
                }
                ZoneBoundsSoa::U32 { mins, maxs } => {
                    let mut probes: Vec<u32> = values
                        .as_primitive::<types::UInt32Type>()
                        .iter()
                        .flatten()
                        .collect();
                    eval_u32_in_simd(mins, maxs, &mut probes, &self.has_both_bounds, matched);
                    return Ok(());
                }
                ZoneBoundsSoa::F64 {
                    mins_sortable,
                    maxs_sortable,
                    has_any_nan_bound,
                } if !*has_any_nan_bound => {
                    let mut has_pos_nan = false;
                    let mut has_neg_nan = false;
                    let mut finite_probes = Vec::with_capacity(values.len() - nulls);
                    for v in values.as_primitive::<types::Float64Type>().iter().flatten() {
                        if v.is_nan() {
                            if v.is_sign_negative() {
                                has_neg_nan = true;
                            } else {
                                has_pos_nan = true;
                            }
                        } else {
                            finite_probes.push(f64_to_sortable_i64(v));
                        }
                    }
                    if has_pos_nan {
                        self.or_positive_nan_zones(matched);
                    }
                    if has_neg_nan {
                        self.or_negative_nan_zones(matched);
                    }
                    if !finite_probes.is_empty() {
                        self.or_missing_comparable(matched);
                        eval_i64_in_simd(
                            mins_sortable,
                            maxs_sortable,
                            &mut finite_probes,
                            &self.has_both_bounds,
                            matched,
                        );
                    }
                    return Ok(());
                }
                ZoneBoundsSoa::F32 {
                    mins_sortable,
                    maxs_sortable,
                    has_any_nan_bound,
                } if !*has_any_nan_bound => {
                    let mut has_pos_nan = false;
                    let mut has_neg_nan = false;
                    let mut finite_probes = Vec::with_capacity(values.len() - nulls);
                    for v in values.as_primitive::<types::Float32Type>().iter().flatten() {
                        if v.is_nan() {
                            if v.is_sign_negative() {
                                has_neg_nan = true;
                            } else {
                                has_pos_nan = true;
                            }
                        } else {
                            finite_probes.push(f32_to_sortable_i32(v));
                        }
                    }
                    if has_pos_nan {
                        self.or_positive_nan_zones(matched);
                    }
                    if has_neg_nan {
                        self.or_negative_nan_zones(matched);
                    }
                    if !finite_probes.is_empty() {
                        self.or_missing_comparable(matched);
                        eval_i32_in_simd(
                            mins_sortable,
                            maxs_sortable,
                            &mut finite_probes,
                            &self.has_both_bounds,
                            matched,
                        );
                    }
                    return Ok(());
                }
                ZoneBoundsSoa::F16 {
                    mins_sortable,
                    maxs_sortable,
                    has_any_nan_bound,
                } if !*has_any_nan_bound => {
                    let mut has_pos_nan = false;
                    let mut has_neg_nan = false;
                    let mut finite_probes = Vec::with_capacity(values.len() - nulls);
                    for v in values.as_primitive::<types::Float16Type>().iter().flatten() {
                        if v.is_nan() {
                            if v.is_sign_negative() {
                                has_neg_nan = true;
                            } else {
                                has_pos_nan = true;
                            }
                        } else {
                            finite_probes.push(f16_to_sortable_i32(v));
                        }
                    }
                    if has_pos_nan {
                        self.or_positive_nan_zones(matched);
                    }
                    if has_neg_nan {
                        self.or_negative_nan_zones(matched);
                    }
                    if !finite_probes.is_empty() {
                        self.or_missing_comparable(matched);
                        eval_i32_in_simd(
                            mins_sortable,
                            maxs_sortable,
                            &mut finite_probes,
                            &self.has_both_bounds,
                            matched,
                        );
                    }
                    return Ok(());
                }
                ZoneBoundsSoa::I16 { mins, maxs } => {
                    let mut probes: Vec<i16> = values
                        .as_primitive::<types::Int16Type>()
                        .iter()
                        .flatten()
                        .collect();
                    eval_ord_in(mins, maxs, &mut probes, &self.has_both_bounds, matched);
                    return Ok(());
                }
                ZoneBoundsSoa::U16 { mins, maxs } => {
                    let mut probes: Vec<u16> = values
                        .as_primitive::<types::UInt16Type>()
                        .iter()
                        .flatten()
                        .collect();
                    eval_ord_in(mins, maxs, &mut probes, &self.has_both_bounds, matched);
                    return Ok(());
                }
                ZoneBoundsSoa::I8 { mins, maxs } => {
                    let mut probes: Vec<i8> = values
                        .as_primitive::<types::Int8Type>()
                        .iter()
                        .flatten()
                        .collect();
                    eval_ord_in(mins, maxs, &mut probes, &self.has_both_bounds, matched);
                    return Ok(());
                }
                ZoneBoundsSoa::U8 { mins, maxs } => {
                    let mut probes: Vec<u8> = values
                        .as_primitive::<types::UInt8Type>()
                        .iter()
                        .flatten()
                        .collect();
                    eval_ord_in(mins, maxs, &mut probes, &self.has_both_bounds, matched);
                    return Ok(());
                }
                ZoneBoundsSoa::Decimal128 { mins, maxs, .. } => {
                    let mut probes: Vec<i128> = values
                        .as_primitive::<types::Decimal128Type>()
                        .iter()
                        .flatten()
                        .collect();
                    eval_ord_in(mins, maxs, &mut probes, &self.has_both_bounds, matched);
                    return Ok(());
                }
                ZoneBoundsSoa::Decimal256 { mins, maxs, .. } => {
                    let mut probes: Vec<i256> = values
                        .as_primitive::<types::Decimal256Type>()
                        .iter()
                        .flatten()
                        .collect();
                    eval_ord_in(mins, maxs, &mut probes, &self.has_both_bounds, matched);
                    return Ok(());
                }
                ZoneBoundsSoa::Bool => {
                    let mut has_false = false;
                    let mut has_true = false;
                    for v in values.as_boolean().iter().flatten() {
                        if v {
                            has_true = true;
                        } else {
                            has_false = true;
                        }
                        if has_false && has_true {
                            break;
                        }
                    }
                    if has_false {
                        self.eval_bool_range(Some((false, true)), Some((false, true)), matched);
                    }
                    if has_true {
                        self.eval_bool_range(Some((true, true)), Some((true, true)), matched);
                    }
                    return Ok(());
                }
                ZoneBoundsSoa::VarLen {
                    min_prefixes,
                    max_prefixes,
                } => {
                    let mut probes: Vec<&[u8]> = Vec::with_capacity(values.len() - nulls);
                    for row in 0..values.len() {
                        if values.is_valid(row) {
                            probes.push(var_slice(values.as_ref(), row));
                        }
                    }
                    self.eval_varlen_in(min_prefixes, max_prefixes, &mut probes, matched);
                    return Ok(());
                }
                _ => {}
            }
        }

        // BorrowedBytes fast-path for mismatched VarLen variants, FixedSizeBinary,
        // Dictionary-encoded bytes, and heterogeneous bytes-typed min/max columns
        // (exact parity with `zonemap.rs:820-838` and `in_list_bytes.rs`).
        if is_borrowed_bytes_type(self.min_col.data_type())
            && is_borrowed_bytes_type(self.max_col.data_type())
        {
            let compatible = values.data_type() == self.min_col.data_type()
                || matches!(
                    (values.data_type(), self.min_col.data_type()),
                    (DataType::FixedSizeBinary(_), DataType::FixedSizeBinary(_))
                );
            if !compatible {
                // Bounded BorrowedBytes zones always return false on variant mismatch
                // (`zonemap.rs:820-833`). For non-floating probes, missing-extrema
                // comparable zones were already OR'd above. For floating probes,
                // Stock skips the BorrowedBytes block on missing-extrema zones and
                // evaluates NaN / finite probes against each missing-extrema zone.
                if values.data_type().is_floating() {
                    let mut has_pos_nan = false;
                    let mut has_neg_nan = false;
                    let mut has_finite = false;
                    for row in 0..values.len() {
                        let value = ScalarValue::try_from_array(values, row)?;
                        if value.is_null() {
                            continue;
                        }
                        if ZoneMapIndex::scalar_is_nan(&value) {
                            if ZoneMapIndex::scalar_is_negative_nan(&value) {
                                has_neg_nan = true;
                            } else {
                                has_pos_nan = true;
                            }
                        } else {
                            has_finite = true;
                        }
                    }
                    if has_finite {
                        self.or_missing_comparable(matched);
                    }
                    if (has_pos_nan || has_neg_nan) && self.has_any_nan {
                        for i in 0..self.num_zones {
                            if !self.has_both(i)
                                && ((has_pos_nan && self.zone_positive_nan_possible(i))
                                    || (has_neg_nan && self.zone_negative_nan_possible(i)))
                            {
                                matched[i / 64] |= 1u64 << (i % 64);
                            }
                        }
                    }
                }
                return Ok(());
            }
            let probes: Vec<BorrowedBytes<'_>> = (0..values.len())
                .filter(|&row| values.is_valid(row))
                .filter_map(|row| BorrowedBytes::from_array(values.as_ref(), row))
                .collect();
            for i in 0..self.num_zones {
                if !self.has_both(i) {
                    continue;
                }
                if let (Some(mn), Some(mx)) = (
                    BorrowedBytes::from_array(self.min_col.as_ref(), i),
                    BorrowedBytes::from_array(self.max_col.as_ref(), i),
                ) && probes.iter().any(|&p| mn <= p && p <= mx)
                {
                    matched[i / 64] |= 1u64 << (i % 64);
                }
            }
            return Ok(());
        }

        // General fallback (Float16, legacy V0 NaN-bound floats, Int8/16, UInt8/16, Boolean,
        // Decimal128/256, Dictionary, or mismatched primitive variants) — exact parity with
        // `zonemap.rs:927-952`.
        let probes: Vec<ScalarValue> = (0..values.len())
            .map(|row| ScalarValue::try_from_array(values, row))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let is_floating_values = values.data_type().is_floating();
        for i in 0..self.num_zones {
            let missing_extrema = !self.has_both(i);
            let (mn, mx, has_bounds) = if missing_extrema {
                (None, None, false)
            } else {
                let mn = ScalarValue::try_from_array(self.min_col.as_ref(), i)?;
                let mx = ScalarValue::try_from_array(self.max_col.as_ref(), i)?;
                let has_bounds = if is_floating_values {
                    !(mn.is_null() || ZoneMapIndex::scalar_is_nan(&mn))
                } else {
                    !(mn.is_null()
                        || ZoneMapIndex::scalar_is_nan(&mn)
                        || mx.is_null()
                        || ZoneMapIndex::scalar_is_nan(&mx))
                };
                (Some(mn), Some(mx), has_bounds)
            };
            for value in &probes {
                if value.is_null() {
                    continue;
                }
                let hit = if ZoneMapIndex::scalar_is_nan(value) {
                    if ZoneMapIndex::scalar_is_negative_nan(value) {
                        self.zone_negative_nan_possible(i)
                    } else {
                        self.zone_positive_nan_possible(i)
                    }
                } else if missing_extrema {
                    self.zone_has_comparable_values(i)
                } else {
                    has_bounds
                        && mn.as_ref().is_some_and(|m| m <= value)
                        && mx.as_ref().is_some_and(|m| value <= m)
                };
                if hit {
                    matched[i / 64] |= 1u64 << (i % 64);
                    break;
                }
            }
        }
        Ok(())
    }

    fn eval_like_prefix(&self, prefix: &ScalarValue, matched: &mut [u64]) -> Result<()> {
        let prefix_str = match prefix {
            ScalarValue::Utf8(Some(s)) | ScalarValue::LargeUtf8(Some(s)) => s.as_str(),
            _ => {
                set_all_zones(matched, self.num_zones);
                return Ok(());
            }
        };
        if prefix_str.is_empty() {
            set_all_zones(matched, self.num_zones);
            return Ok(());
        }

        if let ZoneBoundsSoa::VarLen {
            min_prefixes,
            max_prefixes,
        } = &self.bounds
            && matches!(
                (&self.data_type, prefix),
                (DataType::Utf8, ScalarValue::Utf8(_))
                    | (DataType::LargeUtf8, ScalarValue::LargeUtf8(_))
            )
        {
            let next = compute_next_prefix(prefix_str);
            let hi = next.as_deref().map(|n| (n.as_bytes(), false));
            self.eval_varlen_range(
                min_prefixes,
                max_prefixes,
                Some((prefix_str.as_bytes(), true)),
                hi,
                matched,
            );
            return Ok(());
        }

        // General fallback matching `zonemap.rs:978-1008`
        let next = compute_next_prefix(prefix_str);
        let next_scalar = next.map(|n| match prefix {
            ScalarValue::Utf8(_) => ScalarValue::Utf8(Some(n)),
            ScalarValue::LargeUtf8(_) => ScalarValue::LargeUtf8(Some(n)),
            _ => unreachable!(),
        });
        for i in 0..self.num_zones {
            if !self.has_both(i) {
                if self.zone_has_comparable_values(i) {
                    matched[i / 64] |= 1u64 << (i % 64);
                }
                continue;
            }
            let mx = ScalarValue::try_from_array(self.max_col.as_ref(), i)?;
            if matches!(
                mx.partial_cmp(prefix),
                None | Some(std::cmp::Ordering::Less)
            ) {
                continue;
            }
            if let Some(ns) = &next_scalar {
                let mn = ScalarValue::try_from_array(self.min_col.as_ref(), i)?;
                if &mn < ns {
                    matched[i / 64] |= 1u64 << (i % 64);
                }
            } else {
                matched[i / 64] |= 1u64 << (i % 64);
            }
        }
        Ok(())
    }

    /// Two-stage VarLen range evaluator:
    /// - Stage 1: Independent SIMD `u64` prefix pruning (`max_pref >= lo_p && min_pref <= hi_p`)
    ///   with NO `lo_p > hi_p` short-circuit; always ORs `missing_bounds_comparable`.
    /// - Stage 2: Exact zero-alloc `&[u8]` tie verification ONLY when `max_pref == lo_p` or
    ///   `min_pref == hi_p`.
    fn eval_varlen_range(
        &self,
        min_prefixes: &[u64],
        max_prefixes: &[u64],
        lo: Option<(&[u8], bool /*inclusive*/)>,
        hi: Option<(&[u8], bool /*inclusive*/)>,
        matched: &mut [u64],
    ) {
        self.or_missing_comparable(matched);

        let lo_p = lo.map(|(b, _)| prefix8_be(b)).unwrap_or(0);
        let hi_p = hi.map(|(b, _)| prefix8_be(b)).unwrap_or(u64::MAX);

        let mut candidates = vec![0u64; self.num_zones.div_ceil(64)];
        eval_u64_stage1_bounded_simd(
            min_prefixes,
            max_prefixes,
            lo_p,
            hi_p,
            &self.has_both_bounds,
            &mut candidates,
        );

        for (word_idx, mut bits) in candidates.into_iter().enumerate() {
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let i = word_idx * 64 + tz;
                if i < self.num_zones {
                    let above_lo = match lo {
                        None => true,
                        Some((lb, inc)) => {
                            if max_prefixes[i] > lo_p {
                                true
                            } else {
                                let mx_s = var_slice(self.max_col.as_ref(), i);
                                if inc { mx_s >= lb } else { mx_s > lb }
                            }
                        }
                    };
                    if above_lo {
                        let below_hi = match hi {
                            None => true,
                            Some((hb, inc)) => {
                                if min_prefixes[i] < hi_p {
                                    true
                                } else {
                                    let mn_s = var_slice(self.min_col.as_ref(), i);
                                    if inc { mn_s <= hb } else { mn_s < hb }
                                }
                            }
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

    fn eval_varlen_in(
        &self,
        min_prefixes: &[u64],
        max_prefixes: &[u64],
        probes: &mut Vec<&[u8]>,
        matched: &mut [u64],
    ) {
        if probes.is_empty() {
            return;
        }
        if probes.len() <= IS_IN_DIRECT_SIMD_LIMIT {
            for &p in probes.iter() {
                self.eval_varlen_range(
                    min_prefixes,
                    max_prefixes,
                    Some((p, true)),
                    Some((p, true)),
                    matched,
                );
            }
            return;
        }
        probes.sort_unstable();
        probes.dedup();
        let lo_p = prefix8_be(probes[0]);
        let hi_p = prefix8_be(probes.last().unwrap());
        let mut candidates = vec![0u64; self.num_zones.div_ceil(64)];
        eval_u64_stage1_bounded_simd(
            min_prefixes,
            max_prefixes,
            lo_p,
            hi_p,
            &self.has_both_bounds,
            &mut candidates,
        );
        for (word_idx, mut bits) in candidates.into_iter().enumerate() {
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let i = word_idx * 64 + tz;
                if i < self.num_zones {
                    let mn = var_slice(self.min_col.as_ref(), i);
                    let idx = probes.partition_point(|&p| p < mn);
                    if idx < probes.len() {
                        let mx = var_slice(self.max_col.as_ref(), i);
                        if probes[idx] <= mx {
                            matched[word_idx] |= 1u64 << tz;
                        }
                    }
                }
                bits &= bits - 1;
            }
        }
    }

    fn eval_bool_range(
        &self,
        lo: Option<(bool, bool /*inclusive*/)>,
        hi: Option<(bool, bool /*inclusive*/)>,
        matched: &mut [u64],
    ) {
        self.or_missing_comparable(matched);
        let mn_arr = self.min_col.as_boolean();
        let mx_arr = self.max_col.as_boolean();
        for (word_idx, &hb) in self.has_both_bounds.iter().enumerate() {
            let mut bits = hb;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let i = word_idx * 64 + tz;
                if i < self.num_zones {
                    let above_lo = match lo {
                        None => true,
                        Some((v, true)) => mx_arr.value(i) >= v,
                        Some((v, false)) => mx_arr.value(i) && !v,
                    };
                    if above_lo {
                        let below_hi = match hi {
                            None => true,
                            Some((v, true)) => mn_arr.value(i) <= v,
                            Some((v, false)) => !mn_arr.value(i) && v,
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
}

/// Returns true iff `BorrowedBytes::from_array` / `BorrowedBytes::from_scalar`
/// can decode values of `dt`, recursively unwrapping `Dictionary` wrappers.
fn is_borrowed_bytes_type(dt: &DataType) -> bool {
    match dt {
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::FixedSizeBinary(_) => true,
        DataType::Dictionary(_, value_type) => is_borrowed_bytes_type(value_type),
        _ => false,
    }
}

/// Normalize `min`/`max` columns for `zones_as_batch()`:
/// - When `num_zones == 0`, both columns use `data_type` (matching Stock
///   `zone_scalar_column` which calls `new_empty_array(data_type)`).
/// - For `DataType::Dictionary(..)`, rebuild via `ScalarValue::iter_to_array` so
///   valid keys pointing to NULL values become null keys (matching Stock Arrow
///   validity bitmaps).
/// - Non-dictionary non-empty columns are returned zero-copy via `Arc::clone`.
fn normalize_column_for_batch(
    col: &ArrayRef,
    data_type: &DataType,
    num_zones: usize,
) -> Result<ArrayRef> {
    if num_zones == 0 {
        return Ok(arrow_array::new_empty_array(data_type));
    }
    if !matches!(col.data_type(), DataType::Dictionary(..)) {
        return Ok(col.clone());
    }
    let scalars: Vec<ScalarValue> = (0..num_zones)
        .map(|i| ScalarValue::try_from_array(col.as_ref(), i))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ScalarValue::iter_to_array(scalars).map_err(|err| {
        Error::invalid_input(format!("failed to normalize dictionary zone column: {err}"))
    })
}

fn build_typed_bounds(
    data_type: &DataType,
    min_col: &dyn Array,
    max_col: &dyn Array,
    num_zones: usize,
) -> ZoneBoundsSoa {
    if data_type.is_nested() || min_col.data_type() != max_col.data_type() {
        return ZoneBoundsSoa::Generic;
    }
    macro_rules! i64_bounds {
        ($ty:ty) => {{
            ZoneBoundsSoa::I64 {
                mins: min_col.as_primitive::<$ty>().values().clone(),
                maxs: max_col.as_primitive::<$ty>().values().clone(),
            }
        }};
    }
    macro_rules! i32_bounds {
        ($ty:ty) => {{
            ZoneBoundsSoa::I32 {
                mins: min_col.as_primitive::<$ty>().values().clone(),
                maxs: max_col.as_primitive::<$ty>().values().clone(),
            }
        }};
    }
    match data_type {
        DataType::Int64 => i64_bounds!(types::Int64Type),
        DataType::Date64 => i64_bounds!(types::Date64Type),
        DataType::Time64(TimeUnit::Microsecond) => i64_bounds!(types::Time64MicrosecondType),
        DataType::Time64(TimeUnit::Nanosecond) => i64_bounds!(types::Time64NanosecondType),
        DataType::Timestamp(TimeUnit::Second, _) => i64_bounds!(types::TimestampSecondType),
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            i64_bounds!(types::TimestampMillisecondType)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            i64_bounds!(types::TimestampMicrosecondType)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => i64_bounds!(types::TimestampNanosecondType),
        DataType::Duration(TimeUnit::Second) => i64_bounds!(types::DurationSecondType),
        DataType::Duration(TimeUnit::Millisecond) => i64_bounds!(types::DurationMillisecondType),
        DataType::Duration(TimeUnit::Microsecond) => i64_bounds!(types::DurationMicrosecondType),
        DataType::Duration(TimeUnit::Nanosecond) => i64_bounds!(types::DurationNanosecondType),
        DataType::UInt64 => ZoneBoundsSoa::U64 {
            mins: min_col.as_primitive::<types::UInt64Type>().values().clone(),
            maxs: max_col.as_primitive::<types::UInt64Type>().values().clone(),
        },
        DataType::Int32 => i32_bounds!(types::Int32Type),
        DataType::Date32 => i32_bounds!(types::Date32Type),
        DataType::Time32(TimeUnit::Second) => i32_bounds!(types::Time32SecondType),
        DataType::Time32(TimeUnit::Millisecond) => i32_bounds!(types::Time32MillisecondType),
        DataType::UInt32 => ZoneBoundsSoa::U32 {
            mins: min_col.as_primitive::<types::UInt32Type>().values().clone(),
            maxs: max_col.as_primitive::<types::UInt32Type>().values().clone(),
        },
        DataType::Int16 => ZoneBoundsSoa::I16 {
            mins: min_col.as_primitive::<types::Int16Type>().values().clone(),
            maxs: max_col.as_primitive::<types::Int16Type>().values().clone(),
        },
        DataType::UInt16 => ZoneBoundsSoa::U16 {
            mins: min_col.as_primitive::<types::UInt16Type>().values().clone(),
            maxs: max_col.as_primitive::<types::UInt16Type>().values().clone(),
        },
        DataType::Int8 => ZoneBoundsSoa::I8 {
            mins: min_col.as_primitive::<types::Int8Type>().values().clone(),
            maxs: max_col.as_primitive::<types::Int8Type>().values().clone(),
        },
        DataType::UInt8 => ZoneBoundsSoa::U8 {
            mins: min_col.as_primitive::<types::UInt8Type>().values().clone(),
            maxs: max_col.as_primitive::<types::UInt8Type>().values().clone(),
        },
        DataType::Decimal128(precision, scale) => ZoneBoundsSoa::Decimal128 {
            mins: min_col
                .as_primitive::<types::Decimal128Type>()
                .values()
                .clone(),
            maxs: max_col
                .as_primitive::<types::Decimal128Type>()
                .values()
                .clone(),
            precision: *precision,
            scale: *scale,
        },
        DataType::Decimal256(precision, scale) => ZoneBoundsSoa::Decimal256 {
            mins: min_col
                .as_primitive::<types::Decimal256Type>()
                .values()
                .clone(),
            maxs: max_col
                .as_primitive::<types::Decimal256Type>()
                .values()
                .clone(),
            precision: *precision,
            scale: *scale,
        },
        DataType::Boolean => ZoneBoundsSoa::Bool,
        DataType::Float64 => {
            let mn_arr = min_col.as_primitive::<types::Float64Type>();
            let mx_arr = max_col.as_primitive::<types::Float64Type>();
            let mut mins_sortable = Vec::with_capacity(num_zones);
            let mut maxs_sortable = Vec::with_capacity(num_zones);
            let mut has_any_nan_bound = false;
            for i in 0..num_zones {
                let mn = mn_arr.value(i);
                let mx = mx_arr.value(i);
                if (mn_arr.is_valid(i) && mn.is_nan()) || (mx_arr.is_valid(i) && mx.is_nan()) {
                    has_any_nan_bound = true;
                }
                mins_sortable.push(f64_to_sortable_i64(mn));
                maxs_sortable.push(f64_to_sortable_i64(mx));
            }
            ZoneBoundsSoa::F64 {
                mins_sortable,
                maxs_sortable,
                has_any_nan_bound,
            }
        }
        DataType::Float32 => {
            let mn_arr = min_col.as_primitive::<types::Float32Type>();
            let mx_arr = max_col.as_primitive::<types::Float32Type>();
            let mut mins_sortable = Vec::with_capacity(num_zones);
            let mut maxs_sortable = Vec::with_capacity(num_zones);
            let mut has_any_nan_bound = false;
            for i in 0..num_zones {
                let mn = mn_arr.value(i);
                let mx = mx_arr.value(i);
                if (mn_arr.is_valid(i) && mn.is_nan()) || (mx_arr.is_valid(i) && mx.is_nan()) {
                    has_any_nan_bound = true;
                }
                mins_sortable.push(f32_to_sortable_i32(mn));
                maxs_sortable.push(f32_to_sortable_i32(mx));
            }
            ZoneBoundsSoa::F32 {
                mins_sortable,
                maxs_sortable,
                has_any_nan_bound,
            }
        }
        DataType::Float16 => {
            let mn_arr = min_col.as_primitive::<types::Float16Type>();
            let mx_arr = max_col.as_primitive::<types::Float16Type>();
            let mut mins_sortable = Vec::with_capacity(num_zones);
            let mut maxs_sortable = Vec::with_capacity(num_zones);
            let mut has_any_nan_bound = false;
            for i in 0..num_zones {
                let mn = mn_arr.value(i);
                let mx = mx_arr.value(i);
                if (mn_arr.is_valid(i) && mn.is_nan()) || (mx_arr.is_valid(i) && mx.is_nan()) {
                    has_any_nan_bound = true;
                }
                mins_sortable.push(f16_to_sortable_i32(mn));
                maxs_sortable.push(f16_to_sortable_i32(mx));
            }
            ZoneBoundsSoa::F16 {
                mins_sortable,
                maxs_sortable,
                has_any_nan_bound,
            }
        }
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::FixedSizeBinary(_) => {
            let mut min_prefixes = Vec::with_capacity(num_zones);
            let mut max_prefixes = Vec::with_capacity(num_zones);
            for i in 0..num_zones {
                min_prefixes.push(if min_col.is_valid(i) {
                    prefix8_be(var_slice(min_col, i))
                } else {
                    0
                });
                max_prefixes.push(if max_col.is_valid(i) {
                    prefix8_be(var_slice(max_col, i))
                } else {
                    0
                });
            }
            ZoneBoundsSoa::VarLen {
                min_prefixes,
                max_prefixes,
            }
        }
        _ => ZoneBoundsSoa::Generic,
    }
}

#[inline]
fn array_value_is_nan(arr: &dyn Array, i: usize) -> bool {
    if !arr.is_valid(i) {
        return false;
    }
    match arr.data_type() {
        DataType::Float16 => arr.as_primitive::<types::Float16Type>().value(i).is_nan(),
        DataType::Float32 => arr.as_primitive::<types::Float32Type>().value(i).is_nan(),
        DataType::Float64 => arr.as_primitive::<types::Float64Type>().value(i).is_nan(),
        _ => false,
    }
}

#[inline]
fn var_slice(arr: &dyn Array, i: usize) -> &[u8] {
    match arr.data_type() {
        DataType::Utf8 => arr.as_string::<i32>().value(i).as_bytes(),
        DataType::LargeUtf8 => arr.as_string::<i64>().value(i).as_bytes(),
        DataType::Utf8View => arr.as_string_view().value(i).as_bytes(),
        DataType::Binary => arr.as_binary::<i32>().value(i),
        DataType::LargeBinary => arr.as_binary::<i64>().value(i),
        DataType::BinaryView => arr.as_binary_view().value(i),
        DataType::FixedSizeBinary(_) => arr.as_fixed_size_binary().value(i),
        other => unreachable!("var_slice called on non-varlen type {other:?}"),
    }
}

#[inline]
fn extract_i64_bound(val: &ScalarValue, dt: &DataType) -> Option<i64> {
    match (dt, val) {
        (DataType::Int64, ScalarValue::Int64(Some(v)))
        | (DataType::Date64, ScalarValue::Date64(Some(v)))
        | (DataType::Time64(TimeUnit::Microsecond), ScalarValue::Time64Microsecond(Some(v)))
        | (DataType::Time64(TimeUnit::Nanosecond), ScalarValue::Time64Nanosecond(Some(v)))
        | (DataType::Timestamp(TimeUnit::Second, _), ScalarValue::TimestampSecond(Some(v), _))
        | (
            DataType::Timestamp(TimeUnit::Millisecond, _),
            ScalarValue::TimestampMillisecond(Some(v), _),
        )
        | (
            DataType::Timestamp(TimeUnit::Microsecond, _),
            ScalarValue::TimestampMicrosecond(Some(v), _),
        )
        | (
            DataType::Timestamp(TimeUnit::Nanosecond, _),
            ScalarValue::TimestampNanosecond(Some(v), _),
        )
        | (DataType::Duration(TimeUnit::Second), ScalarValue::DurationSecond(Some(v)))
        | (DataType::Duration(TimeUnit::Millisecond), ScalarValue::DurationMillisecond(Some(v)))
        | (DataType::Duration(TimeUnit::Microsecond), ScalarValue::DurationMicrosecond(Some(v)))
        | (DataType::Duration(TimeUnit::Nanosecond), ScalarValue::DurationNanosecond(Some(v))) => {
            Some(*v)
        }
        _ => None,
    }
}

#[inline]
fn extract_i32_bound(val: &ScalarValue, dt: &DataType) -> Option<i32> {
    match (dt, val) {
        (DataType::Int32, ScalarValue::Int32(Some(v)))
        | (DataType::Date32, ScalarValue::Date32(Some(v)))
        | (DataType::Time32(TimeUnit::Second), ScalarValue::Time32Second(Some(v)))
        | (DataType::Time32(TimeUnit::Millisecond), ScalarValue::Time32Millisecond(Some(v))) => {
            Some(*v)
        }
        _ => None,
    }
}

#[inline]
fn extract_var_bound<'a>(val: &'a ScalarValue, dt: &DataType) -> Option<&'a [u8]> {
    match (dt, val) {
        (DataType::Utf8, ScalarValue::Utf8(Some(s)))
        | (DataType::LargeUtf8, ScalarValue::LargeUtf8(Some(s)))
        | (DataType::Utf8View, ScalarValue::Utf8View(Some(s))) => Some(s.as_bytes()),
        (DataType::Binary, ScalarValue::Binary(Some(b)))
        | (DataType::LargeBinary, ScalarValue::LargeBinary(Some(b)))
        | (DataType::BinaryView, ScalarValue::BinaryView(Some(b))) => Some(b.as_slice()),
        (DataType::FixedSizeBinary(w1), ScalarValue::FixedSizeBinary(w2, Some(b))) if w1 == w2 => {
            Some(b.as_slice())
        }
        _ => None,
    }
}

fn collect_i64_probes(values: &ArrayRef, dt: &DataType) -> Vec<i64> {
    macro_rules! collect_prim {
        ($ty:ty) => {
            values.as_primitive::<$ty>().iter().flatten().collect()
        };
    }
    match dt {
        DataType::Int64 => collect_prim!(types::Int64Type),
        DataType::Date64 => collect_prim!(types::Date64Type),
        DataType::Time64(TimeUnit::Microsecond) => collect_prim!(types::Time64MicrosecondType),
        DataType::Time64(TimeUnit::Nanosecond) => collect_prim!(types::Time64NanosecondType),
        DataType::Timestamp(TimeUnit::Second, _) => collect_prim!(types::TimestampSecondType),
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            collect_prim!(types::TimestampMillisecondType)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            collect_prim!(types::TimestampMicrosecondType)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            collect_prim!(types::TimestampNanosecondType)
        }
        DataType::Duration(TimeUnit::Second) => collect_prim!(types::DurationSecondType),
        DataType::Duration(TimeUnit::Millisecond) => collect_prim!(types::DurationMillisecondType),
        DataType::Duration(TimeUnit::Microsecond) => collect_prim!(types::DurationMicrosecondType),
        DataType::Duration(TimeUnit::Nanosecond) => collect_prim!(types::DurationNanosecondType),
        other => unreachable!("collect_i64_probes called on {other:?}"),
    }
}

fn collect_i32_probes(values: &ArrayRef, dt: &DataType) -> Vec<i32> {
    macro_rules! collect_prim {
        ($ty:ty) => {
            values.as_primitive::<$ty>().iter().flatten().collect()
        };
    }
    match dt {
        DataType::Int32 => collect_prim!(types::Int32Type),
        DataType::Date32 => collect_prim!(types::Date32Type),
        DataType::Time32(TimeUnit::Second) => collect_prim!(types::Time32SecondType),
        DataType::Time32(TimeUnit::Millisecond) => collect_prim!(types::Time32MillisecondType),
        other => unreachable!("collect_i32_probes called on {other:?}"),
    }
}

/// Convert `Range(start, end)` into independent closed bounds `(lo_opt, hi_opt)`.
/// Returns `None` if either bound does not match `dt` (e.g., null bound or type mismatch),
/// signaling fallback to the generic scalar path.
/// Inside `Some((lo_opt, hi_opt))`, `None` on a side means `Excluded(MAX)` / `Excluded(MIN)`,
/// where no bounded finite value can satisfy that side (so bounded hits = 0 while
/// `missing_bounds_comparable` is still preserved).
fn parse_i64_range_bounds(
    start: &Bound<ScalarValue>,
    end: &Bound<ScalarValue>,
    dt: &DataType,
) -> Option<(Option<i64>, Option<i64>)> {
    let lo = match start {
        Bound::Unbounded => Some(i64::MIN),
        Bound::Included(s) => Some(extract_i64_bound(s, dt)?),
        Bound::Excluded(s) => extract_i64_bound(s, dt)?.checked_add(1),
    };
    let hi = match end {
        Bound::Unbounded => Some(i64::MAX),
        Bound::Included(e) => Some(extract_i64_bound(e, dt)?),
        Bound::Excluded(e) => extract_i64_bound(e, dt)?.checked_sub(1),
    };
    Some((lo, hi))
}

fn parse_u64_range_bounds(
    start: &Bound<ScalarValue>,
    end: &Bound<ScalarValue>,
) -> Option<(Option<u64>, Option<u64>)> {
    let lo = match start {
        Bound::Unbounded => Some(u64::MIN),
        Bound::Included(ScalarValue::UInt64(Some(v))) => Some(*v),
        Bound::Excluded(ScalarValue::UInt64(Some(v))) => v.checked_add(1),
        _ => return None,
    };
    let hi = match end {
        Bound::Unbounded => Some(u64::MAX),
        Bound::Included(ScalarValue::UInt64(Some(v))) => Some(*v),
        Bound::Excluded(ScalarValue::UInt64(Some(v))) => v.checked_sub(1),
        _ => return None,
    };
    Some((lo, hi))
}

fn parse_i32_range_bounds(
    start: &Bound<ScalarValue>,
    end: &Bound<ScalarValue>,
    dt: &DataType,
) -> Option<(Option<i32>, Option<i32>)> {
    let lo = match start {
        Bound::Unbounded => Some(i32::MIN),
        Bound::Included(s) => Some(extract_i32_bound(s, dt)?),
        Bound::Excluded(s) => extract_i32_bound(s, dt)?.checked_add(1),
    };
    let hi = match end {
        Bound::Unbounded => Some(i32::MAX),
        Bound::Included(e) => Some(extract_i32_bound(e, dt)?),
        Bound::Excluded(e) => extract_i32_bound(e, dt)?.checked_sub(1),
    };
    Some((lo, hi))
}

fn parse_u32_range_bounds(
    start: &Bound<ScalarValue>,
    end: &Bound<ScalarValue>,
) -> Option<(Option<u32>, Option<u32>)> {
    let lo = match start {
        Bound::Unbounded => Some(u32::MIN),
        Bound::Included(ScalarValue::UInt32(Some(v))) => Some(*v),
        Bound::Excluded(ScalarValue::UInt32(Some(v))) => v.checked_add(1),
        _ => return None,
    };
    let hi = match end {
        Bound::Unbounded => Some(u32::MAX),
        Bound::Included(ScalarValue::UInt32(Some(v))) => Some(*v),
        Bound::Excluded(ScalarValue::UInt32(Some(v))) => v.checked_sub(1),
        _ => return None,
    };
    Some((lo, hi))
}

fn parse_f64_sortable_range_bounds(
    start: &Bound<ScalarValue>,
    end: &Bound<ScalarValue>,
) -> Option<(Option<i64>, Option<i64>)> {
    let lo = match start {
        Bound::Unbounded => Some(i64::MIN),
        Bound::Included(ScalarValue::Float64(Some(v))) => Some(f64_to_sortable_i64(*v)),
        Bound::Excluded(ScalarValue::Float64(Some(v))) => f64_to_sortable_i64(*v).checked_add(1),
        _ => return None,
    };
    let hi = match end {
        Bound::Unbounded => Some(i64::MAX),
        Bound::Included(ScalarValue::Float64(Some(v))) => Some(f64_to_sortable_i64(*v)),
        Bound::Excluded(ScalarValue::Float64(Some(v))) => f64_to_sortable_i64(*v).checked_sub(1),
        _ => return None,
    };
    Some((lo, hi))
}

fn parse_f32_sortable_range_bounds(
    start: &Bound<ScalarValue>,
    end: &Bound<ScalarValue>,
) -> Option<(Option<i32>, Option<i32>)> {
    let lo = match start {
        Bound::Unbounded => Some(i32::MIN),
        Bound::Included(ScalarValue::Float32(Some(v))) => Some(f32_to_sortable_i32(*v)),
        Bound::Excluded(ScalarValue::Float32(Some(v))) => f32_to_sortable_i32(*v).checked_add(1),
        _ => return None,
    };
    let hi = match end {
        Bound::Unbounded => Some(i32::MAX),
        Bound::Included(ScalarValue::Float32(Some(v))) => Some(f32_to_sortable_i32(*v)),
        Bound::Excluded(ScalarValue::Float32(Some(v))) => f32_to_sortable_i32(*v).checked_sub(1),
        _ => return None,
    };
    Some((lo, hi))
}

fn parse_f16_sortable_range_bounds(
    start: &Bound<ScalarValue>,
    end: &Bound<ScalarValue>,
) -> Option<(Option<i32>, Option<i32>)> {
    let lo = match start {
        Bound::Unbounded => Some(i32::MIN),
        Bound::Included(ScalarValue::Float16(Some(v))) => Some(f16_to_sortable_i32(*v)),
        Bound::Excluded(ScalarValue::Float16(Some(v))) => f16_to_sortable_i32(*v).checked_add(1),
        _ => return None,
    };
    let hi = match end {
        Bound::Unbounded => Some(i32::MAX),
        Bound::Included(ScalarValue::Float16(Some(v))) => Some(f16_to_sortable_i32(*v)),
        Bound::Excluded(ScalarValue::Float16(Some(v))) => f16_to_sortable_i32(*v).checked_sub(1),
        _ => return None,
    };
    Some((lo, hi))
}

#[allow(clippy::type_complexity)]
fn parse_ord_range_bounds<T: Copy>(
    start: &Bound<ScalarValue>,
    end: &Bound<ScalarValue>,
    extract: impl Fn(&ScalarValue) -> Option<T>,
) -> Option<(Option<(T, bool)>, Option<(T, bool)>)> {
    let lo = match start {
        Bound::Unbounded => None,
        Bound::Included(s) => Some((extract(s)?, true)),
        Bound::Excluded(s) => Some((extract(s)?, false)),
    };
    let hi = match end {
        Bound::Unbounded => None,
        Bound::Included(e) => Some((extract(e)?, true)),
        Bound::Excluded(e) => Some((extract(e)?, false)),
    };
    Some((lo, hi))
}
