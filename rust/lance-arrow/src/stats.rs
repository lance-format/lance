// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Statistics accumulator for streams of Arrow arrays.
//!
//! Tracks min, max, null_count, and optional nan_count across batches of arrays sharing
//! the same [`DataType`]. Uses [`ArrowScalar`] for extrema tracking.
//!
//! # Example
//!
//! ```
//! use std::sync::Arc;
//! use arrow_array::{ArrayRef, Int32Array};
//! use arrow_schema::DataType;
//! use lance_arrow::stats::StatisticsAccumulator;
//!
//! let mut acc = StatisticsAccumulator::new(&DataType::Int32);
//! let array: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None, Some(3)]));
//! acc.update(&array).unwrap();
//!
//! let stats = acc.finish();
//! assert_eq!(stats.null_count, 1);
//! assert!(stats.nan_count.is_none());
//! ```
//!
//! # Data Type Support
//!
//! All basic types are supported.  Every data type supports `null_count` and `buffer_memory`.
//! The `nan_count` field is `Some` only for floating-point types (including lists of floats)
//! and `None` for all other types.
//!
//! # List Types
//!
//! List types are supported.  The `item_nulls` field will be set to the number of null items within list entries.
//! This will be `Some` only for list types.
//!
//! # String Types / Binary Types
//!
//! String & binary types are supported.  Binary comparison will be used for string types to calculate the min and the
//! max.  This works for ASCII but may be surprising for special characters.  For example, "é" would sort after "z".
//!
//! Fixed-size binary is supported with the same unsigned lexicographic byte order as binary.
//!
//! Lance `bfloat16` uses `FixedSizeBinary(2)` storage. Arrays do not carry the
//! extension name, so [`StatisticsAccumulator::new`] treats that storage as
//! ordinary fixed-size binary. [`StatisticsAccumulator::new_for_field`] keeps
//! the `lance.bfloat16` identity, including when that type is the leaf of a
//! `List`, `LargeList`, or `FixedSizeList`: min and max compare numeric values,
//! NaNs are excluded from the extrema and counted with the same sign split as
//! other floats, and updates must go through [`StatisticsAccumulator::update_for_field`].
//!
//! In addition, string view and binary view types are supported.
//!
//! # Unsupported Types
//!
//! Special encodings (dictionary, run end encoded, view types) are not currently fully supported.  The min and max will
//! be set to `None` for these types.  The `nan_count` will also be `None` unless the underlying
//! type is a floating-point type.
//!
//! Structs are not currently supported.

mod nan;
mod simd;
pub use nan::{NanCounts, count_nans, count_nans_signed};

use std::ops::Range;
use std::sync::Arc;

use crate::bfloat16::{BFLOAT16_EXT_NAME, is_bfloat16_field};
use crate::scalar::ArrowScalar;
use arrow_array::OffsetSizeTrait;
use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, ArrayRef, FixedSizeBinaryArray};
use arrow_buffer::NullBuffer;
use arrow_schema::{ArrowError, DataType, Field};
use half::bf16;

type Result<T> = std::result::Result<T, ArrowError>;

/// Returns true if the data type can contain NaN values (float primitives
/// or list types whose items are floats).
fn can_have_nan(data_type: &DataType) -> bool {
    match data_type {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => true,
        DataType::List(f) | DataType::LargeList(f) => can_have_nan(f.data_type()),
        DataType::FixedSizeList(f, _) => can_have_nan(f.data_type()),
        _ => false,
    }
}

/// Accumulated statistics for a stream of Arrow arrays of a single [`DataType`].
#[derive(Debug, Clone)]
pub struct StatisticsAccumulator {
    data_type: DataType,
    /// Lance bfloat16 is stored as `FixedSizeBinary(2)`. The storage type alone
    /// cannot tell that column apart from ordinary two-byte binary.
    bfloat16: bool,
    min: Option<ArrowScalar>,
    max: Option<ArrowScalar>,
    null_count: u64,
    /// Count of NaN values. `Some` only for floating-point types (or lists of floats).
    nan_count: Option<u64>,
    /// Count of NaN values with the sign bit set, always `<= nan_count`.
    /// `None` means the sign split is not tracked (non-float types), not
    /// that it is zero.
    negative_nan_count: Option<u64>,
    /// Number of null items within list entries. `Some` only for list types.
    item_nulls: Option<u64>,
    buffer_memory: u64,
}

/// Snapshot of accumulated statistics.
#[derive(Debug, Clone)]
pub struct Statistics {
    pub min: Option<ArrowScalar>,
    pub max: Option<ArrowScalar>,
    pub null_count: u64,
    /// Count of NaN values. `None` for non-floating-point types.
    pub nan_count: Option<u64>,
    /// Count of NaN values with the sign bit set (negative NaNs sort below
    /// negative infinity under Arrow Rust ordering), always `<= nan_count`.
    /// `None` means the sign split was not captured, not that it is zero.
    pub negative_nan_count: Option<u64>,
    /// Number of null items within list entries. `None` for non-list types.
    pub item_nulls: Option<u64>,
    /// Total buffer memory in bytes across all arrays seen by this accumulator.
    pub buffer_memory: u64,
}

impl StatisticsAccumulator {
    /// Create a new accumulator for arrays of the given data type.
    pub fn new(data_type: &DataType) -> Self {
        let item_nulls = match data_type {
            DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(_, _) => Some(0),
            _ => None,
        };
        let nan_count = if can_have_nan(data_type) {
            Some(0)
        } else {
            None
        };
        Self {
            data_type: data_type.clone(),
            bfloat16: false,
            min: None,
            max: None,
            null_count: 0,
            negative_nan_count: nan_count,
            nan_count,
            item_nulls,
            buffer_memory: 0,
        }
    }

    /// Create an accumulator for Lance `bfloat16` values.
    ///
    /// Storage is `FixedSizeBinary(2)`. Prefer [`Self::new_for_field`] when a
    /// [`Field`] is available. Updates must use [`Self::update_for_field`],
    /// because the array itself does not carry the extension name.
    pub fn new_bfloat16() -> Self {
        Self {
            data_type: DataType::FixedSizeBinary(2),
            bfloat16: true,
            min: None,
            max: None,
            null_count: 0,
            nan_count: Some(0),
            negative_nan_count: Some(0),
            item_nulls: None,
            buffer_memory: 0,
        }
    }

    /// Create an accumulator for `field`.
    ///
    /// A Lance `bfloat16` field, or a list whose leaf is Lance `bfloat16`,
    /// keeps that extension identity. Every other field uses [`Self::new`]
    /// on the storage [`DataType`].
    pub fn new_for_field(field: &Field) -> Self {
        if is_bfloat16_field(field) {
            Self::new_bfloat16()
        } else if field_has_bfloat16_leaf(field) {
            let mut acc = Self::new(field.data_type());
            acc.bfloat16 = true;
            acc.nan_count = Some(0);
            acc.negative_nan_count = Some(0);
            acc
        } else {
            Self::new(field.data_type())
        }
    }

    /// Returns the storage data type this accumulator expects.
    pub fn data_type(&self) -> &DataType {
        &self.data_type
    }

    /// Returns true when this accumulator tracks Lance `bfloat16` values,
    /// including as the leaf of a list.
    pub fn is_bfloat16(&self) -> bool {
        self.bfloat16
    }

    /// Update with a new batch of values.
    ///
    /// A bfloat16 accumulator rejects this call: the array does not carry the
    /// extension name, so the update cannot tell bfloat16 storage from plain
    /// `FixedSizeBinary(2)`. Use [`Self::update_for_field`].
    pub fn update(&mut self, array: &ArrayRef) -> Result<()> {
        if self.bfloat16 {
            return Err(ArrowError::InvalidArgumentError(format!(
                "Type mismatch: expected {BFLOAT16_EXT_NAME}, got {:?}",
                array.data_type()
            )));
        }
        self.update_storage(array)
    }

    /// Update with a batch whose [`Field`] still carries extension identity.
    ///
    /// Lance `bfloat16` and ordinary `FixedSizeBinary(2)` share a storage type.
    /// The field extension name is what distinguishes them.
    pub fn update_for_field(&mut self, array: &ArrayRef, field: &Field) -> Result<()> {
        if array.data_type() != field.data_type() {
            return Err(ArrowError::InvalidArgumentError(format!(
                "Type mismatch: expected {:?}, got {:?}",
                field.data_type(),
                array.data_type()
            )));
        }
        let field_is_bfloat16 = field_has_bfloat16_leaf(field);
        if self.bfloat16 != field_is_bfloat16 {
            return Err(ArrowError::InvalidArgumentError(format!(
                "Type mismatch: expected {}, got {}",
                self.type_label(),
                field_type_label(field)
            )));
        }
        if self.bfloat16 {
            self.update_storage(array)
        } else {
            self.update(array)
        }
    }

    fn type_label(&self) -> String {
        if self.bfloat16 {
            BFLOAT16_EXT_NAME.to_string()
        } else {
            format!("{:?}", self.data_type)
        }
    }

    fn update_storage(&mut self, array: &ArrayRef) -> Result<()> {
        if array.data_type() != &self.data_type {
            return Err(ArrowError::InvalidArgumentError(format!(
                "Type mismatch: expected {:?}, got {:?}",
                self.data_type,
                array.data_type()
            )));
        }

        if array.is_empty() {
            return Ok(());
        }

        self.buffer_memory += array.get_buffer_memory_size() as u64;
        // Count logical nulls: a `NullArray` has no validity buffer, so its
        // `null_count()` is 0 although every value is NULL.
        self.null_count += array.logical_null_count() as u64;

        match array.data_type() {
            DataType::List(_) => self.update_list_array(array.as_list::<i32>()),
            DataType::LargeList(_) => self.update_list_array(array.as_list::<i64>()),
            DataType::FixedSizeList(_, _) => {
                self.update_fixed_size_list(array.as_fixed_size_list())
            }
            _ => self.update_leaf_array(array),
        }
    }

    fn update_list_array<O: OffsetSizeTrait>(
        &mut self,
        list: &arrow_array::GenericListArray<O>,
    ) -> Result<()> {
        if list.is_empty() {
            return Ok(());
        }
        let offsets = list.value_offsets();
        let mut ranges = Vec::new();
        collect_list_ranges(
            offsets,
            list.logical_nulls().as_ref(),
            0,
            list.len(),
            &mut ranges,
        );
        self.update_child_ranges(list.values(), &ranges)
    }

    fn update_fixed_size_list(&mut self, list: &arrow_array::FixedSizeListArray) -> Result<()> {
        if list.is_empty() {
            return Ok(());
        }
        let value_len = list.value_length() as usize;
        if value_len == 0 {
            return Ok(());
        }
        let base = list.offset() * value_len;
        let mut ranges = Vec::new();
        collect_fsl_ranges(
            base,
            value_len,
            list.logical_nulls().as_ref(),
            0,
            list.len(),
            &mut ranges,
        );
        self.update_child_ranges(list.values(), &ranges)
    }

    /// Recursively traverse contiguous non-null child slices `[start..end)` of
    /// a list column without per-row `Arc` allocations.
    fn update_child_ranges(&mut self, values: &ArrayRef, ranges: &[Range<usize>]) -> Result<()> {
        if ranges.is_empty() || values.is_empty() {
            return Ok(());
        }
        if let Some(ref mut item_nulls) = self.item_nulls {
            let logical_nulls = values.logical_nulls();
            for range in ranges {
                if range.start < range.end {
                    *item_nulls += logical_null_count_in_range(
                        values.data_type(),
                        logical_nulls.as_ref(),
                        range.clone(),
                    );
                }
            }
        }
        match values.data_type() {
            DataType::List(_) => {
                let list = values.as_list::<i32>();
                let offsets = list.value_offsets();
                let nulls = list.logical_nulls();
                let mut sub_ranges = Vec::new();
                for range in ranges {
                    if range.start < range.end {
                        collect_list_ranges(
                            offsets,
                            nulls.as_ref(),
                            range.start,
                            range.end,
                            &mut sub_ranges,
                        );
                    }
                }
                self.update_child_ranges(list.values(), &sub_ranges)
            }
            DataType::LargeList(_) => {
                let list = values.as_list::<i64>();
                let offsets = list.value_offsets();
                let nulls = list.logical_nulls();
                let mut sub_ranges = Vec::new();
                for range in ranges {
                    if range.start < range.end {
                        collect_list_ranges(
                            offsets,
                            nulls.as_ref(),
                            range.start,
                            range.end,
                            &mut sub_ranges,
                        );
                    }
                }
                self.update_child_ranges(list.values(), &sub_ranges)
            }
            DataType::FixedSizeList(_, _) => {
                let list = values.as_fixed_size_list();
                let value_len = list.value_length() as usize;
                if value_len == 0 {
                    return Ok(());
                }
                let base = list.offset() * value_len;
                let nulls = list.logical_nulls();
                let mut sub_ranges = Vec::new();
                for range in ranges {
                    if range.start < range.end {
                        collect_fsl_ranges(
                            base,
                            value_len,
                            nulls.as_ref(),
                            range.start,
                            range.end,
                            &mut sub_ranges,
                        );
                    }
                }
                self.update_child_ranges(list.values(), &sub_ranges)
            }
            _ => {
                for range in ranges {
                    if range.start >= range.end {
                        continue;
                    }
                    self.update_leaf_range(values, range.clone())?;
                }
                Ok(())
            }
        }
    }

    fn update_leaf_array(&mut self, array: &ArrayRef) -> Result<()> {
        if array.is_empty() {
            return Ok(());
        }
        if let Some(fused) = simd::try_fused_float_leaf(array, self.bfloat16) {
            self.apply_fused_float_leaf(fused)?;
            return Ok(());
        }
        if let Some(ref mut nan_count) = self.nan_count {
            let counts = if self.bfloat16 {
                count_bfloat16_nans(array)
            } else {
                count_nans_signed(array)
            };
            *nan_count += counts.total;
            if let Some(ref mut negative) = self.negative_nan_count {
                *negative += counts.negative;
            }
        }
        let (batch_min, batch_max) = if self.bfloat16 {
            find_bfloat16_min_max(array)?
        } else {
            find_min_max(array)?
        };
        self.update_min(batch_min);
        self.update_max(batch_max);
        Ok(())
    }

    fn update_leaf_range(&mut self, values: &ArrayRef, range: Range<usize>) -> Result<()> {
        if range.start >= range.end {
            return Ok(());
        }
        // Fast path for contiguous float16 / float32 / float64 / bfloat16 list slices:
        // zero `Arc` allocation and single-pass SIMD fused extrema + NaN count.
        match values.data_type() {
            DataType::Float16 => {
                let typed = values.as_primitive::<Float16Type>();
                let slice = &typed.values()[range.start..range.end];
                let nulls = sliced_nulls(typed.nulls(), range.start, range.len());
                let (min, max, nans) = simd::f16_values_and_nans(slice, nulls.as_ref());
                return self.apply_fused_float_leaf(simd::FusedFloatLeaf::Float16 {
                    min,
                    max,
                    nans,
                });
            }
            DataType::Float32 => {
                let typed = values.as_primitive::<Float32Type>();
                let slice = &typed.values()[range.start..range.end];
                let nulls = sliced_nulls(typed.nulls(), range.start, range.len());
                let (min, max, nans) = simd::f32_values_and_nans(slice, nulls.as_ref());
                return self.apply_fused_float_leaf(simd::FusedFloatLeaf::Float32 {
                    min,
                    max,
                    nans,
                });
            }
            DataType::Float64 => {
                let typed = values.as_primitive::<Float64Type>();
                let slice = &typed.values()[range.start..range.end];
                let nulls = sliced_nulls(typed.nulls(), range.start, range.len());
                let (min, max, nans) = simd::f64_values_and_nans(slice, nulls.as_ref());
                return self.apply_fused_float_leaf(simd::FusedFloatLeaf::Float64 {
                    min,
                    max,
                    nans,
                });
            }
            DataType::FixedSizeBinary(2) if self.bfloat16 => {
                let typed = values.as_fixed_size_binary();
                let byte_start = (typed.offset() + range.start) * 2;
                let byte_end = byte_start + range.len() * 2;
                let raw = &typed.value_data()[byte_start..byte_end];
                let nulls = sliced_nulls(typed.nulls(), range.start, range.len());
                let (min, max, nans) = simd::bf16_values_and_nans(raw, nulls.as_ref());
                return self.apply_fused_float_leaf(simd::FusedFloatLeaf::BFloat16 {
                    min,
                    max,
                    nans,
                });
            }
            _ => {}
        }

        let slice = if range.start == 0 && range.end == values.len() {
            Arc::clone(values)
        } else {
            values.slice(range.start, range.len())
        };
        self.update_leaf_array(&slice)
    }

    fn apply_fused_float_leaf(&mut self, fused: simd::FusedFloatLeaf) -> Result<()> {
        match fused {
            simd::FusedFloatLeaf::Float16 { min, max, nans } => {
                if let Some(ref mut nan_count) = self.nan_count {
                    *nan_count += nans.total;
                }
                if let Some(ref mut negative) = self.negative_nan_count {
                    *negative += nans.negative;
                }
                if let Some(v) = min {
                    self.update_min(Some(ArrowScalar::from(v)));
                }
                if let Some(v) = max {
                    self.update_max(Some(ArrowScalar::from(v)));
                }
            }
            simd::FusedFloatLeaf::Float32 { min, max, nans } => {
                if let Some(ref mut nan_count) = self.nan_count {
                    *nan_count += nans.total;
                }
                if let Some(ref mut negative) = self.negative_nan_count {
                    *negative += nans.negative;
                }
                if let Some(v) = min {
                    self.update_min(Some(ArrowScalar::from(v)));
                }
                if let Some(v) = max {
                    self.update_max(Some(ArrowScalar::from(v)));
                }
            }
            simd::FusedFloatLeaf::Float64 { min, max, nans } => {
                if let Some(ref mut nan_count) = self.nan_count {
                    *nan_count += nans.total;
                }
                if let Some(ref mut negative) = self.negative_nan_count {
                    *negative += nans.negative;
                }
                if let Some(v) = min {
                    self.update_min(Some(ArrowScalar::from(v)));
                }
                if let Some(v) = max {
                    self.update_max(Some(ArrowScalar::from(v)));
                }
            }
            simd::FusedFloatLeaf::BFloat16 { min, max, nans } => {
                if let Some(ref mut nan_count) = self.nan_count {
                    *nan_count += nans.total;
                }
                if let Some(ref mut negative) = self.negative_nan_count {
                    *negative += nans.negative;
                }
                if let Some(v) = min {
                    self.update_min(Some(bfloat16_arrow_scalar(v)?));
                }
                if let Some(v) = max {
                    self.update_max(Some(bfloat16_arrow_scalar(v)?));
                }
            }
        }
        Ok(())
    }

    fn update_min(&mut self, batch_min: Option<ArrowScalar>) {
        if let Some(new_min) = batch_min {
            self.min = Some(match self.min.take() {
                Some(cur) if self.keeps_current_min(&cur, &new_min) => cur,
                _ => new_min,
            });
        }
    }

    fn update_max(&mut self, batch_max: Option<ArrowScalar>) {
        if let Some(new_max) = batch_max {
            self.max = Some(match self.max.take() {
                Some(cur) if self.keeps_current_max(&cur, &new_max) => cur,
                _ => new_max,
            });
        }
    }

    fn keeps_current_min(&self, current: &ArrowScalar, candidate: &ArrowScalar) -> bool {
        if self.bfloat16 {
            bfloat16_scalar_value(current).total_cmp(&bfloat16_scalar_value(candidate))
                != std::cmp::Ordering::Greater
        } else {
            current <= candidate
        }
    }

    fn keeps_current_max(&self, current: &ArrowScalar, candidate: &ArrowScalar) -> bool {
        if self.bfloat16 {
            bfloat16_scalar_value(current).total_cmp(&bfloat16_scalar_value(candidate))
                != std::cmp::Ordering::Less
        } else {
            current >= candidate
        }
    }

    /// Merge another accumulator into this one.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        if self.data_type != other.data_type || self.bfloat16 != other.bfloat16 {
            return Err(ArrowError::InvalidArgumentError(format!(
                "Type mismatch: expected {}, got {}",
                self.type_label(),
                other.type_label()
            )));
        }

        self.null_count += other.null_count;
        if let (Some(a), Some(b)) = (&mut self.nan_count, other.nan_count) {
            *a += b;
        }
        if let (Some(a), Some(b)) = (&mut self.negative_nan_count, other.negative_nan_count) {
            *a += b;
        }
        self.buffer_memory += other.buffer_memory;

        if let (Some(a), Some(b)) = (&mut self.item_nulls, other.item_nulls) {
            *a += b;
        }

        if let Some(other_min) = other.min.clone() {
            self.update_min(Some(other_min));
        }

        if let Some(other_max) = other.max.clone() {
            self.update_max(Some(other_max));
        }

        Ok(())
    }

    /// Consume the accumulator and return a statistics snapshot.
    pub fn finish(self) -> Statistics {
        Statistics {
            min: self.min,
            max: self.max,
            null_count: self.null_count,
            nan_count: self.nan_count,
            negative_nan_count: self.negative_nan_count,
            item_nulls: self.item_nulls,
            buffer_memory: self.buffer_memory,
        }
    }

    /// Return a snapshot of the current statistics without consuming the accumulator.
    pub fn statistics(&self) -> Statistics {
        Statistics {
            min: self.min.clone(),
            max: self.max.clone(),
            null_count: self.null_count,
            nan_count: self.nan_count,
            negative_nan_count: self.negative_nan_count,
            item_nulls: self.item_nulls,
            buffer_memory: self.buffer_memory,
        }
    }

    /// Reset all statistics back to initial state.
    pub fn reset(&mut self) {
        self.min = None;
        self.max = None;
        self.null_count = 0;
        if let Some(ref mut nan_count) = self.nan_count {
            *nan_count = 0;
        }
        if let Some(ref mut negative) = self.negative_nan_count {
            *negative = 0;
        }
        if let Some(ref mut item_nulls) = self.item_nulls {
            *item_nulls = 0;
        }
        self.buffer_memory = 0;
    }
}

macro_rules! find_extrema_primitive {
    ($array:expr, $arrow_type:ty) => {{
        let typed = $array.as_primitive::<$arrow_type>();
        let values = typed.values();
        let mut min_idx = 0usize;
        let mut max_idx = 0usize;
        let mut initialized = false;
        if typed.null_count() == 0 {
            if let Some((&first, rest)) = values.split_first() {
                let mut min_val = first;
                let mut max_val = first;
                initialized = true;
                for (offset, &v) in rest.iter().enumerate() {
                    if v < min_val {
                        min_val = v;
                        min_idx = offset + 1;
                    }
                    if v > max_val {
                        max_val = v;
                        max_idx = offset + 1;
                    }
                }
            }
        } else if let Some(nulls) = typed.nulls() {
            let mut slices = nulls.valid_slices();
            if let Some((start, end)) = slices.find(|&(start, end)| start < end) {
                let slice = &values[start..end];
                let mut min_val = slice[0];
                let mut max_val = slice[0];
                min_idx = start;
                max_idx = start;
                initialized = true;
                for (offset, &v) in slice[1..].iter().enumerate() {
                    if v < min_val {
                        min_val = v;
                        min_idx = start + 1 + offset;
                    }
                    if v > max_val {
                        max_val = v;
                        max_idx = start + 1 + offset;
                    }
                }
                for (start, end) in slices {
                    for (offset, &v) in values[start..end].iter().enumerate() {
                        if v < min_val {
                            min_val = v;
                            min_idx = start + offset;
                        }
                        if v > max_val {
                            max_val = v;
                            max_idx = start + offset;
                        }
                    }
                }
            }
        }
        if initialized {
            (Some(min_idx), Some(max_idx))
        } else {
            (None, None)
        }
    }};
}

// Float extrema are handled by `simd::try_find_primitive_extrema_indices`.

fn bfloat16_arrow_scalar(value: bf16) -> Result<ArrowScalar> {
    let single: ArrayRef = Arc::new(FixedSizeBinaryArray::new(
        2,
        value.to_le_bytes().to_vec().into(),
        None,
    ));
    ArrowScalar::try_from_array(single)
}

fn sliced_nulls(nulls: Option<&NullBuffer>, start: usize, len: usize) -> Option<NullBuffer> {
    nulls
        .filter(|n| n.null_count() != 0)
        .map(|n| n.slice(start, len))
}

fn logical_null_count_in_range(
    data_type: &DataType,
    logical_nulls: Option<&NullBuffer>,
    range: Range<usize>,
) -> u64 {
    if matches!(data_type, DataType::Null) {
        return (range.end - range.start) as u64;
    }
    match logical_nulls {
        Some(nb) if nb.null_count() != 0 => nb.slice(range.start, range.len()).null_count() as u64,
        _ => 0,
    }
}

fn collect_list_ranges<O: OffsetSizeTrait>(
    offsets: &[O],
    nulls: Option<&NullBuffer>,
    row_start: usize,
    row_end: usize,
    out: &mut Vec<Range<usize>>,
) {
    let Some(nb) = nulls.filter(|n| n.null_count() != 0) else {
        let start = offsets[row_start].to_usize().unwrap();
        let end = offsets[row_end].to_usize().unwrap();
        if start < end {
            out.push(start..end);
        }
        return;
    };
    let row_nb = if row_start == 0 && row_end == nb.len() {
        None
    } else {
        Some(nb.slice(row_start, row_end - row_start))
    };
    let nb_ref = row_nb.as_ref().unwrap_or(nb);
    if nb_ref.null_count() == row_end - row_start {
        return;
    }
    for (rel_start, rel_end) in nb_ref.valid_slices() {
        let r0 = row_start + rel_start;
        let r1 = row_start + rel_end;
        let start = offsets[r0].to_usize().unwrap();
        let end = offsets[r1].to_usize().unwrap();
        if start < end {
            out.push(start..end);
        }
    }
}

fn collect_fsl_ranges(
    base: usize,
    value_len: usize,
    nulls: Option<&NullBuffer>,
    row_start: usize,
    row_end: usize,
    out: &mut Vec<Range<usize>>,
) {
    let Some(nb) = nulls.filter(|n| n.null_count() != 0) else {
        out.push((base + row_start * value_len)..(base + row_end * value_len));
        return;
    };
    let row_nb = if row_start == 0 && row_end == nb.len() {
        None
    } else {
        Some(nb.slice(row_start, row_end - row_start))
    };
    let nb_ref = row_nb.as_ref().unwrap_or(nb);
    if nb_ref.null_count() == row_end - row_start {
        return;
    }
    for (rel_start, rel_end) in nb_ref.valid_slices() {
        let r0 = row_start + rel_start;
        let r1 = row_start + rel_end;
        out.push((base + r0 * value_len)..(base + r1 * value_len));
    }
}

macro_rules! find_extrema_bytes {
    (@typed $typed:expr) => {{
        let typed = $typed;
        let mut min_idx: Option<usize> = None;
        let mut max_idx: Option<usize> = None;
        let mut min_val = None;
        let mut max_val = None;
        let mut scan = |start: usize, end: usize| {
            for i in start..end {
                let v = typed.value(i);
                match (min_val, max_val) {
                    (None, None) => {
                        min_val = Some(v);
                        max_val = Some(v);
                        min_idx = Some(i);
                        max_idx = Some(i);
                    }
                    (Some(mn), Some(mx)) => {
                        if v < mn {
                            min_val = Some(v);
                            min_idx = Some(i);
                        } else if v > mx {
                            max_val = Some(v);
                            max_idx = Some(i);
                        }
                    }
                    _ => unreachable!(),
                }
            }
        };
        if typed.null_count() == 0 {
            scan(0, typed.len());
        } else if let Some(nulls) = typed.nulls() {
            for (start, end) in nulls.valid_slices() {
                scan(start, end);
            }
        }
        (min_idx, max_idx)
    }};
    ($array:expr, $cast:ident :: < $offset:ty >) => {
        find_extrema_bytes!(@typed $array.$cast::<$offset>())
    };
    ($array:expr, $cast:ident) => {
        find_extrema_bytes!(@typed $array.$cast())
    };
}

fn field_has_bfloat16_leaf(field: &Field) -> bool {
    if is_bfloat16_field(field) {
        return true;
    }
    match field.data_type() {
        DataType::List(child) | DataType::LargeList(child) | DataType::FixedSizeList(child, _) => {
            field_has_bfloat16_leaf(child)
        }
        _ => false,
    }
}

fn field_type_label(field: &Field) -> String {
    if field_has_bfloat16_leaf(field) {
        BFLOAT16_EXT_NAME.to_string()
    } else {
        format!("{:?}", field.data_type())
    }
}

fn bfloat16_from_bytes(bytes: &[u8]) -> bf16 {
    bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn bfloat16_scalar_value(scalar: &ArrowScalar) -> bf16 {
    let array = scalar.as_array().as_fixed_size_binary();
    bfloat16_from_bytes(array.value(0))
}

#[inline]
fn bf16_is_nan(bits: u16) -> bool {
    (bits & 0x7fff) > 0x7f80
}

#[inline]
fn bf16_total_order_key(bits: u16) -> i16 {
    let signed = bits as i16;
    let mask = ((signed >> 15) as u16) >> 1;
    signed ^ (mask as i16)
}

#[inline]
fn bfloat16_raw_bytes(typed: &FixedSizeBinaryArray) -> &[u8] {
    debug_assert_eq!(typed.value_length(), 2);
    let start = typed.offset() * 2;
    let end = start + typed.len() * 2;
    &typed.value_data()[start..end]
}

fn count_bfloat16_nans(array: &ArrayRef) -> NanCounts {
    let typed = array.as_fixed_size_binary();
    let raw = bfloat16_raw_bytes(typed);
    let mut counts = NanCounts::default();
    let mut scan = |bytes: &[u8]| {
        for &chunk in bytes.as_chunks::<2>().0 {
            let bits = u16::from_le_bytes(chunk);
            if bf16_is_nan(bits) {
                counts.total += 1;
                counts.negative += (bits >> 15) as u64;
            }
        }
    };
    if typed.null_count() == 0 {
        scan(raw);
    } else if let Some(nulls) = typed.nulls() {
        for (start, end) in nulls.valid_slices() {
            scan(&raw[start * 2..end * 2]);
        }
    }
    counts
}

fn find_bfloat16_min_max(array: &ArrayRef) -> Result<(Option<ArrowScalar>, Option<ArrowScalar>)> {
    let typed = array.as_fixed_size_binary();
    let raw = bfloat16_raw_bytes(typed);
    let mut min_idx: Option<usize> = None;
    let mut max_idx: Option<usize> = None;
    let mut min_key = i16::MAX;
    let mut max_key = i16::MIN;
    let mut scan = |start: usize, end: usize| {
        for (offset, &chunk) in raw[start * 2..end * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
        {
            let bits = u16::from_le_bytes(chunk);
            if bf16_is_nan(bits) {
                continue;
            }
            let key = bf16_total_order_key(bits);
            if min_idx.is_none() || key < min_key {
                min_key = key;
                min_idx = Some(start + offset);
            }
            if max_idx.is_none() || key > max_key {
                max_key = key;
                max_idx = Some(start + offset);
            }
        }
    };
    if typed.null_count() == 0 {
        scan(0, typed.len());
    } else if let Some(nulls) = typed.nulls() {
        for (start, end) in nulls.valid_slices() {
            scan(start, end);
        }
    }

    let min_scalar = min_idx
        .map(|i| ArrowScalar::try_new(array, i))
        .transpose()?;
    let max_scalar = max_idx
        .map(|i| ArrowScalar::try_new(array, i))
        .transpose()?;
    Ok((min_scalar, max_scalar))
}

fn find_min_max(array: &ArrayRef) -> Result<(Option<ArrowScalar>, Option<ArrowScalar>)> {
    let (min_idx, max_idx) = find_min_max_indices(array)?;

    let min_scalar = min_idx
        .map(|i| ArrowScalar::try_new(array, i))
        .transpose()?;
    let max_scalar = max_idx
        .map(|i| ArrowScalar::try_new(array, i))
        .transpose()?;

    Ok((min_scalar, max_scalar))
}

fn find_min_max_indices(array: &ArrayRef) -> Result<(Option<usize>, Option<usize>)> {
    use DataType::*;

    if let Some(res) = simd::try_find_primitive_extrema_indices(array) {
        return Ok(res);
    }

    let result = match array.data_type() {
        // 8/16-bit integers and Decimal128/256 use the scalar primitive extrema path.
        Int8 => find_extrema_primitive!(array, Int8Type),
        Int16 => find_extrema_primitive!(array, Int16Type),
        UInt8 => find_extrema_primitive!(array, UInt8Type),
        UInt16 => find_extrema_primitive!(array, UInt16Type),
        Decimal128(_, _) => find_extrema_primitive!(array, Decimal128Type),
        Decimal256(_, _) => find_extrema_primitive!(array, Decimal256Type),

        // Boolean: word-level 64-bit scan with early exit once both false and true are seen.
        Boolean => find_boolean_extrema_indices(array.as_boolean()),

        // String types
        Utf8 => find_extrema_bytes!(array, as_string::<i32>),
        LargeUtf8 => find_extrema_bytes!(array, as_string::<i64>),

        // Binary types
        Binary => find_extrema_bytes!(array, as_binary::<i32>),
        LargeBinary => find_extrema_bytes!(array, as_binary::<i64>),
        // Unsigned lexicographic byte order, matching the FixedSizeBinary arm
        // of `arrow_ord::ord::make_comparator`.
        FixedSizeBinary(_) => find_extrema_bytes!(array, as_fixed_size_binary),

        // For unsupported types we skip min/max (and nan_count).
        // null_count and buffer_memory are already tracked above.
        _ => return Ok((None, None)),
    };

    Ok(result)
}

/// Word-level 64-bit extrema scan for `BooleanArray` with early exit once both
/// `false` (`min`) and `true` (`max`) have been located. Handles arbitrary
/// non-zero value and validity bit offsets.
fn find_boolean_extrema_indices(
    typed: &arrow_array::BooleanArray,
) -> (Option<usize>, Option<usize>) {
    let len = typed.len();
    if len == 0 {
        return (None, None);
    }
    if typed.null_count() == len {
        return (None, None);
    }
    let val_bits = typed.values();
    let val_buf = val_bits.inner().as_slice();
    let val_offset = val_bits.offset();
    let nulls = typed.nulls().filter(|n| n.null_count() != 0);
    let null_buf_and_off = nulls.map(|n| (n.inner().inner().as_slice(), n.offset()));

    let mut first_valid: Option<usize> = None;
    let mut min_idx: Option<usize> = None;
    let mut max_idx: Option<usize> = None;
    let mut pos = 0usize;
    while pos < len && (first_valid.is_none() || min_idx.is_none() || max_idx.is_none()) {
        let chunk = (len - pos).min(64);
        let val_word = read_u64_bits(val_buf, val_offset + pos, chunk);
        let valid_word = match null_buf_and_off {
            None => {
                if chunk == 64 {
                    u64::MAX
                } else {
                    (1u64 << chunk) - 1
                }
            }
            Some((nb, noff)) => read_u64_bits(nb, noff + pos, chunk),
        };
        if valid_word != 0 {
            if first_valid.is_none() {
                first_valid = Some(pos + valid_word.trailing_zeros() as usize);
            }
            let true_word = val_word & valid_word;
            let false_word = (!val_word) & valid_word;
            if min_idx.is_none() && false_word != 0 {
                min_idx = Some(pos + false_word.trailing_zeros() as usize);
            }
            if max_idx.is_none() && true_word != 0 {
                max_idx = Some(pos + true_word.trailing_zeros() as usize);
            }
        }
        pos += chunk;
    }
    let Some(first) = first_valid else {
        return (None, None);
    };
    (
        Some(min_idx.unwrap_or(first)),
        Some(max_idx.unwrap_or(first)),
    )
}

#[inline]
fn read_u64_bits(bitmap: &[u8], bit_offset: usize, remaining: usize) -> u64 {
    if remaining >= 64 {
        let byte_idx = bit_offset >> 3;
        let bit_shift = bit_offset & 7;
        let lo = u64::from_le_bytes([
            bitmap[byte_idx],
            bitmap[byte_idx + 1],
            bitmap[byte_idx + 2],
            bitmap[byte_idx + 3],
            bitmap[byte_idx + 4],
            bitmap[byte_idx + 5],
            bitmap[byte_idx + 6],
            bitmap[byte_idx + 7],
        ]);
        if bit_shift == 0 {
            lo
        } else {
            let hi = u64::from(bitmap[byte_idx + 8]);
            (lo >> bit_shift) | (hi << (64 - bit_shift))
        }
    } else {
        let mut word = 0u64;
        for i in 0..remaining {
            let b = bit_offset + i;
            if (bitmap[b >> 3] >> (b & 7)) & 1 != 0 {
                word |= 1u64 << i;
            }
        }
        word
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use std::collections::HashMap;

    use arrow_array::*;
    use arrow_schema::{DataType, Field};
    use half::bf16;
    use rstest::rstest;

    use crate::ARROW_EXT_NAME_KEY;
    use crate::bfloat16::{BFLOAT16_EXT_NAME, BFloat16Array};

    use super::*;

    #[test]
    fn test_empty_array() {
        let mut acc = StatisticsAccumulator::new(&DataType::Int32);
        let array: ArrayRef = Arc::new(Int32Array::from(Vec::<i32>::new()));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert!(stats.min.is_none());
        assert!(stats.max.is_none());
        assert_eq!(stats.null_count, 0);
        assert_eq!(stats.nan_count, None);
    }

    #[test]
    fn test_all_nulls() {
        let mut acc = StatisticsAccumulator::new(&DataType::Int32);
        let array: ArrayRef = Arc::new(Int32Array::from(vec![None, None, None]));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert!(stats.min.is_none());
        assert!(stats.max.is_none());
        assert_eq!(stats.null_count, 3);
    }

    #[test]
    fn test_null_type_counts_logical_nulls() {
        // A NullArray has no validity buffer, so `null_count()` is 0.
        let mut acc = StatisticsAccumulator::new(&DataType::Null);
        let array: ArrayRef = Arc::new(NullArray::new(3));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert!(stats.min.is_none());
        assert!(stats.max.is_none());
        assert_eq!(stats.null_count, 3);

        let mut builder = builder::ListBuilder::new(builder::NullBuilder::new());
        builder.values().append_nulls(2);
        builder.append(true);
        builder.append(true);
        builder.values().append_null();
        builder.append(true);
        let list: ArrayRef = Arc::new(builder.finish());
        let mut acc = StatisticsAccumulator::new(list.data_type());
        acc.update(&list).unwrap();
        let stats = acc.finish();
        assert_eq!(stats.null_count, 0);
        assert_eq!(stats.item_nulls, Some(3));
    }

    #[test]
    fn test_single_value() {
        let mut acc = StatisticsAccumulator::new(&DataType::Int32);
        let array: ArrayRef = Arc::new(Int32Array::from(vec![42]));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert_eq!(stats.min.as_ref().unwrap(), stats.max.as_ref().unwrap());
        assert_eq!(format!("{}", stats.min.unwrap()), "42");
    }

    #[test]
    fn test_basic_int_stats() {
        let mut acc = StatisticsAccumulator::new(&DataType::Int32);
        let array: ArrayRef = Arc::new(Int32Array::from(vec![1, 5, 3, 2, 4]));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert_eq!(format!("{}", stats.min.unwrap()), "1");
        assert_eq!(format!("{}", stats.max.unwrap()), "5");
        assert_eq!(stats.null_count, 0);
        assert_eq!(stats.nan_count, None);
    }

    #[test]
    fn test_with_nulls() {
        let mut acc = StatisticsAccumulator::new(&DataType::Int32);
        let array: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None, Some(3)]));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert_eq!(format!("{}", stats.min.unwrap()), "1");
        assert_eq!(format!("{}", stats.max.unwrap()), "3");
        assert_eq!(stats.null_count, 1);
    }

    #[test]
    fn test_float_nan_excluded() {
        let mut acc = StatisticsAccumulator::new(&DataType::Float64);
        let array: ArrayRef = Arc::new(Float64Array::from(vec![1.0, f64::NAN, 3.0]));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert_eq!(format!("{}", stats.min.unwrap()), "1.0");
        assert_eq!(format!("{}", stats.max.unwrap()), "3.0");
        assert_eq!(stats.nan_count, Some(1));
        assert_eq!(stats.negative_nan_count, Some(0));
    }

    #[test]
    fn test_nan_sign_split() {
        let mut acc = StatisticsAccumulator::new(&DataType::Float64);
        let array: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(2.0),
            Some(f64::NAN),
            Some(-f64::NAN),
            Some(-f64::NAN),
            None,
            Some(-7.0),
        ]));
        acc.update(&array).unwrap();
        // A second batch, merged counting.
        let more: ArrayRef = Arc::new(Float64Array::from(vec![-f64::NAN, 9.0]));
        acc.update(&more).unwrap();
        let stats = acc.finish();
        // Bounds exclude NaNs of either sign.
        assert_eq!(format!("{}", stats.min.unwrap()), "-7.0");
        assert_eq!(format!("{}", stats.max.unwrap()), "9.0");
        assert_eq!(stats.null_count, 1);
        assert_eq!(stats.nan_count, Some(4));
        assert_eq!(stats.negative_nan_count, Some(3));
    }

    #[test]
    fn test_nan_sign_split_f32_and_merge_and_reset() {
        let mut a = StatisticsAccumulator::new(&DataType::Float32);
        let arr: ArrayRef = Arc::new(Float32Array::from(vec![f32::NAN, -f32::NAN, 1.0]));
        a.update(&arr).unwrap();
        let mut b = StatisticsAccumulator::new(&DataType::Float32);
        let arr: ArrayRef = Arc::new(Float32Array::from(vec![-f32::NAN]));
        b.update(&arr).unwrap();
        a.merge(&b).unwrap();
        let stats = a.statistics();
        assert_eq!(stats.nan_count, Some(3));
        assert_eq!(stats.negative_nan_count, Some(2));
        a.reset();
        let stats = a.statistics();
        assert_eq!(stats.nan_count, Some(0));
        assert_eq!(stats.negative_nan_count, Some(0));
    }

    #[test]
    fn test_non_float_has_no_nan_split() {
        let acc = StatisticsAccumulator::new(&DataType::Int64);
        let stats = acc.finish();
        assert_eq!(stats.nan_count, None);
        assert_eq!(stats.negative_nan_count, None);
    }

    #[test]
    fn test_all_nan() {
        let mut acc = StatisticsAccumulator::new(&DataType::Float64);
        let array: ArrayRef = Arc::new(Float64Array::from(vec![f64::NAN, f64::NAN]));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert!(stats.min.is_none());
        assert!(stats.max.is_none());
        assert_eq!(stats.nan_count, Some(2));
    }

    #[test]
    fn test_null_and_nan() {
        let mut acc = StatisticsAccumulator::new(&DataType::Float64);
        let array: ArrayRef = Arc::new(Float64Array::from(vec![None, Some(f64::NAN)]));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert!(stats.min.is_none());
        assert!(stats.max.is_none());
        assert_eq!(stats.null_count, 1);
        assert_eq!(stats.nan_count, Some(1));
    }

    #[test]
    fn test_multiple_updates() {
        let mut acc = StatisticsAccumulator::new(&DataType::Int32);
        let a1: ArrayRef = Arc::new(Int32Array::from(vec![5, 3]));
        let a2: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None, Some(7)]));
        acc.update(&a1).unwrap();
        acc.update(&a2).unwrap();
        let stats = acc.finish();
        assert_eq!(format!("{}", stats.min.unwrap()), "1");
        assert_eq!(format!("{}", stats.max.unwrap()), "7");
        assert_eq!(stats.null_count, 1);
    }

    #[test]
    fn test_merge() {
        let mut acc1 = StatisticsAccumulator::new(&DataType::Int32);
        let a1: ArrayRef = Arc::new(Int32Array::from(vec![1, 5]));
        acc1.update(&a1).unwrap();

        let mut acc2 = StatisticsAccumulator::new(&DataType::Int32);
        let a2: ArrayRef = Arc::new(Int32Array::from(vec![Some(3), None, Some(10)]));
        acc2.update(&a2).unwrap();

        acc1.merge(&acc2).unwrap();
        let stats = acc1.finish();
        assert_eq!(format!("{}", stats.min.unwrap()), "1");
        assert_eq!(format!("{}", stats.max.unwrap()), "10");
        assert_eq!(stats.null_count, 1);
    }

    #[test]
    fn test_merge_type_mismatch() {
        let acc1 = StatisticsAccumulator::new(&DataType::Int32);
        let acc2 = StatisticsAccumulator::new(&DataType::Float64);
        let mut acc1 = acc1;
        assert!(acc1.merge(&acc2).is_err());
    }

    #[test]
    fn test_type_mismatch_error() {
        let mut acc = StatisticsAccumulator::new(&DataType::Int32);
        let array: ArrayRef = Arc::new(Float64Array::from(vec![1.0]));
        assert!(acc.update(&array).is_err());
    }

    #[test]
    fn test_reset() {
        let mut acc = StatisticsAccumulator::new(&DataType::Int32);
        let array: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None, Some(3)]));
        acc.update(&array).unwrap();
        acc.reset();
        let stats = acc.finish();
        assert!(stats.min.is_none());
        assert!(stats.max.is_none());
        assert_eq!(stats.null_count, 0);
        assert_eq!(stats.nan_count, None);
    }

    #[test]
    fn test_string_stats() {
        let mut acc = StatisticsAccumulator::new(&DataType::Utf8);
        let array: ArrayRef = Arc::new(StringArray::from(vec!["apple", "cherry", "banana"]));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert_eq!(format!("{}", stats.min.unwrap()), "apple");
        assert_eq!(format!("{}", stats.max.unwrap()), "cherry");
    }

    #[test]
    fn test_boolean_stats() {
        let mut acc = StatisticsAccumulator::new(&DataType::Boolean);
        let array: ArrayRef = Arc::new(BooleanArray::from(vec![true, false]));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert_eq!(format!("{}", stats.min.unwrap()), "false");
        assert_eq!(format!("{}", stats.max.unwrap()), "true");
    }

    fn fixed_size_binary(values: &[Option<[u8; 16]>]) -> ArrayRef {
        Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(values.iter().copied(), 16)
                .unwrap(),
        )
    }

    fn fixed_size_binary_value(scalar: &ArrowScalar) -> Vec<u8> {
        scalar.as_array().as_fixed_size_binary().value(0).to_vec()
    }

    /// Fixed-size binary orders by unsigned bytes, first byte most significant.
    #[test]
    fn test_fixed_size_binary_stats_with_nulls() {
        let mut low = [0xFF; 16];
        low[0] = 0x01;
        let mut high = [0x00; 16];
        high[0] = 0x80;
        let mid = [0x10; 16];
        let array = fixed_size_binary(&[Some(mid), None, Some(high), Some(low), None]);
        let mut acc = StatisticsAccumulator::new(&DataType::FixedSizeBinary(16));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        let min = stats.min.unwrap();
        let max = stats.max.unwrap();
        assert_eq!(min.data_type(), &DataType::FixedSizeBinary(16));
        assert_eq!(fixed_size_binary_value(&min), low.to_vec());
        assert_eq!(fixed_size_binary_value(&max), high.to_vec());
        assert_eq!(stats.null_count, 2);
        assert_eq!(stats.nan_count, None);
    }

    #[test]
    fn test_fixed_size_binary_all_nulls() {
        let array = fixed_size_binary(&[None, None, None]);
        let mut acc = StatisticsAccumulator::new(&DataType::FixedSizeBinary(16));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert!(stats.min.is_none());
        assert!(stats.max.is_none());
        assert_eq!(stats.null_count, 3);
    }

    #[test]
    fn test_fixed_size_binary_multiple_updates_and_merge() {
        let mut acc = StatisticsAccumulator::new(&DataType::FixedSizeBinary(16));
        acc.update(&fixed_size_binary(&[Some([0x20; 16]), None]))
            .unwrap();
        acc.update(&fixed_size_binary(&[Some([0x05; 16]), Some([0x30; 16])]))
            .unwrap();
        let before_merge = acc.statistics();
        assert_eq!(
            fixed_size_binary_value(before_merge.min.as_ref().unwrap()),
            vec![0x05; 16]
        );
        assert_eq!(
            fixed_size_binary_value(before_merge.max.as_ref().unwrap()),
            vec![0x30; 16]
        );

        let mut other = StatisticsAccumulator::new(&DataType::FixedSizeBinary(16));
        other
            .update(&fixed_size_binary(&[Some([0xF0; 16]), None]))
            .unwrap();
        acc.merge(&other).unwrap();
        let stats = acc.finish();
        assert_eq!(fixed_size_binary_value(&stats.min.unwrap()), vec![0x05; 16]);
        assert_eq!(fixed_size_binary_value(&stats.max.unwrap()), vec![0xF0; 16]);
        assert_eq!(stats.null_count, 2);
    }

    fn bfloat16_field() -> Field {
        Field::new("x", DataType::FixedSizeBinary(2), true).with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            BFLOAT16_EXT_NAME.to_string(),
        )]))
    }

    fn bfloat16_storage(values: &[Option<bf16>]) -> ArrayRef {
        Arc::new(BFloat16Array::from_iter(values.iter().copied()).into_inner())
    }

    fn plain_binary2(values: &[&[u8]]) -> ArrayRef {
        Arc::new(FixedSizeBinaryArray::try_from_iter(values.iter().copied()).unwrap())
    }

    /// 1.0 is `80 3f` and 2.0 is `00 40`. Byte order reverses those values.
    #[test]
    fn test_bfloat16_numeric_order_nan_and_type_check() {
        let one = [0x80, 0x3f];
        let two = [0x00, 0x40];
        let field = bfloat16_field();
        let array = bfloat16_storage(&[
            Some(bf16::from_f32(1.0)),
            Some(bf16::NAN),
            Some(bf16::from_bits(bf16::NAN.to_bits() | 0x8000)),
            None,
            Some(bf16::from_f32(2.0)),
        ]);

        let mut acc = StatisticsAccumulator::new_for_field(&field);
        assert!(acc.is_bfloat16());
        assert!(acc.update(&array).is_err());
        acc.update_for_field(&array, &field).unwrap();
        let stats = acc.statistics();
        assert_eq!(
            bfloat16_scalar_value(stats.min.as_ref().unwrap()),
            bf16::from_f32(1.0)
        );
        assert_eq!(
            bfloat16_scalar_value(stats.max.as_ref().unwrap()),
            bf16::from_f32(2.0)
        );
        assert_eq!(stats.null_count, 1);
        assert_eq!(stats.nan_count, Some(2));
        assert_eq!(stats.negative_nan_count, Some(1));

        let plain = plain_binary2(&[&one, &two]);
        let plain_field = Field::new("x", DataType::FixedSizeBinary(2), true);
        assert!(acc.update_for_field(&plain, &plain_field).is_err());

        let mut binary_acc = StatisticsAccumulator::new(&DataType::FixedSizeBinary(2));
        assert!(binary_acc.update_for_field(&array, &field).is_err());
        binary_acc.update(&plain).unwrap();
        let binary_stats = binary_acc.finish();
        assert_eq!(
            fixed_size_binary_value(binary_stats.min.as_ref().unwrap()),
            two.to_vec()
        );
        assert_eq!(
            fixed_size_binary_value(binary_stats.max.as_ref().unwrap()),
            one.to_vec()
        );
        assert_eq!(binary_stats.nan_count, None);
    }

    #[test]
    fn test_bfloat16_batches_compare_numerically() {
        let field = bfloat16_field();
        let mut acc = StatisticsAccumulator::new_for_field(&field);
        acc.update_for_field(&bfloat16_storage(&[Some(bf16::from_f32(2.0))]), &field)
            .unwrap();
        acc.update_for_field(
            &bfloat16_storage(&[Some(bf16::from_f32(1.0)), Some(bf16::from_f32(-3.0))]),
            &field,
        )
        .unwrap();
        let stats = acc.finish();
        assert_eq!(
            bfloat16_scalar_value(stats.min.as_ref().unwrap()),
            bf16::from_f32(-3.0)
        );
        assert_eq!(
            bfloat16_scalar_value(stats.max.as_ref().unwrap()),
            bf16::from_f32(2.0)
        );
    }

    fn oracle_count_bfloat16_nans(array: &ArrayRef) -> NanCounts {
        let typed = array.as_fixed_size_binary();
        let mut counts = NanCounts::default();
        for i in 0..typed.len() {
            if typed.is_null(i) {
                continue;
            }
            let value = bfloat16_from_bytes(typed.value(i));
            if value.is_nan() {
                counts.total += 1;
                if value.is_sign_negative() {
                    counts.negative += 1;
                }
            }
        }
        counts
    }

    fn oracle_find_bfloat16_min_max(array: &ArrayRef) -> (Option<u16>, Option<u16>) {
        let typed = array.as_fixed_size_binary();
        let mut min_val: Option<bf16> = None;
        let mut max_val: Option<bf16> = None;
        for i in 0..typed.len() {
            if typed.is_null(i) {
                continue;
            }
            let value = bfloat16_from_bytes(typed.value(i));
            if value.is_nan() {
                continue;
            }
            if min_val.is_none()
                || value.total_cmp(min_val.as_ref().unwrap()) == std::cmp::Ordering::Less
            {
                min_val = Some(value);
            }
            if max_val.is_none()
                || value.total_cmp(max_val.as_ref().unwrap()) == std::cmp::Ordering::Greater
            {
                max_val = Some(value);
            }
        }
        (min_val.map(bf16::to_bits), max_val.map(bf16::to_bits))
    }

    #[test]
    fn test_bfloat16_raw_bit_helpers_match_half_oracle() {
        for bits in 0u16..=u16::MAX {
            let value = bf16::from_bits(bits);
            assert_eq!(
                bf16_is_nan(bits),
                value.is_nan(),
                "NaN mismatch for {bits:#06x}"
            );
            assert_eq!(
                (bits >> 15) == 1,
                value.is_sign_negative(),
                "sign mismatch for {bits:#06x}"
            );
        }

        let mut samples: Vec<u16> = vec![
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // smallest positive subnormal
            0x8001, // smallest negative subnormal
            0x007f, // largest positive subnormal
            0x807f, // largest negative subnormal
            0x0080, // smallest positive normal
            0x8080, // smallest negative normal
            0x7f7f, // max finite
            0xff7f, // min finite
            0x7f80, // +inf
            0xff80, // -inf
        ];
        samples.extend((0u16..=u16::MAX).step_by(257).filter(|&b| !bf16_is_nan(b)));
        for &a in &samples {
            for &b in &samples {
                assert_eq!(
                    bf16_total_order_key(a).cmp(&bf16_total_order_key(b)),
                    bf16::from_bits(a).total_cmp(&bf16::from_bits(b)),
                    "total_cmp mismatch for {a:#06x} vs {b:#06x}"
                );
            }
        }
    }

    #[test]
    fn test_bfloat16_raw_scan_edge_cases_and_slices() {
        let cases: Vec<ArrayRef> = vec![
            // Empty
            bfloat16_storage(&[]),
            // All null
            bfloat16_storage(&[None, None, None]),
            // All NaN (positive/negative, quiet/signaling)
            bfloat16_storage(&[
                Some(bf16::from_bits(0x7fc0)), // +qNaN
                Some(bf16::from_bits(0xffc0)), // -qNaN
                Some(bf16::from_bits(0x7f81)), // +sNaN
                Some(bf16::from_bits(0xff81)), // -sNaN
            ]),
            // Signed zeros only (-0.0 < +0.0 under total_cmp)
            bfloat16_storage(&[Some(bf16::from_bits(0x0000)), Some(bf16::from_bits(0x8000))]),
            // Subnormals, infinities, mixed NaNs and nulls
            bfloat16_storage(&[
                Some(bf16::from_bits(0xff80)), // -inf (sliced out below)
                None,
                Some(bf16::from_bits(0x7f81)), // +sNaN (sliced out below)
                Some(bf16::from_bits(0x8001)), // -subnormal
                Some(bf16::from_bits(0xffc1)), // -qNaN
                None,
                Some(bf16::from_bits(0x0000)), // +0.0
                Some(bf16::from_bits(0x8000)), // -0.0
                Some(bf16::from_bits(0x0001)), // +subnormal
                Some(bf16::from_bits(0x7fc0)), // +qNaN
                None,
                Some(bf16::from_bits(0xff81)), // -sNaN
                Some(bf16::from_bits(0x7f80)), // +inf (sliced out below)
            ]),
        ];

        for array in &cases {
            let expected_nans = oracle_count_bfloat16_nans(array);
            assert_eq!(count_bfloat16_nans(array), expected_nans);

            let (min_s, max_s) = find_bfloat16_min_max(array).unwrap();
            let got = (
                min_s.as_ref().map(|s| bfloat16_scalar_value(s).to_bits()),
                max_s.as_ref().map(|s| bfloat16_scalar_value(s).to_bits()),
            );
            assert_eq!(got, oracle_find_bfloat16_min_max(array));
        }

        // Verify signed zero bits specifically.
        let (min_z, max_z) = find_bfloat16_min_max(&cases[3]).unwrap();
        assert_eq!(
            bfloat16_scalar_value(min_z.as_ref().unwrap()).to_bits(),
            0x8000
        );
        assert_eq!(
            bfloat16_scalar_value(max_z.as_ref().unwrap()).to_bits(),
            0x0000
        );

        // Non-zero offset slices covering both null and non-null sub-ranges.
        let base = &cases[4];
        for offset in 0..base.len() {
            for len in 0..=(base.len() - offset) {
                let sliced = base.slice(offset, len);
                assert_eq!(
                    count_bfloat16_nans(&sliced),
                    oracle_count_bfloat16_nans(&sliced),
                    "nan mismatch for slice({offset}, {len})"
                );
                let (min_s, max_s) = find_bfloat16_min_max(&sliced).unwrap();
                let got = (
                    min_s.as_ref().map(|s| bfloat16_scalar_value(s).to_bits()),
                    max_s.as_ref().map(|s| bfloat16_scalar_value(s).to_bits()),
                );
                assert_eq!(
                    got,
                    oracle_find_bfloat16_min_max(&sliced),
                    "minmax mismatch for slice({offset}, {len})"
                );
            }
        }
    }

    fn bfloat16_item_field() -> Arc<Field> {
        Arc::new(bfloat16_field().with_name("item"))
    }

    fn plain_binary2_item_field() -> Arc<Field> {
        Arc::new(Field::new("item", DataType::FixedSizeBinary(2), true))
    }

    fn nested_bfloat16_case(kind: &str, values: ArrayRef) -> (Field, ArrayRef) {
        let item = bfloat16_item_field();
        match kind {
            "list" => {
                let field = Field::new("x", DataType::List(item.clone()), true);
                let offsets = arrow_buffer::OffsetBuffer::from_lengths([values.len()]);
                let array = ListArray::new(item, offsets, values, None);
                (field, Arc::new(array))
            }
            "large_list" => {
                let field = Field::new("x", DataType::LargeList(item.clone()), true);
                let offsets = arrow_buffer::OffsetBuffer::from_lengths([values.len()]);
                let array = LargeListArray::new(item, offsets, values, None);
                (field, Arc::new(array))
            }
            "fixed_size_list" => {
                let size = i32::try_from(values.len()).unwrap();
                let field = Field::new("x", DataType::FixedSizeList(item.clone(), size), true);
                let array = FixedSizeListArray::new(item, size, values, None);
                (field, Arc::new(array))
            }
            other => panic!("unknown list kind {other}"),
        }
    }

    fn nested_plain_binary2_case(kind: &str, values: ArrayRef) -> (Field, ArrayRef) {
        let item = plain_binary2_item_field();
        match kind {
            "list" => {
                let field = Field::new("x", DataType::List(item.clone()), true);
                let offsets = arrow_buffer::OffsetBuffer::from_lengths([values.len()]);
                (field, Arc::new(ListArray::new(item, offsets, values, None)))
            }
            "large_list" => {
                let field = Field::new("x", DataType::LargeList(item.clone()), true);
                let offsets = arrow_buffer::OffsetBuffer::from_lengths([values.len()]);
                (
                    field,
                    Arc::new(LargeListArray::new(item, offsets, values, None)),
                )
            }
            "fixed_size_list" => {
                let size = i32::try_from(values.len()).unwrap();
                let field = Field::new("x", DataType::FixedSizeList(item.clone(), size), true);
                (
                    field,
                    Arc::new(FixedSizeListArray::new(item, size, values, None)),
                )
            }
            other => panic!("unknown list kind {other}"),
        }
    }

    #[rstest]
    #[case::list("list")]
    #[case::large_list("large_list")]
    #[case::fixed_size_list("fixed_size_list")]
    fn test_nested_bfloat16_numeric_order_nan_and_mix(#[case] kind: &str) {
        let values = bfloat16_storage(&[
            Some(bf16::from_f32(1.0)),
            Some(bf16::NAN),
            Some(bf16::from_bits(bf16::NAN.to_bits() | 0x8000)),
            Some(bf16::from_f32(2.0)),
        ]);
        let (field, array) = nested_bfloat16_case(kind, values);
        let mut acc = StatisticsAccumulator::new_for_field(&field);
        assert!(acc.is_bfloat16());
        acc.update_for_field(&array, &field).unwrap();
        let stats = acc.statistics();
        assert_eq!(
            bfloat16_scalar_value(stats.min.as_ref().unwrap()),
            bf16::from_f32(1.0)
        );
        assert_eq!(
            bfloat16_scalar_value(stats.max.as_ref().unwrap()),
            bf16::from_f32(2.0)
        );
        assert_eq!(stats.nan_count, Some(2));
        assert_eq!(stats.negative_nan_count, Some(1));
        assert_eq!(stats.item_nulls, Some(0));

        let plain_values = plain_binary2(&[&[0x80, 0x3f], &[0x00, 0x40]]);
        let (plain_field, plain_array) = nested_plain_binary2_case(kind, plain_values.clone());
        assert!(acc.update_for_field(&plain_array, &plain_field).is_err());

        let mut binary_acc = StatisticsAccumulator::new_for_field(&plain_field);
        assert!(!binary_acc.is_bfloat16());
        assert!(binary_acc.update_for_field(&array, &field).is_err());
        binary_acc
            .update_for_field(&plain_array, &plain_field)
            .unwrap();
        let binary_stats = binary_acc.finish();
        assert_eq!(
            fixed_size_binary_value(binary_stats.min.as_ref().unwrap()),
            vec![0x00, 0x40]
        );
        assert_eq!(
            fixed_size_binary_value(binary_stats.max.as_ref().unwrap()),
            vec![0x80, 0x3f]
        );
        assert_eq!(binary_stats.nan_count, None);
    }

    #[rstest]
    #[case::i32(
        DataType::Int32,
        Arc::new(Int32Array::from(vec![3, 1, 2])) as ArrayRef,
        "1", "3"
    )]
    #[case::i64(
        DataType::Int64,
        Arc::new(Int64Array::from(vec![30, 10, 20])) as ArrayRef,
        "10", "30"
    )]
    #[case::u32(
        DataType::UInt32,
        Arc::new(UInt32Array::from(vec![3, 1, 2])) as ArrayRef,
        "1", "3"
    )]
    #[case::u64(
        DataType::UInt64,
        Arc::new(UInt64Array::from(vec![30, 10, 20])) as ArrayRef,
        "10", "30"
    )]
    #[case::f32(
        DataType::Float32,
        Arc::new(Float32Array::from(vec![3.0f32, 1.0, 2.0])) as ArrayRef,
        "1.0", "3.0"
    )]
    #[case::f64(
        DataType::Float64,
        Arc::new(Float64Array::from(vec![3.0f64, 1.0, 2.0])) as ArrayRef,
        "1.0", "3.0"
    )]
    #[case::decimal32(
        DataType::Decimal32(9, 2),
        Arc::new(
            Decimal32Array::from(vec![300, -100, 200])
                .with_precision_and_scale(9, 2)
                .unwrap(),
        ) as ArrayRef,
        "-1.00", "3.00"
    )]
    #[case::decimal64(
        DataType::Decimal64(18, 2),
        Arc::new(
            Decimal64Array::from(vec![300, -100, 200])
                .with_precision_and_scale(18, 2)
                .unwrap(),
        ) as ArrayRef,
        "-1.00", "3.00"
    )]
    #[case::decimal128(
        DataType::Decimal128(10, 2),
        Arc::new(
            Decimal128Array::from(vec![300_i128, 100, 200])
                .with_precision_and_scale(10, 2)
                .unwrap(),
        ) as ArrayRef,
        "1.00", "3.00"
    )]
    #[case::decimal256(
        DataType::Decimal256(76, 2),
        Arc::new(
            Decimal256Array::from_iter_values(
                [300_i64, 100, 200].into_iter().map(Into::into),
            )
            .with_precision_and_scale(76, 2)
            .unwrap(),
        ) as ArrayRef,
        "1.00", "3.00"
    )]
    fn test_rstest_primitives(
        #[case] dt: DataType,
        #[case] array: ArrayRef,
        #[case] expected_min: &str,
        #[case] expected_max: &str,
    ) {
        let mut acc = StatisticsAccumulator::new(&dt);
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert_eq!(format!("{}", stats.min.unwrap()), expected_min);
        assert_eq!(format!("{}", stats.max.unwrap()), expected_max);
    }

    #[test]
    fn test_statistics_does_not_consume() {
        let mut acc = StatisticsAccumulator::new(&DataType::Int32);
        let array: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        acc.update(&array).unwrap();
        let s1 = acc.statistics();
        let s2 = acc.statistics();
        assert_eq!(format!("{}", s1.min.unwrap()), "1");
        assert_eq!(format!("{}", s2.max.unwrap()), "3");
    }

    #[test]
    fn test_merge_into_empty() {
        let mut acc1 = StatisticsAccumulator::new(&DataType::Int32);
        let mut acc2 = StatisticsAccumulator::new(&DataType::Int32);
        let array: ArrayRef = Arc::new(Int32Array::from(vec![5, 10]));
        acc2.update(&array).unwrap();

        acc1.merge(&acc2).unwrap();
        let stats = acc1.finish();
        assert_eq!(format!("{}", stats.min.unwrap()), "5");
        assert_eq!(format!("{}", stats.max.unwrap()), "10");
    }

    #[test]
    fn test_buffer_memory() {
        let mut acc = StatisticsAccumulator::new(&DataType::Int32);
        let a1: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        let a2: ArrayRef = Arc::new(Int32Array::from(vec![4, 5]));
        let expected = a1.get_buffer_memory_size() + a2.get_buffer_memory_size();
        acc.update(&a1).unwrap();
        acc.update(&a2).unwrap();
        let stats = acc.finish();
        assert_eq!(stats.buffer_memory, expected as u64);
        assert!(stats.buffer_memory > 0);
    }

    #[test]
    fn test_buffer_memory_reset() {
        let mut acc = StatisticsAccumulator::new(&DataType::Int32);
        let array: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        acc.update(&array).unwrap();
        assert!(acc.statistics().buffer_memory > 0);
        acc.reset();
        assert_eq!(acc.statistics().buffer_memory, 0);
    }

    #[test]
    fn test_non_list_item_nulls_is_none() {
        let mut acc = StatisticsAccumulator::new(&DataType::Int32);
        let array: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        acc.update(&array).unwrap();
        let stats = acc.finish();
        assert_eq!(stats.item_nulls, None);
    }

    mod list_tests {
        use super::*;
        use arrow_array::builder::{Int32Builder, LargeListBuilder, ListBuilder};
        use arrow_schema::Field;

        fn list_data_type() -> DataType {
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true)))
        }

        fn large_list_data_type() -> DataType {
            DataType::LargeList(Arc::new(Field::new("item", DataType::Int32, true)))
        }

        /// Build a ListArray from a slice of optional lists of optional i32.
        fn build_list_array(rows: &[Option<&[Option<i32>]>]) -> ArrayRef {
            let mut builder = ListBuilder::new(Int32Builder::new());
            for row in rows {
                match row {
                    Some(items) => {
                        for item in *items {
                            match item {
                                Some(v) => builder.values().append_value(*v),
                                None => builder.values().append_null(),
                            }
                        }
                        builder.append(true);
                    }
                    None => builder.append(false),
                }
            }
            Arc::new(builder.finish())
        }

        /// Build a LargeListArray from a slice of optional lists of optional i32.
        fn build_large_list_array(rows: &[Option<&[Option<i32>]>]) -> ArrayRef {
            let mut builder = LargeListBuilder::new(Int32Builder::new());
            for row in rows {
                match row {
                    Some(items) => {
                        for item in *items {
                            match item {
                                Some(v) => builder.values().append_value(*v),
                                None => builder.values().append_null(),
                            }
                        }
                        builder.append(true);
                    }
                    None => builder.append(false),
                }
            }
            Arc::new(builder.finish())
        }

        #[test]
        fn test_list_basic() {
            // [[1, 5], [3, 2, 4]]
            let array = build_list_array(&[
                Some(&[Some(1), Some(5)]),
                Some(&[Some(3), Some(2), Some(4)]),
            ]);
            let mut acc = StatisticsAccumulator::new(&list_data_type());
            acc.update(&array).unwrap();
            let stats = acc.finish();
            assert_eq!(format!("{}", stats.min.unwrap()), "1");
            assert_eq!(format!("{}", stats.max.unwrap()), "5");
            assert_eq!(stats.null_count, 0);
            assert_eq!(stats.item_nulls, Some(0));
            assert_eq!(stats.nan_count, None);
        }

        #[test]
        fn test_list_with_null_items() {
            // [[1, null, 5], [null, 3]]
            let array =
                build_list_array(&[Some(&[Some(1), None, Some(5)]), Some(&[None, Some(3)])]);
            let mut acc = StatisticsAccumulator::new(&list_data_type());
            acc.update(&array).unwrap();
            let stats = acc.finish();
            assert_eq!(format!("{}", stats.min.unwrap()), "1");
            assert_eq!(format!("{}", stats.max.unwrap()), "5");
            assert_eq!(stats.null_count, 0);
            assert_eq!(stats.item_nulls, Some(2));
        }

        #[test]
        fn test_list_with_null_lists() {
            // [[1, 2], null, [3]]
            let array = build_list_array(&[Some(&[Some(1), Some(2)]), None, Some(&[Some(3)])]);
            let mut acc = StatisticsAccumulator::new(&list_data_type());
            acc.update(&array).unwrap();
            let stats = acc.finish();
            assert_eq!(format!("{}", stats.min.unwrap()), "1");
            assert_eq!(format!("{}", stats.max.unwrap()), "3");
            assert_eq!(stats.null_count, 1);
            assert_eq!(stats.item_nulls, Some(0));
        }

        #[test]
        fn test_list_with_null_lists_and_null_items() {
            // [[1, null], null, [null, 3]]
            let array = build_list_array(&[Some(&[Some(1), None]), None, Some(&[None, Some(3)])]);
            let mut acc = StatisticsAccumulator::new(&list_data_type());
            acc.update(&array).unwrap();
            let stats = acc.finish();
            assert_eq!(format!("{}", stats.min.unwrap()), "1");
            assert_eq!(format!("{}", stats.max.unwrap()), "3");
            assert_eq!(stats.null_count, 1);
            assert_eq!(stats.item_nulls, Some(2));
        }

        #[test]
        fn test_list_all_null_lists() {
            let array = build_list_array(&[None, None]);
            let mut acc = StatisticsAccumulator::new(&list_data_type());
            acc.update(&array).unwrap();
            let stats = acc.finish();
            assert!(stats.min.is_none());
            assert!(stats.max.is_none());
            assert_eq!(stats.null_count, 2);
            assert_eq!(stats.item_nulls, Some(0));
        }

        #[test]
        fn test_list_empty_lists() {
            // [[], [1], []]
            let array = build_list_array(&[Some(&[]), Some(&[Some(1)]), Some(&[])]);
            let mut acc = StatisticsAccumulator::new(&list_data_type());
            acc.update(&array).unwrap();
            let stats = acc.finish();
            assert_eq!(format!("{}", stats.min.unwrap()), "1");
            assert_eq!(format!("{}", stats.max.unwrap()), "1");
            assert_eq!(stats.null_count, 0);
            assert_eq!(stats.item_nulls, Some(0));
        }

        #[test]
        fn test_list_all_items_null() {
            // [[null, null]]
            let array = build_list_array(&[Some(&[None, None])]);
            let mut acc = StatisticsAccumulator::new(&list_data_type());
            acc.update(&array).unwrap();
            let stats = acc.finish();
            assert!(stats.min.is_none());
            assert!(stats.max.is_none());
            assert_eq!(stats.null_count, 0);
            assert_eq!(stats.item_nulls, Some(2));
        }

        #[test]
        fn test_list_multiple_updates() {
            let a1 = build_list_array(&[Some(&[Some(5), Some(3)])]);
            let a2 = build_list_array(&[Some(&[Some(1), None]), None, Some(&[Some(7)])]);
            let mut acc = StatisticsAccumulator::new(&list_data_type());
            acc.update(&a1).unwrap();
            acc.update(&a2).unwrap();
            let stats = acc.finish();
            assert_eq!(format!("{}", stats.min.unwrap()), "1");
            assert_eq!(format!("{}", stats.max.unwrap()), "7");
            assert_eq!(stats.null_count, 1);
            assert_eq!(stats.item_nulls, Some(1));
        }

        #[test]
        fn test_list_merge() {
            let a1 = build_list_array(&[Some(&[Some(1), Some(5)])]);
            let a2 = build_list_array(&[Some(&[Some(3), None]), None, Some(&[Some(10)])]);

            let mut acc1 = StatisticsAccumulator::new(&list_data_type());
            acc1.update(&a1).unwrap();
            let mut acc2 = StatisticsAccumulator::new(&list_data_type());
            acc2.update(&a2).unwrap();

            acc1.merge(&acc2).unwrap();
            let stats = acc1.finish();
            assert_eq!(format!("{}", stats.min.unwrap()), "1");
            assert_eq!(format!("{}", stats.max.unwrap()), "10");
            assert_eq!(stats.null_count, 1);
            assert_eq!(stats.item_nulls, Some(1));
        }

        #[test]
        fn test_list_reset() {
            let array = build_list_array(&[Some(&[Some(1), None])]);
            let mut acc = StatisticsAccumulator::new(&list_data_type());
            acc.update(&array).unwrap();
            acc.reset();
            let stats = acc.finish();
            assert!(stats.min.is_none());
            assert!(stats.max.is_none());
            assert_eq!(stats.null_count, 0);
            assert_eq!(stats.item_nulls, Some(0));
        }

        #[test]
        fn test_large_list() {
            let array =
                build_large_list_array(&[Some(&[Some(10), None, Some(1)]), None, Some(&[Some(5)])]);
            let mut acc = StatisticsAccumulator::new(&large_list_data_type());
            acc.update(&array).unwrap();
            let stats = acc.finish();
            assert_eq!(format!("{}", stats.min.unwrap()), "1");
            assert_eq!(format!("{}", stats.max.unwrap()), "10");
            assert_eq!(stats.null_count, 1);
            assert_eq!(stats.item_nulls, Some(1));
        }

        /// Build a List<List<Int32>> array from nested slices.
        ///
        /// Each outer Option represents an outer list entry (None = null outer list).
        /// Each inner Option<&[Option<i32>]> represents an inner list entry
        /// (None = null inner list).
        #[allow(clippy::type_complexity)]
        fn build_nested_list_array(rows: &[Option<&[Option<&[Option<i32>]>]>]) -> ArrayRef {
            let inner_builder = ListBuilder::new(Int32Builder::new());
            let mut builder = ListBuilder::new(inner_builder);
            for row in rows {
                match row {
                    Some(inner_lists) => {
                        let inner_builder = builder.values();
                        for inner_list in *inner_lists {
                            match inner_list {
                                Some(items) => {
                                    for item in *items {
                                        match item {
                                            Some(v) => {
                                                inner_builder.values().append_value(*v);
                                            }
                                            None => {
                                                inner_builder.values().append_null();
                                            }
                                        }
                                    }
                                    inner_builder.append(true);
                                }
                                None => {
                                    inner_builder.append(false);
                                }
                            }
                        }
                        builder.append(true);
                    }
                    None => builder.append(false),
                }
            }
            Arc::new(builder.finish())
        }

        fn nested_list_data_type() -> DataType {
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            )))
        }

        #[test]
        fn test_nested_list() {
            // [[[1, 2], [3]], null, [[null, 5], null, [6]]]
            let array = build_nested_list_array(&[
                Some(&[Some(&[Some(1), Some(2)][..]), Some(&[Some(3)])]),
                None,
                Some(&[Some(&[None, Some(5)]), None, Some(&[Some(6)])]),
            ]);

            let mut acc = StatisticsAccumulator::new(&nested_list_data_type());
            acc.update(&array).unwrap();
            let stats = acc.finish();

            // min/max should be computed across all leaf int32 values
            assert_eq!(format!("{}", stats.min.unwrap()), "1");
            assert_eq!(format!("{}", stats.max.unwrap()), "6");
            // null_count: only the one null outer list
            assert_eq!(stats.null_count, 1);
            // item_nulls: 1 null int32 + 1 null inner list = 2
            assert_eq!(stats.item_nulls, Some(2));
        }
    }

    mod proptests {
        use super::*;
        use arrow_select::take::take;
        use proptest::prelude::*;

        /// Shuffle an array by applying a random permutation via the `take` kernel.
        fn shuffle(array: &ArrayRef, permutation: &[usize]) -> ArrayRef {
            let indices =
                UInt32Array::from(permutation.iter().map(|&i| i as u32).collect::<Vec<_>>());
            take(array.as_ref(), &indices, None).unwrap()
        }

        /// Compute stats for an array, returning (min, max) as Option<ArrowScalar>.
        fn compute_stats(array: &ArrayRef) -> (Option<ArrowScalar>, Option<ArrowScalar>) {
            let mut acc = StatisticsAccumulator::new(array.data_type());
            acc.update(array).unwrap();
            let stats = acc.finish();
            (stats.min, stats.max)
        }

        macro_rules! prop_test_full {
            ($name:ident, $array_ty:ty, $elem_strategy:expr) => {
                proptest! {
                    #[test]
                    fn $name(
                        values in proptest::collection::vec($elem_strategy, 1..100usize),
                    ) {
                        let len = values.len();
                        let array: ArrayRef = Arc::new(<$array_ty>::from(values));
                        let (orig_min, orig_max) = compute_stats(&array);

                        // min <= max when both exist
                        if let (Some(mn), Some(mx)) = (&orig_min, &orig_max) {
                            prop_assert!(mn <= mx, "min {:?} > max {:?}", mn, mx);
                        }

                        // Reverse the array as a simple permutation
                        let rev_indices: Vec<usize> = (0..len).rev().collect();
                        let reversed = shuffle(&array, &rev_indices);
                        let (rev_min, rev_max) = compute_stats(&reversed);
                        prop_assert_eq!(&orig_min, &rev_min, "min changed after reverse");
                        prop_assert_eq!(&orig_max, &rev_max, "max changed after reverse");
                    }
                }
            };
        }

        macro_rules! prop_test_nullable_full {
            ($name:ident, $array_ty:ty, $elem_strategy:expr) => {
                proptest! {
                    #[test]
                    fn $name(
                        values in proptest::collection::vec(
                            proptest::option::of($elem_strategy), 1..100usize
                        ),
                    ) {
                        let len = values.len();
                        let array: ArrayRef = Arc::new(<$array_ty>::from(values));
                        let (orig_min, orig_max) = compute_stats(&array);

                        if let (Some(mn), Some(mx)) = (&orig_min, &orig_max) {
                            prop_assert!(mn <= mx, "min {:?} > max {:?}", mn, mx);
                        }

                        let rev_indices: Vec<usize> = (0..len).rev().collect();
                        let reversed = shuffle(&array, &rev_indices);
                        let (rev_min, rev_max) = compute_stats(&reversed);
                        prop_assert_eq!(&orig_min, &rev_min, "min changed after reverse");
                        prop_assert_eq!(&orig_max, &rev_max, "max changed after reverse");

                        // Also verify null_count and nan_count are invariant
                        let mut acc_orig = StatisticsAccumulator::new(array.data_type());
                        acc_orig.update(&array).unwrap();
                        let mut acc_rev = StatisticsAccumulator::new(array.data_type());
                        acc_rev.update(&reversed).unwrap();
                        prop_assert_eq!(
                            acc_orig.statistics().null_count,
                            acc_rev.statistics().null_count,
                            "null_count changed after shuffle"
                        );
                        prop_assert_eq!(
                            acc_orig.statistics().nan_count,
                            acc_rev.statistics().nan_count,
                            "nan_count changed after shuffle"
                        );
                    }
                }
            };
        }

        // --- Integer types ---
        prop_test_full!(prop_i32, Int32Array, any::<i32>());
        prop_test_full!(prop_i64, Int64Array, any::<i64>());
        prop_test_full!(prop_u32, UInt32Array, any::<u32>());
        prop_test_full!(prop_u64, UInt64Array, any::<u64>());
        prop_test_full!(prop_i8, Int8Array, any::<i8>());
        prop_test_full!(prop_i16, Int16Array, any::<i16>());
        prop_test_full!(prop_u8, UInt8Array, any::<u8>());
        prop_test_full!(prop_u16, UInt16Array, any::<u16>());

        // --- Nullable integer types ---
        prop_test_nullable_full!(prop_i32_nullable, Int32Array, any::<i32>());
        prop_test_nullable_full!(prop_i64_nullable, Int64Array, any::<i64>());
        prop_test_nullable_full!(prop_u32_nullable, UInt32Array, any::<u32>());

        // --- Float types (with NaN) ---
        prop_test_full!(prop_f32, Float32Array, any::<f32>());
        prop_test_full!(prop_f64, Float64Array, any::<f64>());
        prop_test_nullable_full!(prop_f64_nullable, Float64Array, any::<f64>());

        // --- String type ---
        prop_test_full!(prop_string, StringArray, "[a-z]{0,20}");
        prop_test_nullable_full!(prop_string_nullable, StringArray, "[a-z]{0,20}");

        // --- Boolean type ---
        prop_test_full!(prop_bool, BooleanArray, any::<bool>());
        prop_test_nullable_full!(prop_bool_nullable, BooleanArray, any::<bool>());

        // --- Random permutation shuffle test (uses prop_shuffle) ---
        proptest! {
            #[test]
            fn prop_random_permutation_i32(
                values in proptest::collection::vec(
                    proptest::option::of(any::<i32>()), 1..100usize
                ),
            ) {
                let len = values.len();
                let array: ArrayRef = Arc::new(Int32Array::from(values));
                let (orig_min, orig_max) = compute_stats(&array);

                if let (Some(mn), Some(mx)) = (&orig_min, &orig_max) {
                    prop_assert!(mn <= mx);
                }

                // Create and shuffle a permutation
                let mut perm: Vec<usize> = (0..len).collect();
                // Deterministic "shuffle" using a reversal + rotation
                perm.reverse();
                if len > 1 {
                    perm.rotate_left(len / 2);
                }

                let shuffled = shuffle(&array, &perm);
                let (shuf_min, shuf_max) = compute_stats(&shuffled);
                prop_assert_eq!(&orig_min, &shuf_min);
                prop_assert_eq!(&orig_max, &shuf_max);
            }
        }

        proptest! {
            /// Verify that splitting an array into two chunks and merging
            /// the accumulators gives the same result as processing the
            /// whole array at once.
            #[test]
            fn prop_merge_consistent_i32(
                values in proptest::collection::vec(
                    proptest::option::of(any::<i32>()), 2..100usize
                ),
            ) {
                let array: ArrayRef = Arc::new(Int32Array::from(values.clone()));
                let split = values.len() / 2;

                let mut full_acc = StatisticsAccumulator::new(&DataType::Int32);
                full_acc.update(&array).unwrap();

                let left: ArrayRef = Arc::new(Int32Array::from(values[..split].to_vec()));
                let right: ArrayRef = Arc::new(Int32Array::from(values[split..].to_vec()));
                let mut left_acc = StatisticsAccumulator::new(&DataType::Int32);
                left_acc.update(&left).unwrap();
                let mut right_acc = StatisticsAccumulator::new(&DataType::Int32);
                right_acc.update(&right).unwrap();
                left_acc.merge(&right_acc).unwrap();

                let full_stats = full_acc.finish();
                let merged_stats = left_acc.finish();

                prop_assert_eq!(&full_stats.min, &merged_stats.min);
                prop_assert_eq!(&full_stats.max, &merged_stats.max);
                prop_assert_eq!(full_stats.null_count, merged_stats.null_count);
            }
        }
    }

    #[test]
    fn test_unsupported_type_tracks_null_count_and_memory() {
        use arrow_array::builder::{Int32Builder, StructBuilder};
        use arrow_schema::Field;

        let fields = vec![Field::new("a", DataType::Int32, true)];
        let mut builder = StructBuilder::new(fields, vec![Box::new(Int32Builder::new()) as _]);
        for _ in 0..3 {
            builder
                .field_builder::<Int32Builder>(0)
                .unwrap()
                .append_null();
            builder.append_null();
        }
        let struct_array: ArrayRef = Arc::new(builder.finish());

        let dt = struct_array.data_type().clone();
        let mut acc = StatisticsAccumulator::new(&dt);
        acc.update(&struct_array).unwrap();

        let stats = acc.finish();
        assert!(stats.min.is_none());
        assert!(stats.max.is_none());
        assert_eq!(stats.null_count, 3);
        assert_eq!(stats.nan_count, None);
        assert!(stats.buffer_memory > 0);
    }

    fn oracle_extrema_primitive<T: arrow_array::types::ArrowPrimitiveType>(
        array: &ArrayRef,
    ) -> (Option<usize>, Option<usize>) {
        let typed = array.as_primitive::<T>();
        let mut min_idx: Option<usize> = None;
        let mut max_idx: Option<usize> = None;
        let mut min_val = None;
        let mut max_val = None;
        for i in 0..typed.len() {
            if typed.is_null(i) {
                continue;
            }
            let v = typed.value(i);
            if min_val.is_none() || v < min_val.unwrap() {
                min_val = Some(v);
                min_idx = Some(i);
            }
            if max_val.is_none() || v > max_val.unwrap() {
                max_val = Some(v);
                max_idx = Some(i);
            }
        }
        (min_idx, max_idx)
    }

    macro_rules! oracle_extrema_float {
        ($array:expr, $ty:ty) => {{
            let typed = $array.as_primitive::<$ty>();
            let mut min_idx: Option<usize> = None;
            let mut max_idx: Option<usize> = None;
            let mut min_val = None;
            let mut max_val = None;
            for i in 0..typed.len() {
                if typed.is_null(i) {
                    continue;
                }
                let v = typed.value(i);
                if v.is_nan() {
                    continue;
                }
                if min_val.is_none()
                    || v.total_cmp(min_val.as_ref().unwrap()) == std::cmp::Ordering::Less
                {
                    min_val = Some(v);
                    min_idx = Some(i);
                }
                if max_val.is_none()
                    || v.total_cmp(max_val.as_ref().unwrap()) == std::cmp::Ordering::Greater
                {
                    max_val = Some(v);
                    max_idx = Some(i);
                }
            }
            (min_idx, max_idx)
        }};
    }

    #[test]
    fn test_extrema_primitive_valid_slices_oracle_and_edge_cases() {
        use arrow_array::{Decimal128Array, Int64Array};

        let i64_cases: Vec<ArrayRef> = vec![
            // Empty
            Arc::new(Int64Array::from(Vec::<Option<i64>>::new())),
            // Single element
            Arc::new(Int64Array::from(vec![Some(42)])),
            // Single null
            Arc::new(Int64Array::from(vec![None])),
            // All null
            Arc::new(Int64Array::from(vec![None, None, None, None])),
            // No nulls with duplicate min/max (first index must win)
            Arc::new(Int64Array::from(vec![5, -3, 10, -3, 10, 0])),
            // Sparse and leading/trailing nulls with ties across valid runs
            Arc::new(Int64Array::from(vec![
                None,
                None,
                Some(7),
                Some(-9),
                None,
                Some(12),
                Some(-9),
                Some(12),
                None,
                Some(0),
                None,
            ])),
            // High null density
            Arc::new(Int64Array::from(vec![
                None,
                None,
                None,
                Some(i64::MAX),
                None,
                None,
                Some(i64::MIN),
                None,
                None,
                Some(i64::MIN),
                None,
            ])),
        ];

        for array in &i64_cases {
            let expected = oracle_extrema_primitive::<Int64Type>(array);
            assert_eq!(find_min_max_indices(array).unwrap(), expected);
            // Non-zero offset slices covering null boundaries, ties, and all-valid sub-slices.
            for start in 0..array.len() {
                for len in 0..=(array.len() - start) {
                    let sliced = array.slice(start, len);
                    let expected_sliced = oracle_extrema_primitive::<Int64Type>(&sliced);
                    assert_eq!(
                        find_min_max_indices(&sliced).unwrap(),
                        expected_sliced,
                        "mismatch for slice({start}, {len})"
                    );
                }
            }
        }

        // Verify explicit first-occurrence tie index on a sliced array.
        let tied = Arc::new(Int64Array::from(vec![
            Some(-100), // sliced out
            None,
            Some(-5),
            Some(9),
            None,
            Some(-5),
            Some(9),
            Some(100), // sliced out
        ])) as ArrayRef;
        let sliced_tied = tied.slice(1, 6);
        assert_eq!(
            find_min_max_indices(&sliced_tied).unwrap(),
            (Some(1), Some(2))
        );

        // Decimal128 with nulls and non-zero slice offset.
        let dec = Arc::new(
            Decimal128Array::from(vec![
                Some(-999i128),
                None,
                Some(10),
                Some(-5),
                None,
                Some(10),
                Some(-5),
                Some(999),
            ])
            .with_precision_and_scale(10, 2)
            .unwrap(),
        ) as ArrayRef;
        assert_eq!(
            find_min_max_indices(&dec).unwrap(),
            oracle_extrema_primitive::<Decimal128Type>(&dec)
        );
        let dec_slice = dec.slice(1, 6);
        assert_eq!(
            find_min_max_indices(&dec_slice).unwrap(),
            oracle_extrema_primitive::<Decimal128Type>(&dec_slice)
        );
        assert_eq!(
            find_min_max_indices(&dec_slice).unwrap(),
            (Some(2), Some(1))
        );
    }

    #[test]
    fn test_extrema_float_valid_slices_oracle_and_edge_cases() {
        use arrow_array::{Float16Array, Float32Array, Float64Array};
        use half::f16;

        let f32_cases: Vec<ArrayRef> = vec![
            Arc::new(Float32Array::from(Vec::<Option<f32>>::new())),
            Arc::new(Float32Array::from(vec![Some(f32::NAN)])),
            Arc::new(Float32Array::from(vec![
                Some(f32::NAN),
                None,
                Some(-f32::NAN),
            ])),
            Arc::new(Float32Array::from(vec![Some(f32::INFINITY)])),
            Arc::new(Float32Array::from(vec![Some(f32::NEG_INFINITY)])),
            Arc::new(Float32Array::from(vec![
                Some(f32::INFINITY),
                Some(f32::INFINITY),
            ])),
            Arc::new(Float32Array::from(vec![
                Some(0.0f32),
                Some(-0.0f32),
                Some(-0.0f32),
                Some(0.0f32),
            ])),
            Arc::new(Float32Array::from(vec![
                Some(f32::NEG_INFINITY),
                None,
                Some(f32::NAN),
                Some(0.0),
                None,
                Some(-0.0),
                Some(1.5),
                Some(1.5),
                None,
                Some(f32::INFINITY),
            ])),
        ];

        for array in &f32_cases {
            assert_eq!(
                find_min_max_indices(array).unwrap(),
                oracle_extrema_float!(array, Float32Type)
            );
            for start in 0..array.len() {
                for len in 0..=(array.len() - start) {
                    let sliced = array.slice(start, len);
                    assert_eq!(
                        find_min_max_indices(&sliced).unwrap(),
                        oracle_extrema_float!(&sliced, Float32Type),
                        "f32 mismatch for slice({start}, {len})"
                    );
                }
            }
        }

        let f64_cases: Vec<ArrayRef> = vec![
            Arc::new(Float64Array::from(Vec::<Option<f64>>::new())),
            Arc::new(Float64Array::from(vec![None, None, None])),
            Arc::new(Float64Array::from(vec![
                Some(f64::NAN),
                None,
                Some(-f64::NAN),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(f64::NEG_INFINITY),
                Some(0.0),
                None,
                Some(-0.0),
                Some(f64::NAN),
                Some(f64::INFINITY),
                None,
                Some(-0.0),
                Some(0.0),
            ])),
        ];

        for array in &f64_cases {
            assert_eq!(
                find_min_max_indices(array).unwrap(),
                oracle_extrema_float!(array, Float64Type)
            );
            for start in 0..array.len() {
                for len in 0..=(array.len() - start) {
                    let sliced = array.slice(start, len);
                    assert_eq!(
                        find_min_max_indices(&sliced).unwrap(),
                        oracle_extrema_float!(&sliced, Float64Type),
                        "f64 mismatch for slice({start}, {len})"
                    );
                }
            }
        }

        let f16_cases: Vec<ArrayRef> = vec![
            Arc::new(Float16Array::from(Vec::<Option<f16>>::new())),
            Arc::new(Float16Array::from(vec![Some(f16::NAN), None])),
            Arc::new(Float16Array::from(vec![
                Some(f16::NEG_INFINITY),
                None,
                Some(f16::from_f32(0.0)),
                Some(f16::from_f32(-0.0)),
                Some(f16::NAN),
                None,
                Some(f16::INFINITY),
            ])),
        ];

        for array in &f16_cases {
            assert_eq!(
                find_min_max_indices(array).unwrap(),
                oracle_extrema_float!(array, Float16Type)
            );
            for start in 0..array.len() {
                for len in 0..=(array.len() - start) {
                    let sliced = array.slice(start, len);
                    assert_eq!(
                        find_min_max_indices(&sliced).unwrap(),
                        oracle_extrema_float!(&sliced, Float16Type),
                        "f16 mismatch for slice({start}, {len})"
                    );
                }
            }
        }
    }
}
