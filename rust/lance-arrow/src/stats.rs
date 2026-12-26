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
pub use nan::{NanCounts, count_nans, count_nans_signed};

use std::sync::Arc;

use crate::bfloat16::{BFLOAT16_EXT_NAME, is_bfloat16_field};
use crate::scalar::ArrowScalar;
use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, ArrayRef, FixedSizeBinaryArray};
use arrow_buffer::bit_iterator::BitSliceIterator;
use arrow_buffer::{BooleanBuffer, NullBuffer};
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
            DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(_, _) => {
                self.update_list_ranges(array, &[(0, array.len())])
            }
            _ => self.update_leaf_ranges(array, &[(0, array.len())]),
        }
    }

    /// Walk one list layer over `ranges`, mapping non-null list rows into coalesced
    /// child ranges so leaf statistics run in a single pass without per-row array slicing.
    fn update_list_ranges(
        &mut self,
        list_array: &ArrayRef,
        ranges: &[(usize, usize)],
    ) -> Result<()> {
        let (child_values, child_ranges) = collect_list_child_ranges(list_array, ranges);
        let child_slice = child_ranges.as_slice();
        if child_slice.is_empty() {
            return Ok(());
        }
        if let Some(ref mut item_nulls) = self.item_nulls {
            *item_nulls += count_logical_nulls_in_ranges(child_values, child_slice);
        }
        match child_values.data_type() {
            DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(_, _) => {
                self.update_list_ranges(child_values, child_slice)
            }
            _ => self.update_leaf_ranges(child_values, child_slice),
        }
    }

    /// Update leaf NaN counts and min/max across `ranges` of a non-list array.
    fn update_leaf_ranges(&mut self, array: &ArrayRef, ranges: &[(usize, usize)]) -> Result<()> {
        if ranges.is_empty() {
            return Ok(());
        }
        let (batch_min, batch_max) = if self.bfloat16 {
            let (counts, min, max) = scan_bfloat16_stats_in_ranges(array, ranges)?;
            self.add_nan_counts(counts);
            (min, max)
        } else if matches!(
            array.data_type(),
            DataType::Float16 | DataType::Float32 | DataType::Float64
        ) {
            let (counts, min, max) = nan::scan_float_stats_in_ranges(array, ranges);
            self.add_nan_counts(counts);
            (min, max)
        } else {
            find_min_max_in_ranges(array, ranges)?
        };
        self.update_min(batch_min);
        self.update_max(batch_max);
        Ok(())
    }

    fn add_nan_counts(&mut self, counts: NanCounts) {
        if let Some(ref mut nan_count) = self.nan_count {
            *nan_count += counts.total;
        }
        if let Some(ref mut negative) = self.negative_nan_count {
            *negative += counts.negative;
        }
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

#[derive(Debug, PartialEq, Eq)]
enum IndexRanges {
    Empty,
    Single([(usize, usize); 1]),
    Many(Vec<(usize, usize)>),
}

impl IndexRanges {
    #[inline]
    fn as_slice(&self) -> &[(usize, usize)] {
        match self {
            Self::Empty => &[],
            Self::Single(pair) => pair.as_slice(),
            Self::Many(vec) => vec.as_slice(),
        }
    }

    #[inline]
    fn push_coalesced(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        match self {
            Self::Empty => *self = Self::Single([(start, end)]),
            Self::Single([(prev_start, prev_end)]) => {
                if *prev_end == start {
                    *prev_end = end;
                } else {
                    *self = Self::Many(vec![(*prev_start, *prev_end), (start, end)]);
                }
            }
            Self::Many(vec) => {
                if let Some(last) = vec.last_mut()
                    && last.1 == start
                {
                    last.1 = end;
                } else {
                    vec.push((start, end));
                }
            }
        }
    }
}

/// Calls `f(start, end)` for every maximal contiguous valid subrange within `ranges`.
#[inline]
pub(super) fn for_each_valid_subrange(
    nulls: Option<&NullBuffer>,
    null_count: usize,
    array_len: usize,
    ranges: &[(usize, usize)],
    mut f: impl FnMut(usize, usize),
) {
    if ranges.is_empty() || null_count == array_len {
        return;
    }
    if null_count == 0 {
        for &(start, end) in ranges {
            if start < end {
                f(start, end);
            }
        }
        return;
    }
    let Some(nulls) = nulls else {
        return;
    };
    let inner = nulls.inner();
    let raw = inner.values();
    let base_offset = inner.offset();
    for &(start, end) in ranges {
        if start < end {
            for (vs, ve) in BitSliceIterator::new(raw, base_offset + start, end - start) {
                f(start + vs, start + ve);
            }
        }
    }
}

fn collect_list_child_ranges<'a>(
    list_array: &'a ArrayRef,
    ranges: &[(usize, usize)],
) -> (&'a ArrayRef, IndexRanges) {
    let mut child_ranges = IndexRanges::Empty;
    match list_array.data_type() {
        DataType::List(_) => {
            let list = list_array.as_list::<i32>();
            let offsets = list.value_offsets();
            for_each_valid_subrange(
                list.nulls(),
                list.null_count(),
                list.len(),
                ranges,
                |vs, ve| {
                    child_ranges.push_coalesced(offsets[vs] as usize, offsets[ve] as usize);
                },
            );
            (list.values(), child_ranges)
        }
        DataType::LargeList(_) => {
            let list = list_array.as_list::<i64>();
            let offsets = list.value_offsets();
            for_each_valid_subrange(
                list.nulls(),
                list.null_count(),
                list.len(),
                ranges,
                |vs, ve| {
                    child_ranges.push_coalesced(offsets[vs] as usize, offsets[ve] as usize);
                },
            );
            (list.values(), child_ranges)
        }
        DataType::FixedSizeList(_, _) => {
            let list = list_array.as_fixed_size_list();
            let value_len = usize::try_from(list.value_length()).unwrap_or(0);
            if value_len > 0 {
                for_each_valid_subrange(
                    list.nulls(),
                    list.null_count(),
                    list.len(),
                    ranges,
                    |vs, ve| {
                        child_ranges.push_coalesced(vs * value_len, ve * value_len);
                    },
                );
            }
            (list.values(), child_ranges)
        }
        _ => (list_array, child_ranges),
    }
}

fn count_logical_nulls_in_ranges(array: &ArrayRef, ranges: &[(usize, usize)]) -> u64 {
    if ranges.is_empty() {
        return 0;
    }
    if ranges.len() == 1 && ranges[0] == (0, array.len()) {
        return array.logical_null_count() as u64;
    }
    match array.data_type() {
        DataType::Null => ranges.iter().map(|&(s, e)| (e - s) as u64).sum(),
        DataType::Dictionary(_, _) | DataType::Union(_, _) | DataType::RunEndEncoded(_, _) => {
            ranges
                .iter()
                .map(|&(s, e)| array.slice(s, e - s).logical_null_count() as u64)
                .sum()
        }
        _ => {
            let null_count = array.null_count();
            if null_count == 0 {
                return 0;
            }
            if null_count == array.len() {
                return ranges.iter().map(|&(s, e)| (e - s) as u64).sum();
            }
            let Some(nulls) = array.nulls() else {
                return 0;
            };
            let inner = nulls.inner();
            ranges
                .iter()
                .map(|&(s, e)| {
                    let len = e - s;
                    (len - inner.slice(s, len).count_set_bits()) as u64
                })
                .sum()
        }
    }
}

fn find_first_bit(buf: &BooleanBuffer, target: bool) -> Option<usize> {
    let chunks = buf.bit_chunks();
    let mut offset = 0usize;
    for word in chunks.iter() {
        let bits = if target { word } else { !word };
        if bits != 0 {
            return Some(offset + bits.trailing_zeros() as usize);
        }
        offset += 64;
    }
    let rem_len = chunks.remainder_len();
    if rem_len > 0 {
        let mask = (1u64 << rem_len) - 1;
        let word = chunks.remainder_bits();
        let bits = (if target { word } else { !word }) & mask;
        if bits != 0 {
            return Some(offset + bits.trailing_zeros() as usize);
        }
    }
    None
}

fn find_extrema_boolean_in_ranges(
    array: &ArrayRef,
    ranges: &[(usize, usize)],
) -> (Option<usize>, Option<usize>) {
    let typed = array.as_boolean();
    let values = typed.values();
    let mut first_false: Option<usize> = None;
    let mut first_true: Option<usize> = None;
    for_each_valid_subrange(
        typed.nulls(),
        typed.null_count(),
        typed.len(),
        ranges,
        |start, end| {
            if first_false.is_some() && first_true.is_some() {
                return;
            }
            let sub = values.slice(start, end - start);
            if first_false.is_none()
                && let Some(rel) = find_first_bit(&sub, false)
            {
                first_false = Some(start + rel);
            }
            if first_true.is_none()
                && let Some(rel) = find_first_bit(&sub, true)
            {
                first_true = Some(start + rel);
            }
        },
    );
    (first_false.or(first_true), first_true.or(first_false))
}

macro_rules! find_extrema_primitive_values {
    ($array:expr, $ranges:expr, $arrow_type:ty) => {{
        let typed = $array.as_primitive::<$arrow_type>();
        let values = typed.values();
        let mut initialized = false;
        let mut min_val =
            <$arrow_type as arrow_array::types::ArrowPrimitiveType>::Native::default();
        let mut max_val = min_val;
        for_each_valid_subrange(
            typed.nulls(),
            typed.null_count(),
            typed.len(),
            $ranges,
            |start, end| {
                let slice = &values[start..end];
                let Some((&first, rest)) = slice.split_first() else {
                    return;
                };
                let mut sub_min = first;
                let mut sub_max = first;
                for &v in rest {
                    if v < sub_min {
                        sub_min = v;
                    }
                    if v > sub_max {
                        sub_max = v;
                    }
                }
                if !initialized {
                    min_val = sub_min;
                    max_val = sub_max;
                    initialized = true;
                } else {
                    if sub_min < min_val {
                        min_val = sub_min;
                    }
                    if sub_max > max_val {
                        max_val = sub_max;
                    }
                }
            },
        );
        initialized.then_some((min_val, max_val))
    }};
}

macro_rules! find_extrema_primitive {
    ($array:expr, $ranges:expr, $arrow_type:ty) => {{
        match find_extrema_primitive_values!($array, $ranges, $arrow_type) {
            None => (None, None),
            Some((min_val, max_val)) => {
                let typed = $array.as_primitive::<$arrow_type>();
                let values = typed.values();
                let mut min_idx: Option<usize> = None;
                let mut max_idx: Option<usize> = None;
                for_each_valid_subrange(
                    typed.nulls(),
                    typed.null_count(),
                    typed.len(),
                    $ranges,
                    |start, end| {
                        if min_idx.is_some() && max_idx.is_some() {
                            return;
                        }
                        let slice = &values[start..end];
                        if min_idx.is_none()
                            && let Some(pos) = slice.iter().position(|&v| v == min_val)
                        {
                            min_idx = Some(start + pos);
                        }
                        if max_idx.is_none()
                            && let Some(pos) = slice.iter().position(|&v| v == max_val)
                        {
                            max_idx = Some(start + pos);
                        }
                    },
                );
                (min_idx, max_idx)
            }
        }
    }};
}

macro_rules! find_extrema_float {
    (
        $array:expr,
        $ranges:expr,
        $arrow_type:ty,
        $signed_ty:ty,
        $shifted_exp_mask:expr,
        $key_fn:path,
        $bits_fn:path
    ) => {{
        let typed = $array.as_primitive::<$arrow_type>();
        let values = typed.values();
        let mut min_key = <$signed_ty>::MAX;
        let mut max_key = <$signed_ty>::MIN;
        for_each_valid_subrange(
            typed.nulls(),
            typed.null_count(),
            typed.len(),
            $ranges,
            |start, end| {
                for &v in &values[start..end] {
                    let bits = v.to_bits();
                    let is_nan = (bits << 1) > $shifted_exp_mask;
                    let key = $key_fn(bits);
                    let k_min = if is_nan { <$signed_ty>::MAX } else { key };
                    let k_max = if is_nan { <$signed_ty>::MIN } else { key };
                    min_key = min_key.min(k_min);
                    max_key = max_key.max(k_max);
                }
            },
        );
        if min_key == <$signed_ty>::MAX {
            (None, None)
        } else {
            let min_bits = $bits_fn(min_key);
            let max_bits = $bits_fn(max_key);
            let mut min_idx: Option<usize> = None;
            let mut max_idx: Option<usize> = None;
            for_each_valid_subrange(
                typed.nulls(),
                typed.null_count(),
                typed.len(),
                $ranges,
                |start, end| {
                    if min_idx.is_some() && max_idx.is_some() {
                        return;
                    }
                    let slice = &values[start..end];
                    if min_idx.is_none()
                        && let Some(pos) = slice.iter().position(|&v| v.to_bits() == min_bits)
                    {
                        min_idx = Some(start + pos);
                    }
                    if max_idx.is_none()
                        && let Some(pos) = slice.iter().position(|&v| v.to_bits() == max_bits)
                    {
                        max_idx = Some(start + pos);
                    }
                },
            );
            (min_idx, max_idx)
        }
    }};
}

macro_rules! find_extrema_bytes {
    (@typed $typed:expr, $ranges:expr) => {{
        let typed = $typed;
        let mut min_idx: Option<usize> = None;
        let mut max_idx: Option<usize> = None;
        let mut min_val = None;
        let mut max_val = None;
        for_each_valid_subrange(
            typed.nulls(),
            typed.null_count(),
            typed.len(),
            $ranges,
            |start, end| {
                for i in start..end {
                    let v = typed.value(i);
                    if min_val.is_none_or(|cur| v < cur) {
                        min_val = Some(v);
                        min_idx = Some(i);
                    }
                    if max_val.is_none_or(|cur| v > cur) {
                        max_val = Some(v);
                        max_idx = Some(i);
                    }
                }
            },
        );
        (min_idx, max_idx)
    }};
    ($array:expr, $ranges:expr, $cast:ident :: < $offset:ty >) => {
        find_extrema_bytes!(@typed $array.$cast::<$offset>(), $ranges)
    };
    ($array:expr, $ranges:expr, $cast:ident) => {
        find_extrema_bytes!(@typed $array.$cast(), $ranges)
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
    (bits << 1) > 0xFF00
}

#[inline]
fn bf16_total_order_key(bits: u16) -> i16 {
    nan::float_total_order_key_u16(bits)
}

#[inline]
fn bfloat16_raw_bytes(typed: &FixedSizeBinaryArray) -> &[u8] {
    debug_assert_eq!(typed.value_length(), 2);
    let start = typed.offset() * 2;
    let end = start + typed.len() * 2;
    &typed.value_data()[start..end]
}

fn bfloat16_scalar_from_bits(bits: u16) -> Result<ArrowScalar> {
    let array: ArrayRef = Arc::new(FixedSizeBinaryArray::try_from_iter(std::iter::once(
        bits.to_le_bytes(),
    ))?);
    ArrowScalar::try_from_array(array)
}

fn scan_bfloat16_stats_in_ranges(
    array: &ArrayRef,
    ranges: &[(usize, usize)],
) -> Result<(NanCounts, Option<ArrowScalar>, Option<ArrowScalar>)> {
    const CHUNK_LEN: usize = 256;
    let typed = array.as_fixed_size_binary();
    let raw = bfloat16_raw_bytes(typed);
    let mut counts = NanCounts::default();
    let mut min_key = i16::MAX;
    let mut max_key = i16::MIN;
    for_each_valid_subrange(
        typed.nulls(),
        typed.null_count(),
        typed.len(),
        ranges,
        |start, end| {
            let pairs = raw[start * 2..end * 2].as_chunks::<2>().0;
            let mut total = 0u64;
            let mut negative = 0u64;
            let mut min_k = min_key;
            let mut max_k = max_key;
            let (chunks, remainder) = pairs.as_chunks::<CHUNK_LEN>();
            for chunk in chunks {
                let mut chunk_total = 0u16;
                let mut chunk_negative = 0u16;
                for &pair in chunk {
                    let bits = u16::from_le_bytes(pair);
                    let is_nan = bf16_is_nan(bits);
                    chunk_total += u16::from(is_nan);
                    chunk_negative += u16::from(is_nan & ((bits & 0x8000) != 0));
                    let key = bf16_total_order_key(bits);
                    let k_min = if is_nan { i16::MAX } else { key };
                    let k_max = if is_nan { i16::MIN } else { key };
                    min_k = min_k.min(k_min);
                    max_k = max_k.max(k_max);
                }
                total += u64::from(chunk_total);
                negative += u64::from(chunk_negative);
            }
            for &pair in remainder {
                let bits = u16::from_le_bytes(pair);
                let is_nan = bf16_is_nan(bits);
                total += u64::from(is_nan);
                negative += u64::from(is_nan & ((bits & 0x8000) != 0));
                let key = bf16_total_order_key(bits);
                let k_min = if is_nan { i16::MAX } else { key };
                let k_max = if is_nan { i16::MIN } else { key };
                min_k = min_k.min(k_min);
                max_k = max_k.max(k_max);
            }
            counts.total += total;
            counts.negative += negative;
            min_key = min_k;
            max_key = max_k;
        },
    );

    let min_scalar = (min_key != i16::MAX)
        .then(|| bfloat16_scalar_from_bits(nan::float_bits_from_key_u16(min_key)))
        .transpose()?;
    let max_scalar = (max_key != i16::MIN)
        .then(|| bfloat16_scalar_from_bits(nan::float_bits_from_key_u16(max_key)))
        .transpose()?;
    Ok((counts, min_scalar, max_scalar))
}

#[cfg(test)]
fn count_bfloat16_nans(array: &ArrayRef) -> NanCounts {
    scan_bfloat16_stats_in_ranges(array, &[(0, array.len())])
        .map(|(counts, _, _)| counts)
        .unwrap_or_default()
}

#[cfg(test)]
fn find_bfloat16_min_max(array: &ArrayRef) -> Result<(Option<ArrowScalar>, Option<ArrowScalar>)> {
    let (_, min_scalar, max_scalar) = scan_bfloat16_stats_in_ranges(array, &[(0, array.len())])?;
    Ok((min_scalar, max_scalar))
}

fn find_min_max_in_ranges(
    array: &ArrayRef,
    ranges: &[(usize, usize)],
) -> Result<(Option<ArrowScalar>, Option<ArrowScalar>)> {
    use DataType::*;

    macro_rules! direct_primitive_scalars {
        ($arrow_type:ty) => {
            return Ok(find_extrema_primitive_values!(array, ranges, $arrow_type)
                .map(|(min, max)| (ArrowScalar::from(min), ArrowScalar::from(max)))
                .unzip())
        };
    }

    match array.data_type() {
        Int8 => direct_primitive_scalars!(Int8Type),
        Int16 => direct_primitive_scalars!(Int16Type),
        Int32 => direct_primitive_scalars!(Int32Type),
        Int64 => direct_primitive_scalars!(Int64Type),
        UInt8 => direct_primitive_scalars!(UInt8Type),
        UInt16 => direct_primitive_scalars!(UInt16Type),
        UInt32 => direct_primitive_scalars!(UInt32Type),
        UInt64 => direct_primitive_scalars!(UInt64Type),
        Boolean => {
            let (min_idx, max_idx) = find_extrema_boolean_in_ranges(array, ranges);
            let typed = array.as_boolean();
            return Ok((
                min_idx.map(|i| ArrowScalar::from(typed.value(i))),
                max_idx.map(|i| ArrowScalar::from(typed.value(i))),
            ));
        }
        _ => {}
    }

    let (min_idx, max_idx) = find_min_max_indices_in_ranges(array, ranges)?;

    let min_scalar = min_idx
        .map(|i| ArrowScalar::try_new(array, i))
        .transpose()?;
    let max_scalar = max_idx
        .map(|i| ArrowScalar::try_new(array, i))
        .transpose()?;

    Ok((min_scalar, max_scalar))
}

#[cfg(test)]
fn find_min_max_indices(array: &ArrayRef) -> Result<(Option<usize>, Option<usize>)> {
    find_min_max_indices_in_ranges(array, &[(0, array.len())])
}

fn find_min_max_indices_in_ranges(
    array: &ArrayRef,
    ranges: &[(usize, usize)],
) -> Result<(Option<usize>, Option<usize>)> {
    use DataType::*;

    let result = match array.data_type() {
        // Integer types
        Int8 => find_extrema_primitive!(array, ranges, Int8Type),
        Int16 => find_extrema_primitive!(array, ranges, Int16Type),
        Int32 => find_extrema_primitive!(array, ranges, Int32Type),
        Int64 => find_extrema_primitive!(array, ranges, Int64Type),
        UInt8 => find_extrema_primitive!(array, ranges, UInt8Type),
        UInt16 => find_extrema_primitive!(array, ranges, UInt16Type),
        UInt32 => find_extrema_primitive!(array, ranges, UInt32Type),
        UInt64 => find_extrema_primitive!(array, ranges, UInt64Type),

        // Float types (skip NaN)
        Float16 => find_extrema_float!(
            array,
            ranges,
            Float16Type,
            i16,
            0xF800,
            nan::float_total_order_key_u16,
            nan::float_bits_from_key_u16
        ),
        Float32 => find_extrema_float!(
            array,
            ranges,
            Float32Type,
            i32,
            0xFF00_0000,
            nan::float_total_order_key_u32,
            nan::float_bits_from_key_u32
        ),
        Float64 => find_extrema_float!(
            array,
            ranges,
            Float64Type,
            i64,
            0xFFE0_0000_0000_0000,
            nan::float_total_order_key_u64,
            nan::float_bits_from_key_u64
        ),

        // Decimal types
        Decimal32(_, _) => find_extrema_primitive!(array, ranges, Decimal32Type),
        Decimal64(_, _) => find_extrema_primitive!(array, ranges, Decimal64Type),
        Decimal128(_, _) => find_extrema_primitive!(array, ranges, Decimal128Type),
        Decimal256(_, _) => find_extrema_primitive!(array, ranges, Decimal256Type),

        // Temporal types
        Date32 => find_extrema_primitive!(array, ranges, Date32Type),
        Date64 => find_extrema_primitive!(array, ranges, Date64Type),
        Time32(arrow_schema::TimeUnit::Second) => {
            find_extrema_primitive!(array, ranges, Time32SecondType)
        }
        Time32(arrow_schema::TimeUnit::Millisecond) => {
            find_extrema_primitive!(array, ranges, Time32MillisecondType)
        }
        Time64(arrow_schema::TimeUnit::Microsecond) => {
            find_extrema_primitive!(array, ranges, Time64MicrosecondType)
        }
        Time64(arrow_schema::TimeUnit::Nanosecond) => {
            find_extrema_primitive!(array, ranges, Time64NanosecondType)
        }
        Timestamp(arrow_schema::TimeUnit::Second, _) => {
            find_extrema_primitive!(array, ranges, TimestampSecondType)
        }
        Timestamp(arrow_schema::TimeUnit::Millisecond, _) => {
            find_extrema_primitive!(array, ranges, TimestampMillisecondType)
        }
        Timestamp(arrow_schema::TimeUnit::Microsecond, _) => {
            find_extrema_primitive!(array, ranges, TimestampMicrosecondType)
        }
        Timestamp(arrow_schema::TimeUnit::Nanosecond, _) => {
            find_extrema_primitive!(array, ranges, TimestampNanosecondType)
        }
        Duration(arrow_schema::TimeUnit::Second) => {
            find_extrema_primitive!(array, ranges, DurationSecondType)
        }
        Duration(arrow_schema::TimeUnit::Millisecond) => {
            find_extrema_primitive!(array, ranges, DurationMillisecondType)
        }
        Duration(arrow_schema::TimeUnit::Microsecond) => {
            find_extrema_primitive!(array, ranges, DurationMicrosecondType)
        }
        Duration(arrow_schema::TimeUnit::Nanosecond) => {
            find_extrema_primitive!(array, ranges, DurationNanosecondType)
        }

        // Boolean
        Boolean => find_extrema_boolean_in_ranges(array, ranges),

        // String types
        Utf8 => find_extrema_bytes!(array, ranges, as_string::<i32>),
        LargeUtf8 => find_extrema_bytes!(array, ranges, as_string::<i64>),

        // Binary types
        Binary => find_extrema_bytes!(array, ranges, as_binary::<i32>),
        LargeBinary => find_extrema_bytes!(array, ranges, as_binary::<i64>),
        // Unsigned lexicographic byte order, matching the FixedSizeBinary arm
        // of `arrow_ord::ord::make_comparator`.
        FixedSizeBinary(_) => find_extrema_bytes!(array, ranges, as_fixed_size_binary),

        // For unsupported types we skip min/max (and nan_count).
        // null_count and buffer_memory are already tracked above.
        _ => return Ok((None, None)),
    };

    Ok(result)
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

    fn oracle_update_item(
        item_array: &ArrayRef,
        bfloat16: bool,
        min: &mut Option<ArrowScalar>,
        max: &mut Option<ArrowScalar>,
        nan_count: &mut Option<u64>,
        negative_nan_count: &mut Option<u64>,
        item_nulls: &mut Option<u64>,
    ) {
        if item_array.is_empty() {
            return;
        }
        if let Some(n) = item_nulls {
            *n += item_array.logical_null_count() as u64;
        }
        match item_array.data_type() {
            DataType::List(_) => {
                let list = item_array.as_list::<i32>();
                for i in 0..list.len() {
                    if !list.is_null(i) {
                        oracle_update_item(
                            &list.value(i),
                            bfloat16,
                            min,
                            max,
                            nan_count,
                            negative_nan_count,
                            item_nulls,
                        );
                    }
                }
            }
            DataType::LargeList(_) => {
                let list = item_array.as_list::<i64>();
                for i in 0..list.len() {
                    if !list.is_null(i) {
                        oracle_update_item(
                            &list.value(i),
                            bfloat16,
                            min,
                            max,
                            nan_count,
                            negative_nan_count,
                            item_nulls,
                        );
                    }
                }
            }
            DataType::FixedSizeList(_, _) => {
                let list = item_array.as_fixed_size_list();
                for i in 0..list.len() {
                    if !list.is_null(i) {
                        oracle_update_item(
                            &list.value(i),
                            bfloat16,
                            min,
                            max,
                            nan_count,
                            negative_nan_count,
                            item_nulls,
                        );
                    }
                }
            }
            _ => {
                let mut record_scalar = |cand: ArrowScalar| {
                    let keep_min = min.as_ref().is_some_and(|cur| {
                        if bfloat16 {
                            bfloat16_scalar_value(cur).total_cmp(&bfloat16_scalar_value(&cand))
                                != std::cmp::Ordering::Greater
                        } else {
                            cur <= &cand
                        }
                    });
                    if !keep_min {
                        *min = Some(cand.clone());
                    }
                    let keep_max = max.as_ref().is_some_and(|cur| {
                        if bfloat16 {
                            bfloat16_scalar_value(cur).total_cmp(&bfloat16_scalar_value(&cand))
                                != std::cmp::Ordering::Less
                        } else {
                            cur >= &cand
                        }
                    });
                    if !keep_max {
                        *max = Some(cand);
                    }
                };

                if bfloat16 {
                    let typed = item_array.as_fixed_size_binary();
                    for i in 0..typed.len() {
                        if typed.is_null(i) {
                            continue;
                        }
                        let v = bfloat16_from_bytes(typed.value(i));
                        if v.is_nan() {
                            if let Some(n) = nan_count {
                                *n += 1;
                            }
                            if v.is_sign_negative()
                                && let Some(neg) = negative_nan_count
                            {
                                *neg += 1;
                            }
                        } else {
                            record_scalar(ArrowScalar::try_new(item_array, i).unwrap());
                        }
                    }
                } else {
                    match item_array.data_type() {
                        DataType::Float16 => {
                            let typed = item_array.as_primitive::<Float16Type>();
                            for i in 0..typed.len() {
                                if typed.is_null(i) {
                                    continue;
                                }
                                let v = typed.value(i);
                                if v.is_nan() {
                                    if let Some(n) = nan_count {
                                        *n += 1;
                                    }
                                    if v.is_sign_negative()
                                        && let Some(neg) = negative_nan_count
                                    {
                                        *neg += 1;
                                    }
                                } else {
                                    record_scalar(ArrowScalar::try_new(item_array, i).unwrap());
                                }
                            }
                        }
                        DataType::Float32 => {
                            let typed = item_array.as_primitive::<Float32Type>();
                            for i in 0..typed.len() {
                                if typed.is_null(i) {
                                    continue;
                                }
                                let v = typed.value(i);
                                if v.is_nan() {
                                    if let Some(n) = nan_count {
                                        *n += 1;
                                    }
                                    if v.is_sign_negative()
                                        && let Some(neg) = negative_nan_count
                                    {
                                        *neg += 1;
                                    }
                                } else {
                                    record_scalar(ArrowScalar::try_new(item_array, i).unwrap());
                                }
                            }
                        }
                        DataType::Float64 => {
                            let typed = item_array.as_primitive::<Float64Type>();
                            for i in 0..typed.len() {
                                if typed.is_null(i) {
                                    continue;
                                }
                                let v = typed.value(i);
                                if v.is_nan() {
                                    if let Some(n) = nan_count {
                                        *n += 1;
                                    }
                                    if v.is_sign_negative()
                                        && let Some(neg) = negative_nan_count
                                    {
                                        *neg += 1;
                                    }
                                } else {
                                    record_scalar(ArrowScalar::try_new(item_array, i).unwrap());
                                }
                            }
                        }
                        DataType::Int8
                        | DataType::Int16
                        | DataType::Int32
                        | DataType::Int64
                        | DataType::UInt8
                        | DataType::UInt16
                        | DataType::UInt32
                        | DataType::UInt64
                        | DataType::Decimal32(_, _)
                        | DataType::Decimal64(_, _)
                        | DataType::Decimal128(_, _)
                        | DataType::Decimal256(_, _)
                        | DataType::Date32
                        | DataType::Date64
                        | DataType::Time32(_)
                        | DataType::Time64(_)
                        | DataType::Timestamp(_, _)
                        | DataType::Duration(_)
                        | DataType::Boolean
                        | DataType::Utf8
                        | DataType::LargeUtf8
                        | DataType::Binary
                        | DataType::LargeBinary
                        | DataType::FixedSizeBinary(_) => {
                            for i in 0..item_array.len() {
                                if !item_array.is_null(i) {
                                    record_scalar(ArrowScalar::try_new(item_array, i).unwrap());
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn oracle_list_stats(array: &ArrayRef, field: Option<&Field>) -> Statistics {
        let bfloat16 = field.is_some_and(field_has_bfloat16_leaf);
        let mut min = None;
        let mut max = None;
        let mut nan_count = if bfloat16 || can_have_nan(array.data_type()) {
            Some(0)
        } else {
            None
        };
        let mut negative_nan_count = nan_count;
        let mut item_nulls = Some(0);
        let null_count = array.logical_null_count() as u64;
        let buffer_memory = if array.is_empty() {
            0
        } else {
            array.get_buffer_memory_size() as u64
        };
        match array.data_type() {
            DataType::List(_) => {
                let list = array.as_list::<i32>();
                for i in 0..list.len() {
                    if !list.is_null(i) {
                        oracle_update_item(
                            &list.value(i),
                            bfloat16,
                            &mut min,
                            &mut max,
                            &mut nan_count,
                            &mut negative_nan_count,
                            &mut item_nulls,
                        );
                    }
                }
            }
            DataType::LargeList(_) => {
                let list = array.as_list::<i64>();
                for i in 0..list.len() {
                    if !list.is_null(i) {
                        oracle_update_item(
                            &list.value(i),
                            bfloat16,
                            &mut min,
                            &mut max,
                            &mut nan_count,
                            &mut negative_nan_count,
                            &mut item_nulls,
                        );
                    }
                }
            }
            DataType::FixedSizeList(_, _) => {
                let list = array.as_fixed_size_list();
                for i in 0..list.len() {
                    if !list.is_null(i) {
                        oracle_update_item(
                            &list.value(i),
                            bfloat16,
                            &mut min,
                            &mut max,
                            &mut nan_count,
                            &mut negative_nan_count,
                            &mut item_nulls,
                        );
                    }
                }
            }
            _ => panic!("oracle_list_stats expects a list array"),
        }
        Statistics {
            min,
            max,
            null_count,
            nan_count,
            negative_nan_count,
            item_nulls,
            buffer_memory,
        }
    }

    fn assert_stats_eq(got: &Statistics, expected: &Statistics, context: &str) {
        assert_eq!(got.min, expected.min, "min mismatch ({context})");
        assert_eq!(got.max, expected.max, "max mismatch ({context})");
        assert_eq!(
            got.null_count, expected.null_count,
            "null_count mismatch ({context})"
        );
        assert_eq!(
            got.item_nulls, expected.item_nulls,
            "item_nulls mismatch ({context})"
        );
        assert_eq!(
            got.nan_count, expected.nan_count,
            "nan_count mismatch ({context})"
        );
        assert_eq!(
            got.negative_nan_count, expected.negative_nan_count,
            "negative_nan_count mismatch ({context})"
        );
        assert_eq!(
            got.buffer_memory, expected.buffer_memory,
            "buffer_memory mismatch ({context})"
        );
    }

    #[test]
    fn test_list_ranges_coalesce_contiguous_runs_and_skip_null_garbage() {
        use arrow_buffer::OffsetBuffer;

        // 1. Nullable ListArray built via ListBuilder has zero-length spans for null rows,
        //    so alternating valid/null rows coalesce into a single contiguous child range.
        let mut builder = builder::ListBuilder::new(builder::Int32Builder::new());
        for row in 0..100 {
            if row % 2 == 0 {
                builder.values().append_value(row);
                builder.values().append_value(row + 1);
                builder.append(true);
            } else {
                builder.append(false);
            }
        }
        let list_no_garbage: ArrayRef = Arc::new(builder.finish());
        let (_, ranges) =
            collect_list_child_ranges(&list_no_garbage, &[(0, list_no_garbage.len())]);
        assert_eq!(ranges, IndexRanges::Single([(0, 100)]));

        // 2. ListArray with non-empty garbage items in a null row must skip the garbage span.
        let item_field = Arc::new(Field::new("item", DataType::Int32, true));
        let values: ArrayRef = Arc::new(Int32Array::from(vec![
            Some(1),
            Some(2),
            Some(i32::MIN), // garbage inside null row 1
            Some(i32::MAX), // garbage inside null row 1
            Some(5),
        ]));
        let offsets = OffsetBuffer::new(vec![0_i32, 2, 4, 5].into());
        let nulls = NullBuffer::from(vec![true, false, true]);
        let list_with_garbage: ArrayRef = Arc::new(ListArray::new(
            item_field.clone(),
            offsets,
            values,
            Some(nulls),
        ));
        let (_, ranges) =
            collect_list_child_ranges(&list_with_garbage, &[(0, list_with_garbage.len())]);
        assert_eq!(ranges, IndexRanges::Many(vec![(0, 2), (4, 5)]));

        // 3. Non-null sliced FixedSizeList coalesces to one exact child range on both
        //    typed `slice()` and raw `ArrayData::slice()` paths.
        let fsl_values: ArrayRef = Arc::new(Int32Array::from((0..24).collect::<Vec<_>>()));
        let fsl = FixedSizeListArray::new(item_field.clone(), 4, fsl_values, None);
        for sliced_fsl in [
            Arc::new(fsl.slice(2, 3)) as ArrayRef,
            make_array(fsl.to_data().slice(2, 3)),
        ] {
            let (child, ranges) = collect_list_child_ranges(&sliced_fsl, &[(0, sliced_fsl.len())]);
            assert_eq!(ranges, IndexRanges::Single([(0, 12)]));
            assert_eq!(
                child.as_primitive::<Int32Type>().values().as_ref(),
                &(8..20).collect::<Vec<_>>()[..]
            );
        }

        // 4. Zero-width FixedSizeList produces Empty child ranges.
        let empty_fsl: ArrayRef = Arc::new(FixedSizeListArray::new(
            item_field,
            0,
            Arc::new(Int32Array::from(Vec::<i32>::new())),
            Some(NullBuffer::from(vec![true, false, true])),
        ));
        let (_, ranges) = collect_list_child_ranges(&empty_fsl, &[(0, empty_fsl.len())]);
        assert_eq!(ranges, IndexRanges::Empty);
    }

    #[test]
    fn test_list_statistics_match_row_oracle_across_slices_and_garbage_nulls() {
        use arrow_buffer::OffsetBuffer;

        // 1. List<Int32> with garbage extreme/null values inside null list rows.
        let int_field = Arc::new(Field::new("item", DataType::Int32, true));
        let int_values: ArrayRef = Arc::new(Int32Array::from(vec![
            Some(10),
            None,
            Some(i32::MIN), // garbage in null row 1
            None,           // garbage null in null row 1
            Some(20),
            Some(-5),
            Some(i32::MAX), // garbage in null row 3
            Some(7),
        ]));
        let list_garbage: ArrayRef = Arc::new(ListArray::new(
            int_field.clone(),
            OffsetBuffer::new(vec![0_i32, 2, 4, 6, 7, 8].into()),
            int_values,
            Some(NullBuffer::from(vec![true, false, true, false, true])),
        ));

        // 2. LargeList<Float32> with garbage +/-inf and +/-NaN in null rows and -0.0/+0.0 in valid rows.
        let f32_field = Arc::new(Field::new("item", DataType::Float32, true));
        let f32_values: ArrayRef = Arc::new(Float32Array::from(vec![
            Some(0.0_f32),
            Some(-f32::NAN),
            Some(f32::NEG_INFINITY), // garbage
            Some(f32::NAN),          // garbage
            Some(-0.0_f32),
            None,
            Some(f32::INFINITY), // garbage
            Some(2.5_f32),
        ]));
        let large_list_garbage: ArrayRef = Arc::new(LargeListArray::new(
            f32_field.clone(),
            OffsetBuffer::new(vec![0_i64, 2, 4, 6, 7, 8].into()),
            f32_values,
            Some(NullBuffer::from(vec![true, false, true, false, true])),
        ));

        // 3. FixedSizeList<Float64, 3> with garbage NaNs/infinities/nulls inside null rows.
        let f64_field = Arc::new(Field::new("item", DataType::Float64, true));
        let f64_values: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(1.0),
            None,
            Some(f64::NAN),
            // row 1 (null): garbage
            Some(f64::NEG_INFINITY),
            Some(-f64::NAN),
            None,
            // row 2 (valid)
            Some(-2.0),
            Some(-f64::NAN),
            Some(4.0),
            // row 3 (null): garbage
            Some(f64::INFINITY),
            Some(f64::NAN),
            None,
            // row 4 (valid)
            Some(0.0),
            Some(-0.0),
            Some(3.0),
        ]));
        let fsl_f64_garbage: ArrayRef = Arc::new(FixedSizeListArray::new(
            f64_field,
            3,
            f64_values,
            Some(NullBuffer::from(vec![true, false, true, false, true])),
        ));

        // 4. Nested List<List<Int32>> with garbage inner lists (including null inner lists) in null outer rows.
        let inner_vals: ArrayRef = Arc::new(Int32Array::from(vec![
            Some(3),
            None,
            Some(i32::MIN), // garbage in null inner list 1
            Some(i32::MAX), // garbage in null outer row 1
            None,           // garbage null in null outer row 1
            Some(8),
            Some(-2),
        ]));
        let inner_list: ArrayRef = Arc::new(ListArray::new(
            int_field.clone(),
            OffsetBuffer::new(vec![0_i32, 2, 3, 5, 6, 7].into()),
            inner_vals,
            Some(NullBuffer::from(vec![true, false, true, false, true])),
        ));
        let nested_list_garbage: ArrayRef = Arc::new(ListArray::new(
            Arc::new(Field::new("item", inner_list.data_type().clone(), true)),
            OffsetBuffer::new(vec![0_i32, 2, 4, 5].into()),
            inner_list,
            Some(NullBuffer::from(vec![true, false, true])),
        ));

        // 5. List<FixedSizeList<Float32, 2>> with nulls at both levels and garbage inside null slots.
        let nested_fsl_vals: ArrayRef = Arc::new(Float32Array::from(vec![
            Some(1.5),
            Some(-f32::NAN),
            Some(f32::NEG_INFINITY), // garbage inside null FSL 1
            Some(f32::NAN),          // garbage inside null FSL 1
            Some(f32::INFINITY),     // garbage inside null outer list 1
            None,                    // garbage inside null outer list 1
            Some(-4.0),
            None,
        ]));
        let nested_fsl: ArrayRef = Arc::new(FixedSizeListArray::new(
            f32_field,
            2,
            nested_fsl_vals,
            Some(NullBuffer::from(vec![true, false, true, true])),
        ));
        let list_of_fsl: ArrayRef = Arc::new(ListArray::new(
            Arc::new(Field::new("item", nested_fsl.data_type().clone(), true)),
            OffsetBuffer::new(vec![0_i32, 2, 3, 4].into()),
            nested_fsl,
            Some(NullBuffer::from(vec![true, false, true])),
        ));

        // 6. FixedSizeList<List<Utf8>, 2> with nulls at both levels.
        let str_vals: ArrayRef = Arc::new(StringArray::from(vec![
            Some("mango"),
            None,
            Some("aaa"), // garbage in null inner list
            Some("zzz"), // garbage in null outer FSL
            Some("cherry"),
            Some("banana"),
        ]));
        let inner_str_list: ArrayRef = Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::Utf8, true)),
            OffsetBuffer::new(vec![0_i32, 2, 3, 4, 4, 5, 6].into()),
            str_vals,
            Some(NullBuffer::from(vec![true, false, true, true, true, true])),
        ));
        let fsl_of_list: ArrayRef = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", inner_str_list.data_type().clone(), true)),
            2,
            inner_str_list,
            Some(NullBuffer::from(vec![true, false, true])),
        ));

        // 7. List<Dictionary<Int32, Utf8>> where a dictionary value itself is null
        //    (so logical_null_count differs from key null_count).
        let dict_keys = Int32Array::from(vec![Some(0), Some(1), None, Some(1), Some(0)]);
        let dict_vals: ArrayRef = Arc::new(StringArray::from(vec![Some("ok"), None]));
        let dict_arr: ArrayRef =
            Arc::new(DictionaryArray::<Int32Type>::try_new(dict_keys, dict_vals).unwrap());
        let list_of_dict: ArrayRef = Arc::new(ListArray::new(
            Arc::new(Field::new("item", dict_arr.data_type().clone(), true)),
            OffsetBuffer::new(vec![0_i32, 2, 3, 5].into()),
            dict_arr,
            Some(NullBuffer::from(vec![true, false, true])),
        ));

        // 8. List<Null> and FixedSizeList<Int32, 0>.
        let list_of_null: ArrayRef = Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::Null, true)),
            OffsetBuffer::new(vec![0_i32, 2, 5, 6].into()),
            Arc::new(NullArray::new(6)),
            Some(NullBuffer::from(vec![true, false, true])),
        ));
        let fsl_zero_len: ArrayRef = Arc::new(FixedSizeListArray::new(
            int_field,
            0,
            Arc::new(Int32Array::from(Vec::<i32>::new())),
            Some(NullBuffer::from(vec![true, false, true])),
        ));

        let cases: &[(&str, ArrayRef)] = &[
            ("list_i32_garbage", list_garbage),
            ("large_list_f32_garbage", large_list_garbage),
            ("fsl_f64_garbage", fsl_f64_garbage),
            ("nested_list_i32_garbage", nested_list_garbage),
            ("list_of_fsl_f32_garbage", list_of_fsl),
            ("fsl_of_list_utf8_garbage", fsl_of_list),
            ("list_of_dict_value_nulls", list_of_dict),
            ("list_of_null", list_of_null),
            ("fsl_zero_len", fsl_zero_len),
        ];

        for (label, array) in cases {
            for offset in 0..=array.len() {
                for len in 0..=(array.len() - offset) {
                    let sliced = array.slice(offset, len);
                    let mut acc = StatisticsAccumulator::new(sliced.data_type());
                    acc.update(&sliced).unwrap();
                    let got = acc.finish();
                    let expected = oracle_list_stats(&sliced, None);
                    assert_stats_eq(&got, &expected, &format!("{label} slice({offset},{len})"));
                }
            }
        }

        // 9. FixedSizeList<bfloat16, 3> with garbage +/-inf and +/-NaN in null rows across all slices.
        let bf16_item = bfloat16_item_field();
        let bf16_field = Field::new("vec", DataType::FixedSizeList(bf16_item.clone(), 3), true);
        let bf16_vals = bfloat16_storage(&[
            Some(bf16::from_f32(1.0)),
            None,
            Some(bf16::from_bits(0x7fc0)), // +qNaN
            // row 1 (null): garbage
            Some(bf16::from_bits(0xff80)), // -inf
            Some(bf16::from_bits(0xffc0)), // -qNaN
            None,
            // row 2 (valid)
            Some(bf16::from_bits(0x8000)), // -0.0
            Some(bf16::from_bits(0x0000)), // +0.0
            Some(bf16::from_bits(0xffc1)), // -qNaN
        ]);
        let fsl_bf16: ArrayRef = Arc::new(FixedSizeListArray::new(
            bf16_item,
            3,
            bf16_vals,
            Some(NullBuffer::from(vec![true, false, true])),
        ));
        for offset in 0..=fsl_bf16.len() {
            for len in 0..=(fsl_bf16.len() - offset) {
                let sliced = fsl_bf16.slice(offset, len);
                let mut acc = StatisticsAccumulator::new_for_field(&bf16_field);
                acc.update_for_field(&sliced, &bf16_field).unwrap();
                let got = acc.finish();
                let expected = oracle_list_stats(&sliced, Some(&bf16_field));
                assert_stats_eq(&got, &expected, &format!("fsl_bf16 slice({offset},{len})"));
            }
        }
    }

    #[test]
    fn test_boolean_word_extrema_matches_oracle_across_offsets_and_nulls() {
        let oracle_bool = |array: &ArrayRef| -> (Option<usize>, Option<usize>) {
            let typed = array.as_boolean();
            let mut min_idx = None;
            let mut max_idx = None;
            let mut min_val: Option<bool> = None;
            let mut max_val: Option<bool> = None;
            for i in 0..typed.len() {
                if typed.is_null(i) {
                    continue;
                }
                let v = typed.value(i);
                if min_val.is_none_or(|cur| !v && cur) {
                    min_val = Some(v);
                    min_idx = Some(i);
                }
                if max_val.is_none_or(|cur| v && !cur) {
                    max_val = Some(v);
                    max_idx = Some(i);
                }
            }
            (min_idx, max_idx)
        };

        let mut all_true_then_false = vec![Some(true); 140];
        all_true_then_false[135] = Some(false);
        let mut all_false_then_true = vec![Some(false); 140];
        all_false_then_true[135] = Some(true);
        let sparse_nulls: Vec<Option<bool>> = (0..145)
            .map(|i| match i {
                63 => Some(false),
                64 => None,
                65 => Some(true),
                128 => Some(false),
                129 => Some(true),
                _ => None,
            })
            .collect();

        let cases: Vec<ArrayRef> = vec![
            Arc::new(BooleanArray::from(Vec::<Option<bool>>::new())),
            Arc::new(BooleanArray::from(vec![None, None, None])),
            Arc::new(BooleanArray::from(vec![Some(true); 130])),
            Arc::new(BooleanArray::from(vec![Some(false); 130])),
            Arc::new(BooleanArray::from(all_true_then_false)),
            Arc::new(BooleanArray::from(all_false_then_true)),
            Arc::new(BooleanArray::from(sparse_nulls)),
        ];

        for array in &cases {
            assert_eq!(find_min_max_indices(array).unwrap(), oracle_bool(array));
            for offset in [0, 1, 7, 63, 64, 65] {
                if offset <= array.len() {
                    for len in [0, 1, 2, 8, 63, 64, 65, array.len() - offset] {
                        if offset + len <= array.len() {
                            let sliced = array.slice(offset, len);
                            assert_eq!(
                                find_min_max_indices(&sliced).unwrap(),
                                oracle_bool(&sliced),
                                "boolean slice({offset}, {len}) mismatch"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_list_bytes_extrema_matches_oracle_with_nulls_and_slices() {
        use arrow_buffer::OffsetBuffer;

        let utf8_vals: ArrayRef = Arc::new(StringArray::from(vec![
            Some("delta"),
            None,
            Some("aaa"), // garbage in null row
            Some("alpha"),
            Some("omega"),
            Some("zzz"), // garbage in null row
        ]));
        let utf8_list: ArrayRef = Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::Utf8, true)),
            OffsetBuffer::new(vec![0_i32, 2, 3, 5, 6].into()),
            utf8_vals,
            Some(NullBuffer::from(vec![true, false, true, false])),
        ));
        for offset in 0..=utf8_list.len() {
            for len in 0..=(utf8_list.len() - offset) {
                let sliced = utf8_list.slice(offset, len);
                let mut acc = StatisticsAccumulator::new(sliced.data_type());
                acc.update(&sliced).unwrap();
                let got = acc.finish();
                let expected = oracle_list_stats(&sliced, None);
                assert_stats_eq(&got, &expected, &format!("utf8_list slice({offset},{len})"));
            }
        }

        let fsb_vals: ArrayRef = Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                [
                    Some([0x10_u8, 0x00, 0x00, 0x01]),
                    None,
                    Some([0x00_u8, 0x00, 0x00, 0x00]), // garbage in null FSL row
                    Some([0xff_u8, 0xff, 0xff, 0xff]), // garbage in null FSL row
                    Some([0x20_u8, 0x01, 0x02, 0x03]),
                    Some([0x05_u8, 0xff, 0xff, 0xff]),
                ]
                .into_iter(),
                4,
            )
            .unwrap(),
        );
        let fsb_fsl: ArrayRef = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::FixedSizeBinary(4), true)),
            2,
            fsb_vals,
            Some(NullBuffer::from(vec![true, false, true])),
        ));
        for offset in 0..=fsb_fsl.len() {
            for len in 0..=(fsb_fsl.len() - offset) {
                let sliced = fsb_fsl.slice(offset, len);
                let mut acc = StatisticsAccumulator::new(sliced.data_type());
                acc.update(&sliced).unwrap();
                let got = acc.finish();
                let expected = oracle_list_stats(&sliced, None);
                assert_stats_eq(&got, &expected, &format!("fsb_fsl slice({offset},{len})"));
            }
        }
    }

    #[test]
    fn test_fused_float_and_primitive_stats_match_oracle_across_chunks() {
        use half::f16;

        let n = 256 * 3 + 37;
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let mut f16_vals = Vec::with_capacity(n);
        let mut f32_vals = Vec::with_capacity(n);
        let mut f64_vals = Vec::with_capacity(n);
        let mut bf16_raw = Vec::with_capacity(n);
        let mut i64_vals = Vec::with_capacity(n);
        let mut valid = Vec::with_capacity(n);

        for i in 0..n {
            let r = next();
            valid.push(i % 19 != 0);
            let f16_v = match i {
                5 => f16::from_bits(0x8000), // -0.0
                7 => f16::from_bits(0x0000), // +0.0
                _ => match r % 11 {
                    0 => f16::from_bits(0x7C01),
                    1 => f16::from_bits(0xFE00),
                    2 => f16::INFINITY,
                    3 => f16::NEG_INFINITY,
                    _ => f16::from_f32(((r % 1000) as f32) - 500.0),
                },
            };
            f16_vals.push(f16_v);

            let f32_v = match i {
                5 => -0.0_f32,
                7 => 0.0_f32,
                _ => match r % 11 {
                    0 => f32::from_bits(0x7F80_0001),
                    1 => f32::from_bits(0xFFC0_0001),
                    2 => f32::INFINITY,
                    3 => f32::NEG_INFINITY,
                    _ => ((r % 10_000) as f32) - 5000.0,
                },
            };
            f32_vals.push(f32_v);

            let f64_v = match i {
                5 => -0.0_f64,
                7 => 0.0_f64,
                _ => match r % 11 {
                    0 => f64::from_bits(0x7FF0_0000_0000_0001),
                    1 => f64::from_bits(0xFFF8_0000_0000_0001),
                    2 => f64::INFINITY,
                    3 => f64::NEG_INFINITY,
                    _ => ((r % 10_000) as f64) - 5000.0,
                },
            };
            f64_vals.push(f64_v);

            let bf16_v = match i {
                5 => bf16::from_bits(0x8000),
                7 => bf16::from_bits(0x0000),
                _ => match r % 11 {
                    0 => bf16::from_bits(0x7F81),
                    1 => bf16::from_bits(0xFFC0),
                    2 => bf16::INFINITY,
                    3 => bf16::NEG_INFINITY,
                    _ => bf16::from_f32(((r % 1000) as f32) - 500.0),
                },
            };
            bf16_raw.push(bf16_v.to_bits().to_le_bytes());
            i64_vals.push(r as i64);
        }

        let nulls = NullBuffer::from(valid);
        let a16: ArrayRef = Arc::new(PrimitiveArray::<Float16Type>::new(
            f16_vals.into(),
            Some(nulls.clone()),
        ));
        let a32: ArrayRef = Arc::new(PrimitiveArray::<Float32Type>::new(
            f32_vals.into(),
            Some(nulls.clone()),
        ));
        let a64: ArrayRef = Arc::new(PrimitiveArray::<Float64Type>::new(
            f64_vals.into(),
            Some(nulls.clone()),
        ));
        let abf16_base = FixedSizeBinaryArray::try_from_iter(bf16_raw.into_iter()).unwrap();
        let abf16: ArrayRef = Arc::new(
            FixedSizeBinaryArray::try_new(2, abf16_base.values().clone(), Some(nulls.clone()))
                .unwrap(),
        );
        let bf16_field =
            Field::new("bf16", DataType::FixedSizeBinary(2), true).with_metadata(HashMap::from([
                (
                    ARROW_EXT_NAME_KEY.to_string(),
                    BFLOAT16_EXT_NAME.to_string(),
                ),
            ]));
        let ai64: ArrayRef = Arc::new(PrimitiveArray::<Int64Type>::new(
            i64_vals.into(),
            Some(nulls),
        ));

        for &(offset, len) in &[(0, n), (1, n - 1), (4, 8), (17, 256 + 13), (256, 257)] {
            for (name, arr, field) in [
                ("f16", &a16, None),
                ("f32", &a32, None),
                ("f64", &a64, None),
                ("bf16", &abf16, Some(&bf16_field)),
                ("i64", &ai64, None),
            ] {
                let sliced = arr.slice(offset, len);
                let mut acc = match field {
                    Some(f) => StatisticsAccumulator::new_for_field(f),
                    None => StatisticsAccumulator::new(sliced.data_type()),
                };
                match field {
                    Some(f) => acc.update_for_field(&sliced, f).unwrap(),
                    None => acc.update(&sliced).unwrap(),
                }
                let got = acc.finish();

                let mut min = None;
                let mut max = None;
                let mut nan_count = if field.is_some() || can_have_nan(sliced.data_type()) {
                    Some(0)
                } else {
                    None
                };
                let mut neg_nan = nan_count;
                let mut item_nulls = None;
                oracle_update_item(
                    &sliced,
                    field.is_some(),
                    &mut min,
                    &mut max,
                    &mut nan_count,
                    &mut neg_nan,
                    &mut item_nulls,
                );
                let expected = Statistics {
                    min,
                    max,
                    null_count: sliced.logical_null_count() as u64,
                    nan_count,
                    negative_nan_count: neg_nan,
                    item_nulls: None,
                    buffer_memory: sliced.get_buffer_memory_size() as u64,
                };
                assert_stats_eq(&got, &expected, &format!("{name} slice({offset},{len})"));
            }
        }

        // Verify exact -0.0 vs +0.0 sign-bit preservation through StatisticsAccumulator.
        let zeros: ArrayRef = Arc::new(Float32Array::from(vec![0.0_f32, -0.0_f32]));
        let mut acc = StatisticsAccumulator::new(&DataType::Float32);
        acc.update(&zeros).unwrap();
        let stats = acc.finish();
        assert_eq!(
            stats
                .min
                .unwrap()
                .as_array()
                .as_primitive::<Float32Type>()
                .value(0)
                .to_bits(),
            (-0.0_f32).to_bits()
        );
        assert_eq!(
            stats
                .max
                .unwrap()
                .as_array()
                .as_primitive::<Float32Type>()
                .value(0)
                .to_bits(),
            0.0_f32.to_bits()
        );
    }
}
