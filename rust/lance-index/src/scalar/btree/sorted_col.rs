// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compact sorted-column binary-search kernels shared by the BTree directory
//! (`BTreeLookup`) and leaf pages (`FlatIndex`). Pages with verified value
//! order stay in that order without copying, even when their IDs are unsorted.
//!
//! Only non-float total-order types are handled here; floats, booleans, decimals,
//! and dictionaries fall through to Arrow/DataFusion so signed-zero / NaN / 3VL
//! semantics remain owned by a single existing implementation.

use std::cmp::Ordering;
use std::marker::PhantomData;
use std::ops::Bound;

use arrow::buffer::NullBuffer;
use arrow_array::{
    Array, ArrayAccessor, ArrowNativeTypeOp, ArrowPrimitiveType, BinaryArray, BinaryViewArray,
    LargeBinaryArray, LargeStringArray, PrimitiveArray, StringArray, StringViewArray,
    cast::AsArray,
    types::{
        Date32Type, Date64Type, DurationMicrosecondType, DurationMillisecondType,
        DurationNanosecondType, DurationSecondType, Int32Type, Int64Type, Time32MillisecondType,
        Time32SecondType, Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
        TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt32Type,
        UInt64Type,
    },
};
use arrow_schema::{DataType, TimeUnit};
use datafusion_common::ScalarValue;

use super::{Matches, comparable_key_types, partition_point};
use crate::scalar::compute_next_prefix;

trait SortedCol {
    type Key<'k>: Copy
    where
        Self: 'k;

    fn len(&self) -> usize;
    fn is_null(&self, idx: usize) -> bool;
    fn cmp_key(&self, idx: usize, key: Self::Key<'_>) -> Ordering;
    fn cmp_elems(&self, a: usize, b: usize) -> Ordering;
    fn key_at(&self, idx: usize) -> Self::Key<'_>;
    fn extract_scalar<'s>(scalar: &'s ScalarValue, col_type: &DataType) -> Option<Self::Key<'s>>;
}

#[derive(Copy, Clone)]
struct OrdSlice<'a, T: Copy + Ord> {
    values: &'a [T],
    nulls: Option<&'a NullBuffer>,
}

impl<'a, T: Copy + Ord + ArrowNativeTypeOp> OrdSlice<'a, T> {
    fn from_primitive<P: ArrowPrimitiveType<Native = T>>(arr: &'a PrimitiveArray<P>) -> Self {
        Self {
            values: arr.values().as_ref(),
            nulls: arr.nulls(),
        }
    }
}

trait FromScalarOrd: Sized {
    fn from_scalar(scalar: &ScalarValue, col_type: &DataType) -> Option<Self>;
}

impl FromScalarOrd for i32 {
    fn from_scalar(s: &ScalarValue, dt: &DataType) -> Option<Self> {
        match (s, dt) {
            (ScalarValue::Int32(Some(v)), DataType::Int32)
            | (ScalarValue::Date32(Some(v)), DataType::Date32)
            | (ScalarValue::Time32Second(Some(v)), DataType::Time32(TimeUnit::Second))
            | (ScalarValue::Time32Millisecond(Some(v)), DataType::Time32(TimeUnit::Millisecond)) => {
                Some(*v)
            }
            _ => None,
        }
    }
}

impl FromScalarOrd for i64 {
    fn from_scalar(s: &ScalarValue, dt: &DataType) -> Option<Self> {
        match (s, dt) {
            (ScalarValue::Int64(Some(v)), DataType::Int64)
            | (ScalarValue::Date64(Some(v)), DataType::Date64)
            | (ScalarValue::Time64Microsecond(Some(v)), DataType::Time64(TimeUnit::Microsecond))
            | (ScalarValue::Time64Nanosecond(Some(v)), DataType::Time64(TimeUnit::Nanosecond))
            | (
                ScalarValue::TimestampSecond(Some(v), _),
                DataType::Timestamp(TimeUnit::Second, _),
            )
            | (
                ScalarValue::TimestampMillisecond(Some(v), _),
                DataType::Timestamp(TimeUnit::Millisecond, _),
            )
            | (
                ScalarValue::TimestampMicrosecond(Some(v), _),
                DataType::Timestamp(TimeUnit::Microsecond, _),
            )
            | (
                ScalarValue::TimestampNanosecond(Some(v), _),
                DataType::Timestamp(TimeUnit::Nanosecond, _),
            )
            | (ScalarValue::DurationSecond(Some(v)), DataType::Duration(TimeUnit::Second))
            | (
                ScalarValue::DurationMillisecond(Some(v)),
                DataType::Duration(TimeUnit::Millisecond),
            )
            | (
                ScalarValue::DurationMicrosecond(Some(v)),
                DataType::Duration(TimeUnit::Microsecond),
            )
            | (
                ScalarValue::DurationNanosecond(Some(v)),
                DataType::Duration(TimeUnit::Nanosecond),
            ) => Some(*v),
            _ => None,
        }
    }
}

impl FromScalarOrd for u32 {
    fn from_scalar(s: &ScalarValue, dt: &DataType) -> Option<Self> {
        match (s, dt) {
            (ScalarValue::UInt32(Some(v)), DataType::UInt32) => Some(*v),
            _ => None,
        }
    }
}

impl FromScalarOrd for u64 {
    fn from_scalar(s: &ScalarValue, dt: &DataType) -> Option<Self> {
        match (s, dt) {
            (ScalarValue::UInt64(Some(v)), DataType::UInt64) => Some(*v),
            _ => None,
        }
    }
}

impl<'a, T: Copy + Ord + FromScalarOrd> SortedCol for OrdSlice<'a, T> {
    type Key<'k>
        = T
    where
        Self: 'k;

    #[inline]
    fn len(&self) -> usize {
        self.values.len()
    }
    #[inline]
    fn is_null(&self, idx: usize) -> bool {
        self.nulls.is_some_and(|n| n.is_null(idx))
    }
    #[inline]
    fn cmp_key(&self, idx: usize, key: T) -> Ordering {
        self.values[idx].cmp(&key)
    }
    #[inline]
    fn cmp_elems(&self, a: usize, b: usize) -> Ordering {
        self.values[a].cmp(&self.values[b])
    }
    #[inline]
    fn key_at(&self, idx: usize) -> T {
        self.values[idx]
    }
    #[inline]
    fn extract_scalar(scalar: &ScalarValue, col_type: &DataType) -> Option<T> {
        T::from_scalar(scalar, col_type)
    }
}

#[derive(Copy, Clone)]
struct StrCol<'a, A>(A, PhantomData<&'a ()>);

impl<'a, A: ArrayAccessor<Item = &'a str> + Copy> SortedCol for StrCol<'a, A> {
    type Key<'k>
        = &'k str
    where
        Self: 'k;

    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }
    #[inline]
    fn is_null(&self, idx: usize) -> bool {
        self.0.is_null(idx)
    }
    #[inline]
    fn cmp_key(&self, idx: usize, key: &str) -> Ordering {
        self.0.value(idx).cmp(key)
    }
    #[inline]
    fn cmp_elems(&self, a: usize, b: usize) -> Ordering {
        self.0.value(a).cmp(self.0.value(b))
    }
    #[inline]
    fn key_at(&self, idx: usize) -> &str {
        self.0.value(idx)
    }
    #[inline]
    fn extract_scalar<'s>(scalar: &'s ScalarValue, col_type: &DataType) -> Option<&'s str> {
        match (scalar, col_type) {
            (ScalarValue::Utf8(Some(s)), DataType::Utf8)
            | (ScalarValue::LargeUtf8(Some(s)), DataType::LargeUtf8)
            | (ScalarValue::Utf8View(Some(s)), DataType::Utf8View) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Copy, Clone)]
struct BinCol<'a, A>(A, PhantomData<&'a ()>);

impl<'a, A: ArrayAccessor<Item = &'a [u8]> + Copy> SortedCol for BinCol<'a, A> {
    type Key<'k>
        = &'k [u8]
    where
        Self: 'k;

    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }
    #[inline]
    fn is_null(&self, idx: usize) -> bool {
        self.0.is_null(idx)
    }
    #[inline]
    fn cmp_key(&self, idx: usize, key: &[u8]) -> Ordering {
        self.0.value(idx).cmp(key)
    }
    #[inline]
    fn cmp_elems(&self, a: usize, b: usize) -> Ordering {
        self.0.value(a).cmp(self.0.value(b))
    }
    #[inline]
    fn key_at(&self, idx: usize) -> &[u8] {
        self.0.value(idx)
    }
    #[inline]
    fn extract_scalar<'s>(scalar: &'s ScalarValue, col_type: &DataType) -> Option<&'s [u8]> {
        match (scalar, col_type) {
            (ScalarValue::Binary(Some(b)), DataType::Binary)
            | (ScalarValue::LargeBinary(Some(b)), DataType::LargeBinary)
            | (ScalarValue::BinaryView(Some(b)), DataType::BinaryView) => Some(b.as_slice()),
            _ => None,
        }
    }
}

macro_rules! dispatch_sorted {
    ($a:expr, |$ca:ident| $body:expr) => {{
        let a: &dyn Array = $a;
        dispatch_sorted!(@inner a, a, $ca, _unused, $body)
    }};
    ($a:expr, $b:expr, |$ca:ident, $cb:ident| $body:expr) => {{
        let a: &dyn Array = $a;
        let b: &dyn Array = $b;
        if !comparable_key_types(a.data_type(), b.data_type()) {
            None
        } else {
            dispatch_sorted!(@inner a, b, $ca, $cb, $body)
        }
    }};
    (@inner $a:ident, $b:ident, $ca:ident, $cb:ident, $body:expr) => {{
        macro_rules! _ord {
            ($ty:ty) => {{
                let $ca = OrdSlice::from_primitive($a.as_primitive::<$ty>());
                let $cb = OrdSlice::from_primitive($b.as_primitive::<$ty>());
                Some($body)
            }};
        }
        macro_rules! _str {
            ($ty:ty) => {{
                let $ca = StrCol($a.as_any().downcast_ref::<$ty>().unwrap(), PhantomData);
                let $cb = StrCol($b.as_any().downcast_ref::<$ty>().unwrap(), PhantomData);
                Some($body)
            }};
        }
        macro_rules! _bin {
            ($ty:ty) => {{
                let $ca = BinCol($a.as_any().downcast_ref::<$ty>().unwrap(), PhantomData);
                let $cb = BinCol($b.as_any().downcast_ref::<$ty>().unwrap(), PhantomData);
                Some($body)
            }};
        }
        match $a.data_type() {
            DataType::Int32 => _ord!(Int32Type),
            DataType::Date32 => _ord!(Date32Type),
            DataType::Time32(TimeUnit::Second) => _ord!(Time32SecondType),
            DataType::Time32(TimeUnit::Millisecond) => _ord!(Time32MillisecondType),
            DataType::Int64 => _ord!(Int64Type),
            DataType::Date64 => _ord!(Date64Type),
            DataType::Time64(TimeUnit::Microsecond) => _ord!(Time64MicrosecondType),
            DataType::Time64(TimeUnit::Nanosecond) => _ord!(Time64NanosecondType),
            DataType::Timestamp(TimeUnit::Second, _) => _ord!(TimestampSecondType),
            DataType::Timestamp(TimeUnit::Millisecond, _) => _ord!(TimestampMillisecondType),
            DataType::Timestamp(TimeUnit::Microsecond, _) => _ord!(TimestampMicrosecondType),
            DataType::Timestamp(TimeUnit::Nanosecond, _) => _ord!(TimestampNanosecondType),
            DataType::Duration(TimeUnit::Second) => _ord!(DurationSecondType),
            DataType::Duration(TimeUnit::Millisecond) => _ord!(DurationMillisecondType),
            DataType::Duration(TimeUnit::Microsecond) => _ord!(DurationMicrosecondType),
            DataType::Duration(TimeUnit::Nanosecond) => _ord!(DurationNanosecondType),
            DataType::UInt32 => _ord!(UInt32Type),
            DataType::UInt64 => _ord!(UInt64Type),
            DataType::Utf8 => _str!(StringArray),
            DataType::LargeUtf8 => _str!(LargeStringArray),
            DataType::Utf8View => _str!(StringViewArray),
            DataType::Binary => _bin!(BinaryArray),
            DataType::LargeBinary => _bin!(LargeBinaryArray),
            DataType::BinaryView => _bin!(BinaryViewArray),
            _ => None,
        }
    }};
}

/// Returns `Some(true)` if `values` is a fast-path type sorted ascending with all
/// `null_count` nulls in `0..null_count`. Unsupported types return `None` (caller
/// skips sorted binary search and uses the standard DataFusion path).
pub(super) fn try_is_sorted_asc_nulls_first(values: &dyn Array, null_count: usize) -> Option<bool> {
    dispatch_sorted!(values, |col| {
        let len = col.len();
        if (0..null_count).any(|i| !col.is_null(i)) {
            false
        } else if null_count + 1 >= len {
            true
        } else {
            (null_count..len - 1).all(|i| col.cmp_elems(i, i + 1) != Ordering::Greater)
        }
    })
}

/// Pre-sort and deduplicate non-null `IsIn` needle indices once per multi-page query.
pub(super) fn prepare_sorted_in_indices(
    needles: &dyn Array,
    column_type: &DataType,
) -> Option<Vec<u32>> {
    if !comparable_key_types(needles.data_type(), column_type) {
        return None;
    }
    dispatch_sorted!(needles, |col| {
        if col.len() > u32::MAX as usize {
            return None;
        }
        let mut indices: Vec<u32> = (0..col.len())
            .filter(|&i| !col.is_null(i))
            .map(|i| i as u32)
            .collect();
        indices.sort_unstable_by(|&a, &b| col.cmp_elems(a as usize, b as usize));
        indices.dedup_by(|a, b| col.cmp_elems(*a as usize, *b as usize) == Ordering::Equal);
        Some(indices)
    })
    .flatten()
}

pub(super) fn search_page_eq(
    values: &dyn Array,
    null_prefix: usize,
    scalar: &ScalarValue,
) -> Option<(usize, usize)> {
    let dt = values.data_type();
    dispatch_sorted!(values, |col| {
        let key = extract_key(&col, scalar, dt)?;
        let len = col.len();
        if null_prefix >= len {
            return Some((len, len));
        }
        let lo = partition_point(null_prefix, len, |i| col.cmp_key(i, key) == Ordering::Less);
        let hi = partition_point(lo, len, |i| col.cmp_key(i, key) == Ordering::Equal);
        Some((lo, hi))
    })
    .flatten()
}

pub(super) fn search_page_range(
    values: &dyn Array,
    null_prefix: usize,
    lower: Bound<&ScalarValue>,
    upper: Bound<&ScalarValue>,
) -> Option<(usize, usize)> {
    let dt = values.data_type();
    dispatch_sorted!(values, |col| {
        let len = col.len();
        if null_prefix >= len {
            return Some((len, len));
        }
        let lo = match lower {
            Bound::Unbounded => null_prefix,
            Bound::Included(s) => {
                let k = extract_key(&col, s, dt)?;
                partition_point(null_prefix, len, |i| col.cmp_key(i, k) == Ordering::Less)
            }
            Bound::Excluded(s) => {
                let k = extract_key(&col, s, dt)?;
                partition_point(null_prefix, len, |i| col.cmp_key(i, k) != Ordering::Greater)
            }
        };
        let hi = match upper {
            Bound::Unbounded => len,
            Bound::Included(s) => {
                let k = extract_key(&col, s, dt)?;
                partition_point(lo, len, |i| col.cmp_key(i, k) != Ordering::Greater)
            }
            Bound::Excluded(s) => {
                let k = extract_key(&col, s, dt)?;
                partition_point(lo, len, |i| col.cmp_key(i, k) == Ordering::Less)
            }
        };
        Some((lo, hi))
    })
    .flatten()
}

pub(super) fn search_page_like_prefix(
    values: &dyn Array,
    null_prefix: usize,
    prefix: &ScalarValue,
) -> Option<(usize, usize)> {
    let s = match prefix {
        ScalarValue::Utf8(Some(s))
        | ScalarValue::LargeUtf8(Some(s))
        | ScalarValue::Utf8View(Some(s)) => s.as_str(),
        _ => return None,
    };
    let (start, end) = match values.data_type() {
        DataType::Utf8 => (
            ScalarValue::Utf8(Some(s.to_owned())),
            compute_next_prefix(s).map(|n| ScalarValue::Utf8(Some(n))),
        ),
        DataType::LargeUtf8 => (
            ScalarValue::LargeUtf8(Some(s.to_owned())),
            compute_next_prefix(s).map(|n| ScalarValue::LargeUtf8(Some(n))),
        ),
        DataType::Utf8View => (
            ScalarValue::Utf8View(Some(s.to_owned())),
            compute_next_prefix(s).map(|n| ScalarValue::Utf8View(Some(n))),
        ),
        _ => return None,
    };
    let upper = match &end {
        Some(next) => Bound::Excluded(next),
        None => Bound::Unbounded,
    };
    search_page_range(values, null_prefix, Bound::Included(&start), upper)
}

pub(super) fn search_page_is_in(
    values: &dyn Array,
    null_prefix: usize,
    needles: &dyn Array,
    sorted_indices: Option<&[u32]>,
) -> Option<Vec<(usize, usize)>> {
    dispatch_sorted!(values, needles, |col, n_col| {
        search_col_is_in(col, null_prefix, n_col, sorted_indices)
    })
}

fn search_col_is_in<C: SortedCol>(
    col: C,
    null_prefix: usize,
    needles: C,
    sorted_indices: Option<&[u32]>,
) -> Vec<(usize, usize)> {
    let len = col.len();
    if null_prefix >= len || needles.len() == 0 {
        return Vec::new();
    }
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let page_min = col.key_at(null_prefix);
    let page_max = col.key_at(len - 1);

    if let Some(sorted) = sorted_indices {
        let n_lo = partition_point(0, sorted.len(), |i| {
            needles.cmp_key(sorted[i] as usize, page_min) == Ordering::Less
        });
        let n_hi = partition_point(n_lo, sorted.len(), |i| {
            needles.cmp_key(sorted[i] as usize, page_max) != Ordering::Greater
        });
        let mut cursor = null_prefix;
        for &idx in &sorted[n_lo..n_hi] {
            let key = needles.key_at(idx as usize);
            let lo = partition_point(cursor, len, |i| col.cmp_key(i, key) == Ordering::Less);
            if lo >= len {
                break;
            }
            let hi = partition_point(lo, len, |i| col.cmp_key(i, key) == Ordering::Equal);
            if lo < hi {
                push_merged_range(&mut ranges, lo, hi);
            }
            cursor = hi;
        }
        return ranges;
    }

    for idx in 0..needles.len() {
        if needles.is_null(idx) {
            continue;
        }
        let key = needles.key_at(idx);
        if col.cmp_key(null_prefix, key) == Ordering::Greater
            || col.cmp_key(len - 1, key) == Ordering::Less
        {
            continue;
        }
        let lo = partition_point(null_prefix, len, |i| col.cmp_key(i, key) == Ordering::Less);
        let hi = partition_point(lo, len, |i| col.cmp_key(i, key) == Ordering::Equal);
        if lo < hi {
            ranges.push((lo, hi));
        }
    }
    if ranges.len() > 1 {
        ranges.sort_unstable();
        let mut merged = Vec::with_capacity(ranges.len());
        for (lo, hi) in ranges {
            push_merged_range(&mut merged, lo, hi);
        }
        ranges = merged;
    }
    ranges
}

#[inline]
fn push_merged_range(ranges: &mut Vec<(usize, usize)>, lo: usize, hi: usize) {
    if let Some(last) = ranges.last_mut()
        && lo <= last.1
    {
        last.1 = last.1.max(hi);
    } else {
        ranges.push((lo, hi));
    }
}

pub(super) fn pages_eq_sorted(
    mins: &dyn Array,
    maxs: &dyn Array,
    page_ids: &[u32],
    search_start: usize,
    scalar: &ScalarValue,
) -> Option<Vec<Matches>> {
    let dt = mins.data_type();
    dispatch_sorted!(mins, maxs, |min_col, max_col| {
        let key = extract_key(&min_col, scalar, dt)?;
        let num_rows = min_col.len();
        if search_start >= num_rows {
            return Some(Vec::new());
        }
        let p = partition_point(0, num_rows, |i| {
            min_col.is_null(i) || min_col.cmp_key(i, key) == Ordering::Less
        });
        let start = if p == 0 {
            search_start
        } else {
            let anchor = p - 1;
            partition_point(0, p, |i| {
                cmp_col_nullable(&min_col, i, anchor) == Ordering::Less
            })
        }
        .max(search_start);
        let end = partition_point(start, num_rows, |i| {
            min_col.is_null(i) || min_col.cmp_key(i, key) != Ordering::Greater
        });

        let mut matches = Vec::with_capacity(end.saturating_sub(start));
        for idx in start..end {
            if max_col.is_null(idx) || max_col.cmp_key(idx, key) == Ordering::Less {
                continue;
            }
            let page_id = page_ids[idx];
            if !min_col.is_null(idx)
                && min_col.cmp_key(idx, key) == Ordering::Equal
                && max_col.cmp_key(idx, key) == Ordering::Equal
            {
                matches.push(Matches::All(page_id));
            } else {
                matches.push(Matches::Some(page_id));
            }
        }
        Some(matches)
    })
    .flatten()
}

pub(super) fn pages_between_sorted(
    mins: &dyn Array,
    maxs: &dyn Array,
    page_ids: &[u32],
    search_start: usize,
    lower: Bound<&ScalarValue>,
    upper: Bound<&ScalarValue>,
) -> Option<Vec<Matches>> {
    let dt = mins.data_type();
    dispatch_sorted!(mins, maxs, |min_col, max_col| {
        let num_rows = min_col.len();
        if search_start >= num_rows {
            return Some(Vec::new());
        }
        let lower_key = match lower {
            Bound::Unbounded => Bound::Unbounded,
            Bound::Included(s) => Bound::Included(extract_key(&min_col, s, dt)?),
            Bound::Excluded(s) => Bound::Excluded(extract_key(&min_col, s, dt)?),
        };
        let upper_key = match upper {
            Bound::Unbounded => Bound::Unbounded,
            Bound::Included(s) => Bound::Included(extract_key(&min_col, s, dt)?),
            Bound::Excluded(s) => Bound::Excluded(extract_key(&min_col, s, dt)?),
        };

        let start = match lower_key {
            Bound::Unbounded => search_start,
            Bound::Included(k) | Bound::Excluded(k) => {
                let p = partition_point(0, num_rows, |i| {
                    min_col.is_null(i) || min_col.cmp_key(i, k) == Ordering::Less
                });
                if p == 0 {
                    search_start
                } else {
                    let anchor = p - 1;
                    partition_point(0, p, |i| {
                        cmp_col_nullable(&min_col, i, anchor) == Ordering::Less
                    })
                }
            }
        }
        .max(search_start);

        let end = match upper_key {
            Bound::Unbounded => num_rows,
            Bound::Included(k) | Bound::Excluded(k) => partition_point(start, num_rows, |i| {
                min_col.is_null(i) || min_col.cmp_key(i, k) != Ordering::Greater
            }),
        };
        if start >= end {
            return Some(Vec::new());
        }

        let mut matches = Vec::with_capacity(end - start);
        for idx in start..end {
            if max_col.is_null(idx) {
                continue;
            }
            let lower_ok = match lower_key {
                Bound::Unbounded => true,
                Bound::Included(k) => max_col.cmp_key(idx, k) != Ordering::Less,
                Bound::Excluded(k) => max_col.cmp_key(idx, k) == Ordering::Greater,
            };
            if !lower_ok {
                continue;
            }
            let page_id = page_ids[idx];
            if min_col.is_null(idx) {
                matches.push(Matches::Some(page_id));
                continue;
            }
            let lower_full = match lower_key {
                Bound::Unbounded => true,
                Bound::Included(k) => min_col.cmp_key(idx, k) != Ordering::Less,
                Bound::Excluded(k) => min_col.cmp_key(idx, k) == Ordering::Greater,
            };
            let upper_full = match upper_key {
                Bound::Unbounded => true,
                Bound::Included(k) => max_col.cmp_key(idx, k) != Ordering::Greater,
                Bound::Excluded(k) => max_col.cmp_key(idx, k) == Ordering::Less,
            };
            if lower_full && upper_full {
                matches.push(Matches::All(page_id));
            } else {
                matches.push(Matches::Some(page_id));
            }
        }
        Some(matches)
    })
    .flatten()
}

#[inline]
fn extract_key<'s, C: SortedCol>(
    _col: &C,
    scalar: &'s ScalarValue,
    dt: &DataType,
) -> Option<C::Key<'s>> {
    C::extract_scalar(scalar, dt)
}

#[inline]
fn cmp_col_nullable<C: SortedCol>(col: &C, a: usize, b: usize) -> Ordering {
    match (col.is_null(a), col.is_null(b)) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => col.cmp_elems(a, b),
    }
}
