// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Composite primary-key encoding for MemWAL dedup.
//!
//! A multi-column primary key is reduced to a single order-preserving byte
//! string ([`encode_pk_tuple`]) so the whole tuple is one comparable key:
//! lexicographic byte order equals tuple order, and distinct tuples never
//! collide. Encoded as a `Binary` value, the tuple is indexed directly by a
//! [`super::BTreeMemIndex`] (its byte backend) — both in memory and, after
//! flush, as the on-disk BTree's `Binary` value column — so a probe builds
//! `ScalarValue::Binary(key)` and every layer agrees.
//!
//! Single-column primary keys do **not** use this — they key the typed
//! `BTreeMemIndex` on the column value directly.

use arrow_array::{
    Array, BinaryArray, BooleanArray, Date32Array, Date64Array, FixedSizeBinaryArray, Int8Array,
    Int16Array, Int32Array, Int64Array, LargeBinaryArray, LargeStringArray, RecordBatch,
    StringArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_buffer::{Buffer, OffsetBuffer};
use arrow_schema::DataType;
use datafusion::common::ScalarValue;
use lance_core::{Error, Result};

/// Phase-separated peak and retained key-memory estimate for inserting one
/// `RecordBatch` into the MemTable primary-key BTree index.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PkBatchKeyMemory {
    /// Heap bytes retained by spilled `InlineBytes::Heap` keys (> 23 B) or
    /// fallback `ScalarValue` keys inside the PK BTree index after insert.
    pub(crate) retained_keys: usize,
    /// Peak transient heap bytes during Phase A (`encode_pk_batch`), covering
    /// the contiguous `values` buffer growth/shrink realloc peak (`old + new`),
    /// `offsets`, `PkColumn` handles, and the constructed `BinaryArray`.
    pub(crate) encode_peak: usize,
    /// Transient heap bytes alive during Phase B (inserting the encoded
    /// `BinaryArray` into the BTree skiplist).
    pub(crate) insert_transient: usize,
}

#[inline]
fn align_64(n: usize) -> usize {
    (n.saturating_add(63)) & !63
}

/// Conservative upper bound on the heap bytes owned by one key column in a
/// single-column PK BTree insert (bytes spilling past `InlineBytes`'s 23-byte
/// inline buffer or fallback `ScalarBackend` values).
fn estimate_single_column_pk_key_bytes(col: &dyn Array) -> usize {
    use arrow_array::cast::AsArray;
    const INLINE_CAP: usize = 23;
    match col.data_type() {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Date32
        | DataType::Date64 => 0,
        DataType::Utf8 => {
            let arr = col.as_string::<i32>();
            (0..arr.len())
                .filter(|&i| arr.is_valid(i))
                .map(|i| {
                    let l = arr.value(i).len();
                    if l > INLINE_CAP { l } else { 0 }
                })
                .sum()
        }
        DataType::LargeUtf8 => {
            let arr = col.as_string::<i64>();
            (0..arr.len())
                .filter(|&i| arr.is_valid(i))
                .map(|i| {
                    let l = arr.value(i).len();
                    if l > INLINE_CAP { l } else { 0 }
                })
                .sum()
        }
        DataType::Binary => {
            let arr = col.as_binary::<i32>();
            (0..arr.len())
                .filter(|&i| arr.is_valid(i))
                .map(|i| {
                    let l = arr.value(i).len();
                    if l > INLINE_CAP { l } else { 0 }
                })
                .sum()
        }
        DataType::LargeBinary => {
            let arr = col.as_binary::<i64>();
            (0..arr.len())
                .filter(|&i| arr.is_valid(i))
                .map(|i| {
                    let l = arr.value(i).len();
                    if l > INLINE_CAP { l } else { 0 }
                })
                .sum()
        }
        DataType::FixedSizeBinary(len) => {
            let l = (*len).max(0) as usize;
            if l > INLINE_CAP {
                col.len().saturating_sub(col.null_count()).saturating_mul(l)
            } else {
                0
            }
        }
        _ => col
            .get_buffer_memory_size()
            .saturating_add(col.len().saturating_mul(64)),
    }
}

/// Worst-case encoded byte length for row `row` of `col` in [`encode_value`].
pub fn encoded_value_upper_bound(col: &dyn Array, row: usize) -> usize {
    use arrow_array::cast::AsArray;
    if col.is_null(row) {
        return 1;
    }
    match col.data_type() {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Date32
        | DataType::Date64 => 9,
        DataType::Boolean => 2,
        DataType::Utf8 => {
            let len = col.as_string::<i32>().value(row).len();
            1usize
                .saturating_add(len.saturating_mul(2))
                .saturating_add(2)
        }
        DataType::LargeUtf8 => {
            let len = col.as_string::<i64>().value(row).len();
            1usize
                .saturating_add(len.saturating_mul(2))
                .saturating_add(2)
        }
        DataType::Binary => {
            let len = col.as_binary::<i32>().value(row).len();
            1usize
                .saturating_add(len.saturating_mul(2))
                .saturating_add(2)
        }
        DataType::LargeBinary => {
            let len = col.as_binary::<i64>().value(row).len();
            1usize
                .saturating_add(len.saturating_mul(2))
                .saturating_add(2)
        }
        DataType::FixedSizeBinary(len) => {
            let l = (*len).max(0) as usize;
            1usize.saturating_add(l.saturating_mul(2)).saturating_add(2)
        }
        _ => 64,
    }
}

/// Estimate Phase A (`encode_pk_batch`) and Phase B (`BTreeMemIndex::insert`)
/// key memory for `batch` against `pk_columns`.
pub fn estimate_pk_batch_key_bytes(
    batch: &RecordBatch,
    pk_columns: &[String],
) -> Result<PkBatchKeyMemory> {
    let rows = batch.num_rows();
    if rows == 0 || pk_columns.is_empty() {
        return Ok(PkBatchKeyMemory::default());
    }
    if pk_columns.len() == 1 {
        let col = batch.column_by_name(&pk_columns[0]).ok_or_else(|| {
            Error::invalid_input(format!(
                "batch is missing primary key column '{}'",
                pk_columns[0]
            ))
        })?;
        return Ok(PkBatchKeyMemory {
            retained_keys: estimate_single_column_pk_key_bytes(col.as_ref()),
            encode_peak: 0,
            insert_transient: 0,
        });
    }

    const INLINE_CAP: usize = 23;
    let cols: Vec<&dyn Array> = pk_columns
        .iter()
        .map(|name| {
            batch
                .column_by_name(name)
                .map(AsRef::as_ref)
                .ok_or_else(|| {
                    Error::invalid_input(format!("batch is missing primary key column '{name}'"))
                })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut total_encoded_bytes = 0usize;
    let mut retained_keys = 0usize;

    for row in 0..rows {
        let mut row_len = 0usize;
        for col in &cols {
            row_len = row_len.saturating_add(encoded_value_upper_bound(*col, row));
        }
        total_encoded_bytes = total_encoded_bytes.saturating_add(row_len);
        if row_len > INLINE_CAP {
            retained_keys = retained_keys.saturating_add(row_len);
        }
    }

    let offsets_bytes = align_64(
        rows.saturating_add(1)
            .saturating_mul(std::mem::size_of::<i32>()),
    )
    .saturating_add(64);
    let values_bytes = align_64(total_encoded_bytes).saturating_add(64);
    let binary_array_bytes = offsets_bytes
        .saturating_add(values_bytes)
        .saturating_add(std::mem::size_of::<BinaryArray>());
    // `encode_pk_batch` grows one contiguous `Vec<u8>` (capacity doubling up to
    // `< 2 * len.max(8)`) and calls `shrink_to_fit()`. A relocating `realloc`
    // can transiently hold both the old and new allocations (`cap + len < 3 * len.max(8)`).
    let values_peak = if total_encoded_bytes == 0 {
        0
    } else {
        total_encoded_bytes.max(8).saturating_mul(3)
    };
    let columns_bytes = pk_columns
        .len()
        .saturating_mul(std::mem::size_of::<PkColumn<'_>>());
    let encode_peak = values_peak
        .saturating_add(offsets_bytes)
        .saturating_add(columns_bytes)
        .saturating_add(std::mem::size_of::<BinaryArray>());

    Ok(PkBatchKeyMemory {
        retained_keys,
        encode_peak,
        insert_transient: binary_array_bytes,
    })
}

/// Sign-flip a signed integer to an order-preserving unsigned key (matches the
/// fixed-int BTree backend). Big-endian bytes of the result sort like the value.
#[inline]
fn encode_signed(v: i64) -> u64 {
    (v as u64) ^ (1u64 << 63)
}

/// Append an order-preserving encoding of one non-null byte string: each `0x00`
/// is escaped to `0x00 0xFF`, then a `0x00 0x00` terminator is appended. The
/// terminator sorts before any escaped content, so a prefix orders before its
/// extensions and no value can forge a column boundary.
#[inline]
fn encode_bytes(out: &mut Vec<u8>, mut bytes: &[u8]) {
    while let Some(pos) = bytes.iter().position(|&b| b == 0x00) {
        out.extend_from_slice(&bytes[..pos]);
        out.extend_from_slice(&[0x00, 0xFF]);
        bytes = &bytes[pos + 1..];
    }
    out.extend_from_slice(bytes);
    out.extend_from_slice(&[0x00, 0x00]);
}

/// Append the order-preserving encoding of a single PK column value. A leading
/// tag (`0x00` null / `0x01` non-null) makes nulls sort first and keeps the
/// per-column encoding self-delimiting (fixed-width for ints, terminated for
/// bytes), so concatenating columns stays injective and order-preserving.
fn encode_value(out: &mut Vec<u8>, value: &ScalarValue) -> Result<()> {
    if value.is_null() {
        out.push(0x00);
        return Ok(());
    }
    out.push(0x01);
    macro_rules! be_signed {
        ($v:expr) => {
            out.extend_from_slice(&encode_signed($v as i64).to_be_bytes())
        };
    }
    match value {
        ScalarValue::Int8(Some(v)) => be_signed!(*v),
        ScalarValue::Int16(Some(v)) => be_signed!(*v),
        ScalarValue::Int32(Some(v)) => be_signed!(*v),
        ScalarValue::Int64(Some(v)) => be_signed!(*v),
        ScalarValue::Date32(Some(v)) => be_signed!(*v),
        ScalarValue::Date64(Some(v)) => be_signed!(*v),
        ScalarValue::UInt8(Some(v)) => out.extend_from_slice(&(*v as u64).to_be_bytes()),
        ScalarValue::UInt16(Some(v)) => out.extend_from_slice(&(*v as u64).to_be_bytes()),
        ScalarValue::UInt32(Some(v)) => out.extend_from_slice(&(*v as u64).to_be_bytes()),
        ScalarValue::UInt64(Some(v)) => out.extend_from_slice(&v.to_be_bytes()),
        ScalarValue::Boolean(Some(b)) => out.push(*b as u8),
        ScalarValue::Utf8(Some(s)) | ScalarValue::LargeUtf8(Some(s)) => {
            encode_bytes(out, s.as_bytes())
        }
        ScalarValue::Binary(Some(b))
        | ScalarValue::LargeBinary(Some(b))
        | ScalarValue::FixedSizeBinary(_, Some(b)) => encode_bytes(out, b),
        other => {
            return Err(Error::invalid_input(format!(
                "Unsupported primary-key column type for composite key: {other:?}"
            )));
        }
    }
    Ok(())
}

/// Exact encoded byte length of one non-null byte slice in [`encode_bytes`].
#[inline]
fn encoded_bytes_len(bytes: &[u8]) -> usize {
    let zero_count = bytes.iter().filter(|&&b| b == 0x00).count();
    1usize
        .saturating_add(bytes.len())
        .saturating_add(zero_count)
        .saturating_add(2)
}

/// Exact encoded byte length of a single [`ScalarValue`] in [`encode_value`].
fn encoded_value_len(value: &ScalarValue) -> usize {
    if value.is_null() {
        return 1;
    }
    match value {
        ScalarValue::Int8(Some(_))
        | ScalarValue::Int16(Some(_))
        | ScalarValue::Int32(Some(_))
        | ScalarValue::Int64(Some(_))
        | ScalarValue::Date32(Some(_))
        | ScalarValue::Date64(Some(_))
        | ScalarValue::UInt8(Some(_))
        | ScalarValue::UInt16(Some(_))
        | ScalarValue::UInt32(Some(_))
        | ScalarValue::UInt64(Some(_)) => 9,
        ScalarValue::Boolean(Some(_)) => 2,
        ScalarValue::Utf8(Some(s)) | ScalarValue::LargeUtf8(Some(s)) => {
            encoded_bytes_len(s.as_bytes())
        }
        ScalarValue::Binary(Some(b))
        | ScalarValue::LargeBinary(Some(b))
        | ScalarValue::FixedSizeBinary(_, Some(b)) => encoded_bytes_len(b),
        _ => 0,
    }
}

/// Encode a PK tuple (values in PK column order) to one order-preserving key.
pub fn encode_pk_tuple(values: &[ScalarValue]) -> Result<Vec<u8>> {
    let exact_len = values.iter().fold(0usize, |acc, value| {
        acc.saturating_add(encoded_value_len(value))
    });
    let mut out = Vec::with_capacity(exact_len);
    for value in values {
        encode_value(&mut out, value)?;
    }
    debug_assert_eq!(out.len(), exact_len);
    Ok(out)
}

/// Pre-downcast PK column handle hoisted outside the per-row loop.
enum PkColumn<'a> {
    Int8(&'a Int8Array),
    Int16(&'a Int16Array),
    Int32(&'a Int32Array),
    Int64(&'a Int64Array),
    UInt8(&'a UInt8Array),
    UInt16(&'a UInt16Array),
    UInt32(&'a UInt32Array),
    UInt64(&'a UInt64Array),
    Date32(&'a Date32Array),
    Date64(&'a Date64Array),
    Boolean(&'a BooleanArray),
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Binary(&'a BinaryArray),
    LargeBinary(&'a LargeBinaryArray),
    FixedSizeBinary(&'a FixedSizeBinaryArray),
    Fallback(&'a dyn Array),
}

impl<'a> PkColumn<'a> {
    fn from_array(col: &'a dyn Array) -> Self {
        match col.data_type() {
            DataType::Int8 => col.as_any().downcast_ref::<Int8Array>().map(Self::Int8),
            DataType::Int16 => col.as_any().downcast_ref::<Int16Array>().map(Self::Int16),
            DataType::Int32 => col.as_any().downcast_ref::<Int32Array>().map(Self::Int32),
            DataType::Int64 => col.as_any().downcast_ref::<Int64Array>().map(Self::Int64),
            DataType::UInt8 => col.as_any().downcast_ref::<UInt8Array>().map(Self::UInt8),
            DataType::UInt16 => col.as_any().downcast_ref::<UInt16Array>().map(Self::UInt16),
            DataType::UInt32 => col.as_any().downcast_ref::<UInt32Array>().map(Self::UInt32),
            DataType::UInt64 => col.as_any().downcast_ref::<UInt64Array>().map(Self::UInt64),
            DataType::Date32 => col.as_any().downcast_ref::<Date32Array>().map(Self::Date32),
            DataType::Date64 => col.as_any().downcast_ref::<Date64Array>().map(Self::Date64),
            DataType::Boolean => col
                .as_any()
                .downcast_ref::<BooleanArray>()
                .map(Self::Boolean),
            DataType::Utf8 => col.as_any().downcast_ref::<StringArray>().map(Self::Utf8),
            DataType::LargeUtf8 => col
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .map(Self::LargeUtf8),
            DataType::Binary => col.as_any().downcast_ref::<BinaryArray>().map(Self::Binary),
            DataType::LargeBinary => col
                .as_any()
                .downcast_ref::<LargeBinaryArray>()
                .map(Self::LargeBinary),
            DataType::FixedSizeBinary(_) => col
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .map(Self::FixedSizeBinary),
            _ => None,
        }
        .unwrap_or(Self::Fallback(col))
    }

    #[inline]
    fn encode_row(&self, out: &mut Vec<u8>, row: usize) -> Result<()> {
        macro_rules! encode_signed_col {
            ($arr:expr) => {{
                if $arr.is_null(row) {
                    out.push(0x00);
                } else {
                    out.push(0x01);
                    out.extend_from_slice(&encode_signed($arr.value(row) as i64).to_be_bytes());
                }
            }};
        }
        macro_rules! encode_unsigned_col {
            ($arr:expr) => {{
                if $arr.is_null(row) {
                    out.push(0x00);
                } else {
                    out.push(0x01);
                    out.extend_from_slice(&($arr.value(row) as u64).to_be_bytes());
                }
            }};
        }
        macro_rules! encode_bytes_col {
            ($arr:expr) => {{
                if $arr.is_null(row) {
                    out.push(0x00);
                } else {
                    out.push(0x01);
                    encode_bytes(out, $arr.value(row).as_ref());
                }
            }};
        }

        match self {
            Self::Int8(arr) => encode_signed_col!(arr),
            Self::Int16(arr) => encode_signed_col!(arr),
            Self::Int32(arr) => encode_signed_col!(arr),
            Self::Int64(arr) => encode_signed_col!(arr),
            Self::Date32(arr) => encode_signed_col!(arr),
            Self::Date64(arr) => encode_signed_col!(arr),
            Self::UInt8(arr) => encode_unsigned_col!(arr),
            Self::UInt16(arr) => encode_unsigned_col!(arr),
            Self::UInt32(arr) => encode_unsigned_col!(arr),
            Self::UInt64(arr) => encode_unsigned_col!(arr),
            Self::Boolean(arr) => {
                if arr.is_null(row) {
                    out.push(0x00);
                } else {
                    out.push(0x01);
                    out.push(arr.value(row) as u8);
                }
            }
            Self::Utf8(arr) => encode_bytes_col!(arr),
            Self::LargeUtf8(arr) => encode_bytes_col!(arr),
            Self::Binary(arr) => encode_bytes_col!(arr),
            Self::LargeBinary(arr) => encode_bytes_col!(arr),
            Self::FixedSizeBinary(arr) => encode_bytes_col!(arr),
            Self::Fallback(arr) => {
                let value = ScalarValue::try_from_array(*arr, row)?;
                encode_value(out, &value)?;
            }
        }
        Ok(())
    }
}

/// Encode every row of `batch`'s PK columns (at `pk_indices`) into a `Binary`
/// column of order-preserving composite keys — the form a [`super::BTreeMemIndex`]
/// indexes directly (its byte backend), so the composite PK reuses the same
/// index as a single-column one.
pub fn encode_pk_batch(batch: &RecordBatch, pk_indices: &[usize]) -> Result<BinaryArray> {
    let num_rows = batch.num_rows();
    if num_rows == 0 {
        return Ok(BinaryArray::new(
            OffsetBuffer::new(vec![0i32].into()),
            Buffer::from_vec(Vec::<u8>::new()),
            None,
        ));
    }

    if pk_indices.is_empty() {
        return Ok(BinaryArray::new(
            OffsetBuffer::new(vec![0i32; num_rows + 1].into()),
            Buffer::from_vec(Vec::<u8>::new()),
            None,
        ));
    }

    let columns: Vec<PkColumn<'_>> = pk_indices
        .iter()
        .map(|&col| PkColumn::from_array(batch.column(col).as_ref()))
        .collect();

    let mut values = Vec::new();
    let mut offsets = Vec::with_capacity(num_rows + 1);
    offsets.push(0i32);

    for row in 0..num_rows {
        for col in &columns {
            col.encode_row(&mut values, row)?;
        }
        let offset = i32::try_from(values.len()).map_err(|_| {
            Error::invalid_input(format!(
                "Encoded composite primary-key batch exceeds i32 offset capacity ({} bytes)",
                values.len()
            ))
        })?;
        offsets.push(offset);
    }

    values.shrink_to_fit();

    Ok(BinaryArray::new(
        OffsetBuffer::new(offsets.into()),
        Buffer::from_vec(values),
        None,
    ))
}

/// Whether [`encode_pk_tuple`] can encode a value of this type.
pub fn is_encodable(data_type: &arrow_schema::DataType) -> bool {
    use arrow_schema::DataType;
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
            | DataType::Date32
            | DataType::Date64
            | DataType::Boolean
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::FixedSizeBinary(_)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Float64Array, Int32Array, Int64Array, StringArray, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};
    use std::sync::Arc;

    fn tuple(a: i32, b: &str) -> Vec<ScalarValue> {
        vec![ScalarValue::Int32(Some(a)), ScalarValue::from(b)]
    }

    #[test]
    fn encoding_is_order_preserving_and_injective() {
        // Sorting tuples by their encoding must match tuple order, and distinct
        // tuples must produce distinct bytes.
        let tuples = [
            tuple(1, "a"),
            tuple(1, "ab"),
            tuple(1, "b"),
            tuple(2, "a"),
            tuple(-1, "z"),
        ];
        let mut encoded: Vec<(Vec<u8>, &Vec<ScalarValue>)> = tuples
            .iter()
            .map(|t| (encode_pk_tuple(t).unwrap(), t))
            .collect();
        encoded.sort_by(|x, y| x.0.cmp(&y.0));
        let order: Vec<_> = encoded.iter().map(|(_, t)| (*t).clone()).collect();
        // -1 < 1 < 2; within id=1, "a" < "ab" < "b".
        assert_eq!(
            order,
            vec![
                tuple(-1, "z"),
                tuple(1, "a"),
                tuple(1, "ab"),
                tuple(1, "b"),
                tuple(2, "a"),
            ]
        );
        // Injective: 5 distinct tuples → 5 distinct keys.
        let mut keys: Vec<Vec<u8>> = tuples.iter().map(|t| encode_pk_tuple(t).unwrap()).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), 5);
    }

    #[test]
    fn null_sorts_first_and_is_distinct() {
        let null_a = vec![ScalarValue::Int32(None), ScalarValue::from("a")];
        let one_a = tuple(1, "a");
        assert!(encode_pk_tuple(&null_a).unwrap() < encode_pk_tuple(&one_a).unwrap());
        assert_ne!(
            encode_pk_tuple(&null_a).unwrap(),
            encode_pk_tuple(&one_a).unwrap()
        );
    }

    #[test]
    fn prefix_safety_with_embedded_zero() {
        // A string containing 0x00 must not collide with or sort incorrectly
        // against a shorter one (escaping + terminator).
        let with_zero = vec![ScalarValue::Binary(Some(vec![0x00]))];
        let empty = vec![ScalarValue::Binary(Some(vec![]))];
        assert!(encode_pk_tuple(&empty).unwrap() < encode_pk_tuple(&with_zero).unwrap());
    }

    #[test]
    fn encode_pk_batch_matches_per_tuple_encoding() {
        // Each row of the encoded `Binary` column equals `encode_pk_tuple` of
        // that row's PK values — so the column a BTreeMemIndex indexes is exactly
        // what a probe builds.
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![2, 1])),
                Arc::new(StringArray::from(vec!["a", "b"])),
            ],
        )
        .unwrap();
        let encoded = encode_pk_batch(&batch, &[0, 1]).unwrap();
        assert_eq!(encoded.value(0), encode_pk_tuple(&tuple(2, "a")).unwrap());
        assert_eq!(encoded.value(1), encode_pk_tuple(&tuple(1, "b")).unwrap());
        // (1,"b") encodes below (2,"a").
        assert!(encoded.value(1) < encoded.value(0));
    }

    #[test]
    fn composite_pk_peak_covers_vec_capacity() {
        use arrow_array::{ArrayRef, BinaryArray};
        let rows = 512;
        let widths = [166, 165, 165];
        let names = ["a".to_string(), "b".to_string(), "c".to_string()];
        let schema = Arc::new(Schema::new(
            names
                .iter()
                .map(|name| Field::new(name, DataType::Binary, false))
                .collect::<Vec<_>>(),
        ));
        let columns: Vec<ArrayRef> = widths
            .iter()
            .map(|&width| {
                Arc::new(BinaryArray::from_iter_values(std::iter::repeat_n(
                    vec![0_u8; width],
                    rows,
                ))) as ArrayRef
            })
            .collect();
        let batch = RecordBatch::try_new(schema, columns).unwrap();
        let estimate = estimate_pk_batch_key_bytes(&batch, &names).unwrap();
        let values = widths.map(|width| ScalarValue::Binary(Some(vec![0; width])));
        let key = encode_pk_tuple(&values).unwrap();
        let encoded = encode_pk_batch(&batch, &[0, 1, 2]).unwrap();
        let values_buf = encoded.values();
        assert_eq!(values_buf.len(), rows * key.len());
        assert!(
            values_buf.capacity() <= values_buf.len().next_multiple_of(64),
            "encode_pk_batch left excess spare capacity: {} > {}",
            values_buf.capacity(),
            values_buf.len().next_multiple_of(64)
        );
        let peak_cap = values_buf.len().max(8).next_power_of_two();
        let lower_bound = peak_cap + values_buf.len() + encoded.offsets().len() * 4;
        assert!(
            estimate.encode_peak >= lower_bound,
            "estimate {} < contiguous realloc peak {} (len {}, cap {})",
            estimate.encode_peak,
            lower_bound,
            values_buf.len(),
            peak_cap
        );

        // Adversarial 1-row case: (Int32, Binary(589_818 zero bytes)) encodes to
        // 9 + 1 + 589_818*2 + 2 = 1,179,648 bytes (1.125 MiB). Growing the contiguous
        // buffer doubles to 2 MiB; a relocating shrink_to_fit() holds cap + len (3.125 MiB).
        let adv_names = ["id".to_string(), "payload".to_string()];
        let adv_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("payload", DataType::Binary, false),
        ]));
        let adv_batch = RecordBatch::try_new(
            adv_schema,
            vec![
                Arc::new(Int32Array::from(vec![1])) as ArrayRef,
                Arc::new(BinaryArray::from_iter_values([vec![0_u8; 589_818]])) as ArrayRef,
            ],
        )
        .unwrap();
        let adv_estimate = estimate_pk_batch_key_bytes(&adv_batch, &adv_names).unwrap();
        let adv_encoded = encode_pk_batch(&adv_batch, &[0, 1]).unwrap();
        let adv_values = adv_encoded.values();
        assert_eq!(adv_values.len(), 1_179_648);
        assert!(adv_values.capacity() <= adv_values.len().next_multiple_of(64));
        let adv_cap = adv_values.len().next_power_of_two();
        let adv_lower_bound = adv_cap + adv_values.len() + adv_encoded.offsets().len() * 4;
        assert!(
            adv_estimate.encode_peak >= adv_lower_bound,
            "estimate {} < adversarial relocating shrink peak {} (len {}, cap {})",
            adv_estimate.encode_peak,
            adv_lower_bound,
            adv_values.len(),
            adv_cap
        );
    }

    fn assert_batch_matches_row_by_row(batch: &RecordBatch, pk_indices: &[usize]) {
        let encoded = encode_pk_batch(batch, pk_indices).unwrap();
        assert_eq!(encoded.len(), batch.num_rows());
        assert_eq!(encoded.null_count(), 0);
        for row in 0..batch.num_rows() {
            let row_values: Vec<ScalarValue> = pk_indices
                .iter()
                .map(|&col| ScalarValue::try_from_array(batch.column(col), row).unwrap())
                .collect();
            let expected = encode_pk_tuple(&row_values).unwrap();
            assert_eq!(encoded.value(row), expected.as_slice(), "row {row}");
        }
    }

    fn build_all_encodable_types_batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i8", DataType::Int8, true),
            Field::new("i16", DataType::Int16, true),
            Field::new("i32", DataType::Int32, true),
            Field::new("i64", DataType::Int64, true),
            Field::new("u8", DataType::UInt8, true),
            Field::new("u16", DataType::UInt16, true),
            Field::new("u32", DataType::UInt32, true),
            Field::new("u64", DataType::UInt64, true),
            Field::new("d32", DataType::Date32, true),
            Field::new("d64", DataType::Date64, true),
            Field::new("bool", DataType::Boolean, true),
            Field::new("utf8", DataType::Utf8, true),
            Field::new("large_utf8", DataType::LargeUtf8, true),
            Field::new("bin", DataType::Binary, true),
            Field::new("large_bin", DataType::LargeBinary, true),
            Field::new("fsb", DataType::FixedSizeBinary(3), true),
        ]));
        let fsb = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            [
                Some([0x00, 0x01, 0x02].as_slice()),
                None,
                Some([0x00, 0x00, 0x00].as_slice()),
                Some([0xFF, 0x00, 0x7F].as_slice()),
                Some([0x01, 0x02, 0x03].as_slice()),
            ]
            .into_iter(),
            3,
        )
        .unwrap();
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int8Array::from(vec![
                    Some(i8::MIN),
                    None,
                    Some(-1),
                    Some(0),
                    Some(i8::MAX),
                ])),
                Arc::new(Int16Array::from(vec![
                    Some(i16::MIN),
                    Some(0),
                    None,
                    Some(-42),
                    Some(i16::MAX),
                ])),
                Arc::new(Int32Array::from(vec![
                    Some(i32::MIN),
                    Some(1),
                    Some(-1),
                    None,
                    Some(i32::MAX),
                ])),
                Arc::new(Int64Array::from(vec![
                    Some(i64::MIN),
                    Some(-1),
                    Some(0),
                    Some(1),
                    None,
                ])),
                Arc::new(arrow_array::UInt8Array::from(vec![
                    Some(0),
                    None,
                    Some(1),
                    Some(128),
                    Some(u8::MAX),
                ])),
                Arc::new(arrow_array::UInt16Array::from(vec![
                    Some(0),
                    Some(1),
                    None,
                    Some(1024),
                    Some(u16::MAX),
                ])),
                Arc::new(arrow_array::UInt32Array::from(vec![
                    Some(0),
                    Some(1),
                    Some(42),
                    None,
                    Some(u32::MAX),
                ])),
                Arc::new(UInt64Array::from(vec![
                    Some(0),
                    Some(1),
                    Some(99),
                    Some(u64::MAX),
                    None,
                ])),
                Arc::new(Date32Array::from(vec![
                    Some(-100),
                    None,
                    Some(0),
                    Some(1),
                    Some(20_000),
                ])),
                Arc::new(Date64Array::from(vec![
                    Some(-86_400_000),
                    Some(0),
                    None,
                    Some(86_400_000),
                    Some(1_700_000_000_000),
                ])),
                Arc::new(BooleanArray::from(vec![
                    Some(false),
                    Some(true),
                    None,
                    Some(false),
                    Some(true),
                ])),
                Arc::new(StringArray::from(vec![
                    Some(""),
                    Some("a\0b"),
                    None,
                    Some("hello"),
                    Some("z\0\0"),
                ])),
                Arc::new(LargeStringArray::from(vec![
                    Some("large"),
                    None,
                    Some("\0"),
                    Some(""),
                    Some("end\0"),
                ])),
                Arc::new(BinaryArray::from_opt_vec(vec![
                    Some(b"".as_slice()),
                    Some(b"\x00\xff"),
                    Some(b"\x00\x00"),
                    None,
                    Some(b"abc"),
                ])),
                Arc::new(LargeBinaryArray::from_opt_vec(vec![
                    Some(b"xy\x00z".as_slice()),
                    None,
                    Some(b""),
                    Some(b"\x00"),
                    Some(b"\xff\x00\xff"),
                ])),
                Arc::new(fsb),
            ],
        )
        .unwrap()
    }

    #[test]
    fn encode_pk_batch_all_16_types_and_nulls() {
        let batch = build_all_encodable_types_batch();
        let pk_indices: Vec<usize> = (0..16).collect();
        for &col in &pk_indices {
            assert!(is_encodable(batch.schema().field(col).data_type()));
        }
        assert_batch_matches_row_by_row(&batch, &pk_indices);
    }

    #[test]
    fn encode_pk_batch_sliced_batch_and_arrays() {
        let batch = build_all_encodable_types_batch();
        let pk_indices: Vec<usize> = (0..16).collect();
        let sliced = batch.slice(1, 3);
        assert_batch_matches_row_by_row(&sliced, &pk_indices);

        // Also test individually sliced column arrays inside a fresh batch.
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("name", DataType::Utf8, true),
            Field::new("payload", DataType::Binary, true),
        ]));
        let id = Arc::new(
            Int64Array::from(vec![Some(10), Some(20), Some(30), Some(40), Some(50)]).slice(2, 2),
        );
        let name = Arc::new(
            StringArray::from(vec![Some("aa"), Some("bb"), Some("c\0d"), None, Some("ee")])
                .slice(1, 2),
        );
        let payload = Arc::new(
            BinaryArray::from_opt_vec(vec![
                Some(b"00".as_slice()),
                Some(b"11".as_slice()),
                Some(b"\x00\x01".as_slice()),
                Some(b"33".as_slice()),
            ])
            .slice(2, 2),
        );
        let mixed = RecordBatch::try_new(schema, vec![id, name, payload]).unwrap();
        assert_batch_matches_row_by_row(&mixed, &[0, 1, 2]);
    }

    #[test]
    fn encode_pk_batch_empty_batch_and_empty_pk_indices() {
        // Empty batch with unsupported column type must still succeed.
        let unsupported_schema = Arc::new(Schema::new(vec![Field::new(
            "f64",
            DataType::Float64,
            true,
        )]));
        let empty = RecordBatch::new_empty(unsupported_schema);
        let encoded = encode_pk_batch(&empty, &[0]).unwrap();
        assert_eq!(encoded.len(), 0);
        assert_eq!(encoded.null_count(), 0);

        // Empty pk_indices produces `num_rows` empty binary values.
        let batch = build_all_encodable_types_batch();
        let encoded_empty_pk = encode_pk_batch(&batch, &[]).unwrap();
        assert_eq!(encoded_empty_pk.len(), batch.num_rows());
        assert_eq!(encoded_empty_pk.null_count(), 0);
        for row in 0..batch.num_rows() {
            assert_eq!(encoded_empty_pk.value(row), &[] as &[u8]);
        }
    }

    #[test]
    fn encode_pk_batch_unsupported_type_null_vs_non_null() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("score", DataType::Float64, true),
        ]));
        assert!(!is_encodable(schema.field(1).data_type()));

        // All-null unsupported column succeeds with 0x00 tag per row.
        let all_null = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(Float64Array::from(vec![None, None, None])),
            ],
        )
        .unwrap();
        assert_batch_matches_row_by_row(&all_null, &[0, 1]);

        // Non-null unsupported row returns the exact same error message as encode_pk_tuple.
        let with_value = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(Float64Array::from(vec![None, Some(1.5)])),
            ],
        )
        .unwrap();
        let err_batch = encode_pk_batch(&with_value, &[0, 1]).unwrap_err();
        let err_tuple =
            encode_pk_tuple(&[ScalarValue::Int32(Some(2)), ScalarValue::Float64(Some(1.5))])
                .unwrap_err();
        assert_eq!(err_batch.to_string(), err_tuple.to_string());
    }

    #[test]
    fn encode_bytes_wire_format_exact() {
        let cases: &[(&[u8], &[u8])] = &[
            (b"", &[0x00, 0x00]),
            (b"abc", b"abc\x00\x00"),
            (b"\x00", &[0x00, 0xFF, 0x00, 0x00]),
            (b"\x00\x00", &[0x00, 0xFF, 0x00, 0xFF, 0x00, 0x00]),
            (b"a\x00b\x00\x00c", b"a\x00\xFFb\x00\xFF\x00\xFFc\x00\x00"),
        ];
        for (input, expected) in cases {
            let mut out = Vec::new();
            encode_bytes(&mut out, input);
            assert_eq!(out.as_slice(), *expected, "input={input:?}");
        }
    }

    #[test]
    fn encode_pk_batch_skips_null_payload_span() {
        use arrow_buffer::NullBuffer;

        // First row is null with a 1 MiB backing payload; second row is b"x".
        let payload_len = 1 << 20;
        let mut raw = vec![0xAAu8; payload_len + 1];
        raw[payload_len] = b'x';
        let bin = BinaryArray::new(
            OffsetBuffer::new(vec![0i32, payload_len as i32, (payload_len + 1) as i32].into()),
            Buffer::from_vec(raw),
            Some(NullBuffer::from(vec![false, true])),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("payload", DataType::Binary, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(bin)],
        )
        .unwrap();

        let encoded = encode_pk_batch(&batch, &[0, 1]).unwrap();
        assert_eq!(encoded.len(), 2);
        assert_batch_matches_row_by_row(&batch, &[0, 1]);
        assert!(
            encoded.to_data().buffers()[1].capacity() < 4096,
            "retained buffer should not reserve null payload span"
        );
    }

    #[test]
    fn encode_pk_tuple_allocates_exact_capacity() {
        let embedded_zeros = format!("prefix\0{}\0suffix", "x".repeat(4096));
        let values = vec![
            ScalarValue::Int64(Some(-42)),
            ScalarValue::Boolean(Some(true)),
            ScalarValue::Utf8(None),
            ScalarValue::Utf8(Some(embedded_zeros)),
            ScalarValue::Binary(Some(vec![0x00, 0x01, 0x00, 0xff])),
        ];
        let encoded = encode_pk_tuple(&values).unwrap();
        assert_eq!(encoded.capacity(), encoded.len());
    }
}
