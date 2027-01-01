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

use arrow_array::{Array, BinaryArray, RecordBatch};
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
    /// Peak transient heap bytes during Phase A (`encode_pk_batch`), holding
    /// both `Vec<Vec<u8>>` and the constructed `BinaryArray` simultaneously.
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

    let init_row_cap = pk_columns.len().saturating_mul(9);
    let mut vec_bufs_bytes = rows.saturating_mul(std::mem::size_of::<Vec<u8>>());
    let mut total_encoded_bytes = 0usize;
    let mut retained_keys = 0usize;

    for row in 0..rows {
        let mut row_len = 0usize;
        for col in &cols {
            row_len = row_len.saturating_add(encoded_value_upper_bound(*col, row));
        }
        // `encode_pk_row` starts at `Vec::with_capacity(pk_indices.len() * 9)`
        // and doubles its current capacity (`init * 2^k`) on growth.
        let mut row_cap = init_row_cap.max(1);
        while row_cap < row_len {
            let next = row_cap.saturating_mul(2);
            if next == row_cap {
                break;
            }
            row_cap = next;
        }
        vec_bufs_bytes = vec_bufs_bytes.saturating_add(row_cap);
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

    Ok(PkBatchKeyMemory {
        retained_keys,
        encode_peak: vec_bufs_bytes.saturating_add(binary_array_bytes),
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
fn encode_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    for &b in bytes {
        out.push(b);
        if b == 0x00 {
            out.push(0xFF);
        }
    }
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

/// Encode row `row` of `batch`'s PK columns (at `pk_indices`) to one key.
fn encode_pk_row(batch: &RecordBatch, pk_indices: &[usize], row: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(pk_indices.len() * 9);
    for &col in pk_indices {
        let value = ScalarValue::try_from_array(batch.column(col), row)?;
        encode_value(&mut out, &value)?;
    }
    Ok(out)
}

/// Encode every row of `batch`'s PK columns (at `pk_indices`) into a `Binary`
/// column of order-preserving composite keys — the form a [`super::BTreeMemIndex`]
/// indexes directly (its byte backend), so the composite PK reuses the same
/// index as a single-column one.
pub fn encode_pk_batch(batch: &RecordBatch, pk_indices: &[usize]) -> Result<BinaryArray> {
    let mut keys: Vec<Vec<u8>> = Vec::with_capacity(batch.num_rows());
    let mut total_bytes = 0usize;
    for row in 0..batch.num_rows() {
        let key = encode_pk_row(batch, pk_indices, row)?;
        total_bytes = total_bytes.saturating_add(key.len());
        keys.push(key);
    }
    let mut builder = arrow_array::builder::BinaryBuilder::with_capacity(keys.len(), total_bytes);
    for key in &keys {
        builder.append_value(key);
    }
    Ok(builder.finish())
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
    use arrow_array::{Int32Array, StringArray};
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
            "BinaryBuilder left excess spare capacity: {} > {}",
            values_buf.capacity(),
            values_buf.len().next_multiple_of(64)
        );
        let lower_bound = rows * (std::mem::size_of::<Vec<u8>>() + key.capacity())
            + encoded.get_buffer_memory_size();
        assert!(
            estimate.encode_peak >= lower_bound,
            "estimate {} < live key Vecs + BinaryArray buffer memory {} (key len {}, capacity {})",
            estimate.encode_peak,
            lower_bound,
            key.len(),
            key.capacity()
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
