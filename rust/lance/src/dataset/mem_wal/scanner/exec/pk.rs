// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared primary-key helpers for the LSM scanner execution nodes.
//!
//! Centralizes PK column resolution and per-row hashing so that every
//! consumer (e.g. [`super::PkBlockFilterExec`])
//! resolves and hashes a primary key the same way. The row hash is kept
//! consistent with the variants supported by [`super::compute_pk_hash_from_scalars`]
//! so a single PK produces the same hash regardless of which exec consumes it.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, Schema};
use datafusion::common::ScalarValue;
use datafusion::error::{DataFusionError, Result as DFResult};
use lance_core::{Error, Result};

/// Column name for a row address (the in-source row offset).
pub const ROW_ADDRESS_COLUMN: &str = "_rowaddr";

/// Resolve the column index of each primary-key column in `batch`.
pub fn resolve_pk_indices(batch: &RecordBatch, pk_columns: &[String]) -> DFResult<Vec<usize>> {
    pk_columns
        .iter()
        .map(|col| {
            batch
                .schema()
                .column_with_name(col)
                .map(|(idx, _)| idx)
                .ok_or_else(|| {
                    DataFusionError::Internal(format!("Primary key column '{}' not found", col))
                })
        })
        .collect()
}

/// Primary-key column types we can hash exactly in the fast path.
///
/// Anything else is rejected by [`validate_pk_types`] at the scanner boundary,
/// so the hot hash path never silently collapses distinct keys to one hash
/// (which would over-block in the block-list and drop live rows).
pub fn is_supported_pk_type(data_type: &DataType) -> bool {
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
            | DataType::Boolean
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Binary
            | DataType::LargeBinary
    )
}

/// Validate that every primary-key column has a type we can hash exactly.
///
/// Rejects unsupported types with a descriptive error at the API boundary
/// rather than degrading to a constant hash. Call this where a scanner that
/// hashes primary keys is built.
pub fn validate_pk_types(schema: &Schema, pk_columns: &[String]) -> Result<()> {
    for col in pk_columns {
        let field = schema.field_with_name(col).map_err(|_| {
            Error::invalid_input(format!("Primary key column '{}' not found in schema", col))
        })?;
        if !is_supported_pk_type(field.data_type()) {
            return Err(Error::invalid_input(format!(
                "Primary key column '{}' has unsupported type {:?} for hashing; supported types: \
                 Int8/16/32/64, UInt8/16/32/64, Boolean, Utf8/LargeUtf8, Binary/LargeBinary",
                col,
                field.data_type()
            )));
        }
    }
    Ok(())
}

/// Resolved primary-key column array for repeated row hashing within one batch.
enum PkColumn<'a> {
    Int8(&'a arrow_array::Int8Array),
    Int16(&'a arrow_array::Int16Array),
    Int32(&'a arrow_array::Int32Array),
    Int64(&'a arrow_array::Int64Array),
    UInt8(&'a arrow_array::UInt8Array),
    UInt16(&'a arrow_array::UInt16Array),
    UInt32(&'a arrow_array::UInt32Array),
    UInt64(&'a arrow_array::UInt64Array),
    Boolean(&'a arrow_array::BooleanArray),
    Utf8(&'a arrow_array::StringArray),
    LargeUtf8(&'a arrow_array::LargeStringArray),
    Binary(&'a arrow_array::BinaryArray),
    LargeBinary(&'a arrow_array::LargeBinaryArray),
    Fallback(&'a dyn Array),
}

impl<'a> PkColumn<'a> {
    fn resolve(col: &'a dyn Array) -> Self {
        if let Some(arr) = col.as_any().downcast_ref::<arrow_array::Int8Array>() {
            Self::Int8(arr)
        } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::Int16Array>() {
            Self::Int16(arr)
        } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::Int32Array>() {
            Self::Int32(arr)
        } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::Int64Array>() {
            Self::Int64(arr)
        } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::UInt8Array>() {
            Self::UInt8(arr)
        } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::UInt16Array>() {
            Self::UInt16(arr)
        } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::UInt32Array>() {
            Self::UInt32(arr)
        } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::UInt64Array>() {
            Self::UInt64(arr)
        } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::BooleanArray>() {
            Self::Boolean(arr)
        } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::StringArray>() {
            Self::Utf8(arr)
        } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::LargeStringArray>() {
            Self::LargeUtf8(arr)
        } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::BinaryArray>() {
            Self::Binary(arr)
        } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::LargeBinaryArray>() {
            Self::LargeBinary(arr)
        } else {
            Self::Fallback(col)
        }
    }

    #[inline]
    fn hash_row(&self, row_idx: usize, hasher: &mut DefaultHasher) {
        macro_rules! hash_typed {
            ($arr:expr) => {{
                let is_null = $arr.is_null(row_idx);
                is_null.hash(hasher);
                if !is_null {
                    $arr.value(row_idx).hash(hasher);
                }
            }};
        }

        match self {
            Self::Int8(arr) => hash_typed!(arr),
            Self::Int16(arr) => hash_typed!(arr),
            Self::Int32(arr) => hash_typed!(arr),
            Self::Int64(arr) => hash_typed!(arr),
            Self::UInt8(arr) => hash_typed!(arr),
            Self::UInt16(arr) => hash_typed!(arr),
            Self::UInt32(arr) => hash_typed!(arr),
            Self::UInt64(arr) => hash_typed!(arr),
            Self::Boolean(arr) => hash_typed!(arr),
            Self::Utf8(arr) => hash_typed!(arr),
            Self::LargeUtf8(arr) => hash_typed!(arr),
            Self::Binary(arr) => hash_typed!(arr),
            Self::LargeBinary(arr) => hash_typed!(arr),
            Self::Fallback(col) => {
                let is_null = col.is_null(row_idx);
                is_null.hash(hasher);
                if !is_null && let Ok(scalar) = ScalarValue::try_from_array(*col, row_idx) {
                    // Defensive fallback: distinguish by value rather than collapse.
                    format!("{:?}", scalar).hash(hasher);
                }
            }
        }
    }
}

/// Pre-resolved primary-key columns for hashing many rows of a single [`RecordBatch`].
///
/// Resolves each column's concrete Arrow array type once per batch instead of
/// running dynamic downcasts on every row. Output hashes are byte-for-byte
/// identical to [`compute_pk_hash`] and [`super::compute_pk_hash_from_scalars`].
pub struct PkHashBatch<'a> {
    cols: Vec<PkColumn<'a>>,
}

impl<'a> PkHashBatch<'a> {
    /// Resolve `pk_indices` in `batch` once for subsequent [`Self::hash_row`] calls.
    pub fn new(batch: &'a RecordBatch, pk_indices: &[usize]) -> Self {
        let cols = pk_indices
            .iter()
            .map(|&col_idx| PkColumn::resolve(batch.column(col_idx).as_ref()))
            .collect();
        Self { cols }
    }

    /// Hash the primary key for `row_idx` using the pre-resolved columns.
    #[inline]
    pub fn hash_row(&self, row_idx: usize) -> u64 {
        let mut hasher = DefaultHasher::new();
        for col in &self.cols {
            col.hash_row(row_idx, &mut hasher);
        }
        hasher.finish()
    }
}

/// Hash a single row's primary key, identified by the `pk_indices` column
/// positions and `row_idx`.
///
/// Must stay byte-for-byte consistent with
/// [`super::compute_pk_hash_from_scalars`] so a single PK hashes the same
/// regardless of which exec consumes it. Supported types are validated up
/// front by [`validate_pk_types`]; the trailing branch is a defensive,
/// value-distinguishing fallback that should be unreachable in validated plans.
pub fn compute_pk_hash(batch: &RecordBatch, pk_indices: &[usize], row_idx: usize) -> u64 {
    let mut hasher = DefaultHasher::new();
    for &col_idx in pk_indices {
        PkColumn::resolve(batch.column(col_idx).as_ref()).hash_row(row_idx, &mut hasher);
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{
        BinaryArray, BooleanArray, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
        LargeBinaryArray, LargeStringArray, StringArray, UInt8Array, UInt16Array, UInt32Array,
        UInt64Array,
    };
    use arrow_schema::Field;

    use super::*;
    use crate::dataset::mem_wal::scanner::exec::compute_pk_hash_from_scalars;

    /// Reference implementation matching the pre-change per-row downcast loop.
    fn reference_compute_pk_hash(batch: &RecordBatch, pk_indices: &[usize], row_idx: usize) -> u64 {
        let mut hasher = DefaultHasher::new();
        for &col_idx in pk_indices {
            let col = batch.column(col_idx);
            let is_null = col.is_null(row_idx);
            is_null.hash(&mut hasher);

            if !is_null {
                if let Some(arr) = col.as_any().downcast_ref::<Int8Array>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<Int16Array>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<Int32Array>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<Int64Array>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<UInt8Array>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<UInt16Array>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<UInt32Array>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<UInt64Array>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<BooleanArray>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<LargeStringArray>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<BinaryArray>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<LargeBinaryArray>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Ok(scalar) = ScalarValue::try_from_array(col.as_ref(), row_idx) {
                    format!("{:?}", scalar).hash(&mut hasher);
                }
            }
        }
        hasher.finish()
    }

    fn all_types_batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i8", DataType::Int8, true),
            Field::new("i16", DataType::Int16, true),
            Field::new("i32", DataType::Int32, true),
            Field::new("i64", DataType::Int64, true),
            Field::new("u8", DataType::UInt8, true),
            Field::new("u16", DataType::UInt16, true),
            Field::new("u32", DataType::UInt32, true),
            Field::new("u64", DataType::UInt64, true),
            Field::new("b", DataType::Boolean, true),
            Field::new("s", DataType::Utf8, true),
            Field::new("ls", DataType::LargeUtf8, true),
            Field::new("bin", DataType::Binary, true),
            Field::new("lbin", DataType::LargeBinary, true),
            Field::new("f64", DataType::Float64, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int8Array::from(vec![
                    Some(i8::MIN),
                    Some(0),
                    None,
                    Some(i8::MAX),
                ])),
                Arc::new(Int16Array::from(vec![
                    Some(i16::MIN),
                    Some(0),
                    None,
                    Some(i16::MAX),
                ])),
                Arc::new(Int32Array::from(vec![
                    Some(i32::MIN),
                    Some(0),
                    None,
                    Some(i32::MAX),
                ])),
                Arc::new(Int64Array::from(vec![
                    Some(i64::MIN),
                    Some(0),
                    None,
                    Some(i64::MAX),
                ])),
                Arc::new(UInt8Array::from(vec![
                    Some(0),
                    Some(42),
                    None,
                    Some(u8::MAX),
                ])),
                Arc::new(UInt16Array::from(vec![
                    Some(0),
                    Some(42),
                    None,
                    Some(u16::MAX),
                ])),
                Arc::new(UInt32Array::from(vec![
                    Some(0),
                    Some(42),
                    None,
                    Some(u32::MAX),
                ])),
                Arc::new(UInt64Array::from(vec![
                    Some(0),
                    Some(42),
                    None,
                    Some(u64::MAX),
                ])),
                Arc::new(BooleanArray::from(vec![
                    Some(false),
                    Some(true),
                    None,
                    Some(false),
                ])),
                Arc::new(StringArray::from(vec![
                    Some(""),
                    Some("alpha"),
                    None,
                    Some("β"),
                ])),
                Arc::new(LargeStringArray::from(vec![
                    Some(""),
                    Some("alpha"),
                    None,
                    Some("β"),
                ])),
                Arc::new(BinaryArray::from(vec![
                    Some(b"".as_slice()),
                    Some(b"xyz".as_slice()),
                    None,
                    Some(&[0u8, 255u8]),
                ])),
                Arc::new(LargeBinaryArray::from(vec![
                    Some(b"".as_slice()),
                    Some(b"xyz".as_slice()),
                    None,
                    Some(&[0u8, 255u8]),
                ])),
                Arc::new(Float64Array::from(vec![
                    Some(1.5),
                    Some(-0.0),
                    None,
                    Some(42.25),
                ])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn pk_hash_batch_matches_reference_all_types() {
        let batch = all_types_batch();
        for col_idx in 0..batch.num_columns() {
            let pk_indices = [col_idx];
            let hasher = PkHashBatch::new(&batch, &pk_indices);
            for row in 0..batch.num_rows() {
                let expected = reference_compute_pk_hash(&batch, &pk_indices, row);
                assert_eq!(hasher.hash_row(row), expected, "col={col_idx} row={row}");
                assert_eq!(
                    compute_pk_hash(&batch, &pk_indices, row),
                    expected,
                    "compute_pk_hash col={col_idx} row={row}"
                );
                // Verify parity with scalar hashing for all supported types.
                if col_idx < 13 {
                    let scalar = ScalarValue::try_from_array(batch.column(col_idx), row).unwrap();
                    assert_eq!(
                        hasher.hash_row(row),
                        compute_pk_hash_from_scalars(&[scalar]),
                        "scalar parity col={col_idx} row={row}"
                    );
                }
            }
        }
    }

    #[test]
    fn pk_hash_batch_multi_column_and_empty() {
        let batch = all_types_batch();
        let pk_combos: &[&[usize]] = &[&[], &[3, 9], &[8, 12], &[0, 3, 9, 11, 13]];
        for &pk_indices in pk_combos {
            let hasher = PkHashBatch::new(&batch, pk_indices);
            for row in 0..batch.num_rows() {
                let expected = reference_compute_pk_hash(&batch, pk_indices, row);
                assert_eq!(
                    hasher.hash_row(row),
                    expected,
                    "pk={pk_indices:?} row={row}"
                );
            }
        }

        let empty = batch.slice(0, 0);
        let _hasher = PkHashBatch::new(&empty, &[3, 9]);
        assert_eq!(empty.num_rows(), 0);
    }

    #[test]
    fn pk_hash_batch_unsupported_fallback_distinguishes_values() {
        let batch = all_types_batch();
        let hasher = PkHashBatch::new(&batch, &[13]);
        assert_ne!(hasher.hash_row(0), hasher.hash_row(1));
        assert_ne!(hasher.hash_row(0), hasher.hash_row(2));
        assert_ne!(hasher.hash_row(0), hasher.hash_row(3));
    }
}
