// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared primary-key helpers for the LSM scanner execution nodes.
//!
//! Centralizes PK column resolution and per-row hashing so that every
//! consumer (e.g. [`super::PkBlockFilterExec`])
//! resolves and hashes a primary key the same way. The row hash is kept
//! consistent with the variants supported by [`super::compute_pk_hash_from_scalars`]
//! so a single PK produces the same hash regardless of which exec consumes it.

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

/// Hash a single row's primary key, identified by the `pk_indices` column
/// positions and `row_idx`.
///
/// Must stay byte-for-byte consistent with
/// [`super::compute_pk_hash_from_scalars`] so a single PK hashes the same
/// regardless of which exec consumes it. Supported types are validated up
/// front by [`validate_pk_types`]; the trailing branch is a defensive,
/// value-distinguishing fallback that should be unreachable in validated plans.
pub fn compute_pk_hash(batch: &RecordBatch, pk_indices: &[usize], row_idx: usize) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut hasher = DefaultHasher::new();
    for &col_idx in pk_indices {
        let col = batch.column(col_idx);
        let is_null = col.is_null(row_idx);
        is_null.hash(&mut hasher);

        if !is_null {
            if let Some(arr) = col.as_any().downcast_ref::<arrow_array::Int8Array>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::Int16Array>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::Int32Array>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::Int64Array>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::UInt8Array>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::UInt16Array>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::UInt32Array>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::UInt64Array>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::BooleanArray>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::StringArray>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::LargeStringArray>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::BinaryArray>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::LargeBinaryArray>() {
                arr.value(row_idx).hash(&mut hasher);
            } else if let Ok(scalar) = ScalarValue::try_from_array(col.as_ref(), row_idx) {
                // Defensive fallback: distinguish by value rather than collapse.
                format!("{:?}", scalar).hash(&mut hasher);
            }
        }
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{
        ArrayRef, BinaryArray, BooleanArray, Float32Array, Int8Array, Int16Array, Int32Array,
        Int64Array, LargeBinaryArray, LargeStringArray, RecordBatch, StringArray, UInt8Array,
        UInt16Array, UInt32Array, UInt64Array,
    };
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use datafusion::common::ScalarValue;

    use super::super::compute_pk_hash_from_scalars;
    use super::{compute_pk_hash, is_supported_pk_type};

    #[test]
    fn test_compute_pk_hash_matches_scalars_for_all_13_pk_types() {
        let fields = vec![
            Field::new("i8", DataType::Int8, true),
            Field::new("i16", DataType::Int16, true),
            Field::new("i32", DataType::Int32, true),
            Field::new("i64", DataType::Int64, true),
            Field::new("u8", DataType::UInt8, true),
            Field::new("u16", DataType::UInt16, true),
            Field::new("u32", DataType::UInt32, true),
            Field::new("u64", DataType::UInt64, true),
            Field::new("bool", DataType::Boolean, true),
            Field::new("utf8", DataType::Utf8, true),
            Field::new("large_utf8", DataType::LargeUtf8, true),
            Field::new("binary", DataType::Binary, true),
            Field::new("large_binary", DataType::LargeBinary, true),
        ];
        for f in &fields {
            assert!(is_supported_pk_type(f.data_type()));
        }

        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int8Array::from(vec![Some(-5_i8), Some(7_i8), None])),
            Arc::new(Int16Array::from(vec![Some(-500_i16), Some(700_i16), None])),
            Arc::new(Int32Array::from(vec![Some(-50_i32), Some(70_i32), None])),
            Arc::new(Int64Array::from(vec![
                Some(-500_000_i64),
                Some(700_000_i64),
                None,
            ])),
            Arc::new(UInt8Array::from(vec![Some(1_u8), Some(2_u8), None])),
            Arc::new(UInt16Array::from(vec![Some(100_u16), Some(200_u16), None])),
            Arc::new(UInt32Array::from(vec![Some(100_u32), Some(200_u32), None])),
            Arc::new(UInt64Array::from(vec![Some(100_u64), Some(200_u64), None])),
            Arc::new(BooleanArray::from(vec![Some(false), Some(true), None])),
            Arc::new(StringArray::from(vec![Some("alpha"), Some("beta"), None])),
            Arc::new(LargeStringArray::from(vec![
                Some("alpha"),
                Some("beta"),
                None,
            ])),
            Arc::new(BinaryArray::from_opt_vec(vec![
                Some(b"alpha".as_slice()),
                Some(b"beta".as_slice()),
                None,
            ])),
            Arc::new(LargeBinaryArray::from_opt_vec(vec![
                Some(b"alpha".as_slice()),
                Some(b"beta".as_slice()),
                None,
            ])),
        ];

        let expected: Vec<[ScalarValue; 3]> = vec![
            [
                ScalarValue::Int8(Some(-5)),
                ScalarValue::Int8(Some(7)),
                ScalarValue::Int8(None),
            ],
            [
                ScalarValue::Int16(Some(-500)),
                ScalarValue::Int16(Some(700)),
                ScalarValue::Int16(None),
            ],
            [
                ScalarValue::Int32(Some(-50)),
                ScalarValue::Int32(Some(70)),
                ScalarValue::Int32(None),
            ],
            [
                ScalarValue::Int64(Some(-500_000)),
                ScalarValue::Int64(Some(700_000)),
                ScalarValue::Int64(None),
            ],
            [
                ScalarValue::UInt8(Some(1)),
                ScalarValue::UInt8(Some(2)),
                ScalarValue::UInt8(None),
            ],
            [
                ScalarValue::UInt16(Some(100)),
                ScalarValue::UInt16(Some(200)),
                ScalarValue::UInt16(None),
            ],
            [
                ScalarValue::UInt32(Some(100)),
                ScalarValue::UInt32(Some(200)),
                ScalarValue::UInt32(None),
            ],
            [
                ScalarValue::UInt64(Some(100)),
                ScalarValue::UInt64(Some(200)),
                ScalarValue::UInt64(None),
            ],
            [
                ScalarValue::Boolean(Some(false)),
                ScalarValue::Boolean(Some(true)),
                ScalarValue::Boolean(None),
            ],
            [
                ScalarValue::Utf8(Some("alpha".to_string())),
                ScalarValue::Utf8(Some("beta".to_string())),
                ScalarValue::Utf8(None),
            ],
            [
                ScalarValue::LargeUtf8(Some("alpha".to_string())),
                ScalarValue::LargeUtf8(Some("beta".to_string())),
                ScalarValue::LargeUtf8(None),
            ],
            [
                ScalarValue::Binary(Some(b"alpha".to_vec())),
                ScalarValue::Binary(Some(b"beta".to_vec())),
                ScalarValue::Binary(None),
            ],
            [
                ScalarValue::LargeBinary(Some(b"alpha".to_vec())),
                ScalarValue::LargeBinary(Some(b"beta".to_vec())),
                ScalarValue::LargeBinary(None),
            ],
        ];

        let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns).unwrap();
        for (col_idx, scalars) in expected.iter().enumerate() {
            let h0 = compute_pk_hash(&batch, &[col_idx], 0);
            let h1 = compute_pk_hash(&batch, &[col_idx], 1);
            let h_null = compute_pk_hash(&batch, &[col_idx], 2);

            assert_eq!(h0, compute_pk_hash_from_scalars(&[scalars[0].clone()]));
            assert_eq!(h1, compute_pk_hash_from_scalars(&[scalars[1].clone()]));
            assert_eq!(h_null, compute_pk_hash_from_scalars(&[scalars[2].clone()]));
            assert_eq!(h_null, compute_pk_hash_from_scalars(&[ScalarValue::Null]));
            assert_ne!(h0, h1, "col {col_idx} must distinguish distinct values");
        }
    }

    #[test]
    fn test_compute_pk_hash_composite_and_partial_nulls() {
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("a", DataType::Int16, true),
            Field::new("b", DataType::LargeUtf8, true),
            Field::new("c", DataType::Binary, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int16Array::from(vec![Some(1_i16), Some(1_i16), None])),
                Arc::new(LargeStringArray::from(vec![Some("k"), None, Some("k")])),
                Arc::new(BinaryArray::from_opt_vec(vec![
                    Some(b"v".as_slice()),
                    Some(b"v".as_slice()),
                    Some(b"v".as_slice()),
                ])),
            ],
        )
        .unwrap();

        let h_full = compute_pk_hash(&batch, &[0, 1, 2], 0);
        let h_null_b = compute_pk_hash(&batch, &[0, 1, 2], 1);
        let h_null_a = compute_pk_hash(&batch, &[0, 1, 2], 2);

        assert_eq!(
            h_full,
            compute_pk_hash_from_scalars(&[
                ScalarValue::Int16(Some(1)),
                ScalarValue::LargeUtf8(Some("k".to_string())),
                ScalarValue::Binary(Some(b"v".to_vec())),
            ])
        );
        assert_eq!(
            h_null_b,
            compute_pk_hash_from_scalars(&[
                ScalarValue::Int16(Some(1)),
                ScalarValue::LargeUtf8(None),
                ScalarValue::Binary(Some(b"v".to_vec())),
            ])
        );
        assert_eq!(
            h_null_b,
            compute_pk_hash_from_scalars(&[
                ScalarValue::Int16(Some(1)),
                ScalarValue::Null,
                ScalarValue::Binary(Some(b"v".to_vec())),
            ])
        );
        assert_eq!(
            h_null_a,
            compute_pk_hash_from_scalars(&[
                ScalarValue::Null,
                ScalarValue::LargeUtf8(Some("k".to_string())),
                ScalarValue::Binary(Some(b"v".to_vec())),
            ])
        );
        assert_ne!(h_full, h_null_b);
        assert_ne!(h_null_a, h_null_b);
    }

    #[test]
    fn test_compute_pk_hash_unsupported_typed_null_parity() {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "f",
            DataType::Float32,
            true,
        )]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Float32Array::from(vec![None]))]).unwrap();

        assert_eq!(
            compute_pk_hash(&batch, &[0], 0),
            compute_pk_hash_from_scalars(&[ScalarValue::Float32(None)])
        );
    }
}
