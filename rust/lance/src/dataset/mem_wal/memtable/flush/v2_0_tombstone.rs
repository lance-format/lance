// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Repair tombstone struct columns before writing a Lance v2.0 SSTable.

use std::sync::Arc;

use arrow::array::ArrayData;
use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, RecordBatch, StructArray, make_array, new_null_array,
};
use arrow_schema::{DataType, Field as ArrowField};
use lance_arrow::FieldExt;
use lance_core::{Error, Result};

use crate::dataset::mem_wal::TOMBSTONE;

/// Replace null struct columns on all-tombstone batches with valid v2.0
/// placeholder structs while leaving live batches untouched.
pub(super) fn repair_v2_0_tombstone_structs(batches: Vec<RecordBatch>) -> Result<Vec<RecordBatch>> {
    let Some(schema) = batches.first().map(RecordBatch::schema) else {
        return Ok(batches);
    };
    let Ok(tomb_idx) = schema.index_of(TOMBSTONE) else {
        return Ok(batches);
    };
    let has_struct = schema
        .fields()
        .iter()
        .any(|f| matches!(f.data_type(), DataType::Struct(_)));
    if !has_struct {
        return Ok(batches);
    }

    batches
        .into_iter()
        .map(|batch| {
            let n = batch.num_rows();
            let tomb = batch.column(tomb_idx).as_boolean_opt();
            let tomb =
                tomb.ok_or_else(|| Error::internal(format!("{TOMBSTONE} is not Boolean")))?;
            if n == 0 || tomb.true_count() != n {
                return Ok(batch);
            }
            let schema = batch.schema();
            let cols = schema
                .fields()
                .iter()
                .zip(batch.columns())
                .map(|(f, c)| match f.data_type() {
                    DataType::Struct(_) => placeholder(f, n, f.is_packed_struct()),
                    _ => Ok(c.clone()),
                })
                .collect::<Result<_>>()?;
            Ok(RecordBatch::try_new(schema, cols)?)
        })
        .collect()
}

fn placeholder(field: &ArrowField, len: usize, packed: bool) -> Result<ArrayRef> {
    let packed = packed || field.is_packed_struct();
    match field.data_type() {
        DataType::Struct(fs) => {
            let cols: Vec<_> = fs
                .iter()
                .map(|c| placeholder(c, len, packed))
                .collect::<Result<_>>()?;
            let arr = StructArray::try_new_with_length(fs.clone(), cols, None, len)?;
            Ok(Arc::new(arr))
        }
        dt if field.is_nullable() && !packed => Ok(new_null_array(dt, len)),
        DataType::FixedSizeList(item, size) => {
            let n = usize::try_from(*size).ok().and_then(|w| len.checked_mul(w));
            let n = n.ok_or_else(|| {
                Error::invalid_input(format!("invalid FixedSizeList size {size}"))
            })?;
            let vals = placeholder(item, n, packed)?;
            let arr =
                FixedSizeListArray::try_new_with_length(item.clone(), *size, vals, None, len)?;
            Ok(Arc::new(arr))
        }
        DataType::Dictionary(_, val_ty) => {
            let vf = ArrowField::new(field.name(), val_ty.as_ref().clone(), false);
            let child = placeholder(&vf, 1, packed)?.to_data();
            let b = ArrayData::new_null(field.data_type(), len)
                .into_builder()
                .nulls(None);
            Ok(make_array(b.child_data(vec![child]).build()?))
        }
        dt => {
            let data = ArrayData::new_null(dt, len)
                .into_builder()
                .nulls(None)
                .build()?;
            Ok(make_array(data))
        }
    }
}
