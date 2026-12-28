// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Accept byte views where the table expects their offset representation.

use std::sync::Arc;

use arrow_array::builder::GenericByteBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::{BinaryType, ByteArrayType, ByteViewType, Utf8Type};
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, GenericByteViewArray, GenericListArray, ListArray,
    MapArray, OffsetSizeTrait, RecordBatch, StructArray,
};
use arrow_schema::{DataType, FieldRef, Schema};
use lance_arrow::FieldExt;
use lance_arrow::list::ListArrayExt;
use lance_core::{Error, Result};

use super::{children_of, with_children};

// Keep every part of the target schema except the two permitted differences.
// In particular, JSON text is still handled by prepare_logical_batch.
pub(super) fn input_field(expected: &FieldRef, actual: &DataType) -> FieldRef {
    let data_type = match (expected.data_type(), actual) {
        (target, source) if target == source => return expected.clone(),
        (DataType::Utf8, DataType::Utf8View) | (DataType::Binary, DataType::BinaryView) => {
            actual.clone()
        }
        (target, source) => {
            let (Some(fields), Some(inputs)) = (children_of(target), children_of(source)) else {
                return expected.clone();
            };
            if fields.len() != inputs.len() {
                return expected.clone();
            }
            let children = fields
                .iter()
                .zip(&inputs)
                .map(|(field, input)| input_field(field, input.data_type()))
                .collect();
            with_children(target, children)
        }
    };
    Arc::new(expected.as_ref().clone().with_data_type(data_type))
}

// During freeze validation an ancestor can contain both converted Blob
// children and ordinary views. Its type must describe the actual children.
fn field_for_array(field: &FieldRef, array: &ArrayRef) -> FieldRef {
    let data_type = array.data_type();
    if field.data_type() == data_type {
        field.clone()
    } else {
        Arc::new(field.as_ref().clone().with_data_type(data_type.clone()))
    }
}

// A view may reference the same bytes many times. Arrow's cast reserves space
// even for null descriptors and doesn't check the i32 limit before allocating.
// Use the checked length as the builder capacity and copy each value once.
fn offsets<T, V>(array: &GenericByteViewArray<V>, check_only: bool) -> Result<Option<ArrayRef>>
where
    T: ByteArrayType<Offset = i32>,
    V: ByteViewType<Native = T::Native>,
{
    let bytes = array.total_bytes_len();
    if bytes > i32::MAX as usize {
        return Err(Error::invalid_input(format!(
            "{} needs {bytes} value bytes, exceeding the 32-bit offset limit",
            array.data_type()
        )));
    }
    if check_only {
        return Ok(None);
    }
    let mut builder = GenericByteBuilder::<T>::with_capacity(array.len(), bytes);
    builder.extend(array.iter());
    Ok(Some(Arc::new(builder.finish())))
}

fn list_values<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    item: &FieldRef,
    before_freeze: bool,
) -> Result<Option<GenericListArray<O>>> {
    // Arrow list slices retain the entire child, including unrelated views.
    let Some(values) = convert(&list.trimmed_values(), item, before_freeze)? else {
        return Ok(None);
    };
    Ok(Some(GenericListArray::try_new(
        field_for_array(item, &values),
        list.trimmed_offsets(),
        values,
        list.nulls().cloned(),
    )?))
}

// Only the Blob validator needs offsets before admission. Other views
// still have to pass the size check before the active generation can freeze.
fn convert(array: &ArrayRef, field: &FieldRef, before_freeze: bool) -> Result<Option<ArrayRef>> {
    let target = field.data_type();
    if array.data_type() == target {
        return Ok(None);
    }
    let nulls = array.nulls().cloned();
    let result: ArrayRef = match target {
        DataType::Utf8 => return offsets::<Utf8Type, _>(array.as_string_view(), before_freeze),
        DataType::Binary => return offsets::<BinaryType, _>(array.as_binary_view(), before_freeze),
        DataType::Struct(fields) => {
            let input = array.as_struct();
            let defer = before_freeze && !field.is_blob_v2();
            let mut columns = None;
            let mut partial = None;
            for (i, (child, column)) in fields.iter().zip(input.columns()).enumerate() {
                if let Some(converted) = convert(column, child, defer)? {
                    if defer {
                        partial.get_or_insert_with(|| input.fields().to_vec())[i] =
                            field_for_array(child, &converted);
                    }
                    columns.get_or_insert_with(|| input.columns().to_vec())[i] = converted;
                }
            }
            let Some(columns) = columns else {
                return Ok(None);
            };
            let fields = partial.map(Into::into).unwrap_or_else(|| fields.clone());
            Arc::new(StructArray::try_new(fields, columns, nulls)?)
        }
        DataType::List(item) => {
            return Ok(list_values(array.as_list::<i32>(), item, before_freeze)?
                .map(|a| Arc::new(a) as ArrayRef));
        }
        DataType::LargeList(item) => {
            return Ok(list_values(array.as_list::<i64>(), item, before_freeze)?
                .map(|a| Arc::new(a) as ArrayRef));
        }
        DataType::Map(item, sorted) => {
            let list = ListArray::from(array.as_map().clone());
            let Some(list) = list_values(&list, item, before_freeze)? else {
                return Ok(None);
            };
            Arc::new(MapArray::try_new(
                field_for_array(item, list.values()),
                list.offsets().clone(),
                list.values().as_struct().clone(),
                nulls,
                *sorted,
            )?)
        }
        DataType::FixedSizeList(item, size) => {
            let Some(values) = convert(array.as_fixed_size_list().values(), item, before_freeze)?
            else {
                return Ok(None);
            };
            Arc::new(FixedSizeListArray::try_new_with_length(
                field_for_array(item, &values),
                *size,
                values,
                nulls,
                array.len(),
            )?)
        }
        _ => {
            return Err(Error::invalid_input(format!(
                "cannot convert {} to {target}",
                array.data_type()
            )));
        }
    };
    Ok(Some(result))
}

pub(super) fn materialize(
    batch: &mut RecordBatch,
    target: &Schema,
    i: usize,
    before_freeze: bool,
) -> Result<()> {
    let mut columns = None;
    let mut fields = None;
    for (col, (column, field)) in batch.columns().iter().zip(target.fields()).enumerate() {
        if let Some(array) = convert(column, field, before_freeze).map_err(|e| {
            Error::invalid_input(format!("batch {i} column '{}': {e}", field.name()))
        })? {
            let input = &batch.schema_ref().fields()[col];
            fields.get_or_insert_with(|| batch.schema_ref().fields().to_vec())[col] =
                field_for_array(input, &array);
            columns.get_or_insert_with(|| batch.columns().to_vec())[col] = array;
        }
    }
    if let (Some(fields), Some(columns)) = (fields, columns) {
        let schema = Schema::new_with_metadata(fields, batch.schema_ref().metadata().clone());
        *batch = RecordBatch::try_new(Arc::new(schema), columns)?;
    }
    Ok(())
}
