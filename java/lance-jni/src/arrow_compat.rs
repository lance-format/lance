// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Arrow types that Arrow Java cannot exchange over the C Data Interface.
//!
//! Arrow Java (18.x, 19.x) has no vector for 32 or 64-bit decimals: it imports
//! `Decimal(p, s, 32)` and `Decimal(p, s, 64)` into a 16-byte `DecimalVector`
//! while the producer's buffer holds 4 or 8 bytes per value. Data that crosses
//! the boundary is therefore widened to `Decimal128` on the way to Java and
//! rejected on the way in. Schemas alone carry no buffers and pass unchanged.
//!
//! Supported writes into existing Decimal32 or Decimal64 values, top-level or
//! inside structs, lists and maps, accept `Decimal128` data and cast it to the
//! stored type. See [`narrow_reader_for_lance`].
//!
//! TODO(<https://github.com/lance-format/lance/issues/11681>): drop the widening and
//! the narrowing once Arrow Java supports these widths
//! (<https://github.com/apache/arrow-java/issues/1228>).

use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BooleanBufferBuilder, FixedSizeListArray, GenericListArray, LargeListArray,
    ListArray, MapArray, OffsetSizeTrait, PrimitiveArray, StructArray, make_array,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::compute::{CastOptions, cast, cast_with_options};
use arrow::ipc::convert::{fb_to_schema, try_schema_from_ipc_buffer};
use arrow::ipc::reader::{FileReader, StreamReader};
use arrow::ipc::writer::{FileWriter, StreamWriter};
use arrow::ipc::{Block, Footer, Message, MessageHeader, root_as_footer, root_as_message};
use arrow::record_batch::{RecordBatchIterator, RecordBatchReader};
use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::Decimal128Type;
use arrow_schema::{
    ArrowError, DECIMAL128_MAX_PRECISION, DataType, Field, FieldRef, Fields, Schema, SchemaRef,
};
use futures::StreamExt;
use futures::stream::BoxStream;
use jni::JNIEnv;
use jni::objects::JObject;
use lance::Error as LanceError;
use lance::datatypes::LogicalType;
use lance_io::stream::{RecordBatchStream, RecordBatchStreamAdapter};

use crate::error::{Error, Result};
use crate::ffi::JNIEnvExt;
use crate::traits::import_vec_from_method;

/// The type `source` is cast to so its Decimal128 values match the Decimal32 or
/// Decimal64 values of `target`, or `None` when nothing changes.
///
/// Decimals may sit inside structs, lists, large lists, fixed-size lists and maps of
/// the same kind in both types. Struct children are matched by name, and the result
/// keeps the source's child order, names, nullability and metadata. The scales must
/// be equal. A cast would round silently when the scale shrinks, so a scale mismatch
/// is left to the write to reject as a schema mismatch.
fn narrowed_type_for_lance(source: &DataType, target: &DataType) -> Option<DataType> {
    let narrowed_field = |source: &FieldRef, target: &FieldRef| {
        narrowed_type_for_lance(source.data_type(), target.data_type())
            .map(|data_type| Arc::new(source.as_ref().clone().with_data_type(data_type)))
    };
    match (source, target) {
        (DataType::Decimal128(_, source_scale), DataType::Decimal32(_, target_scale))
        | (DataType::Decimal128(_, source_scale), DataType::Decimal64(_, target_scale))
            if source_scale == target_scale =>
        {
            Some(target.clone())
        }
        (DataType::Struct(source_fields), DataType::Struct(target_fields)) => {
            let mut changed = false;
            let fields: Vec<FieldRef> = source_fields
                .iter()
                .map(|source| {
                    let target = target_fields.iter().find(|t| t.name() == source.name());
                    match target.and_then(|target| narrowed_field(source, target)) {
                        Some(field) => {
                            changed = true;
                            field
                        }
                        None => source.clone(),
                    }
                })
                .collect();
            changed.then(|| DataType::Struct(fields.into()))
        }
        (DataType::List(source), DataType::List(target)) => {
            narrowed_field(source, target).map(DataType::List)
        }
        (DataType::LargeList(source), DataType::LargeList(target)) => {
            narrowed_field(source, target).map(DataType::LargeList)
        }
        (DataType::FixedSizeList(source, size), DataType::FixedSizeList(target, target_size))
            if size == target_size =>
        {
            narrowed_field(source, target).map(|item| DataType::FixedSizeList(item, *size))
        }
        (DataType::Map(source, sorted), DataType::Map(target, _)) => {
            narrowed_field(source, target).map(|entries| DataType::Map(entries, *sorted))
        }
        _ => None,
    }
}

/// `source` with its Decimal128 values retyped to the Decimal32/Decimal64 values of
/// the field of the same name in `target` (see [`narrowed_type_for_lance`]), or `None`
/// when no field changes. Field order, nullability and metadata stay those of
/// `source`, which may cover only some of `target`'s columns in any order.
fn narrowed_schema_for_lance(source: &Schema, target: &Schema) -> Option<SchemaRef> {
    if !target
        .fields()
        .iter()
        .any(|field| find_narrow_decimal(field.data_type()).is_some())
    {
        return None;
    }
    let mut target_fields = HashMap::with_capacity(target.fields().len());
    for field in target.fields() {
        target_fields
            .entry(field.name())
            .or_insert(field.data_type());
    }
    let mut changed = false;
    let fields: Vec<FieldRef> = source
        .fields()
        .iter()
        .map(|field| {
            let target_type = target_fields
                .get(field.name())
                .and_then(|target_type| narrowed_type_for_lance(field.data_type(), target_type));
            match target_type {
                Some(data_type) => {
                    changed = true;
                    Arc::new(field.as_ref().clone().with_data_type(data_type))
                }
                None => field.clone(),
            }
        })
        .collect();
    changed.then(|| Arc::new(Schema::new_with_metadata(fields, source.metadata().clone())))
}

/// The type Java receives for `data_type`, or `None` when it needs no change.
fn widened_type(data_type: &DataType) -> Option<DataType> {
    let widen_field = |field: &FieldRef| {
        widened_type(field.data_type())
            .map(|dt| Arc::new(field.as_ref().clone().with_data_type(dt)))
    };
    match data_type {
        DataType::Decimal32(precision, scale) | DataType::Decimal64(precision, scale) => {
            Some(DataType::Decimal128(*precision, *scale))
        }
        DataType::List(item) => widen_field(item).map(DataType::List),
        DataType::LargeList(item) => widen_field(item).map(DataType::LargeList),
        DataType::FixedSizeList(item, size) => {
            widen_field(item).map(|item| DataType::FixedSizeList(item, *size))
        }
        DataType::Map(entries, sorted) => widen_field(entries).map(|e| DataType::Map(e, *sorted)),
        DataType::Struct(fields) => {
            if !fields.iter().any(|f| widened_type(f.data_type()).is_some()) {
                return None;
            }
            Some(DataType::Struct(
                fields
                    .iter()
                    .map(|f| widen_field(f).unwrap_or_else(|| f.clone()))
                    .collect(),
            ))
        }
        DataType::Dictionary(key, value) => {
            widened_type(value).map(|value| DataType::Dictionary(key.clone(), Box::new(value)))
        }
        DataType::ListView(item) => widen_field(item).map(DataType::ListView),
        DataType::LargeListView(item) => widen_field(item).map(DataType::LargeListView),
        DataType::RunEndEncoded(run_ends, values) => {
            widen_field(values).map(|values| DataType::RunEndEncoded(run_ends.clone(), values))
        }
        // arrow-cast cannot cast to a union, so a union holding a narrow decimal fails
        // with an error instead of reaching Java unwidened.
        DataType::Union(fields, mode) => {
            if !fields
                .iter()
                .any(|(_, f)| widened_type(f.data_type()).is_some())
            {
                return None;
            }
            Some(DataType::Union(
                fields
                    .iter()
                    .map(|(id, f)| (id, widen_field(f).unwrap_or_else(|| f.clone())))
                    .collect(),
                *mode,
            ))
        }
        _ => None,
    }
}

/// The schema Java receives for data whose schema is `schema`, or `None` when
/// no field needs widening.
pub(crate) fn widened_schema(schema: &Schema) -> Option<SchemaRef> {
    if !schema
        .fields()
        .iter()
        .any(|f| widened_type(f.data_type()).is_some())
    {
        return None;
    }
    let fields: Vec<Field> = schema
        .fields()
        .iter()
        .map(|f| match widened_type(f.data_type()) {
            Some(dt) => f.as_ref().clone().with_data_type(dt),
            None => f.as_ref().clone(),
        })
        .collect();
    Some(Arc::new(Schema::new_with_metadata(
        fields,
        schema.metadata().clone(),
    )))
}

fn widen_batch(
    batch: RecordBatch,
    target: &SchemaRef,
) -> std::result::Result<RecordBatch, ArrowError> {
    if batch.num_columns() != target.fields().len() {
        return Err(ArrowError::SchemaError(format!(
            "A batch with {} columns does not match its schema with {} fields",
            batch.num_columns(),
            target.fields().len()
        )));
    }
    let columns = batch
        .columns()
        .iter()
        .zip(target.fields())
        .map(|(column, field)| {
            if column.data_type() == field.data_type() {
                Ok(column.clone())
            } else {
                cast(column, field.data_type()).map_err(|err| {
                    let reason = match err {
                        ArrowError::CastError(reason) => reason,
                        other => other.to_string(),
                    };
                    ArrowError::CastError(format!(
                        "Column '{}' cannot be widened to {} for Arrow Java: {reason}",
                        field.name(),
                        field.data_type()
                    ))
                })
            }
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    RecordBatch::try_new(target.clone(), columns)
}

/// Restore decimal widths for writes and aggregate states. Reject values outside the
/// target precision instead of turning them into nulls.
fn narrow_batch_for_lance(
    batch: RecordBatch,
    schema: &SchemaRef,
) -> std::result::Result<RecordBatch, ArrowError> {
    if batch.num_columns() != schema.fields().len() {
        return Err(ArrowError::SchemaError(format!(
            "A batch with {} columns does not match its schema with {} fields",
            batch.num_columns(),
            schema.fields().len()
        )));
    }
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(column, field)| narrow_column(column, field.data_type(), field.name()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    RecordBatch::try_new(schema.clone(), columns)
}

fn narrow_column(
    column: &ArrayRef,
    target: &DataType,
    path: &str,
) -> std::result::Result<ArrayRef, ArrowError> {
    narrow_visible_column(column, target, path, None)
}

/// [`narrow_column`] for a column whose slots outside `visible` are hidden by an
/// ancestor: a null struct or list entry, or a list value no entry refers to. Hidden
/// values are not checked against the target precision and are written as zero, which
/// fits every precision; Lance drops or masks them on write. `None` means every slot
/// is visible.
fn narrow_visible_column(
    column: &ArrayRef,
    target: &DataType,
    path: &str,
    visible: Option<&NullBuffer>,
) -> std::result::Result<ArrayRef, ArrowError> {
    if column.data_type() == target {
        return Ok(column.clone());
    }
    if matches!(column.data_type(), DataType::Decimal128(..))
        && narrowed_type_for_lance(column.data_type(), target).is_some()
    {
        return narrow_decimal(
            column.as_primitive::<Decimal128Type>(),
            target,
            path,
            visible,
        );
    }
    let visible = NullBuffer::union(column.nulls(), visible);
    let child_path = |name: &str| format!("{path}.{name}");
    match (column.data_type(), target) {
        (DataType::Struct(_), DataType::Struct(fields)) if same_struct_shape(column, fields) => {
            let array = column.as_struct();
            let children = array
                .columns()
                .iter()
                .zip(fields)
                .map(|(child, field)| {
                    narrow_visible_column(
                        child,
                        field.data_type(),
                        &child_path(field.name()),
                        visible.as_ref(),
                    )
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            return Ok(Arc::new(StructArray::try_new(
                fields.clone(),
                children,
                array.nulls().cloned(),
            )?));
        }
        (DataType::List(_), DataType::List(item)) => {
            let array = column.as_list::<i32>();
            let values = narrow_list_values(array, item, path, visible.as_ref())?;
            return Ok(Arc::new(ListArray::try_new(
                item.clone(),
                array.offsets().clone(),
                values,
                array.nulls().cloned(),
            )?));
        }
        (DataType::LargeList(_), DataType::LargeList(item)) => {
            let array = column.as_list::<i64>();
            let values = narrow_list_values(array, item, path, visible.as_ref())?;
            return Ok(Arc::new(LargeListArray::try_new(
                item.clone(),
                array.offsets().clone(),
                values,
                array.nulls().cloned(),
            )?));
        }
        (DataType::FixedSizeList(_, size), DataType::FixedSizeList(item, target_size))
            if size == target_size =>
        {
            let array = column.as_fixed_size_list();
            let value_visible = visible.map(|visible| {
                let size = *size as usize;
                NullBuffer::from_iter((0..array.values().len()).map(|i| visible.is_valid(i / size)))
            });
            let values = narrow_visible_column(
                array.values(),
                item.data_type(),
                &child_path(item.name()),
                value_visible.as_ref(),
            )?;
            // A size-0 list has no values to infer its length from.
            return Ok(Arc::new(FixedSizeListArray::try_new_with_length(
                item.clone(),
                *size,
                values,
                array.nulls().cloned(),
                array.len(),
            )?));
        }
        (DataType::Map(_, _), DataType::Map(entries, sorted)) => {
            let array = column.as_map();
            let entry_visible =
                visible_list_values(array.offsets(), array.entries().len(), visible.as_ref());
            let narrowed = narrow_visible_column(
                &(Arc::new(array.entries().clone()) as ArrayRef),
                entries.data_type(),
                &child_path(entries.name()),
                entry_visible.as_ref(),
            )?;
            return Ok(Arc::new(MapArray::try_new(
                entries.clone(),
                array.offsets().clone(),
                narrowed.as_struct().clone(),
                array.nulls().cloned(),
                *sorted,
            )?));
        }
        _ => {}
    }

    if widened_type(target).as_ref() != Some(column.data_type()) {
        return Err(ArrowError::SchemaError(format!(
            "Column '{path}' cannot be restored from {} to {target}",
            column.data_type()
        )));
    }
    // For aggregate states the declared fields already match the widened plan.
    // Preserve offsets, validity and dictionary keys, converting only the leaves.
    let data = column.to_data();
    let children = data
        .child_data()
        .iter()
        .enumerate()
        .map(|(i, child)| {
            let (child_type, name) = match target {
                DataType::List(f)
                | DataType::LargeList(f)
                | DataType::FixedSizeList(f, _)
                | DataType::ListView(f)
                | DataType::LargeListView(f)
                | DataType::Map(f, _) => (f.data_type(), f.name().as_str()),
                DataType::Struct(fields) => (fields[i].data_type(), fields[i].name().as_str()),
                DataType::Dictionary(_, values) => (values.as_ref(), "dictionary"),
                DataType::RunEndEncoded(ends, values) => {
                    let field = if i == 0 { ends } else { values };
                    (field.data_type(), field.name().as_str())
                }
                _ => {
                    return Err(ArrowError::SchemaError(format!(
                        "Column '{path}' cannot be restored from {} to {target}",
                        column.data_type()
                    )));
                }
            };
            narrow_column(
                &make_array(child.clone()),
                child_type,
                &format!("{path}.{name}"),
            )
            .map(|array| array.to_data())
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(make_array(
        data.into_builder()
            .data_type(target.clone())
            .child_data(children)
            .build()?,
    ))
}

/// Casts Decimal128 values to `target`, rejecting a visible value outside its
/// precision. The result keeps the source's validity.
fn narrow_decimal(
    decimal: &PrimitiveArray<Decimal128Type>,
    target: &DataType,
    path: &str,
    visible: Option<&NullBuffer>,
) -> std::result::Result<ArrayRef, ArrowError> {
    // Arrow trusts the declared precision when it fits the target and even casts
    // values behind nulls in that fast path. Retag the shared buffers, with hidden
    // slots marked null, so the checked cast visits only values a reader can see.
    let checked_nulls = NullBuffer::union(decimal.nulls(), visible);
    let checked = PrimitiveArray::<Decimal128Type>::new(decimal.values().clone(), checked_nulls)
        .with_precision_and_scale(DECIMAL128_MAX_PRECISION, decimal.scale())?;
    let narrowed = cast_with_options(
        &checked,
        target,
        &CastOptions {
            safe: false,
            ..Default::default()
        },
    )
    .map_err(|err| {
        ArrowError::from(LanceError::invalid_input(format!(
            "Column '{path}' cannot be narrowed from {} to {target} for Lance: {err}",
            decimal.data_type()
        )))
    })?;
    if visible.is_none() {
        return Ok(narrowed);
    }
    // The cast left hidden slots as zeros. Put back the source's own validity.
    Ok(make_array(
        narrowed
            .into_data()
            .into_builder()
            .nulls(decimal.nulls().cloned())
            .build()?,
    ))
}

/// Whether `column` is a struct whose children have `fields`' names in order.
fn same_struct_shape(column: &ArrayRef, fields: &Fields) -> bool {
    let DataType::Struct(source) = column.data_type() else {
        return false;
    };
    source.len() == fields.len()
        && source
            .iter()
            .zip(fields)
            .all(|(source, target)| source.name() == target.name())
}

fn narrow_list_values<O: OffsetSizeTrait>(
    array: &GenericListArray<O>,
    item: &FieldRef,
    path: &str,
    visible: Option<&NullBuffer>,
) -> std::result::Result<ArrayRef, ArrowError> {
    let values_visible = visible_list_values(array.offsets(), array.values().len(), visible);
    narrow_visible_column(
        array.values(),
        item.data_type(),
        &format!("{path}.{}", item.name()),
        values_visible.as_ref(),
    )
}

/// Which of a list's `values_len` values belong to a visible entry, or `None` when
/// all of them do.
fn visible_list_values<O: OffsetSizeTrait>(
    offsets: &OffsetBuffer<O>,
    values_len: usize,
    visible: Option<&NullBuffer>,
) -> Option<NullBuffer> {
    let first = offsets.first().map_or(0, |offset| offset.as_usize());
    let last = offsets.last().map_or(0, |offset| offset.as_usize());
    if visible.is_none() && first == 0 && last == values_len {
        return None;
    }
    let mut builder = BooleanBufferBuilder::new(values_len);
    builder.append_n(first, false);
    for (entry, window) in offsets.windows(2).enumerate() {
        let (start, end) = (window[0].as_usize(), window[1].as_usize());
        builder.append_n(end - start, visible.is_none_or(|v| v.is_valid(entry)));
    }
    builder.append_n(values_len - last, false);
    Some(NullBuffer::new(builder.finish()))
}

/// Only the coordinator's exact Java representation may be restored to native states.
/// Unlike ordinary writes, states can have duplicate names and nested decimal fields.
pub(crate) fn aggregate_input(
    reader: impl RecordBatchReader + Send + 'static,
    schema: SchemaRef,
) -> Result<impl RecordBatchReader + Send> {
    let actual = reader.schema();
    reject_java_narrow_decimals(&actual)?;
    let java_schema = widened_schema(&schema);
    let expected = java_schema.as_ref().unwrap_or(&schema);
    if actual.fields() != expected.fields() {
        return Err(Error::input_error(format!(
            "Aggregate split state schema mismatch: expected {expected}, got {actual}"
        )));
    }
    let target = schema.clone();
    let batches = reader.map(move |batch| {
        let batch = batch?;
        if batch.schema().fields() != actual.fields() {
            return Err(ArrowError::SchemaError(format!(
                "Aggregate split batch schema mismatch: expected {actual}, got {}",
                batch.schema()
            )));
        }
        if java_schema.is_some() {
            narrow_batch_for_lance(batch, &target)
        } else {
            Ok(batch)
        }
    });
    Ok(RecordBatchIterator::new(batches, schema))
}

/// Widens the stream's Decimal32/Decimal64 columns before it is exported to Java.
pub(crate) fn widen_stream_for_java(
    stream: impl RecordBatchStream + Unpin + 'static,
) -> RecordBatchStreamAdapter<BoxStream<'static, lance_core::Result<RecordBatch>>> {
    let source_schema = stream.schema();
    let Some(target) = widened_schema(&source_schema) else {
        return RecordBatchStreamAdapter::new(source_schema, stream.boxed());
    };
    let batch_schema = target.clone();
    RecordBatchStreamAdapter::new(
        target,
        stream
            .map(move |batch| {
                batch.and_then(|batch| widen_batch(batch, &batch_schema).map_err(Into::into))
            })
            .boxed(),
    )
}

struct WidenedReader {
    inner: Box<dyn RecordBatchReader + Send>,
    schema: SchemaRef,
}

impl Iterator for WidenedReader {
    type Item = std::result::Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner
            .next()
            .map(|batch| batch.and_then(|batch| widen_batch(batch, &self.schema)))
    }
}

impl RecordBatchReader for WidenedReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

struct NarrowedReader {
    inner: Box<dyn RecordBatchReader + Send>,
    schema: SchemaRef,
}

impl Iterator for NarrowedReader {
    type Item = std::result::Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner
            .next()
            .map(|batch| batch.and_then(|batch| narrow_batch_for_lance(batch, &self.schema)))
    }
}

impl RecordBatchReader for NarrowedReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// Prepares Java data for a write into the columns described by `target`.
///
/// A Decimal128 column that `target` stores as Decimal32 or Decimal64 is cast to
/// that type, and a value that does not fit its precision fails the write. Any
/// other column passes through. Data that itself declares a Decimal32 or Decimal64
/// field is rejected like [`reject_java_narrow_decimals`] does.
pub(crate) fn narrow_reader_for_lance(
    reader: Box<dyn RecordBatchReader + Send>,
    target: &Schema,
) -> Result<Box<dyn RecordBatchReader + Send>> {
    let source = reader.schema();
    reject_java_narrow_decimals(&source)?;
    Ok(match narrowed_schema_for_lance(&source, target) {
        Some(schema) => Box::new(NarrowedReader {
            inner: reader,
            schema,
        }),
        None => reader,
    })
}

/// [`narrow_reader_for_lance`] for a single batch, for writers that receive batches one
/// at a time.
pub(crate) fn narrow_batch_to_target(batch: RecordBatch, target: &Schema) -> Result<RecordBatch> {
    reject_java_narrow_decimals(batch.schema_ref())?;
    match narrowed_schema_for_lance(batch.schema_ref(), target) {
        Some(schema) => narrow_batch_for_lance(batch, &schema).map_err(narrowed_batch_error),
        None => Ok(batch),
    }
}

/// Converts an error from a batch [`narrow_reader_for_lance`] produced. A narrowing
/// overflow arrives as an `ExternalError` wrapping Lance `InvalidInput`, which is unwrapped
/// so Java gets `IllegalArgumentException`. Other Arrow errors keep their usual mapping.
pub(crate) fn narrowed_batch_error(err: ArrowError) -> Error {
    match err {
        ArrowError::ExternalError(_) => Error::from(LanceError::from(err)),
        other => Error::from(other),
    }
}

/// Validate explicit targets for new columns before consuming any batches.
pub(crate) fn prepare_new_columns_reader(
    env: &mut JNIEnv,
    reader: impl RecordBatchReader + Send + 'static,
    target_decimal_schema: &JObject,
    right_on: Option<&str>,
) -> Result<Box<dyn RecordBatchReader + Send>> {
    let source = reader.schema();
    reject_java_narrow_decimals(&source)?;
    if target_decimal_schema.is_null() {
        return Ok(Box::new(reader));
    }

    let mut names = HashSet::new();
    let fields = import_vec_from_method(env, target_decimal_schema, "getFields", |env, field| {
        let name = env.get_string_from_method(&field, "getName")?;
        if !names.insert(name.clone()) {
            return Err(Error::input_error(format!(
                "Target decimal column '{name}' is declared more than once"
            )));
        }
        if right_on == Some(name.as_str()) {
            return Err(Error::input_error(format!(
                "Target decimal column '{name}' is the right join key"
            )));
        }

        // Read the Java ints directly. Arrow Java formats Decimal C Data types
        // using the JVM's default formatting locale.
        let decimal = env
            .call_method(
                &field,
                "getType",
                "()Lorg/apache/arrow/vector/types/pojo/ArrowType;",
                &[],
            )?
            .l()?;
        let bits = env.call_method(&decimal, "getBitWidth", "()I", &[])?.i()?;
        let precision = env.call_method(&decimal, "getPrecision", "()I", &[])?.i()?;
        let scale = env.call_method(&decimal, "getScale", "()I", &[])?.i()?;
        let invalid_target = || {
            Error::input_error(format!(
                "Target decimal column '{name}' has invalid type Decimal{bits}({precision}, {scale})"
            ))
        };
        let target_type = match (bits, u8::try_from(precision), i8::try_from(scale)) {
            (32, Ok(precision), Ok(scale)) => DataType::Decimal32(precision, scale),
            (64, Ok(precision), Ok(scale)) => DataType::Decimal64(precision, scale),
            _ => return Err(invalid_target()),
        };
        LogicalType::try_from(&target_type).map_err(|err| {
            Error::input_error(format!(
                "Target decimal column '{name}' has invalid type {target_type}: {err}"
            ))
        })?;

        let mut matches = source.fields().iter().filter(|field| field.name() == &name);
        let source_field = matches.next().ok_or_else(|| {
            Error::input_error(format!(
                "Target decimal column '{name}' is missing from the input"
            ))
        })?;
        if matches.next().is_some() {
            return Err(Error::input_error(format!(
                "Target decimal column '{name}' matches more than one input field"
            )));
        }
        let source_type = source_field.data_type();
        if narrowed_type_for_lance(source_type, &target_type).is_none() {
            return Err(Error::input_error(format!(
                "Column '{name}' cannot be narrowed from {source_type} to {target_type}: expected Decimal128 with the same scale"
            )));
        }

        Ok(Field::new(name, target_type, true))
    })?;
    narrow_reader_for_lance(Box::new(reader), &Schema::new(fields))
}

/// Widens the reader's Decimal32/Decimal64 columns before it is exported to Java.
pub(crate) fn widen_reader_for_java(
    reader: Box<dyn RecordBatchReader + Send>,
) -> Box<dyn RecordBatchReader + Send> {
    match widened_schema(&reader.schema()) {
        Some(schema) => Box::new(WidenedReader {
            inner: reader,
            schema,
        }),
        None => reader,
    }
}

/// Widens a batch's Decimal32/Decimal64 columns before it is serialized for Java.
pub(crate) fn widen_batch_for_java(batch: RecordBatch) -> Result<RecordBatch> {
    match widened_schema(&batch.schema()) {
        Some(schema) => Ok(widen_batch(batch, &schema)?),
        None => Ok(batch),
    }
}

/// Whether `schema` has a Decimal128 value at any depth that [`narrow_reader_for_lance`]
/// could narrow, so a write needs the target schema.
pub(crate) fn has_narrowable_decimal(schema: &Schema) -> bool {
    fn in_type(data_type: &DataType) -> bool {
        match data_type {
            DataType::Decimal128(..) => true,
            DataType::Struct(fields) => fields.iter().any(|f| in_type(f.data_type())),
            DataType::List(item)
            | DataType::LargeList(item)
            | DataType::FixedSizeList(item, _)
            | DataType::Map(item, _) => in_type(item.data_type()),
            _ => false,
        }
    }
    schema.fields().iter().any(|f| in_type(f.data_type()))
}

/// The path below `data_type` and the type of its first Decimal32 or Decimal64.
fn find_narrow_decimal(data_type: &DataType) -> Option<(Vec<String>, DataType)> {
    let in_field = |field: &Field| {
        find_narrow_decimal(field.data_type()).map(|(mut path, found)| {
            path.insert(0, field.name().clone());
            (path, found)
        })
    };
    match data_type {
        DataType::Decimal32(_, _) | DataType::Decimal64(_, _) => {
            Some((Vec::new(), data_type.clone()))
        }
        DataType::List(item)
        | DataType::LargeList(item)
        | DataType::ListView(item)
        | DataType::LargeListView(item)
        | DataType::FixedSizeList(item, _)
        | DataType::Map(item, _) => in_field(item),
        DataType::Struct(fields) => fields.iter().find_map(|f| in_field(f)),
        DataType::Union(fields, _) => fields.iter().find_map(|(_, f)| in_field(f)),
        DataType::RunEndEncoded(_, values) => in_field(values),
        DataType::Dictionary(_, value) => find_narrow_decimal(value),
        _ => None,
    }
}

fn narrow_decimal_message(column: &str, nested: &[String], data_type: &DataType) -> String {
    let path = std::iter::once(column)
        .chain(nested.iter().map(String::as_str))
        .collect::<Vec<_>>()
        .join(".");
    format!(
        "Column '{path}' has type {data_type}, which Arrow Java cannot pass to Lance; use \
         Decimal128 columns when writing from Java \
         (https://github.com/lance-format/lance/issues/11681)"
    )
}

/// Why Arrow Java data with this schema would hold wrong values, or `None` if it
/// declares no Decimal32 or Decimal64 field.
pub(crate) fn java_narrow_decimal_message(schema: &Schema) -> Option<String> {
    schema.fields().iter().find_map(|field| {
        find_narrow_decimal(field.data_type())
            .map(|(nested, found)| narrow_decimal_message(field.name(), &nested, &found))
    })
}

/// Rejects data from Java that declares a Decimal32 or Decimal64 field: Arrow
/// Java fills such a buffer with 16-byte values, so the values would be wrong.
pub(crate) fn reject_java_narrow_decimals(schema: &Schema) -> Result<()> {
    match java_narrow_decimal_message(schema) {
        Some(message) => Err(Error::unsupported_error(message)),
        None => Ok(()),
    }
}

/// [`reject_java_narrow_decimals`] for one imported array, which is a struct for a batch.
pub(crate) fn reject_java_narrow_decimals_in_type(data_type: &DataType) -> Result<()> {
    match data_type {
        DataType::Struct(fields) => reject_java_narrow_decimals(&Schema::new(fields.clone())),
        other => match find_narrow_decimal(other) {
            Some((nested, found)) => Err(Error::unsupported_error(narrow_decimal_message(
                "value", &nested, &found,
            ))),
            None => Ok(()),
        },
    }
}

const ARROW_FILE_MAGIC: &[u8] = b"ARROW1";
/// The magic and padding that start an Arrow IPC file.
const ARROW_FILE_HEADER_LEN: usize = 8;
/// The footer length and magic that end an Arrow IPC file.
const ARROW_FILE_TRAILER_LEN: usize = 10;
/// The first half of the marker that precedes a message's metadata length.
const ARROW_CONTINUATION_MARKER: u32 = u32::MAX;

/// Why Arrow IPC bytes cannot be widened.
const IPC_LENGTHS_BEYOND_BYTES: &str = "declares lengths beyond its bytes";
const IPC_MESSAGE_UNREADABLE: &str = "contains a message that cannot be read";
const IPC_COMPRESSION_UNSUPPORTED: &str = "uses compression, which is not supported";

/// The footer of Arrow IPC file bytes, or `None` unless the footer, every block it lists,
/// and all blocks together fit in `bytes`. arrow-ipc's `FileReader` allocates the lengths
/// a footer claims before reading them, and a failed allocation aborts the process; a
/// footer that lists the same small block many times would also be written out that many
/// times.
fn ipc_file_footer(bytes: &[u8]) -> Option<Footer<'_>> {
    let trailer = bytes.len().checked_sub(ARROW_FILE_TRAILER_LEN)?;
    if trailer < ARROW_FILE_HEADER_LEN || !bytes.ends_with(ARROW_FILE_MAGIC) {
        return None;
    }
    let footer_len = i32::from_le_bytes(bytes[trailer..trailer + 4].try_into().ok()?);
    let footer_start = trailer
        .checked_sub(usize::try_from(footer_len).ok()?)
        .filter(|start| *start >= ARROW_FILE_HEADER_LEN)?;
    let footer = root_as_footer(&bytes[footer_start..trailer]).ok()?;

    let mut listed = 0usize;
    let mut add_block = |block: &Block| -> Option<()> {
        let offset = usize::try_from(block.offset()).ok()?;
        let meta = usize::try_from(block.metaDataLength()).ok()?;
        let body = usize::try_from(block.bodyLength()).ok()?;
        if offset.checked_add(meta)?.checked_add(body)? > footer_start {
            return None;
        }
        listed = listed.checked_add(meta)?.checked_add(body)?;
        Some(())
    };
    let blocks_fit = footer
        .dictionaries()
        .is_none_or(|blocks| blocks.iter().all(|b| add_block(b).is_some()))
        && footer
            .recordBatches()
            .is_none_or(|blocks| blocks.iter().all(|b| add_block(b).is_some()));
    // A well-formed file lays its blocks out one after another in front of the footer, so
    // their total cannot exceed that region; more means blocks repeat or overlap.
    (blocks_fit && listed <= footer_start).then_some(footer)
}

/// The message a file block holds, parsed from the same bytes `FileReader` parses it from:
/// `read_block` reads metadata and body together and `parse_message` verifies the message
/// over all of them, so a message may extend past `metaDataLength`. `None` if the block
/// does not hold a readable message.
fn block_message<'a>(bytes: &'a [u8], block: &Block) -> Option<Message<'a>> {
    let offset = usize::try_from(block.offset()).ok()?;
    let meta_len = usize::try_from(block.metaDataLength()).ok()?;
    let body_len = usize::try_from(block.bodyLength()).ok()?;
    let end = offset.checked_add(meta_len)?.checked_add(body_len)?;
    let block_bytes = bytes.get(offset..end)?;
    let message = if block_bytes.starts_with(&ARROW_CONTINUATION_MARKER.to_le_bytes()) {
        block_bytes.get(8..)?
    } else {
        block_bytes.get(4..)?
    };
    root_as_message(message).ok()
}

/// Whether a message's body is compressed.
fn uses_compression(message: &Message<'_>) -> bool {
    match message.header_type() {
        MessageHeader::RecordBatch => message
            .header_as_record_batch()
            .is_some_and(|batch| batch.compression().is_some()),
        MessageHeader::DictionaryBatch => message
            .header_as_dictionary_batch()
            .and_then(|batch| batch.data())
            .is_some_and(|batch| batch.compression().is_some()),
        _ => false,
    }
}

/// Rejects a file whose messages use compression: arrow-ipc reads the decompressed length
/// from inside each compressed buffer and allocates it before decoding, so the lengths
/// `ipc_file_footer` checks cannot bound it. Lance's own writers never compress.
fn check_ipc_file_compression(
    bytes: &[u8],
    footer: &Footer<'_>,
) -> std::result::Result<(), &'static str> {
    for blocks in [footer.dictionaries(), footer.recordBatches()]
        .into_iter()
        .flatten()
    {
        for block in blocks.iter() {
            let Some(message) = block_message(bytes, block) else {
                // `FileReader` parses the same bytes and fails here too; a block it cannot
                // read must not pass as uncompressed.
                return Err(IPC_MESSAGE_UNREADABLE);
            };
            if uses_compression(&message) {
                return Err(IPC_COMPRESSION_UNSUPPORTED);
            }
        }
    }
    Ok(())
}

/// Whether every length an Arrow IPC stream declares fits in `bytes`, and no message uses
/// compression. arrow-ipc's `StreamReader` allocates a declared length before reading it,
/// and the decompressed length inside a compressed buffer is not a framing length, so it
/// has to be rejected rather than checked.
fn check_ipc_stream(bytes: &[u8]) -> std::result::Result<(), &'static str> {
    let mut rest = bytes;
    loop {
        // A stream may end right after its last body: `StreamReader` treats a length
        // prefix it cannot read as the end.
        let Some((header, tail)) = rest.split_at_checked(4) else {
            return Ok(());
        };
        let first = u32::from_le_bytes(header.try_into().expect("4 bytes"));
        let (meta_len, tail) = if first == ARROW_CONTINUATION_MARKER {
            // A marker without the length that follows it is an error, not the end.
            let Some((header, tail)) = tail.split_at_checked(4) else {
                return Err(IPC_LENGTHS_BEYOND_BYTES);
            };
            (
                i32::from_le_bytes(header.try_into().expect("4 bytes")),
                tail,
            )
        } else {
            (first as i32, tail)
        };
        if meta_len == 0 {
            return Ok(());
        }
        let Ok(meta_len) = usize::try_from(meta_len) else {
            return Err(IPC_LENGTHS_BEYOND_BYTES);
        };
        let Some((meta, tail)) = tail.split_at_checked(meta_len) else {
            return Err(IPC_LENGTHS_BEYOND_BYTES);
        };
        let Ok(message) = root_as_message(meta) else {
            return Err(IPC_MESSAGE_UNREADABLE);
        };
        if uses_compression(&message) {
            return Err(IPC_COMPRESSION_UNSUPPORTED);
        }
        let Ok(body_len) = usize::try_from(message.bodyLength()) else {
            return Err(IPC_LENGTHS_BEYOND_BYTES);
        };
        let Some((_, tail)) = tail.split_at_checked(body_len) else {
            return Err(IPC_LENGTHS_BEYOND_BYTES);
        };
        rest = tail;
    }
}

/// The schema of Arrow IPC file or stream bytes, or `None` if they parse as neither.
/// Only lengths that fit in `bytes` are read.
pub(crate) fn ipc_schema(bytes: &[u8]) -> Option<SchemaRef> {
    // arrow-ipc unwraps optional flatbuffer fields while decoding a schema, and these bytes
    // can come from a REST server; a panic must not cross the JNI boundary.
    std::panic::catch_unwind(|| {
        if bytes.starts_with(ARROW_FILE_MAGIC) {
            let schema = ipc_file_footer(bytes)?.schema()?;
            Some(Arc::new(fb_to_schema(schema)))
        } else {
            try_schema_from_ipc_buffer(bytes).ok().map(Arc::new)
        }
    })
    .ok()
    .flatten()
}

/// Widens the Decimal32/Decimal64 columns of Arrow IPC bytes handed to Java, keeping
/// the file or stream format. `None` means the bytes go to Java unchanged, including
/// bytes whose schema cannot be decoded, which Java then reports.
pub(crate) fn widen_ipc_for_java(bytes: &[u8]) -> std::result::Result<Option<Vec<u8>>, ArrowError> {
    let Some(target) = ipc_schema(bytes).and_then(|schema| widened_schema(&schema)) else {
        return Ok(None);
    };
    std::panic::catch_unwind(|| rewrite_ipc(bytes, &target)).unwrap_or_else(|panic| {
        let reason = panic
            .downcast_ref::<&str>()
            .map(|reason| reason.to_string())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        Err(ArrowError::IpcError(format!(
            "Arrow IPC data with Decimal32/Decimal64 columns could not be decoded: {reason}"
        )))
    })
}

/// Decodes `bytes` and re-encodes them in the same format with `target`'s types. The file
/// or stream framing is checked first, so arrow-ipc's readers only allocate framing
/// lengths the input holds; compressed messages are rejected because their decompressed
/// length lives inside the body.
fn rewrite_ipc(
    bytes: &[u8],
    target: &SchemaRef,
) -> std::result::Result<Option<Vec<u8>>, ArrowError> {
    fn failure(bytes: &[u8], reason: &str) -> ArrowError {
        ArrowError::IpcError(format!(
            "Arrow IPC data with Decimal32/Decimal64 columns {reason} ({} bytes)",
            bytes.len()
        ))
    }
    let mut widened = Vec::with_capacity(bytes.len());
    if bytes.starts_with(ARROW_FILE_MAGIC) {
        let footer =
            ipc_file_footer(bytes).ok_or_else(|| failure(bytes, IPC_LENGTHS_BEYOND_BYTES))?;
        check_ipc_file_compression(bytes, &footer).map_err(|reason| failure(bytes, reason))?;
        let reader = FileReader::try_new(Cursor::new(bytes), None)?;
        let mut writer = FileWriter::try_new(&mut widened, target)?;
        for batch in reader {
            writer.write(&widen_batch(batch?, target)?)?;
        }
        writer.finish()?;
    } else {
        check_ipc_stream(bytes).map_err(|reason| failure(bytes, reason))?;
        let reader = StreamReader::try_new(Cursor::new(bytes), None)?;
        let mut writer = StreamWriter::try_new(&mut widened, target)?;
        for batch in reader {
            writer.write(&widen_batch(batch?, target)?)?;
        }
        writer.finish()?;
    }
    Ok(Some(widened))
}

/// [`reject_java_narrow_decimals`] for an Arrow IPC stream from Java, the format the
/// namespaces accept. Only a schema message that fits in `bytes` is read; anything else
/// is left to the namespace, which reports its own error.
pub(crate) fn reject_java_narrow_decimals_in_ipc(bytes: &[u8]) -> Result<()> {
    // arrow-ipc unwraps optional flatbuffer fields while decoding a schema, and a panic
    // must not cross the JNI boundary.
    match std::panic::catch_unwind(|| try_schema_from_ipc_buffer(bytes)) {
        Ok(Ok(schema)) => reject_java_narrow_decimals(&schema),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::buffer::NullBuffer;
    use arrow::buffer::OffsetBuffer;
    use arrow::ipc::CompressionType;
    use arrow::ipc::reader::StreamReader;
    use arrow::ipc::writer::IpcWriteOptions;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Decimal32Type, Int32Type};
    use arrow_array::{
        Array, ArrayRef, Decimal32Array, Decimal64Array, Decimal128Array, DictionaryArray,
        FixedSizeListArray, Int32Array, LargeListArray, ListArray, MapArray, RecordBatchIterator,
        StructArray, UInt64Array, record_batch,
    };
    use futures::TryStreamExt;

    /// Tracks this thread's largest single allocation so tests can assert that reading a
    /// schema does not allocate the length a header claims.
    struct LargestAllocation;

    thread_local! {
        static LARGEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    // SAFETY: forwards every call to `System`; only records sizes.
    unsafe impl std::alloc::GlobalAlloc for LargestAllocation {
        unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
            LARGEST.with(|largest| largest.set(largest.get().max(layout.size())));
            // SAFETY: same contract as the caller's.
            unsafe { std::alloc::System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
            LARGEST.with(|largest| largest.set(largest.get().max(layout.size())));
            // SAFETY: same contract as the caller's.
            unsafe { std::alloc::System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(
            &self,
            ptr: *mut u8,
            layout: std::alloc::Layout,
            new_size: usize,
        ) -> *mut u8 {
            LARGEST.with(|largest| largest.set(largest.get().max(new_size)));
            // SAFETY: same contract as the caller's.
            unsafe { std::alloc::System.realloc(ptr, layout, new_size) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
            // SAFETY: same contract as the caller's.
            unsafe { std::alloc::System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: LargestAllocation = LargestAllocation;

    fn largest_allocation(f: impl FnOnce()) -> usize {
        LARGEST.with(|largest| largest.set(0));
        f();
        LARGEST.with(|largest| largest.get())
    }

    fn decimal_batch() -> RecordBatch {
        let d32 = Decimal32Array::from(vec![Some(100), None, Some(-250)])
            .with_precision_and_scale(9, 2)
            .unwrap();
        let d64 = Decimal64Array::from(vec![Some(1), Some(2), Some(3)])
            .with_precision_and_scale(18, 0)
            .unwrap();
        RecordBatch::try_from_iter([
            ("i", Arc::new(Int32Array::from(vec![1, 2, 3])) as _),
            ("d32", Arc::new(d32) as _),
            ("d64", Arc::new(d64) as _),
        ])
        .unwrap()
    }

    #[test]
    fn widens_narrow_decimals_and_keeps_other_columns() {
        let widened = widen_batch_for_java(decimal_batch()).unwrap();
        assert_eq!(widened.schema().field(0).data_type(), &DataType::Int32);
        assert_eq!(
            widened.schema().field(1).data_type(),
            &DataType::Decimal128(9, 2)
        );
        assert_eq!(
            widened.schema().field(2).data_type(),
            &DataType::Decimal128(18, 0)
        );
        let d32 = widened.column(1).as_primitive::<Decimal128Type>();
        assert_eq!(d32.value(0), 100);
        assert!(d32.is_null(1));
        assert_eq!(d32.value(2), -250);
    }

    #[test]
    fn widens_nested_narrow_decimals() {
        let item = Arc::new(Field::new("item", DataType::Decimal32(9, 2), true));
        let schema = Schema::new(vec![
            Field::new("fsl", DataType::FixedSizeList(item.clone(), 2), true),
            Field::new("list", DataType::List(item), true),
            Field::new(
                "s",
                DataType::Struct(vec![Field::new("d", DataType::Decimal64(18, 2), true)].into()),
                true,
            ),
        ]);
        let widened = widened_schema(&schema).unwrap();
        let wide_item = Arc::new(Field::new("item", DataType::Decimal128(9, 2), true));
        assert_eq!(
            widened.field(0).data_type(),
            &DataType::FixedSizeList(wide_item.clone(), 2)
        );
        assert_eq!(widened.field(1).data_type(), &DataType::List(wide_item));
        assert_eq!(
            widened.field(2).data_type(),
            &DataType::Struct(vec![Field::new("d", DataType::Decimal128(18, 2), true)].into())
        );
    }

    #[test]
    fn widens_nested_narrow_decimal_values() {
        let values = Decimal32Array::from(vec![Some(100), Some(200), None, Some(-300)])
            .with_precision_and_scale(9, 2)
            .unwrap();
        let item = Arc::new(Field::new("item", DataType::Decimal32(9, 2), true));
        let list = arrow_array::ListArray::new(
            item,
            arrow::buffer::OffsetBuffer::from_lengths([1, 1, 1, 1]),
            Arc::new(values.clone()),
            None,
        );
        let fields = vec![Field::new("d", DataType::Decimal32(9, 2), true)];
        let strukt =
            arrow_array::StructArray::new(fields.into(), vec![Arc::new(values) as _], None);
        let batch = RecordBatch::try_from_iter([
            ("list", Arc::new(list) as _),
            ("s", Arc::new(strukt) as _),
        ])
        .unwrap();

        let widened = widen_batch_for_java(batch.clone()).unwrap();
        let mut restored = aggregate_input(reader_of(widened.clone()), batch.schema()).unwrap();
        assert_eq!(restored.next().unwrap().unwrap(), batch);
        let list_values = widened.column(0).as_list::<i32>().values().clone();
        let list_values = list_values.as_primitive::<Decimal128Type>();
        assert_eq!(list_values.value(0), 100);
        assert!(list_values.is_null(2));
        assert_eq!(list_values.value(3), -300);
        let struct_child = widened.column(1).as_struct().column(0).clone();
        let struct_child = struct_child.as_primitive::<Decimal128Type>();
        assert_eq!(struct_child.data_type(), &DataType::Decimal128(9, 2));
        assert_eq!(struct_child.value(1), 200);
    }

    fn ipc_bytes(batch: &RecordBatch, is_file: bool) -> Vec<u8> {
        let mut bytes = Vec::new();
        if is_file {
            let mut writer = FileWriter::try_new(&mut bytes, &batch.schema()).unwrap();
            writer.write(batch).unwrap();
            writer.finish().unwrap();
        } else {
            let mut writer = StreamWriter::try_new(&mut bytes, &batch.schema()).unwrap();
            writer.write(batch).unwrap();
            writer.finish().unwrap();
        }
        bytes
    }

    #[rstest::rstest]
    #[case::file(true)]
    #[case::stream(false)]
    fn widens_ipc_and_keeps_its_format(#[case] is_file: bool) {
        let widened = widen_ipc_for_java(&ipc_bytes(&decimal_batch(), is_file))
            .unwrap()
            .expect("narrow decimals must be widened");
        assert_eq!(widened.starts_with(ARROW_FILE_MAGIC), is_file);
        let batches: Vec<RecordBatch> = if is_file {
            FileReader::try_new(Cursor::new(widened), None)
                .unwrap()
                .collect::<std::result::Result<_, _>>()
                .unwrap()
        } else {
            StreamReader::try_new(Cursor::new(widened), None)
                .unwrap()
                .collect::<std::result::Result<_, _>>()
                .unwrap()
        };
        assert_eq!(
            batches[0].column(1).data_type(),
            &DataType::Decimal128(9, 2)
        );
        assert_eq!(
            batches[0]
                .column(1)
                .as_primitive::<Decimal128Type>()
                .value(2),
            -250
        );
    }

    #[test]
    fn leaves_ipc_without_narrow_decimals_alone() {
        let batch = record_batch!(("i", Int32, [1])).unwrap();
        assert!(
            widen_ipc_for_java(&ipc_bytes(&batch, true))
                .unwrap()
                .is_none()
        );
        assert!(reject_java_narrow_decimals_in_ipc(&ipc_bytes(&batch, false)).is_ok());
    }

    /// Reading the schema must not allocate the length the first word claims: the first four
    /// bytes of "ARROW1" claim about 1.3 GB, and "not " claims about 0.5 GB.
    #[rstest::rstest]
    #[case::empty(b"")]
    #[case::zero_length(&[0, 0, 0, 0])]
    #[case::text(b"not arrow")]
    #[case::file_magic(b"ARROW1")]
    #[case::file_footer_claims_2_gib(b"ARROW1\0\0\xff\xff\xff\x7fARROW1")]
    #[case::continuation_then_huge_length(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f])]
    fn leaves_non_ipc_bytes_alone(#[case] bytes: &[u8]) {
        let largest = largest_allocation(|| {
            assert!(widen_ipc_for_java(bytes).unwrap().is_none());
            assert!(reject_java_narrow_decimals_in_ipc(bytes).is_ok());
        });
        assert!(largest < 1 << 20, "allocated {largest} bytes");
    }

    /// A stream whose schema message has no `fields`, which arrow-ipc's decoder unwraps.
    fn stream_with_schema_without_fields() -> Vec<u8> {
        let mut fbb = flatbuffers::FlatBufferBuilder::new();
        let schema = arrow::ipc::SchemaBuilder::new(&mut fbb).finish();
        let mut message = arrow::ipc::MessageBuilder::new(&mut fbb);
        message.add_version(arrow::ipc::MetadataVersion::V5);
        message.add_header_type(arrow::ipc::MessageHeader::Schema);
        message.add_header(schema.as_union_value());
        let message = message.finish();
        fbb.finish(message, None);
        let body = fbb.finished_data();
        let mut bytes = vec![0xff; 4];
        bytes.extend_from_slice(&(body.len() as i32).to_le_bytes());
        bytes.extend_from_slice(body);
        bytes
    }

    /// A RecordBatch message header for `decimal_batch`'s schema, with one node and the
    /// given buffer and body lengths.
    fn record_batch_message(buffer_len: i64, body_len: i64) -> Vec<u8> {
        let mut fbb = flatbuffers::FlatBufferBuilder::new();
        let nodes = fbb.create_vector(&[arrow::ipc::FieldNode::new(1, 0); 3]);
        let buffers = fbb.create_vector(&[arrow::ipc::Buffer::new(0, buffer_len); 6]);
        let mut batch = arrow::ipc::RecordBatchBuilder::new(&mut fbb);
        batch.add_length(1);
        batch.add_nodes(nodes);
        batch.add_buffers(buffers);
        let batch = batch.finish();
        let mut message = arrow::ipc::MessageBuilder::new(&mut fbb);
        message.add_version(arrow::ipc::MetadataVersion::V5);
        message.add_header_type(arrow::ipc::MessageHeader::RecordBatch);
        message.add_header(batch.as_union_value());
        message.add_bodyLength(body_len);
        let message = message.finish();
        fbb.finish(message, None);
        let meta = fbb.finished_data();
        let mut bytes = vec![0xff; 4];
        bytes.extend_from_slice(&(meta.len() as i32).to_le_bytes());
        bytes.extend_from_slice(meta);
        bytes
    }

    /// A valid Decimal32 schema followed by a batch whose buffers point past its body:
    /// arrow-ipc's buffer slicing asserts, inside `rewrite_ipc`.
    #[test]
    fn a_batch_that_panics_while_widening_is_an_error() {
        let mut bytes = ipc_bytes(&decimal_batch().slice(0, 0), false);
        bytes.truncate(bytes.len() - 8);
        bytes.extend(record_batch_message(64, 8));
        bytes.extend([0; 8]);
        let error = widen_ipc_for_java(&bytes).unwrap_err().to_string();
        assert!(error.contains("could not be decoded"), "{error}");
    }

    /// Lengths a message or footer claims are not allocated unless the bytes are there:
    /// a failed allocation aborts the process, which `catch_unwind` cannot stop.
    #[test]
    fn claimed_lengths_beyond_the_bytes_are_not_allocated() {
        let mut stream = ipc_bytes(&decimal_batch().slice(0, 0), false);
        stream.truncate(stream.len() - 8);
        stream.extend(record_batch_message(8, 1 << 55));

        let mut file = ipc_bytes(&decimal_batch(), true);
        let trailer = file.len() - 10;
        let footer_len = i32::from_le_bytes(file[trailer..trailer + 4].try_into().unwrap());
        let footer_start = trailer - footer_len as usize;
        let footer = arrow::ipc::root_as_footer(&file[footer_start..trailer]).unwrap();
        let block = footer.recordBatches().unwrap().get(0);
        let offset = footer_start
            + footer
                .recordBatches()
                .unwrap()
                .bytes()
                .as_ptr()
                .addr()
                .checked_sub(file[footer_start..].as_ptr().addr())
                .unwrap();
        let huge = arrow::ipc::Block::new(block.offset(), block.metaDataLength(), 1 << 55);
        file[offset..offset + 24].copy_from_slice(&huge.0);

        for bytes in [stream, file] {
            let largest = largest_allocation(|| {
                assert!(widen_ipc_for_java(&bytes).is_err() || ipc_schema(&bytes).is_none());
            });
            assert!(largest < 1 << 20, "allocated {largest} bytes");
        }
    }

    /// An Arrow IPC file whose footer lists `repeats` copies of one block and whose schema
    /// has a Decimal32 field. The bytes in front of the footer hold exactly one block.
    fn file_repeating_one_block(repeats: usize) -> Vec<u8> {
        let mut fbb = flatbuffers::FlatBufferBuilder::new();
        let mut decimal = arrow::ipc::DecimalBuilder::new(&mut fbb);
        decimal.add_precision(9);
        decimal.add_scale(2);
        decimal.add_bitWidth(32);
        let decimal = decimal.finish();
        let name = fbb.create_string("d32");
        let mut field = arrow::ipc::FieldBuilder::new(&mut fbb);
        field.add_name(name);
        field.add_nullable(true);
        field.add_type_type(arrow::ipc::Type::Decimal);
        field.add_type_(decimal.as_union_value());
        let field = field.finish();
        let fields = fbb.create_vector(&[field]);
        let mut schema = arrow::ipc::SchemaBuilder::new(&mut fbb);
        schema.add_fields(fields);
        let schema = schema.finish();
        let blocks = fbb.create_vector(&vec![arrow::ipc::Block::new(8, 16, 8); repeats]);
        let mut footer = arrow::ipc::FooterBuilder::new(&mut fbb);
        footer.add_version(arrow::ipc::MetadataVersion::V5);
        footer.add_schema(schema);
        footer.add_recordBatches(blocks);
        let footer = footer.finish();
        fbb.finish(footer, None);
        let footer_bytes = fbb.finished_data();

        let mut file = ARROW_FILE_MAGIC.to_vec();
        file.extend_from_slice(&[0, 0]);
        file.extend_from_slice(&[0; 24]);
        file.extend_from_slice(footer_bytes);
        file.extend_from_slice(&(footer_bytes.len() as i32).to_le_bytes());
        file.extend_from_slice(ARROW_FILE_MAGIC);
        file
    }

    /// A footer may not list the same block many times: `FileReader` reads it once per
    /// entry and the widened result would repeat it just as often.
    #[test]
    fn a_footer_that_repeats_a_block_is_rejected() {
        let once = file_repeating_one_block(1);
        let schema = ipc_schema(&once).expect("one block must parse");
        assert_eq!(schema.field(0).data_type(), &DataType::Decimal32(9, 2));

        let repeated = file_repeating_one_block(4096);
        let largest = largest_allocation(|| {
            assert!(ipc_schema(&repeated).is_none());
            assert!(widen_ipc_for_java(&repeated).unwrap().is_none());
        });
        assert!(largest < 1 << 20, "allocated {largest} bytes");
    }

    /// A stream may end right after its last message, whose body can be empty: a zero-row
    /// batch sends no buffers, and a schema-only stream has no body at all. `StreamReader`
    /// has always treated the missing end-of-stream marker as the end.
    #[test]
    fn widens_a_stream_that_ends_after_an_empty_body() {
        let mut bytes = ipc_bytes(&decimal_batch().slice(0, 0), false);
        assert!(bytes.ends_with(&[0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0]));
        bytes.truncate(bytes.len() - 8);

        let widened = widen_ipc_for_java(&bytes)
            .unwrap()
            .expect("narrow decimals must be widened");
        let mut reader = StreamReader::try_new(Cursor::new(widened), None).unwrap();
        assert_eq!(
            reader.schema().field(1).data_type(),
            &DataType::Decimal128(9, 2)
        );
        let batch = reader.next().unwrap().unwrap();
        assert_eq!(batch.num_rows(), 0);
        assert!(reader.next().is_none());
    }

    /// IPC bytes whose batches use compression, written by arrow-ipc itself.
    fn compressed_ipc_bytes(batch: &RecordBatch, is_file: bool) -> Vec<u8> {
        let options = IpcWriteOptions::default()
            .try_with_compression(Some(CompressionType::LZ4_FRAME))
            .unwrap();
        let mut bytes = Vec::new();
        if is_file {
            let mut writer =
                FileWriter::try_new_with_options(&mut bytes, &batch.schema(), options).unwrap();
            writer.write(batch).unwrap();
            writer.finish().unwrap();
        } else {
            let mut writer =
                StreamWriter::try_new_with_options(&mut bytes, &batch.schema(), options).unwrap();
            writer.write(batch).unwrap();
            writer.finish().unwrap();
        }
        bytes
    }

    /// The first record-batch block of a file's footer.
    fn first_record_block(file: &[u8]) -> arrow::ipc::Block {
        let trailer = file.len() - ARROW_FILE_TRAILER_LEN;
        let footer_len = i32::from_le_bytes(file[trailer..trailer + 4].try_into().unwrap());
        let footer =
            arrow::ipc::root_as_footer(&file[trailer - footer_len as usize..trailer]).unwrap();
        *footer.recordBatches().unwrap().get(0)
    }

    /// Rewrites the first record-batch block's declared lengths in a file's footer.
    fn patch_first_record_block(file: &mut [u8], meta: i32, body: i64) {
        let trailer = file.len() - ARROW_FILE_TRAILER_LEN;
        let footer_len = i32::from_le_bytes(file[trailer..trailer + 4].try_into().unwrap());
        let footer_start = trailer - footer_len as usize;
        let footer = arrow::ipc::root_as_footer(&file[footer_start..trailer]).unwrap();
        let blocks = footer.recordBatches().unwrap();
        let offset = footer_start
            + blocks
                .bytes()
                .as_ptr()
                .addr()
                .checked_sub(file[footer_start..].as_ptr().addr())
                .unwrap();
        let patched = arrow::ipc::Block::new(blocks.get(0).offset(), meta, body);
        file[offset..offset + 24].copy_from_slice(&patched.0);
    }

    /// Compression puts the decompressed length inside the body, where the framing checks
    /// cannot see it, so a message that uses it is rejected instead of decoded.
    #[rstest::rstest]
    #[case::file(true)]
    #[case::stream(false)]
    fn compressed_ipc_is_rejected(#[case] is_file: bool) {
        let bytes = compressed_ipc_bytes(&decimal_batch(), is_file);
        let error = widen_ipc_for_java(&bytes).unwrap_err().to_string();
        assert!(error.contains("uses compression"), "{error}");
    }

    /// `FileReader` parses a block's message over metadata and body together, so a
    /// `metaDataLength` that stops short of the flatbuffer must not hide the compression.
    #[test]
    fn a_block_with_a_short_metadata_length_is_still_checked() {
        let mut file = compressed_ipc_bytes(&decimal_batch(), true);
        let block = first_record_block(&file);
        patch_first_record_block(
            &mut file,
            0,
            i64::from(block.metaDataLength()) + block.bodyLength(),
        );
        let error = widen_ipc_for_java(&file).unwrap_err().to_string();
        assert!(error.contains("uses compression"), "{error}");
    }

    /// A block whose message cannot be parsed must not pass as uncompressed.
    #[test]
    fn an_unreadable_block_is_rejected() {
        let mut file = compressed_ipc_bytes(&decimal_batch(), true);
        patch_first_record_block(&mut file, 0, 0);
        let error = widen_ipc_for_java(&file).unwrap_err().to_string();
        assert!(error.contains("cannot be read"), "{error}");
    }

    /// Dictionary blocks are checked too: the record block is made unreadable, so only a
    /// compressed dictionary block can produce the compression error.
    #[test]
    fn compressed_dictionary_blocks_are_rejected() {
        let values = Decimal32Array::from(vec![Some(100), Some(-250)])
            .with_precision_and_scale(9, 2)
            .unwrap();
        let dictionary = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![0, 1, 0]),
            Arc::new(values),
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter([("d", Arc::new(dictionary) as _)]).unwrap();
        let mut file = compressed_ipc_bytes(&batch, true);
        patch_first_record_block(&mut file, 0, 0);
        let error = widen_ipc_for_java(&file).unwrap_err().to_string();
        assert!(error.contains("uses compression"), "{error}");
    }

    /// `StreamReader` resizes its metadata buffer to the declared length before reading,
    /// so a length the input cannot fill must be rejected first.
    #[test]
    fn a_stream_metadata_length_beyond_the_bytes_is_rejected() {
        let mut bytes = ipc_bytes(&decimal_batch().slice(0, 0), false);
        bytes.truncate(bytes.len() - 8);
        bytes.extend([0xff, 0xff, 0xff, 0xff]);
        bytes.extend((1u32 << 30).to_le_bytes());
        let largest = largest_allocation(|| {
            let error = widen_ipc_for_java(&bytes).unwrap_err().to_string();
            assert!(error.contains("declares lengths beyond"), "{error}");
        });
        assert!(largest < 1 << 20, "allocated {largest} bytes");
    }

    /// A stream message whose flatbuffer cannot be parsed is rejected before `StreamReader`
    /// reads it.
    #[test]
    fn an_unreadable_stream_message_is_rejected() {
        let mut bytes = ipc_bytes(&decimal_batch().slice(0, 0), false);
        bytes.truncate(bytes.len() - 8);
        bytes.extend([0xff, 0xff, 0xff, 0xff]);
        bytes.extend(8i32.to_le_bytes());
        bytes.extend([0xff; 8]);
        let error = widen_ipc_for_java(&bytes).unwrap_err().to_string();
        assert!(error.contains("cannot be read"), "{error}");
    }

    /// An uncompressed file with a dictionary block passes the checks, and the dictionary's
    /// values are widened like any other nested decimal.
    #[test]
    fn widens_a_dictionary_of_narrow_decimals() {
        let values = Decimal32Array::from(vec![Some(100), Some(-250)])
            .with_precision_and_scale(9, 2)
            .unwrap();
        let dictionary = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![0, 1, 0]),
            Arc::new(values),
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter([("d", Arc::new(dictionary) as _)]).unwrap();
        let wide = widen_batch_for_java(batch.clone()).unwrap();
        let mut restored = aggregate_input(reader_of(wide), batch.schema()).unwrap();
        assert_eq!(restored.next().unwrap().unwrap(), batch);

        let widened = widen_ipc_for_java(&ipc_bytes(&batch, true))
            .unwrap()
            .expect("narrow decimals must be widened");
        let mut reader = FileReader::try_new(Cursor::new(widened), None).unwrap();
        let batch = reader.next().unwrap().unwrap();
        assert_eq!(
            batch.schema().field(0).data_type(),
            &DataType::Dictionary(
                Box::new(DataType::Int32),
                Box::new(DataType::Decimal128(9, 2))
            )
        );
        let values = batch
            .column(0)
            .as_dictionary::<Int32Type>()
            .values()
            .clone();
        let values = values.as_primitive::<Decimal128Type>();
        assert_eq!(values.value(1), -250);
    }

    #[test]
    fn malformed_schema_messages_do_not_panic() {
        let bytes = stream_with_schema_without_fields();
        assert!(widen_ipc_for_java(&bytes).unwrap().is_none());
        assert!(reject_java_narrow_decimals_in_ipc(&bytes).is_ok());
        assert!(ipc_schema(&bytes).is_none());
    }

    #[test]
    fn rejection_reads_ipc_from_java_as_a_stream_only() {
        // Both namespaces take IPC streams; file bytes are left to their own error.
        let file = ipc_bytes(&decimal_batch(), true);
        assert!(reject_java_narrow_decimals_in_ipc(&file).is_ok());
    }

    #[test]
    fn rejects_narrow_decimals_in_ipc_from_java() {
        let message = reject_java_narrow_decimals_in_ipc(&ipc_bytes(&decimal_batch(), false))
            .unwrap_err()
            .to_string();
        assert!(message.contains("Column 'd32'"), "{message}");
    }

    fn item(data_type: DataType) -> FieldRef {
        Arc::new(Field::new("item", data_type, true))
    }

    #[rstest::rstest]
    #[case::dictionary_of_list(
        DataType::Dictionary(
            Box::new(DataType::Int32),
            Box::new(DataType::List(item(DataType::Decimal32(9, 2)))),
        ),
        "Column 'c.item'"
    )]
    #[case::run_end_encoded(
        DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int32, false)),
            Arc::new(Field::new("values", DataType::Decimal64(18, 2), true)),
        ),
        "Column 'c.values'"
    )]
    #[case::list_view(DataType::ListView(item(DataType::Decimal32(9, 2))), "Column 'c.item'")]
    #[case::large_list_view(
        DataType::LargeListView(item(DataType::Decimal64(18, 2))),
        "Column 'c.item'"
    )]
    #[case::map(
        DataType::Map(
            Arc::new(Field::new(
                "entries",
                DataType::Struct(
                    vec![
                        Field::new("key", DataType::Utf8, false),
                        Field::new("value", DataType::Decimal32(9, 2), true),
                    ]
                    .into(),
                ),
                false,
            )),
            false,
        ),
        "Column 'c.entries.value'"
    )]
    #[case::union(
        DataType::Union(
            arrow_schema::UnionFields::try_new(
                [0, 1],
                [
                    Field::new("i", DataType::Int32, true),
                    Field::new("d", DataType::Decimal32(9, 2), true),
                ],
            )
            .unwrap(),
            arrow_schema::UnionMode::Dense,
        ),
        "Column 'c.d'"
    )]
    fn rejects_narrow_decimals_in_every_nested_type(
        #[case] data_type: DataType,
        #[case] expected: &str,
    ) {
        let schema = Schema::new(vec![Field::new("c", data_type, true)]);
        let message = reject_java_narrow_decimals(&schema)
            .unwrap_err()
            .to_string();
        assert!(message.contains(expected), "{message}");
    }

    #[test]
    fn rejects_a_narrow_decimal_array_by_value_name() {
        let message = reject_java_narrow_decimals_in_type(&DataType::Decimal32(9, 2))
            .unwrap_err()
            .to_string();
        assert!(message.contains("Column 'value'"), "{message}");
    }

    #[test]
    fn rejects_batches_that_do_not_match_their_schema() {
        let batch = decimal_batch();
        let target = widened_schema(&batch.schema()).unwrap();
        let short = batch.project(&[0, 1]).unwrap();
        let error = widen_batch(short, &target).unwrap_err().to_string();
        assert!(
            error.contains("2 columns") && error.contains("3 fields"),
            "{error}"
        );
        // Zipping would drop the extra column without the column count check.
        let narrow_target = widened_schema(&batch.project(&[0, 1]).unwrap().schema()).unwrap();
        let error = widen_batch(batch, &narrow_target).unwrap_err().to_string();
        assert!(
            error.contains("3 columns") && error.contains("2 fields"),
            "{error}"
        );
    }

    #[rstest::rstest]
    #[case::list_view(DataType::ListView(item(DataType::Decimal32(9, 2))))]
    #[case::large_list_view(DataType::LargeListView(item(DataType::Decimal64(18, 2))))]
    #[case::run_end_encoded(DataType::RunEndEncoded(
        Arc::new(Field::new("run_ends", DataType::Int32, false)),
        Arc::new(Field::new("values", DataType::Decimal32(9, 2), true)),
    ))]
    fn widens_narrow_decimals_in_sql_only_types(#[case] data_type: DataType) {
        let schema = Schema::new(vec![Field::new("c", data_type, true)]);
        let widened = widened_schema(&schema).unwrap();
        assert!(reject_java_narrow_decimals(&widened).is_ok(), "{widened:?}");
    }

    #[test]
    fn widens_list_view_values() {
        let values = Decimal32Array::from(vec![100, -250, 300])
            .with_precision_and_scale(9, 2)
            .unwrap();
        let list = arrow_array::ListViewArray::new(
            item(DataType::Decimal32(9, 2)),
            vec![0_i32, 1].into(),
            vec![1_i32, 2].into(),
            Arc::new(values),
            None,
        );
        let batch = RecordBatch::try_from_iter([("c", Arc::new(list) as _)]).unwrap();
        let widened = widen_batch_for_java(batch).unwrap();
        let values = widened.column(0).as_list_view::<i32>().values().clone();
        let values = values.as_primitive::<Decimal128Type>();
        assert_eq!(values.data_type(), &DataType::Decimal128(9, 2));
        assert_eq!(values.value(1), -250);
    }

    #[test]
    fn widens_run_end_encoded_values() {
        let values = Decimal32Array::from(vec![100, -250])
            .with_precision_and_scale(9, 2)
            .unwrap();
        let run_ends = Int32Array::from(vec![2, 3]);
        let ree = arrow_array::RunArray::try_new(&run_ends, &values).unwrap();
        let batch = RecordBatch::try_from_iter([("c", Arc::new(ree) as _)]).unwrap();
        let widened = widen_batch_for_java(batch).unwrap();
        let DataType::RunEndEncoded(_, values) = widened.column(0).data_type() else {
            panic!(
                "expected run-end encoding: {:?}",
                widened.column(0).data_type()
            );
        };
        assert_eq!(values.data_type(), &DataType::Decimal128(9, 2));
    }

    #[test]
    fn widening_a_union_fails_instead_of_passing_it_through() {
        let fields = arrow_schema::UnionFields::try_new(
            [0],
            [Field::new("d", DataType::Decimal32(9, 2), true)],
        )
        .unwrap();
        let values = Decimal32Array::from(vec![100])
            .with_precision_and_scale(9, 2)
            .unwrap();
        let union = arrow_array::UnionArray::try_new(
            fields,
            vec![0_i8].into(),
            None,
            vec![Arc::new(values) as _],
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter([("u", Arc::new(union) as _)]).unwrap();
        let error = widen_batch_for_java(batch).unwrap_err().to_string();
        assert!(error.contains("Column 'u' cannot be widened"), "{error}");
        assert_eq!(error.matches("Cast error").count(), 1, "{error}");
    }

    #[test]
    fn leaves_schemas_without_narrow_decimals_alone() {
        let schema = Schema::new(vec![
            Field::new("i", DataType::Int32, true),
            Field::new("d", DataType::Decimal128(10, 2), true),
        ]);
        assert!(widened_schema(&schema).is_none());
        assert!(reject_java_narrow_decimals(&schema).is_ok());
    }

    #[test]
    fn widens_readers_and_streams() {
        let batch = decimal_batch();
        let reader = widen_reader_for_java(Box::new(RecordBatchIterator::new(
            vec![Ok(batch.clone())],
            batch.schema(),
        )));
        assert_eq!(
            reader.schema().field(1).data_type(),
            &DataType::Decimal128(9, 2)
        );
        let batches = reader.collect::<std::result::Result<Vec<_>, _>>().unwrap();
        assert_eq!(
            batches[0].column(1).data_type(),
            &DataType::Decimal128(9, 2)
        );

        let stream =
            RecordBatchStreamAdapter::new(batch.schema(), futures::stream::iter(vec![Ok(batch)]));
        let stream = widen_stream_for_java(stream);
        assert_eq!(
            stream.schema().field(2).data_type(),
            &DataType::Decimal128(18, 0)
        );
        let batches: Vec<RecordBatch> = futures::executor::block_on(stream.try_collect()).unwrap();
        assert_eq!(
            batches[0].column(2).data_type(),
            &DataType::Decimal128(18, 0)
        );
    }

    #[test]
    fn rejects_narrow_decimals_from_java_with_the_column_path() {
        let schema = Schema::new(vec![
            Field::new("i", DataType::Int32, true),
            Field::new(
                "s",
                DataType::Struct(vec![Field::new("d", DataType::Decimal32(9, 2), true)].into()),
                true,
            ),
        ]);
        let err = reject_java_narrow_decimals(&schema).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("Column 's.d'"), "{message}");
        assert!(message.contains("issues/11681"), "{message}");
        assert!(message.contains("Decimal32(9, 2)"), "{message}");
        assert!(message.contains("Decimal128"), "{message}");
    }

    fn decimal128_column(precision: u8, scale: i8, values: Vec<Option<i128>>) -> ArrayRef {
        Arc::new(
            Decimal128Array::from(values)
                .with_precision_and_scale(precision, scale)
                .unwrap(),
        )
    }

    fn reader_of(batch: RecordBatch) -> Box<dyn RecordBatchReader + Send> {
        let schema = batch.schema();
        Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema))
    }

    #[rstest::rstest]
    #[case::decimal32(DataType::Decimal32(9, 2))]
    #[case::decimal64(DataType::Decimal64(18, 2))]
    fn narrows_decimal128_to_the_column_type(#[case] column_type: DataType) {
        let values = decimal128_column(38, 2, vec![Some(12345), None, Some(-250)]);
        let batch = RecordBatch::try_from_iter([
            ("id", Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef),
            ("d", values.clone()),
        ])
        .unwrap();
        let target = Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            Field::new("d", column_type.clone(), true),
        ]);

        let reader = narrow_reader_for_lance(reader_of(batch), &target).unwrap();
        assert_eq!(reader.schema().field(0).data_type(), &DataType::Int32);
        assert_eq!(reader.schema().field(1).data_type(), &column_type);
        let batches = reader.collect::<std::result::Result<Vec<_>, _>>().unwrap();
        assert_eq!(batches[0].column(1).data_type(), &column_type);
        let round_trip = cast(batches[0].column(1), &DataType::Decimal128(38, 2)).unwrap();
        assert_eq!(&round_trip, &values);
    }

    #[rstest::rstest]
    #[case::decimal32(DataType::Decimal32(9, 0), 38, 1_000_000_000)]
    #[case::decimal64(DataType::Decimal64(18, 0), 38, 1_000_000_000_000_000_000)]
    #[case::narrow_source(DataType::Decimal32(9, 0), 9, 1_000_000_000)]
    fn rejects_a_value_that_overflows_the_column_precision(
        #[case] column_type: DataType,
        #[case] source_precision: u8,
        #[case] overflowing: i128,
    ) {
        let batch = RecordBatch::try_from_iter([(
            "d",
            decimal128_column(source_precision, 0, vec![Some(1), Some(overflowing)]),
        )])
        .unwrap();
        let target = Schema::new(vec![Field::new("d", column_type, true)]);

        let mut reader = narrow_reader_for_lance(reader_of(batch), &target).unwrap();
        let error = lance::Error::from(reader.next().unwrap().unwrap_err());
        assert!(
            matches!(error, lance::Error::InvalidInput { .. }),
            "{error}"
        );
        let error = error.to_string();
        assert!(error.contains("Column 'd' cannot be narrowed"), "{error}");
        assert!(error.contains("for Lance"), "{error}");
    }

    #[test]
    fn narrows_a_single_batch_by_column_name() {
        let target = Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            Field::new("d", DataType::Decimal32(9, 2), true),
        ]);
        // A subset of the target in another order, as an overlay batch sends.
        let batch = RecordBatch::try_from_iter([
            ("d", decimal128_column(18, 2, vec![Some(-2025), None])),
            (
                "_rowaddr",
                Arc::new(UInt64Array::from(vec![0, 1])) as ArrayRef,
            ),
        ])
        .unwrap();

        let narrowed = narrow_batch_to_target(batch, &target).unwrap();
        assert_eq!(
            narrowed.schema().field(0).data_type(),
            &DataType::Decimal32(9, 2)
        );
        assert_eq!(narrowed.schema().field(1).data_type(), &DataType::UInt64);
        let values = narrowed.column(0).as_primitive::<Decimal32Type>();
        assert_eq!(values.value(0), -2025);
        assert!(values.is_null(1));
    }

    #[test]
    fn narrowing_a_single_batch_reports_overflow() {
        let target = Schema::new(vec![Field::new("d", DataType::Decimal32(9, 2), true)]);
        let batch = RecordBatch::try_from_iter([(
            "d",
            decimal128_column(18, 2, vec![Some(1_000_000_000)]),
        )])
        .unwrap();

        let error = narrow_batch_to_target(batch, &target)
            .unwrap_err()
            .to_string();
        assert!(
            error.starts_with("java/lang/IllegalArgumentException:"),
            "{error}"
        );
        assert!(error.contains("Column 'd' cannot be narrowed"), "{error}");
        assert!(error.contains("Decimal32(9, 2)"), "{error}");
    }

    #[rstest::rstest]
    #[case::name("other", DataType::Decimal128(9, 2), true)]
    #[case::scale("d", DataType::Decimal128(9, 1), true)]
    #[case::precision("d", DataType::Decimal128(8, 2), true)]
    #[case::nullability("d", DataType::Decimal128(9, 2), false)]
    #[case::width("d", DataType::Decimal256(9, 2), true)]
    fn aggregate_input_rejects_wrong_nested_schema_even_when_empty(
        #[case] name: &str,
        #[case] ty: DataType,
        #[case] nullable: bool,
    ) {
        let schema = |field| {
            Arc::new(Schema::new(vec![Field::new(
                "distinct",
                DataType::LargeList(Arc::new(field)),
                true,
            )]))
        };
        let expected = schema(Field::new("d", DataType::Decimal32(9, 2), true));
        let actual = schema(Field::new(name, ty, nullable));
        let empty = RecordBatchIterator::new(std::iter::empty(), actual);
        let err = aggregate_input(empty, expected).err().unwrap();
        assert!(err.to_string().contains("schema mismatch"), "{err}");
    }

    #[test]
    fn aggregate_input_checks_nested_values_and_each_batch_by_position() {
        let state = |ty| {
            Arc::new(Schema::new(vec![
                Field::new(
                    "state",
                    DataType::LargeList(Arc::new(Field::new("item", ty, true))),
                    true,
                ),
                Field::new("state", DataType::Decimal128(9, 2), true),
            ]))
        };
        let native = state(DataType::Decimal32(9, 2));
        let java = state(DataType::Decimal128(9, 2));
        let batch = |value| {
            let list = arrow_array::LargeListArray::new(
                Arc::new(Field::new("item", DataType::Decimal128(9, 2), true)),
                arrow::buffer::OffsetBuffer::from_lengths([1]),
                decimal128_column(9, 2, vec![Some(value)]),
                None,
            );
            RecordBatch::try_new(
                java.clone(),
                vec![Arc::new(list), decimal128_column(9, 2, vec![Some(1)])],
            )
            .unwrap()
        };
        let changed = record_batch!(("other", Int32, [1])).unwrap();
        let input = RecordBatchIterator::new(
            vec![Ok(batch(12)), Ok(batch(1_000_000_000)), Ok(changed)],
            java.clone(),
        );
        let mut restored = aggregate_input(input, native.clone()).unwrap();
        let result = restored.next().unwrap().unwrap();
        assert_eq!(result.schema(), native);
        assert_eq!(widen_batch_for_java(result).unwrap(), batch(12));
        let err = restored.next().unwrap().unwrap_err();
        assert!(err.to_string().contains("state.item"), "{err}");
        let err = restored.next().unwrap().unwrap_err();
        assert!(err.to_string().contains("batch schema mismatch"), "{err}");
    }

    #[test]
    fn ignores_values_behind_decimal128_nulls_when_narrowing() {
        let nulls = NullBuffer::from(vec![true, false, true]);
        let values = Decimal128Array::new(vec![7, 3_000_000_000, -8].into(), Some(nulls))
            .with_precision_and_scale(9, -2)
            .unwrap();
        let batch = RecordBatch::try_from_iter([("d", Arc::new(values) as ArrayRef)]).unwrap();
        let target = Schema::new(vec![Field::new("d", DataType::Decimal32(9, -2), true)]);

        let mut reader = narrow_reader_for_lance(reader_of(batch), &target).unwrap();
        let batch = reader.next().unwrap().unwrap();
        let expected = Decimal32Array::from(vec![Some(7), None, Some(-8)])
            .with_precision_and_scale(9, -2)
            .unwrap();
        assert_eq!(batch.column(0).as_ref(), &expected);
    }

    #[test]
    fn narrows_the_columns_a_partial_reordered_source_shares_with_the_target() {
        let source = Arc::new(Schema::new(vec![
            Field::new("d", DataType::Decimal128(38, 2), false),
            Field::new("extra", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            source,
            vec![
                decimal128_column(38, 2, vec![Some(7), Some(8)]),
                Arc::new(Int32Array::from(vec![10, 20])),
            ],
        )
        .unwrap();
        let target = Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            Field::new("extra", DataType::Int32, true),
            Field::new("d", DataType::Decimal64(18, 2), true),
        ]);

        let reader = narrow_reader_for_lance(reader_of(batch), &target).unwrap();
        let schema = reader.schema();
        assert_eq!(schema.fields().len(), 2);
        assert_eq!(schema.field(0).name(), "d");
        assert_eq!(schema.field(0).data_type(), &DataType::Decimal64(18, 2));
        assert!(!schema.field(0).is_nullable());
        assert_eq!(schema.field(1).data_type(), &DataType::Int32);
        let batches = reader.collect::<std::result::Result<Vec<_>, _>>().unwrap();
        assert_eq!(batches[0].schema(), schema);
        assert_eq!(
            batches[0].column(1).as_primitive::<Int32Type>().value(1),
            20
        );
    }

    #[rstest::rstest]
    #[case::scale_mismatch(DataType::Decimal128(38, 3), "d", DataType::Decimal32(9, 2))]
    #[case::absent_from_target(DataType::Decimal128(38, 2), "other", DataType::Decimal32(9, 2))]
    #[case::target_is_decimal128(DataType::Decimal128(38, 2), "d", DataType::Decimal128(20, 2))]
    #[case::target_is_not_decimal(DataType::Decimal128(38, 2), "d", DataType::Int32)]
    fn leaves_decimal128_alone_unless_the_target_is_a_matching_narrow_decimal(
        #[case] source_type: DataType,
        #[case] target_name: &str,
        #[case] target_type: DataType,
    ) {
        let source = Arc::new(Schema::new(vec![Field::new("d", source_type, true)]));
        let batch = RecordBatch::new_empty(source.clone());
        let target = Schema::new(vec![Field::new(target_name, target_type, true)]);

        let reader = narrow_reader_for_lance(reader_of(batch), &target).unwrap();
        assert_eq!(reader.schema(), source);
    }

    fn decimal32_column(values: Vec<Option<i32>>) -> ArrayRef {
        Arc::new(
            Decimal32Array::from(values)
                .with_precision_and_scale(9, 2)
                .unwrap(),
        )
    }

    fn in_struct(leaf: ArrayRef) -> ArrayRef {
        let len = leaf.len();
        let note: ArrayRef = Arc::new(Int32Array::from_iter_values(0..len as i32));
        Arc::new(StructArray::from(vec![
            (
                Arc::new(Field::new("amount", leaf.data_type().clone(), true)),
                leaf,
            ),
            (Arc::new(Field::new("note", DataType::Int32, true)), note),
        ]))
    }

    fn in_list(leaf: ArrayRef) -> ArrayRef {
        let item = Arc::new(Field::new("item", leaf.data_type().clone(), true));
        let offsets = OffsetBuffer::from_lengths([2, leaf.len() - 2]);
        Arc::new(ListArray::try_new(item, offsets, leaf, None).unwrap())
    }

    fn in_large_list(leaf: ArrayRef) -> ArrayRef {
        let item = Arc::new(Field::new("item", leaf.data_type().clone(), true));
        let offsets = OffsetBuffer::from_lengths([2, leaf.len() - 2]);
        Arc::new(LargeListArray::try_new(item, offsets, leaf, None).unwrap())
    }

    fn in_fixed_size_list(leaf: ArrayRef) -> ArrayRef {
        let item = Arc::new(Field::new("item", leaf.data_type().clone(), true));
        let size = leaf.len() as i32;
        Arc::new(FixedSizeListArray::try_new(item, size, leaf, None).unwrap())
    }

    fn in_map(leaf: ArrayRef) -> ArrayRef {
        let len = leaf.len();
        let keys: ArrayRef = Arc::new(Int32Array::from_iter_values(0..len as i32));
        let entries = StructArray::from(vec![
            (Arc::new(Field::new("key", DataType::Int32, false)), keys),
            (
                Arc::new(Field::new("value", leaf.data_type().clone(), true)),
                leaf,
            ),
        ]);
        let field = Arc::new(Field::new("entries", entries.data_type().clone(), false));
        let offsets = OffsetBuffer::from_lengths([2, len - 2]);
        Arc::new(MapArray::try_new(field, offsets, entries, None, false).unwrap())
    }

    /// Narrows the single column `c` of a batch holding `source` to `target`.
    fn narrow_single_column(
        source: ArrayRef,
        target: DataType,
    ) -> std::result::Result<RecordBatch, ArrowError> {
        let batch = RecordBatch::try_from_iter([("c", source)]).unwrap();
        let target = Schema::new(vec![Field::new("c", target, true)]);
        let mut reader = narrow_reader_for_lance(reader_of(batch), &target).unwrap();
        reader.next().unwrap()
    }

    #[rstest::rstest]
    #[case::struct_field(in_struct as fn(ArrayRef) -> ArrayRef)]
    #[case::list(in_list as fn(ArrayRef) -> ArrayRef)]
    #[case::large_list(in_large_list as fn(ArrayRef) -> ArrayRef)]
    #[case::fixed_size_list(in_fixed_size_list as fn(ArrayRef) -> ArrayRef)]
    #[case::map(in_map as fn(ArrayRef) -> ArrayRef)]
    fn narrows_decimal128_inside_nested_columns(#[case] nest: fn(ArrayRef) -> ArrayRef) {
        let source = nest(decimal128_column(18, 2, vec![Some(125), None, Some(-250)]));
        let expected = nest(decimal32_column(vec![Some(125), None, Some(-250)]));

        let batch = narrow_single_column(source, expected.data_type().clone()).unwrap();
        assert_eq!(batch.schema().field(0).data_type(), expected.data_type());
        assert_eq!(batch["c"].as_ref(), expected.as_ref());
    }

    #[test]
    fn narrows_struct_children_by_name_and_keeps_the_source_order() {
        let source = in_struct(decimal128_column(18, 2, vec![Some(125)]));
        let target = DataType::Struct(
            vec![
                Field::new("note", DataType::Int32, true),
                Field::new("missing", DataType::Utf8, true),
                Field::new("amount", DataType::Decimal32(9, 2), true),
            ]
            .into(),
        );

        let batch = narrow_single_column(source, target).unwrap();
        assert_eq!(
            batch.schema().field(0).data_type(),
            in_struct(decimal32_column(vec![Some(125)])).data_type()
        );
    }

    const OVERFLOW: i128 = 1_000_000_000;

    fn decimal128_field(name: &str, nullable: bool) -> FieldRef {
        Arc::new(Field::new(name, DataType::Decimal128(18, 2), nullable))
    }

    fn decimal32_field(name: &str, nullable: bool) -> FieldRef {
        Arc::new(Field::new(name, DataType::Decimal32(9, 2), nullable))
    }

    fn hidden_null_struct() -> (ArrayRef, ArrayRef) {
        // Row 1 is a visible null leaf, row 2 an overflow under a null struct.
        let nulls = Some(NullBuffer::from(vec![true, true, false]));
        let source = StructArray::new(
            vec![decimal128_field("amount", true)].into(),
            vec![decimal128_column(
                18,
                2,
                vec![Some(125), None, Some(OVERFLOW)],
            )],
            nulls.clone(),
        );
        let expected = StructArray::new(
            vec![decimal32_field("amount", true)].into(),
            vec![decimal32_column(vec![Some(125), None, Some(0)])],
            nulls,
        );
        (Arc::new(source), Arc::new(expected))
    }

    fn hidden_null_list_entry() -> (ArrayRef, ArrayRef) {
        let offsets = OffsetBuffer::from_lengths([2, 1]);
        let nulls = Some(NullBuffer::from(vec![true, false]));
        let source = ListArray::new(
            decimal128_field("item", true),
            offsets.clone(),
            decimal128_column(18, 2, vec![Some(125), None, Some(OVERFLOW)]),
            nulls.clone(),
        );
        let expected = ListArray::new(
            decimal32_field("item", true),
            offsets,
            decimal32_column(vec![Some(125), None, Some(0)]),
            nulls,
        );
        (Arc::new(source), Arc::new(expected))
    }

    fn hidden_list_prefix_and_suffix() -> (ArrayRef, ArrayRef) {
        // Only value 1 belongs to an entry, like a list sliced out of a longer one.
        let source = LargeListArray::new(
            decimal128_field("item", false),
            OffsetBuffer::new(vec![1i64, 2].into()),
            decimal128_column(18, 2, vec![Some(OVERFLOW), Some(125), Some(OVERFLOW)]),
            None,
        );
        let expected = LargeListArray::new(
            decimal32_field("item", false),
            OffsetBuffer::new(vec![1i64, 2].into()),
            decimal32_column(vec![Some(0), Some(125), Some(0)]),
            None,
        );
        (Arc::new(source), Arc::new(expected))
    }

    fn hidden_null_fixed_size_list() -> (ArrayRef, ArrayRef) {
        let nulls = Some(NullBuffer::from(vec![true, false]));
        let source = FixedSizeListArray::new(
            decimal128_field("item", true),
            2,
            decimal128_column(18, 2, vec![Some(125), None, Some(OVERFLOW), Some(OVERFLOW)]),
            nulls.clone(),
        );
        let expected = FixedSizeListArray::new(
            decimal32_field("item", true),
            2,
            decimal32_column(vec![Some(125), None, Some(0), Some(0)]),
            nulls,
        );
        (Arc::new(source), Arc::new(expected))
    }

    fn hidden_null_map_entry() -> (ArrayRef, ArrayRef) {
        let map = |value: ArrayRef| -> ArrayRef {
            let keys: ArrayRef = Arc::new(Int32Array::from(vec![1, 2]));
            let entries = StructArray::from(vec![
                (Arc::new(Field::new("key", DataType::Int32, false)), keys),
                (
                    Arc::new(Field::new("value", value.data_type().clone(), true)),
                    value,
                ),
            ]);
            let field = Arc::new(Field::new("entries", entries.data_type().clone(), false));
            let offsets = OffsetBuffer::from_lengths([1, 1]);
            let nulls = Some(NullBuffer::from(vec![true, false]));
            Arc::new(MapArray::try_new(field, offsets, entries, nulls, false).unwrap())
        };
        (
            map(decimal128_column(18, 2, vec![Some(125), Some(OVERFLOW)])),
            map(decimal32_column(vec![Some(125), Some(0)])),
        )
    }

    fn hidden_two_levels() -> (ArrayRef, ArrayRef) {
        // A null list entry hides the overflow in its struct element's child.
        let element = |amount: ArrayRef| -> ArrayRef {
            let field = Arc::new(Field::new("amount", amount.data_type().clone(), true));
            Arc::new(StructArray::new(vec![field].into(), vec![amount], None))
        };
        let list = |element: ArrayRef| -> ArrayRef {
            let item = Arc::new(Field::new("item", element.data_type().clone(), true));
            let offsets = OffsetBuffer::from_lengths([1, 1]);
            let nulls = Some(NullBuffer::from(vec![true, false]));
            Arc::new(ListArray::new(item, offsets, element, nulls))
        };
        (
            list(element(decimal128_column(
                18,
                2,
                vec![Some(125), Some(OVERFLOW)],
            ))),
            list(element(decimal32_column(vec![Some(125), Some(0)]))),
        )
    }

    /// A value a parent hides is not checked against the target precision and is
    /// written as zero; visible values and every level's validity are kept.
    #[rstest::rstest]
    #[case::null_struct(hidden_null_struct())]
    #[case::null_list_entry(hidden_null_list_entry())]
    #[case::list_prefix_and_suffix(hidden_list_prefix_and_suffix())]
    #[case::null_fixed_size_list(hidden_null_fixed_size_list())]
    #[case::null_map_entry(hidden_null_map_entry())]
    #[case::two_levels(hidden_two_levels())]
    fn ignores_nested_values_a_parent_hides(#[case] arrays: (ArrayRef, ArrayRef)) {
        let (source, expected) = arrays;
        let batch = narrow_single_column(source, expected.data_type().clone()).unwrap();
        assert_eq!(batch["c"].as_ref(), expected.as_ref());
    }

    #[test]
    fn keeps_the_length_of_a_zero_size_fixed_size_list() {
        let source = FixedSizeListArray::new_null(decimal128_field("item", true), 0, 3);
        let source = Arc::new(
            FixedSizeListArray::try_new_with_length(
                decimal128_field("item", true),
                0,
                source.values().clone(),
                None,
                3,
            )
            .unwrap(),
        ) as ArrayRef;
        let target = DataType::FixedSizeList(decimal32_field("item", true), 0);

        let batch = narrow_single_column(source, target.clone()).unwrap();
        assert_eq!(batch["c"].data_type(), &target);
        assert_eq!(batch["c"].len(), 3);
    }

    #[rstest::rstest]
    #[case::top_level(DataType::Decimal128(18, 2), true)]
    #[case::struct_field(in_struct(decimal128_column(18, 2, vec![None])).data_type().clone(), true)]
    #[case::list(in_list(decimal128_column(18, 2, vec![None, None])).data_type().clone(), true)]
    #[case::large_list(
        in_large_list(decimal128_column(18, 2, vec![None, None])).data_type().clone(),
        true
    )]
    #[case::fixed_size_list(
        in_fixed_size_list(decimal128_column(18, 2, vec![None])).data_type().clone(),
        true
    )]
    #[case::map(in_map(decimal128_column(18, 2, vec![None, None])).data_type().clone(), true)]
    #[case::no_decimal(
        DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
        false
    )]
    #[case::decimal256(DataType::Decimal256(18, 2), false)]
    #[case::list_view(DataType::ListView(decimal128_field("item", true)), false)]
    fn finds_decimal128_at_any_narrowable_depth(
        #[case] data_type: DataType,
        #[case] expected: bool,
    ) {
        let schema = Schema::new(vec![Field::new("c", data_type, true)]);
        assert_eq!(has_narrowable_decimal(&schema), expected);
    }

    #[rstest::rstest]
    #[case::struct_field(in_struct as fn(ArrayRef) -> ArrayRef, "c.amount")]
    #[case::list(in_list as fn(ArrayRef) -> ArrayRef, "c.item")]
    #[case::map(in_map as fn(ArrayRef) -> ArrayRef, "c.entries.value")]
    fn reports_the_path_of_a_nested_value_that_overflows(
        #[case] nest: fn(ArrayRef) -> ArrayRef,
        #[case] path: &str,
    ) {
        let source = nest(decimal128_column(
            18,
            2,
            vec![Some(1), Some(2), Some(1_000_000_000)],
        ));
        let target = nest(decimal32_column(vec![None, None, None]));

        let error = lance::Error::from(
            narrow_single_column(source, target.data_type().clone()).unwrap_err(),
        );
        assert!(
            matches!(error, lance::Error::InvalidInput { .. }),
            "{error}"
        );
        let error = error.to_string();
        assert!(
            error.contains(&format!("Column '{path}' cannot be narrowed")),
            "{error}"
        );
    }

    #[rstest::rstest]
    #[case::list_into_large_list(
        in_list(decimal128_column(18, 2, vec![Some(1), Some(2), Some(3)])),
        in_large_list(decimal32_column(vec![None, None, None])).data_type().clone()
    )]
    #[case::fixed_size_list_of_another_size(
        in_fixed_size_list(decimal128_column(18, 2, vec![Some(1), Some(2), Some(3)])),
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Decimal32(9, 2), true)),
            2,
        )
    )]
    #[case::struct_without_the_child(
        in_struct(decimal128_column(18, 2, vec![Some(1)])),
        DataType::Struct(vec![Field::new("other", DataType::Decimal32(9, 2), true)].into())
    )]
    fn leaves_nested_decimal128_alone_unless_the_shapes_match(
        #[case] source: ArrayRef,
        #[case] target: DataType,
    ) {
        let source_type = source.data_type().clone();
        let batch = RecordBatch::try_from_iter([("c", source)]).unwrap();
        let target = Schema::new(vec![Field::new("c", target, true)]);

        let reader = narrow_reader_for_lance(reader_of(batch), &target).unwrap();
        assert_eq!(reader.schema().field(0).data_type(), &source_type);
    }

    #[test]
    fn rejects_narrow_decimals_in_the_source_even_with_a_narrow_target() {
        let batch = decimal_batch();
        let target = Schema::new(vec![Field::new("d32", DataType::Decimal32(9, 2), true)]);

        let error = narrow_reader_for_lance(reader_of(batch), &target)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("Column 'd32'"), "{error}");
        assert!(error.contains("issues/11681"), "{error}");
    }
}
