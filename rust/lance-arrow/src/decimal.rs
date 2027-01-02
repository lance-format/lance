// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Recursive narrowing of `Decimal128` values into `Decimal32` and `Decimal64` targets.
//!
//! Clients without native 32 or 64-bit decimal vectors (such as Arrow Java) send
//! `Decimal128` data when writing into existing `Decimal32` or `Decimal64` columns.
//! This module narrows matching `Decimal128` leaves—at the top level or inside
//! `Struct`, `List`, `LargeList`, `FixedSizeList`, and `Map` containers—while
//! checking visible values against the target precision.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Decimal128Type;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, GenericListArray, LargeListArray, ListArray, MapArray,
    OffsetSizeTrait, PrimitiveArray, RecordBatch, RecordBatchOptions, StructArray,
};
use arrow_buffer::{BooleanBufferBuilder, NullBuffer, OffsetBuffer};
use arrow_cast::{CastOptions, cast_with_options};
use arrow_schema::{
    ArrowError, DECIMAL128_MAX_PRECISION, DataType, Field, FieldRef, Fields, Schema, SchemaRef,
};

/// Error returned when narrowing `Decimal128` values into `Decimal32` or `Decimal64`.
#[derive(Debug)]
pub enum NarrowDecimalError {
    /// A visible value exceeded the target decimal precision.
    Overflow {
        path: String,
        source: DataType,
        target: DataType,
        error: ArrowError,
    },
    /// Any other Arrow error while rebuilding the array or batch.
    Arrow(ArrowError),
}

impl fmt::Display for NarrowDecimalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow {
                path,
                source,
                target,
                error,
            } => write!(
                f,
                "Column '{path}' cannot be narrowed from {source} to {target} for Lance: {error}"
            ),
            Self::Arrow(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for NarrowDecimalError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Overflow { error, .. } | Self::Arrow(error) => Some(error),
        }
    }
}

impl From<ArrowError> for NarrowDecimalError {
    fn from(error: ArrowError) -> Self {
        Self::Arrow(error)
    }
}

/// Whether `schema` contains a `Decimal128` value at any depth that [`narrowed_schema`]
/// can narrow, so a write needs the target schema to decide whether to convert it.
pub fn has_narrowable_decimal(schema: &Schema) -> bool {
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

/// The path below `data_type` and the type of its first `Decimal32` or `Decimal64`.
pub fn find_narrow_decimal(data_type: &DataType) -> Option<(Vec<String>, DataType)> {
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

/// The type `source` is cast to so its `Decimal128` values match the `Decimal32` or
/// `Decimal64` values of `target`, or `None` when nothing changes.
///
/// Decimals may sit inside structs, lists, large lists, fixed-size lists, and maps of
/// the same kind in both types. Struct children are matched by name, and the result
/// keeps the source's child order, names, nullability, and metadata. The scales must
/// be equal: a cast would round silently when the scale shrinks, so a scale mismatch
/// is left to the write to reject as a schema mismatch.
pub fn narrowed_type(source: &DataType, target: &DataType) -> Option<DataType> {
    let narrowed_field = |source: &FieldRef, target: &FieldRef| {
        narrowed_type(source.data_type(), target.data_type())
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

/// `source` with its `Decimal128` values retyped to the `Decimal32`/`Decimal64` values
/// of the field of the same name in `target` (see [`narrowed_type`]), or `None` when no
/// field changes. Field order, nullability, and metadata stay those of `source`, which
/// may cover only a subset of `target`'s columns in any order.
pub fn narrowed_schema(source: &Schema, target: &Schema) -> Option<SchemaRef> {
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
                .and_then(|target_type| narrowed_type(field.data_type(), target_type));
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

/// Narrows `batch` into `schema` (as produced by [`narrowed_schema`]), rejecting any
/// visible value outside its target precision instead of turning it into null.
pub fn narrow_batch(
    batch: RecordBatch,
    schema: &SchemaRef,
) -> std::result::Result<RecordBatch, NarrowDecimalError> {
    if batch.num_columns() != schema.fields().len() {
        return Err(ArrowError::SchemaError(format!(
            "A batch with {} columns does not match its schema with {} fields",
            batch.num_columns(),
            schema.fields().len()
        ))
        .into());
    }
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(column, field)| narrow_array(column, field.data_type(), field.name()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        columns,
        &options,
    )?)
}

/// Narrows `column` into `target` for a top-level or nested field at `path`.
pub fn narrow_array(
    column: &ArrayRef,
    target: &DataType,
    path: &str,
) -> std::result::Result<ArrayRef, NarrowDecimalError> {
    narrow_array_with_fallback(column, target, path, None, &|column, target, path, _| {
        Err(ArrowError::SchemaError(format!(
            "Column '{path}' cannot be narrowed from {} to {target}",
            column.data_type()
        ))
        .into())
    })
}

/// [`narrow_array`] with a caller-supplied fallback for containers outside the standard
/// write-path types (such as SQL-only container types in aggregate states).
///
/// `visible` marks slots visible through ancestor containers (`None` means every slot is
/// visible). Standard containers combine `visible` with their own null/offset masks before
/// recursing or invoking `fallback`. Hidden decimal values are written as zero without
/// precision checks.
pub fn narrow_array_with_fallback<F>(
    column: &ArrayRef,
    target: &DataType,
    path: &str,
    visible: Option<&NullBuffer>,
    fallback: &F,
) -> std::result::Result<ArrayRef, NarrowDecimalError>
where
    F: Fn(
        &ArrayRef,
        &DataType,
        &str,
        Option<&NullBuffer>,
    ) -> std::result::Result<ArrayRef, NarrowDecimalError>,
{
    if column.data_type() == target {
        return Ok(column.clone());
    }
    if matches!(column.data_type(), DataType::Decimal128(..))
        && narrowed_type(column.data_type(), target).is_some()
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
                    narrow_array_with_fallback(
                        child,
                        field.data_type(),
                        &child_path(field.name()),
                        visible.as_ref(),
                        fallback,
                    )
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(Arc::new(StructArray::try_new(
                fields.clone(),
                children,
                array.nulls().cloned(),
            )?))
        }
        (DataType::List(_), DataType::List(item)) => {
            let array = column.as_list::<i32>();
            let values = narrow_list_values(array, item, path, visible.as_ref(), fallback)?;
            Ok(Arc::new(ListArray::try_new(
                item.clone(),
                array.offsets().clone(),
                values,
                array.nulls().cloned(),
            )?))
        }
        (DataType::LargeList(_), DataType::LargeList(item)) => {
            let array = column.as_list::<i64>();
            let values = narrow_list_values(array, item, path, visible.as_ref(), fallback)?;
            Ok(Arc::new(LargeListArray::try_new(
                item.clone(),
                array.offsets().clone(),
                values,
                array.nulls().cloned(),
            )?))
        }
        (DataType::FixedSizeList(_, size), DataType::FixedSizeList(item, target_size))
            if size == target_size =>
        {
            let array = column.as_fixed_size_list();
            let value_visible = visible.filter(|_| *size > 0).map(|visible| {
                let size = *size as usize;
                NullBuffer::from_iter((0..array.values().len()).map(|i| visible.is_valid(i / size)))
            });
            let values = narrow_array_with_fallback(
                array.values(),
                item.data_type(),
                &child_path(item.name()),
                value_visible.as_ref(),
                fallback,
            )?;
            // A size-0 list has no values to infer its length from.
            Ok(Arc::new(FixedSizeListArray::try_new_with_length(
                item.clone(),
                *size,
                values,
                array.nulls().cloned(),
                array.len(),
            )?))
        }
        (DataType::Map(_, source_sorted), DataType::Map(entries, sorted))
            if source_sorted == sorted =>
        {
            let array = column.as_map();
            let entry_visible = visible_list_values(
                array.offsets(),
                array.entries().len(),
                visible.as_ref(),
                path,
            )?;
            let narrowed = narrow_array_with_fallback(
                &(Arc::new(array.entries().clone()) as ArrayRef),
                entries.data_type(),
                &child_path(entries.name()),
                entry_visible.as_ref(),
                fallback,
            )?;
            let narrowed_entries = narrowed
                .as_struct_opt()
                .ok_or_else(|| {
                    ArrowError::SchemaError(format!(
                        "Column '{}' expected Map entries struct, got {}",
                        child_path(entries.name()),
                        narrowed.data_type()
                    ))
                })?
                .clone();
            Ok(Arc::new(MapArray::try_new(
                entries.clone(),
                array.offsets().clone(),
                narrowed_entries,
                array.nulls().cloned(),
                *sorted,
            )?))
        }
        _ => fallback(column, target, path, visible.as_ref()),
    }
}

/// Casts `Decimal128` values to `target`, rejecting any visible value outside its
/// precision. The result keeps the source's validity.
fn narrow_decimal(
    decimal: &PrimitiveArray<Decimal128Type>,
    target: &DataType,
    path: &str,
    visible: Option<&NullBuffer>,
) -> std::result::Result<ArrayRef, NarrowDecimalError> {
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
    .map_err(|error| NarrowDecimalError::Overflow {
        path: path.to_string(),
        source: decimal.data_type().clone(),
        target: target.clone(),
        error,
    })?;
    if visible.is_none() {
        return Ok(narrowed);
    }
    // The cast left hidden slots as zeros. Put back the source's own validity.
    Ok(arrow_array::make_array(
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

fn narrow_list_values<O: OffsetSizeTrait, F>(
    array: &GenericListArray<O>,
    item: &FieldRef,
    path: &str,
    visible: Option<&NullBuffer>,
    fallback: &F,
) -> std::result::Result<ArrayRef, NarrowDecimalError>
where
    F: Fn(
        &ArrayRef,
        &DataType,
        &str,
        Option<&NullBuffer>,
    ) -> std::result::Result<ArrayRef, NarrowDecimalError>,
{
    let values_visible = visible_list_values(array.offsets(), array.values().len(), visible, path)?;
    narrow_array_with_fallback(
        array.values(),
        item.data_type(),
        &format!("{path}.{}", item.name()),
        values_visible.as_ref(),
        fallback,
    )
}

/// Which of a list's `values_len` values belong to a visible entry, or `None` when
/// all of them do. Validates offset bounds and monotonicity up front so malformed
/// FFI-imported arrays return a schema error instead of panicking or overflowing.
fn visible_list_values<O: OffsetSizeTrait>(
    offsets: &OffsetBuffer<O>,
    values_len: usize,
    visible: Option<&NullBuffer>,
    path: &str,
) -> std::result::Result<Option<NullBuffer>, NarrowDecimalError> {
    let Some(&first_raw) = offsets.first() else {
        return Err(
            ArrowError::SchemaError(format!("Column '{path}' has empty list offsets")).into(),
        );
    };
    let Some(first) = first_raw.to_usize() else {
        return Err(ArrowError::SchemaError(format!(
            "Column '{path}' has negative list offset {first_raw:?} at index 0"
        ))
        .into());
    };
    if first > values_len {
        return Err(ArrowError::SchemaError(format!(
            "Column '{path}' list offset {first} exceeds values length {values_len} at index 0"
        ))
        .into());
    }
    let mut prev = first;
    for (idx, &raw) in offsets.iter().enumerate().skip(1) {
        let Some(end) = raw.to_usize() else {
            return Err(ArrowError::SchemaError(format!(
                "Column '{path}' has negative list offset {raw:?} at index {idx}"
            ))
            .into());
        };
        if end < prev {
            return Err(ArrowError::SchemaError(format!(
                "Column '{path}' has non-monotonic list offset {end} after {prev} at index {idx}"
            ))
            .into());
        }
        if end > values_len {
            return Err(ArrowError::SchemaError(format!(
                "Column '{path}' list offset {end} exceeds values length {values_len} at index {idx}"
            ))
            .into());
        }
        prev = end;
    }
    let last = prev;
    if visible.is_none() && first == 0 && last == values_len {
        return Ok(None);
    }
    let mut builder = BooleanBufferBuilder::new(values_len);
    builder.append_n(first, false);
    for (entry, window) in offsets.windows(2).enumerate() {
        let (start, end) = (window[0].as_usize(), window[1].as_usize());
        builder.append_n(end - start, visible.is_none_or(|v| v.is_valid(entry)));
    }
    builder.append_n(values_len - last, false);
    Ok(Some(NullBuffer::new(builder.finish())))
}

#[cfg(test)]
mod tests {
    use arrow_array::types::Int32Type;
    use arrow_array::{Decimal32Array, Decimal128Array, Int32Array};
    use arrow_cast::cast;
    use rstest::rstest;

    use super::*;

    const OVERFLOW: i128 = 1_000_000_000;

    fn decimal128_column(precision: u8, scale: i8, values: Vec<Option<i128>>) -> ArrayRef {
        Arc::new(
            Decimal128Array::from(values)
                .with_precision_and_scale(precision, scale)
                .unwrap(),
        )
    }

    fn decimal32_column(values: Vec<Option<i32>>) -> ArrayRef {
        Arc::new(
            Decimal32Array::from(values)
                .with_precision_and_scale(9, 2)
                .unwrap(),
        )
    }

    fn decimal128_field(name: &str, nullable: bool) -> FieldRef {
        Arc::new(Field::new(name, DataType::Decimal128(18, 2), nullable))
    }

    fn decimal32_field(name: &str, nullable: bool) -> FieldRef {
        Arc::new(Field::new(name, DataType::Decimal32(9, 2), nullable))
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

    fn narrow_single_column(
        source: ArrayRef,
        target: DataType,
    ) -> std::result::Result<RecordBatch, NarrowDecimalError> {
        let batch = RecordBatch::try_from_iter([("c", source)]).unwrap();
        let target_schema = Schema::new(vec![Field::new("c", target, true)]);
        match narrowed_schema(batch.schema_ref(), &target_schema) {
            Some(schema) => narrow_batch(batch, &schema),
            None => Ok(batch),
        }
    }

    #[rstest]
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

        let schema = narrowed_schema(batch.schema_ref(), &target).unwrap();
        assert_eq!(schema.field(0).data_type(), &DataType::Int32);
        assert_eq!(schema.field(1).data_type(), &column_type);
        let narrowed = narrow_batch(batch, &schema).unwrap();
        assert_eq!(narrowed.column(1).data_type(), &column_type);
        let round_trip = cast(narrowed.column(1), &DataType::Decimal128(38, 2)).unwrap();
        assert_eq!(&round_trip, &values);
    }

    #[rstest]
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
        let schema = narrowed_schema(batch.schema_ref(), &target).unwrap();

        let err = narrow_batch(batch, &schema).unwrap_err();
        assert!(matches!(err, NarrowDecimalError::Overflow { .. }), "{err}");
        let message = err.to_string();
        assert!(
            message.contains("Column 'd' cannot be narrowed"),
            "{message}"
        );
        assert!(message.contains("for Lance"), "{message}");
    }

    #[test]
    fn ignores_values_behind_decimal128_nulls_when_narrowing() {
        let nulls = NullBuffer::from(vec![true, false, true]);
        let values = Decimal128Array::new(vec![7, 3_000_000_000, -8].into(), Some(nulls))
            .with_precision_and_scale(9, -2)
            .unwrap();
        let batch = RecordBatch::try_from_iter([("d", Arc::new(values) as ArrayRef)]).unwrap();
        let target = Schema::new(vec![Field::new("d", DataType::Decimal32(9, -2), true)]);
        let schema = narrowed_schema(batch.schema_ref(), &target).unwrap();

        let narrowed = narrow_batch(batch, &schema).unwrap();
        let expected = Decimal32Array::from(vec![Some(7), None, Some(-8)])
            .with_precision_and_scale(9, -2)
            .unwrap();
        assert_eq!(narrowed.column(0).as_ref(), &expected);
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

        let schema = narrowed_schema(batch.schema_ref(), &target).unwrap();
        assert_eq!(schema.fields().len(), 2);
        assert_eq!(schema.field(0).name(), "d");
        assert_eq!(schema.field(0).data_type(), &DataType::Decimal64(18, 2));
        assert!(!schema.field(0).is_nullable());
        assert_eq!(schema.field(1).data_type(), &DataType::Int32);
        let narrowed = narrow_batch(batch, &schema).unwrap();
        assert_eq!(narrowed.schema(), schema);
        assert_eq!(narrowed.column(1).as_primitive::<Int32Type>().value(1), 20);
    }

    #[rstest]
    #[case::scale_mismatch(DataType::Decimal128(38, 3), "d", DataType::Decimal32(9, 2))]
    #[case::absent_from_target(DataType::Decimal128(38, 2), "other", DataType::Decimal32(9, 2))]
    #[case::target_is_decimal128(DataType::Decimal128(38, 2), "d", DataType::Decimal128(20, 2))]
    #[case::target_is_not_decimal(DataType::Decimal128(38, 2), "d", DataType::Int32)]
    fn leaves_decimal128_alone_unless_the_target_is_a_matching_narrow_decimal(
        #[case] source_type: DataType,
        #[case] target_name: &str,
        #[case] target_type: DataType,
    ) {
        let source = Schema::new(vec![Field::new("d", source_type, true)]);
        let target = Schema::new(vec![Field::new(target_name, target_type, true)]);
        assert!(narrowed_schema(&source, &target).is_none());
    }

    #[rstest]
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

    fn hidden_null_struct() -> (ArrayRef, ArrayRef) {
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

    #[rstest]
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

    #[rstest]
    #[case::non_null(None)]
    #[case::nullable(Some(NullBuffer::from(vec![true, false, true])))]
    fn keeps_the_length_of_a_zero_size_fixed_size_list(#[case] nulls: Option<NullBuffer>) {
        let source = FixedSizeListArray::new_null(decimal128_field("item", true), 0, 3);
        let source = Arc::new(
            FixedSizeListArray::try_new_with_length(
                decimal128_field("item", true),
                0,
                source.values().clone(),
                nulls.clone(),
                3,
            )
            .unwrap(),
        ) as ArrayRef;
        let target = DataType::FixedSizeList(decimal32_field("item", true), 0);

        let batch = narrow_single_column(source, target.clone()).unwrap();
        assert_eq!(batch["c"].data_type(), &target);
        assert_eq!(batch["c"].len(), 3);
        assert_eq!(batch["c"].nulls(), nulls.as_ref());
    }

    #[rstest]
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

    #[rstest]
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
            vec![Some(1), Some(2), Some(OVERFLOW)],
        ));
        let target = nest(decimal32_column(vec![None, None, None]));

        let err = narrow_single_column(source, target.data_type().clone()).unwrap_err();
        assert!(matches!(err, NarrowDecimalError::Overflow { .. }), "{err}");
        let message = err.to_string();
        assert!(
            message.contains(&format!("Column '{path}' cannot be narrowed")),
            "{message}"
        );
    }

    #[rstest]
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

        assert!(narrowed_schema(batch.schema_ref(), &target).is_none());
        assert_eq!(batch.schema().field(0).data_type(), &source_type);
    }

    #[rstest]
    #[case::empty(0)]
    #[case::five_rows(5)]
    fn narrow_batch_preserves_zero_column_row_count(#[case] num_rows: usize) {
        let schema = Arc::new(Schema::empty());
        let options = RecordBatchOptions::new().with_row_count(Some(num_rows));
        let batch = RecordBatch::try_new_with_options(schema.clone(), vec![], &options).unwrap();

        let narrowed = narrow_batch(batch, &schema).unwrap();
        assert_eq!(narrowed.num_columns(), 0);
        assert_eq!(narrowed.num_rows(), num_rows);
    }

    #[test]
    fn narrow_batch_rejects_column_count_mismatch() {
        let batch =
            RecordBatch::try_from_iter([("d", decimal128_column(18, 2, vec![Some(100)]))]).unwrap();
        let target = Arc::new(Schema::empty());

        let err = narrow_batch(batch, &target).unwrap_err();
        assert!(
            matches!(err, NarrowDecimalError::Arrow(ArrowError::SchemaError(_))),
            "{err}"
        );
    }

    #[test]
    fn narrowed_schema_preserves_schema_and_field_metadata() {
        let field_meta = HashMap::from([("k".to_string(), "v".to_string())]);
        let schema_meta = HashMap::from([("sk".to_string(), "sv".to_string())]);
        let source = Schema::new_with_metadata(
            vec![
                Field::new("d", DataType::Decimal128(38, 2), true)
                    .with_metadata(field_meta.clone()),
                Field::new(
                    "s",
                    DataType::Struct(
                        vec![
                            Field::new("a", DataType::Decimal128(38, 2), true)
                                .with_metadata(field_meta.clone()),
                        ]
                        .into(),
                    ),
                    true,
                )
                .with_metadata(field_meta.clone()),
            ],
            schema_meta.clone(),
        );
        let target = Schema::new(vec![
            Field::new("d", DataType::Decimal32(9, 2), true),
            Field::new(
                "s",
                DataType::Struct(vec![Field::new("a", DataType::Decimal64(18, 2), true)].into()),
                true,
            ),
        ]);

        let narrowed = narrowed_schema(&source, &target).unwrap();
        assert_eq!(narrowed.metadata(), &schema_meta);
        assert_eq!(narrowed.field(0).metadata(), &field_meta);
        assert_eq!(narrowed.field(1).metadata(), &field_meta);
        let DataType::Struct(children) = narrowed.field(1).data_type() else {
            panic!("expected struct");
        };
        assert_eq!(children[0].metadata(), &field_meta);
    }

    #[rstest]
    #[case::decimal32(DataType::Decimal32(9, 2), Some((vec![], DataType::Decimal32(9, 2))))]
    #[case::decimal64(DataType::Decimal64(18, 2), Some((vec![], DataType::Decimal64(18, 2))))]
    #[case::decimal128(DataType::Decimal128(18, 2), None)]
    #[case::int32(DataType::Int32, None)]
    #[case::struct_field(
        DataType::Struct(vec![decimal32_field("amount", true)].into()),
        Some((vec!["amount".to_string()], DataType::Decimal32(9, 2)))
    )]
    #[case::list(
        DataType::List(decimal32_field("item", true)),
        Some((vec!["item".to_string()], DataType::Decimal32(9, 2)))
    )]
    #[case::large_list(
        DataType::LargeList(decimal32_field("item", true)),
        Some((vec!["item".to_string()], DataType::Decimal32(9, 2)))
    )]
    #[case::list_view(
        DataType::ListView(decimal32_field("item", true)),
        Some((vec!["item".to_string()], DataType::Decimal32(9, 2)))
    )]
    #[case::large_list_view(
        DataType::LargeListView(decimal32_field("item", true)),
        Some((vec!["item".to_string()], DataType::Decimal32(9, 2)))
    )]
    #[case::fixed_size_list(
        DataType::FixedSizeList(decimal32_field("item", true), 2),
        Some((vec!["item".to_string()], DataType::Decimal32(9, 2)))
    )]
    #[case::map(
        DataType::Map(
            Arc::new(Field::new(
                "entries",
                DataType::Struct(
                    vec![
                        Field::new("key", DataType::Int32, false),
                        Field::new("value", DataType::Decimal64(18, 2), true),
                    ]
                    .into(),
                ),
                false,
            )),
            false,
        ),
        Some((vec!["entries".to_string(), "value".to_string()], DataType::Decimal64(18, 2)))
    )]
    #[case::dictionary(
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Decimal32(9, 2))),
        Some((vec![], DataType::Decimal32(9, 2)))
    )]
    #[case::run_end_encoded(
        DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int32, false)),
            decimal32_field("values", true),
        ),
        Some((vec!["values".to_string()], DataType::Decimal32(9, 2)))
    )]
    #[case::union(
        DataType::Union(
            arrow_schema::UnionFields::try_new(
                vec![0, 1],
                vec![
                    Field::new("a", DataType::Int32, true),
                    Field::new("b", DataType::Decimal32(9, 2), true),
                ],
            )
            .unwrap(),
            arrow_schema::UnionMode::Sparse,
        ),
        Some((vec!["b".to_string()], DataType::Decimal32(9, 2)))
    )]
    fn find_narrow_decimal_discovers_all_container_types(
        #[case] data_type: DataType,
        #[case] expected: Option<(Vec<String>, DataType)>,
    ) {
        assert_eq!(find_narrow_decimal(&data_type), expected);
    }

    #[test]
    fn narrow_array_rejects_mismatched_types_and_map_sorted_flag() {
        let source = in_map(decimal128_column(
            18,
            2,
            vec![Some(100), Some(200), Some(300)],
        ));
        let DataType::Map(entries, _) = in_map(decimal32_column(vec![None, None, None]))
            .data_type()
            .clone()
        else {
            panic!("expected map");
        };
        // Source map has keys_sorted = false, target requires keys_sorted = true.
        let sorted_target = DataType::Map(entries, true);
        let err = narrow_array(&source, &sorted_target, "m").unwrap_err();
        assert!(
            matches!(err, NarrowDecimalError::Arrow(ArrowError::SchemaError(_))),
            "{err}"
        );
        assert!(err.to_string().contains("Column 'm'"), "{err}");

        // Scale mismatch also fails in narrow_array's default fallback.
        let dec = decimal128_column(18, 3, vec![Some(100)]);
        let err = narrow_array(&dec, &DataType::Decimal32(9, 2), "d").unwrap_err();
        assert!(
            matches!(err, NarrowDecimalError::Arrow(ArrowError::SchemaError(_))),
            "{err}"
        );
    }

    #[test]
    fn narrow_array_with_fallback_propagates_parent_visibility_mask() {
        let nulls = Some(NullBuffer::from(vec![true, false]));
        let child: ArrayRef = Arc::new(Int32Array::from(vec![10, 20]));
        let source: ArrayRef = Arc::new(StructArray::new(
            vec![Arc::new(Field::new("x", DataType::Int32, true))].into(),
            vec![child],
            nulls,
        ));
        let target = DataType::Struct(vec![Field::new("x", DataType::Int64, true)].into());

        let observed_visible: std::cell::RefCell<Option<Vec<bool>>> = std::cell::RefCell::new(None);
        let result =
            narrow_array_with_fallback(&source, &target, "s", None, &|col, tgt, path, visible| {
                assert_eq!(path, "s.x");
                assert_eq!(tgt, &DataType::Int64);
                *observed_visible.borrow_mut() =
                    visible.map(|v| (0..col.len()).map(|i| v.is_valid(i)).collect());
                Ok(cast(col, tgt)?)
            })
            .unwrap();
        assert_eq!(*observed_visible.borrow(), Some(vec![true, false]));
        assert_eq!(result.data_type(), &target);
    }

    #[test]
    fn narrow_array_with_fallback_errors_instead_of_panicking_on_non_struct_map_entries() {
        let source = in_map(decimal128_column(18, 2, vec![Some(1), Some(2), Some(3)]));
        let bad_entries = Arc::new(Field::new("entries", DataType::Int32, false));
        let target = DataType::Map(bad_entries, false);

        let err = narrow_array_with_fallback(&source, &target, "m", None, &|col, _, _, _| {
            Ok(Arc::new(Int32Array::from(vec![0; col.len()])) as ArrayRef)
        })
        .unwrap_err();
        assert!(
            matches!(err, NarrowDecimalError::Arrow(ArrowError::SchemaError(_))),
            "{err}"
        );
        assert!(err.to_string().contains("Map entries struct"), "{err}");
    }

    #[rstest]
    #[case::out_of_bounds(vec![0i32, 10], "exceeds values length")]
    #[case::negative_offset(vec![-1i32, 2], "negative list offset")]
    #[case::non_monotonic(vec![2i32, 1], "non-monotonic list offset")]
    #[case::interior_non_monotonic_fast_path(vec![0i32, 5, 2], "exceeds values length")]
    #[case::interior_non_monotonic_in_bounds(vec![0i32, 2, 1, 2], "non-monotonic list offset")]
    #[case::zero_len_sliced_oob(vec![10i32], "exceeds values length")]
    fn narrow_array_rejects_malformed_list_offsets_without_panicking(
        #[case] offsets: Vec<i32>,
        #[case] expected_msg: &str,
    ) {
        use arrow_buffer::Buffer;
        use arrow_data::ArrayData;

        let values = decimal128_column(18, 2, vec![Some(100), Some(200)]);
        let len = offsets.len().saturating_sub(1);
        // SAFETY: mirrors FFI import (`ArrayData::new_unchecked`) to test bounds checks.
        let malformed_data = unsafe {
            ArrayData::builder(DataType::List(decimal128_field("item", true)))
                .len(len)
                .buffers(vec![Buffer::from_slice_ref(&offsets)])
                .child_data(vec![values.to_data()])
                .build_unchecked()
        };
        let malformed = arrow_array::make_array(malformed_data);
        let target = DataType::List(decimal32_field("item", true));

        let err = narrow_array(&malformed, &target, "l").unwrap_err();
        assert!(
            matches!(err, NarrowDecimalError::Arrow(ArrowError::SchemaError(_))),
            "{err}"
        );
        let message = err.to_string();
        assert!(message.contains("Column 'l'"), "{message}");
        assert!(message.contains(expected_msg), "{message}");
    }

    #[test]
    fn narrow_array_rejects_malformed_map_offsets_without_panicking() {
        use arrow_buffer::Buffer;
        use arrow_data::ArrayData;

        let keys: ArrayRef = Arc::new(Int32Array::from(vec![1, 2]));
        let values = decimal128_column(18, 2, vec![Some(100), Some(200)]);
        let entries = StructArray::from(vec![
            (Arc::new(Field::new("key", DataType::Int32, false)), keys),
            (decimal128_field("value", true), values),
        ]);
        let entries_field = Arc::new(Field::new("entries", entries.data_type().clone(), false));
        // SAFETY: mirrors FFI import (`ArrayData::new_unchecked`) to test bounds checks.
        let malformed_data = unsafe {
            ArrayData::builder(DataType::Map(entries_field, false))
                .len(1)
                .buffers(vec![Buffer::from_slice_ref([0i32, 10])])
                .child_data(vec![entries.to_data()])
                .build_unchecked()
        };
        let malformed = arrow_array::make_array(malformed_data);
        let target_entries = Arc::new(Field::new(
            "entries",
            DataType::Struct(
                vec![
                    Field::new("key", DataType::Int32, false),
                    Field::new("value", DataType::Decimal32(9, 2), true),
                ]
                .into(),
            ),
            false,
        ));
        let target = DataType::Map(target_entries, false);

        let err = narrow_array(&malformed, &target, "m").unwrap_err();
        assert!(
            matches!(err, NarrowDecimalError::Arrow(ArrowError::SchemaError(_))),
            "{err}"
        );
        let message = err.to_string();
        assert!(message.contains("Column 'm'"), "{message}");
        assert!(message.contains("exceeds values length"), "{message}");
    }

    #[test]
    fn narrow_array_handles_zero_len_sliced_list_with_hidden_overflow() {
        let source: ArrayRef = Arc::new(ListArray::new(
            decimal128_field("item", true),
            OffsetBuffer::new(vec![1i32].into()),
            decimal128_column(18, 2, vec![Some(OVERFLOW), Some(OVERFLOW)]),
            None,
        ));
        let target = DataType::List(decimal32_field("item", true));

        let narrowed = narrow_array(&source, &target, "l").unwrap();
        assert_eq!(narrowed.len(), 0);
        assert_eq!(narrowed.data_type(), &target);
    }
}
