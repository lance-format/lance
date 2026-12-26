// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;

use arrow::compute::{CastOptions, can_cast_types};
use arrow_array::cast::AsArray;
use arrow_array::types::Float64Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, GenericListArray, MapArray, OffsetSizeTrait,
    StructArray,
};
use arrow_buffer::{BooleanBufferBuilder, OffsetBuffer};
use arrow_cast::display::{ArrayFormatter, FormatOptions};
use arrow_cast::{cast, cast_with_options};
use arrow_schema::{DataType, FieldRef};
use arrow_select::nullif::nullif;
use lance_core::datatypes::{Field, FieldId, LANCE_FIELD_ID_KEY, Schema};

use crate::{Error, Result};

const STRICT: CastOptions<'static> = CastOptions {
    safe: false,
    format_options: FormatOptions::new(),
};

/// Expands any cast targeting a descendant of a `Map` or packed struct to
/// rewrite the outermost such container under fresh field IDs.
///
/// The children of a map or a packed struct must stay together in one data
/// file, so casting any descendant rewrites the whole container.
pub(super) fn expand_container_cast_fields(
    dataset_schema: &Schema,
    new_schema: &mut Schema,
    cast_fields: Vec<(Field, Field)>,
    next_field_id: &mut i64,
) -> Result<Vec<(Field, Field)>> {
    let mut expanded = HashSet::new();
    let mut rewritten = Vec::with_capacity(cast_fields.len());
    for (old, new) in cast_fields {
        let Some(container_old) = outermost_single_file_container(dataset_schema, old.id)
            .filter(|container| container.id != old.id)
        else {
            rewritten.push((old, new));
            continue;
        };
        if !expanded.insert(container_old.id) {
            continue;
        }
        let container_dest = new_schema
            .mut_field_by_id(container_old.id)
            .ok_or_else(|| {
                Error::internal(format!(
                    "Could not find enclosing container field id {} while casting",
                    container_old.id
                ))
            })?;
        reset_field_ids(container_dest);
        container_dest.try_set_id(container_old.parent_id, next_field_id)?;
        rewritten.push((container_old.clone(), container_dest.clone()));
    }
    Ok(rewritten)
}

fn outermost_single_file_container(schema: &Schema, field_id: FieldId) -> Option<&Field> {
    schema
        .field_ancestry_by_id(field_id)?
        .into_iter()
        .find(|field| field.logical_type.is_map() || field.is_packed_struct())
}

fn reset_field_ids(field: &mut Field) {
    field.id = FieldId::UNASSIGNED;
    field.metadata.remove(LANCE_FIELD_ID_KEY);
    for child in &mut field.children {
        reset_field_ids(child);
    }
}

/// Casts the values of column `name` for `alter_columns`, failing if a value
/// cannot be represented in `to_type`.
///
/// `safe: false` only makes arrow fail on values it cannot convert at all,
/// such as an integer overflow. It still truncates timestamps to a coarser
/// unit, rounds decimals to a smaller scale and turns out-of-range floats into
/// infinity, so those are checked after the cast. Floats may still lose
/// precision: only a finite value that becomes infinite is rejected.
pub(super) fn cast_column(name: &str, column: &ArrayRef, to_type: &DataType) -> Result<ArrayRef> {
    let casted = cast_projected_column(column, to_type)?;
    if let Some(value) = first_unrepresentable(column, &casted)? {
        return Err(Error::invalid_input(format!(
            "Cannot cast column \"{}\" from {:?} to {:?}: value {} cannot be represented in the new type",
            name,
            column.data_type(),
            to_type,
            value
        )));
    }
    Ok(casted)
}

/// In a cast rewrite, both projections follow the original schema order.
fn cast_projected_column(column: &ArrayRef, to_type: &DataType) -> Result<ArrayRef> {
    if column.data_type() == to_type {
        return Ok(column.clone());
    }
    let fields = match (column.data_type(), to_type) {
        (DataType::Struct(_), DataType::Struct(fields)) => fields,
        // The list can be a projection wrapper around nested cast fields. Keep
        // its layout unchanged and recurse so struct children stay positional.
        (DataType::List(_), DataType::List(item)) => {
            return cast_projected_list::<i32>(column, item);
        }
        (DataType::LargeList(_), DataType::LargeList(item)) => {
            return cast_projected_list::<i64>(column, item);
        }
        (DataType::FixedSizeList(_, from_size), DataType::FixedSizeList(item, size))
            if from_size == size =>
        {
            let source = column.as_fixed_size_list();
            return Ok(std::sync::Arc::new(
                FixedSizeListArray::try_new_with_length(
                    item.clone(),
                    *size,
                    cast_projected_column(source.values(), item.data_type())?,
                    source.nulls().cloned(),
                    source.len(),
                )?,
            ));
        }
        (DataType::Map(_, _), DataType::Map(entries, keys_sorted)) => {
            return cast_projected_map(column, entries, *keys_sorted);
        }
        _ => return Ok(cast_with_options(column, to_type, &STRICT)?),
    };

    // A nested field can be renamed to another cast field's old name. Arrow's
    // struct cast can match those names and rewrite the wrong values.
    let source = column.as_struct();
    if source.num_columns() != fields.len() {
        return Err(Error::internal(format!(
            "Expected {} projected struct children while casting, got {}",
            fields.len(),
            source.num_columns()
        )));
    }
    let columns = source
        .columns()
        .iter()
        .zip(fields.iter())
        .map(|(child, target)| cast_projected_column(child, target.data_type()))
        .collect::<Result<Vec<_>>>()?;
    Ok(std::sync::Arc::new(StructArray::try_new_with_length(
        fields.clone(),
        columns,
        source.nulls().cloned(),
        source.len(),
    )?))
}

fn cast_projected_list<O: OffsetSizeTrait>(column: &ArrayRef, item: &FieldRef) -> Result<ArrayRef> {
    let source = column.as_list::<O>();
    let values = cast_projected_column(source.values(), item.data_type())?;
    Ok(std::sync::Arc::new(GenericListArray::<O>::try_new(
        item.clone(),
        source.offsets().clone(),
        values,
        source.nulls().cloned(),
    )?))
}

fn cast_projected_map(
    column: &ArrayRef,
    entries: &FieldRef,
    keys_sorted: bool,
) -> Result<ArrayRef> {
    let source = column.as_map();
    let offsets = source.offsets();
    let start = offsets[0] as usize;
    let end = offsets[source.len()] as usize;
    let (source_offsets, source_entries): (OffsetBuffer<i32>, ArrayRef) =
        if start == 0 && end == source.entries().len() {
            (
                offsets.clone(),
                std::sync::Arc::new(source.entries().clone()),
            )
        } else {
            let base = offsets[0];
            let rebased: Vec<i32> = offsets.iter().map(|&offset| offset - base).collect();
            (
                OffsetBuffer::new(rebased.into()),
                std::sync::Arc::new(source.entries().slice(start, end - start)),
            )
        };
    let casted_entries = cast_projected_column(&source_entries, entries.data_type())?;
    let casted_entries = casted_entries.as_struct_opt().ok_or_else(|| {
        Error::internal(format!(
            "Expected map entries struct while casting, got {:?}",
            casted_entries.data_type()
        ))
    })?;
    Ok(std::sync::Arc::new(MapArray::try_new(
        entries.clone(),
        source_offsets,
        casted_entries.clone(),
        source.nulls().cloned(),
        keys_sorted,
    )?))
}

/// Returns the first value of `original` that `casted` does not represent.
fn first_unrepresentable(original: &ArrayRef, casted: &ArrayRef) -> Result<Option<String>> {
    if original.data_type() == casted.data_type() {
        return Ok(None);
    }
    use DataType::*;
    let index = match (original.data_type(), casted.data_type()) {
        (Dictionary(_, value_type), _) => {
            return first_unrepresentable(&cast(original, value_type)?, casted);
        }
        (_, Dictionary(_, value_type)) => {
            return first_unrepresentable(original, &cast(casted, value_type)?);
        }
        (Struct(_), Struct(_)) => {
            let hidden = original
                .nulls()
                .filter(|nulls| nulls.null_count() > 0)
                .map(|nulls| BooleanArray::new(!nulls.inner(), None));
            // The cast rewrite preserves the order of the projected children.
            return first_unrepresentable_children(
                original.as_struct().columns(),
                casted.as_struct().columns(),
                hidden.as_ref(),
            );
        }
        (Map(_, _), Map(_, _)) => {
            let original_map = original.as_map();
            let casted_map = casted.as_map();
            let hidden = hidden_map_entries(original_map);
            let original_entries = visible_map_entries(original_map);
            let casted_entries = visible_map_entries(casted_map);
            return first_unrepresentable_children(
                original_entries.columns(),
                casted_entries.columns(),
                hidden.as_ref(),
            );
        }
        (
            List(item) | LargeList(item) | FixedSizeList(item, _),
            List(_) | LargeList(_) | FixedSizeList(_, _),
        ) => {
            // Lay the original items out like the casted ones (a cast to a fixed
            // size list pads null lists) so the two can be compared item by item.
            let layout = match casted.data_type() {
                LargeList(_) => LargeList(item.clone()),
                FixedSizeList(_, size) => FixedSizeList(item.clone(), *size),
                _ => List(item.clone()),
            };
            let original = cast_with_options(original, &layout, &STRICT)?;
            let hidden = hidden_list_values(&original)?;
            let original = mask(&visible_list_values(&original)?, &hidden)?;
            let casted = mask(&visible_list_values(casted)?, &hidden)?;
            return first_unrepresentable(&original, &casted);
        }
        (from, to) if from.is_floating() && to.is_floating() => {
            let original = cast(original, &Float64)?;
            let casted = cast(casted, &Float64)?;
            original
                .as_primitive::<Float64Type>()
                .iter()
                .zip(casted.as_primitive::<Float64Type>().iter())
                .position(|(original, casted)| {
                    original.is_some_and(f64::is_finite) && casted.is_some_and(f64::is_infinite)
                })
        }
        (from, to) if (from.is_temporal() || from.is_decimal()) && can_cast_types(to, from) => {
            // Adding a time zone to a timestamp shifts it from local time to UTC,
            // but removing one keeps the UTC value, so a round trip between them
            // does not return the original. Only the unit conversion can lose
            // values, so check that on its own.
            let casted = match (from, to) {
                (Timestamp(_, from_tz), Timestamp(unit, to_tz)) if from_tz != to_tz => {
                    cast_with_options(original, &Timestamp(*unit, from_tz.clone()), &STRICT)?
                }
                _ => casted.clone(),
            };
            let round_trip = cast(&casted, from)?;
            arrow_ord::cmp::distinct(original, &round_trip)?
                .values()
                .set_indices()
                .next()
        }
        _ => None,
    };
    index
        .map(|index| {
            Ok(
                ArrayFormatter::try_new(original.as_ref(), &FormatOptions::default())?
                    .value(index)
                    .to_string(),
            )
        })
        .transpose()
}

/// Returns `array` with the values marked in `hidden` set to null.
fn mask(array: &ArrayRef, hidden: &BooleanArray) -> Result<ArrayRef> {
    if hidden.true_count() == 0 {
        return Ok(array.clone());
    }
    Ok(nullif(array.as_ref(), hidden)?)
}

fn first_unrepresentable_children(
    original: &[ArrayRef],
    casted: &[ArrayRef],
    hidden: Option<&BooleanArray>,
) -> Result<Option<String>> {
    for (original, casted) in original.iter().zip(casted) {
        if original.data_type() == casted.data_type() {
            continue;
        }
        let value = if let Some(hidden) = hidden {
            let original = mask(original, hidden)?;
            let casted = mask(casted, hidden)?;
            first_unrepresentable(&original, &casted)?
        } else {
            first_unrepresentable(original, casted)?
        };
        if let Some(value) = value {
            return Ok(Some(value));
        }
    }
    Ok(None)
}

fn hidden_map_entries(array: &MapArray) -> Option<BooleanArray> {
    if array.null_count() == 0 {
        return None;
    }
    let offsets = array.offsets();
    let visible_len = (offsets[array.len()] - offsets[0]) as usize;
    let mut hidden = BooleanBufferBuilder::new(visible_len);
    for slot in 0..array.len() {
        hidden.append_n(
            (offsets[slot + 1] - offsets[slot]) as usize,
            array.is_null(slot),
        );
    }
    Some(BooleanArray::new(hidden.finish(), None))
}

fn visible_map_entries(array: &MapArray) -> StructArray {
    let offsets = array.offsets();
    let start = offsets[0] as usize;
    let end = offsets[array.len()] as usize;
    array.entries().slice(start, end - start)
}

/// Marks the items of a list that a reader cannot observe: the items of a null
/// slot. The mask lines up with [`visible_list_values`].
///
/// A fixed size list keeps the items of a null slot and arrow copies them when
/// it casts, so they have to be skipped or `[null, [1.5, 2.5]]` would be
/// refused for an infinity under the null.
fn hidden_list_values(array: &ArrayRef) -> Result<BooleanArray> {
    let mut hidden = BooleanBufferBuilder::new(visible_list_values(array)?.len());
    match array.data_type() {
        DataType::List(_) | DataType::LargeList(_) => {
            let offsets = list_offsets(array);
            for slot in 0..array.len() {
                hidden.append_n(offsets[slot + 1] - offsets[slot], array.is_null(slot));
            }
        }
        DataType::FixedSizeList(_, _) => {
            let size = array.as_fixed_size_list().value_length() as usize;
            for slot in 0..array.len() {
                hidden.append_n(size, array.is_null(slot));
            }
        }
        other => {
            return Err(Error::internal(format!(
                "Expected a list array while checking a cast, got {other:?}"
            )));
        }
    }
    Ok(BooleanArray::new(hidden.finish(), None))
}

/// Returns the items inside the offset window of a list.
///
/// A sliced list keeps its whole child array and only the offset window.
/// Whether a cast copies the items around the window depends on the arrow
/// version, so both sides of a comparison are cut to their own window.
fn visible_list_values(array: &ArrayRef) -> Result<ArrayRef> {
    let values = list_values(array)?;
    match array.data_type() {
        DataType::List(_) | DataType::LargeList(_) => {
            let offsets = list_offsets(array);
            let start = offsets[0];
            Ok(values.slice(start, offsets[array.len()] - start))
        }
        _ => Ok(values.clone()),
    }
}

fn list_offsets(array: &ArrayRef) -> Vec<usize> {
    match array.data_type() {
        DataType::LargeList(_) => array
            .as_list::<i64>()
            .offsets()
            .iter()
            .map(|offset| *offset as usize)
            .collect(),
        _ => array
            .as_list::<i32>()
            .offsets()
            .iter()
            .map(|offset| *offset as usize)
            .collect(),
    }
}

fn list_values(array: &ArrayRef) -> Result<&ArrayRef> {
    match array.data_type() {
        DataType::List(_) => Ok(array.as_list::<i32>().values()),
        DataType::LargeList(_) => Ok(array.as_list::<i64>().values()),
        DataType::FixedSizeList(_, _) => Ok(array.as_fixed_size_list().values()),
        other => Err(Error::internal(format!(
            "Expected a list array while checking a cast, got {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Int32Type, Int64Type};
    use arrow_array::{
        Array, ArrayRef, Decimal128Array, Float64Array, Int32Array, Int64Array, MapArray,
        StringArray, StructArray,
    };
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use arrow_schema::{DataType, Field as ArrowField, Fields};

    use super::cast_column;
    use crate::{Error, Result};

    fn map_ty(k: DataType, v: DataType) -> DataType {
        let ef = Fields::from(vec![
            ArrowField::new("key", k, false),
            ArrowField::new("value", v, true),
        ]);
        let f = Arc::new(ArrowField::new("entries", DataType::Struct(ef), false));
        DataType::Map(f, false)
    }

    fn map_arr(k: ArrayRef, v: ArrayRef, lens: &[usize], nulls: Option<NullBuffer>) -> ArrayRef {
        let ef = Fields::from(vec![
            ArrowField::new("key", k.data_type().clone(), false),
            ArrowField::new("value", v.data_type().clone(), true),
        ]);
        let entries = StructArray::try_new(ef.clone(), vec![k, v], None).unwrap();
        let f = Arc::new(ArrowField::new("entries", DataType::Struct(ef), false));
        let off = OffsetBuffer::from_lengths(lens.iter().copied());
        Arc::new(MapArray::try_new(f, off, entries, nulls, false).unwrap())
    }

    fn strs(v: &[&str]) -> ArrayRef {
        Arc::new(StringArray::from_iter_values(v.iter().copied()))
    }

    fn f64s(v: &[f64]) -> ArrayRef {
        Arc::new(Float64Array::from_iter_values(v.iter().copied()))
    }

    #[test]
    fn test_cast_map_rejects_unrepresentable_values() {
        let dec = Decimal128Array::from(vec![123])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let i1: ArrayRef = Arc::new(Int32Array::from(vec![1]));
        let inner = map_arr(i1, f64s(&[1e100]), &[1], None);
        let msg = "value 1e100 cannot be represented";
        let dm = map_arr(strs(&["a"]), Arc::new(dec), &[1], None);
        let nm = map_arr(strs(&["outer"]), inner, &[1], None);
        let (vf, kf) = (
            map_arr(strs(&["a", "b"]), f64s(&[1.5, 1e100]), &[1, 1], None),
            map_arr(f64s(&[1.5, 1e100]), strs(&["a", "b"]), &[1, 1], None),
        );
        let dm_ty = map_ty(DataType::Utf8, DataType::Decimal128(10, 0));
        let nm_ty = map_ty(DataType::Utf8, map_ty(DataType::Int32, DataType::Float32));
        for (values, to_type, expected) in [
            (vf, map_ty(DataType::Utf8, DataType::Float32), msg),
            (kf, map_ty(DataType::Float32, DataType::Utf8), msg),
            (dm, dm_ty, "value 1.23 cannot be represented"),
            (nm, nm_ty, msg),
        ] {
            let err = cast_column("m", &values, &to_type).unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
            assert!(err.to_string().contains(expected), "{err}");
        }
    }

    #[test]
    fn test_cast_map_ignores_hidden_entries_under_nulls() -> Result<()> {
        let nulls = Some(NullBuffer::from(vec![false, true]));
        let m = map_arr(f64s(&[1e300, 1.5]), f64s(&[1e300, 2.5]), &[1, 1], nulls);
        let c = cast_column("m", &m, &map_ty(DataType::Float32, DataType::Float32))?;
        assert!(c.as_map().is_null(0) && c.as_map().is_valid(1));
        let r1 = c.as_map().value(1);
        assert_eq!(r1.column(0).as_primitive::<Float32Type>().value(0), 1.5);
        assert_eq!(r1.column(1).as_primitive::<Float32Type>().value(0), 2.5);

        let sf = Fields::from(vec![ArrowField::new("f", DataType::Float64, true)]);
        let sn = Some(NullBuffer::from(vec![false, true, true]));
        let sv: ArrayRef = Arc::new(StructArray::try_new(
            sf,
            vec![f64s(&[1e300, 1.5, 1e300])],
            sn,
        )?);
        let mn = Some(NullBuffer::from(vec![true, false]));
        let sm = map_arr(strs(&["bad", "ok", "hidden"]), sv, &[2, 1], mn);
        let tf = ArrowField::new("f", DataType::Float32, true);
        let ty = map_ty(DataType::Utf8, DataType::Struct(Fields::from(vec![tf])));
        let cs = cast_column("m", &sm, &ty)?;
        let vals = cs.as_map().values().as_struct();
        assert!(cs.as_map().is_null(1) && vals.is_null(0));
        assert_eq!(vals.column(0).as_primitive::<Float32Type>().value(1), 1.5);
        Ok(())
    }

    #[test]
    fn test_cast_map_ignores_entries_outside_slice() -> Result<()> {
        let ks = strs(&["bad", "ok"]);
        let fm = map_arr(ks.clone(), f64s(&[1e300, 1.5]), &[1, 1], None);
        let f_ty = map_ty(DataType::Utf8, DataType::Float32);
        let cf = cast_column("m", &fm.slice(1, 1), &f_ty)?;
        let cf0 = cf.as_map().value(0);
        assert_eq!(cf.len(), 1);
        assert_eq!(cf0.column(1).as_primitive::<Float32Type>().value(0), 1.5);

        let iv: ArrayRef = Arc::new(Int64Array::from(vec![1_i64 << 40, 42]));
        let im = map_arr(ks, iv, &[1, 1], None);
        let i_ty = map_ty(DataType::Utf8, DataType::Int32);
        let ci = cast_column("m", &im.slice(1, 1), &i_ty)?;
        let ci0 = ci.as_map().value(0);
        assert_eq!(ci.len(), 1);
        assert_eq!(ci0.column(1).as_primitive::<Int32Type>().value(0), 42);
        Ok(())
    }

    #[test]
    fn test_cast_map_casts_struct_value_positionally_on_rename() -> Result<()> {
        let f = |n: &str, t: DataType| ArrowField::new(n, t, true);
        let vf = Fields::from(vec![f("a", DataType::Int32), f("b", DataType::Int32)]);
        let c0: ArrayRef = Arc::new(Int32Array::from(vec![1]));
        let c1: ArrayRef = Arc::new(Int32Array::from(vec![2]));
        let s: ArrayRef = Arc::new(StructArray::try_new(vf, vec![c0, c1], None)?);
        let map = map_arr(strs(&["k"]), s, &[1], None);
        let target = DataType::Struct(Fields::from(vec![
            f("b", DataType::Int64),
            f("a", DataType::Int32),
        ]));
        let c = cast_column("m", &map, &map_ty(DataType::Utf8, target))?;
        let vals = c.as_map().values().as_struct();
        assert_eq!(vals.fields()[0].name(), "b");
        assert_eq!(vals.column(0).as_primitive::<Int64Type>().value(0), 1);
        assert_eq!(vals.fields()[1].name(), "a");
        assert_eq!(vals.column(1).as_primitive::<Int32Type>().value(0), 2);
        Ok(())
    }
}
