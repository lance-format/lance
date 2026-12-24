// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow::compute::{CastOptions, can_cast_types};
use arrow_array::cast::AsArray;
use arrow_array::types::Float64Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, GenericListArray, OffsetSizeTrait,
    StructArray,
};
use arrow_buffer::BooleanBufferBuilder;
use arrow_cast::display::{ArrayFormatter, FormatOptions};
use arrow_cast::{cast, cast_with_options};
use arrow_schema::{DataType, FieldRef};
use arrow_select::nullif::nullif;

use crate::{Error, Result};

const STRICT: CastOptions<'static> = CastOptions {
    safe: false,
    format_options: FormatOptions::new(),
};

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

/// Returns the first value of `original` that `casted` does not represent.
fn first_unrepresentable(original: &ArrayRef, casted: &ArrayRef) -> Result<Option<String>> {
    use DataType::*;
    let index = match (original.data_type(), casted.data_type()) {
        (Dictionary(_, value_type), _) => {
            return first_unrepresentable(&cast(original, value_type)?, casted);
        }
        (_, Dictionary(_, value_type)) => {
            return first_unrepresentable(original, &cast(casted, value_type)?);
        }
        (Struct(_), Struct(_)) => {
            // The cast rewrite preserves the order of the projected children.
            for (original, casted) in original
                .as_struct()
                .columns()
                .iter()
                .zip(casted.as_struct().columns())
            {
                if let Some(value) = first_unrepresentable(original, casted)? {
                    return Ok(Some(value));
                }
            }
            return Ok(None);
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
