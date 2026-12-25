// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Choosing and materializing the placeholder ("blank") values that restore deleted
//! rows when a fragment's columns are rewritten. See [`super::DeletionRestorer`].

use std::{collections::HashMap, sync::Arc};

use arrow_array::cast::AsArray;
use arrow_array::make_array;
use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, FixedSizeListArray, GenericListArray,
    LargeBinaryArray, LargeStringArray, MapArray, OffsetSizeTrait, RecordBatch, StringArray,
    StringViewArray, StructArray, UInt8Array, UInt32Array, new_empty_array, new_null_array,
};
use arrow_buffer::{NullBuffer, NullBufferBuilder, OffsetBuffer};
use arrow_data::transform::MutableArrayData;
use arrow_schema::{ArrowError, DataType, Field as ArrowField};
use arrow_select::dictionary::garbage_collect_any_dictionary;
use arrow_select::interleave::interleave;
use lance_arrow::FieldExt;
use lance_arrow::dictionary::trim_batch_dictionaries;
use lance_core::datatypes::{BlobKind, BlobV2Layout, Field as LanceField};
use lance_core::{Error, Result, datatypes::Schema};
use lance_file::version::ConcreteFileVersion;

/// Materialize the one-row source that later blank-only batches copy from.
///
/// [`super::DeletionRestorer::take_pending_blanks_with_plans`] appends this row to the
/// blanks and then slices it back off, so the source row itself never reaches the output.
/// A blank's value comes from its plan -- a filler, or rebuilt empty offsets -- not from
/// the source, for every plan except [`BlankPlan::Take`] and [`BlankPlan::FixedSizeList`],
/// which read the source row. So only those two keep the row's bytes.
///
/// This shrinks every other column, recursively, to an empty one-row stand-in of the same
/// type: a top-level or nested [`BlankPlan::Interleave`] column becomes its filler; a
/// `List`/`Map` becomes a single empty row (its child dropped); a `Struct` recurses per
/// child. Without this a multi-megabyte first live value -- the `data` of an empty-inline
/// blob blank, a list's items, a view's buffers -- would be retained behind a single blank
/// and deep-copied into every blank-only batch. Rebuilding preserves each column's type, so
/// [`blank_plans`] derives the identical plan on the compacted source. Dictionaries behind
/// a `Take` are still garbage collected.
///
/// A column that falls back to `Take` (an unstorable map, a blob layout that cannot take
/// the empty-inline descriptor) or plans as `FixedSizeList` keeps the whole row, including
/// any variable-width bytes in it. That is bounded to one row and is what every blank
/// copied before this optimization.
pub(super) fn compact_blank_source(
    source: &RecordBatch,
    storage_version: ConcreteFileVersion,
    write_schema: Option<&Schema>,
) -> Result<RecordBatch> {
    debug_assert_eq!(source.num_rows(), 1);
    // The caller's dictionaries can hold more entries than their keys address, and the
    // `take` below panics on a list or map of one.
    let source = trim_batch_dictionaries(source.clone());
    // Unlike `apply_blank_plan`, this can use arrow's validating `take`: the source row
    // was read back from storage, and the map decoder builds maps with
    // `MapArray::try_new`, so the maps `copy_rows_unvalidated` exists for never get here.
    let source = arrow_select::take::take_record_batch(&source, &UInt32Array::from(vec![0]))?;
    let plans = blank_plans(&source, storage_version, write_schema)?;
    let columns = source
        .columns()
        .iter()
        .zip(&plans)
        .map(|(array, plan)| compact_for_plan(array, plan))
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(source.schema(), columns)?)
}

/// Shrink one column of the blank source to the minimum its plan reads back.
///
/// Mirrors [`apply_blank_plan`]: only `Take` and `FixedSizeList` copy the source row's
/// payload, so everything else is replaced with an empty one-row value of the same type.
/// See [`compact_blank_source`].
fn compact_for_plan(array: &ArrayRef, plan: &BlankPlan) -> Result<ArrayRef> {
    match plan {
        // The blank is the filler and the appended source row is sliced off, so the
        // column's row is never read. Keep only the one-row filler.
        BlankPlan::Interleave(filler) => Ok(filler.clone()),
        // The blank rebuilds offsets to an empty (or null) list/map and the source row is
        // sliced off, so the child values are never read. Drop them.
        BlankPlan::List { .. } => empty_one_row_list(array),
        BlankPlan::Map { .. } => empty_one_row_map(array),
        // Children are planned independently: recurse so a variable-width child that plans
        // as a filler is dropped, while a `Take` child keeps its payload. Preserve the
        // struct's own validity, which `apply_blank_plan` mirrors into the blank rows.
        BlankPlan::Struct(child_plans) => {
            let struct_array = array.as_struct();
            let children = struct_array
                .columns()
                .iter()
                .zip(child_plans)
                .map(|(child, child_plan)| compact_for_plan(child, child_plan))
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(StructArray::try_new_with_length(
                struct_array.fields().clone(),
                children,
                struct_array.nulls().cloned(),
                struct_array.len(),
            )?))
        }
        // `FixedSizeList` indexes its child by `input_row * size` and `Take` copies the row
        // outright, so both need the source payload; still GC dictionaries behind them.
        BlankPlan::FixedSizeList { .. } | BlankPlan::Take => {
            compact_nested_dictionaries(array.clone())
        }
    }
}

/// Rebuild a list column as a single empty (offsets `[0, 0]`) row, preserving row zero's
/// validity and dropping the child values the blank never reads.
///
/// The child is a freshly allocated empty array, not `values().slice(0, 0)`: a zero-length
/// slice still holds the source child's buffers, and the writer would copy them again into
/// every deferred blank-only batch.
fn empty_one_row_list(array: &ArrayRef) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::List(field) => {
            let list = array.as_list::<i32>();
            Ok(Arc::new(GenericListArray::<i32>::try_new(
                field.clone(),
                OffsetBuffer::<i32>::from_lengths([0]),
                new_empty_array(field.data_type()),
                list.nulls().cloned(),
            )?))
        }
        DataType::LargeList(field) => {
            let list = array.as_list::<i64>();
            Ok(Arc::new(GenericListArray::<i64>::try_new(
                field.clone(),
                OffsetBuffer::<i64>::from_lengths([0]),
                new_empty_array(field.data_type()),
                list.nulls().cloned(),
            )?))
        }
        other => Err(Error::internal(format!(
            "Fragment Updater: list blank source on non-list column {other}"
        ))),
    }
}

/// Rebuild a map column as a single empty (offsets `[0, 0]`) row, preserving row zero's
/// validity and dropping the entries the blank never reads. Only reached for a map whose
/// entries field is non-nullable and null-free, since [`blank_plan`] routes any other map
/// to `Take`; that is exactly what `MapArray::try_new` requires. The entries are freshly
/// allocated for the same reason as in [`empty_one_row_list`].
fn empty_one_row_map(array: &ArrayRef) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::Map(entries_field, ordered) => {
            let map = array.as_map();
            let entries = new_empty_array(entries_field.data_type());
            Ok(Arc::new(MapArray::try_new(
                entries_field.clone(),
                OffsetBuffer::<i32>::from_lengths([0]),
                entries.as_struct().clone(),
                map.nulls().cloned(),
                *ordered,
            )?))
        }
        other => Err(Error::internal(format!(
            "Fragment Updater: map blank source on non-map column {other}"
        ))),
    }
}

/// Rebuild `array` with every dictionary it contains narrowed to the values its keys
/// actually reference.
///
/// The container arms exist only to reach nested dictionaries; they rebuild the
/// wrapper unchanged otherwise. Note that [`arrow_array::AnyDictionaryArray::with_values`] drops
/// the `is_ordered` flag, which is immaterial for a blank source.
fn compact_nested_dictionaries(array: ArrayRef) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::Dictionary(_, _) => {
            let dictionary = garbage_collect_any_dictionary(array.as_any_dictionary())?;
            let values =
                compact_nested_dictionaries(dictionary.as_any_dictionary().values().clone())?;
            Ok(dictionary.as_any_dictionary().with_values(values))
        }
        DataType::Struct(_) => {
            let array = array.as_struct();
            let columns = array
                .columns()
                .iter()
                .cloned()
                .map(compact_nested_dictionaries)
                .collect::<Result<Vec<_>>>()?;
            // Supply the length: `try_new` cannot infer it for a struct with no fields.
            Ok(Arc::new(StructArray::try_new_with_length(
                array.fields().clone(),
                columns,
                array.nulls().cloned(),
                array.len(),
            )?))
        }
        DataType::List(field) => {
            let array = array.as_list::<i32>();
            let values = compact_nested_dictionaries(array.values().clone())?;
            Ok(Arc::new(GenericListArray::<i32>::try_new(
                field.clone(),
                array.offsets().clone(),
                values,
                array.nulls().cloned(),
            )?))
        }
        DataType::LargeList(field) => {
            let array = array.as_list::<i64>();
            let values = compact_nested_dictionaries(array.values().clone())?;
            Ok(Arc::new(GenericListArray::<i64>::try_new(
                field.clone(),
                array.offsets().clone(),
                values,
                array.nulls().cloned(),
            )?))
        }
        DataType::FixedSizeList(field, size) => {
            let array = array.as_fixed_size_list();
            let values = compact_nested_dictionaries(array.values().clone())?;
            Ok(Arc::new(FixedSizeListArray::try_new_with_length(
                field.clone(),
                *size,
                values,
                array.nulls().cloned(),
                array.len(),
            )?))
        }
        DataType::Map(entries, ordered) => {
            let entries = entries.clone();
            let ordered = *ordered;
            // `MapArray::try_new` rejects both a nullable entries field and an entries
            // struct that carries a null (arrow 58: `field.is_nullable() || entries
            // .null_count() != 0`), either of which the Arrow spec forbids but Lance
            // tolerates. Leave such a map untouched rather than error: `blank_plan` routes
            // it to `Take`, and skipping dictionary GC on a one-row source is immaterial.
            let entries_unstorable = entries.is_nullable()
                || array
                    .as_map_opt()
                    .map(|map| map.entries().null_count() != 0)
                    .unwrap_or(true);
            if entries_unstorable {
                return Ok(array);
            }
            let map = array.as_map();
            let compacted_entries = compact_nested_dictionaries(Arc::new(map.entries().clone()))?;
            Ok(Arc::new(MapArray::try_new(
                entries,
                map.offsets().clone(),
                compacted_entries.as_struct().clone(),
                map.nulls().cloned(),
                ordered,
            )?))
        }
        _ => Ok(array),
    }
}

/// Add blank rows where there are deleted rows
///
/// `batch_offsets` must be strictly increasing, and no offset may require more
/// live rows before it than the batch has left: an offset is the position a blank
/// takes in the output, so either kind of violation asks for an impossible number
/// of live rows in between.
///
/// A blank holds the cheapest value its column can represent, chosen per column by
/// [`blank_plan`]: a null where the column is nullable, an empty value for the
/// variable-width types whose byte cost depends on the value, and a copy of the batch's
/// first row for the fixed-width ones where every value costs the same (so the batch
/// must have at least one row). Legacy (v1) files opt out entirely and copy row zero.
///
/// Every live row in `batch` appears exactly once and in its original order. Live
/// rows not consumed before the last blank offset are appended to the output. In
/// particular, offsets `0..n` produce `n` blanks followed by the complete input;
/// [`super::DeletionRestorer::take_pending_blanks_with_plans`] relies on this when it
/// removes that trailing source row.
///
/// [`super::DeletionRestorer::restore`] defers blanks from an empty batch until a live
/// row is available as a source. Only legacy files, which cannot defer without changing
/// their row-group layout, can still reach the error below.
pub(super) fn add_blanks(
    batch: RecordBatch,
    batch_offsets: &[u32],
    storage_version: ConcreteFileVersion,
    write_schema: Option<&Schema>,
) -> Result<RecordBatch> {
    // Fast early return
    if batch_offsets.is_empty() {
        return Ok(batch);
    }

    if batch.num_rows() == 0 {
        return Err(Error::not_supported(
            "Fragment Updater: missing too many rows in merge, run compaction to materialize \
             deletions first",
        ));
    }

    let plans = blank_plans(&batch, storage_version, write_schema)?;
    add_blanks_with_plans(batch, batch_offsets, &plans)
}

pub(super) fn blank_plans(
    batch: &RecordBatch,
    storage_version: ConcreteFileVersion,
    write_schema: Option<&Schema>,
) -> Result<Vec<BlankPlan>> {
    // Exhaustive on purpose. `matches!` would let a future format variant fall through
    // to the `!cheap_blanks` path below and silently return to copying row zero, which
    // reintroduces the offset overflow this fixes on the newest format. A `match` forces
    // a deliberate choice for every version, the same way `validate_nulls` and
    // `check_field_conflict` do.
    let cheap_blanks = match storage_version {
        // Legacy (v1) is largely deprecated and its writer supports physical nulls for a
        // narrower set of types, so it keeps the original behavior of copying row zero
        // into every blank.
        ConcreteFileVersion::V1 => false,
        // Everything below the planner assumes the format can store a null for any type
        // it will actually null: v2.0 only forbids struct-level nulls, and the planner
        // never nulls a struct (it mirrors row zero's validity), so v2.0+ is uniform.
        ConcreteFileVersion::V2_0
        | ConcreteFileVersion::V2_1
        | ConcreteFileVersion::V2_2
        | ConcreteFileVersion::V2_3 => true,
    };
    if !cheap_blanks {
        return Ok((0..batch.num_columns()).map(|_| BlankPlan::Take).collect());
    }

    // Index the write schema's top-level fields by name instead of calling
    // `Schema::field`, which parses its argument as a dotted field path. A field name
    // is not a path: a backtick is legal in one but is the path syntax's quote
    // character, so `Schema::field` would either fail to parse the name or resolve it
    // to a different field.
    let write_fields = write_schema.map(|schema| {
        schema
            .fields
            .iter()
            .map(|field| (field.name.as_str(), field))
            .collect::<HashMap<_, _>>()
    });
    batch
        .schema()
        .fields()
        .iter()
        .zip(batch.columns())
        .map(|(field, array)| {
            let write_field = match &write_fields {
                Some(fields) => Some(*fields.get(field.name().as_str()).ok_or_else(|| {
                    Error::internal(format!(
                        "Fragment Updater: field {} is missing from the write schema",
                        field.name()
                    ))
                })?),
                None => None,
            };
            blank_plan(field, write_field, array)
        })
        .collect()
}

/// Apply precomputed blank plans to a batch.
///
/// `plans` must have been produced by [`blank_plans`] for `batch`; plan variants
/// and their nested fillers are coupled to the batch's column order and types.
pub(super) fn add_blanks_with_plans(
    batch: RecordBatch,
    batch_offsets: &[u32],
    plans: &[BlankPlan],
) -> Result<RecordBatch> {
    debug_assert!(!batch_offsets.is_empty());
    debug_assert_eq!(batch.num_columns(), plans.len());
    // A blank can need a live row to copy, and the Arrow kernels below run unchecked,
    // so refuse an empty batch here rather than in debug only. `add_blanks` reports the
    // same condition with the wording callers already match on.
    if batch.num_rows() == 0 {
        return Err(Error::internal(
            "Fragment Updater: cannot place blanks in a batch with no live rows",
        ));
    }

    let needs_take = plans.iter().any(BlankPlan::needs_take);
    let needs_interleave = plans.iter().any(BlankPlan::needs_interleave);
    let output_len = batch
        .num_rows()
        .checked_add(batch_offsets.len())
        .ok_or_else(|| Error::internal("Fragment Updater: blank output row count overflow"))?;
    let mut take_indices = needs_take.then(|| Vec::with_capacity(output_len));
    // Indices for `interleave`: `(0, pos)` picks live row `pos` out of the column
    // itself, `(1, 0)` picks the column's one-row blank filler.
    let mut interleave_indices = needs_interleave.then(|| Vec::with_capacity(output_len));

    let num_live_rows = u32::try_from(batch.num_rows()).map_err(|_| {
        Error::internal(format!(
            "Fragment Updater: blank source has {} rows, exceeding the u32 row-address limit",
            batch.num_rows()
        ))
    })?;
    let mut batch_pos = 0;
    let mut next_id = 0;
    for (idx, batch_offset) in batch_offsets.iter().enumerate() {
        // A non-increasing offset panics in debug and wraps in release; reject it
        // up front so the error names the real problem.
        let num_rows = batch_offset.checked_sub(next_id).ok_or_else(|| {
            Error::internal(format!(
                "Fragment Updater: blank offsets must be strictly increasing, but offset \
                 {batch_offset} (entry {idx} of {}) is below the expected minimum {next_id}",
                batch_offsets.len()
            ))
        })?;
        // An offset needing more live rows than remain would index past the batch.
        // The Arrow kernels run unchecked below, so catch this here rather than
        // letting them panic or, worse, read the wrong rows.
        if num_rows > num_live_rows - batch_pos {
            return Err(Error::internal(format!(
                "Fragment Updater: blank offset {batch_offset} (entry {idx} of \
                 {}) needs {num_rows} more live rows before it, but {} of the batch's \
                 {num_live_rows} are still unused",
                batch_offsets.len(),
                num_live_rows - batch_pos
            )));
        }
        if let Some(indices) = take_indices.as_mut() {
            indices.extend(batch_pos..batch_pos + num_rows);
            indices.push(0);
        }
        if let Some(indices) = interleave_indices.as_mut() {
            indices.extend((batch_pos..batch_pos + num_rows).map(|pos| (0, pos as usize)));
            indices.push((1, 0));
        }
        next_id = batch_offset.checked_add(1).ok_or_else(|| {
            Error::internal(format!(
                "Fragment Updater: blank offset {batch_offset} cannot be followed by another row"
            ))
        })?;
        batch_pos = batch_pos.checked_add(num_rows).ok_or_else(|| {
            Error::internal("Fragment Updater: live-row selection position overflow")
        })?;
    }
    if let Some(indices) = take_indices.as_mut() {
        indices.extend(batch_pos..num_live_rows);
    }
    if let Some(indices) = interleave_indices.as_mut() {
        indices.extend((batch_pos..num_live_rows).map(|pos| (0, pos as usize)));
    }
    let take_indices = take_indices.map(UInt32Array::from);

    let arrays = batch
        .columns()
        .iter()
        .zip(plans)
        .map(|(array, plan)| {
            apply_blank_plan(
                array,
                plan,
                take_indices.as_ref(),
                interleave_indices.as_deref(),
            )
            .map_err(|error| Error::arrow(format!("Failed to add blanks: {error}")))
        })
        .collect::<Result<Vec<_>>>()?;

    let batch = RecordBatch::try_new(batch.schema(), arrays)?;

    Ok(batch)
}

pub(super) enum BlankPlan {
    /// Copy row zero for each blank. This is the cheapest option when every value
    /// has the same physical cost, and it preserves dictionary values buffers.
    Take,
    /// Interleave a one-row empty or null filler with the live rows.
    Interleave(ArrayRef),
    /// Rebuild list offsets while preserving the child array unchanged.
    List { blank_is_null: bool },
    /// Rebuild map offsets while preserving the entries array unchanged.
    Map { blank_is_null: bool },
    /// Expand each selected parent row into child selections and apply the child plan.
    FixedSizeList {
        child: Box<Self>,
        blank_is_null: bool,
    },
    /// Apply the two strategies independently to the children and rebuild validity.
    Struct(Vec<Self>),
}

impl BlankPlan {
    fn needs_take(&self) -> bool {
        match self {
            Self::Take => true,
            Self::Interleave(_) | Self::List { .. } | Self::Map { .. } => false,
            // Struct and FixedSizeList validity follows the same source rows as
            // their `Take` children, so both require the take selection.
            Self::FixedSizeList { .. } | Self::Struct(_) => true,
        }
    }

    fn needs_interleave(&self) -> bool {
        match self {
            Self::Take => false,
            Self::Interleave(_)
            | Self::List { .. }
            | Self::Map { .. }
            | Self::FixedSizeList { .. }
            | Self::Struct(_) => true,
        }
    }
}

fn interleaved_nulls(
    array: &dyn Array,
    blank_is_null: bool,
    indices: &[(usize, usize)],
) -> std::result::Result<Option<NullBuffer>, ArrowError> {
    let mut nulls = NullBufferBuilder::new(indices.len());
    for (source, row) in indices {
        let is_valid = match source {
            0 => array.is_valid(*row),
            1 => !blank_is_null,
            _ => {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "blank plan has invalid source {source}"
                )));
            }
        };
        nulls.append(is_valid);
    }
    Ok(nulls.finish())
}

/// Build the output offsets for a list-like column whose blanks are empty.
///
/// Reusing absolute input offsets is valid because `add_blanks` keeps every live row
/// exactly once and in identity order, inserting only zero-length blanks. `kind` names
/// the layout in error messages.
fn blank_offsets<O: OffsetSizeTrait>(
    kind: &str,
    value_offsets: &[O],
    num_live_rows: usize,
    indices: &[(usize, usize)],
) -> std::result::Result<OffsetBuffer<O>, ArrowError> {
    let first = *value_offsets.first().ok_or_else(|| {
        ArrowError::ComputeError(format!("{kind} blank plan has no initial offset"))
    })?;
    let mut offsets = Vec::with_capacity(indices.len() + 1);
    offsets.push(first);
    let mut next_live_row = 0;
    for (source, row) in indices {
        let last = *offsets.last().ok_or_else(|| {
            ArrowError::ComputeError(format!("{kind} blank plan has no preceding offset"))
        })?;
        let next = match source {
            0 if *row == next_live_row && next_live_row < num_live_rows => {
                next_live_row += 1;
                value_offsets[row + 1]
            }
            0 => {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "{kind} blank plan requires live row {next_live_row}, got {row}"
                )));
            }
            // A blank is an empty value, so it does not advance the child offset.
            1 if *row == 0 => last,
            1 => {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "{kind} blank plan requires filler row 0, got {row}"
                )));
            }
            source => {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "{kind} blank plan has invalid source {source}"
                )));
            }
        };
        // Monotonicity holds for any well-formed input, but check it rather than let
        // `OffsetBuffer::new` assert: a panic here would take down the writer.
        if next < last {
            return Err(ArrowError::ComputeError(format!(
                "{kind} blank plan produced a non-monotonic offset: {next:?} after {last:?}"
            )));
        }
        offsets.push(next);
    }
    if next_live_row != num_live_rows {
        return Err(ArrowError::InvalidArgumentError(format!(
            "{kind} blank plan selected {next_live_row} of {num_live_rows} live rows"
        )));
    }
    Ok(OffsetBuffer::new(offsets.into()))
}

fn apply_list_blank_plan<O: OffsetSizeTrait>(
    array: &GenericListArray<O>,
    blank_is_null: bool,
    indices: &[(usize, usize)],
) -> std::result::Result<ArrayRef, ArrowError> {
    let field = match array.data_type() {
        DataType::List(field) | DataType::LargeList(field) => field.clone(),
        data_type => {
            return Err(ArrowError::InvalidArgumentError(format!(
                "list blank plan requires a list array, got {data_type}"
            )));
        }
    };
    Ok(Arc::new(GenericListArray::<O>::try_new(
        field,
        blank_offsets("list", array.value_offsets(), array.len(), indices)?,
        array.values().clone(),
        interleaved_nulls(array, blank_is_null, indices)?,
    )?))
}

fn apply_map_blank_plan(
    array: &MapArray,
    blank_is_null: bool,
    indices: &[(usize, usize)],
) -> std::result::Result<ArrayRef, ArrowError> {
    let (entries, ordered) = match array.data_type() {
        DataType::Map(entries, ordered) => (entries.clone(), *ordered),
        data_type => {
            return Err(ArrowError::InvalidArgumentError(format!(
                "map blank plan requires a map array, got {data_type}"
            )));
        }
    };
    Ok(Arc::new(MapArray::try_new(
        entries,
        blank_offsets("map", array.value_offsets(), array.len(), indices)?,
        array.entries().clone(),
        interleaved_nulls(array, blank_is_null, indices)?,
        ordered,
    )?))
}

fn apply_fixed_size_list_blank_plan(
    array: &FixedSizeListArray,
    child_plan: &BlankPlan,
    blank_is_null: bool,
    take_indices: &UInt32Array,
    interleave_indices: &[(usize, usize)],
) -> std::result::Result<ArrayRef, ArrowError> {
    let (field, list_size) = match array.data_type() {
        DataType::FixedSizeList(field, size) => (field.clone(), *size),
        data_type => {
            return Err(ArrowError::InvalidArgumentError(format!(
                "fixed-size-list blank plan requires a FixedSizeList array, got {data_type}"
            )));
        }
    };
    let size = usize::try_from(list_size).map_err(|_| {
        ArrowError::InvalidArgumentError(format!("FixedSizeList has a negative size {list_size}"))
    })?;
    let output_len = interleave_indices.len();
    // Both index vectors are built in one pass by `add_blanks_with_plans`, so they
    // describe the same output rows. Check it rather than only assert in debug:
    // `UInt32Array::value` panics out of range, and this is the writer's path.
    if take_indices.len() != output_len {
        return Err(ArrowError::InvalidArgumentError(format!(
            "fixed-size-list blank plan got {} take indices for {output_len} output rows",
            take_indices.len()
        )));
    }

    let values = if size == 0 {
        array.values().clone()
    } else {
        let child_len = output_len.checked_mul(size).ok_or_else(|| {
            ArrowError::ComputeError("FixedSizeList child selection length overflow".to_string())
        })?;
        // One entry per child row is `size` times the parent's, so only build the
        // selection the child plan actually reads.
        let mut child_take_indices = child_plan
            .needs_take()
            .then(|| Vec::with_capacity(child_len));
        let mut child_interleave_indices = child_plan
            .needs_interleave()
            .then(|| Vec::with_capacity(child_len));

        for (output_row, (source, _)) in interleave_indices.iter().enumerate() {
            let input_row = take_indices.value(output_row) as usize;
            // `FixedSizeListArray::value_offset` truncates this product to `i32`, and
            // slicing already rebases the child array, so compute it directly.
            let start = input_row.checked_mul(size).ok_or_else(|| {
                ArrowError::ComputeError("FixedSizeList child offset overflow".to_string())
            })?;
            let end = start.checked_add(size).ok_or_else(|| {
                ArrowError::ComputeError("FixedSizeList child range overflow".to_string())
            })?;
            for child_row in start..end {
                if let Some(indices) = child_take_indices.as_mut() {
                    indices.push(u32::try_from(child_row).map_err(|_| {
                        ArrowError::ComputeError(
                            "FixedSizeList child index exceeds UInt32 capacity".to_string(),
                        )
                    })?);
                }
                if let Some(indices) = child_interleave_indices.as_mut() {
                    indices.push(match source {
                        0 => (0, child_row),
                        1 => (1, 0),
                        _ => {
                            return Err(ArrowError::InvalidArgumentError(format!(
                                "fixed-size-list blank plan has invalid source {source}"
                            )));
                        }
                    });
                }
            }
        }

        let child_take_indices = child_take_indices.map(UInt32Array::from);
        apply_blank_plan(
            array.values(),
            child_plan,
            child_take_indices.as_ref(),
            child_interleave_indices.as_deref(),
        )?
    };

    let mut nulls = NullBufferBuilder::new(output_len);
    for (output_row, (source, _)) in interleave_indices.iter().enumerate() {
        let input_row = take_indices.value(output_row) as usize;
        nulls.append(match source {
            0 => array.is_valid(input_row),
            // When a null blank is unavailable, preserve row zero's validity so
            // any nullable children copied by `Take` remain masked.
            1 => !blank_is_null && array.is_valid(input_row),
            _ => {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "fixed-size-list blank plan has invalid source {source}"
                )));
            }
        });
    }

    Ok(Arc::new(FixedSizeListArray::try_new_with_length(
        field,
        list_size,
        values,
        nulls.finish(),
        output_len,
    )?))
}

/// Whether `data_type` is or nests a `Map`.
fn contains_map(data_type: &DataType) -> bool {
    match data_type {
        DataType::Map(_, _) => true,
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _) => contains_map(field.data_type()),
        DataType::Struct(fields) => fields.iter().any(|field| contains_map(field.data_type())),
        DataType::Dictionary(_, value) => contains_map(value),
        _ => false,
    }
}

/// Copy the rows at `indices` out of `array` without validating the result.
///
/// A map only takes the [`BlankPlan::Take`] fallback when its entries break the
/// Arrow spec (see [`blank_plan`]), and arrow's `take` rebuilds maps through the
/// validating `MapArray::try_new`, which rejects exactly those maps. Copying the
/// buffers keeps the source's shape, which is what `take` produced before arrow
/// 59 added that validation.
fn copy_rows_unvalidated(
    array: &ArrayRef,
    indices: &UInt32Array,
) -> std::result::Result<ArrayRef, ArrowError> {
    let data = array.to_data();
    let mut copy = MutableArrayData::new(vec![&data], false, indices.len());
    // The selection is mostly ascending runs of live rows, so copy runs at once.
    let mut values = indices.values().iter().map(|&index| index as usize);
    if let Some(first) = values.next() {
        let (mut start, mut end) = (first, first + 1);
        for index in values {
            if index == end {
                end += 1;
            } else {
                copy.try_extend(0, start, end)?;
                (start, end) = (index, index + 1);
            }
        }
        copy.try_extend(0, start, end)?;
    }
    Ok(make_array(copy.freeze()))
}

fn apply_blank_plan(
    array: &ArrayRef,
    plan: &BlankPlan,
    take_indices: Option<&UInt32Array>,
    interleave_indices: Option<&[(usize, usize)]>,
) -> std::result::Result<ArrayRef, ArrowError> {
    match plan {
        BlankPlan::Take => {
            let take_indices = take_indices.ok_or_else(|| {
                ArrowError::InvalidArgumentError("take indices are missing".to_string())
            })?;
            if contains_map(array.data_type()) {
                copy_rows_unvalidated(array, take_indices)
            } else {
                arrow_select::take::take(array.as_ref(), take_indices, None)
            }
        }
        BlankPlan::Interleave(filler) => interleave(
            &[array.as_ref(), filler.as_ref()],
            interleave_indices.ok_or_else(|| {
                ArrowError::InvalidArgumentError("interleave indices are missing".to_string())
            })?,
        ),
        BlankPlan::List { blank_is_null } => match array.data_type() {
            DataType::List(_) => apply_list_blank_plan(
                array.as_list::<i32>(),
                *blank_is_null,
                interleave_indices.ok_or_else(|| {
                    ArrowError::InvalidArgumentError("interleave indices are missing".to_string())
                })?,
            ),
            DataType::LargeList(_) => apply_list_blank_plan(
                array.as_list::<i64>(),
                *blank_is_null,
                interleave_indices.ok_or_else(|| {
                    ArrowError::InvalidArgumentError("interleave indices are missing".to_string())
                })?,
            ),
            data_type => Err(ArrowError::InvalidArgumentError(format!(
                "list blank plan requires a list array, got {data_type}"
            ))),
        },
        BlankPlan::Map { blank_is_null } => {
            let array = array.as_map_opt().ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "map blank plan requires a map array, got {}",
                    array.data_type()
                ))
            })?;
            apply_map_blank_plan(
                array,
                *blank_is_null,
                interleave_indices.ok_or_else(|| {
                    ArrowError::InvalidArgumentError("interleave indices are missing".to_string())
                })?,
            )
        }
        BlankPlan::FixedSizeList {
            child,
            blank_is_null,
        } => {
            let array = array.as_fixed_size_list_opt().ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "fixed-size-list blank plan requires a FixedSizeList array, got {}",
                    array.data_type()
                ))
            })?;
            apply_fixed_size_list_blank_plan(
                array,
                child,
                *blank_is_null,
                take_indices.ok_or_else(|| {
                    ArrowError::InvalidArgumentError("take indices are missing".to_string())
                })?,
                interleave_indices.ok_or_else(|| {
                    ArrowError::InvalidArgumentError("interleave indices are missing".to_string())
                })?,
            )
        }
        BlankPlan::Struct(plans) => {
            let struct_array = array.as_struct_opt().ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "struct blank plan requires a struct array, got {}",
                    array.data_type()
                ))
            })?;
            let children = struct_array
                .columns()
                .iter()
                .zip(plans)
                .map(|(array, plan)| {
                    apply_blank_plan(array, plan, take_indices, interleave_indices)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;

            let indices = take_indices.ok_or_else(|| {
                ArrowError::InvalidArgumentError("take indices are missing".to_string())
            })?;
            let mut nulls = NullBufferBuilder::new(indices.len());
            for row in indices.values() {
                // A blank copies row zero for every child on the `Take` path, so
                // its parent validity must match that same row. This keeps child
                // nulls masked exactly as they were in the input struct.
                nulls.append(struct_array.is_valid(*row as usize));
            }
            // Supply the length: a struct with no fields has no child to take it from,
            // and `NullBufferBuilder::finish` yields `None` when every row is valid.
            Ok(Arc::new(StructArray::try_new_with_length(
                struct_array.fields().clone(),
                children,
                nulls.finish(),
                indices.len(),
            )?))
        }
    }
}

/// Choose how to add a blank to a column, recursing into nested children.
///
/// Never reached for legacy (v1) files (see [`blank_plans`]); v2.0+ can store a null for
/// every type this plans a null for.
///
/// Fixed-width and dictionary arrays use `take`: copying a key or fixed-width value
/// costs no more than any synthetic replacement, and dictionary values remain shared.
/// Variable-width arrays take a physical null where the column allows one, and an empty
/// value where it does not. Variable-size containers only rebuild their offsets and
/// preserve their children. Structs and fixed-size lists plan children independently, so
/// dictionary values stay shared while variable-width siblings are still shrunk.
///
/// Null beats empty for a nullable column even though both cost nothing to store: an
/// empty value is a real value, and a reader is entitled to interpret it. A blob v2
/// column, for instance, is a struct of `data` and `uri`, and an empty `uri` reads as an
/// external reference to nowhere rather than as "no blob".
///
/// `arrow_field` supplies the input nullability and logical-type metadata.
/// `write_field` carries the dataset's nullability contract when one is known. Both
/// must allow nulls, recursively, so a permissive update stream cannot introduce a
/// null into a non-nullable nested dataset field. Logical extension types are checked
/// against the physical type the writer will receive.
///
/// A struct never takes a null itself, even when it could: its children already hold the
/// cheapest value each of them can, so nulling the parent would save nothing and would
/// discard row zero's validity, which `apply_blank_plan` preserves.
fn blank_plan(
    arrow_field: &ArrowField,
    write_field: Option<&LanceField>,
    array: &ArrayRef,
) -> Result<BlankPlan> {
    const EMPTY: &[u8] = &[];
    let is_nullable = arrow_field.is_nullable() && write_field.is_none_or(|field| field.nullable);
    // A blob v2 column cannot take the generic struct blank. Its `data` and `uri` children
    // are both declared nullable, so that plan would null both -- a *valid* struct with null
    // children, which the preprocessor rejects ("must set exactly one of `data` and `uri`").
    // A non-nullable column additionally cannot hold the null blob that "no data and no uri"
    // would otherwise mean. The empty-inline descriptor sidesteps both, on every version and
    // for either nullability, so blob-ness alone selects it. Ask it of both schemas: the
    // planner sees the caller's batch field, while the preprocessor decides from the write
    // schema, and an untagged batch field survives `Field::project_by_field`, which
    // short-circuits on blob fields without comparing metadata.
    if arrow_field.is_blob_v2() || write_field.is_some_and(|field| field.is_blob_v2()) {
        return Ok(blob_blank_plan(array, write_field));
    }
    // A nullable column takes a null blank, a non-nullable one takes the empty value. No
    // per-version null check is needed: v1 is already excluded, and the only null v2.0
    // forbids is a struct-level one, which the `Struct` arm never produces (it mirrors
    // row zero's validity). Every null blank below is for a non-struct type, which v2.0+
    // stores. The arrow.json physical type (LargeBinary) also stores nulls on these
    // versions, so there is no carve-out to make for it either.
    let can_be_null = is_nullable;
    let filler = |empty: ArrayRef| {
        BlankPlan::Interleave(if can_be_null {
            new_null_array(array.data_type(), 1)
        } else {
            empty
        })
    };
    let plan = match array.data_type() {
        DataType::Utf8 => filler(Arc::new(StringArray::from(vec![""]))),
        DataType::LargeUtf8 => filler(Arc::new(LargeStringArray::from(vec![""]))),
        DataType::Utf8View => filler(Arc::new(StringViewArray::from(vec![""]))),
        DataType::Binary => filler(Arc::new(BinaryArray::from(vec![EMPTY]))),
        DataType::LargeBinary => filler(Arc::new(LargeBinaryArray::from(vec![EMPTY]))),
        DataType::BinaryView => filler(Arc::new(BinaryViewArray::from(vec![EMPTY]))),
        DataType::List(_) | DataType::LargeList(_) => BlankPlan::List {
            blank_is_null: can_be_null,
        },
        DataType::Map(entries_field, _) => {
            // The blank path rebuilds the map with `MapArray::try_new`, which arrow 58
            // rejects on `field.is_nullable() || entries.null_count() != 0`. The Arrow spec
            // forbids both, but Lance's `Field` validation lets them through and the old
            // `take` path never checked. Fall back to copying row zero for either shape so
            // those maps keep working instead of newly failing on a deleted fragment.
            let entries_unstorable = entries_field.is_nullable()
                || array
                    .as_map_opt()
                    .map(|map| map.entries().null_count() != 0)
                    .unwrap_or(true);
            if entries_unstorable {
                BlankPlan::Take
            } else {
                BlankPlan::Map {
                    blank_is_null: can_be_null,
                }
            }
        }
        DataType::FixedSizeList(child_field, _) => {
            let child = blank_plan(
                child_field,
                write_child_field(write_field, child_field.name()),
                array.as_fixed_size_list().values(),
            )?;
            if matches!(child, BlankPlan::Take) {
                BlankPlan::Take
            } else {
                BlankPlan::FixedSizeList {
                    child: Box::new(child),
                    blank_is_null: can_be_null,
                }
            }
        }
        DataType::Struct(fields) => {
            let plans = fields
                .iter()
                .zip(array.as_struct().columns())
                .map(|(field, child)| {
                    let write_child = required_write_child_field(write_field, field.name())?;
                    blank_plan(field, write_child, child)
                })
                .collect::<Result<Vec<_>>>()?;
            if plans.iter().all(|plan| matches!(plan, BlankPlan::Take)) {
                BlankPlan::Take
            } else {
                BlankPlan::Struct(plans)
            }
        }
        // These layouts spend the same bytes on every logical value. In
        // particular, dictionary arrays only need their fixed-width keys taken;
        // Arrow's take kernel shares the values array.
        _ => BlankPlan::Take,
    };
    Ok(plan)
}

/// Plan the blank for a blob v2 column, nullable or not.
///
/// The cheapest descriptor a blob column can hold is the *empty inline blob*: `data`
/// present and zero length, `uri` absent. The preprocessor routes that to
/// `push_inline(b"")` -- below both the inline and dedicated thresholds -- so it consumes
/// no blob id and writes no sidecar bytes, which is the whole point of not copying row
/// zero. `BlobArrayBuilder::push_empty` builds exactly this shape. It sets exactly one of
/// `data`/`uri` and never nulls the struct, so it satisfies the preprocessor's contract on
/// every file version and regardless of the column's nullability.
///
/// Prepared inputs also need an explicit Inline kind. Copying the first live
/// kind or URI into a deleted slot could create another Managed reference.
/// Stored descriptors and logical inputs with required range children cannot
/// use this representation and fall back to copying a complete live row.
fn blob_blank_plan(array: &ArrayRef, write_field: Option<&LanceField>) -> BlankPlan {
    let Some(fields) = array.as_struct_opt().map(|array| array.fields().clone()) else {
        return BlankPlan::Take;
    };
    let prepared = BlobV2Layout::classify(&fields) == Some(BlobV2Layout::Prepared);
    let Some(data_index) = fields
        .iter()
        .position(|field| field.name() == "data" && field.data_type() == &DataType::LargeBinary)
    else {
        return BlankPlan::Take;
    };
    if !prepared && fields.iter().any(|field| field.name() == "kind") {
        return BlankPlan::Take;
    }
    // The empty-inline descriptor is a valid blob row only when every non-`data` child is
    // null, so the row sets `data` alone. A child can be nulled only when both the batch
    // field and the write schema allow it -- the same recursive nullability `blank_plan`
    // uses -- so if either pins a non-`data` child (a `position`/`size` the schema marks
    // required) it cannot be nulled, and taking it from row zero would leave, say,
    // `position`/`size` set while `uri` is null, a descriptor the blob writer rejects.
    // Fall back to copying row zero for that shape, the always-valid pre-optimization blank.
    let child_nullable = |field: &ArrowField| {
        field.is_nullable()
            && write_child_field(write_field, field.name()).is_none_or(|f| f.nullable)
    };
    if !prepared
        && fields
            .iter()
            .enumerate()
            .any(|(index, field)| index != data_index && !child_nullable(field))
    {
        return BlankPlan::Take;
    }
    let plans = fields
        .iter()
        .enumerate()
        .map(|(index, field)| {
            if prepared && field.name() == "kind" {
                BlankPlan::Interleave(Arc::new(UInt8Array::from(vec![BlobKind::Inline as u8])))
            } else if index == data_index {
                // Present and empty. Absent `data` together with absent `uri` is how the
                // preprocessor spells a null blob, which this column cannot hold.
                BlankPlan::Interleave(Arc::new(LargeBinaryArray::from(vec![&[] as &[u8]])))
            } else {
                // Every non-`data` child is nullable here, so the blank nulls it and sets
                // `data` alone -- exactly one of `data`/`uri`, with no `position`/`size`.
                BlankPlan::Interleave(new_null_array(field.data_type(), 1))
            }
        })
        .collect();
    BlankPlan::Struct(plans)
}

/// Find a nested write-schema field by its literal name, if the schema models it.
///
/// Field names are not parsed as paths here: nested names may legally contain dots or
/// backticks, just like the top-level names handled by [`blank_plans`].
///
/// `None` means "the write schema places no constraint on this child", which is not an
/// error. A Lance `Field` only gets children for a fixed-size list when the item is a
/// struct, so a `FixedSizeList<Float32>` -- an embedding column -- has none at all, and
/// its item nullability is not persisted; it is rebuilt as nullable from the logical type
/// string. Falling back to the Arrow field is the only declaration there is. For the
/// shapes that are modelled, the writer's own recursive null check is the backstop.
///
/// `Schema::validate` rejects duplicate names only among top-level fields, so a struct
/// could in principle declare two children with the same name and the first would win
/// here. No public API builds such a schema, and the consequence would be bounded to a
/// blank at a deleted row's slot, so this resolves by first match rather than erroring.
fn write_child_field<'a>(
    write_parent: Option<&'a LanceField>,
    child_name: &str,
) -> Option<&'a LanceField> {
    write_parent?
        .children
        .iter()
        .find(|child| child.name == child_name)
}

/// Resolve a child for a container whose children are always represented in a Lance
/// schema. A missing child here is a schema mismatch, not an absent constraint.
fn required_write_child_field<'a>(
    write_parent: Option<&'a LanceField>,
    child_name: &str,
) -> Result<Option<&'a LanceField>> {
    let Some(write_parent) = write_parent else {
        return Ok(None);
    };
    write_child_field(Some(write_parent), child_name)
        .map(Some)
        .ok_or_else(|| {
            Error::internal(format!(
                "Fragment Updater: child field {child_name} is missing from write-schema field {}",
                write_parent.name
            ))
        })
}

/// Estimate the materialized byte cost of copying `len` contiguous rows starting at `start`
/// out of `array` without allocating a copy.
pub(super) fn array_range_bytes(array: &dyn Array, start: usize, len: usize) -> usize {
    if len == 0 || start >= array.len() {
        return 0;
    }
    let len = len.min(array.len() - start);
    let end = start + len;
    match array.data_type() {
        DataType::Null => 0,
        DataType::Boolean => len.div_ceil(8).max(1),
        dt if dt.primitive_width().is_some() => {
            len.saturating_mul(dt.primitive_width().unwrap_or(1))
        }
        DataType::FixedSizeBinary(width) => len.saturating_mul((*width).max(0) as usize).max(len),
        DataType::Utf8 => {
            let offsets = array.as_string::<i32>().value_offsets();
            let data_bytes = (offsets[end] - offsets[start]).max(0) as usize;
            data_bytes.saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
        }
        DataType::LargeUtf8 => {
            let offsets = array.as_string::<i64>().value_offsets();
            let data_bytes = (offsets[end] - offsets[start]).max(0) as usize;
            data_bytes.saturating_add(len.saturating_mul(std::mem::size_of::<i64>()))
        }
        DataType::Binary => {
            let offsets = array.as_binary::<i32>().value_offsets();
            let data_bytes = (offsets[end] - offsets[start]).max(0) as usize;
            data_bytes.saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
        }
        DataType::LargeBinary => {
            let offsets = array.as_binary::<i64>().value_offsets();
            let data_bytes = (offsets[end] - offsets[start]).max(0) as usize;
            data_bytes.saturating_add(len.saturating_mul(std::mem::size_of::<i64>()))
        }
        DataType::Utf8View => {
            let views = array.as_string_view();
            let mut total = len.saturating_mul(16);
            for idx in start..end {
                if views.is_valid(idx) {
                    let bytes = views.value(idx).len();
                    if bytes > 12 {
                        total = total.saturating_add(bytes);
                    }
                }
            }
            total
        }
        DataType::BinaryView => {
            let views = array.as_binary_view();
            let mut total = len.saturating_mul(16);
            for idx in start..end {
                if views.is_valid(idx) {
                    let bytes = views.value(idx).len();
                    if bytes > 12 {
                        total = total.saturating_add(bytes);
                    }
                }
            }
            total
        }
        DataType::FixedSizeList(_, size) => {
            let fsl = array.as_fixed_size_list();
            let stride = (*size).max(0) as usize;
            array_range_bytes(
                fsl.values().as_ref(),
                start.saturating_mul(stride),
                len.saturating_mul(stride),
            )
            .saturating_add(len.div_ceil(8))
        }
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            array_range_bytes(list.values().as_ref(), child_start, child_len)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            array_range_bytes(list.values().as_ref(), child_start, child_len)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i64>()))
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            array_range_bytes(map.entries(), child_start, child_len)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
        }
        DataType::Struct(_) => {
            let struct_array = array.as_struct();
            struct_array
                .columns()
                .iter()
                .fold(len.div_ceil(8), |acc, child| {
                    acc.saturating_add(array_range_bytes(child.as_ref(), start, len))
                })
        }
        DataType::Dictionary(key_type, _) => {
            len.saturating_mul(key_type.primitive_width().unwrap_or(4))
        }
        _ => array.slice(start, len).get_array_memory_size(),
    }
}

/// Peak temporary child-index selection workspace allocated by `arrow_select::take::take`
/// when selecting `len` rows starting at `start` from `array`.
fn take_selection_workspace_bytes(array: &dyn Array, start: usize, len: usize) -> usize {
    if len == 0 || start >= array.len() {
        return 0;
    }
    let len = len.min(array.len() - start);
    match array.data_type() {
        DataType::FixedSizeList(_, size) => {
            let fsl = array.as_fixed_size_list();
            let stride = (*size).max(0) as usize;
            let child_len = len.saturating_mul(stride);
            child_len
                .saturating_mul(std::mem::size_of::<u32>())
                .saturating_add(take_selection_workspace_bytes(
                    fsl.values().as_ref(),
                    start.saturating_mul(stride),
                    child_len,
                ))
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => {
            // `arrow_select::take::take_bytes` allocates a temporary `Vec<(usize, usize)>`
            // (16 B per valid output row) of source byte ranges whenever any output row is null.
            let valid_len = if array.null_count() == 0 {
                len
            } else {
                (start..start + len)
                    .filter(|&row| array.is_valid(row))
                    .count()
            };
            valid_len.saturating_mul(std::mem::size_of::<(usize, usize)>())
        }
        DataType::Struct(_) => {
            let struct_array = array.as_struct();
            struct_array.columns().iter().fold(0usize, |acc, child| {
                acc.saturating_add(take_selection_workspace_bytes(child.as_ref(), start, len))
            })
        }
        _ => 0,
    }
}

/// Peak temporary child-index selection workspace allocated by `arrow_select::interleave::interleave`
/// when selecting `len` rows starting at `start` from `array`.
fn interleave_selection_workspace_bytes(array: &dyn Array, start: usize, len: usize) -> usize {
    if len == 0 || start >= array.len() {
        return 0;
    }
    let len = len.min(array.len() - start);
    let end = start + len;
    match array.data_type() {
        DataType::FixedSizeList(field, size) => {
            let fsl = array.as_fixed_size_list();
            let stride = (*size).max(0) as usize;
            let child_len = len.saturating_mul(stride);
            let child_indices = if field.data_type().is_primitive() {
                0
            } else {
                child_len.saturating_mul(std::mem::size_of::<(usize, usize)>())
            };
            child_indices.saturating_add(interleave_selection_workspace_bytes(
                fsl.values().as_ref(),
                start.saturating_mul(stride),
                child_len,
            ))
        }
        DataType::List(field) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            let child_indices = if field.data_type().is_primitive() {
                0
            } else {
                child_len.saturating_mul(std::mem::size_of::<(usize, usize)>())
            };
            child_indices.saturating_add(interleave_selection_workspace_bytes(
                list.values().as_ref(),
                child_start,
                child_len,
            ))
        }
        DataType::LargeList(field) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            let child_indices = if field.data_type().is_primitive() {
                0
            } else {
                child_len.saturating_mul(std::mem::size_of::<(usize, usize)>())
            };
            child_indices.saturating_add(interleave_selection_workspace_bytes(
                list.values().as_ref(),
                child_start,
                child_len,
            ))
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            child_len
                .saturating_mul(std::mem::size_of::<(usize, usize)>())
                .saturating_add(interleave_selection_workspace_bytes(
                    map.entries(),
                    child_start,
                    child_len,
                ))
        }
        DataType::Struct(_) => {
            let struct_array = array.as_struct();
            struct_array.columns().iter().fold(0usize, |acc, child| {
                acc.saturating_add(interleave_selection_workspace_bytes(
                    child.as_ref(),
                    start,
                    len,
                ))
            })
        }
        DataType::RunEndEncoded(_, _) => {
            len.saturating_mul(std::mem::size_of::<(usize, usize)>() * 2 + 8)
        }
        _ => 0,
    }
}

fn is_narrow_nullable_leaf(data_type: &DataType) -> bool {
    match data_type {
        DataType::Null | DataType::Boolean | DataType::Int8 | DataType::UInt8 => true,
        DataType::FixedSizeBinary(width) => *width <= 1,
        DataType::Dictionary(key_type, _) => {
            matches!(key_type.as_ref(), DataType::Int8 | DataType::UInt8)
        }
        DataType::FixedSizeList(field, size) => {
            let stride = (*size).max(0) as usize;
            match field.data_type() {
                DataType::Boolean => stride < 16,
                dt => dt
                    .primitive_width()
                    .is_some_and(|w| stride.saturating_mul(w) < std::mem::size_of::<u16>()),
            }
        }
        _ => false,
    }
}

fn blank_type_repdef_workspace_bytes(
    data_type: &DataType,
    specials: usize,
    has_enclosing_rep: bool,
    has_enclosing_fsl: bool,
) -> usize {
    if specials == 0 {
        return 0;
    }
    match data_type {
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::Map(field, _) => specials
            .saturating_mul(std::mem::size_of::<i64>())
            .saturating_add(blank_type_repdef_workspace_bytes(
                field.data_type(),
                specials,
                true,
                has_enclosing_fsl,
            )),
        DataType::Struct(fields) => fields.iter().fold(0usize, |acc, field| {
            acc.saturating_add(blank_type_repdef_workspace_bytes(
                field.data_type(),
                specials,
                has_enclosing_rep,
                has_enclosing_fsl,
            ))
        }),
        DataType::FixedSizeList(field, size)
            if matches!(field.data_type(), DataType::Struct(_)) =>
        {
            let stride = (*size).max(0) as usize;
            let child_specials = specials.saturating_mul(stride);
            blank_type_repdef_workspace_bytes(
                field.data_type(),
                child_specials,
                has_enclosing_rep,
                true,
            )
            .max(child_specials.saturating_mul(6))
        }
        _ => {
            if has_enclosing_rep {
                specials.saturating_mul(14)
            } else if has_enclosing_fsl {
                specials.saturating_mul(6)
            } else if is_narrow_nullable_leaf(data_type) {
                specials.saturating_mul(std::mem::size_of::<u16>())
            } else {
                0
            }
        }
    }
}

fn blank_take_repdef_workspace_bytes(
    array: &dyn Array,
    start: usize,
    len: usize,
    specials: usize,
    has_enclosing_rep: bool,
    has_enclosing_fsl: bool,
) -> usize {
    let len = if start >= array.len() {
        0
    } else {
        len.min(array.len() - start)
    };
    if len == 0 && specials == 0 {
        return 0;
    }
    let end = start + len;
    match array.data_type() {
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let (child_start, child_len, own_specials) = if len == 0 {
                (0, 0, 0)
            } else {
                let cs = offsets[start].max(0) as usize;
                let cl = (offsets[end] - offsets[start]).max(0) as usize;
                let sp = (start..end)
                    .filter(|&i| list.is_null(i) || offsets[i] == offsets[i + 1])
                    .count();
                (cs, cl, sp)
            };
            len.saturating_mul(std::mem::size_of::<i64>())
                .saturating_add(blank_take_repdef_workspace_bytes(
                    list.values().as_ref(),
                    child_start,
                    child_len,
                    specials.saturating_add(own_specials),
                    true,
                    has_enclosing_fsl,
                ))
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let (child_start, child_len, own_specials) = if len == 0 {
                (0, 0, 0)
            } else {
                let cs = offsets[start].max(0) as usize;
                let cl = (offsets[end] - offsets[start]).max(0) as usize;
                let sp = (start..end)
                    .filter(|&i| list.is_null(i) || offsets[i] == offsets[i + 1])
                    .count();
                (cs, cl, sp)
            };
            len.saturating_mul(std::mem::size_of::<i64>())
                .saturating_add(blank_take_repdef_workspace_bytes(
                    list.values().as_ref(),
                    child_start,
                    child_len,
                    specials.saturating_add(own_specials),
                    true,
                    has_enclosing_fsl,
                ))
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let (child_start, child_len, own_specials) = if len == 0 {
                (0, 0, 0)
            } else {
                let cs = offsets[start].max(0) as usize;
                let cl = (offsets[end] - offsets[start]).max(0) as usize;
                let sp = (start..end)
                    .filter(|&i| map.is_null(i) || offsets[i] == offsets[i + 1])
                    .count();
                (cs, cl, sp)
            };
            len.saturating_mul(std::mem::size_of::<i64>())
                .saturating_add(blank_take_repdef_workspace_bytes(
                    map.entries(),
                    child_start,
                    child_len,
                    specials.saturating_add(own_specials),
                    true,
                    has_enclosing_fsl,
                ))
        }
        DataType::Struct(_) => {
            let struct_array = array.as_struct();
            struct_array.columns().iter().fold(0usize, |acc, child| {
                acc.saturating_add(blank_take_repdef_workspace_bytes(
                    child.as_ref(),
                    start,
                    len,
                    specials,
                    has_enclosing_rep,
                    has_enclosing_fsl,
                ))
            })
        }
        DataType::FixedSizeList(field, size)
            if matches!(field.data_type(), DataType::Struct(_)) =>
        {
            let fsl = array.as_fixed_size_list();
            let stride = (*size).max(0) as usize;
            let child_len = len.saturating_mul(stride);
            let child_specials = specials.saturating_mul(stride);
            blank_take_repdef_workspace_bytes(
                fsl.values().as_ref(),
                start.saturating_mul(stride),
                child_len,
                child_specials,
                has_enclosing_rep,
                true,
            )
            .max(child_len.saturating_add(child_specials).saturating_mul(6))
        }
        _ => {
            let total_len = len.saturating_add(specials);
            if has_enclosing_rep {
                total_len.saturating_mul(14)
            } else if has_enclosing_fsl {
                total_len.saturating_mul(6)
            } else if is_narrow_nullable_leaf(array.data_type()) {
                total_len.saturating_mul(std::mem::size_of::<u16>())
            } else {
                0
            }
        }
    }
}

fn blank_plan_encoder_repdef_workspace_bytes(
    plan: &BlankPlan,
    array: &dyn Array,
    count: usize,
    has_enclosing_rep: bool,
    has_enclosing_fsl: bool,
) -> usize {
    if count == 0 {
        return 0;
    }
    match plan {
        BlankPlan::Take => blank_take_repdef_workspace_bytes(
            array,
            0,
            count,
            0,
            has_enclosing_rep,
            has_enclosing_fsl,
        ),
        BlankPlan::Interleave(filler) => blank_type_repdef_workspace_bytes(
            filler.data_type(),
            count,
            has_enclosing_rep,
            has_enclosing_fsl,
        ),
        BlankPlan::List { .. } | BlankPlan::Map { .. } => {
            blank_type_repdef_workspace_bytes(array.data_type(), count, true, has_enclosing_fsl)
        }
        BlankPlan::FixedSizeList { child, .. } => {
            let fsl = array.as_fixed_size_list();
            let is_structural_fsl = matches!(
                array.data_type(),
                DataType::FixedSizeList(field, _) if matches!(field.data_type(), DataType::Struct(_))
            );
            if !is_structural_fsl {
                return if has_enclosing_rep {
                    count.saturating_mul(14)
                } else if has_enclosing_fsl {
                    count.saturating_mul(6)
                } else {
                    0
                };
            }
            let stride = fsl.value_length().max(0) as usize;
            let child_count = count.saturating_mul(stride);
            blank_plan_encoder_repdef_workspace_bytes(
                child,
                fsl.values().as_ref(),
                child_count,
                has_enclosing_rep,
                true,
            )
            .max(child_count.saturating_mul(6))
        }
        BlankPlan::Struct(child_plans) => {
            let struct_array = array.as_struct();
            struct_array.columns().iter().zip(child_plans).fold(
                0usize,
                |acc, (child, child_plan)| {
                    acc.saturating_add(blank_plan_encoder_repdef_workspace_bytes(
                        child_plan,
                        child.as_ref(),
                        count,
                        has_enclosing_rep,
                        has_enclosing_fsl,
                    ))
                },
            )
        }
    }
}

/// Output bytes plus temporary Arrow selection workspace for copying `count` repeated blank rows
/// using row 0 of `array` (or `filler` for `Interleave`), excluding top-level `add_blanks_with_plans`
/// row-selection indices and file-encoder rep/def workspace.
fn blank_plan_rows_bytes(plan: &BlankPlan, array: &dyn Array, count: usize) -> usize {
    if count == 0 {
        return 0;
    }
    match plan {
        BlankPlan::Take => array_range_bytes(array, 0, count)
            .saturating_add(take_selection_workspace_bytes(array, 0, count)),
        BlankPlan::Interleave(filler) => {
            let filler_ref = filler.as_ref();
            let output_bytes = match filler_ref.data_type() {
                DataType::Null => 0,
                DataType::Boolean => count.div_ceil(8).max(1),
                dt if dt.primitive_width().is_some() => {
                    count.saturating_mul(dt.primitive_width().unwrap_or(1))
                }
                _ => count.saturating_mul(array_range_bytes(filler_ref, 0, 1)),
            };
            let workspace_bytes =
                count.saturating_mul(interleave_selection_workspace_bytes(filler_ref, 0, 1));
            output_bytes.saturating_add(workspace_bytes)
        }
        BlankPlan::List { .. } => {
            let offset_width = match array.data_type() {
                DataType::LargeList(_) => std::mem::size_of::<i64>(),
                _ => std::mem::size_of::<i32>(),
            };
            count
                .saturating_mul(offset_width)
                .saturating_add(count.div_ceil(8))
        }
        BlankPlan::Map { .. } => count
            .saturating_mul(std::mem::size_of::<i32>())
            .saturating_add(count.div_ceil(8)),
        BlankPlan::FixedSizeList { child, .. } => {
            let fsl = array.as_fixed_size_list();
            let stride = fsl.value_length().max(0) as usize;
            let child_count = count.saturating_mul(stride);
            let child_take_ws = if child.needs_take() {
                child_count.saturating_mul(std::mem::size_of::<u32>())
            } else {
                0
            };
            let child_interleave_ws = if child.needs_interleave() {
                child_count.saturating_mul(std::mem::size_of::<(usize, usize)>())
            } else {
                0
            };
            count
                .div_ceil(8)
                .saturating_add(child_take_ws)
                .saturating_add(child_interleave_ws)
                .saturating_add(blank_plan_rows_bytes(
                    child,
                    fsl.values().as_ref(),
                    child_count,
                ))
        }
        BlankPlan::Struct(child_plans) => {
            let struct_array = array.as_struct();
            struct_array.columns().iter().zip(child_plans).fold(
                count.div_ceil(8),
                |acc, (child, child_plan)| {
                    acc.saturating_add(blank_plan_rows_bytes(child_plan, child.as_ref(), count))
                },
            )
        }
    }
}

/// Exact per-deleted-row materialized byte cost plus temporary Arrow selection workspace for
/// `plan` when restoring from row 0 of `array`.
#[cfg(test)]
pub(super) fn blank_row_bytes(plan: &BlankPlan, array: &dyn Array) -> usize {
    let top_take = if plan.needs_take() {
        std::mem::size_of::<u32>()
    } else {
        0
    };
    let top_interleave = if plan.needs_interleave() {
        std::mem::size_of::<(usize, usize)>()
    } else {
        0
    };
    blank_plan_rows_bytes(plan, array, 1)
        .saturating_add(blank_plan_encoder_repdef_workspace_bytes(
            plan, array, 1, false, false,
        ))
        .saturating_add(top_take)
        .saturating_add(top_interleave)
}

/// Total per-deleted-row materialized byte cost plus temporary selection and encoder rep/def
/// workspace across all columns of `batch` for `plans`.
pub(super) fn batch_blank_row_bytes(batch: &RecordBatch, plans: &[BlankPlan]) -> usize {
    debug_assert_eq!(batch.num_columns(), plans.len());
    let top_take = if plans.iter().any(BlankPlan::needs_take) {
        std::mem::size_of::<u32>()
    } else {
        0
    };
    let top_interleave = if plans.iter().any(BlankPlan::needs_interleave) {
        std::mem::size_of::<(usize, usize)>()
    } else {
        0
    };
    batch
        .columns()
        .iter()
        .zip(plans)
        .fold(
            top_take.saturating_add(top_interleave),
            |acc, (col, plan)| {
                acc.saturating_add(blank_plan_rows_bytes(plan, col.as_ref(), 1))
                    .saturating_add(blank_plan_encoder_repdef_workspace_bytes(
                        plan,
                        col.as_ref(),
                        1,
                        false,
                        false,
                    ))
            },
        )
        .max(1)
}

/// Peak materialized bytes plus temporary Arrow selection workspace incurred by
/// [`add_blanks_with_plans`] for live rows `[start, start + len)` of `array` under `plan`.
fn live_rows_restoration_bytes(
    plan: &BlankPlan,
    array: &dyn Array,
    start: usize,
    len: usize,
) -> usize {
    if len == 0 || start >= array.len() {
        return 0;
    }
    let len = len.min(array.len() - start);
    match plan {
        BlankPlan::Take => array_range_bytes(array, start, len)
            .saturating_add(take_selection_workspace_bytes(array, start, len)),
        BlankPlan::Interleave(_) => array_range_bytes(array, start, len)
            .saturating_add(interleave_selection_workspace_bytes(array, start, len)),
        BlankPlan::List { .. } => {
            let offset_width = match array.data_type() {
                DataType::LargeList(_) => std::mem::size_of::<i64>(),
                _ => std::mem::size_of::<i32>(),
            };
            len.saturating_mul(offset_width)
                .saturating_add(len.div_ceil(8))
        }
        BlankPlan::Map { .. } => len
            .saturating_mul(std::mem::size_of::<i32>())
            .saturating_add(len.div_ceil(8)),
        BlankPlan::FixedSizeList { child, .. } => {
            let fsl = array.as_fixed_size_list();
            let stride = fsl.value_length().max(0) as usize;
            let child_start = start.saturating_mul(stride);
            let child_len = len.saturating_mul(stride);
            let child_take_ws = if child.needs_take() {
                child_len.saturating_mul(std::mem::size_of::<u32>())
            } else {
                0
            };
            let child_interleave_ws = if child.needs_interleave() {
                child_len.saturating_mul(std::mem::size_of::<(usize, usize)>())
            } else {
                0
            };
            len.div_ceil(8)
                .saturating_add(child_take_ws)
                .saturating_add(child_interleave_ws)
                .saturating_add(live_rows_restoration_bytes(
                    child,
                    fsl.values().as_ref(),
                    child_start,
                    child_len,
                ))
        }
        BlankPlan::Struct(child_plans) => {
            let struct_array = array.as_struct();
            struct_array.columns().iter().zip(child_plans).fold(
                len.div_ceil(8),
                |acc, (child, child_plan)| {
                    acc.saturating_add(live_rows_restoration_bytes(
                        child_plan,
                        child.as_ref(),
                        start,
                        len,
                    ))
                },
            )
        }
    }
}

fn batch_live_row_restoration_bytes(batch: &RecordBatch, plans: &[BlankPlan], row: usize) -> usize {
    let top_take = if plans.iter().any(BlankPlan::needs_take) {
        std::mem::size_of::<u32>()
    } else {
        0
    };
    let top_interleave = if plans.iter().any(BlankPlan::needs_interleave) {
        std::mem::size_of::<(usize, usize)>()
    } else {
        0
    };
    batch
        .columns()
        .iter()
        .zip(plans)
        .fold(
            top_take.saturating_add(top_interleave),
            |acc, (col, plan)| {
                acc.saturating_add(live_rows_restoration_bytes(plan, col.as_ref(), row, 1))
            },
        )
        .max(1)
}

pub(super) enum RestoredSubChunk {
    /// Contiguous deleted run preceding the next live sub-chunk.
    BlankRun(u32),
    /// Slice `batch.slice(start, len)` with rebased strictly inter-live blank offsets.
    Live {
        start: usize,
        len: usize,
        inter_live_offsets: Vec<u32>,
    },
}

/// Partition `batch` and its strictly inter-live `inter_live_deleted` offsets into bounded
/// sub-chunks so every [`add_blanks_with_plans`] invocation stays within `max_restored_bytes`
/// (including Arrow `take`/`interleave` child-index workspace), always advancing by at least one
/// live row.
pub(super) fn plan_inter_live_subchunks(
    batch: &RecordBatch,
    plans: &[BlankPlan],
    inter_live_deleted: &[u32],
    max_restored_bytes: usize,
) -> Vec<RestoredSubChunk> {
    let num_live = batch.num_rows();
    if inter_live_deleted.is_empty() || num_live <= 1 {
        return vec![RestoredSubChunk::Live {
            start: 0,
            len: num_live,
            inter_live_offsets: inter_live_deleted.to_vec(),
        }];
    }

    let max_restored_bytes = max_restored_bytes.max(1);
    let mut steps = Vec::new();
    let mut sub_start = 0usize;
    let mut del_idx = 0usize;

    while sub_start < num_live {
        let mut leading = 0u32;
        while del_idx < inter_live_deleted.len()
            && inter_live_deleted[del_idx] as usize == sub_start + del_idx
        {
            leading += 1;
            del_idx += 1;
        }
        if leading > 0 {
            steps.push(RestoredSubChunk::BlankRun(leading));
        }

        let base_phys = sub_start + del_idx;
        // `add_blanks_with_plans(batch.slice(sub_start, len), ...)` copies row 0 of the
        // sub-chunk (`batch[sub_start]`) for any `BlankPlan::Take` column, so price each
        // sub-chunk's inter-live blanks from its own starting row.
        let sub_blank_bytes = batch_blank_row_bytes(&batch.slice(sub_start, 1), plans);
        let mut sub_end = sub_start + 1;
        let mut sub_peak_bytes = batch_live_row_restoration_bytes(batch, plans, sub_start);
        let mut sub_offsets = Vec::new();

        while sub_end < num_live {
            let mut next_del_idx = del_idx;
            while next_del_idx < inter_live_deleted.len()
                && inter_live_deleted[next_del_idx] as usize == sub_end + next_del_idx
            {
                next_del_idx += 1;
            }
            let gap_deletes = next_del_idx - del_idx;
            let row_peak = batch_live_row_restoration_bytes(batch, plans, sub_end);
            let added = row_peak.saturating_add(gap_deletes.saturating_mul(sub_blank_bytes));
            if sub_peak_bytes.saturating_add(added) > max_restored_bytes {
                break;
            }
            for &raw_off in &inter_live_deleted[del_idx..next_del_idx] {
                sub_offsets.push(raw_off - base_phys as u32);
            }
            del_idx = next_del_idx;
            sub_peak_bytes = sub_peak_bytes.saturating_add(added);
            sub_end += 1;
        }

        steps.push(RestoredSubChunk::Live {
            start: sub_start,
            len: sub_end - sub_start,
            inter_live_offsets: sub_offsets,
        });
        sub_start = sub_end;
    }

    debug_assert_eq!(del_idx, inter_live_deleted.len());
    steps
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{BooleanArray, FixedSizeListArray, Int32Array};
    use arrow_schema::{Field, Schema as ArrowSchema};

    #[test]
    fn test_blank_row_bytes_includes_fixed_size_list_selection_workspace() {
        let n = 32_768usize;
        let fsl = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Boolean, true)),
                n as i32,
                Arc::new(BooleanArray::from(vec![true; n])),
                None,
            )
            .unwrap(),
        );
        // `BlankPlan::Take` expands `n` `u32` child indices inside `arrow_select::take::take`.
        let take_cost = blank_row_bytes(&BlankPlan::Take, fsl.as_ref());
        assert!(
            take_cost >= n * std::mem::size_of::<u32>() + n / 8,
            "expected Take blank cost >= {} B, got {take_cost}",
            n * std::mem::size_of::<u32>() + n / 8
        );

        // `BlankPlan::FixedSizeList` expands `child_take_indices` (4 B/elem) directly.
        let fsl_plan = BlankPlan::FixedSizeList {
            child: Box::new(BlankPlan::Take),
            blank_is_null: true,
        };
        let fsl_cost = blank_row_bytes(&fsl_plan, fsl.as_ref());
        assert!(
            fsl_cost >= n * std::mem::size_of::<u32>() + n / 8,
            "expected FixedSizeList blank cost >= {} B, got {fsl_cost}",
            n * std::mem::size_of::<u32>() + n / 8
        );
    }

    #[test]
    fn test_plan_inter_live_subchunks_splits_oversized_fixed_size_list_restoration() {
        let n = 32_768usize;
        let num_live = 16usize;
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "mask",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Boolean, true)),
                    n as i32,
                ),
                true,
            ),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from((0..num_live as i32).collect::<Vec<_>>())),
                Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::Boolean, true)),
                        n as i32,
                        Arc::new(BooleanArray::from(vec![true; n * num_live])),
                        None,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let plans = blank_plans(&batch, ConcreteFileVersion::V2_1, None).unwrap();
        // Physical layout: live 0, DEL, DEL, live 1, DEL, live 2, ..., live 15
        // Inter-live deleted offsets relative to live row 0: [1, 2, 4, 7, 10]
        let inter_live_deleted = vec![1u32, 2, 4, 7, 10];
        // Tight 512 KiB budget -> each row costs ~135 KiB, so must split into multiple sub-chunks.
        let steps = plan_inter_live_subchunks(&batch, &plans, &inter_live_deleted, 512 * 1024);
        assert!(
            steps.len() > 2,
            "expected oversized restoration chunk to split into multiple bounded steps, got {}",
            steps.len()
        );

        // Reconstruct exact physical row layout (`Some(id)` for live, `None` for blank) and verify
        // 100% parity with monolithic `add_blanks_with_plans`.
        let expected_batch =
            add_blanks_with_plans(batch.clone(), &inter_live_deleted, &plans).unwrap();
        let mut rebuilt_physical_rows = 0usize;
        let mut rebuilt_live_rows = 0usize;
        let mut blank_positions = Vec::new();
        for step in steps {
            match step {
                RestoredSubChunk::BlankRun(count) => {
                    for _ in 0..count {
                        blank_positions.push(rebuilt_physical_rows as u32);
                        rebuilt_physical_rows += 1;
                    }
                }
                RestoredSubChunk::Live {
                    start,
                    len,
                    inter_live_offsets,
                } => {
                    assert!(
                        len <= 4,
                        "sub-chunk live row count {len} exceeded 512 KiB budget"
                    );
                    let sub = batch.slice(start, len);
                    let restored = if inter_live_offsets.is_empty() {
                        sub
                    } else {
                        for &off in &inter_live_offsets {
                            blank_positions.push((rebuilt_physical_rows as u32) + off);
                        }
                        add_blanks_with_plans(sub, &inter_live_offsets, &plans).unwrap()
                    };
                    rebuilt_physical_rows += restored.num_rows();
                    rebuilt_live_rows += len;
                }
            }
        }
        assert_eq!(rebuilt_live_rows, num_live);
        assert_eq!(rebuilt_physical_rows, expected_batch.num_rows());
        assert_eq!(blank_positions, inter_live_deleted);
    }

    #[test]
    fn test_plan_inter_live_subchunks_reprices_blanks_from_subchunk_row_zero() {
        // Under a 200 KiB budget with `BlankPlan::Take`:
        // - Row 0 is tiny (5 B), row 1 is 150 KiB -> sub-chunk 0 absorbs [row 0, row 1] (~150 KiB).
        // - Row 2 is 150 KiB -> exceeds 200 KiB when added to sub-chunk 0, so sub-chunk 1 starts
        //   at `sub_start = 2` (150 KiB).
        // - Between row 2 and row 3 ("tiny3") lie 10 deleted rows. Because `add_blanks_with_plans`
        //   on `batch.slice(2, ...)` replicates row 2 (150 KiB) for each blank (~1.5 MiB),
        //   sub-chunk 1 MUST reprice blanks from row 2 and split the 10-row gap into `BlankRun(10)`
        //   instead of absorbing it under row 0's 29 B blank cost.
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "payload",
            DataType::Utf8,
            false,
        )]));
        let wide = "x".repeat(150 * 1024);
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(arrow_array::StringArray::from(vec![
                "tiny0",
                wide.as_str(),
                wide.as_str(),
                "tiny3",
            ]))],
        )
        .unwrap();
        let plans = vec![BlankPlan::Take];
        // Physical layout: live 0 (pos 0), live 1 (pos 1), live 2 (pos 2),
        // 10 blanks (pos 3..=12), live 3 (pos 13).
        let inter_live_deleted: Vec<u32> = (3..=12).collect();

        let steps = plan_inter_live_subchunks(&batch, &plans, &inter_live_deleted, 200 * 1024);
        assert!(
            steps
                .iter()
                .any(|step| matches!(step, RestoredSubChunk::BlankRun(10))),
            "sub-chunk starting at wide row 2 must reprice blanks from row 2 and split the 10-row gap into BlankRun(10)"
        );
        for step in &steps {
            if let RestoredSubChunk::Live {
                start,
                inter_live_offsets,
                ..
            } = step
                && *start == 2
            {
                assert!(
                    inter_live_offsets.is_empty(),
                    "wide row 2 must not replicate itself across inter-live blanks within a 200 KiB budget"
                );
            }
        }
    }

    #[test]
    fn test_blank_row_bytes_includes_expanded_list_over_structural_fsl_repdef_workspace() {
        let struct_fields =
            arrow_schema::Fields::from(vec![Field::new("a", DataType::Int32, true)]);
        let empty_struct: ArrayRef = Arc::new(arrow_array::StructArray::new(
            struct_fields.clone(),
            vec![Arc::new(Int32Array::from(Vec::<i32>::new()))],
            None,
        ));
        let fsl_item = Arc::new(Field::new("item", DataType::Struct(struct_fields), true));
        let empty_fsl: ArrayRef =
            Arc::new(FixedSizeListArray::try_new(fsl_item, 8_192, empty_struct, None).unwrap());
        let list_arr = arrow_array::ListArray::new(
            Arc::new(Field::new("item", empty_fsl.data_type().clone(), true)),
            arrow_buffer::OffsetBuffer::new(vec![0i32, 0].into()),
            empty_fsl,
            None,
        );
        let plan = BlankPlan::List {
            blank_is_null: true,
        };
        let cost = blank_row_bytes(&plan, &list_arr);
        assert!(
            cost >= 8_192 * 14,
            "restored List<FSL<Struct, 8192>> blank must price expanded rep/def workspace (>= {}), got {cost}",
            8_192 * 14
        );
    }

    #[test]
    fn test_blank_row_bytes_includes_fsl_struct_take_encoder_def_levels() {
        // V2.1 `FixedSizeList<Struct<b0..b15: Boolean>, 2048>` restored via `BlankPlan::Take`
        // (and via `BlankPlan::FixedSizeList` with all-`Take` struct fields): each blank row
        // expands 2,048 * 16 = 32,768 `u16` definition levels across all 16 sibling struct
        // fields simultaneously during `StructStructuralEncoder::maybe_encode`.
        let stride = 2_048usize;
        let num_fields = 16usize;
        let fields: Vec<Field> = (0..num_fields)
            .map(|i| Field::new(format!("b{i}"), DataType::Boolean, true))
            .collect();
        let cols: Vec<ArrayRef> = (0..num_fields)
            .map(|_| {
                let mut vals = vec![Some(true); stride];
                vals[0] = None;
                Arc::new(BooleanArray::from(vals)) as ArrayRef
            })
            .collect();
        let struct_arr: ArrayRef =
            Arc::new(arrow_array::StructArray::new(fields.into(), cols, None));
        let fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", struct_arr.data_type().clone(), true)),
            stride as i32,
            struct_arr,
            None,
        )
        .unwrap();

        let expected_min = num_fields * stride * 6;
        let take_cost = blank_row_bytes(&BlankPlan::Take, &fsl);
        assert!(
            take_cost >= expected_min,
            "Take blank on FSL<Struct<16 Booleans>, 2048> must price >= {expected_min} B, got {take_cost}"
        );

        let fsl_plan = BlankPlan::FixedSizeList {
            child: Box::new(BlankPlan::Struct(
                (0..num_fields).map(|_| BlankPlan::Take).collect(),
            )),
            blank_is_null: true,
        };
        let fsl_cost = blank_row_bytes(&fsl_plan, &fsl);
        assert!(
            fsl_cost >= expected_min,
            "FixedSizeList<Struct<Take>> blank must price >= {expected_min} B, got {fsl_cost}"
        );

        // Narrow nullable `FixedSizeBinary(1)` blank must also include its 2 B `u16` def level.
        let fsb1 = arrow_array::FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            [Some([1u8]), None].into_iter(),
            1,
        )
        .unwrap();
        assert!(blank_row_bytes(&BlankPlan::Take, &fsb1) >= 1 + 2 + std::mem::size_of::<u32>());
    }
}
