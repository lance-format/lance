// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Interleave helpers for `skip_null` updates, shared by the hash and sort-merge join strategies.

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_buffer::NullBuffer;
use arrow_schema::{ArrowError, DataType};
use arrow_select::interleave::interleave;

use crate::Result;

/// Returns the top-level (logical) null mask of `array`, or `None` if it has no nulls.
pub(in crate::dataset) fn null_mask(array: &dyn Array) -> Option<NullBuffer> {
    array.logical_nulls().filter(|nulls| nulls.null_count() > 0)
}

/// Estimates additional storage for a logical validity mask before building the join.
/// Nullable values can require a new bitmap even when the array has no physical nulls.
pub(in crate::dataset) fn null_mask_allocation_bytes(array: &dyn Array) -> usize {
    let is_allocated = match array.data_type() {
        DataType::Null | DataType::RunEndEncoded(_, _) | DataType::Union(_, _) => {
            array.is_nullable()
        }
        // Arrow reuses the keys' bitmap only if the values have none, even an all-valid one.
        DataType::Dictionary(_, _) => {
            array.is_nullable() && array.as_any_dictionary().values().logical_nulls().is_some()
        }
        _ => false,
    };
    if is_allocated {
        array.len().div_ceil(8).next_multiple_of(64)
    } else {
        0
    }
}

/// Interleaves one column from `arrays`, keeping the fallback value wherever the selected value
/// is null.
///
/// `arrays[fallback_index]` must hold one row per output row. `null_masks` holds one entry per
/// source (the fallback source's entry, if any, is ignored); `None` interleaves `indices` as is.
///
/// Also returns the rows updated in the column, i.e. the rows that take a value from a source
/// other than the fallback, or `None` when `null_masks` is `None`.
pub(in crate::dataset) fn interleave_column_skipping_nulls(
    arrays: &[&dyn Array],
    indices: &[(usize, usize)],
    fallback_index: usize,
    null_masks: Option<&[Option<NullBuffer>]>,
) -> std::result::Result<(ArrayRef, Option<Vec<bool>>), ArrowError> {
    let Some(null_masks) = null_masks else {
        return Ok((interleave(arrays, indices)?, None));
    };
    // Selecting the fallback row in the indices materializes each column once, instead of
    // interleaving nulls and patching them afterwards.
    let column_indices = skip_null_indices(indices, fallback_index, null_masks);
    let updated_rows = updated_rows(&column_indices, fallback_index);
    Ok((interleave(arrays, &column_indices)?, Some(updated_rows)))
}

/// Interleaves `batches` like `interleave_batches`, but takes a row of `batches[0]` (the
/// original values) wherever the selected value of another batch is null.
///
/// Also returns the rows updated in each column: the rows whose value came from another batch,
/// or `None` for a column without nulls to skip (every matched row is updated).
pub(in crate::dataset) fn interleave_skipping_nulls(
    batches: &[RecordBatch],
    indices: &[(usize, usize)],
) -> Result<(RecordBatch, Vec<Option<Vec<bool>>>)> {
    const ORIGINAL_INDEX: usize = 0;
    let (columns, updated_rows_each_column): (Vec<_>, Vec<_>) = (0..batches[ORIGINAL_INDEX]
        .num_columns())
        .map(|column_i| {
            let arrays = batches
                .iter()
                .map(|batch| batch.column(column_i).as_ref())
                .collect::<Vec<_>>();
            let null_masks = arrays
                .iter()
                .enumerate()
                .map(|(batch_i, array)| {
                    (batch_i != ORIGINAL_INDEX)
                        .then(|| null_mask(*array))
                        .flatten()
                })
                .collect::<Vec<_>>();
            let null_masks = null_masks
                .iter()
                .any(Option::is_some)
                .then_some(null_masks.as_slice());
            interleave_column_skipping_nulls(&arrays, indices, ORIGINAL_INDEX, null_masks)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?
        .into_iter()
        .unzip();
    let batch = RecordBatch::try_new(batches[ORIGINAL_INDEX].schema(), columns)?;
    Ok((batch, updated_rows_each_column))
}

/// Redirects every interleave index that selects a null source value to the same output row of
/// the fallback source, which must hold one row per output row.
///
/// `null_masks` holds one entry per source; the fallback source's entry is ignored.
fn skip_null_indices(
    indices: &[(usize, usize)],
    fallback_index: usize,
    null_masks: &[Option<NullBuffer>],
) -> Vec<(usize, usize)> {
    indices
        .iter()
        .enumerate()
        .map(|(output_row, &(source_i, row_i))| {
            let is_null = source_i != fallback_index
                && null_masks[source_i]
                    .as_ref()
                    .is_some_and(|nulls| nulls.is_null(row_i));
            if is_null {
                (fallback_index, output_row)
            } else {
                (source_i, row_i)
            }
        })
        .collect()
}

/// Returns, per output row, whether `indices` selects a source other than the fallback, i.e.
/// whether the row is updated.
fn updated_rows(indices: &[(usize, usize)], fallback_index: usize) -> Vec<bool> {
    indices
        .iter()
        .map(|&(source_i, _)| source_i != fallback_index)
        .collect()
}
