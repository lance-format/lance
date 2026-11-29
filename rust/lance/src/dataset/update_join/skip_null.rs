// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Interleave helpers for `skip_null` updates, shared by the hash and sort-merge join strategies.

use arrow_array::Array;
use arrow_buffer::NullBuffer;

/// Returns the top-level (logical) null mask of `array`, or `None` if it has no nulls.
pub(in crate::dataset) fn null_mask(array: &dyn Array) -> Option<NullBuffer> {
    array.logical_nulls().filter(|nulls| nulls.null_count() > 0)
}

/// Redirects every interleave index that selects a null source value to the same output row of
/// the fallback source, which must hold one row per output row.
///
/// `null_masks` holds one entry per source; the fallback source's entry is ignored.
pub(in crate::dataset) fn skip_null_indices(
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
pub(in crate::dataset) fn updated_rows(
    indices: &[(usize, usize)],
    fallback_index: usize,
) -> Vec<bool> {
    indices
        .iter()
        .map(|&(source_i, _)| source_i != fallback_index)
        .collect()
}
