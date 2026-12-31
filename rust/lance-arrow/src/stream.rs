// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Utilities for working with streams of [`RecordBatch`].

use arrow_array::cast::AsArray;
use arrow_array::types::{BinaryType, ByteArrayType, LargeBinaryType, LargeUtf8Type, Utf8Type};
use arrow_array::{Array, GenericByteArray, RecordBatch, downcast_dictionary_array};
use arrow_buffer::ArrowNativeType;
use arrow_schema::{ArrowError, DataType, SchemaRef};
use futures::stream::{self, Stream, StreamExt};
use std::collections::HashSet;
use std::pin::Pin;

use crate::deepcopy::{CompactedDictCache, deep_copy_batch_sliced_compact_dictionaries};

/// Rechunks a stream of [`RecordBatch`] so that each output batch has
/// approximately `max_bytes` of array data.
///
/// Small input batches are accumulated (by concatenation) until at least
/// `min_bytes` of data has been collected. If the resulting batch exceeds
/// `max_bytes`, it is sliced into roughly equal pieces of ~`max_bytes`
/// (assuming uniform row sizes).
///
/// Slices share the input's buffers, so their array memory sizes may still
/// report the full parent allocation. Once split, all slices are delivered
/// directly, including a final slice smaller than `min_bytes`.
pub fn rechunk_stream_by_size<S, E>(
    input: S,
    input_schema: SchemaRef,
    min_bytes: usize,
    max_bytes: usize,
) -> impl Stream<Item = Result<RecordBatch, E>>
where
    S: Stream<Item = Result<RecordBatch, E>>,
    E: From<ArrowError>,
{
    rechunk_stream_by_size_inner(input, input_schema, min_bytes, max_bytes, false)
}

/// Like [`rechunk_stream_by_size`] but deep-copies slices so that
/// `get_array_memory_size` reflects the true size of each output batch.
///
/// After a normal `RecordBatch::slice`, the backing buffers are shared with
/// the original batch, so `get_array_memory_size` still reports the full
/// parent size.  This variant deep-copies every slice produced during the
/// splitting phase, which allows the stream to detect and re-split slices
/// that still exceed `max_bytes` (e.g. because a single row is much larger
/// than average).
///
/// The deep copy is a last resort and potentially expensive for large
/// batches.  However, it is only performed when a batch actually needs to be
/// sliced — batches that are already within the target range pass through at
/// zero cost.  Use this only when the hard cap on `max_bytes` is a
/// correctness requirement, not merely a performance hint.
pub fn rechunk_stream_by_size_deep_copy<S, E>(
    input: S,
    input_schema: SchemaRef,
    min_bytes: usize,
    max_bytes: usize,
) -> impl Stream<Item = Result<RecordBatch, E>>
where
    S: Stream<Item = Result<RecordBatch, E>>,
    E: From<ArrowError>,
{
    rechunk_stream_by_size_inner(input, input_schema, min_bytes, max_bytes, true)
}

fn rechunk_stream_by_size_inner<S, E>(
    input: S,
    input_schema: SchemaRef,
    min_bytes: usize,
    max_bytes: usize,
    deep_copy: bool,
) -> impl Stream<Item = Result<RecordBatch, E>>
where
    S: Stream<Item = Result<RecordBatch, E>>,
    E: From<ArrowError>,
{
    stream::try_unfold(
        RechunkState {
            input: Box::pin(input),
            accumulated: Vec::new(),
            pending: None,
            acc_bytes: 0,
            done: false,
            input_schema,
            min_bytes,
            max_bytes,
            deep_copy,
        },
        |mut state| async move {
            // Emit strictly one slice per poll from any oversized pending batch,
            // never pre-materializing all slices into a queue.
            if let Some((batch, offset, mut dict_cache)) = state.pending.take() {
                let (slice, next_offset) = take_next_slice(
                    &batch,
                    offset,
                    state.max_bytes,
                    state.deep_copy,
                    &mut dict_cache,
                )
                .map_err(E::from)?;
                if next_offset < batch.num_rows() {
                    state.pending = Some((batch, next_offset, dict_cache));
                }
                return Ok(Some((slice, state)));
            }

            if state.done && state.accumulated.is_empty() {
                return Ok(None);
            }

            // Pull batches until we reach the byte target or exhaust input.
            // Always pull at least one batch so that min_bytes=0 works.
            while !state.done && (state.accumulated.is_empty() || state.acc_bytes < state.min_bytes)
            {
                match state.input.next().await {
                    Some(Ok(batch)) => {
                        state.acc_bytes += batch.get_array_memory_size();
                        state.accumulated.push(batch);
                    }
                    Some(Err(e)) => return Err(e),
                    None => {
                        state.done = true;
                    }
                }
            }

            if state.accumulated.is_empty() {
                return Ok(None);
            }

            let batch = if state.accumulated.len() == 1 {
                state.accumulated.pop().unwrap()
            } else {
                let b =
                    arrow_select::concat::concat_batches(&state.input_schema, &state.accumulated)
                        .map_err(E::from)?;
                state.accumulated.clear();
                b
            };
            state.acc_bytes = 0;

            if batch.get_array_memory_size() <= state.max_bytes || batch.num_rows() == 0 {
                return Ok(Some((batch, state)));
            }

            let mut dict_cache = CompactedDictCache::default();
            let (slice, next_offset) =
                take_next_slice(&batch, 0, state.max_bytes, state.deep_copy, &mut dict_cache)
                    .map_err(E::from)?;
            if next_offset < batch.num_rows() {
                state.pending = Some((batch, next_offset, dict_cache));
            }
            Ok(Some((slice, state)))
        },
    )
}

fn single_row_materialized_bytes(batch: &RecordBatch, row: usize) -> usize {
    batch.columns().iter().fold(0usize, |acc, col| {
        let mut tracker = DictTracker::for_type(col.data_type());
        acc.saturating_add(range_materialized_bytes_tracked(
            col.as_ref(),
            row,
            row + 1,
            &mut tracker,
        ))
    })
}

/// Returns `true` when copying a single indivisible row cannot bring it within
/// `max_bytes` AND copying would not reclaim > 75% of the parent batch's
/// retained backing memory (`4 * row_bytes >= batch_bytes`). Passing that row
/// through as a zero-copy `RecordBatch::slice` avoids 2x OOM duplication on
/// oversized rows inside multi-row batches (e.g. `[256 MiB, 64 B]`), while
/// still compacting small rows or tiny slices backed by huge dead parents.
fn should_pass_through_single_row(batch: &RecordBatch, row: usize, max_bytes: usize) -> bool {
    let row_bytes = single_row_materialized_bytes(batch, row);
    row_bytes > max_bytes && row_bytes.saturating_mul(4) >= batch.get_array_memory_size()
}

/// Extract a single next slice starting at `offset` within `max_bytes`.
///
/// When `deep_copy` is true, pre-sizes the row window against post-copy
/// materialized bytes (bounding `.gc()` copies for byte views and per-slice
/// compacted dictionaries for dictionary arrays) before copying that single slice.
fn take_next_slice(
    batch: &RecordBatch,
    offset: usize,
    max_bytes: usize,
    deep_copy: bool,
    dict_cache: &mut CompactedDictCache,
) -> Result<(RecordBatch, usize), ArrowError> {
    let remaining = batch.num_rows() - offset;
    if remaining <= 1 {
        let slice = if offset == 0 && batch.num_rows() == remaining {
            batch.clone()
        } else {
            batch.slice(offset, remaining)
        };
        let out = if deep_copy
            && remaining == 1
            && !should_pass_through_single_row(batch, offset, max_bytes)
        {
            deep_copy_batch_sliced_compact_dictionaries(&slice, max_bytes, dict_cache)?
        } else {
            slice
        };
        return Ok((out, batch.num_rows()));
    }

    if !deep_copy {
        let batch_bytes = batch.get_array_memory_size().max(1);
        let rows_per_chunk =
            (max_bytes as u64 * batch.num_rows() as u64 / batch_bytes as u64).max(1) as usize;
        let len = rows_per_chunk.min(remaining);
        return Ok((batch.slice(offset, len), offset + len));
    }

    let mut len = estimate_deep_copy_rows_for_budget(batch, offset, max_bytes).min(remaining);
    loop {
        if len == 1 && should_pass_through_single_row(batch, offset, max_bytes) {
            return Ok((batch.slice(offset, 1), offset + 1));
        }
        let copied = deep_copy_batch_sliced_compact_dictionaries(
            &batch.slice(offset, len),
            max_bytes,
            dict_cache,
        )?;
        if len == 1 || copied.get_array_memory_size() <= max_bytes {
            return Ok((copied, offset + len));
        }
        len = (len / 2).max(1);
    }
}

fn byte_array_range_bytes<T: ByteArrayType>(
    array: &GenericByteArray<T>,
    start: usize,
    end: usize,
) -> usize {
    let len = end.saturating_sub(start);
    if len == 0 {
        return 0;
    }
    let offsets = array.value_offsets();
    let data_bytes = offsets[end].as_usize() - offsets[start].as_usize();
    data_bytes
        .saturating_add(len.saturating_mul(std::mem::size_of::<T::Offset>()))
        .saturating_add(len.div_ceil(8))
}

fn range_materialized_bytes(array: &dyn Array, start: usize, end: usize) -> usize {
    let len = end.saturating_sub(start);
    if len == 0 {
        return 0;
    }
    match array.data_type() {
        DataType::Utf8 => byte_array_range_bytes(array.as_bytes::<Utf8Type>(), start, end),
        DataType::LargeUtf8 => {
            byte_array_range_bytes(array.as_bytes::<LargeUtf8Type>(), start, end)
        }
        DataType::Binary => byte_array_range_bytes(array.as_bytes::<BinaryType>(), start, end),
        DataType::LargeBinary => {
            byte_array_range_bytes(array.as_bytes::<LargeBinaryType>(), start, end)
        }
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].as_usize();
            let child_end = offsets[end].as_usize();
            range_materialized_bytes(list.values().as_ref(), child_start, child_end)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
                .saturating_add(len.div_ceil(8))
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].as_usize();
            let child_end = offsets[end].as_usize();
            range_materialized_bytes(list.values().as_ref(), child_start, child_end)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i64>()))
                .saturating_add(len.div_ceil(8))
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let child_start = offsets[start].as_usize();
            let child_end = offsets[end].as_usize();
            range_materialized_bytes(map.entries(), child_start, child_end)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
                .saturating_add(len.div_ceil(8))
        }
        DataType::FixedSizeList(_, size) => {
            let fsl = array.as_fixed_size_list();
            let width = (*size).max(0) as usize;
            let base = fsl.offset();
            range_materialized_bytes(
                fsl.values().as_ref(),
                base.saturating_add(start).saturating_mul(width),
                base.saturating_add(end).saturating_mul(width),
            )
            .saturating_add(len.div_ceil(8))
        }
        DataType::Struct(_) => {
            let st = array.as_struct();
            st.columns().iter().fold(len.div_ceil(8), |acc, col| {
                acc.saturating_add(range_materialized_bytes(col.as_ref(), start, end))
            })
        }
        DataType::FixedSizeBinary(width) => len
            .saturating_mul((*width).max(0) as usize)
            .saturating_add(len.div_ceil(8)),
        DataType::Boolean => len.div_ceil(8).saturating_mul(2),
        dt if dt.primitive_width().is_some() => len
            .saturating_mul(dt.primitive_width().unwrap())
            .saturating_add(len.div_ceil(8)),
        _ => (start..end).fold(0usize, |acc, row| {
            acc.saturating_add(element_materialized_bytes(array, row))
        }),
    }
}

pub(crate) fn element_materialized_bytes(array: &dyn Array, row: usize) -> usize {
    match array.data_type() {
        DataType::Utf8 => byte_array_range_bytes(array.as_bytes::<Utf8Type>(), row, row + 1),
        DataType::LargeUtf8 => {
            byte_array_range_bytes(array.as_bytes::<LargeUtf8Type>(), row, row + 1)
        }
        DataType::Binary => byte_array_range_bytes(array.as_bytes::<BinaryType>(), row, row + 1),
        DataType::LargeBinary => {
            byte_array_range_bytes(array.as_bytes::<LargeBinaryType>(), row, row + 1)
        }
        DataType::List(_)
        | DataType::LargeList(_)
        | DataType::Map(_, _)
        | DataType::FixedSizeList(_, _)
        | DataType::Struct(_) => range_materialized_bytes(array, row, row + 1),
        DataType::Utf8View => {
            let view = array.as_string_view();
            let payload = if view.is_valid(row) {
                let len = view.value(row).len();
                if len > 12 { len } else { 0 }
            } else {
                0
            };
            std::mem::size_of::<u128>() + payload + 1
        }
        DataType::BinaryView => {
            let view = array.as_binary_view();
            let payload = if view.is_valid(row) {
                let len = view.value(row).len();
                if len > 12 { len } else { 0 }
            } else {
                0
            };
            std::mem::size_of::<u128>() + payload + 1
        }
        DataType::Dictionary(key_type, _) => {
            let key_bytes = key_type.primitive_width().unwrap_or(8) + 1;
            let val_bytes = downcast_dictionary_array!(
                array => {
                    array
                        .key(row)
                        .map_or(0, |k| element_materialized_bytes(array.values().as_ref(), k))
                }
                _ => 0,
            );
            key_bytes + val_bytes
        }
        DataType::FixedSizeBinary(width) => (*width).max(0) as usize + 1,
        DataType::Boolean => 1,
        dt => dt
            .primitive_width()
            .map(|w| w + 1)
            .unwrap_or_else(|| array.get_array_memory_size().div_ceil(array.len().max(1))),
    }
}

enum DictTracker {
    None,
    Dict(HashSet<usize>),
    Child(Box<Self>),
    Children(Vec<Self>),
}

impl DictTracker {
    fn for_type(dt: &DataType) -> Self {
        match dt {
            DataType::Dictionary(_, _) => Self::Dict(HashSet::new()),
            DataType::List(f)
            | DataType::LargeList(f)
            | DataType::ListView(f)
            | DataType::LargeListView(f)
            | DataType::FixedSizeList(f, _)
            | DataType::Map(f, _) => {
                let inner = Self::for_type(f.data_type());
                if matches!(inner, Self::None) {
                    Self::None
                } else {
                    Self::Child(Box::new(inner))
                }
            }
            DataType::Struct(fields) => {
                let children: Vec<_> = fields
                    .iter()
                    .map(|f| Self::for_type(f.data_type()))
                    .collect();
                if children.iter().all(|c| matches!(c, Self::None)) {
                    Self::None
                } else {
                    Self::Children(children)
                }
            }
            _ => Self::None,
        }
    }
}

fn range_materialized_bytes_tracked(
    array: &dyn Array,
    start: usize,
    end: usize,
    tracker: &mut DictTracker,
) -> usize {
    let len = end.saturating_sub(start);
    if len == 0 {
        return 0;
    }
    if matches!(tracker, DictTracker::None) {
        return range_materialized_bytes(array, start, end);
    }
    match (array.data_type(), tracker) {
        (DataType::Dictionary(key_type, _), DictTracker::Dict(seen)) => {
            let key_bytes = len
                .saturating_mul(key_type.primitive_width().unwrap_or(8))
                .saturating_add(len.div_ceil(8));
            let added_value_bytes = downcast_dictionary_array!(
                array => {
                    let mut sum = 0usize;
                    for row in start..end {
                        if let Some(dict_idx) = array.key(row)
                            && seen.insert(dict_idx)
                        {
                            sum = sum.saturating_add(element_materialized_bytes(
                                array.values().as_ref(),
                                dict_idx,
                            ));
                        }
                    }
                    sum
                }
                _ => 0,
            );
            key_bytes.saturating_add(added_value_bytes)
        }
        (DataType::List(_), DictTracker::Child(inner)) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].as_usize();
            let child_end = offsets[end].as_usize();
            range_materialized_bytes_tracked(list.values().as_ref(), child_start, child_end, inner)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
                .saturating_add(len.div_ceil(8))
        }
        (DataType::LargeList(_), DictTracker::Child(inner)) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].as_usize();
            let child_end = offsets[end].as_usize();
            range_materialized_bytes_tracked(list.values().as_ref(), child_start, child_end, inner)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i64>()))
                .saturating_add(len.div_ceil(8))
        }
        (DataType::ListView(_), DictTracker::Child(inner)) => {
            let list = array.as_list_view::<i32>();
            let mut sum = len
                .saturating_mul(std::mem::size_of::<i32>() * 2)
                .saturating_add(len.div_ceil(8));
            for row in start..end {
                if list.is_valid(row) {
                    let off = list.value_offset(row) as usize;
                    let sz = list.value_size(row) as usize;
                    sum = sum.saturating_add(range_materialized_bytes_tracked(
                        list.values().as_ref(),
                        off,
                        off.saturating_add(sz),
                        inner,
                    ));
                }
            }
            sum
        }
        (DataType::LargeListView(_), DictTracker::Child(inner)) => {
            let list = array.as_list_view::<i64>();
            let mut sum = len
                .saturating_mul(std::mem::size_of::<i64>() * 2)
                .saturating_add(len.div_ceil(8));
            for row in start..end {
                if list.is_valid(row) {
                    let off = list.value_offset(row) as usize;
                    let sz = list.value_size(row) as usize;
                    sum = sum.saturating_add(range_materialized_bytes_tracked(
                        list.values().as_ref(),
                        off,
                        off.saturating_add(sz),
                        inner,
                    ));
                }
            }
            sum
        }
        (DataType::Map(_, _), DictTracker::Child(inner)) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let child_start = offsets[start].as_usize();
            let child_end = offsets[end].as_usize();
            range_materialized_bytes_tracked(map.entries(), child_start, child_end, inner)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
                .saturating_add(len.div_ceil(8))
        }
        (DataType::FixedSizeList(_, size), DictTracker::Child(inner)) => {
            let fsl = array.as_fixed_size_list();
            let width = (*size).max(0) as usize;
            let base = fsl.offset();
            range_materialized_bytes_tracked(
                fsl.values().as_ref(),
                base.saturating_add(start).saturating_mul(width),
                base.saturating_add(end).saturating_mul(width),
                inner,
            )
            .saturating_add(len.div_ceil(8))
        }
        (DataType::Struct(_), DictTracker::Children(children)) => {
            let st = array.as_struct();
            st.columns().iter().zip(children.iter_mut()).fold(
                len.div_ceil(8),
                |acc, (col, child_tracker)| {
                    acc.saturating_add(range_materialized_bytes_tracked(
                        col.as_ref(),
                        start,
                        end,
                        child_tracker,
                    ))
                },
            )
        }
        _ => range_materialized_bytes(array, start, end),
    }
}

fn estimate_deep_copy_rows_for_budget(
    batch: &RecordBatch,
    start: usize,
    max_bytes: usize,
) -> usize {
    let num_rows = batch.num_rows();
    let num_cols = batch.num_columns();
    let mut trackers: Vec<DictTracker> = batch
        .columns()
        .iter()
        .map(|col| DictTracker::for_type(col.data_type()))
        .collect();

    // Reserve a small base overhead for Arrow buffer alignment per column.
    let mut acc_bytes = num_cols * 64;
    let mut count = 0usize;

    for row in start..num_rows {
        let mut row_bytes = 0usize;
        for (col, tracker) in batch.columns().iter().zip(trackers.iter_mut()) {
            let col_bytes = range_materialized_bytes_tracked(col.as_ref(), row, row + 1, tracker);
            row_bytes = row_bytes.saturating_add(col_bytes);
        }

        if count > 0 && acc_bytes.saturating_add(row_bytes) > max_bytes {
            break;
        }
        acc_bytes = acc_bytes.saturating_add(row_bytes);
        count += 1;
    }

    count.max(1)
}

#[cfg(test)]
fn slice_batch(
    batch: RecordBatch,
    max_bytes: usize,
    deep_copy: bool,
) -> Result<Vec<RecordBatch>, ArrowError> {
    if batch.get_array_memory_size() <= max_bytes || batch.num_rows() == 0 {
        return Ok(vec![batch]);
    }
    let mut result = Vec::new();
    let mut offset = 0;
    let mut dict_cache = CompactedDictCache::default();
    while offset < batch.num_rows() {
        let (slice, next_offset) =
            take_next_slice(&batch, offset, max_bytes, deep_copy, &mut dict_cache)?;
        result.push(slice);
        offset = next_offset;
    }
    Ok(result)
}

/// Internal state for [`rechunk_stream_by_size`].
///
/// Kept as a named struct so the `try_unfold` closure stays readable.
struct RechunkState<S> {
    input: Pin<Box<S>>,
    accumulated: Vec<RecordBatch>,
    pending: Option<(RecordBatch, usize, CompactedDictCache)>,
    acc_bytes: usize,
    done: bool,
    input_schema: SchemaRef,
    min_bytes: usize,
    max_bytes: usize,
    deep_copy: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use arrow_array::Int32Array;
    use arrow_schema::{DataType, Field, Schema};
    use futures::executor::block_on;

    /// A single row that shares a large source buffer must report its own
    /// size, not the buffer's. Callers budget on this figure, and an inflated
    /// one makes a small row look impossible to place.
    #[test]
    fn a_single_row_slice_reports_its_own_size() {
        use arrow_array::LargeStringArray;

        let row = "x".repeat(100 * 1024);
        let values: Vec<&str> = (0..2000).map(|_| row.as_str()).collect();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "text",
            DataType::LargeUtf8,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(LargeStringArray::from(values))]).unwrap();
        let whole = batch.get_array_memory_size();

        let one_row = batch.slice(7, 1);
        assert_eq!(
            one_row.get_array_memory_size(),
            whole,
            "a slice shares its source buffer, which is the reason this test exists"
        );

        // Budget far below the row so the split recurses to the single-row floor.
        let chunks = slice_batch(one_row, 1024, true).unwrap();
        assert_eq!(chunks.len(), 1);
        let measured = chunks[0].get_array_memory_size();
        assert_eq!(chunks[0].num_rows(), 1);
        assert!(
            measured < whole / 100,
            "single row still measured as {measured} bytes against a {whole} byte source"
        );
    }

    fn make_batch(num_rows: usize) -> RecordBatch {
        let schema = test_schema();
        let values: Vec<i32> = (0..num_rows as i32).collect();
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(values))]).unwrap()
    }

    fn test_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]))
    }

    fn collect_rechunked(
        batches: Vec<RecordBatch>,
        min_bytes: usize,
        max_bytes: usize,
    ) -> Vec<RecordBatch> {
        let input = stream::iter(batches.into_iter().map(Ok::<_, ArrowError>));
        let rechunked = rechunk_stream_by_size(input, test_schema(), min_bytes, max_bytes);
        block_on(rechunked.collect::<Vec<_>>())
            .into_iter()
            .map(|r| r.unwrap())
            .collect()
    }

    fn total_rows(batches: &[RecordBatch]) -> usize {
        batches.iter().map(|b| b.num_rows()).sum()
    }

    #[test]
    fn test_empty_stream() {
        let result = collect_rechunked(vec![], 100, 200);
        assert!(result.is_empty());
    }

    #[test]
    fn test_single_batch_passthrough() {
        let batch = make_batch(100);
        let bytes = batch.get_array_memory_size();
        // Batch is between min and max — should pass through as-is.
        let result = collect_rechunked(vec![batch], bytes / 2, bytes * 2);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].num_rows(), 100);
    }

    #[test]
    fn test_small_batches_concatenated() {
        let one_batch_bytes = make_batch(10).get_array_memory_size();
        let batches: Vec<_> = (0..8).map(|_| make_batch(10)).collect();
        // min = 5 batches worth, max = 10 batches worth.
        let result = collect_rechunked(batches, one_batch_bytes * 5, one_batch_bytes * 10);
        assert_eq!(total_rows(&result), 80);
        // Should have been concatenated into fewer batches than the 8 inputs.
        assert!(
            result.len() < 8,
            "expected fewer output batches, got {}",
            result.len()
        );
    }

    #[test]
    fn test_large_batch_sliced() {
        let batch = make_batch(1000);
        let bytes = batch.get_array_memory_size();
        let result = collect_rechunked(vec![batch], bytes / 8, bytes / 4);
        assert_eq!(total_rows(&result), 1000);
        assert!(
            result.len() >= 4,
            "expected at least 4 slices, got {}",
            result.len()
        );
    }

    #[test]
    fn test_single_row_slice_is_deep_copied() {
        let batch = make_batch(1_000);
        let sliced = batch.slice(500, 1);
        let max_bytes = 256;
        assert!(sliced.get_array_memory_size() > max_bytes);

        let input = stream::iter(vec![Ok::<_, ArrowError>(sliced)]);
        let rechunked = rechunk_stream_by_size_deep_copy(input, test_schema(), 0, max_bytes);
        let result = block_on(rechunked.collect::<Vec<_>>())
            .into_iter()
            .map(|result| result.unwrap())
            .collect::<Vec<_>>();

        assert_eq!(result.len(), 1);
        assert_eq!(result[0].num_rows(), 1);
        let result_bytes = result[0].get_array_memory_size();
        assert!(
            result_bytes <= max_bytes,
            "deep-copied row uses {result_bytes} bytes, expected at most {max_bytes}"
        );
    }

    #[test]
    fn test_sliced_leftovers_are_not_recombined() {
        // When a large batch is sliced, leftover slices should be delivered
        // one at a time without being split again or concatenated back
        // together. We verify zero-copy behavior by checking that
        // every output buffer pointer falls inside the original batch's
        // allocation (i.e. they are all zero-copy slices, not fresh copies).
        let batch = make_batch(1000);
        let bytes = batch.get_array_memory_size();
        let orig_data = batch.column(0).to_data();
        let orig_buf = &orig_data.buffers()[0];
        let orig_start = orig_buf.as_ptr() as usize;
        let orig_end = orig_start + orig_buf.len();

        let result = collect_rechunked(vec![batch], bytes / 8, bytes / 4);

        assert_eq!(total_rows(&result), 1000);
        assert_eq!(
            result.iter().map(RecordBatch::num_rows).collect::<Vec<_>>(),
            vec![250, 250, 250, 250],
            "leftover slices must not be split again using the parent buffer size"
        );

        for (i, b) in result.iter().enumerate() {
            let ptr = b.column(0).to_data().buffers()[0].as_ptr() as usize;
            assert!(
                ptr >= orig_start && ptr < orig_end,
                "slice {i} buffer at {ptr:#x} is outside the original allocation \
                 [{orig_start:#x}, {orig_end:#x}) — it was re-concatenated"
            );
        }
    }

    #[test]
    fn test_flush_remainder_on_stream_end() {
        // Data below min_bytes should still be flushed when the stream ends.
        let batch = make_batch(10);
        let bytes = batch.get_array_memory_size();
        let result = collect_rechunked(vec![batch], bytes * 100, bytes * 200);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].num_rows(), 10);
    }

    #[test]
    fn test_large_then_small_batches() {
        // After a large batch is fully drained, subsequent small batches
        // should be accumulated normally.
        let large = make_batch(1000);
        let large_bytes = large.get_array_memory_size();
        let small_bytes = make_batch(10).get_array_memory_size();
        let batches = vec![
            large,
            make_batch(10),
            make_batch(10),
            make_batch(10),
            make_batch(10),
            make_batch(10),
        ];
        let result = collect_rechunked(batches, small_bytes * 3, large_bytes / 4);
        assert_eq!(total_rows(&result), 1050);
        assert_eq!(
            result.iter().map(RecordBatch::num_rows).collect::<Vec<_>>(),
            vec![250, 250, 250, 250, 30, 20]
        );
    }

    #[test]
    fn test_row_preservation_across_slicing() {
        // Verify that every input row appears exactly once in the output
        // and in the correct order after slicing.
        let batch = make_batch(237); // odd count to exercise remainder slice
        let bytes = batch.get_array_memory_size();
        let result = collect_rechunked(vec![batch], bytes / 8, bytes / 5);

        assert_eq!(total_rows(&result), 237);

        let values: Vec<i32> = result
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        let expected: Vec<i32> = (0..237).collect();
        assert_eq!(values, expected);
    }

    #[test]
    fn test_min_bytes_zero_still_yields_all_rows() {
        // When min_bytes=0, the stream should still yield every batch.
        // This is the "chop only, don't coalesce" use case.
        let batches: Vec<_> = (0..5).map(|_| make_batch(100)).collect();
        let batch_bytes = batches[0].get_array_memory_size();
        let result = collect_rechunked(batches, 0, batch_bytes * 2);
        assert_eq!(total_rows(&result), 500);
    }

    #[test]
    fn test_min_bytes_zero_slices_oversized() {
        // min_bytes=0 with a small max_bytes should still slice large batches.
        let batch = make_batch(1000);
        let bytes = batch.get_array_memory_size();
        let result = collect_rechunked(vec![batch], 0, bytes / 4);
        assert_eq!(total_rows(&result), 1000);
        assert_eq!(
            result.iter().map(RecordBatch::num_rows).collect::<Vec<_>>(),
            vec![250, 250, 250, 250]
        );
    }

    /// Build a batch with one variable-length string column.
    /// Every row is `small_size` bytes except the row at index `big_row_idx`
    /// which is `big_size` bytes.
    fn make_variable_batch(
        num_rows: usize,
        small_size: usize,
        big_row_idx: usize,
        big_size: usize,
    ) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, false)]));
        let values: Vec<String> = (0..num_rows)
            .map(|i| {
                if i == big_row_idx {
                    "X".repeat(big_size)
                } else {
                    "x".repeat(small_size)
                }
            })
            .collect();
        let array = arrow_array::StringArray::from(values);
        RecordBatch::try_new(schema, vec![Arc::new(array)]).unwrap()
    }

    fn variable_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, false)]))
    }

    #[test]
    fn test_variable_length_tail_is_not_resliced() {
        let batch = make_variable_batch(100, 256, usize::MAX, 256);
        let bytes = batch.get_array_memory_size();
        let max_bytes = bytes - bytes / 4;
        let input = stream::iter(vec![Ok::<_, ArrowError>(batch)]);
        let rechunked = rechunk_stream_by_size(input, variable_schema(), max_bytes, max_bytes);
        let result: Vec<_> = block_on(rechunked.collect::<Vec<_>>())
            .into_iter()
            .map(Result::unwrap)
            .collect();

        assert_eq!(
            result.iter().map(RecordBatch::num_rows).collect::<Vec<_>>(),
            vec![75, 25]
        );
        assert_eq!(total_rows(&result), 100);
    }

    fn collect_rechunked_variable(
        batches: Vec<RecordBatch>,
        min_bytes: usize,
        max_bytes: usize,
    ) -> Vec<RecordBatch> {
        let input = stream::iter(batches.into_iter().map(Ok::<_, ArrowError>));
        let rechunked =
            rechunk_stream_by_size_deep_copy(input, variable_schema(), min_bytes, max_bytes);
        block_on(rechunked.collect::<Vec<_>>())
            .into_iter()
            .map(|r| r.unwrap())
            .collect()
    }

    #[test]
    fn test_oversized_row_at_end() {
        // 100 rows: 99 small (64 bytes each) + 1 large (100KiB) at the end.
        let batch = make_variable_batch(100, 64, 99, 100 * 1024);
        let max_bytes = 64 * 1024;
        let result = collect_rechunked_variable(vec![batch], 0, max_bytes);
        assert_eq!(total_rows(&result), 100);
        for (i, b) in result.iter().enumerate() {
            let size = b.get_array_memory_size();
            assert!(
                size <= max_bytes || b.num_rows() == 1,
                "batch {i} has {size} bytes (max {max_bytes}) and {} rows",
                b.num_rows()
            );
        }
    }

    #[test]
    fn test_oversized_row_at_start() {
        // 100 rows: 1 large (100KiB) at the start + 99 small (64 bytes each).
        let batch = make_variable_batch(100, 64, 0, 100 * 1024);
        let max_bytes = 64 * 1024;
        let result = collect_rechunked_variable(vec![batch], 0, max_bytes);
        assert_eq!(total_rows(&result), 100);
        for (i, b) in result.iter().enumerate() {
            let size = b.get_array_memory_size();
            assert!(
                size <= max_bytes || b.num_rows() == 1,
                "batch {i} has {size} bytes (max {max_bytes}) and {} rows",
                b.num_rows()
            );
        }
    }

    #[test]
    fn test_oversized_row_in_middle() {
        // 100 rows: 1 large (100KiB) in the middle + 99 small (64 bytes each).
        let batch = make_variable_batch(100, 64, 50, 100 * 1024);
        let max_bytes = 64 * 1024;
        let result = collect_rechunked_variable(vec![batch], 0, max_bytes);
        assert_eq!(total_rows(&result), 100);
        for (i, b) in result.iter().enumerate() {
            let size = b.get_array_memory_size();
            assert!(
                size <= max_bytes || b.num_rows() == 1,
                "batch {i} has {size} bytes (max {max_bytes}) and {} rows",
                b.num_rows()
            );
        }
    }

    #[test]
    fn test_error_propagation() {
        let input = stream::iter(vec![
            Ok(make_batch(10)),
            Err(ArrowError::ComputeError("boom".into())),
            Ok(make_batch(10)),
        ]);
        let rechunked = rechunk_stream_by_size(input, test_schema(), 1, usize::MAX);
        let results: Vec<Result<RecordBatch, ArrowError>> = block_on(rechunked.collect());
        assert!(results.iter().any(|r| r.is_err()));
    }

    #[test]
    fn test_incremental_deep_copy_repeated_dictionary_and_aliased_views() {
        use arrow_array::cast::AsArray;
        use arrow_array::types::Int32Type;
        use arrow_array::{DictionaryArray, StringArray, StringViewArray};
        use futures::StreamExt;

        // 1. Repeated cycling Dictionary keys: 128 distinct 8 KiB entries = 1 MiB dictionary
        // cycled across 512 rows, with max_bytes = 64 KiB.
        // Incremental emission must keep each emitted slice <= max_bytes and preserve exact values.
        let dict_entries: Vec<String> = (0..128)
            .map(|i| format!("d_{i:04}_{}", "x".repeat(8 * 1024)))
            .collect();
        let keys: Vec<Option<i32>> = (0..512).map(|r| Some(r % 128)).collect();
        let dict = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(keys),
            Arc::new(StringArray::from(dict_entries.clone())),
        )
        .unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "d",
            dict.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(dict)]).unwrap();
        let max_bytes = 64 * 1024;
        let input = stream::iter(vec![Ok::<_, ArrowError>(batch)]);
        let mut s = Box::pin(rechunk_stream_by_size_deep_copy(
            input, schema, 0, max_bytes,
        ));

        let mut out_rows = 0usize;
        let mut slice_count = 0usize;
        while let Some(item) = block_on(s.next()) {
            let chunk = item.unwrap();
            slice_count += 1;
            assert!(
                chunk.get_array_memory_size() <= max_bytes || chunk.num_rows() == 1,
                "dictionary slice {slice_count} exceeded max_bytes: {} > {max_bytes}",
                chunk.get_array_memory_size()
            );
            let d = chunk.column(0).as_dictionary::<Int32Type>();
            let vals = d.values().as_string::<i32>();
            for i in 0..chunk.num_rows() {
                let expected = &dict_entries[(out_rows + i) % 128];
                assert_eq!(vals.value(d.keys().value(i) as usize), expected.as_str());
            }
            out_rows += chunk.num_rows();
        }
        assert_eq!(out_rows, 512);
        assert!(slice_count >= 16);

        // 2. Aliased Utf8View payload: 128 rows referencing the same 8 KiB string in one backing buffer.
        // `.gc()` copies per row, so pre-copy sizing must bound each slice <= max_bytes.
        let payload = "v".repeat(8 * 1024);
        let view_vals: Vec<&str> = (0..128).map(|_| payload.as_str()).collect();
        let views = StringViewArray::from(view_vals);
        let vschema = Arc::new(Schema::new(vec![Field::new(
            "v",
            DataType::Utf8View,
            false,
        )]));
        let vbatch = RecordBatch::try_new(vschema.clone(), vec![Arc::new(views)]).unwrap();
        let vinput = stream::iter(vec![Ok::<_, ArrowError>(vbatch)]);
        let mut vs = Box::pin(rechunk_stream_by_size_deep_copy(
            vinput, vschema, 0, max_bytes,
        ));
        let mut vrows = 0usize;
        let mut vslices = 0usize;
        while let Some(item) = block_on(vs.next()) {
            let chunk = item.unwrap();
            vslices += 1;
            assert!(
                chunk.get_array_memory_size() <= max_bytes || chunk.num_rows() == 1,
                "view slice {vslices} exceeded max_bytes: {} > {max_bytes}",
                chunk.get_array_memory_size()
            );
            let sv = chunk.column(0).as_string_view();
            for i in 0..chunk.num_rows() {
                assert_eq!(sv.value(i), payload.as_str());
            }
            vrows += chunk.num_rows();
        }
        assert_eq!(vrows, 128);
        assert!(vslices >= 16);
    }

    #[test]
    fn test_rechunk_sliced_dictionary_utf8_view_drops_unused_buffer() {
        use arrow_array::cast::AsArray;
        use arrow_array::types::Int32Type;
        use arrow_array::{ArrayRef, DictionaryArray, Int32Array, StringViewArray};
        use futures::TryStreamExt;
        use futures::executor::block_on;

        let big = "x".repeat(4 * 1024 * 1024);
        let values = StringViewArray::from(vec![big.as_str(), "short"]).slice(1, 1);
        let dict =
            DictionaryArray::<Int32Type>::try_new(Int32Array::from(vec![0; 8]), Arc::new(values))
                .unwrap();
        let batch = RecordBatch::try_from_iter([("d", Arc::new(dict) as ArrayRef)]).unwrap();
        let schema = batch.schema();
        let cap = 64 * 1024;
        let input = stream::iter([Ok::<_, ArrowError>(batch)]);
        let chunks: Vec<RecordBatch> =
            block_on(rechunk_stream_by_size_deep_copy(input, schema, 0, cap).try_collect())
                .unwrap();

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].num_rows(), 8);
        assert!(
            chunks[0].get_array_memory_size() <= cap,
            "compacted dictionary Utf8View batch must release unused 4 MiB buffer, got {}",
            chunks[0].get_array_memory_size()
        );
        let out = chunks[0].column(0).as_dictionary::<Int32Type>();
        let out_vals = out.values().as_string_view();
        for i in 0..out.len() {
            assert_eq!(out_vals.value(out.keys().value(i) as usize), "short");
        }
    }

    #[test]
    fn test_rechunk_deep_copy_bounds_skewed_nested_payloads() {
        use arrow_array::builder::{
            BinaryBuilder, FixedSizeListBuilder, GenericListBuilder, MapBuilder, StringBuilder,
            UInt8Builder,
        };
        use arrow_array::cast::AsArray;
        use arrow_array::{ArrayRef, Int32Array, StructArray};
        use arrow_schema::Fields;
        use futures::TryStreamExt;

        // 4 leading 256 KiB rows + 60 tiny 32 B rows: average width is ~16 KiB,
        // so naive average-width sizing would pick ~16 rows (~1 MiB) before
        // copying. Exact nested per-row estimation must bound the first window
        // to <= 2 rows under max_bytes = 512 KiB.
        const HUGE_ROWS: usize = 4;
        const TINY_ROWS: usize = 60;
        const TOTAL_ROWS: usize = HUGE_ROWS + TINY_ROWS;
        const HUGE_LEN: usize = 256 * 1024;
        const TINY_LEN: usize = 32;
        const MAX_BYTES: usize = 512 * 1024;

        let mut list_builder = GenericListBuilder::<i32, _>::new(UInt8Builder::new());
        let mut large_list_builder = GenericListBuilder::<i64, _>::new(UInt8Builder::new());
        let mut map_builder = MapBuilder::new(None, StringBuilder::new(), BinaryBuilder::new());
        let mut fsl_builder = FixedSizeListBuilder::new(BinaryBuilder::new(), 1);
        let mut ids = Vec::with_capacity(TOTAL_ROWS);

        for row in 0..TOTAL_ROWS {
            ids.push(row as i32);
            let len = if row < HUGE_ROWS { HUGE_LEN } else { TINY_LEN };
            let fill = (row % 251) as u8;
            list_builder.values().append_slice(&vec![fill; len]);
            list_builder.append(true);

            large_list_builder.values().append_slice(&vec![fill; len]);
            large_list_builder.append(true);

            map_builder.keys().append_value("k");
            map_builder.values().append_value(vec![fill; len]);
            map_builder.append(true).unwrap();

            fsl_builder.values().append_value(vec![fill; len]);
            fsl_builder.append(true);
        }

        let list_arr: ArrayRef = Arc::new(list_builder.finish());
        let struct_arr: ArrayRef = Arc::new(StructArray::new(
            Fields::from(vec![Field::new(
                "payload",
                list_arr.data_type().clone(),
                true,
            )]),
            vec![list_arr],
            None,
        ));
        let large_list_arr: ArrayRef = Arc::new(large_list_builder.finish());
        let map_arr: ArrayRef = Arc::new(map_builder.finish());
        let fsl_full: ArrayRef = Arc::new(fsl_builder.finish());

        // Check each nested type independently, including a sliced FixedSizeList
        // whose offset > 0 to verify offset-aware range sizing.
        for (name, col, slice_offset, expected_rows, expected_first_max) in [
            ("struct_list", struct_arr, 0usize, TOTAL_ROWS, 2usize),
            ("large_list", large_list_arr, 0usize, TOTAL_ROWS, 2usize),
            ("map", map_arr, 0usize, TOTAL_ROWS, 2usize),
            (
                "sliced_fsl",
                fsl_full.slice(1, TOTAL_ROWS - 1),
                1usize,
                TOTAL_ROWS - 1,
                2usize,
            ),
        ] {
            let id_col: ArrayRef = Arc::new(Int32Array::from(ids[slice_offset..].to_vec()));
            let batch = RecordBatch::try_from_iter([("id", id_col), (name, col)]).unwrap();

            let est = estimate_deep_copy_rows_for_budget(&batch, 0, MAX_BYTES);
            assert!(
                est <= expected_first_max,
                "{name}: expected pre-copy row estimate <= {expected_first_max}, got {est}"
            );

            let schema = batch.schema();
            let chunks: Vec<RecordBatch> = block_on(
                rechunk_stream_by_size_deep_copy(
                    stream::iter([Ok::<_, ArrowError>(batch)]),
                    schema,
                    0,
                    MAX_BYTES,
                )
                .try_collect(),
            )
            .unwrap();

            let mut seen_ids = Vec::with_capacity(expected_rows);
            for (idx, chunk) in chunks.iter().enumerate() {
                assert!(
                    chunk.num_rows() == 1 || chunk.get_array_memory_size() <= MAX_BYTES,
                    "{name}: chunk {idx} exceeded MAX_BYTES: {} > {MAX_BYTES} (rows={})",
                    chunk.get_array_memory_size(),
                    chunk.num_rows()
                );
                let col_ids = chunk
                    .column(0)
                    .as_primitive::<arrow_array::types::Int32Type>();
                seen_ids.extend(col_ids.values().iter().copied());
            }
            assert_eq!(seen_ids, ids[slice_offset..], "{name}: row parity mismatch");
        }
    }

    #[test]
    fn test_rechunk_deep_copy_bounds_nested_struct_dictionary_skewed_and_shared() {
        use arrow_array::builder::BinaryBuilder;
        use arrow_array::cast::AsArray;
        use arrow_array::types::Int32Type;
        use arrow_array::{
            ArrayRef, BinaryArray, DictionaryArray, Int32Array, StringArray, StructArray,
        };
        use arrow_buffer::{Buffer, OffsetBuffer};
        use arrow_schema::Fields;
        use futures::TryStreamExt;

        // 1. Skewed Struct<Dictionary, Binary>: 4 leading 256 KiB binary rows +
        // 60 tiny 32 B rows alongside a 4-entry Dictionary inside a Struct.
        // Pre-copy recursive DictTracker sizing must cap the first window at <= 2
        // rows under max_bytes = 512 KiB (never average-width copying all 4 huge rows).
        const HUGE_ROWS: usize = 4;
        const TINY_ROWS: usize = 60;
        const TOTAL_ROWS: usize = HUGE_ROWS + TINY_ROWS;
        const HUGE_LEN: usize = 256 * 1024;
        const TINY_LEN: usize = 32;
        const MAX_BYTES: usize = 512 * 1024;

        let dict_vals: ArrayRef =
            Arc::new(StringArray::from(vec!["alpha", "beta", "gamma", "delta"]));
        let dict_keys = Int32Array::from_iter_values((0..TOTAL_ROWS).map(|i| (i % 4) as i32));
        let dict_col: ArrayRef =
            Arc::new(DictionaryArray::<Int32Type>::try_new(dict_keys, dict_vals).unwrap());
        let mut bin_builder =
            BinaryBuilder::with_capacity(TOTAL_ROWS, HUGE_ROWS * HUGE_LEN + TINY_ROWS * TINY_LEN);
        for row in 0..TOTAL_ROWS {
            let len = if row < HUGE_ROWS { HUGE_LEN } else { TINY_LEN };
            bin_builder.append_value(vec![(row % 251) as u8; len]);
        }
        let bin_col: ArrayRef = Arc::new(bin_builder.finish());
        let struct_col: ArrayRef = Arc::new(StructArray::new(
            Fields::from(vec![
                Field::new("tag", dict_col.data_type().clone(), false),
                Field::new("payload", DataType::Binary, false),
            ]),
            vec![dict_col, bin_col],
            None,
        ));
        let ids: Vec<i32> = (0..TOTAL_ROWS as i32).collect();
        let batch = RecordBatch::try_from_iter([
            ("id", Arc::new(Int32Array::from(ids.clone())) as ArrayRef),
            ("nested", struct_col),
        ])
        .unwrap();

        let est = estimate_deep_copy_rows_for_budget(&batch, 0, MAX_BYTES);
        assert!(
            est <= 2,
            "Struct<Dictionary, Binary> pre-copy estimate must be <= 2, got {est}"
        );
        let schema = batch.schema();
        let chunks: Vec<RecordBatch> = block_on(
            rechunk_stream_by_size_deep_copy(
                stream::iter([Ok::<_, ArrowError>(batch)]),
                schema,
                0,
                MAX_BYTES,
            )
            .try_collect(),
        )
        .unwrap();
        let mut seen_ids = Vec::with_capacity(TOTAL_ROWS);
        for (idx, chunk) in chunks.iter().enumerate() {
            assert!(
                chunk.num_rows() == 1 || chunk.get_array_memory_size() <= MAX_BYTES,
                "nested struct dict chunk {idx} exceeded MAX_BYTES: {} > {MAX_BYTES}",
                chunk.get_array_memory_size()
            );
            seen_ids.extend(
                chunk
                    .column(0)
                    .as_primitive::<Int32Type>()
                    .values()
                    .iter()
                    .copied(),
            );
        }
        assert_eq!(seen_ids, ids);

        // 2. Oversized compact shared dictionary (both single-entry and 2-entry
        // where each entry > max_bytes) shares its compact values buffer zero-copy.
        const ENTRY_LEN: usize = 1024 * 1024;
        let big_buf = Buffer::from_vec(vec![0x5Au8; ENTRY_LEN * 2]);
        let two_entry_vals: ArrayRef = Arc::new(BinaryArray::new(
            OffsetBuffer::new(vec![0i32, ENTRY_LEN as i32, (ENTRY_LEN * 2) as i32].into()),
            big_buf,
            None,
        ));
        let orig_ptr = two_entry_vals.to_data().buffers()[1].as_ptr() as usize;
        let two_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![0, 1, 0, 1]),
                two_entry_vals,
            )
            .unwrap(),
        );
        let big_batch = RecordBatch::try_from_iter([("d", two_dict)]).unwrap();
        let big_schema = big_batch.schema();
        let big_chunks: Vec<RecordBatch> = block_on(
            rechunk_stream_by_size_deep_copy(
                stream::iter([Ok::<_, ArrowError>(big_batch)]),
                big_schema,
                0,
                256 * 1024,
            )
            .try_collect(),
        )
        .unwrap();
        assert_eq!(
            big_chunks.iter().map(RecordBatch::num_rows).sum::<usize>(),
            4
        );
        for chunk in &big_chunks {
            let d = chunk.column(0).as_dictionary::<Int32Type>();
            assert_eq!(
                d.values().to_data().buffers()[1].as_ptr() as usize,
                orig_ptr,
                "unshrinkable compact dictionary values must be shared zero-copy"
            );
        }

        // 3. Sliced-parent oversized dictionary values (`[1 MiB, 64 B].slice(0, 1)`
        // and `[64 B, 1 MiB].slice(1, 1)`) with negligible reclaimable bytes must
        // ALSO share their backing buffer zero-copy instead of duplicating 1 MiB.
        let mut sliced_parent_builder = BinaryBuilder::with_capacity(2, ENTRY_LEN + 64);
        sliced_parent_builder.append_value(vec![0x11u8; ENTRY_LEN]);
        sliced_parent_builder.append_value(vec![0x22u8; 64]);
        let parent_a: ArrayRef = Arc::new(sliced_parent_builder.finish());
        let parent_a_ptr = parent_a.to_data().buffers()[1].as_ptr() as usize;
        let sliced_a = parent_a.slice(0, 1);

        let mut sliced_parent_b = BinaryBuilder::with_capacity(2, ENTRY_LEN + 64);
        sliced_parent_b.append_value(vec![0x33u8; 64]);
        sliced_parent_b.append_value(vec![0x44u8; ENTRY_LEN]);
        let parent_b: ArrayRef = Arc::new(sliced_parent_b.finish());
        let parent_b_ptr = parent_b.to_data().buffers()[1].as_ptr() as usize;
        let sliced_b = parent_b.slice(1, 1);

        for (label, vals, expected_ptr) in [
            ("head_slice", sliced_a, parent_a_ptr),
            ("tail_slice", sliced_b, parent_b_ptr),
        ] {
            let dict: ArrayRef = Arc::new(
                DictionaryArray::<Int32Type>::try_new(Int32Array::from(vec![0, 0]), vals).unwrap(),
            );
            let b = RecordBatch::try_from_iter([("d", dict)]).unwrap();
            let s = b.schema();
            let chunks: Vec<RecordBatch> = block_on(
                rechunk_stream_by_size_deep_copy(
                    stream::iter([Ok::<_, ArrowError>(b)]),
                    s,
                    0,
                    256 * 1024,
                )
                .try_collect(),
            )
            .unwrap();
            assert_eq!(chunks.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
            for chunk in &chunks {
                let d = chunk.column(0).as_dictionary::<Int32Type>();
                assert_eq!(
                    d.values().to_data().buffers()[1].as_ptr() as usize,
                    expected_ptr,
                    "{label}: sliced-parent oversized dictionary values must be shared zero-copy"
                );
            }
        }

        // 4. Indivisible oversized row inside a multi-row batch (`[1 MiB, 64 B]`
        // and `[64 B, 1 MiB]` under cap 256 KiB): oversized row passes through
        // zero-copy (exact source buffer pointer) while the 64 B row is compacted
        // to release the 1 MiB parent buffer.
        for (label, big_first) in [("big_first", true), ("small_first", false)] {
            let mut bb = BinaryBuilder::with_capacity(2, ENTRY_LEN + 64);
            if big_first {
                bb.append_value(vec![0xAAu8; ENTRY_LEN]);
                bb.append_value(vec![0xBBu8; 64]);
            } else {
                bb.append_value(vec![0xBBu8; 64]);
                bb.append_value(vec![0xAAu8; ENTRY_LEN]);
            }
            let bin_arr: ArrayRef = Arc::new(bb.finish());
            let src_ptr = bin_arr.to_data().buffers()[1].as_ptr() as usize;
            let b = RecordBatch::try_from_iter([("bin", bin_arr)]).unwrap();
            let s = b.schema();
            let chunks: Vec<RecordBatch> = block_on(
                rechunk_stream_by_size_deep_copy(
                    stream::iter([Ok::<_, ArrowError>(b)]),
                    s,
                    0,
                    256 * 1024,
                )
                .try_collect(),
            )
            .unwrap();
            assert_eq!(chunks.len(), 2, "{label}: expected 2 single-row chunks");
            let (big_chunk, small_chunk) = if big_first {
                (&chunks[0], &chunks[1])
            } else {
                (&chunks[1], &chunks[0])
            };
            assert_eq!(
                big_chunk.column(0).to_data().buffers()[1].as_ptr() as usize,
                src_ptr,
                "{label}: indivisible oversized row must pass through zero-copy"
            );
            assert!(
                small_chunk.get_array_memory_size() <= 256 * 1024,
                "{label}: small companion row must be compacted, got {}",
                small_chunk.get_array_memory_size()
            );
        }
    }

    #[test]
    fn test_rechunk_deep_copy_compacts_shrinkable_sliced_dictionary_to_fit_cap() {
        use arrow_array::types::Int32Type;
        use arrow_array::{ArrayRef, BinaryArray, DictionaryArray};
        use arrow_buffer::{Buffer, OffsetBuffer};
        use futures::TryStreamExt;

        const CAP: usize = 256 * 1024;
        const LIVE_LEN: usize = 240 * 1024;
        const DEAD_LEN: usize = 24 * 1024;

        let mut raw = vec![0xCDu8; LIVE_LEN + DEAD_LEN];
        raw[..LIVE_LEN].fill(0xABu8);
        assert_eq!(raw.capacity(), LIVE_LEN + DEAD_LEN);
        let backing = Buffer::from_vec(raw);
        assert_eq!(backing.capacity(), LIVE_LEN + DEAD_LEN);
        let parent: ArrayRef = Arc::new(BinaryArray::new(
            OffsetBuffer::new(vec![0i32, LIVE_LEN as i32, (LIVE_LEN + DEAD_LEN) as i32].into()),
            backing,
            None,
        ));
        let sliced_vals = parent.slice(0, 1);
        assert!(
            sliced_vals.get_array_memory_size() > CAP
                && sliced_vals.get_array_memory_size() <= LIVE_LEN + DEAD_LEN + 256,
            "expected tightly sized ~264 KiB backing buffer, got {}",
            sliced_vals.get_array_memory_size()
        );
        let dict: ArrayRef = Arc::new(
            DictionaryArray::<Int32Type>::try_new(Int32Array::from(vec![0, 0]), sliced_vals)
                .unwrap(),
        );
        let batch = RecordBatch::try_from_iter([("d", dict)]).unwrap();
        assert!(batch.get_array_memory_size() > CAP);

        let schema = batch.schema();
        let chunks: Vec<RecordBatch> = block_on(
            rechunk_stream_by_size_deep_copy(
                stream::iter([Ok::<_, ArrowError>(batch)]),
                schema,
                0,
                CAP,
            )
            .try_collect(),
        )
        .unwrap();

        assert_eq!(
            chunks.len(),
            1,
            "compacting the 24 KiB dead tail should fit both rows in one <= 256 KiB chunk"
        );
        assert_eq!(chunks[0].num_rows(), 2);
        assert!(
            chunks[0].get_array_memory_size() <= CAP,
            "compacted dictionary chunk exceeded cap: {} > {CAP}",
            chunks[0].get_array_memory_size()
        );
        let out_dict = chunks[0].column(0).as_dictionary::<Int32Type>();
        let out_vals = out_dict.values().as_binary::<i32>();
        assert_eq!(out_vals.len(), 1);
        assert_eq!(out_vals.value(0), vec![0xABu8; LIVE_LEN].as_slice());

        // Multi-column variant: a dictionary column with small slack whose own
        // retained size fits under CAP (`160 KiB <= 256 KiB`) alongside a
        // 100 KiB binary column (`260 KiB > 256 KiB`) must still tighten its
        // slack so the combined chunk fits under CAP (`240 KiB <= 256 KiB`).
        const MULTI_LIVE: usize = 140 * 1024;
        const MULTI_DEAD: usize = 20 * 1024;
        const COMPANION_LEN: usize = 100 * 1024;
        let mut multi_raw = vec![0x33u8; MULTI_LIVE + MULTI_DEAD];
        multi_raw[..MULTI_LIVE].fill(0x22u8);
        assert_eq!(multi_raw.capacity(), MULTI_LIVE + MULTI_DEAD);
        let multi_backing = Buffer::from_vec(multi_raw);
        assert_eq!(multi_backing.capacity(), MULTI_LIVE + MULTI_DEAD);
        let multi_parent: ArrayRef = Arc::new(BinaryArray::new(
            OffsetBuffer::new(
                vec![0i32, MULTI_LIVE as i32, (MULTI_LIVE + MULTI_DEAD) as i32].into(),
            ),
            multi_backing,
            None,
        ));
        let multi_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![0]),
                multi_parent.slice(0, 1),
            )
            .unwrap(),
        );
        let companion: ArrayRef = Arc::new(BinaryArray::new(
            OffsetBuffer::new(vec![0i32, COMPANION_LEN as i32].into()),
            Buffer::from_vec(vec![0x44u8; COMPANION_LEN]),
            None,
        ));
        let multi_batch =
            RecordBatch::try_from_iter([("d", multi_dict), ("bin", companion)]).unwrap();
        assert!(multi_batch.get_array_memory_size() > CAP);
        let multi_schema = multi_batch.schema();
        let multi_chunks: Vec<RecordBatch> = block_on(
            rechunk_stream_by_size_deep_copy(
                stream::iter([Ok::<_, ArrowError>(multi_batch)]),
                multi_schema,
                0,
                CAP,
            )
            .try_collect(),
        )
        .unwrap();
        assert_eq!(multi_chunks.len(), 1);
        assert!(
            multi_chunks[0].get_array_memory_size() <= CAP,
            "multi-column slack dictionary chunk exceeded cap: {} > {CAP}",
            multi_chunks[0].get_array_memory_size()
        );
    }

    #[test]
    fn test_rechunk_deep_copy_shares_tight_dictionary_across_sibling_chunks() {
        use arrow_array::types::Int32Type;
        use arrow_array::{ArrayRef, BinaryArray, DictionaryArray, StructArray};
        use arrow_buffer::{Buffer, OffsetBuffer};
        use arrow_schema::Fields;
        use futures::TryStreamExt;

        const CAP: usize = 256 * 1024;
        const DICT_LEN: usize = 240 * 1024;
        const ROW_BIN_LEN: usize = 12 * 1024;
        const ROWS: usize = 16;

        let shared_backing = Buffer::from_vec(vec![0x7Au8; DICT_LEN]);
        let shared_vals: ArrayRef = Arc::new(BinaryArray::new(
            OffsetBuffer::new(vec![0i32, DICT_LEN as i32].into()),
            shared_backing,
            None,
        ));
        let shared_ptr = shared_vals.to_data().buffers()[1].as_ptr() as usize;
        let dict: ArrayRef = Arc::new(
            DictionaryArray::<Int32Type>::try_new(Int32Array::from(vec![0; ROWS]), shared_vals)
                .unwrap(),
        );
        let payloads: ArrayRef = Arc::new(BinaryArray::from_iter_values(
            (0..ROWS).map(|i| vec![i as u8; ROW_BIN_LEN]),
        ));
        let batch =
            RecordBatch::try_from_iter([("d", dict.clone()), ("bin", payloads.clone())]).unwrap();
        let schema = batch.schema();

        let chunks: Vec<RecordBatch> = block_on(
            rechunk_stream_by_size_deep_copy(
                stream::iter([Ok::<_, ArrowError>(batch)]),
                schema,
                0,
                CAP,
            )
            .try_collect(),
        )
        .unwrap();

        assert_eq!(chunks.len(), ROWS);
        for (idx, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.num_rows(), 1);
            assert!(
                chunk.get_array_memory_size() <= CAP,
                "chunk {idx} exceeded cap: {} > {CAP}",
                chunk.get_array_memory_size()
            );
            let out_dict = chunk.column(0).as_dictionary::<Int32Type>();
            assert_eq!(
                out_dict.values().to_data().buffers()[1].as_ptr() as usize,
                shared_ptr,
                "chunk {idx}: tightly packed shared dictionary values must stay zero-copy"
            );
            assert_eq!(
                chunk.column(1).as_binary::<i32>().value(0),
                vec![idx as u8; ROW_BIN_LEN].as_slice()
            );
        }

        // Nested Struct<tight_dict, slack_dict> + 12 KiB per-row binary: Pass 2
        // compacts the slack sibling leaf (2 KiB live + 3 KiB dead -> 2 KiB) so
        // each chunk fits <= 256 KiB while preserving zero-copy pointer identity
        // on the tightly packed 240 KiB dictionary leaf across all sibling chunks.
        const SLACK_LIVE: usize = 2 * 1024;
        const SLACK_DEAD: usize = 3 * 1024;
        let mut slack_raw = vec![0x66u8; SLACK_LIVE + SLACK_DEAD];
        slack_raw[..SLACK_LIVE].fill(0x55u8);
        assert_eq!(slack_raw.capacity(), SLACK_LIVE + SLACK_DEAD);
        let slack_parent: ArrayRef = Arc::new(BinaryArray::new(
            OffsetBuffer::new(
                vec![0i32, SLACK_LIVE as i32, (SLACK_LIVE + SLACK_DEAD) as i32].into(),
            ),
            Buffer::from_vec(slack_raw),
            None,
        ));
        let slack_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![0; ROWS]),
                slack_parent.slice(0, 1),
            )
            .unwrap(),
        );
        let nested_struct: ArrayRef = Arc::new(StructArray::new(
            Fields::from(vec![
                Field::new("tight", dict.data_type().clone(), false),
                Field::new("slack", slack_dict.data_type().clone(), false),
            ]),
            vec![dict, slack_dict],
            None,
        ));
        let nested_batch =
            RecordBatch::try_from_iter([("nested", nested_struct), ("bin", payloads)]).unwrap();
        let nested_schema = nested_batch.schema();
        let nested_chunks: Vec<RecordBatch> = block_on(
            rechunk_stream_by_size_deep_copy(
                stream::iter([Ok::<_, ArrowError>(nested_batch)]),
                nested_schema,
                0,
                CAP,
            )
            .try_collect(),
        )
        .unwrap();

        assert_eq!(nested_chunks.len(), ROWS);
        let mut compacted_slack_ptr = None;
        for (idx, chunk) in nested_chunks.iter().enumerate() {
            assert_eq!(chunk.num_rows(), 1);
            assert!(
                chunk.get_array_memory_size() <= CAP,
                "nested chunk {idx} exceeded cap: {} > {CAP}",
                chunk.get_array_memory_size()
            );
            let st = chunk.column(0).as_struct();
            let tight_out = st.column(0).as_dictionary::<Int32Type>();
            assert_eq!(
                tight_out.values().to_data().buffers()[1].as_ptr() as usize,
                shared_ptr,
                "nested chunk {idx}: tight dictionary leaf must keep zero-copy pointer"
            );
            let slack_out = st.column(1).as_dictionary::<Int32Type>();
            assert!(
                slack_out.values().get_array_memory_size() < SLACK_LIVE + SLACK_DEAD,
                "nested chunk {idx}: slack dictionary leaf must be compacted"
            );
            let slack_ptr = slack_out.values().to_data().buffers()[1].as_ptr() as usize;
            let expected_slack_ptr = *compacted_slack_ptr.get_or_insert(slack_ptr);
            assert_eq!(
                slack_ptr, expected_slack_ptr,
                "nested chunk {idx}: compacted slack dictionary leaf must be reused across sibling chunks"
            );
            assert_eq!(
                slack_out.values().as_binary::<i32>().value(0),
                vec![0x55u8; SLACK_LIVE].as_slice()
            );
            assert_eq!(
                chunk.column(1).as_binary::<i32>().value(0),
                vec![idx as u8; ROW_BIN_LEN].as_slice()
            );
        }

        // Shrinkable shared dictionary (`[240 KiB, 24 KiB].slice(0, 1)`) paired
        // with 12 KiB per-row binary payloads across sibling chunks: compact
        // once so every chunk fits <= 256 KiB and shares the single compacted
        // 240 KiB values buffer instead of duplicating 240 KiB per chunk.
        const DEAD_TAIL: usize = 24 * 1024;
        let mut shrink_raw = vec![0xCDu8; DICT_LEN + DEAD_TAIL];
        shrink_raw[..DICT_LEN].fill(0xABu8);
        assert_eq!(shrink_raw.capacity(), DICT_LEN + DEAD_TAIL);
        let shrink_parent: ArrayRef = Arc::new(BinaryArray::new(
            OffsetBuffer::new(vec![0i32, DICT_LEN as i32, (DICT_LEN + DEAD_TAIL) as i32].into()),
            Buffer::from_vec(shrink_raw),
            None,
        ));
        let shrink_orig_ptr = shrink_parent.to_data().buffers()[1].as_ptr() as usize;
        let shrink_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![0; ROWS]),
                shrink_parent.slice(0, 1),
            )
            .unwrap(),
        );
        let shrink_payloads: ArrayRef = Arc::new(BinaryArray::from_iter_values(
            (0..ROWS).map(|i| vec![(i as u8).wrapping_add(1); ROW_BIN_LEN]),
        ));
        let shrink_batch =
            RecordBatch::try_from_iter([("d", shrink_dict), ("bin", shrink_payloads)]).unwrap();
        let shrink_schema = shrink_batch.schema();
        let shrink_chunks: Vec<RecordBatch> = block_on(
            rechunk_stream_by_size_deep_copy(
                stream::iter([Ok::<_, ArrowError>(shrink_batch)]),
                shrink_schema,
                0,
                CAP,
            )
            .try_collect(),
        )
        .unwrap();

        assert_eq!(shrink_chunks.len(), ROWS);
        let mut compacted_ptr = None;
        for (idx, chunk) in shrink_chunks.iter().enumerate() {
            assert_eq!(chunk.num_rows(), 1);
            assert!(
                chunk.get_array_memory_size() <= CAP,
                "shrinkable chunk {idx} exceeded cap: {} > {CAP}",
                chunk.get_array_memory_size()
            );
            let out_dict = chunk.column(0).as_dictionary::<Int32Type>();
            let out_ptr = out_dict.values().to_data().buffers()[1].as_ptr() as usize;
            assert_ne!(
                out_ptr, shrink_orig_ptr,
                "shrinkable chunk {idx}: 264 KiB backing buffer must be compacted"
            );
            let expected_ptr = *compacted_ptr.get_or_insert(out_ptr);
            assert_eq!(
                out_ptr, expected_ptr,
                "shrinkable chunk {idx}: compacted 240 KiB dictionary must be shared across sibling chunks"
            );
            assert_eq!(
                out_dict.values().as_binary::<i32>().value(0),
                vec![0xABu8; DICT_LEN].as_slice()
            );
            assert_eq!(
                chunk.column(1).as_binary::<i32>().value(0),
                vec![(idx as u8).wrapping_add(1); ROW_BIN_LEN].as_slice()
            );
        }

        // 5. A single-entry primitive dictionary sliced from a 40 KiB
        // `Int32Array` (where Arrow shrinks `ScalarBuffer::len` to 4 B while
        // keeping `capacity == 40 KiB`) alongside a 230 KiB binary column must
        // detect the retained buffer capacity slack and compact within `CAP`.
        let big_int_parent: ArrayRef = Arc::new(Int32Array::from(vec![7i32; 10 * 1024]));
        let sliced_int_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![0, 0]),
                big_int_parent.slice(0, 1),
            )
            .unwrap(),
        );
        let big_bin_col: ArrayRef = Arc::new(BinaryArray::from_iter_values([
            vec![0x5Au8; 230 * 1024],
            vec![0x5Bu8; 230 * 1024],
        ]));
        let prim_batch =
            RecordBatch::try_from_iter([("d", sliced_int_dict), ("bin", big_bin_col)]).unwrap();
        let prim_schema = prim_batch.schema();
        let prim_chunks: Vec<RecordBatch> = block_on(
            rechunk_stream_by_size_deep_copy(
                stream::iter([Ok::<_, ArrowError>(prim_batch)]),
                prim_schema,
                0,
                CAP,
            )
            .try_collect(),
        )
        .unwrap();
        assert_eq!(prim_chunks.len(), 2);
        for (idx, chunk) in prim_chunks.iter().enumerate() {
            assert_eq!(chunk.num_rows(), 1);
            assert!(
                chunk.get_array_memory_size() <= CAP,
                "primitive sliced-dict chunk {idx} exceeded cap: {} > {CAP}",
                chunk.get_array_memory_size()
            );
        }
    }
}
