// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    ArrowDictionaryKeyType, BinaryType, ByteArrayType, ByteViewType, LargeBinaryType,
    LargeUtf8Type, Utf8Type,
};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, FixedSizeListArray, GenericByteArray, GenericByteViewArray,
    GenericListArray, ListArray, MapArray, OffsetSizeTrait, PrimitiveArray, RecordBatch,
    RecordBatchOptions, StructArray, UInt64Array, downcast_dictionary_array, make_array,
    new_empty_array,
};
use arrow_buffer::{
    ArrowNativeType, BooleanBuffer, BooleanBufferBuilder, Buffer, MutableBuffer, NullBuffer,
    OffsetBuffer, ScalarBuffer,
};
use arrow_data::{ArrayData, ArrayDataBuilder, transform::MutableArrayData};
use arrow_schema::{DataType, UnionMode};

use crate::list::ListArrayExt;

pub fn deep_copy_buffer(buffer: &Buffer) -> Buffer {
    Buffer::from(buffer.as_slice())
}

pub fn deep_copy_nulls(nulls: Option<&NullBuffer>) -> Option<NullBuffer> {
    let nulls = nulls?;
    let bit_buffer = deep_copy_buffer(nulls.inner().inner());
    // SAFETY: `null_count` is taken from the source `NullBuffer`, which already
    // upheld `NullBuffer::new_unchecked`'s invariant — the unset-bit count over
    // the logical bit slice `[bit_offset, bit_offset + bit_len)`. `NullBuffer::slice`
    // adjusts only `BooleanBuffer::bit_offset` / `bit_len` and never byte-advances
    // the inner `Buffer`, so `deep_copy_buffer` (which copies the source `Buffer`'s
    // `as_slice()` view from byte 0) reproduces the exact bit pattern at the same
    // bit offsets; the unset-bit count is therefore preserved. `BooleanBuffer::new`
    // panics (does not UB) if `bit_offset + bit_len > 8 * buffer.len()`, and the
    // copy has the same length, so that check still passes.
    Some(unsafe {
        NullBuffer::new_unchecked(
            BooleanBuffer::new(bit_buffer, nulls.offset(), nulls.len()),
            nulls.null_count(),
        )
    })
}

pub fn deep_copy_array_data(data: &ArrayData) -> ArrayData {
    copy_array_data::<false>(data)
}

// Raw array copies preserve the layout. Batch copies also trim offset-based
// slices, while still detaching dictionary values and other nested children.
fn copy_array_data<const TRIM_SLICES: bool>(data: &ArrayData) -> ArrayData {
    let data_type = data.data_type().clone();
    let len = data.len();
    let nulls = if TRIM_SLICES {
        copy_sliced_nulls(data.nulls())
    } else {
        deep_copy_nulls(data.nulls())
    };
    let offset = data.offset();
    let buffers = data
        .buffers()
        .iter()
        .map(deep_copy_buffer)
        .collect::<Vec<_>>();
    let child_data = data
        .child_data()
        .iter()
        .map(|child| {
            if TRIM_SLICES && child.data_type().primitive_width().is_none() {
                copy_batch_column(make_array(child.clone()).as_ref()).to_data()
            } else {
                copy_array_data::<TRIM_SLICES>(child)
            }
        })
        .collect::<Vec<_>>();
    // SAFETY: `build_unchecked` inherits `ArrayData::new_unchecked`'s contract —
    // `(data_type, len, offset, nulls, buffers, child_data)` must form a valid
    // Arrow array. This call reproduces `data` structurally: `data_type`, `len`,
    // and `offset` are forwarded unchanged; each buffer is replaced by a byte-
    // identical copy of its offset-applied `as_slice()` view (the output buffer
    // is `MutableBuffer`-allocated, at least as aligned as the source); `nulls`
    // preserves the same logical validity bits, either at the original offset
    // or rebased to zero. Children retain their type, length, order and values,
    // even when a child's byte or list offsets are rebased to zero.
    // Every value-level invariant the source upheld — UTF-8 validity,
    // monotonic offsets, in-bounds dictionary indices, run-end monotonicity,
    // struct child-length matching — therefore transfers to the copy. If the
    // source `ArrayData` was itself constructed via `new_unchecked` with an
    // invalid payload, this function faithfully reproduces that invalidity.
    unsafe {
        ArrayDataBuilder::new(data_type)
            .len(len)
            .nulls(nulls)
            .offset(offset)
            .buffers(buffers)
            .child_data(child_data)
            .build_unchecked()
    }
}

pub fn deep_copy_array(array: &dyn Array) -> Arc<dyn Array> {
    let data = array.to_data();
    let data = deep_copy_array_data(&data);
    make_array(data)
}

// A Map is a List<Struct<key, value>>. Visit the referenced child range in
// both passes, but defer allocating independent offsets until the copy.
fn list_slice(array: &dyn Array, copy_offsets: bool) -> Option<(Buffer, ArrayRef)> {
    fn slice<O: OffsetSizeTrait>(
        list: &GenericListArray<O>,
        copy_offsets: bool,
    ) -> (Buffer, ArrayRef) {
        let offsets = if copy_offsets {
            OffsetBuffer::<O>::from_lengths(list.offsets().lengths())
        } else {
            list.offsets().clone()
        };
        (offsets.into_inner().into_inner(), list.trimmed_values())
    }

    match array.data_type() {
        DataType::List(_) => Some(slice(array.as_list::<i32>(), copy_offsets)),
        DataType::LargeList(_) => Some(slice(array.as_list::<i64>(), copy_offsets)),
        DataType::Map(..) => Some(slice(
            &ListArray::from(array.as_map().clone()),
            copy_offsets,
        )),
        _ => None,
    }
}

// Arrow's slice size covers the view descriptors, but not their data buffers.
// gc() expands repeated references, so retain the physical layout when cheaper.
fn sliced_extra_bytes(array: &dyn Array) -> Option<usize> {
    fn compact_bytes<T: ByteViewType + ?Sized>(array: &GenericByteViewArray<T>) -> Option<usize> {
        let retained = array.data_buffers().iter().map(Buffer::len).sum::<usize>();
        if retained == 0 {
            return None;
        }
        let used = array.total_buffer_bytes_used();
        (used < retained).then_some(used)
    }

    match array.data_type() {
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::Boolean => Some(0),
        DataType::Utf8View => compact_bytes(array.as_string_view()),
        DataType::BinaryView => compact_bytes(array.as_binary_view()),
        _ => None,
    }
}

fn copy_batch_column(array: &dyn Array) -> ArrayRef {
    if sliced_extra_bytes(array).is_some() {
        return deep_copy_array_sliced(array);
    }
    if let Some((offsets, values)) = list_slice(array, true) {
        let values = copy_batch_column(values.as_ref());
        // SAFETY: Rebased offsets describe exactly the selected child range.
        // The original type retains the map's entry field and ordering flag.
        let data = unsafe {
            ArrayDataBuilder::new(array.data_type().clone())
                .len(array.len())
                .nulls(copy_sliced_nulls(array.nulls()))
                .add_buffer(offsets)
                .add_child_data(values.to_data())
                .build_unchecked()
        };
        return make_array(data);
    }
    make_array(copy_array_data::<true>(&array.to_data()))
}

fn copy_payload_bytes(array: &dyn Array) -> crate::Result<usize> {
    if let Some(extra) = sliced_extra_bytes(array) {
        return Ok(array
            .to_data()
            .get_slice_memory_size()?
            .saturating_add(extra));
    }
    let mut bytes = if array.null_count() > 0 {
        array.len().div_ceil(8)
    } else {
        0
    };
    if let Some((offsets, values)) = list_slice(array, false) {
        return Ok(bytes
            .saturating_add(offsets.len())
            .saturating_add(copy_payload_bytes(values.as_ref())?));
    }
    let data = array.to_data();
    for buffer in data.buffers() {
        bytes = bytes.saturating_add(buffer.len());
    }
    for child in data.child_data() {
        bytes = bytes.saturating_add(copy_payload_bytes(make_array(child.clone()).as_ref())?);
    }
    Ok(bytes)
}

/// Returns the buffer payload for [`deep_copy_batch`], excluding allocation
/// padding and array metadata. Use the copied batch to measure actual memory.
///
/// ```
/// # use arrow_array::record_batch;
/// # use lance_arrow::deepcopy::deep_copy_batch_payload_size;
/// # fn example() -> Result<(), arrow_schema::ArrowError> {
/// let batch = record_batch!(("id", Int32, [1, 2]))?;
/// assert_eq!(deep_copy_batch_payload_size(&batch)?, 8);
/// # Ok(())
/// # }
/// ```
pub fn deep_copy_batch_payload_size(batch: &RecordBatch) -> crate::Result<usize> {
    batch.columns().iter().try_fold(0usize, |bytes, column| {
        Ok(bytes.saturating_add(copy_payload_bytes(column.as_ref())?))
    })
}

/// Copy all buffers, including dictionary values, so the batch can outlive
/// a reader that reuses its allocations. For offset-based string, binary and
/// list and map arrays, copy only the selected range, including when nested.
/// Compact byte views only when doing so reduces the payload. Dictionary
/// keys and the order of dictionary values are preserved.
///
/// ```
/// # use arrow_array::record_batch;
/// # use lance_arrow::deepcopy::deep_copy_batch;
/// # fn example() -> Result<(), arrow_schema::ArrowError> {
/// let batch = record_batch!(("name", Utf8, ["unused", "value"]))?;
/// let slice = batch.slice(1, 1);
/// assert_eq!(deep_copy_batch(&slice)?, slice);
/// # Ok(())
/// # }
/// ```
pub fn deep_copy_batch(batch: &RecordBatch) -> crate::Result<RecordBatch> {
    let arrays = batch
        .columns()
        .iter()
        .map(|array| copy_batch_column(array.as_ref()))
        .collect::<Vec<_>>();
    RecordBatch::try_new_with_options(
        batch.schema(),
        arrays,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )
}

/// Deep copy array data, extracting only the sliced portion.
pub fn deep_copy_array_data_sliced(data: &ArrayData) -> ArrayData {
    let aligned;
    let source = if needs_child_alignment(data) {
        aligned = aligned_view(data, 0, data.len());
        &aligned
    } else {
        data
    };
    let mut copy = MutableArrayData::new(vec![source], needs_null_buffer(source), source.len());
    // The copy holds no more data than the valid source array, so offsets cannot overflow.
    copy.try_extend(0, 0, source.len())
        .expect("copying a slice of a valid array cannot overflow its offsets");
    copy.freeze()
}

// MutableArrayData copies every source mask, even when the slice has no nulls.
fn needs_null_buffer(data: &ArrayData) -> bool {
    match data.nulls() {
        // Arrow already enables destination bitmaps for this whole subtree.
        Some(nulls) if nulls.null_count() > 0 => false,
        Some(_) => true,
        None => data.child_data().iter().any(needs_null_buffer),
    }
}

// Arrow applies slice offsets when copying values, but forwards the
// start index unchanged to the children of structs and sparse unions.
fn needs_child_alignment(data: &ArrayData) -> bool {
    let children = data.child_data();
    let parent_window = data.offset() != 0
        && match data.data_type() {
            DataType::Struct(_) => children.iter().any(|child| child.len() != data.len()),
            // Arrow requires sparse children to cover offset + len. A typed
            // union slice that has already sliced its children has offset zero.
            DataType::Union(_, UnionMode::Sparse) => true,
            _ => false,
        };
    parent_window || children.iter().any(needs_child_alignment)
}

// Move those windows into child descriptors before the native copy. All
// buffers in this view still belong to the source.
fn aligned_view(data: &ArrayData, start: usize, len: usize) -> ArrayData {
    let child_width = match data.data_type() {
        DataType::Struct(_) | DataType::Union(_, UnionMode::Sparse) => Some(1),
        DataType::FixedSizeList(_, width) => Some(*width as usize),
        _ => None,
    };
    if child_width.is_none() && data.child_data().is_empty() {
        return data.slice(start, len);
    }

    let offset = data.offset() + start;
    let children = data
        .child_data()
        .iter()
        .map(|child| {
            match child_width {
                // ArrayData::slice already propagated this struct's window.
                Some(_)
                    if matches!(data.data_type(), DataType::Struct(_))
                        && child.len() == data.len() =>
                {
                    aligned_view(child, start, len)
                }
                Some(width) => {
                    let child_start = offset.checked_mul(width).expect("child offset overflow");
                    let child_len = len.checked_mul(width).expect("child length overflow");
                    aligned_view(child, child_start, child_len)
                }
                None => aligned_view(child, 0, child.len()),
            }
        })
        .collect();
    let mut builder = if child_width.is_some() {
        ArrayDataBuilder::new(data.data_type().clone())
            .len(len)
            .nulls(data.nulls().map(|nulls| nulls.slice(start, len)))
    } else {
        data.slice(start, len).into_builder()
    };
    if matches!(data.data_type(), DataType::Union(_, UnionMode::Sparse)) {
        builder = builder.add_buffer(data.buffers()[0].slice_with_length(offset, len));
    }
    builder
        .child_data(children)
        .build()
        .expect("aligned children cover the selected rows")
}

/// Deep copy an array, extracting only the sliced portion.
pub fn deep_copy_array_sliced(array: &dyn Array) -> Arc<dyn Array> {
    match array.data_type() {
        DataType::Utf8 => return deep_copy_bytes(array.as_bytes::<Utf8Type>()),
        DataType::LargeUtf8 => return deep_copy_bytes(array.as_bytes::<LargeUtf8Type>()),
        DataType::Binary => return deep_copy_bytes(array.as_bytes::<BinaryType>()),
        DataType::LargeBinary => return deep_copy_bytes(array.as_bytes::<LargeBinaryType>()),
        DataType::Utf8View => {
            let compacted = array.as_string_view().gc();
            return make_array(deep_copy_array_data_sliced(&compacted.to_data()));
        }
        DataType::BinaryView => {
            let compacted = array.as_binary_view().gc();
            return make_array(deep_copy_array_data_sliced(&compacted.to_data()));
        }
        _ => {}
    }
    let data = array.to_data();
    let data = deep_copy_array_data_sliced(&data);
    make_array(data)
}

/// Per-batch cache of compacted complete dictionary values reused across
/// sibling chunks emitted while splitting one oversized `RecordBatch`.
///
/// Bounded to at most one entry per dictionary leaf in the single pending
/// batch (`keep_indices.len() == array.values().len()`) and dropped as soon as
/// that batch finishes splitting.
#[derive(Default)]
pub(crate) struct CompactedDictCache {
    full: HashMap<usize, Arc<dyn Array>>,
}

/// Like [`deep_copy_array_sliced`], but also compacts `Dictionary` arrays
/// (including dictionaries nested inside `Struct`, `List`, `LargeList`, `Map`,
/// and `FixedSizeList`) so sliced batches drop unreferenced dictionary values
/// when doing so keeps the slice within `max_bytes`. Used by
/// `rechunk_stream_by_size_deep_copy` where hard per-batch memory caps must not
/// retain unreferenced dictionary entries, while preserving zero-copy sharing
/// for compact shared dictionary value buffers.
fn deep_copy_array_sliced_compact_dictionaries(
    array: &dyn Array,
    max_bytes: usize,
    compact_small_slack: bool,
    dict_cache: &mut CompactedDictCache,
) -> Arc<dyn Array> {
    if !data_type_needs_recursive_compaction(array.data_type()) {
        return deep_copy_array_sliced(array);
    }
    match array.data_type() {
        DataType::Dictionary(_, _) => {
            deep_copy_dictionary_sliced(array, max_bytes, compact_small_slack, dict_cache)
        }
        DataType::Struct(fields) => {
            let st = array.as_struct();
            let nulls = copy_sliced_nulls(st.nulls());
            if fields.is_empty() {
                return Arc::new(StructArray::new_empty_fields(st.len(), nulls));
            }
            let children = st
                .columns()
                .iter()
                .map(|col| {
                    let aligned = if col.len() == st.len() {
                        col.clone()
                    } else {
                        col.slice(st.offset(), st.len())
                    };
                    deep_copy_array_sliced_compact_dictionaries(
                        aligned.as_ref(),
                        max_bytes,
                        compact_small_slack,
                        dict_cache,
                    )
                })
                .collect();
            Arc::new(StructArray::new(fields.clone(), children, nulls))
        }
        DataType::List(field) => compact_list_sliced::<i32>(
            array.as_list::<i32>(),
            field,
            max_bytes,
            compact_small_slack,
            dict_cache,
        ),
        DataType::LargeList(field) => compact_list_sliced::<i64>(
            array.as_list::<i64>(),
            field,
            max_bytes,
            compact_small_slack,
            dict_cache,
        ),
        DataType::Map(field, ordered) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let first = offsets[0] as usize;
            let last = offsets[map.len()] as usize;
            let rebased = OffsetBuffer::<i32>::from_lengths(map.offsets().lengths());
            let entries = map.entries().slice(first, last - first);
            let compacted = deep_copy_array_sliced_compact_dictionaries(
                &entries,
                max_bytes,
                compact_small_slack,
                dict_cache,
            );
            Arc::new(MapArray::new(
                field.clone(),
                rebased,
                compacted.as_struct().clone(),
                copy_sliced_nulls(map.nulls()),
                *ordered,
            ))
        }
        DataType::FixedSizeList(field, size) => {
            let fsl = array.as_fixed_size_list();
            let width = (*size).max(0) as usize;
            let start = fsl.offset().saturating_mul(width);
            let len = fsl.len().saturating_mul(width);
            let trimmed = fsl.values().slice(start, len);
            let compacted = deep_copy_array_sliced_compact_dictionaries(
                trimmed.as_ref(),
                max_bytes,
                compact_small_slack,
                dict_cache,
            );
            Arc::new(FixedSizeListArray::new(
                field.clone(),
                *size,
                compacted,
                copy_sliced_nulls(fsl.nulls()),
            ))
        }
        _ => deep_copy_array_sliced(array),
    }
}

/// Pass 2 helper: given an array ALREADY copied by Pass 1, tightens only
/// dictionary leaves that still carry small reclaimable slack while reusing
/// every already-copied non-dictionary column/child, offset buffer, and null
/// bitmap via `Arc::clone` / `Buffer::clone` (avoiding transient re-copy of
/// large non-dictionary siblings inside a Struct).
fn tighten_dictionaries_in_copied_array(
    array: &ArrayRef,
    max_bytes: usize,
    dict_cache: &mut CompactedDictCache,
) -> ArrayRef {
    if !data_type_contains_dictionary(array.data_type()) {
        return Arc::clone(array);
    }
    match array.data_type() {
        DataType::Dictionary(_, _) => {
            deep_copy_dictionary_sliced(array.as_ref(), max_bytes, true, dict_cache)
        }
        DataType::Struct(fields) => {
            let st = array.as_struct();
            if fields.is_empty() {
                return Arc::clone(array);
            }
            let children = st
                .columns()
                .iter()
                .map(|col| tighten_dictionaries_in_copied_array(col, max_bytes, dict_cache))
                .collect();
            Arc::new(StructArray::new(
                fields.clone(),
                children,
                st.nulls().cloned(),
            ))
        }
        DataType::List(field) => {
            let list = array.as_list::<i32>();
            let compacted =
                tighten_dictionaries_in_copied_array(list.values(), max_bytes, dict_cache);
            Arc::new(GenericListArray::<i32>::new(
                field.clone(),
                list.offsets().clone(),
                compacted,
                list.nulls().cloned(),
            ))
        }
        DataType::LargeList(field) => {
            let list = array.as_list::<i64>();
            let compacted =
                tighten_dictionaries_in_copied_array(list.values(), max_bytes, dict_cache);
            Arc::new(GenericListArray::<i64>::new(
                field.clone(),
                list.offsets().clone(),
                compacted,
                list.nulls().cloned(),
            ))
        }
        DataType::Map(field, ordered) => {
            let map = array.as_map();
            let entries: ArrayRef = Arc::new(map.entries().clone());
            let compacted = tighten_dictionaries_in_copied_array(&entries, max_bytes, dict_cache);
            Arc::new(MapArray::new(
                field.clone(),
                map.offsets().clone(),
                compacted.as_struct().clone(),
                map.nulls().cloned(),
                *ordered,
            ))
        }
        DataType::FixedSizeList(field, size) => {
            let fsl = array.as_fixed_size_list();
            let compacted =
                tighten_dictionaries_in_copied_array(fsl.values(), max_bytes, dict_cache);
            Arc::new(FixedSizeListArray::new(
                field.clone(),
                *size,
                compacted,
                fsl.nulls().cloned(),
            ))
        }
        _ => Arc::clone(array),
    }
}

pub(crate) fn deep_copy_batch_sliced_compact_dictionaries(
    batch: &RecordBatch,
    max_bytes: usize,
    dict_cache: &mut CompactedDictCache,
) -> crate::Result<RecordBatch> {
    let mut arrays = batch
        .columns()
        .iter()
        .map(|array| {
            deep_copy_array_sliced_compact_dictionaries(
                array.as_ref(),
                max_bytes,
                false,
                dict_cache,
            )
        })
        .collect::<Vec<_>>();
    let total_bytes: usize = arrays.iter().map(|a| a.get_array_memory_size()).sum();
    if total_bytes > max_bytes {
        // Only tighten dictionary leaves whose small slack pushed the combined
        // chunk over `max_bytes`, reusing all already-copied non-dictionary
        // children from Pass 1 via `Arc::clone`.
        for dst in &mut arrays {
            if data_type_contains_dictionary(dst.data_type()) {
                let tightened = tighten_dictionaries_in_copied_array(dst, max_bytes, dict_cache);
                if tightened.get_array_memory_size() < dst.get_array_memory_size() {
                    *dst = tightened;
                }
            }
        }
    }
    RecordBatch::try_new(batch.schema(), arrays)
}

fn data_type_contains_dictionary(dt: &DataType) -> bool {
    match dt {
        DataType::Dictionary(_, _) => true,
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => data_type_contains_dictionary(f.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| data_type_contains_dictionary(f.data_type())),
        _ => false,
    }
}

fn data_type_needs_recursive_compaction(dt: &DataType) -> bool {
    match dt {
        DataType::Dictionary(_, _) | DataType::Utf8View | DataType::BinaryView => true,
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => data_type_needs_recursive_compaction(f.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| data_type_needs_recursive_compaction(f.data_type())),
        _ => false,
    }
}

fn compact_list_sliced<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    field: &Arc<arrow_schema::Field>,
    max_bytes: usize,
    compact_small_slack: bool,
    dict_cache: &mut CompactedDictCache,
) -> Arc<dyn Array> {
    let offsets = list.value_offsets();
    let first = offsets[0].as_usize();
    let last = offsets[list.len()].as_usize();
    let rebased = OffsetBuffer::<O>::from_lengths(list.offsets().lengths());
    let trimmed = list.values().slice(first, last - first);
    let compacted = deep_copy_array_sliced_compact_dictionaries(
        trimmed.as_ref(),
        max_bytes,
        compact_small_slack,
        dict_cache,
    );
    Arc::new(GenericListArray::<O>::new(
        field.clone(),
        rebased,
        compacted,
        copy_sliced_nulls(list.nulls()),
    ))
}

/// Returns `true` when `array` retains backing capacity beyond its sliced
/// logical range (for example, from `.slice(...)` on a larger parent buffer or
/// dead `ByteView` data buffers) so that deep-copying would strictly shrink its
/// retained allocation. Pure inspection with zero allocation.
fn array_has_reclaimable_slice_slack(array: &dyn Array) -> bool {
    fn aligned_cap(bytes: usize) -> usize {
        bytes.next_multiple_of(64)
    }
    fn nulls_have_slack(nulls: Option<&NullBuffer>) -> bool {
        nulls.is_some_and(|n| {
            n.offset() > 0 || aligned_cap(n.len().div_ceil(8)) < n.inner().inner().capacity()
        })
    }
    fn bytes_have_slack<T: ByteArrayType>(arr: &GenericByteArray<T>) -> bool {
        let offsets = arr.value_offsets();
        let used = offsets[arr.len()].as_usize() - offsets[0].as_usize();
        let values_buf = arr.values();
        let used_offsets = (arr.len() + 1) * std::mem::size_of::<T::Offset>();
        let offsets_buf = arr.offsets().inner().inner();
        used < values_buf.len()
            || aligned_cap(used) < values_buf.capacity()
            || used_offsets < offsets_buf.len()
            || aligned_cap(used_offsets) < offsets_buf.capacity()
            || nulls_have_slack(arr.nulls())
    }
    fn byte_view_has_slack<T: ByteViewType + ?Sized>(arr: &GenericByteViewArray<T>) -> bool {
        let retained_data: usize = arr.data_buffers().iter().map(Buffer::capacity).sum();
        if retained_data > 0 && arr.total_buffer_bytes_used() < retained_data {
            return true;
        }
        let used_views = arr.len().saturating_mul(16);
        let views_buf = arr.views().inner();
        used_views < views_buf.len()
            || aligned_cap(used_views) < views_buf.capacity()
            || nulls_have_slack(arr.nulls())
    }
    fn list_has_slack<O: OffsetSizeTrait>(list: &GenericListArray<O>) -> bool {
        let offsets = list.value_offsets();
        let first = offsets[0].as_usize();
        let last = offsets[list.len()].as_usize();
        let used_offsets = (list.len() + 1) * std::mem::size_of::<O>();
        let offsets_buf = list.offsets().inner().inner();
        if used_offsets < offsets_buf.len()
            || aligned_cap(used_offsets) < offsets_buf.capacity()
            || first > 0
            || last < list.values().len()
            || nulls_have_slack(list.nulls())
        {
            return true;
        }
        array_has_reclaimable_slice_slack(list.values().as_ref())
    }

    match array.data_type() {
        DataType::Utf8 => bytes_have_slack(array.as_bytes::<Utf8Type>()),
        DataType::LargeUtf8 => bytes_have_slack(array.as_bytes::<LargeUtf8Type>()),
        DataType::Binary => bytes_have_slack(array.as_bytes::<BinaryType>()),
        DataType::LargeBinary => bytes_have_slack(array.as_bytes::<LargeBinaryType>()),
        DataType::Utf8View => byte_view_has_slack(array.as_string_view()),
        DataType::BinaryView => byte_view_has_slack(array.as_binary_view()),
        DataType::List(_) => list_has_slack(array.as_list::<i32>()),
        DataType::LargeList(_) => list_has_slack(array.as_list::<i64>()),
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let first = offsets[0] as usize;
            let last = offsets[map.len()] as usize;
            let used_offsets = (map.len() + 1) * std::mem::size_of::<i32>();
            let offsets_buf = map.offsets().inner().inner();
            if used_offsets < offsets_buf.len()
                || aligned_cap(used_offsets) < offsets_buf.capacity()
                || first > 0
                || last < map.entries().len()
                || nulls_have_slack(map.nulls())
            {
                return true;
            }
            array_has_reclaimable_slice_slack(map.entries())
        }
        DataType::FixedSizeList(_, size) => {
            let fsl = array.as_fixed_size_list();
            let width = (*size).max(0) as usize;
            let start = fsl.offset().saturating_mul(width);
            let len = fsl.len().saturating_mul(width);
            if start > 0 || start + len < fsl.values().len() || nulls_have_slack(fsl.nulls()) {
                return true;
            }
            array_has_reclaimable_slice_slack(fsl.values().as_ref())
        }
        DataType::Struct(_) => {
            let st = array.as_struct();
            if nulls_have_slack(st.nulls()) {
                return true;
            }
            st.columns()
                .iter()
                .any(|col| col.len() != st.len() || array_has_reclaimable_slice_slack(col.as_ref()))
        }
        DataType::Dictionary(_, _) => true,
        DataType::FixedSizeBinary(w) => {
            let used = array.len().saturating_mul((*w).max(0) as usize);
            let values_buf = array.as_fixed_size_binary().values();
            array.offset() > 0
                || used < values_buf.len()
                || aligned_cap(used) < values_buf.capacity()
                || nulls_have_slack(array.nulls())
        }
        DataType::Boolean => {
            let used = array.len().div_ceil(8);
            let values_buf = array.as_boolean().values().inner();
            array.offset() > 0
                || used < values_buf.len()
                || aligned_cap(used) < values_buf.capacity()
                || nulls_have_slack(array.nulls())
        }
        dt => {
            if array.offset() > 0 || nulls_have_slack(array.nulls()) {
                return true;
            }
            if let Some(bw) = dt.primitive_width() {
                let used_vals = aligned_cap(array.len().saturating_mul(bw));
                let used_nulls = if array.nulls().is_some() {
                    aligned_cap(array.len().div_ceil(8))
                } else {
                    0
                };
                array.get_buffer_memory_size() > used_vals.saturating_add(used_nulls)
            } else {
                false
            }
        }
    }
}

fn referenced_dict_values_bytes(values: &dyn Array, keep_indices: &[u64]) -> usize {
    keep_indices.iter().fold(0usize, |acc, &idx| {
        acc.saturating_add(crate::stream::element_materialized_bytes(
            values,
            idx as usize,
        ))
    })
}

fn copy_sliced_nulls(nulls: Option<&NullBuffer>) -> Option<NullBuffer> {
    nulls.filter(|nulls| nulls.null_count() > 0).map(|nulls| {
        let mut buffer = BooleanBufferBuilder::new_from_buffer(
            MutableBuffer::from_len_zeroed(nulls.len().div_ceil(8)),
            0,
        );
        buffer.append_buffer(nulls.inner());
        // SAFETY: append_buffer preserves the validity bits, length, and null count.
        unsafe { NullBuffer::new_unchecked(buffer.finish(), nulls.null_count()) }
    })
}

fn deep_copy_dictionary_sliced(
    array: &dyn Array,
    max_bytes: usize,
    compact_small_slack: bool,
    dict_cache: &mut CompactedDictCache,
) -> Arc<dyn Array> {
    downcast_dictionary_array!(
        array => compact_dictionary_sliced(array, max_bytes, compact_small_slack, dict_cache),
        _ => unreachable!("checked Dictionary data type"),
    )
}

fn compact_dictionary_sliced<K: ArrowDictionaryKeyType>(
    array: &DictionaryArray<K>,
    max_bytes: usize,
    compact_small_slack: bool,
    dict_cache: &mut CompactedDictCache,
) -> Arc<dyn Array> {
    let keys = array.keys();
    let mut remap: HashMap<usize, K::Native> = HashMap::new();
    let mut keep_indices: Vec<u64> = Vec::new();
    let mut new_keys: Vec<K::Native> = Vec::with_capacity(keys.len());

    for idx in 0..keys.len() {
        if keys.is_valid(idx) {
            let old_key = keys.value(idx).as_usize();
            let mapped = *remap.entry(old_key).or_insert_with(|| {
                let next = keep_indices.len();
                keep_indices.push(old_key as u64);
                K::Native::from_usize(next).expect("compacted dictionary key fits in key type")
            });
            new_keys.push(mapped);
        } else {
            new_keys.push(K::Native::default());
        }
    }

    let nulls = copy_sliced_nulls(keys.nulls());
    let values_ptr = Arc::as_ptr(array.values()) as *const () as usize;
    let retained_bytes = array.values().get_array_memory_size();
    let referenced_bytes = referenced_dict_values_bytes(array.values().as_ref(), &keep_indices);
    let reclaimable_bytes = retained_bytes.saturating_sub(referenced_bytes);
    // Copying an oversized dictionary value set that still exceeds `max_bytes`
    // cannot bring the slice within budget; only pay that transient copy when
    // it reclaims > 75% of the retained values memory (`4 * referenced < retained`).
    let unshrinkable_oversized =
        referenced_bytes > max_bytes && referenced_bytes.saturating_mul(4) >= retained_bytes;

    if keep_indices.len() == array.values().len() {
        let copied_keys =
            PrimitiveArray::<K>::new(ScalarBuffer::from(keys.values().to_vec()), nulls);
        // Reuse any already-compacted complete dictionary values across sibling
        // chunks of the same pending batch so shrinkable shared dictionaries
        // are compacted once instead of duplicated per chunk.
        if let Some(cached) = dict_cache.full.get(&values_ptr) {
            return Arc::new(
                DictionaryArray::<K>::try_new(copied_keys, Arc::clone(cached))
                    .expect("copied dictionary keys match cached values"),
            );
        }
        // Every dictionary value is still referenced by this slice. Share the
        // values buffer zero-copy (without any transient copy) when either:
        // (a) the referenced values already exceed `max_bytes` without
        //     reclaiming > 75% of retained backing bytes (e.g. a
        //     `[256 MiB, 64 B].slice(0, 1)` parent),
        // (b) `retained_bytes <= max_bytes` and `array.values()` has no
        //     reclaimable slice slack (so even Pass 2 never transiently
        //     duplicates a tight dictionary leaf inside a Struct), or
        // (c) `compact_small_slack` is false, `retained_bytes <= max_bytes`,
        //     and slack is negligible.
        let has_slack = array_has_reclaimable_slice_slack(array.values().as_ref());
        let no_material_slack = !has_slack
            || reclaimable_bytes <= referenced_bytes.saturating_div(8).saturating_add(4096);
        let share_values = unshrinkable_oversized
            || (retained_bytes <= max_bytes
                && (!has_slack || (!compact_small_slack && no_material_slack)));
        let copied_values = if share_values {
            Arc::clone(array.values())
        } else {
            let candidate = deep_copy_array_sliced_compact_dictionaries(
                array.values().as_ref(),
                max_bytes,
                compact_small_slack,
                dict_cache,
            );
            let resolved = if compact_small_slack
                && retained_bytes <= max_bytes
                && candidate.get_array_memory_size() >= retained_bytes
            {
                Arc::clone(array.values())
            } else {
                candidate
            };
            dict_cache.full.insert(values_ptr, Arc::clone(&resolved));
            resolved
        };
        return Arc::new(
            DictionaryArray::<K>::try_new(copied_keys, copied_values)
                .expect("copied dictionary keys match copied values"),
        );
    }

    // Even when only a subset of dictionary entries is referenced, if those
    // referenced entries still exceed `max_bytes` and copying them would not
    // reclaim > 75% of retained backing bytes, keep original keys and share
    // `array.values()` zero-copy to avoid OOM duplication.
    if unshrinkable_oversized {
        let copied_keys =
            PrimitiveArray::<K>::new(ScalarBuffer::from(keys.values().to_vec()), nulls);
        return Arc::new(
            DictionaryArray::<K>::try_new(copied_keys, Arc::clone(array.values()))
                .expect("copied dictionary keys match shared values"),
        );
    }

    let new_keys = PrimitiveArray::<K>::new(ScalarBuffer::from(new_keys), nulls);
    let compacted_values = if keep_indices.is_empty() {
        new_empty_array(array.values().data_type())
    } else {
        let taken = arrow_select::take::take(
            array.values().as_ref(),
            &UInt64Array::from(keep_indices),
            None,
        )
        .expect("valid dictionary keys are in bounds");
        deep_copy_array_sliced(taken.as_ref())
    };
    Arc::new(
        DictionaryArray::<K>::try_new(new_keys, compacted_values)
            .expect("compacted dictionary keys match compacted values"),
    )
}

fn deep_copy_bytes<T: ByteArrayType>(array: &GenericByteArray<T>) -> Arc<dyn Array> {
    let offsets = array.value_offsets();
    let first = offsets[0];
    let last = offsets[array.len()];
    let copied_offsets = if first.as_usize() == 0 {
        Buffer::from_slice_ref(offsets)
    } else {
        let mut buffer = MutableBuffer::new(std::mem::size_of_val(offsets));
        buffer.extend(offsets.iter().map(|offset| *offset - first));
        buffer.into()
    };
    let values = Buffer::from(&array.value_data()[first.as_usize()..last.as_usize()]);
    let nulls = copy_sliced_nulls(array.nulls());
    let copied_offsets = ScalarBuffer::new(copied_offsets, 0, offsets.len());
    // SAFETY: Subtracting the first offset preserves nonnegative, monotonic offsets.
    // The copied byte range retains the source's value boundaries and UTF-8 validity.
    // Offsets and validity retain their original lengths.
    unsafe {
        Arc::new(GenericByteArray::<T>::new_unchecked(
            OffsetBuffer::new_unchecked(copied_offsets),
            values,
            nulls,
        ))
    }
}

/// Deep copy a RecordBatch, extracting only the sliced portion.
pub fn deep_copy_batch_sliced(batch: &RecordBatch) -> crate::Result<RecordBatch> {
    let arrays = batch
        .columns()
        .iter()
        .map(|array| deep_copy_array_sliced(array))
        .collect::<Vec<_>>();
    RecordBatch::try_new(batch.schema(), arrays)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Array, BooleanArray, Int32Array, RecordBatch, StringArray, UnionArray};
    use arrow_data::ArrayDataBuilder;
    use arrow_schema::{DataType, Field, Schema, UnionFields};

    #[test]
    fn raw_sliced_fixed_size_list_data_keeps_its_child_offset() {
        // `ArrayData::slice` records the offset on the parent and leaves the
        // child whole -- a shape `FixedSizeListArray::slice` never produces,
        // but a legal one this public helper can be handed directly. Arrow's
        // extender adds that offset itself before scaling by the list size,
        // so it has to be given the index relative to the slice.
        let child = Int32Array::from(vec![10, 11, 20, 21]).to_data();
        let field = Arc::new(Field::new_list_field(DataType::Int32, false));
        let data = ArrayDataBuilder::new(DataType::FixedSizeList(field, 2))
            .len(2)
            .add_child_data(child)
            .build()
            .unwrap();
        let sliced = data.slice(1, 1);

        let copied = super::deep_copy_array_data_sliced(&sliced);
        let copied_child = Int32Array::from(copied.child_data()[0].clone());
        assert_eq!(copied_child.values().as_ref(), &[20, 21]);
    }

    #[test]
    fn raw_parent_offset_struct_of_fixed_size_list_reaches_the_right_values() {
        // The struct's offset selects the third list in its unsliced child.
        let values = Int32Array::from(vec![10, 11, 20, 21, 30, 31]).to_data();
        let item = Arc::new(Field::new_list_field(DataType::Int32, false));
        let list = ArrayDataBuilder::new(DataType::FixedSizeList(item, 2))
            .len(3)
            .add_child_data(values)
            .build()
            .unwrap();
        let field = Arc::new(Field::new("l", list.data_type().clone(), false));
        let data = ArrayDataBuilder::new(DataType::Struct(vec![field].into()))
            .len(1)
            .offset(2)
            .add_child_data(list)
            .build()
            .unwrap();

        let copied = super::deep_copy_array_data_sliced(&data);
        let copied_values = Int32Array::from(copied.child_data()[0].child_data()[0].clone());
        assert_eq!(copied_values.values().as_ref(), &[30, 31]);
    }

    #[rstest::rstest]
    #[case::whole_child(false)]
    #[case::sliced_child(true)]
    fn raw_struct_offset_keeps_the_selected_child_row(#[case] slice_child: bool) {
        let field = Arc::new(Field::new("a", DataType::Int32, true));
        let child = Int32Array::from(vec![None, Some(20)]).to_data();
        let child = if slice_child {
            child.slice(1, 1)
        } else {
            child
        };
        let data = ArrayDataBuilder::new(DataType::Struct(vec![field].into()))
            .len(1)
            .offset(1)
            .add_child_data(child)
            .build()
            .unwrap();

        let copied = super::deep_copy_array_data_sliced(&data);
        let copied_child = Int32Array::from(copied.child_data()[0].clone());
        assert_eq!(copied_child, Int32Array::from(vec![20]));
    }

    #[rstest::rstest]
    #[case::window_on_parent(false)]
    #[case::window_on_children(true)]
    fn nullable_struct_slice_preserves_child_values_and_validity(#[case] slice_children: bool) {
        let item = Arc::new(Field::new_list_field(DataType::Int32, false));
        let lists = ArrayDataBuilder::new(DataType::FixedSizeList(item, 2))
            .len(4)
            .nulls(Some(arrow_buffer::NullBuffer::from(vec![
                false, true, true, true,
            ])))
            .add_child_data(
                Int32Array::from(vec![
                    None,
                    None,
                    Some(20),
                    Some(21),
                    Some(30),
                    Some(31),
                    Some(40),
                    Some(41),
                ])
                .to_data(),
            )
            .build()
            .unwrap()
            .slice(1, 3);
        let flags = BooleanArray::from(vec![Some(true), None, Some(false)]).to_data();
        let variants = UnionFields::try_new(
            [0, 1],
            [
                Field::new("a", DataType::Int32, false),
                Field::new("b", DataType::Int32, false),
            ],
        )
        .unwrap();
        let union = UnionArray::try_new(
            variants,
            vec![0, 1, 0].into(),
            None,
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(Int32Array::from(vec![4, 5, 6])),
            ],
        )
        .unwrap();
        let fields = vec![
            Field::new("list", lists.data_type().clone(), false),
            Field::new("flag", DataType::Boolean, true),
            Field::new("union", union.data_type().clone(), true),
        ];
        let data = ArrayDataBuilder::new(DataType::Struct(fields.into()))
            .len(3)
            .nulls(Some(arrow_buffer::NullBuffer::from(vec![
                true, false, true,
            ])))
            .add_child_data(lists)
            .add_child_data(flags)
            .add_child_data(union.to_data())
            .build()
            .unwrap();
        let sliced = if slice_children {
            data.slice(1, 2)
        } else {
            let nulls = data.nulls().unwrap().slice(1, 2);
            data.into_builder()
                .len(2)
                .offset(1)
                .nulls(Some(nulls))
                .build()
                .unwrap()
        };

        let copied = super::deep_copy_array_data_sliced(&sliced);
        assert_eq!(copied.offset(), 0);
        assert_eq!(
            copied.nulls().unwrap().iter().collect::<Vec<_>>(),
            [false, true]
        );
        let values = Int32Array::from(copied.child_data()[0].child_data()[0].clone());
        assert_eq!(values.values().as_ref(), &[30, 31, 40, 41]);
        let flags = BooleanArray::from(copied.child_data()[1].clone());
        assert_eq!(flags.iter().collect::<Vec<_>>(), [None, Some(false)]);
        let union = UnionArray::from(copied.child_data()[2].clone());
        assert_eq!(union.type_ids().as_ref(), &[1, 0]);
        assert_eq!(Int32Array::from(union.value(0).to_data()).value(0), 5);
        assert_eq!(Int32Array::from(union.value(1).to_data()).value(0), 3);
    }

    #[test]
    fn sliced_fixed_size_list_copies_its_struct_values() {
        let fields = vec![Field::new("value", DataType::Int32, false)];
        let values = ArrayDataBuilder::new(DataType::Struct(fields.into()))
            .len(5)
            .add_child_data(Int32Array::from(vec![10, 20, 30, 40, 50]).to_data())
            .build()
            .unwrap()
            .slice(1, 4);
        let item = Arc::new(Field::new_list_field(values.data_type().clone(), false));
        let lists = ArrayDataBuilder::new(DataType::FixedSizeList(item, 2))
            .len(2)
            .add_child_data(values)
            .build()
            .unwrap();

        let copied = super::deep_copy_array_data_sliced(&lists.slice(1, 1));
        let values = Int32Array::from(copied.child_data()[0].child_data()[0].clone());
        assert_eq!(values.values().as_ref(), &[40, 50]);
    }

    #[test]
    fn sliced_boolean_deep_copy_reads_from_the_slice() {
        // A boolean slice keeps its `ArrayData::offset()` -- the buffer cannot
        // advance by a fraction of a byte -- so a copy that adds the offset on
        // top of what `MutableArrayData` already applies reads past the end of
        // the values buffer and panics.
        let array = BooleanArray::from(vec![true, false, true, false, true, false, true, false]);
        for (offset, len) in [(0usize, 8usize), (1, 7), (3, 5), (7, 1)] {
            let sliced = array.slice(offset, len);
            let copied = super::deep_copy_array_sliced(&sliced);
            let copied = copied.as_any().downcast_ref::<BooleanArray>().unwrap();
            let expected: Vec<bool> = (0..len).map(|i| sliced.value(i)).collect();
            let actual: Vec<bool> = (0..len).map(|i| copied.value(i)).collect();
            assert_eq!(actual, expected, "offset={offset} len={len}");
        }
    }

    #[test]
    fn sliced_boolean_deep_copy_keeps_its_nulls() {
        let array = BooleanArray::from(vec![
            Some(true),
            None,
            Some(false),
            Some(true),
            None,
            Some(false),
        ]);
        let sliced = array.slice(1, 4);
        let copied = super::deep_copy_array_sliced(&sliced);
        let copied = copied.as_any().downcast_ref::<BooleanArray>().unwrap();
        let expected: Vec<Option<bool>> = (0..sliced.len())
            .map(|i| (!sliced.is_null(i)).then(|| sliced.value(i)))
            .collect();
        let actual: Vec<Option<bool>> = (0..copied.len())
            .map(|i| (!copied.is_null(i)).then(|| copied.value(i)))
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_deep_copy_sliced_array_with_nulls() {
        let array = Arc::new(Int32Array::from(vec![
            Some(1),
            None,
            Some(3),
            None,
            Some(5),
        ]));
        let sliced_array = array.slice(1, 3);
        let copied_array = super::deep_copy_array(&sliced_array);
        assert_eq!(sliced_array.len(), copied_array.len());
        assert_eq!(sliced_array.nulls(), copied_array.nulls());
    }

    #[test]
    fn test_deep_copy_array_data_sliced() {
        let array = Int32Array::from((0..1000).collect::<Vec<i32>>());
        let sliced = array.slice(100, 10);

        let sliced_data = sliced.to_data();
        let copied_data = super::deep_copy_array_data_sliced(&sliced_data);

        assert_eq!(copied_data.len(), 10);
        assert_eq!(copied_data.offset(), 0);

        // Verify data correctness
        let copied_array = Int32Array::from(copied_data);
        for i in 0..10 {
            assert_eq!(copied_array.value(i), 100 + i as i32);
        }
    }

    #[test]
    fn test_deep_copy_string_slice_without_values() {
        let array = StringArray::from(vec![Some("unused"), None, Some(""), Some("value")]);
        let prefix = array.slice(0, 2);
        assert_eq!(super::deep_copy_array_sliced(&prefix).as_ref(), &prefix);
        let slice = array.slice(1, 2);
        let copied = super::deep_copy_array_sliced(&slice);
        assert_eq!(copied.as_ref(), &slice);
        let copied = copied.as_any().downcast_ref::<StringArray>().unwrap();
        assert!(copied.value_data().is_empty());
        assert_eq!(copied.value_offsets(), &[0, 0, 0]);

        let empty = array.slice(3, 0);
        let copied = super::deep_copy_array_sliced(&empty);
        assert_eq!(copied.as_ref(), &empty);
        let copied = copied.as_any().downcast_ref::<StringArray>().unwrap();
        assert!(copied.value_data().is_empty());
        assert_eq!(copied.value_offsets(), &[0]);
    }

    #[test]
    fn test_deep_copy_array_sliced() {
        let array = Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5]));
        let sliced = array.slice(1, 3);

        let copied = super::deep_copy_array_sliced(&sliced);

        assert_eq!(copied.len(), 3);
        let copied_int = copied.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(copied_int.value(0), 2);
        assert_eq!(copied_int.value(1), 3);
        assert_eq!(copied_int.value(2), 4);
    }

    #[test]
    fn batch_copy_trims_nested_lists_and_owns_zero_based_offsets() {
        use arrow_array::cast::AsArray;
        use arrow_array::{ArrayRef, LargeListArray, ListArray};
        use arrow_buffer::OffsetBuffer;

        let flags = Arc::new(BooleanArray::from(vec![
            Some(false),
            Some(true),
            None,
            Some(false),
        ]));
        let inner = LargeListArray::new(
            Arc::new(Field::new_list_field(DataType::Boolean, true)),
            OffsetBuffer::new(vec![0, 1, 3, 4].into()),
            flags,
            None,
        )
        .slice(1, 2);
        let outer = ListArray::new(
            Arc::new(Field::new_list_field(inner.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 1, 2].into()),
            Arc::new(inner),
            None,
        )
        .slice(0, 1);
        let batch = RecordBatch::try_from_iter([("flags", Arc::new(outer) as ArrayRef)]).unwrap();
        let copy = super::deep_copy_batch(&batch).unwrap();
        assert_eq!(copy, batch);
        let lists = copy["flags"].as_list::<i32>();
        assert_ne!(
            lists.value_offsets().as_ptr(),
            batch["flags"].as_list::<i32>().value_offsets().as_ptr()
        );
        let inner = lists.values().as_list::<i64>();
        assert_eq!(inner.value_offsets(), &[0, 2]);
        assert_eq!(inner.values().len(), 2);
        // Two offsets per list, one byte of flags, and one byte of validity.
        assert_eq!(
            super::deep_copy_batch_payload_size(&batch).unwrap(),
            8 + 16 + 2
        );
    }

    proptest::proptest! {
        #[test]
        fn batch_copy_owns_sliced_map_buffers(
            prefix in 0usize..256,
            rows in proptest::collection::vec(proptest::option::of(0..5usize), 0..16),
        ) {
            use arrow_array::builder::{Int32Builder, MapBuilder, StringViewBuilder};
            use arrow_array::cast::AsArray;
            use arrow_buffer::Buffer;
            use arrow_data::ArrayData;
            use crate::memory::MemoryAccumulator;

            fn payload(data: &ArrayData) -> usize {
                data.buffers().iter().map(Buffer::len).sum::<usize>()
                    + data.nulls().map_or(0, |n| n.buffer().len())
                    + data.child_data().iter().map(payload).sum::<usize>()
            }

            let mut builder = MapBuilder::new(None, Int32Builder::new(),
                StringViewBuilder::new().with_deduplicate_strings());
            builder.keys().append_value(0);
            builder.values().append_value("x".repeat(prefix));
            builder.append(true).unwrap();
            // Repeated non-inline views can cost more to materialize than to copy.
            let value = "a repeated long value";
            for row in &rows {
                for key in 0..row.unwrap_or_default() {
                    builder.keys().append_value(key as i32);
                    builder.values().append_option((key != 1).then_some(value));
                }
                builder.append(row.is_some()).unwrap();
            }
            let map = builder.finish().slice(1, rows.len());
            let batch = RecordBatch::try_from_iter([("map", Arc::new(map) as _)]).unwrap();
            let copy = super::deep_copy_batch(&batch).unwrap();
            assert_eq!(batch, copy);
            let out = copy["map"].as_map();
            out.to_data().validate_full().unwrap();
            assert_eq!(out.entries().len(), rows.iter().flatten().sum::<usize>());
            let views = out.values().as_string_view();
            let bytes = views.data_buffers().iter().map(Buffer::len).sum::<usize>();
            let original = batch["map"].as_map().values().as_string_view();
            let retained = original.data_buffers().iter().map(Buffer::len).sum::<usize>();
            assert_eq!(bytes, retained.min(views.total_buffer_bytes_used()));
            assert_eq!(super::deep_copy_batch_payload_size(&batch).unwrap(), payload(&out.to_data()));

            let mut memory = MemoryAccumulator::default();
            memory.record_batch(&batch);
            let before = memory.total();
            memory.record_batch(&copy);
            assert_eq!(memory.total() - before, out.get_buffer_memory_size());
        }
    }

    #[test]
    fn batch_copy_detaches_sliced_dictionary_values() {
        use arrow_array::DictionaryArray;
        use arrow_array::cast::AsArray;
        use arrow_array::types::Int32Type;

        let values = StringArray::from(vec![Some("unused"), None, Some("tail")]).slice(1, 2);
        let keys = Int32Array::from(vec![1, 0]);
        let dict = DictionaryArray::<Int32Type>::try_new(keys, Arc::new(values.clone())).unwrap();
        let batch = RecordBatch::try_from_iter([("name", Arc::new(dict) as _)]).unwrap();
        let copy = super::deep_copy_batch(&batch).unwrap();
        assert_eq!(copy, batch);
        let copied = copy["name"].as_dictionary::<Int32Type>();
        assert_eq!(copied.keys().values(), &[1, 0]);
        let strings = copied.values().as_string::<i32>();
        assert_eq!(strings.value_data(), b"tail");
        assert_ne!(strings.value_data().as_ptr(), values.value(1).as_ptr());
        // Two i32 keys, three i32 offsets, four bytes of text and a validity byte.
        assert_eq!(super::deep_copy_batch_payload_size(&batch).unwrap(), 25);
    }

    #[test]
    fn test_deep_copy_batch_sliced() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, false),
        ]));

        let id_array = Arc::new(Int32Array::from((0..100).collect::<Vec<i32>>()));
        let name_array = Arc::new(StringArray::from(
            (0..100)
                .map(|i| format!("name_{}", i))
                .collect::<Vec<String>>(),
        ));

        let batch = RecordBatch::try_new(
            schema,
            vec![id_array as Arc<dyn Array>, name_array as Arc<dyn Array>],
        )
        .unwrap();

        let sliced = batch.slice(10, 5);
        let copied = super::deep_copy_batch_sliced(&sliced).unwrap();

        assert_eq!(copied.num_rows(), 5);
        assert_eq!(copied.num_columns(), 2);

        // Verify data correctness
        let id_col = copied
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let name_col = copied
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        for i in 0..5 {
            assert_eq!(id_col.value(i), 10 + i as i32);
            assert_eq!(name_col.value(i), format!("name_{}", 10 + i));
        }
    }

    #[rstest::rstest]
    #[case::typed_array(false)]
    #[case::raw_array_data(true)]
    fn int32_slice_with_all_valid_mask_keeps_its_values(#[case] raw: bool) {
        let array = Int32Array::from(vec![None, Some(1), Some(2)]);
        let copied = if raw {
            // Slicing the descriptor retains its source mask through the copy.
            let sliced = array.to_data().slice(1, 2);
            assert_eq!(sliced.nulls().unwrap().null_count(), 0);
            arrow_array::make_array(super::deep_copy_array_data_sliced(&sliced))
        } else {
            let sliced = array.slice(1, 2);
            assert_eq!(sliced.nulls().unwrap().null_count(), 0);
            super::deep_copy_array_sliced(&sliced)
        };

        assert_eq!(copied.as_ref(), &Int32Array::from(vec![1, 2]));
        assert_eq!(copied.null_count(), 0);
    }

    #[test]
    fn test_deep_copy_array_sliced_with_nulls() {
        let array = Arc::new(Int32Array::from(vec![
            Some(1),
            None,
            Some(3),
            None,
            Some(5),
        ]));
        let sliced = array.slice(1, 3); // [None, Some(3), None]

        let copied = super::deep_copy_array_sliced(&sliced);

        assert_eq!(copied.len(), 3);
        assert_eq!(copied.null_count(), 2); // Two nulls in the slice

        let copied_int = copied.as_any().downcast_ref::<Int32Array>().unwrap();
        assert!(!copied_int.is_valid(0)); // None
        assert!(copied_int.is_valid(1)); // Some(3)
        assert!(!copied_int.is_valid(2)); // None
        assert_eq!(copied_int.value(1), 3);
    }

    #[test]
    fn test_deep_copy_array_sliced_compacts_byte_views() {
        use arrow_array::{BinaryViewArray, StringViewArray};

        let big_str = "a".repeat(32 * 1024);
        let vals: Vec<Option<&str>> = (0..64)
            .map(|i| {
                if i == 5 {
                    Some("short_target_value_123456")
                } else if i == 6 {
                    None
                } else {
                    Some(big_str.as_str())
                }
            })
            .collect();
        let arr = StringViewArray::from(vals);
        let whole = arr.get_array_memory_size();
        let sliced = arr.slice(5, 2);
        let copied = super::deep_copy_array_sliced(&sliced);
        assert!(
            copied.get_array_memory_size() < whole / 10,
            "expected compacted Utf8View slice << {whole}, got {}",
            copied.get_array_memory_size()
        );
        let out = copied.as_any().downcast_ref::<StringViewArray>().unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out.value(0), "short_target_value_123456");
        assert!(out.is_null(1));

        let big_bin = vec![0xABu8; 32 * 1024];
        let bvals: Vec<Option<&[u8]>> = (0..64)
            .map(|i| {
                if i == 3 {
                    Some(b"small_binary_payload_1234".as_slice())
                } else {
                    Some(big_bin.as_slice())
                }
            })
            .collect();
        let barr = BinaryViewArray::from(bvals);
        let bwhole = barr.get_array_memory_size();
        let bcopied = super::deep_copy_array_sliced(&barr.slice(3, 1));
        assert!(bcopied.get_array_memory_size() < bwhole / 10);
        let bout = bcopied.as_any().downcast_ref::<BinaryViewArray>().unwrap();
        assert_eq!(bout.value(0), b"small_binary_payload_1234");
    }

    #[test]
    fn test_deep_copy_array_sliced_compacts_dictionary_and_preserves_null_forms() {
        use arrow_array::cast::AsArray;
        use arrow_array::types::Int32Type;
        use arrow_array::{DictionaryArray, StringViewArray};

        // Dictionary has 100 large 16 KiB entries plus one small entry and one NULL value entry.
        let mut dict_vals: Vec<Option<String>> = (0..100)
            .map(|i| Some(format!("big_{i:04}_{}", "z".repeat(16 * 1024))))
            .collect();
        dict_vals.push(Some("tiny_referenced_value".to_string())); // idx 100
        dict_vals.push(None); // idx 101: valid key pointing to NULL dictionary value
        let values = Arc::new(StringViewArray::from(
            dict_vals.iter().map(|v| v.as_deref()).collect::<Vec<_>>(),
        ));
        let keys = Int32Array::from(vec![
            Some(0),
            Some(100), // tiny
            None,      // null dictionary key
            Some(101), // valid key -> null dictionary value
            Some(100), // repeated tiny
            Some(1),
        ]);
        let dict = DictionaryArray::<Int32Type>::try_new(keys, values).unwrap();
        let whole = dict.get_array_memory_size();

        // Slice rows 1..5: [Some("tiny"), null key, valid key->null value, Some("tiny")]
        let sliced = dict.slice(1, 4);
        let mut dict_cache = super::CompactedDictCache::default();
        let copied = super::deep_copy_array_sliced_compact_dictionaries(
            &sliced,
            usize::MAX,
            false,
            &mut dict_cache,
        );
        assert!(
            copied.get_array_memory_size() < whole / 100,
            "compacted dictionary slice should drop unreferenced 1.6 MiB backing, got {} vs {whole}",
            copied.get_array_memory_size()
        );
        let out = copied.as_dictionary::<Int32Type>();
        assert_eq!(out.len(), 4);
        assert_eq!(out.values().len(), 2); // only "tiny" and NULL value retained
        let out_vals = out.values().as_string_view();
        assert!(out.keys().is_valid(0));
        assert_eq!(
            out_vals.value(out.keys().value(0) as usize),
            "tiny_referenced_value"
        );
        assert!(out.keys().is_null(1)); // null dictionary key preserved
        assert!(out.keys().is_valid(2)); // valid key pointing to null value preserved
        assert!(out_vals.is_null(out.keys().value(2) as usize));
        assert!(out.keys().is_valid(3));
        assert_eq!(
            out_vals.value(out.keys().value(3) as usize),
            "tiny_referenced_value"
        );
    }

    #[test]
    fn test_deep_copy_array_sliced_shares_dictionary_values_buffers() {
        use arrow_array::cast::AsArray;
        use arrow_array::types::Int32Type;
        use arrow_array::{DictionaryArray, StringArray};

        let values = Arc::new(StringArray::from_iter_values(
            (0..8).map(|i| format!("{i:02}_{}", "d".repeat(64 * 1024))),
        ));
        let keys: Int32Array = (0..32).map(|i| i % 8).collect();
        let dict = DictionaryArray::<Int32Type>::try_new(keys, values).unwrap();

        // Even a 4-row remainder slice touching only 4 of 8 keys must keep sharing
        // the dictionary values buffer under `deep_copy_array_sliced`.
        let copied = super::deep_copy_array_sliced(&dict.slice(28, 4));
        let out = copied.as_dictionary::<Int32Type>();
        assert_eq!(out.len(), 4);
        assert_eq!(
            out.values().to_data().buffers()[1].as_ptr(),
            dict.values().to_data().buffers()[1].as_ptr(),
            "deep_copy_array_sliced must preserve shared dictionary values buffer"
        );
        assert_eq!(out.keys().values().as_ref(), &[4, 5, 6, 7]);
    }
}
