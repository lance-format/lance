// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    ArrowDictionaryKeyType, BinaryType, ByteArrayType, ByteViewType, LargeBinaryType,
    LargeUtf8Type, Utf8Type,
};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, FixedSizeListArray, GenericByteArray, GenericByteViewArray,
    GenericListArray, GenericListViewArray, ListArray, MapArray, OffsetSizeTrait, PrimitiveArray,
    RecordBatch, RecordBatchOptions, StructArray, UInt32Array, UInt64Array,
    downcast_dictionary_array, make_array, new_empty_array,
};
use arrow_buffer::{
    ArrowNativeType, BooleanBuffer, BooleanBufferBuilder, Buffer, MutableBuffer, NullBuffer,
    OffsetBuffer, ScalarBuffer,
};
use arrow_data::{ArrayData, ArrayDataBuilder, transform::MutableArrayData};
use arrow_schema::{DataType, UnionMode};

use crate::list::ListArrayExt;
use crate::memory::byte_view_descriptor_bytes;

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

// Payload bytes a compacted copy of a view needs on top of its descriptors.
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
        let bytes = match array.data_type() {
            DataType::Utf8View | DataType::BinaryView => byte_view_descriptor_bytes(array),
            _ => array.to_data().get_slice_memory_size()?,
        };
        return Ok(bytes.saturating_add(extra));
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

fn data_type_contains_list_view(dt: &DataType) -> bool {
    match dt {
        DataType::ListView(_) | DataType::LargeListView(_) => true,
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => data_type_contains_list_view(f.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| data_type_contains_list_view(f.data_type())),
        DataType::Dictionary(_, v) => data_type_contains_list_view(v),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, f)| data_type_contains_list_view(f.data_type())),
        DataType::RunEndEncoded(_, v) => data_type_contains_list_view(v.data_type()),
        _ => false,
    }
}

fn data_type_contains_zero_width_fixed_size_list(dt: &DataType) -> bool {
    match dt {
        DataType::FixedSizeList(_, 0) => true,
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => data_type_contains_zero_width_fixed_size_list(f.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| data_type_contains_zero_width_fixed_size_list(f.data_type())),
        DataType::Dictionary(_, v) => data_type_contains_zero_width_fixed_size_list(v),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, f)| data_type_contains_zero_width_fixed_size_list(f.data_type())),
        DataType::RunEndEncoded(_, v) => {
            data_type_contains_zero_width_fixed_size_list(v.data_type())
        }
        _ => false,
    }
}

/// Returns `true` when `arrow_select::take::take` must be avoided in favor of
/// piecewise `slice + compact + arrow_select::concat::concat`:
/// - `ListView`/`LargeListView`: Arrow's `MutableArrayData` extender copies
///   null/overlapping spans verbatim without deduplication.
/// - `FixedSizeList(_, 0)`: Arrow 59.3's `take_fixed_size_list` constructs via
///   `FixedSizeListArray::try_new(..., 0, ..., None)` which drops positive
///   length to 0 when all taken rows are valid.
fn data_type_needs_piecewise_gather(dt: &DataType) -> bool {
    data_type_contains_list_view(dt) || data_type_contains_zero_width_fixed_size_list(dt)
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
        DataType::ListView(field) => {
            return compact_list_view_with(
                array.as_list_view::<i32>(),
                field,
                deep_copy_array_sliced,
            );
        }
        DataType::LargeListView(field) => {
            return compact_list_view_with(
                array.as_list_view::<i64>(),
                field,
                deep_copy_array_sliced,
            );
        }
        DataType::Struct(fields) if data_type_contains_list_view(array.data_type()) => {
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
                        Arc::clone(col)
                    } else {
                        col.slice(st.offset(), st.len())
                    };
                    deep_copy_array_sliced(aligned.as_ref())
                })
                .collect();
            return Arc::new(StructArray::new(fields.clone(), children, nulls));
        }
        DataType::List(field) if data_type_contains_list_view(field.data_type()) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let first = offsets[0] as usize;
            let last = offsets[list.len()] as usize;
            let rebased = OffsetBuffer::<i32>::from_lengths(list.offsets().lengths());
            let trimmed = list.values().slice(first, last - first);
            return Arc::new(GenericListArray::<i32>::new(
                field.clone(),
                rebased,
                deep_copy_array_sliced(trimmed.as_ref()),
                copy_sliced_nulls(list.nulls()),
            ));
        }
        DataType::LargeList(field) if data_type_contains_list_view(field.data_type()) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let first = offsets[0] as usize;
            let last = offsets[list.len()] as usize;
            let rebased = OffsetBuffer::<i64>::from_lengths(list.offsets().lengths());
            let trimmed = list.values().slice(first, last - first);
            return Arc::new(GenericListArray::<i64>::new(
                field.clone(),
                rebased,
                deep_copy_array_sliced(trimmed.as_ref()),
                copy_sliced_nulls(list.nulls()),
            ));
        }
        DataType::Map(field, ordered) if data_type_contains_list_view(field.data_type()) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let first = offsets[0] as usize;
            let last = offsets[map.len()] as usize;
            let rebased = OffsetBuffer::<i32>::from_lengths(map.offsets().lengths());
            let entries = map.entries().slice(first, last - first);
            let copied = deep_copy_array_sliced(&entries);
            return Arc::new(MapArray::new(
                field.clone(),
                rebased,
                copied.as_struct().clone(),
                copy_sliced_nulls(map.nulls()),
                *ordered,
            ));
        }
        DataType::FixedSizeList(field, size) if data_type_contains_list_view(field.data_type()) => {
            let fsl = array.as_fixed_size_list();
            let width = (*size).max(0) as usize;
            let start = fsl.offset().saturating_mul(width);
            let len = fsl.len().saturating_mul(width);
            let trimmed = fsl.values().slice(start, len);
            return Arc::new(
                FixedSizeListArray::try_new_with_length(
                    field.clone(),
                    *size,
                    deep_copy_array_sliced(trimmed.as_ref()),
                    copy_sliced_nulls(fsl.nulls()),
                    fsl.len(),
                )
                .expect("valid fixed-size list"),
            );
        }
        _ => {}
    }
    let data = array.to_data();
    let data = deep_copy_array_data_sliced(&data);
    make_array(data)
}

const MAX_CACHED_DICT_SUBSETS: usize = 64;

struct CompactedDictEntry {
    source: Arc<dyn Array>,
    source_bytes: usize,
    pass1: Option<Arc<dyn Array>>,
    tightened: Option<Arc<dyn Array>>,
    subset_pass1: HashMap<Vec<u64>, (Arc<dyn Array>, usize)>,
    subset_tightened: HashMap<Vec<u64>, (Arc<dyn Array>, usize)>,
    subset_order: VecDeque<(bool, Vec<u64>)>,
    cached_subset_bytes: usize,
}

/// Per-batch cache of compacted dictionary values (complete and repeated
/// partial subsets) and genuinely shared out-of-line `ByteView` data buffers
/// reused across sibling chunks emitted while splitting one oversized
/// `RecordBatch`.
///
/// Only stable leaves registered from the pending input batch
/// (`CompactedDictCache::for_batch`) are tracked, and each entry retains its
/// `Arc<dyn Array>` / `Buffer` owner for the lifetime of the cache so raw
/// pointer identities cannot be freed/reused (preventing ABA collisions) and
/// temporary per-chunk values created during nested `take` or Pass 1 can never
/// collide or accumulate in the cache.
#[derive(Default)]
pub(crate) struct CompactedDictCache {
    full: HashMap<usize, CompactedDictEntry>,
    /// Shared `ByteView` data buffers whose total backing capacity fits within
    /// `max_bytes` and whose logical usage is `>= 2x` retained bytes (e.g. a
    /// repeated 4 KiB string inside a Struct with `max_bytes = 128 KiB`).
    shared_within_budget_byte_view_buffers: HashMap<usize, Buffer>,
    /// Collectively-live `ByteView` data buffers (`4 * used >= retained_cap` on
    /// the pending batch) preserved zero-copy ONLY when even a compacted chunk
    /// slice still exceeds `max_bytes` (so `.gc()` cannot satisfy `max_bytes`
    /// and would only amplify shared buffers across chunks/upstream slices).
    collectively_live_byte_view_buffers: HashMap<usize, Buffer>,
}

impl CompactedDictCache {
    pub(crate) fn for_batch(batch: &RecordBatch, max_bytes: usize) -> Self {
        let mut cache = Self::default();
        for col in batch.columns() {
            cache.register_array_rows(col.as_ref(), None, max_bytes);
        }
        cache
    }

    fn register_byte_view_buffers(
        &mut self,
        data_buffers: &[Buffer],
        used: usize,
        max_bytes: usize,
    ) {
        let retained_len: usize = data_buffers.iter().map(Buffer::len).sum();
        if retained_len == 0 {
            return;
        }
        let retained_cap: usize = data_buffers.iter().map(Buffer::capacity).sum();
        if retained_cap <= max_bytes && used >= retained_len.saturating_mul(2) {
            for buf in data_buffers {
                if !buf.is_empty() {
                    let ptr = buf.as_ptr() as usize;
                    self.shared_within_budget_byte_view_buffers
                        .entry(ptr)
                        .or_insert_with(|| buf.clone());
                }
            }
        }
        if used.saturating_mul(4) >= retained_cap {
            for buf in data_buffers {
                if !buf.is_empty() {
                    let ptr = buf.as_ptr() as usize;
                    self.collectively_live_byte_view_buffers
                        .entry(ptr)
                        .or_insert_with(|| buf.clone());
                }
            }
        }
    }

    fn register_byte_view_rows<T: ByteViewType + ?Sized>(
        &mut self,
        view: &GenericByteViewArray<T>,
        rows: Option<&[usize]>,
        max_bytes: usize,
    ) {
        let used = match rows {
            None => view.total_buffer_bytes_used(),
            Some(idxs) => {
                let mut sum = 0usize;
                for &idx in idxs {
                    if view.is_valid(idx) {
                        let bytes: &[u8] = view.value(idx).as_ref();
                        if bytes.len() > 12 {
                            sum = sum.saturating_add(bytes.len());
                        }
                    }
                }
                sum
            }
        };
        self.register_byte_view_buffers(view.data_buffers(), used, max_bytes);
    }

    fn register_dictionary_rows<K: ArrowDictionaryKeyType>(
        &mut self,
        array: &DictionaryArray<K>,
        rows: Option<&[usize]>,
        max_bytes: usize,
    ) {
        let values = array.values();
        let ptr = Arc::as_ptr(values) as *const () as usize;
        self.full.entry(ptr).or_insert_with(|| CompactedDictEntry {
            source: Arc::clone(values),
            source_bytes: values.get_array_memory_size(),
            pass1: None,
            tightened: None,
            subset_pass1: HashMap::new(),
            subset_tightened: HashMap::new(),
            subset_order: VecDeque::new(),
            cached_subset_bytes: 0,
        });
        if !data_type_has_cacheable_leaves(values.data_type()) {
            return;
        }
        let val_len = values.len();
        let mut seen = vec![false; val_len];
        let mut keep_indices: Vec<usize> = Vec::new();
        let keys = array.keys();
        let mut visit = |i: usize| -> bool {
            if keys.is_valid(i) {
                let k = keys.value(i).as_usize();
                if k < val_len && !seen[k] {
                    seen[k] = true;
                    keep_indices.push(k);
                    if keep_indices.len() == val_len {
                        return true;
                    }
                }
            }
            false
        };
        let all_seen = match rows {
            None => (0..keys.len()).any(&mut visit),
            Some(idxs) => idxs.iter().copied().any(&mut visit),
        };
        if all_seen {
            self.register_array_rows(values.as_ref(), None, max_bytes);
        } else if !keep_indices.is_empty() {
            self.register_array_rows(values.as_ref(), Some(&keep_indices), max_bytes);
        }
    }

    fn register_intervals(
        &mut self,
        values: &dyn Array,
        merged: &[(usize, usize)],
        max_bytes: usize,
    ) {
        if merged.is_empty() {
            return;
        }
        if merged.len() == 1 {
            let (start, end) = merged[0];
            self.register_array_rows(values.slice(start, end - start).as_ref(), None, max_bytes);
            return;
        }
        let total: usize = merged.iter().map(|&(s, e)| e - s).sum();
        let mut keep_indices = Vec::with_capacity(total);
        for &(start, end) in merged {
            keep_indices.extend(start..end);
        }
        self.register_array_rows(values, Some(&keep_indices), max_bytes);
    }

    fn register_list_rows<O: OffsetSizeTrait>(
        &mut self,
        list: &GenericListArray<O>,
        rows: Option<&[usize]>,
        max_bytes: usize,
    ) {
        if !data_type_has_cacheable_leaves(list.values().data_type()) {
            return;
        }
        let offs = list.value_offsets();
        match rows {
            None => {
                let first = offs[0].as_usize();
                let last = offs[list.len()].as_usize();
                self.register_array_rows(
                    list.values().slice(first, last - first).as_ref(),
                    None,
                    max_bytes,
                );
            }
            Some(idxs) => {
                let mut intervals = Vec::with_capacity(idxs.len());
                for &r in idxs {
                    if list.is_valid(r) {
                        let start = offs[r].as_usize();
                        let end = offs[r + 1].as_usize();
                        if end > start {
                            intervals.push((start, end));
                        }
                    }
                }
                let merged = merge_intervals(intervals);
                self.register_intervals(list.values().as_ref(), &merged, max_bytes);
            }
        }
    }

    fn register_list_view_rows<O: OffsetSizeTrait>(
        &mut self,
        list: &GenericListViewArray<O>,
        rows: Option<&[usize]>,
        max_bytes: usize,
    ) {
        if !data_type_has_cacheable_leaves(list.values().data_type()) {
            return;
        }
        let merged = match rows {
            None => merged_list_view_intervals(list),
            Some(idxs) => {
                let mut intervals = Vec::with_capacity(idxs.len());
                for &r in idxs {
                    if list.is_valid(r) {
                        let sz = list.value_size(r).as_usize();
                        if sz > 0 {
                            let start = list.value_offset(r).as_usize();
                            intervals.push((start, start.saturating_add(sz)));
                        }
                    }
                }
                merge_intervals(intervals)
            }
        };
        self.register_intervals(list.values().as_ref(), &merged, max_bytes);
    }

    fn buffers_match(map: &HashMap<usize, Buffer>, data_buffers: &[Buffer]) -> bool {
        !data_buffers.is_empty()
            && data_buffers.iter().all(|buf| {
                buf.is_empty()
                    || map.get(&(buf.as_ptr() as usize)).is_some_and(|registered| {
                        registered.as_ptr() == buf.as_ptr() && registered.len() == buf.len()
                    })
            })
    }

    fn is_shared_within_budget_byte_view<T: ByteViewType + ?Sized>(
        &self,
        view: &GenericByteViewArray<T>,
    ) -> bool {
        Self::buffers_match(
            &self.shared_within_budget_byte_view_buffers,
            view.data_buffers(),
        )
    }

    fn is_collectively_live_byte_view<T: ByteViewType + ?Sized>(
        &self,
        view: &GenericByteViewArray<T>,
    ) -> bool {
        Self::buffers_match(
            &self.collectively_live_byte_view_buffers,
            view.data_buffers(),
        )
    }

    fn register_array_rows(&mut self, array: &dyn Array, rows: Option<&[usize]>, max_bytes: usize) {
        if !data_type_has_cacheable_leaves(array.data_type())
            || rows.is_some_and(<[usize]>::is_empty)
        {
            return;
        }
        match array.data_type() {
            DataType::Utf8View => {
                self.register_byte_view_rows(array.as_string_view(), rows, max_bytes);
            }
            DataType::BinaryView => {
                self.register_byte_view_rows(array.as_binary_view(), rows, max_bytes);
            }
            DataType::Dictionary(_, _) => {
                downcast_dictionary_array!(
                    array => self.register_dictionary_rows(array, rows, max_bytes),
                    _ => unreachable!("checked Dictionary data type"),
                );
            }
            DataType::Struct(_) => {
                let st = array.as_struct();
                for col in st.columns() {
                    if !data_type_has_cacheable_leaves(col.data_type()) {
                        continue;
                    }
                    if col.len() == st.len() {
                        self.register_array_rows(col.as_ref(), rows, max_bytes);
                    } else {
                        self.register_array_rows(
                            col.slice(st.offset(), st.len()).as_ref(),
                            rows,
                            max_bytes,
                        );
                    }
                }
            }
            DataType::List(_) => self.register_list_rows(array.as_list::<i32>(), rows, max_bytes),
            DataType::LargeList(_) => {
                self.register_list_rows(array.as_list::<i64>(), rows, max_bytes);
            }
            DataType::ListView(_) => {
                self.register_list_view_rows(array.as_list_view::<i32>(), rows, max_bytes);
            }
            DataType::LargeListView(_) => {
                self.register_list_view_rows(array.as_list_view::<i64>(), rows, max_bytes);
            }
            DataType::Map(_, _) => {
                let map = array.as_map();
                if !data_type_has_cacheable_leaves(map.entries().data_type()) {
                    return;
                }
                let offs = map.value_offsets();
                match rows {
                    None => {
                        let first = offs[0] as usize;
                        let last = offs[map.len()] as usize;
                        self.register_array_rows(
                            &map.entries().slice(first, last - first),
                            None,
                            max_bytes,
                        );
                    }
                    Some(idxs) => {
                        let mut intervals = Vec::with_capacity(idxs.len());
                        for &r in idxs {
                            if map.is_valid(r) {
                                let start = offs[r] as usize;
                                let end = offs[r + 1] as usize;
                                if end > start {
                                    intervals.push((start, end));
                                }
                            }
                        }
                        let merged = merge_intervals(intervals);
                        self.register_intervals(map.entries(), &merged, max_bytes);
                    }
                }
            }
            DataType::FixedSizeList(_, size) => {
                let fsl = array.as_fixed_size_list();
                let width = (*size).max(0) as usize;
                if width == 0 || !data_type_has_cacheable_leaves(fsl.values().data_type()) {
                    return;
                }
                let base = fsl.offset();
                match rows {
                    None => {
                        let start = base.saturating_mul(width);
                        let len = fsl.len().saturating_mul(width);
                        self.register_array_rows(
                            fsl.values().slice(start, len).as_ref(),
                            None,
                            max_bytes,
                        );
                    }
                    Some(idxs) => {
                        let mut intervals = Vec::with_capacity(idxs.len());
                        for &r in idxs {
                            if fsl.is_valid(r) {
                                let start = base.saturating_add(r).saturating_mul(width);
                                intervals.push((start, start.saturating_add(width)));
                            }
                        }
                        let merged = merge_intervals(intervals);
                        self.register_intervals(fsl.values().as_ref(), &merged, max_bytes);
                    }
                }
            }
            _ => {}
        }
    }

    fn get(&self, values: &Arc<dyn Array>, compact_small_slack: bool) -> Option<Arc<dyn Array>> {
        let ptr = Arc::as_ptr(values) as *const () as usize;
        let entry = self.full.get(&ptr)?;
        if !Arc::ptr_eq(&entry.source, values) {
            return None;
        }
        let cached = if compact_small_slack {
            entry.tightened.as_ref()
        } else {
            entry.tightened.as_ref().or(entry.pass1.as_ref())
        };
        cached.map(Arc::clone)
    }

    fn insert(
        &mut self,
        values: &Arc<dyn Array>,
        compact_small_slack: bool,
        compacted: &Arc<dyn Array>,
    ) {
        let ptr = Arc::as_ptr(values) as *const () as usize;
        if let Some(entry) = self.full.get_mut(&ptr)
            && Arc::ptr_eq(&entry.source, values)
        {
            if compact_small_slack {
                entry.tightened = Some(Arc::clone(compacted));
            } else {
                entry.pass1 = Some(Arc::clone(compacted));
            }
        }
    }

    fn get_subset(
        &self,
        values: &Arc<dyn Array>,
        keep_indices: &[u64],
        compact_small_slack: bool,
    ) -> Option<Arc<dyn Array>> {
        let ptr = Arc::as_ptr(values) as *const () as usize;
        let entry = self.full.get(&ptr)?;
        if !Arc::ptr_eq(&entry.source, values) {
            return None;
        }
        let cached = if compact_small_slack {
            entry.subset_tightened.get(keep_indices)
        } else {
            entry
                .subset_tightened
                .get(keep_indices)
                .or_else(|| entry.subset_pass1.get(keep_indices))
        };
        cached.map(|(arr, _)| Arc::clone(arr))
    }

    fn insert_subset(
        &mut self,
        values: &Arc<dyn Array>,
        keep_indices: Vec<u64>,
        compact_small_slack: bool,
        compacted: &Arc<dyn Array>,
    ) {
        let ptr = Arc::as_ptr(values) as *const () as usize;
        if let Some(entry) = self.full.get_mut(&ptr)
            && Arc::ptr_eq(&entry.source, values)
        {
            let max_subset_cache_bytes = entry.source_bytes / 4;
            let compacted_bytes = compacted.get_array_memory_size();
            if compacted_bytes > max_subset_cache_bytes {
                return;
            }
            if compact_small_slack {
                if let Some((_, old_bytes)) = entry.subset_pass1.remove(&keep_indices) {
                    entry.cached_subset_bytes = entry.cached_subset_bytes.saturating_sub(old_bytes);
                }
                if let Some((_, old_bytes)) = entry.subset_tightened.remove(&keep_indices) {
                    entry.cached_subset_bytes = entry.cached_subset_bytes.saturating_sub(old_bytes);
                }
            } else {
                if entry.subset_tightened.contains_key(&keep_indices) {
                    return;
                }
                if let Some((_, old_bytes)) = entry.subset_pass1.remove(&keep_indices) {
                    entry.cached_subset_bytes = entry.cached_subset_bytes.saturating_sub(old_bytes);
                }
            }
            while entry.cached_subset_bytes.saturating_add(compacted_bytes) > max_subset_cache_bytes
                || entry.subset_pass1.len() + entry.subset_tightened.len()
                    >= MAX_CACHED_DICT_SUBSETS
            {
                let Some((is_tight, old_key)) = entry.subset_order.pop_front() else {
                    break;
                };
                let removed = if is_tight {
                    entry.subset_tightened.remove(&old_key)
                } else {
                    entry.subset_pass1.remove(&old_key)
                };
                if let Some((_, old_bytes)) = removed {
                    entry.cached_subset_bytes = entry.cached_subset_bytes.saturating_sub(old_bytes);
                }
            }
            if entry.subset_pass1.is_empty() && entry.subset_tightened.is_empty() {
                entry.subset_order.clear();
            }
            if entry.cached_subset_bytes.saturating_add(compacted_bytes) > max_subset_cache_bytes
                || entry.subset_pass1.len() + entry.subset_tightened.len()
                    >= MAX_CACHED_DICT_SUBSETS
            {
                return;
            }
            if compact_small_slack {
                entry.subset_tightened.insert(
                    keep_indices.clone(),
                    (Arc::clone(compacted), compacted_bytes),
                );
            } else {
                entry.subset_pass1.insert(
                    keep_indices.clone(),
                    (Arc::clone(compacted), compacted_bytes),
                );
            }
            entry
                .subset_order
                .push_back((compact_small_slack, keep_indices));
            entry.cached_subset_bytes = entry.cached_subset_bytes.saturating_add(compacted_bytes);
        }
    }
}

fn deep_copy_byte_view_preserving_shared<T: ByteViewType + ?Sized>(
    view: &GenericByteViewArray<T>,
    max_bytes: usize,
    compact_small_slack: bool,
    dict_cache: &CompactedDictCache,
) -> Arc<dyn Array> {
    let used = view.total_buffer_bytes_used();
    let retained_len: usize = view.data_buffers().iter().map(Buffer::len).sum();
    let retained_cap: usize = view.data_buffers().iter().map(Buffer::capacity).sum();
    let min_needed_cap = used.saturating_add(view.data_buffers().len().saturating_mul(63));
    let tightly_packed_within_budget = retained_len > 0
        && used >= retained_len
        && retained_cap <= max_bytes
        && !(retained_cap > 64 * 1024 && min_needed_cap.saturating_mul(2) < retained_cap)
        && !(compact_small_slack && used < retained_cap);
    let preserve_shared_within_budget = dict_cache.is_shared_within_budget_byte_view(view)
        && !(compact_small_slack && used < retained_cap && used <= max_bytes);
    if tightly_packed_within_budget
        || preserve_shared_within_budget
        || (used > max_bytes && dict_cache.is_collectively_live_byte_view(view))
    {
        // SAFETY: `view` is already a valid `GenericByteViewArray<T>`; copying
        // its sliced 16-byte view descriptors and null bitmap while cloning
        // `data_buffers` zero-copy preserves every UTF-8, offset, and length
        // invariant without amplifying shared backing buffers across chunks.
        return Arc::new(unsafe {
            GenericByteViewArray::<T>::new_unchecked(
                ScalarBuffer::from(view.views().to_vec()),
                view.data_buffers().to_vec(),
                copy_sliced_nulls(view.nulls()),
            )
        });
    }
    let compacted = view.gc();
    make_array(deep_copy_array_data_sliced(&compacted.to_data()))
}

/// Like [`deep_copy_array_sliced`], but also compacts `Dictionary` arrays
/// (including dictionaries nested inside `Struct`, `List`, `LargeList`,
/// `ListView`, `LargeListView`, `Map`, and `FixedSizeList`) and preserves
/// genuinely shared per-leaf `ByteView` data buffers zero-copy so sliced
/// batches drop unreferenced entries without amplifying shared buffers.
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
        DataType::Utf8View => deep_copy_byte_view_preserving_shared(
            array.as_string_view(),
            max_bytes,
            compact_small_slack,
            dict_cache,
        ),
        DataType::BinaryView => deep_copy_byte_view_preserving_shared(
            array.as_binary_view(),
            max_bytes,
            compact_small_slack,
            dict_cache,
        ),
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
        DataType::ListView(field) => compact_list_view_sliced::<i32>(
            array.as_list_view::<i32>(),
            field,
            max_bytes,
            compact_small_slack,
            dict_cache,
        ),
        DataType::LargeListView(field) => compact_list_view_sliced::<i64>(
            array.as_list_view::<i64>(),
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
            Arc::new(
                FixedSizeListArray::try_new_with_length(
                    field.clone(),
                    *size,
                    compacted,
                    copy_sliced_nulls(fsl.nulls()),
                    fsl.len(),
                )
                .expect("valid fixed-size list"),
            )
        }
        _ => deep_copy_array_sliced(array),
    }
}

fn tighten_byte_view_leaf<T: ByteViewType + ?Sized>(
    array: &ArrayRef,
    view: &GenericByteViewArray<T>,
    max_bytes: usize,
    dict_cache: &CompactedDictCache,
) -> ArrayRef {
    let used = view.total_buffer_bytes_used();
    let retained_len: usize = view.data_buffers().iter().map(Buffer::len).sum();
    let retained_cap: usize = view.data_buffers().iter().map(Buffer::capacity).sum();
    let can_tighten_preserved = dict_cache.is_shared_within_budget_byte_view(view)
        || (retained_len > 0 && used >= retained_len && retained_cap <= max_bytes);
    if used < retained_cap && used <= max_bytes && can_tighten_preserved {
        let compacted = view.gc();
        let candidate = make_array(deep_copy_array_data_sliced(&compacted.to_data()));
        if candidate.get_array_memory_size() < array.get_array_memory_size() {
            return candidate;
        }
    }
    Arc::clone(array)
}

/// Pass 2 helper: given an array ALREADY copied by Pass 1, tightens only
/// dictionary leaves and preserved within-budget `ByteView` leaves that still
/// carry reclaimable slack pushing the combined chunk over `max_bytes`, while
/// reusing every already-copied non-dictionary/non-tightened column/child,
/// offset buffer, and null bitmap via `Arc::clone` / `Buffer::clone` (avoiding
/// transient re-copy of large sibling arrays inside a `Struct`).
fn tighten_in_copied_array(
    array: &ArrayRef,
    max_bytes: usize,
    dict_cache: &mut CompactedDictCache,
) -> ArrayRef {
    if !data_type_has_cacheable_leaves(array.data_type()) {
        return Arc::clone(array);
    }
    match array.data_type() {
        DataType::Utf8View => {
            tighten_byte_view_leaf(array, array.as_string_view(), max_bytes, dict_cache)
        }
        DataType::BinaryView => {
            tighten_byte_view_leaf(array, array.as_binary_view(), max_bytes, dict_cache)
        }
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
                .map(|col| tighten_in_copied_array(col, max_bytes, dict_cache))
                .collect();
            Arc::new(StructArray::new(
                fields.clone(),
                children,
                st.nulls().cloned(),
            ))
        }
        DataType::List(field) => {
            let list = array.as_list::<i32>();
            let compacted = tighten_in_copied_array(list.values(), max_bytes, dict_cache);
            Arc::new(GenericListArray::<i32>::new(
                field.clone(),
                list.offsets().clone(),
                compacted,
                list.nulls().cloned(),
            ))
        }
        DataType::LargeList(field) => {
            let list = array.as_list::<i64>();
            let compacted = tighten_in_copied_array(list.values(), max_bytes, dict_cache);
            Arc::new(GenericListArray::<i64>::new(
                field.clone(),
                list.offsets().clone(),
                compacted,
                list.nulls().cloned(),
            ))
        }
        DataType::ListView(field) => {
            let list = array.as_list_view::<i32>();
            let compacted = tighten_in_copied_array(list.values(), max_bytes, dict_cache);
            Arc::new(GenericListViewArray::<i32>::new(
                field.clone(),
                list.offsets().clone(),
                list.sizes().clone(),
                compacted,
                list.nulls().cloned(),
            ))
        }
        DataType::LargeListView(field) => {
            let list = array.as_list_view::<i64>();
            let compacted = tighten_in_copied_array(list.values(), max_bytes, dict_cache);
            Arc::new(GenericListViewArray::<i64>::new(
                field.clone(),
                list.offsets().clone(),
                list.sizes().clone(),
                compacted,
                list.nulls().cloned(),
            ))
        }
        DataType::Map(field, ordered) => {
            let map = array.as_map();
            let entries: ArrayRef = Arc::new(map.entries().clone());
            let compacted = tighten_in_copied_array(&entries, max_bytes, dict_cache);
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
            let compacted = tighten_in_copied_array(fsl.values(), max_bytes, dict_cache);
            Arc::new(
                FixedSizeListArray::try_new_with_length(
                    field.clone(),
                    *size,
                    compacted,
                    fsl.nulls().cloned(),
                    fsl.len(),
                )
                .expect("valid fixed-size list"),
            )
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
        // Only tighten dictionary leaves and `shared_within_budget` ByteView
        // leaves whose slack pushed the combined chunk over `max_bytes`,
        // reusing all already-copied siblings from Pass 1 via `Arc::clone`.
        for dst in &mut arrays {
            if data_type_has_cacheable_leaves(dst.data_type()) {
                let tightened = tighten_in_copied_array(dst, max_bytes, dict_cache);
                if tightened.get_array_memory_size() < dst.get_array_memory_size() {
                    *dst = tightened;
                }
            }
        }
    }
    RecordBatch::try_new(batch.schema(), arrays)
}

fn data_type_has_cacheable_leaves(dt: &DataType) -> bool {
    match dt {
        DataType::Dictionary(_, _) | DataType::Utf8View | DataType::BinaryView => true,
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => data_type_has_cacheable_leaves(f.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| data_type_has_cacheable_leaves(f.data_type())),
        _ => false,
    }
}

fn data_type_needs_recursive_compaction(dt: &DataType) -> bool {
    match dt {
        DataType::Dictionary(_, _)
        | DataType::Utf8View
        | DataType::BinaryView
        | DataType::ListView(_)
        | DataType::LargeListView(_) => true,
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

fn merge_intervals(mut intervals: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    intervals.sort_unstable_by_key(|&(start, _)| start);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

fn merged_list_view_intervals<O: OffsetSizeTrait>(
    list: &GenericListViewArray<O>,
) -> Vec<(usize, usize)> {
    let len = list.len();
    let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(len);
    for r in 0..len {
        if list.is_valid(r) {
            let sz = list.value_size(r).as_usize();
            if sz > 0 {
                let start = list.value_offset(r).as_usize();
                intervals.push((start, start.saturating_add(sz)));
            }
        }
    }
    merge_intervals(intervals)
}

fn compact_list_view_with<O: OffsetSizeTrait, F>(
    list: &GenericListViewArray<O>,
    field: &Arc<arrow_schema::Field>,
    mut compact_child: F,
) -> Arc<dyn Array>
where
    F: FnMut(&dyn Array) -> Arc<dyn Array>,
{
    let nulls = copy_sliced_nulls(list.nulls());
    let len = list.len();
    let zero = O::from_usize(0).expect("0 fits in offset type");
    if len == 0 {
        let empty_vals = list.values().slice(0, 0);
        let compacted = compact_child(empty_vals.as_ref());
        return Arc::new(GenericListViewArray::<O>::new(
            field.clone(),
            ScalarBuffer::<O>::from(Vec::<O>::new()),
            ScalarBuffer::<O>::from(Vec::<O>::new()),
            compacted,
            nulls,
        ));
    }

    let merged = merged_list_view_intervals(list);
    if merged.is_empty() {
        let empty_vals = list.values().slice(0, 0);
        let compacted = compact_child(empty_vals.as_ref());
        return Arc::new(GenericListViewArray::<O>::new(
            field.clone(),
            ScalarBuffer::from(vec![zero; len]),
            ScalarBuffer::from(vec![zero; len]),
            compacted,
            nulls,
        ));
    }

    if merged.len() == 1 {
        let (min_start, max_end) = merged[0];
        let mut new_offsets: Vec<O> = Vec::with_capacity(len);
        let mut new_sizes: Vec<O> = Vec::with_capacity(len);
        for r in 0..len {
            if list.is_valid(r) {
                let sz = list.value_size(r).as_usize();
                if sz > 0 {
                    let rebased = list.value_offset(r).as_usize() - min_start;
                    new_offsets.push(O::from_usize(rebased).expect("rebased offset fits"));
                    new_sizes.push(list.value_size(r));
                } else {
                    new_offsets.push(zero);
                    new_sizes.push(zero);
                }
            } else {
                new_offsets.push(zero);
                new_sizes.push(zero);
            }
        }
        let trimmed = list.values().slice(min_start, max_end - min_start);
        let compacted = compact_child(trimmed.as_ref());
        return Arc::new(GenericListViewArray::<O>::new(
            field.clone(),
            ScalarBuffer::from(new_offsets),
            ScalarBuffer::from(new_sizes),
            compacted,
            nulls,
        ));
    }

    // Multiple disjoint referenced spans: pack each unique referenced element
    // once (preserving overlap sharing while dropping all unreferenced gaps).
    let mut packed_starts: Vec<usize> = Vec::with_capacity(merged.len());
    let mut total_unique = 0usize;
    for &(start, end) in &merged {
        packed_starts.push(total_unique);
        total_unique = total_unique.saturating_add(end - start);
    }
    let max_end = merged.last().map_or(0, |&(_, end)| end);
    let mut new_offsets: Vec<O> = Vec::with_capacity(len);
    let mut new_sizes: Vec<O> = Vec::with_capacity(len);
    let mut fits_offset = true;
    for r in 0..len {
        if list.is_valid(r) {
            let sz = list.value_size(r).as_usize();
            if sz > 0 {
                let start = list.value_offset(r).as_usize();
                let run_idx = merged.partition_point(|&(s, _)| s <= start) - 1;
                let packed_off = packed_starts[run_idx] + (start - merged[run_idx].0);
                match O::from_usize(packed_off) {
                    Some(o) => {
                        new_offsets.push(o);
                        new_sizes.push(list.value_size(r));
                    }
                    None => {
                        fits_offset = false;
                        break;
                    }
                }
            } else {
                new_offsets.push(zero);
                new_sizes.push(zero);
            }
        } else {
            new_offsets.push(zero);
            new_sizes.push(zero);
        }
    }
    if fits_offset {
        if data_type_needs_piecewise_gather(list.values().data_type()) {
            let pieces: Vec<ArrayRef> = merged
                .iter()
                .map(|&(start, end)| {
                    let span = list.values().slice(start, end - start);
                    compact_child(span.as_ref())
                })
                .collect();
            let piece_refs: Vec<&dyn Array> = pieces.iter().map(Arc::as_ref).collect();
            if let Ok(compacted) = arrow_select::concat::concat(&piece_refs) {
                return Arc::new(GenericListViewArray::<O>::new(
                    field.clone(),
                    ScalarBuffer::from(new_offsets),
                    ScalarBuffer::from(new_sizes),
                    compacted,
                    nulls,
                ));
            }
        } else {
            let gathered = if max_end <= u32::MAX as usize {
                let mut take_indices: Vec<u32> = Vec::with_capacity(total_unique);
                for &(start, end) in &merged {
                    take_indices.extend((start..end).map(|i| i as u32));
                }
                arrow_select::take::take(
                    list.values().as_ref(),
                    &UInt32Array::from(take_indices),
                    None,
                )
            } else {
                let mut take_indices: Vec<u64> = Vec::with_capacity(total_unique);
                for &(start, end) in &merged {
                    take_indices.extend((start..end).map(|i| i as u64));
                }
                arrow_select::take::take(
                    list.values().as_ref(),
                    &UInt64Array::from(take_indices),
                    None,
                )
            };
            if let Ok(gathered) = gathered {
                let compacted = compact_child(gathered.as_ref());
                return Arc::new(GenericListViewArray::<O>::new(
                    field.clone(),
                    ScalarBuffer::from(new_offsets),
                    ScalarBuffer::from(new_sizes),
                    compacted,
                    nulls,
                ));
            }
        }
    }

    let min_start = merged[0].0;
    let mut fallback_offsets: Vec<O> = Vec::with_capacity(len);
    let mut fallback_sizes: Vec<O> = Vec::with_capacity(len);
    for r in 0..len {
        if list.is_valid(r) {
            let sz = list.value_size(r).as_usize();
            if sz > 0 {
                let rebased = list.value_offset(r).as_usize() - min_start;
                fallback_offsets.push(O::from_usize(rebased).expect("rebased offset fits"));
                fallback_sizes.push(list.value_size(r));
            } else {
                fallback_offsets.push(zero);
                fallback_sizes.push(zero);
            }
        } else {
            fallback_offsets.push(zero);
            fallback_sizes.push(zero);
        }
    }
    let trimmed = list.values().slice(min_start, max_end - min_start);
    let compacted = compact_child(trimmed.as_ref());
    Arc::new(GenericListViewArray::<O>::new(
        field.clone(),
        ScalarBuffer::from(fallback_offsets),
        ScalarBuffer::from(fallback_sizes),
        compacted,
        nulls,
    ))
}

fn compact_list_view_sliced<O: OffsetSizeTrait>(
    list: &GenericListViewArray<O>,
    field: &Arc<arrow_schema::Field>,
    max_bytes: usize,
    compact_small_slack: bool,
    dict_cache: &mut CompactedDictCache,
) -> Arc<dyn Array> {
    compact_list_view_with(list, field, |child| {
        deep_copy_array_sliced_compact_dictionaries(
            child,
            max_bytes,
            compact_small_slack,
            dict_cache,
        )
    })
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

    fn list_view_has_slack<O: OffsetSizeTrait>(list: &GenericListViewArray<O>) -> bool {
        let used_meta = list.len().saturating_mul(std::mem::size_of::<O>());
        let offsets_buf = list.offsets().inner();
        let sizes_buf = list.sizes().inner();
        if used_meta < offsets_buf.len()
            || aligned_cap(used_meta) < offsets_buf.capacity()
            || used_meta < sizes_buf.len()
            || aligned_cap(used_meta) < sizes_buf.capacity()
            || nulls_have_slack(list.nulls())
        {
            return true;
        }
        let unique_covered: usize = merged_list_view_intervals(list)
            .into_iter()
            .map(|(start, end)| end - start)
            .sum();
        if unique_covered < list.values().len() {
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
        DataType::ListView(_) => list_view_has_slack(array.as_list_view::<i32>()),
        DataType::LargeListView(_) => list_view_has_slack(array.as_list_view::<i64>()),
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
        if let Some(cached) = dict_cache.get(array.values(), compact_small_slack) {
            return Arc::new(
                DictionaryArray::<K>::try_new(copied_keys, cached)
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
            dict_cache.insert(array.values(), compact_small_slack, &resolved);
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
    } else if let Some(cached) =
        dict_cache.get_subset(array.values(), &keep_indices, compact_small_slack)
    {
        cached
    } else {
        let compacted = if data_type_needs_piecewise_gather(array.values().data_type()) {
            let pieces: Vec<ArrayRef> = keep_indices
                .iter()
                .map(|&idx| {
                    let elem = array.values().slice(idx as usize, 1);
                    deep_copy_array_sliced_compact_dictionaries(
                        elem.as_ref(),
                        max_bytes,
                        compact_small_slack,
                        dict_cache,
                    )
                })
                .collect();
            let piece_refs: Vec<&dyn Array> = pieces.iter().map(Arc::as_ref).collect();
            arrow_select::concat::concat(&piece_refs)
                .expect("compacted dictionary values concatenate cleanly")
        } else {
            let taken = arrow_select::take::take(
                array.values().as_ref(),
                &UInt64Array::from(keep_indices.clone()),
                None,
            )
            .expect("valid dictionary keys are in bounds");
            if data_type_needs_recursive_compaction(taken.data_type()) {
                deep_copy_array_sliced_compact_dictionaries(
                    taken.as_ref(),
                    max_bytes,
                    compact_small_slack,
                    dict_cache,
                )
            } else {
                deep_copy_array_sliced(taken.as_ref())
            }
        };
        dict_cache.insert_subset(
            array.values(),
            keep_indices,
            compact_small_slack,
            &compacted,
        );
        compacted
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
pub(crate) mod tests {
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
    fn payload_size_of_sliced_views_counts_only_used_bytes() {
        use arrow_array::{ArrayRef, BinaryViewArray, StringViewArray};

        // Payloads of 100, 20 and 30 bytes. "short" is stored inline.
        let values = [
            Some("x".repeat(100)),
            Some("y".repeat(20)),
            None,
            Some("short".to_string()),
            Some("z".repeat(30)),
        ];
        let strings: StringViewArray = values.iter().map(|v| v.as_deref()).collect();
        let binaries: BinaryViewArray = values
            .iter()
            .map(|v| v.as_ref().map(|v| v.as_bytes()))
            .collect();
        for array in [Arc::new(strings) as ArrayRef, Arc::new(binaries)] {
            for (offset, len, expected) in [
                // Four views, one validity byte, and 20 + 30 payload bytes.
                (1, 4, 4 * 16 + 1 + 50),
                // No nulls in the slice, so no validity byte.
                (0, 2, 2 * 16 + 120),
                (3, 1, 16),
            ] {
                let batch = RecordBatch::try_from_iter([("v", array.slice(offset, len))]).unwrap();
                assert_eq!(
                    super::deep_copy_batch_payload_size(&batch).unwrap(),
                    expected,
                    "{} [{offset}, {len}]",
                    array.data_type()
                );
            }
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

    /// Builds a paired `ListView` / `LargeListView` over a 4 MiB dictionary
    /// (63 oversized 64 KiB entries + 1 small 16-byte entry at key 0) with 5
    /// rows exercising sliced, overlapping, null (with non-zero offset/size),
    /// and gapped spans.
    pub fn make_test_dict_list_views(
        small_fill: u8,
    ) -> (
        arrow_array::GenericListViewArray<i32>,
        arrow_array::GenericListViewArray<i64>,
    ) {
        use arrow_array::types::Int32Type;
        use arrow_array::{ArrayRef, BinaryArray, DictionaryArray, GenericListViewArray};
        use arrow_buffer::{NullBuffer, ScalarBuffer};

        const DICT_ENTRIES: usize = 64;
        const BIG_VAL: usize = 64 * 1024;

        let dict_vals: ArrayRef =
            Arc::new(BinaryArray::from_iter_values((0..DICT_ENTRIES).map(|i| {
                if i == 0 {
                    vec![small_fill; 16]
                } else {
                    vec![i as u8; BIG_VAL]
                }
            })));
        let dict_keys = Int32Array::from(vec![1, 2, 0, 0, 3, 0]);
        let dict_arr: ArrayRef =
            Arc::new(DictionaryArray::<Int32Type>::try_new(dict_keys, dict_vals).unwrap());
        let item_field = Arc::new(Field::new("item", dict_arr.data_type().clone(), true));

        let lv32 = GenericListViewArray::<i32>::new(
            Arc::clone(&item_field),
            ScalarBuffer::from(vec![0i32, 2, 3, 4, 5]),
            ScalarBuffer::from(vec![2i32, 2, 1, 1, 1]),
            Arc::clone(&dict_arr),
            Some(NullBuffer::from(vec![true, true, true, false, true])),
        );
        let lv64 = GenericListViewArray::<i64>::new(
            item_field,
            ScalarBuffer::from(vec![0i64, 2, 3, 4, 5]),
            ScalarBuffer::from(vec![2i64, 2, 1, 1, 1]),
            dict_arr,
            Some(NullBuffer::from(vec![true, true, true, false, true])),
        );
        (lv32, lv64)
    }

    #[test]
    fn test_deep_copy_batch_list_view_empty_all_null_and_overlap_sharing() {
        use arrow_array::ArrayRef;
        use arrow_array::cast::AsArray;

        const CAP: usize = 32 * 1024;
        let (lv32, lv64) = make_test_dict_list_views(0xBB);

        // 1. Empty slice must drop the 4 MiB dictionary.
        let empty_batch = RecordBatch::try_from_iter([
            ("lv32", Arc::new(lv32.slice(0, 0)) as ArrayRef),
            ("lv64", Arc::new(lv64.slice(0, 0)) as ArrayRef),
        ])
        .unwrap();
        assert!(empty_batch.get_array_memory_size() > 4 * 1024 * 1024);
        let mut empty_cache = super::CompactedDictCache::for_batch(&empty_batch, CAP);
        let empty_out =
            super::deep_copy_batch_sliced_compact_dictionaries(&empty_batch, CAP, &mut empty_cache)
                .unwrap();
        assert_eq!(empty_out.num_rows(), 0);
        assert!(
            empty_out.get_array_memory_size() <= CAP,
            "empty ListView/LargeListView retained {} bytes",
            empty_out.get_array_memory_size()
        );

        // 2. All-null slice must drop the 4 MiB dictionary and sanitize offsets/sizes.
        let null_batch = RecordBatch::try_from_iter([
            ("lv32", Arc::new(lv32.slice(3, 1)) as ArrayRef),
            ("lv64", Arc::new(lv64.slice(3, 1)) as ArrayRef),
        ])
        .unwrap();
        assert!(null_batch.get_array_memory_size() > 4 * 1024 * 1024);
        let mut null_cache = super::CompactedDictCache::for_batch(&null_batch, CAP);
        let null_out =
            super::deep_copy_batch_sliced_compact_dictionaries(&null_batch, CAP, &mut null_cache)
                .unwrap();
        assert_eq!(null_out.num_rows(), 1);
        assert!(null_out.column(0).is_null(0));
        assert!(null_out.column(1).is_null(0));
        assert_eq!(null_out.column(0).as_list_view::<i32>().values().len(), 0);
        assert_eq!(null_out.column(1).as_list_view::<i64>().values().len(), 0);
        assert!(
            null_out.get_array_memory_size() <= CAP,
            "all-null ListView/LargeListView retained {} bytes",
            null_out.get_array_memory_size()
        );

        // 3. Overlapping + gapped slice: rows [2..4], [3..4], null, [5..6] share
        // physical element 3 without duplicating it (total unique values = 3,
        // NOT 4) while dropping unreferenced gap element 4 (key 3, 64 KiB).
        let overlap_batch = RecordBatch::try_from_iter([
            ("lv32", Arc::new(lv32.slice(1, 4)) as ArrayRef),
            ("lv64", Arc::new(lv64.slice(1, 4)) as ArrayRef),
        ])
        .unwrap();
        let mut overlap_cache = super::CompactedDictCache::for_batch(&overlap_batch, CAP);
        let overlap_out = super::deep_copy_batch_sliced_compact_dictionaries(
            &overlap_batch,
            CAP,
            &mut overlap_cache,
        )
        .unwrap();
        assert!(
            overlap_out.get_array_memory_size() <= CAP,
            "overlapping+gapped ListView/LargeListView retained {} bytes",
            overlap_out.get_array_memory_size()
        );
        let out32 = overlap_out.column(0).as_list_view::<i32>();
        let out64 = overlap_out.column(1).as_list_view::<i64>();
        assert_eq!(
            out32.values().len(),
            3,
            "overlapping ListView rows must share index 3 physically (3 unique values, not 4)"
        );
        assert_eq!(
            out64.values().len(),
            3,
            "overlapping LargeListView rows must share index 3 physically (3 unique values, not 4)"
        );
        assert_eq!(out32.value_offset(0), 0);
        assert_eq!(out32.value_size(0), 2);
        assert_eq!(out32.value_offset(1), 1);
        assert_eq!(out32.value_size(1), 1);
        assert!(out32.is_null(2));
        assert_eq!(out32.value_offset(3), 2);
        assert_eq!(out32.value_size(3), 1);
        assert_eq!(out64.value_offset(0), 0);
        assert_eq!(out64.value_size(0), 2);
        assert_eq!(out64.value_offset(1), 1);
        assert_eq!(out64.value_size(1), 1);
        assert!(out64.is_null(2));
        assert_eq!(out64.value_offset(3), 2);
        assert_eq!(out64.value_size(3), 1);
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

    #[test]
    fn test_deep_copy_array_sliced_sanitizes_null_list_view_nonzero_spans() {
        use arrow_array::cast::AsArray;
        use arrow_array::{ArrayRef, GenericListViewArray, StructArray, UInt8Array};
        use arrow_buffer::{NullBuffer, ScalarBuffer};

        const ROWS: usize = 128;
        const SPAN: usize = 4 * 1024 * 1024;
        const CAP: usize = 32 * 1024;

        let vals: ArrayRef = Arc::new(UInt8Array::from(vec![0x5Au8; SPAN]));
        let item_field = Arc::new(Field::new("item", DataType::UInt8, false));
        let lv32 = GenericListViewArray::<i32>::new(
            Arc::clone(&item_field),
            ScalarBuffer::from(vec![0i32; ROWS]),
            ScalarBuffer::from(vec![SPAN as i32; ROWS]),
            Arc::clone(&vals),
            Some(NullBuffer::from(vec![false; ROWS])),
        );
        let lv64 = GenericListViewArray::<i64>::new(
            item_field,
            ScalarBuffer::from(vec![0i64; ROWS]),
            ScalarBuffer::from(vec![SPAN as i64; ROWS]),
            vals,
            Some(NullBuffer::from(vec![false; ROWS])),
        );

        let copied32 = super::deep_copy_array_sliced(&lv32);
        let copied64 = super::deep_copy_array_sliced(&lv64);
        assert!(copied32.get_array_memory_size() <= CAP);
        assert!(copied64.get_array_memory_size() <= CAP);
        assert_eq!(copied32.as_list_view::<i32>().values().len(), 0);
        assert_eq!(copied64.as_list_view::<i64>().values().len(), 0);

        // Nested inside Struct must also use the sanitizing compactor.
        let st = StructArray::from(vec![(
            Arc::new(Field::new("lv", lv32.data_type().clone(), true)),
            Arc::new(lv32) as ArrayRef,
        )]);
        let copied_st = super::deep_copy_array_sliced(&st);
        assert!(copied_st.get_array_memory_size() <= CAP);
        assert_eq!(
            copied_st
                .as_struct()
                .column(0)
                .as_list_view::<i32>()
                .values()
                .len(),
            0
        );

        // Non-nullable FixedSizeList<ListView<UInt8>, 0> with positive length
        // must preserve its length across reconstruction.
        let empty_lv32: ArrayRef = Arc::new(GenericListViewArray::<i32>::new(
            Arc::new(Field::new("item", DataType::UInt8, false)),
            ScalarBuffer::from(Vec::<i32>::new()),
            ScalarBuffer::from(Vec::<i32>::new()),
            Arc::new(UInt8Array::from(Vec::<u8>::new())) as ArrayRef,
            None,
        ));
        let fsl_zero = arrow_array::FixedSizeListArray::try_new_with_length(
            Arc::new(Field::new("item", empty_lv32.data_type().clone(), true)),
            0,
            empty_lv32,
            None,
            5,
        )
        .unwrap();
        let copied_fsl = super::deep_copy_array_sliced(&fsl_zero);
        assert_eq!(copied_fsl.len(), 5);
    }

    #[test]
    fn test_zero_width_fixed_size_list_in_dict_and_list_view_disjoint_spans() {
        use arrow_array::types::Int32Type;
        use arrow_array::{ArrayRef, DictionaryArray, FixedSizeListArray, GenericListViewArray};
        use arrow_buffer::ScalarBuffer;

        // Dictionary<Int32, FixedSizeList<Int32, 0>> referencing a strict subset
        // of dictionary entries must preserve length without panicking in Arrow
        // `take_fixed_size_list`.
        let empty_i32: ArrayRef = Arc::new(Int32Array::from(Vec::<i32>::new()));
        let fsl_vals: ArrayRef = Arc::new(
            FixedSizeListArray::try_new_with_length(
                Arc::new(Field::new("item", DataType::Int32, true)),
                0,
                Arc::clone(&empty_i32),
                None,
                6,
            )
            .unwrap(),
        );
        let dict = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![1, 4, 1]),
            Arc::clone(&fsl_vals),
        )
        .unwrap();
        let mut dict_cache = super::CompactedDictCache::default();
        let compacted_dict =
            super::deep_copy_array_sliced_compact_dictionaries(&dict, 1024, false, &mut dict_cache);
        let out_dict = compacted_dict
            .as_any()
            .downcast_ref::<DictionaryArray<Int32Type>>()
            .unwrap();
        assert_eq!(out_dict.len(), 3);
        assert_eq!(out_dict.values().len(), 2);

        // ListView<FixedSizeList<Int32, 0>> with two disjoint spans [0..2) and
        // [4..6) must preserve length cleanly through piecewise concat.
        let lv = GenericListViewArray::<i32>::new(
            Arc::new(Field::new("item", fsl_vals.data_type().clone(), true)),
            ScalarBuffer::from(vec![0i32, 4]),
            ScalarBuffer::from(vec![2i32, 2]),
            fsl_vals,
            None,
        );
        let compacted_lv = super::deep_copy_array_sliced(&lv);
        let out_lv = compacted_lv
            .as_any()
            .downcast_ref::<GenericListViewArray<i32>>()
            .unwrap();
        assert_eq!(out_lv.len(), 2);
        assert_eq!(out_lv.values().len(), 4);
        assert_eq!(out_lv.value_offset(0), 0);
        assert_eq!(out_lv.value_size(0), 2);
        assert_eq!(out_lv.value_offset(1), 2);
        assert_eq!(out_lv.value_size(1), 2);
    }

    #[test]
    fn test_dict_subset_cache_enforces_byte_budget() {
        use arrow_array::types::Int32Type;
        use arrow_array::{ArrayRef, BinaryArray, DictionaryArray};

        // Entry 0 is a large 256 KiB shared entry; entries 1..65 are 16 KiB
        // each (source ~ 1.25 MiB, byte budget = source / 4 ~ 320 KiB).
        // Compacting 64 distinct `[0, r]` subsets (~272 KiB each) must evict so
        // retained subset cache memory stays strictly <= source_bytes / 4.
        const SHARED_BYTES: usize = 256 * 1024;
        const DISTINCT_BYTES: usize = 16 * 1024;
        const DISTINCT_COUNT: usize = 64;

        let mut values: Vec<Vec<u8>> = Vec::with_capacity(DISTINCT_COUNT + 1);
        values.push(vec![0xAAu8; SHARED_BYTES]);
        for i in 1..=DISTINCT_COUNT {
            values.push(vec![i as u8; DISTINCT_BYTES]);
        }
        let dict_vals: ArrayRef = Arc::new(BinaryArray::from_iter_values(values));
        let source_bytes = dict_vals.get_array_memory_size();
        let all_keys = Int32Array::from_iter_values(0..=(DISTINCT_COUNT as i32));
        let full_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int32Type>::try_new(all_keys, Arc::clone(&dict_vals)).unwrap(),
        );
        let full_batch = RecordBatch::try_from_iter([("d", full_dict)]).unwrap();
        let mut dict_cache = super::CompactedDictCache::for_batch(&full_batch, 64 * 1024);

        for r in 1..=DISTINCT_COUNT {
            let chunk_dict = DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![0, r as i32]),
                Arc::clone(&dict_vals),
            )
            .unwrap();
            let out = super::deep_copy_array_sliced_compact_dictionaries(
                &chunk_dict,
                64 * 1024,
                false,
                &mut dict_cache,
            );
            assert_eq!(out.len(), 2);
        }

        let ptr = Arc::as_ptr(&dict_vals) as *const () as usize;
        let entry = dict_cache.full.get(&ptr).unwrap();
        assert!(
            entry.cached_subset_bytes <= source_bytes / 4,
            "subset cache retained {} bytes, exceeding source_bytes / 4 ({})",
            entry.cached_subset_bytes,
            source_bytes / 4
        );
        assert_eq!(
            entry.subset_pass1.len(),
            1,
            "exactly 1 ~272 KiB subset should remain in the ~320 KiB budget, got {}",
            entry.subset_pass1.len()
        );

        // Repeating the last cached subset `[0, DISTINCT_COUNT]` must hit the
        // cache and share its backing buffer zero-copy.
        let repeat_dict = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![0, DISTINCT_COUNT as i32]),
            Arc::clone(&dict_vals),
        )
        .unwrap();
        let repeat_out = super::deep_copy_array_sliced_compact_dictionaries(
            &repeat_dict,
            64 * 1024,
            false,
            &mut dict_cache,
        );
        let repeat_vals = repeat_out
            .as_any()
            .downcast_ref::<DictionaryArray<Int32Type>>()
            .unwrap()
            .values();
        let cached_vals = &dict_cache
            .full
            .get(&ptr)
            .unwrap()
            .subset_pass1
            .get([0u64, DISTINCT_COUNT as u64].as_slice())
            .unwrap()
            .0;
        assert!(Arc::ptr_eq(repeat_vals, cached_vals));
    }
}
