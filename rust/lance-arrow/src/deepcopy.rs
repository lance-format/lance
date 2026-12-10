// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{BinaryType, ByteArrayType, LargeBinaryType, LargeUtf8Type, Utf8Type};
use arrow_array::{Array, GenericByteArray, RecordBatch, make_array};
use arrow_buffer::{
    ArrowNativeType, BooleanBuffer, BooleanBufferBuilder, Buffer, MutableBuffer, NullBuffer,
    OffsetBuffer, ScalarBuffer,
};
use arrow_data::{ArrayData, ArrayDataBuilder, transform::MutableArrayData};
use arrow_schema::{DataType, UnionMode};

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
    let data_type = data.data_type().clone();
    let len = data.len();
    let nulls = deep_copy_nulls(data.nulls());
    let offset = data.offset();
    let buffers = data
        .buffers()
        .iter()
        .map(deep_copy_buffer)
        .collect::<Vec<_>>();
    let child_data = data
        .child_data()
        .iter()
        .map(deep_copy_array_data)
        .collect::<Vec<_>>();
    // SAFETY: `build_unchecked` inherits `ArrayData::new_unchecked`'s contract —
    // `(data_type, len, offset, nulls, buffers, child_data)` must form a valid
    // Arrow array. This call reproduces `data` structurally: `data_type`, `len`,
    // and `offset` are forwarded unchanged; each buffer is replaced by a byte-
    // identical copy of its offset-applied `as_slice()` view (the output buffer
    // is `MutableBuffer`-allocated, at least as aligned as the source); `nulls`
    // is deep-copied with the same bit offset/length and unset-bit count (see
    // `deep_copy_nulls`); `child_data` is recursively cloned with the same
    // guarantee. Every value-level invariant the source upheld — UTF-8 validity,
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

pub fn deep_copy_batch(batch: &RecordBatch) -> crate::Result<RecordBatch> {
    let arrays = batch
        .columns()
        .iter()
        .map(|array| deep_copy_array(array))
        .collect::<Vec<_>>();
    RecordBatch::try_new(batch.schema(), arrays)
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
        _ => {}
    }
    let data = array.to_data();
    let data = deep_copy_array_data_sliced(&data);
    make_array(data)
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
    let nulls = array
        .nulls()
        .filter(|nulls| nulls.null_count() > 0)
        .map(|nulls| {
            let mut buffer = BooleanBufferBuilder::new_from_buffer(
                MutableBuffer::from_len_zeroed(nulls.len().div_ceil(8)),
                0,
            );
            buffer.append_buffer(nulls.inner());
            // SAFETY: append_buffer preserves the validity bits, length, and null count.
            unsafe { NullBuffer::new_unchecked(buffer.finish(), nulls.null_count()) }
        });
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
}
