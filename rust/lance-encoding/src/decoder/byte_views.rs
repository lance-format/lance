// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, GenericByteArray, GenericByteViewArray,
    builder::make_view,
    types::{
        BinaryType, BinaryViewType, ByteArrayType, ByteViewType, LargeBinaryType, LargeUtf8Type,
        StringViewType, Utf8Type,
    },
};
use arrow_buffer::{ArrowNativeType, Buffer, NullBuffer, NullBufferBuilder};
use arrow_data::MAX_INLINE_VIEW_LEN;
use arrow_schema::{DataType, Schema, SchemaRef};
use lance_core::{Error, Result};

use super::{DecodePageTask, DecodedArray, StructuralDecodeArrayTask};
use crate::repdef::CompositeRepDefUnraveler;

/// Return the schema for a byte-view read, preserving metadata and nested fields.
/// For example, a top-level LargeUtf8 field becomes Utf8View.
pub fn schema(input: &Schema) -> SchemaRef {
    let fields = input
        .fields()
        .iter()
        .map(|field| {
            let ty = match field.data_type() {
                DataType::Binary | DataType::LargeBinary => DataType::BinaryView,
                DataType::Utf8 | DataType::LargeUtf8 => DataType::Utf8View,
                _ => return field.clone(),
            };
            Arc::new(field.as_ref().clone().with_data_type(ty))
        })
        .collect::<Vec<_>>();
    Arc::new(Schema::new_with_metadata(fields, input.metadata.clone()))
}

#[derive(Debug)]
pub struct ByteViewTask {
    pub tasks: Vec<Box<dyn DecodePageTask>>,
    pub data_type: DataType,
    pub should_validate: bool,
    pub num_rows: u64,
}

impl StructuralDecodeArrayTask for ByteViewTask {
    fn decode(self: Box<Self>) -> Result<DecodedArray> {
        match self.data_type {
            DataType::Binary => self.decode_pages::<BinaryType, BinaryViewType>(),
            DataType::LargeBinary => self.decode_pages::<LargeBinaryType, BinaryViewType>(),
            DataType::Utf8 => self.decode_pages::<Utf8Type, StringViewType>(),
            DataType::LargeUtf8 => self.decode_pages::<LargeUtf8Type, StringViewType>(),
            _ => Err(Error::internal(format!(
                "Cannot decode {} as a byte view",
                self.data_type
            ))),
        }
    }
}

impl ByteViewTask {
    fn decode_pages<T: ByteArrayType, V: ByteViewType<Native = T::Native>>(
        self,
    ) -> Result<DecodedArray> {
        let mut pages = Vec::with_capacity(self.tasks.len());
        let mut unravelers = Vec::with_capacity(self.tasks.len());
        for task in self.tasks {
            let page = task.decode()?;
            // Reuse the page's offset and UTF-8 validation. Never concatenate
            // offsets or payloads across pages for a view projection.
            let data = page
                .data
                .into_arrow(self.data_type.clone(), self.should_validate)?;
            pages.push(GenericByteArray::<T>::from(data));
            unravelers.push(page.repdef);
        }
        let rows = usize::try_from(self.num_rows).map_err(|_| {
            Error::not_supported(format!(
                "Byte view row count {} exceeds usize",
                self.num_rows
            ))
        })?;
        let mut repdef = CompositeRepDefUnraveler::new(unravelers);
        let validity = repdef.unravel_validity(rows)?;
        let values = pages.iter().map(|p| p.len()).sum::<usize>();
        let validity_len = validity.as_ref().map_or(rows, NullBuffer::len);
        if values != rows || validity_len != rows {
            return Err(Error::corrupt_file_named(
                "byte_view",
                format!(
                    "Expected {rows} rows, decoded {values} values and {validity_len} validity bits"
                ),
            ));
        }
        let array = views::<T, V>(pages, rows, validity)?;
        Ok(DecodedArray {
            data_size: array.get_buffer_memory_size() as u64,
            array,
            repdef,
        })
    }
}

fn check_length(len: usize) -> Result<()> {
    if len >= u32::MAX as usize {
        return Err(Error::not_supported(format!(
            "Arrow byte view value length {len} must be less than {}",
            u32::MAX
        )));
    }
    Ok(())
}

fn append_non_null_page<T: ByteArrayType>(
    offsets: &[T::Offset],
    values: Buffer,
    descriptors: &mut Vec<u128>,
    buffers: &mut Vec<Buffer>,
) -> Result<()> {
    if offsets.len() <= 1 {
        return Ok(());
    }
    let mut referenced = 0usize;
    let mut prev = offsets[0].as_usize();
    for &next in &offsets[1..] {
        let next = next.as_usize();
        let len = next - prev;
        check_length(len)?;
        if len > MAX_INLINE_VIEW_LEN as usize {
            referenced += len;
        }
        prev = next;
    }
    // A foreign buffer can hide a larger allocation. Retain only uniquely
    // owned pages with at least half of their capacity referenced externally.
    let (values, retain) = if referenced > 0
        && referenced >= values.capacity().div_ceil(2)
        && values.len() < u32::MAX as usize
    {
        match values.into_mutable() {
            Ok(owned) => (Buffer::from(owned), true),
            Err(values) => (values, false),
        }
    } else {
        (values, false)
    };
    let raw = values.as_slice();
    if retain {
        let block = u32::try_from(buffers.len())
            .map_err(|_| Error::not_supported("Too many Arrow byte view buffers"))?;
        let mut prev = offsets[0].as_usize();
        for &next in &offsets[1..] {
            let next = next.as_usize();
            let bytes = &raw[prev..next];
            descriptors.push(make_view(bytes, block, prev as u32));
            prev = next;
        }
        buffers.push(values);
    } else {
        let mut copied = if referenced < u32::MAX as usize {
            Vec::with_capacity(referenced)
        } else {
            Vec::new()
        };
        let mut block = u32::try_from(buffers.len())
            .map_err(|_| Error::not_supported("Too many Arrow byte view buffers"))?;
        let mut prev = offsets[0].as_usize();
        for &next in &offsets[1..] {
            let next = next.as_usize();
            let bytes = &raw[prev..next];
            let offset = if bytes.len() <= MAX_INLINE_VIEW_LEN as usize {
                0
            } else {
                if copied.len().saturating_add(bytes.len()) >= u32::MAX as usize {
                    buffers.push(Buffer::from_vec(std::mem::take(&mut copied)));
                    block = u32::try_from(buffers.len())
                        .map_err(|_| Error::not_supported("Too many Arrow byte view buffers"))?;
                }
                let offset = copied.len();
                copied.extend_from_slice(bytes);
                offset
            };
            descriptors.push(make_view(bytes, block, offset as u32));
            prev = next;
        }
        if !copied.is_empty() {
            buffers.push(Buffer::from_vec(copied));
        }
    }
    Ok(())
}

fn views<T: ByteArrayType, V: ByteViewType<Native = T::Native>>(
    pages: Vec<GenericByteArray<T>>,
    rows: usize,
    validity: Option<NullBuffer>,
) -> Result<ArrayRef> {
    let validity = validity.filter(|n| n.null_count() > 0);
    let mut descriptors = Vec::with_capacity(rows);
    let mut buffers = Vec::with_capacity(pages.len());
    let mut nulls = NullBufferBuilder::new(rows);
    for page in pages {
        let base = descriptors.len();
        let (offsets, values, page_nulls) = page.into_parts();
        let page_nulls = page_nulls.filter(|n| n.null_count() > 0);
        if validity.is_none() && page_nulls.is_none() {
            let page_rows = offsets.len() - 1;
            append_non_null_page::<T>(offsets.as_ref(), values, &mut descriptors, &mut buffers)?;
            nulls.append_n_non_nulls(page_rows);
            continue;
        }
        let ranges = offsets.windows(2).enumerate().map(|(i, pair)| {
            let valid = !validity.as_ref().is_some_and(|n| n.is_null(base + i))
                && !page_nulls.as_ref().is_some_and(|n| n.is_null(i));
            valid.then(|| pair[0].as_usize()..pair[1].as_usize())
        });
        let mut referenced = 0;
        for range in ranges.clone().flatten() {
            check_length(range.len())?;
            if range.len() > MAX_INLINE_VIEW_LEN as usize {
                referenced += range.len();
            }
        }
        // A foreign buffer can hide a larger allocation. Retain only uniquely
        // owned pages with at least half of their capacity referenced externally.
        let (values, retain) = if referenced > 0
            && referenced >= values.capacity().div_ceil(2)
            && values.len() < u32::MAX as usize
        {
            match values.into_mutable() {
                Ok(owned) => (Buffer::from(owned), true),
                Err(values) => (values, false),
            }
        } else {
            (values, false)
        };
        let mut copied = if !retain && referenced < u32::MAX as usize {
            Vec::with_capacity(referenced)
        } else {
            Vec::new()
        };
        for range in ranges {
            let Some(range) = range else {
                nulls.append_null();
                descriptors.push(0);
                continue;
            };
            nulls.append_non_null();
            let bytes = &values[range.clone()];
            let offset = if bytes.len() <= MAX_INLINE_VIEW_LEN as usize {
                0
            } else if retain {
                range.start
            } else {
                if copied.len().saturating_add(bytes.len()) >= u32::MAX as usize {
                    buffers.push(Buffer::from_vec(std::mem::take(&mut copied)));
                }
                let offset = copied.len();
                copied.extend_from_slice(bytes);
                offset
            };
            let block = u32::try_from(buffers.len())
                .map_err(|_| Error::not_supported("Too many Arrow byte view buffers"))?;
            descriptors.push(make_view(bytes, block, offset as u32));
        }
        if retain {
            buffers.push(values);
        } else if !copied.is_empty() {
            buffers.push(Buffer::from_vec(copied));
        }
    }
    // SAFETY: each non-inline descriptor references the same validated bytes
    // at its page offset or their copy in the current block. Each length and
    // offset fits u32 and one validity bit was appended per descriptor.
    Ok(Arc::new(unsafe {
        GenericByteViewArray::<V>::new_unchecked(descriptors.into(), buffers, nulls.finish())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{StringArray, cast::AsArray};
    use arrow_buffer::OffsetBuffer;
    use bytes::Bytes;

    #[test]
    fn view_length_boundary() {
        let limit = u32::MAX as usize;
        assert!(check_length(limit - 1).is_ok());
        assert!(check_length(limit).is_err());
        assert!(check_length(usize::MAX).is_err());
    }

    #[test]
    fn dense_views_keep_payload_and_charge_capacity() {
        let value = "x".repeat(96);
        let mut bytes = Vec::with_capacity(128);
        bytes.extend_from_slice(value.as_bytes());
        let ptr = bytes.as_ptr();
        let input = StringArray::new(OffsetBuffer::from_lengths([96]), bytes.into(), None);
        let output = views::<Utf8Type, StringViewType>(vec![input], 1, None).unwrap();
        let views = output.as_string_view();
        assert_eq!(views.value(0), value);
        assert_eq!(views.data_buffers()[0].as_ptr(), ptr);
        assert_eq!(
            views.get_buffer_memory_size(),
            views.views().inner().capacity() + 128
        );
    }

    #[test]
    fn foreign_slice_cannot_hide_a_large_page() {
        let page = Bytes::from(vec![b'q'; 64 * 1024]);
        let bytes = Buffer::from(page.slice(..20));
        let input = StringArray::new(OffsetBuffer::from_lengths([20]), bytes, None);
        let output = views::<Utf8Type, StringViewType>(vec![input], 1, None).unwrap();
        assert!(page.is_unique());
        assert_eq!(output.as_string_view().value(0), "q".repeat(20));
    }

    #[test]
    fn sparse_views_detach_payload_and_validity() {
        let large = "x".repeat(64 * 1024);
        let selected = "long enough for a view";
        let input = StringArray::from(vec![Some(large.as_str()), Some(selected), None, Some("")]);
        let slice = input.slice(1, 3);
        drop(input);
        // This page has no slice offset or other owners. Only capacity
        // distinguishes the allocation from a compact output buffer.
        let mut bytes = Vec::with_capacity(64 * 1024);
        bytes.extend_from_slice(selected.as_bytes());
        let prefix = StringArray::new(
            OffsetBuffer::from_lengths([selected.len()]),
            bytes.into(),
            None,
        );
        let output = views::<Utf8Type, StringViewType>(vec![slice, prefix], 4, None).unwrap();
        let views = output.as_string_view();
        assert_eq!(
            views.iter().collect::<Vec<_>>(),
            [Some(selected), None, Some(""), Some(selected)]
        );
        assert!(views.get_buffer_memory_size() < 1024);
    }

    fn views_reference<T: ByteArrayType, V: ByteViewType<Native = T::Native>>(
        pages: Vec<GenericByteArray<T>>,
        rows: usize,
        validity: Option<NullBuffer>,
    ) -> Result<ArrayRef> {
        let mut descriptors = Vec::with_capacity(rows);
        let mut buffers = Vec::with_capacity(pages.len());
        let mut nulls = NullBufferBuilder::new(rows);
        for page in pages {
            let base = descriptors.len();
            let (offsets, values, page_nulls) = page.into_parts();
            let ranges = offsets.windows(2).enumerate().map(|(i, pair)| {
                let valid = !validity.as_ref().is_some_and(|n| n.is_null(base + i))
                    && !page_nulls.as_ref().is_some_and(|n| n.is_null(i));
                valid.then(|| pair[0].as_usize()..pair[1].as_usize())
            });
            let mut referenced = 0;
            for range in ranges.clone().flatten() {
                check_length(range.len())?;
                if range.len() > MAX_INLINE_VIEW_LEN as usize {
                    referenced += range.len();
                }
            }
            let (values, retain) = if referenced > 0
                && referenced >= values.capacity().div_ceil(2)
                && values.len() < u32::MAX as usize
            {
                match values.into_mutable() {
                    Ok(owned) => (Buffer::from(owned), true),
                    Err(values) => (values, false),
                }
            } else {
                (values, false)
            };
            let mut copied = if !retain && referenced < u32::MAX as usize {
                Vec::with_capacity(referenced)
            } else {
                Vec::new()
            };
            for range in ranges {
                let Some(range) = range else {
                    nulls.append_null();
                    descriptors.push(0);
                    continue;
                };
                nulls.append_non_null();
                let bytes = &values[range.clone()];
                let offset = if bytes.len() <= MAX_INLINE_VIEW_LEN as usize {
                    0
                } else if retain {
                    range.start
                } else {
                    if copied.len().saturating_add(bytes.len()) >= u32::MAX as usize {
                        buffers.push(Buffer::from_vec(std::mem::take(&mut copied)));
                    }
                    let offset = copied.len();
                    copied.extend_from_slice(bytes);
                    offset
                };
                let block = u32::try_from(buffers.len())
                    .map_err(|_| Error::not_supported("Too many Arrow byte view buffers"))?;
                descriptors.push(make_view(bytes, block, offset as u32));
            }
            if retain {
                buffers.push(values);
            } else if !copied.is_empty() {
                buffers.push(Buffer::from_vec(copied));
            }
        }
        // SAFETY: All views are created by `make_view` from valid `GenericByteArray<T>` elements,
        // referencing valid bounds inside `buffers` (or inlined), and the null buffer matches `descriptors`.
        Ok(Arc::new(unsafe {
            GenericByteViewArray::<V>::new_unchecked(descriptors.into(), buffers, nulls.finish())
        }))
    }

    fn assert_matches_reference<T: ByteArrayType, V: ByteViewType<Native = T::Native>>(
        pages: Vec<GenericByteArray<T>>,
        rows: usize,
        validity: Option<NullBuffer>,
    ) {
        // Hold `pages` alive for both calls so both observe the same buffer
        // refcount semantics (`retain=false`), ensuring identical descriptors.
        let actual = views::<T, V>(pages.clone(), rows, validity.clone()).unwrap();
        let expected = views_reference::<T, V>(pages.clone(), rows, validity).unwrap();
        drop(pages);
        assert_eq!(actual.as_ref(), expected.as_ref());
        assert_eq!(actual.nulls().is_none(), expected.nulls().is_none());
        assert_eq!(actual.nulls(), expected.nulls());
        let actual_v = actual
            .as_any()
            .downcast_ref::<GenericByteViewArray<V>>()
            .unwrap();
        let expected_v = expected
            .as_any()
            .downcast_ref::<GenericByteViewArray<V>>()
            .unwrap();
        assert_eq!(actual_v.views().as_ref(), expected_v.views().as_ref());
        assert_eq!(
            actual_v.data_buffers().len(),
            expected_v.data_buffers().len()
        );
    }

    fn owned_string_array(values: Vec<&str>, nulls: Option<NullBuffer>) -> StringArray {
        let mut offsets = Vec::with_capacity(values.len() + 1);
        offsets.push(0i32);
        let mut data = Vec::new();
        for s in values {
            data.extend_from_slice(s.as_bytes());
            offsets.push(data.len() as i32);
        }
        StringArray::new(
            OffsetBuffer::new(offsets.into()),
            Buffer::from_vec(data),
            nulls,
        )
    }

    #[test]
    fn nonnull_fastpath_empty_inputs() {
        assert_matches_reference::<Utf8Type, StringViewType>(vec![], 0, None);
        assert_matches_reference::<Utf8Type, StringViewType>(
            vec![],
            0,
            Some(NullBuffer::new_valid(0)),
        );
        let empty_page = owned_string_array(vec![], None);
        assert_matches_reference::<Utf8Type, StringViewType>(vec![empty_page], 0, None);
        let empty_with_valid = owned_string_array(vec![], Some(NullBuffer::new_valid(0)));
        assert_matches_reference::<Utf8Type, StringViewType>(
            vec![empty_with_valid],
            0,
            Some(NullBuffer::new_valid(0)),
        );
    }

    #[test]
    fn nonnull_fastpath_inline_out_of_line_and_mixed() {
        let inline_vals = vec!["", "a", "twelve_bytes"];
        let long_vals = vec![
            "thirteen_byte",
            "a much longer out-of-line utf8 string value",
            "another_long_payload_exceeding_inline_cap",
        ];
        let mixed_vals = vec![
            "",
            "short",
            "exactly_12_b",
            "thirteen_char",
            "very long string that must live in a data buffer",
            "hi",
        ];

        for vals in [inline_vals, long_vals, mixed_vals] {
            let n = vals.len();
            // retain=false path (shared buffer via clone)
            let shared = owned_string_array(vals.clone(), None);
            assert_matches_reference::<Utf8Type, StringViewType>(vec![shared], n, None);

            // Some(all-valid) validity and page_nulls
            let all_valid = NullBuffer::new_valid(n);
            let with_all_valid_page = owned_string_array(vals, Some(all_valid.clone()));
            assert_matches_reference::<Utf8Type, StringViewType>(
                vec![with_all_valid_page],
                n,
                Some(all_valid),
            );
        }
    }

    #[test]
    fn nonnull_fastpath_retain_preserves_buffer_pointer() {
        let vals = vec![
            "first_long_string_value_retained",
            "second_long_string_value_retained",
            "tiny",
        ];
        let owned = owned_string_array(vals.clone(), None);
        let ptr = owned.values().as_ptr();
        let out = views::<Utf8Type, StringViewType>(vec![owned], vals.len(), None).unwrap();
        let sv = out.as_string_view();
        assert!(sv.nulls().is_none());
        assert_eq!(sv.data_buffers().len(), 1);
        assert_eq!(sv.data_buffers()[0].as_ptr(), ptr);
        assert_eq!(
            sv.iter().collect::<Vec<_>>(),
            vals.into_iter().map(Some).collect::<Vec<_>>()
        );
    }

    #[test]
    fn nonnull_fastpath_multi_page_and_mixed_nullability() {
        let p0 = owned_string_array(vec!["alpha", "beta_long_string_value"], None);
        let p1 = owned_string_array(
            vec!["gamma", "delta_long_string_value"],
            Some(NullBuffer::from(vec![true, false])),
        );
        let p2 = owned_string_array(vec!["eps", "zeta_long_string_value"], None);
        let total = p0.len() + p1.len() + p2.len();

        // non-null + nullable + non-null
        assert_matches_reference::<Utf8Type, StringViewType>(
            vec![p0.clone(), p1.clone(), p2.clone()],
            total,
            None,
        );
        // nullable + non-null
        assert_matches_reference::<Utf8Type, StringViewType>(
            vec![p1.clone(), p2.clone()],
            p1.len() + p2.len(),
            None,
        );
        // non-null + non-null with batch validity nulls in second page
        let validity = NullBuffer::from(vec![true, true, false, true]);
        assert_matches_reference::<Utf8Type, StringViewType>(
            vec![p0.clone(), p2.clone()],
            p0.len() + p2.len(),
            Some(validity),
        );
        // non-null + all-valid page_nulls + nullable page
        let p_all_valid = owned_string_array(
            vec!["ok1", "ok2_long_string_value"],
            Some(NullBuffer::new_valid(2)),
        );
        assert_matches_reference::<Utf8Type, StringViewType>(
            vec![p0, p_all_valid, p1, p2],
            8,
            None,
        );
    }

    #[test]
    fn nonnull_fastpath_sliced_buffers_and_null_bitmaps() {
        // Sliced validity buffer: prefix has a null, slice itself is all-valid.
        let full_validity = NullBuffer::from(vec![false, true, true, true, false]);
        let all_valid_slice = full_validity.slice(1, 3);
        let nullable_slice = full_validity.slice(0, 3);

        let base = owned_string_array(
            vec![
                "skip_this_long_string_value",
                "keep_short",
                "keep_this_long_string_value_one",
                "keep_this_long_string_value_two",
                "tail_long_string_value",
            ],
            None,
        );
        let sliced_page = base.slice(1, 3);

        assert_matches_reference::<Utf8Type, StringViewType>(
            vec![sliced_page.clone()],
            3,
            Some(all_valid_slice),
        );
        assert_matches_reference::<Utf8Type, StringViewType>(
            vec![sliced_page],
            3,
            Some(nullable_slice),
        );

        // Sliced page_nulls with non-zero offset (all-valid window vs window with nulls).
        let base_nullable = owned_string_array(
            vec![
                "drop_null_long_value",
                "valid_short",
                "valid_long_string_value_123",
                "valid_long_string_value_456",
                "end_null_long_value",
            ],
            Some(full_validity),
        );
        assert_matches_reference::<Utf8Type, StringViewType>(
            vec![base_nullable.slice(1, 3)],
            3,
            None,
        );
        assert_matches_reference::<Utf8Type, StringViewType>(
            vec![base_nullable.slice(0, 3)],
            3,
            None,
        );
    }

    #[test]
    fn nonnull_fastpath_binary_and_large_types() {
        use arrow_array::{BinaryArray, LargeBinaryArray, LargeStringArray};

        let bin = BinaryArray::from(vec![
            b"short".as_slice(),
            b"longer_than_twelve_bytes_payload".as_slice(),
        ]);
        assert_matches_reference::<BinaryType, BinaryViewType>(vec![bin], 2, None);

        let large_bin = LargeBinaryArray::from(vec![
            b"tiny".as_slice(),
            b"large_binary_payload_exceeding_inline".as_slice(),
        ]);
        assert_matches_reference::<LargeBinaryType, BinaryViewType>(vec![large_bin], 2, None);

        let large_str =
            LargeStringArray::from(vec!["inline", "large_utf8_payload_exceeding_inline_len"]);
        assert_matches_reference::<LargeUtf8Type, StringViewType>(vec![large_str], 2, None);
    }
}
