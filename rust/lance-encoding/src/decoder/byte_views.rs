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

fn views<T: ByteArrayType, V: ByteViewType<Native = T::Native>>(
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
}
