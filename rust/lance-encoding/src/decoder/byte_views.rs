// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, GenericByteArray, GenericByteViewArray, RecordBatch,
    builder::GenericByteViewBuilder,
    types::{
        BinaryType, BinaryViewType, ByteArrayType, ByteViewType, LargeBinaryType, LargeUtf8Type,
        StringViewType, Utf8Type,
    },
};
use arrow_data::MAX_INLINE_VIEW_LEN;
use arrow_schema::{DataType, Schema, SchemaRef};
use lance_core::Result;
use num_traits::ToPrimitive;

pub(super) fn schema(input: &Schema) -> SchemaRef {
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

pub(super) fn project(batch: RecordBatch, schema: SchemaRef) -> Result<RecordBatch> {
    let (_, columns, _) = batch.into_parts();
    let columns = columns
        .into_iter()
        .map(|column| match column.data_type() {
            DataType::Binary => view::<BinaryType, BinaryViewType>(column),
            DataType::LargeBinary => view::<LargeBinaryType, BinaryViewType>(column),
            DataType::Utf8 => view::<Utf8Type, StringViewType>(column),
            DataType::LargeUtf8 => view::<LargeUtf8Type, StringViewType>(column),
            _ => Ok(column),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(schema, columns)?)
}

fn view<T, V>(column: ArrayRef) -> Result<ArrayRef>
where
    T: ByteArrayType,
    T::Offset: ToPrimitive,
    V: ByteViewType<Native = T::Native>,
{
    let array = column
        .as_any()
        .downcast_ref::<GenericByteArray<T>>()
        .unwrap()
        .clone();
    drop(column);
    // Arrow's From conversion attaches the entire values allocation, even for
    // inline values. Only retain it when out-of-line values use at least half
    // the capacity. into_mutable also rejects shared and foreign allocations
    // whose visible length may hide a much larger page.
    let referenced = array
        .iter()
        .flatten()
        .map(|value| {
            let bytes: &[u8] = value.as_ref();
            bytes.len()
        })
        .filter(|&len| len > MAX_INLINE_VIEW_LEN as usize)
        .sum::<usize>();
    let array = if referenced > 0
        && referenced >= array.values().capacity().div_ceil(2)
        && array.values().len() < u32::MAX as usize
    {
        let (offsets, values, nulls) = array.into_parts();
        let (values, owned) = match values.into_mutable() {
            Ok(buffer) => (buffer.into(), true),
            Err(buffer) => (buffer, false),
        };
        // SAFETY: the offsets, values and validity are unchanged from the input.
        let array = unsafe { GenericByteArray::<T>::new_unchecked(offsets, values, nulls) };
        if owned {
            return Ok(Arc::new(GenericByteViewArray::<V>::from(&array)));
        }
        array
    } else {
        array
    };
    let mut builder = GenericByteViewBuilder::<V>::with_capacity(array.len());
    for value in array.iter() {
        match value {
            Some(value) => builder.try_append_value(value)?,
            None => builder.append_null(),
        }
    }
    let mut views = builder.finish();
    views.shrink_to_fit();
    Ok(Arc::new(views))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{StringArray, cast::AsArray};
    use arrow_buffer::{Buffer, OffsetBuffer};
    use bytes::Bytes;

    #[test]
    fn dense_views_keep_payload_and_charge_capacity() {
        let value = "x".repeat(96);
        let mut bytes = Vec::with_capacity(128);
        bytes.extend_from_slice(value.as_bytes());
        let ptr = bytes.as_ptr();
        let input = StringArray::new(OffsetBuffer::from_lengths([96]), bytes.into(), None);
        let output = view::<Utf8Type, StringViewType>(Arc::new(input)).unwrap();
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
        let output = view::<Utf8Type, StringViewType>(Arc::new(input)).unwrap();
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
        let output = view::<Utf8Type, StringViewType>(Arc::new(slice)).unwrap();
        let views = output.as_string_view();
        assert_eq!(
            views.iter().collect::<Vec<_>>(),
            [Some(selected), None, Some("")]
        );
        assert!(views.get_buffer_memory_size() < 1024);
    }
}
