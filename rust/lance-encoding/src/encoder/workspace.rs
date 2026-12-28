// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{
    Array, BinaryViewArray, FixedSizeListArray, LargeListArray, ListArray, StringViewArray,
    StructArray,
};
use arrow_data::ByteView;
use arrow_schema::DataType;
use lance_core::{Error, Result, datatypes::Field};

/// Validate a field for the bounded structural encoding profile.
///
/// A bounded writer uses built-in raw value codecs with structural levels,
/// constant pages and default page framing. Custom codec and layout controls
/// require a separate workspace bound.
///
/// ```
/// use arrow_schema::DataType;
/// use lance_core::datatypes::Field;
/// use lance_encoding::encoder::validate_bounded_field;
/// let field = Field::new_arrow("value", DataType::Int32, true)?;
/// validate_bounded_field(&field)?;
/// # Ok::<(), lance_core::Error>(())
/// ```
pub fn validate_bounded_field(field: &Field) -> Result<()> {
    let logical = &field.logical_type;
    let supported = if logical.is_list() || logical.is_large_list() {
        field.children.len() == 1
    } else if logical.is_struct() {
        !field.children.is_empty()
    } else if logical.is_map() || logical.is_fixed_size_list_struct() {
        false
    } else {
        match field.data_type() {
            DataType::Null
            | DataType::Boolean
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::Utf8
            | DataType::LargeUtf8 => true,
            DataType::FixedSizeBinary(width) => width > 0,
            DataType::FixedSizeList(child, width) => {
                width > 0
                    && (child.data_type().primitive_width().is_some()
                        || matches!(
                            child.data_type(),
                            DataType::Boolean | DataType::FixedSizeBinary(_)
                        ))
            }
            other => other.primitive_width().is_some(),
        }
    };
    if !supported
        || field.is_blob()
        || field.metadata.keys().any(|key| {
            key.starts_with("lance-encoding:")
                || key == crate::constants::PACKED_STRUCT_LEGACY_META_KEY
        })
    {
        return Err(Error::not_supported(format!(
            "bounded structural encoding has no workspace bound for field '{}' ({logical}) with its encoding options",
            field.name
        )));
    }
    for child in &field.children {
        validate_bounded_field(child)?;
    }
    Ok(())
}

/// Bound a validated array's retained input and structural encoding workspace
/// in bytes, including concurrent intermediate buffers and task bookkeeping.
///
/// ```
/// use arrow_array::Int32Array;
/// use lance_encoding::encoder::bounded_array_workspace;
/// let array = Int32Array::from(vec![1, 2, 3]);
/// assert!(bounded_array_workspace(&array)? >= 12);
/// # Ok::<(), lance_core::Error>(())
/// ```
pub fn bounded_array_workspace(array: &dyn Array) -> Result<usize> {
    let overflow = || Error::invalid_input("structural encoding workspace byte count overflow");
    let mut bytes = array
        .get_array_memory_size()
        .checked_mul(16)
        .ok_or_else(overflow)?;
    // Price offsets, validity, selections, repetition/definition levels and
    // chunk indices by slots, including all-null and empty list containers.
    // These allocations can exceed the physical payload by orders of magnitude.
    bytes = bytes
        .checked_add(slot_workspace(array, array.len(), 1)?)
        .ok_or_else(overflow)?;
    Ok(bytes)
}

fn slot_workspace(array: &dyn Array, parent_slots: usize, depth: usize) -> Result<usize> {
    let overflow = || Error::invalid_input("structural encoding slot count overflow");
    let slots = parent_slots.checked_add(array.len()).ok_or_else(overflow)?;
    let own = slots
        .checked_mul(depth)
        .and_then(|slots| slots.checked_mul(128))
        .and_then(|bytes| bytes.checked_add(32 * 1024))
        .ok_or_else(overflow)?;
    let array = array.as_any();
    let views = array
        .downcast_ref::<StringViewArray>()
        .map(|array| array.views())
        .or_else(|| {
            array
                .downcast_ref::<BinaryViewArray>()
                .map(|array| array.views())
        });
    if let Some(views) = views {
        return own.checked_add(view_workspace(views)?).ok_or_else(overflow);
    }

    let child = if let Some(list) = array.downcast_ref::<ListArray>() {
        list.values()
    } else if let Some(list) = array.downcast_ref::<LargeListArray>() {
        list.values()
    } else if let Some(list) = array.downcast_ref::<FixedSizeListArray>() {
        list.values()
    } else if let Some(record) = array.downcast_ref::<StructArray>() {
        return record.columns().iter().try_fold(own, |bytes, child| {
            bytes
                .checked_add(slot_workspace(child.as_ref(), slots, depth + 1)?)
                .ok_or_else(overflow)
        });
    } else {
        return Ok(own);
    };
    own.checked_add(slot_workspace(child.as_ref(), slots, depth + 1)?)
        .ok_or_else(overflow)
}

fn view_workspace(views: &[u128]) -> Result<usize> {
    let overflow =
        || Error::invalid_input("Arrow view materialization workspace byte count overflow");
    // Arrow's cast preallocates from every descriptor, and a view can refer
    // to the same input bytes any number of times.
    let values = views.iter().try_fold(0usize, |total, view| {
        total
            .checked_add(ByteView::from(*view).length as usize)
            .ok_or_else(overflow)
    })?;
    if values > i32::MAX as usize {
        return Err(Error::invalid_input(format!(
            "Arrow view values need {values} bytes, exceeding the 32-bit offset layout"
        )));
    }
    let offsets = views
        .len()
        .checked_add(1)
        .and_then(|len| len.checked_mul(size_of::<i32>()))
        .ok_or_else(overflow)?;
    if offsets > isize::MAX as usize {
        return Err(Error::invalid_input(format!(
            "Arrow view offsets need {offsets} bytes, exceeding the maximum buffer size"
        )));
    }
    // Price the materialized array and concurrent copies made from it by the
    // same factor as the offset-based input path. Retained views are charged
    // separately by the caller.
    values
        .checked_add(offsets)
        .and_then(|bytes| bytes.checked_add(views.len().div_ceil(8)))
        .and_then(|bytes| bytes.checked_mul(16))
        .ok_or_else(overflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::builder::StringViewBuilder;

    #[test]
    fn workspace_counts_repeated_view_payloads() {
        let mut builder = StringViewBuilder::new();
        let block = builder.append_block(vec![b'a'; 8192].into());
        for _ in 0..256 {
            builder.try_append_view(block, 0, 8192).unwrap();
        }
        let array = builder.finish();
        assert!(array.get_array_memory_size() < 32 * 1024);
        assert!(bounded_array_workspace(&array).unwrap() >= 256 * 8192 * 16);
    }

    #[test]
    fn workspace_refuses_view_offset_overflow() {
        let views = [u128::from(i32::MAX as u32), 1];
        let error = view_workspace(&views).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("exceeding the 32-bit offset layout")
        );
    }
}
