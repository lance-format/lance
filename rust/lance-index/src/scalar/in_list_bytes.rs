// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{Array, cast::AsArray, downcast_dictionary_array};
use arrow_schema::DataType;
use datafusion_common::ScalarValue;

/// Resolve each dictionary key to its value, retaining the underlying array
/// and offset so neither variable-width values nor dictionary scalars are copied.
pub(super) fn dictionary_value_at(values: &dyn Array, row: usize) -> Option<(&dyn Array, usize)> {
    downcast_dictionary_array!(
        values => { dictionary_value_at(values.values().as_ref(), values.key(row)?) }
        _ => values.is_valid(row).then_some((values, row)),
    )
}

/// Byte-like keys can be compared in place. Extracting a ScalarValue from
/// these arrays would copy every string or byte buffer on every lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum BorrowedBytes<'a> {
    String(&'a str),
    Binary(&'a [u8]),
    FixedSizeBinary(&'a [u8]),
}

impl<'a> BorrowedBytes<'a> {
    /// The caller has checked that the element is valid.
    pub(super) fn from_array(values: &'a dyn Array, row: usize) -> Option<Self> {
        match values.data_type() {
            DataType::Dictionary(_, _) => {
                let (dictionary, key) = dictionary_value_at(values, row)?;
                Self::from_array(dictionary, key)
            }
            DataType::Utf8 => Some(Self::String(values.as_string::<i32>().value(row))),
            DataType::LargeUtf8 => Some(Self::String(values.as_string::<i64>().value(row))),
            DataType::Utf8View => Some(Self::String(values.as_string_view().value(row))),
            DataType::Binary => Some(Self::Binary(values.as_binary::<i32>().value(row))),
            DataType::LargeBinary => Some(Self::Binary(values.as_binary::<i64>().value(row))),
            DataType::BinaryView => Some(Self::Binary(values.as_binary_view().value(row))),
            DataType::FixedSizeBinary(_) => Some(Self::FixedSizeBinary(
                values.as_fixed_size_binary().value(row),
            )),
            _ => None,
        }
    }

    pub(super) fn from_scalar(value: &'a ScalarValue) -> Option<Self> {
        match value {
            ScalarValue::Utf8(Some(s))
            | ScalarValue::LargeUtf8(Some(s))
            | ScalarValue::Utf8View(Some(s)) => Some(Self::String(s)),
            ScalarValue::Binary(Some(b))
            | ScalarValue::LargeBinary(Some(b))
            | ScalarValue::BinaryView(Some(b)) => Some(Self::Binary(b)),
            ScalarValue::FixedSizeBinary(_, Some(b)) => Some(Self::FixedSizeBinary(b)),
            ScalarValue::Dictionary(_, value) => Self::from_scalar(value),
            _ => None,
        }
    }
}
