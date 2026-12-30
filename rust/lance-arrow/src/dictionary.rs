// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Trimming dictionaries that hold more entries than their keys address.
//!
//! An `Int8` key addresses 128 entries, yet an array with 130 is valid as long as no key
//! points past its end. Casting a slice or a filter result to narrower keys makes one.
//! Arrow cannot rebuild such an array: `MutableArrayData::new` panics on it, and so do the
//! `concat`, `filter`, `take` and `interleave` calls that go through it.

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, make_array};
use arrow_data::ArrayData;
use arrow_schema::DataType;

/// The number of entries `key_type` addresses, or `None` when a dictionary in memory cannot
/// hold more than that, or the type is not a dictionary key type.
fn addressable_entries(key_type: &DataType) -> Option<u64> {
    let bits = match key_type {
        DataType::Int8 => 7,
        DataType::UInt8 => 8,
        DataType::Int16 => 15,
        DataType::UInt16 => 16,
        DataType::Int32 => 31,
        DataType::UInt32 => 32,
        _ => return None,
    };
    Some(1 << bits)
}

/// The entries of `values` that keys of `key_type` address.
///
/// Returns `values` as it is unless it holds more entries than that. No key can point at the
/// entries dropped here. This is a slice, so nothing is copied.
pub fn addressable_dictionary_values(key_type: &DataType, values: ArrayData) -> ArrayData {
    match addressable_entries(key_type) {
        Some(addressable) if values.len() as u64 > addressable => {
            values.slice(0, addressable as usize)
        }
        _ => values,
    }
}

/// Whether an array of `data_type` can hold a dictionary with entries its keys do not address.
fn may_hold_spare_entries(data_type: &DataType) -> bool {
    match data_type {
        DataType::Dictionary(key_type, _) => addressable_entries(key_type).is_some(),
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => may_hold_spare_entries(field.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| may_hold_spare_entries(field.data_type())),
        _ => false,
    }
}

/// `data` with every dictionary in it trimmed, or `None` when none needs it.
fn trimmed(data: &ArrayData) -> Option<ArrayData> {
    if !may_hold_spare_entries(data.data_type()) {
        return None;
    }
    let children = if let DataType::Dictionary(key_type, _) = data.data_type() {
        let values = &data.child_data()[0];
        let kept = addressable_dictionary_values(key_type, values.clone());
        if kept.len() == values.len() {
            return None;
        }
        vec![kept]
    } else {
        let children = data.child_data().iter().map(trimmed).collect::<Vec<_>>();
        if children.iter().all(Option::is_none) {
            return None;
        }
        children
            .into_iter()
            .zip(data.child_data())
            .map(|(trimmed, child)| trimmed.unwrap_or_else(|| child.clone()))
            .collect()
    };
    let builder = data.clone().into_builder().child_data(children);
    // SAFETY: `data` is valid, and only the values of its dictionaries got shorter. They
    // still hold every entry their key type addresses, so each key stays in range.
    Some(unsafe { builder.build_unchecked() })
}

/// `array` with every dictionary in it, at any depth of lists, maps and structs, trimmed to
/// the entries its keys address.
///
/// The type and the value of every row stay the same. An array without such a dictionary is
/// returned as it is. A dictionary among the values of another dictionary is not trimmed.
/// Lance does not store those.
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::{Array, ArrayRef, Int8Array, DictionaryArray, StringArray};
/// # use arrow_array::cast::AsArray;
/// # use lance_arrow::dictionary::trim_dictionaries;
/// let values = StringArray::from_iter_values((0..130).map(|i| i.to_string()));
/// let array: ArrayRef = Arc::new(DictionaryArray::new(
///     Int8Array::from(vec![0, 127]),
///     Arc::new(values),
/// ));
/// let trimmed = trim_dictionaries(&array);
/// assert_eq!(trimmed.as_any_dictionary().values().len(), 128);
/// assert_eq!(trimmed.data_type(), array.data_type());
/// ```
pub fn trim_dictionaries(array: &ArrayRef) -> ArrayRef {
    if !may_hold_spare_entries(array.data_type()) {
        return array.clone();
    }
    match trimmed(&array.to_data()) {
        Some(data) => make_array(data),
        None => array.clone(),
    }
}

/// [`trim_dictionaries`] for every column of `batch`.
pub fn trim_batch_dictionaries(batch: RecordBatch) -> RecordBatch {
    let mut fields = batch.schema_ref().fields().iter();
    if !fields.any(|field| may_hold_spare_entries(field.data_type())) {
        return batch;
    }
    let columns = batch
        .columns()
        .iter()
        .map(trim_dictionaries)
        .collect::<Vec<_>>();
    if columns
        .iter()
        .zip(batch.columns())
        .all(|(trimmed, column)| Arc::ptr_eq(trimmed, column))
    {
        return batch;
    }
    // SAFETY: `batch` is valid, and each column keeps its type, length and nulls. The checked
    // constructors would refuse a batch whose nested field names or metadata differ from its
    // schema, which arrow allows.
    unsafe { RecordBatch::new_unchecked(batch.schema(), columns, batch.num_rows()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int8Type;
    use arrow_array::{
        Array, DictionaryArray, FixedSizeListArray, Int8Array, Int32Array, LargeListArray,
        ListArray, MapArray, RecordBatchOptions, StringArray, StructArray, UInt64Array,
    };
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use arrow_schema::{Field, Schema};
    use rstest::rstest;

    /// Twelve rows, null at 3, the last one at the highest key, over `entries` entries.
    fn tags(entries: usize) -> ArrayRef {
        let keys = (0..12)
            .map(|row| match row {
                3 => None,
                11 => Some(127),
                row => Some(row),
            })
            .collect::<Int8Array>();
        let values = StringArray::from_iter_values((0..entries).map(|i| format!("v{i}")));
        Arc::new(DictionaryArray::<Int8Type>::new(keys, Arc::new(values)))
    }

    fn item(values: &ArrayRef) -> Arc<Field> {
        Arc::new(Field::new("item", values.data_type().clone(), true))
    }

    /// `shape` around `values`.
    fn nested(shape: &str, values: ArrayRef) -> ArrayRef {
        let field = item(&values);
        match shape {
            "column" => values,
            "struct" => Arc::new(StructArray::new(
                vec![field].into(),
                vec![values],
                Some(NullBuffer::from_iter((0..12).map(|row| row != 5))),
            )),
            "list" => Arc::new(ListArray::new(
                field,
                OffsetBuffer::from_lengths([2; 6]),
                values,
                None,
            )),
            "large_list" => Arc::new(LargeListArray::new(
                field,
                OffsetBuffer::from_lengths([2; 6]),
                values,
                None,
            )),
            "fixed_size_list" => Arc::new(FixedSizeListArray::new(field, 2, values, None)),
            "list_of_struct" => nested("list", nested("struct", values)),
            "map" => {
                let entries = StructArray::from(vec![
                    (
                        Arc::new(Field::new("key", DataType::Int32, false)),
                        Arc::new(Int32Array::from_iter_values(0..12)) as ArrayRef,
                    ),
                    (field, values),
                ]);
                Arc::new(MapArray::new(
                    Arc::new(Field::new("entries", entries.data_type().clone(), false)),
                    OffsetBuffer::from_lengths([2; 6]),
                    entries,
                    None,
                    false,
                ))
            }
            other => unreachable!("{other}"),
        }
    }

    #[rstest]
    fn trims_at_every_depth(
        #[values(
            "column",
            "struct",
            "list",
            "large_list",
            "fixed_size_list",
            "list_of_struct",
            "map"
        )]
        shape: &str,
        #[values(false, true)] sliced: bool,
    ) {
        let (spare, expected) = (nested(shape, tags(129)), nested(shape, tags(128)));
        let (spare, expected) = if sliced {
            let rows = spare.len() - 3;
            (spare.slice(2, rows), expected.slice(2, rows))
        } else {
            (spare, expected)
        };
        let trimmed = trim_dictionaries(&spare);
        assert_eq!(trimmed.data_type(), spare.data_type());
        assert_eq!(&trimmed, &expected);
        trimmed.to_data().validate_full().unwrap();
        // Two arrays that share a dictionary are where arrow panics on a spare entry.
        let twice = arrow_select::concat::concat(&[&trimmed, &trimmed]).unwrap();
        assert_eq!(&twice.slice(0, trimmed.len()), &expected);
        assert_eq!(&twice.slice(trimmed.len(), trimmed.len()), &expected);
    }

    #[rstest]
    #[case::int8(DataType::Int8, 128)]
    #[case::uint8(DataType::UInt8, 256)]
    #[case::int16(DataType::Int16, 32768)]
    #[case::uint16(DataType::UInt16, 65536)]
    fn keeps_what_the_key_type_addresses(#[case] key_type: DataType, #[case] addressable: usize) {
        for (entries, kept) in [
            (addressable - 1, addressable - 1),
            (addressable, addressable),
            (addressable + 1, addressable),
        ] {
            let values = Int32Array::from_iter_values(0..entries as i32).into_data();
            let values = addressable_dictionary_values(&key_type, values);
            assert_eq!(values.len(), kept);
        }
    }

    #[test]
    fn returns_the_same_batch_when_nothing_is_spare() {
        let full = tags(128);
        let wide: ArrayRef = Arc::new(DictionaryArray::new(
            UInt64Array::from_iter_values(0..12),
            Arc::new(Int32Array::from_iter_values(0..300)) as ArrayRef,
        ));
        let plain: ArrayRef = Arc::new(Int32Array::from_iter_values(0..12));
        for array in [&full, &wide, &plain, &nested("struct", full.clone())] {
            assert!(Arc::ptr_eq(&trim_dictionaries(array), array));
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("plain", DataType::Int32, true),
            Field::new("tag", full.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(schema.clone(), vec![plain.clone(), tags(130)]).unwrap();
        let batch = trim_batch_dictionaries(batch);
        assert!(Arc::ptr_eq(batch.column(0), &plain));
        assert_eq!(batch["tag"].as_any_dictionary().values().len(), 128);
        assert!(Arc::ptr_eq(batch.schema_ref(), &schema));
    }

    /// Arrow can allow a batch whose nested fields have other names than its schema.
    #[test]
    fn trims_a_batch_whose_nested_field_names_differ_from_its_schema() {
        let list = nested("list", tags(130));
        let item = Field::new("element", tags(130).data_type().clone(), true);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "tags",
            DataType::List(Arc::new(item)),
            true,
        )]));
        let options = RecordBatchOptions::new().with_match_field_names(false);
        let batch = RecordBatch::try_new_with_options(schema.clone(), vec![list], &options);

        let trimmed = trim_batch_dictionaries(batch.unwrap());
        assert_eq!(trimmed.column(0), &nested("list", tags(128)));
        assert!(Arc::ptr_eq(trimmed.schema_ref(), &schema));
    }
}
