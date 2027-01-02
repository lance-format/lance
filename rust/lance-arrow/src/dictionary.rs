// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Trimming dictionaries that hold more entries than their keys address, and dropping
//! the entries that repeat another one.
//!
//! An `Int8` key addresses 128 entries, yet an array with 130 is valid as long as no key
//! points past its end. Casting a slice or a filter result to narrower keys makes one.
//! Arrow cannot rebuild such an array: `MutableArrayData::new` panics on it, and so do the
//! `concat`, `filter`, `take` and `interleave` calls that go through it.
//!
//! Arrow joins different dictionaries by appending one to the other, so a value they share
//! is listed twice. Every row still reads the same, but pandas refuses such a categorical
//! column, and PyArrow groups by it as if the two entries were different values.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, RecordBatch, UInt64Array, make_array};
use arrow_data::ArrayData;
use arrow_row::{RowConverter, SortField};
use arrow_schema::{ArrowError, DataType, SchemaRef};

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

/// `data` with every dictionary in it replaced by what `rebuild` makes of it, or `None` when
/// `rebuild` keeps them all. `rebuild` must keep the type, the length and the value of every row.
fn rebuilt(
    data: &ArrayData,
    rebuild: &mut dyn FnMut(&ArrayData) -> Option<ArrayData>,
) -> Option<ArrayData> {
    if matches!(data.data_type(), DataType::Dictionary(_, _)) {
        return rebuild(data);
    }
    let children = data
        .child_data()
        .iter()
        .map(|child| rebuilt(child, rebuild))
        .collect::<Vec<_>>();
    if children.iter().all(Option::is_none) {
        return None;
    }
    let children = children
        .into_iter()
        .zip(data.child_data())
        .map(|(rebuilt, child)| rebuilt.unwrap_or_else(|| child.clone()))
        .collect();
    let builder = data.clone().into_builder().child_data(children);
    // SAFETY: `data` is valid, and its children keep their types, lengths and rows.
    Some(unsafe { builder.build_unchecked() })
}

/// `data` with every dictionary in it trimmed, or `None` when none needs it.
fn trimmed(data: &ArrayData) -> Option<ArrayData> {
    rebuilt(data, &mut |data| {
        let DataType::Dictionary(key_type, _) = data.data_type() else {
            return None;
        };
        let values = &data.child_data()[0];
        let kept = addressable_dictionary_values(key_type, values.clone());
        if kept.len() == values.len() {
            return None;
        }
        let builder = data.clone().into_builder().child_data(vec![kept]);
        // SAFETY: `data` is valid, and its dictionary still holds every entry the key type
        // addresses, so each key stays in range.
        Some(unsafe { builder.build_unchecked() })
    })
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
    map_columns(batch, trim_dictionaries)
}

/// `batch` with each column replaced by what `rebuild` returns, which must have the type, the
/// length and the nulls of that column.
fn map_columns(batch: RecordBatch, rebuild: impl FnMut(&ArrayRef) -> ArrayRef) -> RecordBatch {
    let columns = batch.columns().iter().map(rebuild).collect::<Vec<_>>();
    if columns
        .iter()
        .zip(batch.columns())
        .all(|(rebuilt, column)| Arc::ptr_eq(rebuilt, column))
    {
        return batch;
    }
    // SAFETY: `batch` is valid, and each column keeps its type, length and nulls. The checked
    // constructors would refuse a batch whose nested field names or metadata differ from its
    // schema, which arrow allows.
    unsafe { RecordBatch::new_unchecked(batch.schema(), columns, batch.num_rows()) }
}

/// Whether an array of `data_type` holds a dictionary, at any depth of lists, maps and structs.
pub fn holds_dictionary(data_type: &DataType) -> bool {
    match data_type {
        DataType::Dictionary(_, _) => true,
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => holds_dictionary(field.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| holds_dictionary(field.data_type())),
        _ => false,
    }
}

/// The distinct entries of a dictionary, and for each of its entries the key to use instead.
#[derive(Debug)]
struct DistinctEntries {
    values: ArrayData,
    keys: ArrayRef,
}

impl DistinctEntries {
    /// Returns `None` when no entry of `values` repeats another one.
    fn try_new(key_type: &DataType, values: &ArrayData) -> Option<Self> {
        let values = make_array(addressable_dictionary_values(key_type, values.clone()));
        let pairs = values.len().checked_sub(1)?;
        // pandas sorts the categories it derives, and comparing neighbors is far cheaper
        // than hashing every entry.
        let (left, right) = (values.slice(0, pairs), values.slice(1, pairs));
        if arrow_ord::cmp::lt(&left, &right).is_ok_and(|less| less.true_count() == pairs) {
            return None;
        }
        let converter = RowConverter::new(vec![SortField::new(values.data_type().clone())]);
        let rows = converter
            .ok()?
            .convert_columns(std::slice::from_ref(&values))
            .ok()?;
        let mut first_keys = HashMap::with_capacity(values.len());
        let mut kept = Vec::with_capacity(values.len());
        let keys = (0..values.len())
            .map(|entry| {
                *first_keys.entry(rows.row(entry)).or_insert_with(|| {
                    kept.push(entry as u64);
                    kept.len() as u64 - 1
                })
            })
            .collect::<UInt64Array>();
        if kept.len() == values.len() {
            return None;
        }
        let values = arrow_select::take::take(&values, &UInt64Array::from(kept), None).ok()?;
        Some(Self {
            values: values.to_data(),
            keys: arrow_cast::cast(&keys, key_type).ok()?,
        })
    }
}

/// Drops the dictionary entries that repeat another entry, at any depth of lists, maps and
/// structs.
///
/// The type and the value of every row stay the same, and so does the order of the entries
/// that are left. An array whose dictionaries have no such entry is returned as it is.
///
/// Floats are compared by Arrow's total order, so `0.0` and `-0.0` are different entries.
///
/// This remembers the last dictionary of every column, so the batches of a stream that share
/// one pay for checking it once.
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::{Array, ArrayRef, Int8Array, DictionaryArray, StringArray};
/// # use arrow_array::cast::AsArray;
/// # use lance_arrow::dictionary::DictionaryDeduplicator;
/// let array: ArrayRef = Arc::new(DictionaryArray::new(
///     Int8Array::from(vec![0, 1, 2]),
///     Arc::new(StringArray::from(vec!["a", "b", "a"])),
/// ));
/// let distinct = DictionaryDeduplicator::default().dedup_array(&array);
/// let expected: DictionaryArray<_> = DictionaryArray::new(
///     Int8Array::from(vec![0, 1, 0]),
///     Arc::new(StringArray::from(vec!["a", "b"])),
/// );
/// assert_eq!(distinct.as_dictionary(), &expected);
/// ```
#[derive(Debug, Default)]
pub struct DictionaryDeduplicator {
    /// The key type and the values that each dictionary had last, and what
    /// [`DistinctEntries::try_new`] made of them.
    checked: Vec<(DataType, ArrayData, Option<DistinctEntries>)>,
}

impl DictionaryDeduplicator {
    /// Drops the repeated entries of `array`.
    pub fn dedup_array(&mut self, array: &ArrayRef) -> ArrayRef {
        self.dedup_from(&mut 0, array)
    }

    /// Drops the repeated entries of every column of `batch`.
    pub fn dedup_batch(&mut self, batch: RecordBatch) -> RecordBatch {
        let mut position = 0;
        map_columns(batch, |column| self.dedup_from(&mut position, column))
    }

    /// `position` counts the dictionaries seen so far in this batch.
    fn dedup_from(&mut self, position: &mut usize, array: &ArrayRef) -> ArrayRef {
        if !holds_dictionary(array.data_type()) {
            return array.clone();
        }
        let deduplicated = rebuilt(&array.to_data(), &mut |data| {
            let checked = *position;
            *position += 1;
            let entries = self.distinct_entries(checked, data)?;
            let dictionary = make_array(data.clone());
            let keys = dictionary.as_any_dictionary().keys();
            let keys = arrow_select::take::take(&entries.keys, keys, None).ok()?;
            let builder = keys.to_data().into_builder();
            let builder = builder
                .data_type(data.data_type().clone())
                .child_data(vec![entries.values.clone()]);
            // SAFETY: every key now points at the entry that is equal to the one it pointed at.
            Some(unsafe { builder.build_unchecked() })
        });
        deduplicated.map_or_else(|| array.clone(), make_array)
    }

    /// The distinct entries of `dictionary`, the one at `position` in its batch, or `None` when
    /// it repeats none.
    fn distinct_entries(
        &mut self,
        position: usize,
        dictionary: &ArrayData,
    ) -> Option<&DistinctEntries> {
        let DataType::Dictionary(key_type, _) = dictionary.data_type() else {
            return None;
        };
        let values = &dictionary.child_data()[0];
        // The new keys have the key type, so they are of no use to keys of another type.
        let is_checked = self
            .checked
            .get(position)
            .is_some_and(|(last_type, last_values, _)| {
                last_type == key_type.as_ref() && last_values.ptr_eq(values)
            });
        if !is_checked {
            let entries = DistinctEntries::try_new(key_type, values);
            let entry = (key_type.as_ref().clone(), values.clone(), entries);
            // Positions are visited in order, so a missing one is the next to append.
            match self.checked.get_mut(position) {
                Some(last) => *last = entry,
                None => self.checked.push(entry),
            }
        }
        self.checked[position].2.as_ref()
    }
}

/// Arrow's [`concat_batches`](arrow_select::concat::concat_batches), except that no dictionary
/// of the result repeats an entry. See [`DictionaryDeduplicator`].
pub fn concat_batches<'a>(
    schema: &SchemaRef,
    batches: impl IntoIterator<Item = &'a RecordBatch>,
) -> Result<RecordBatch, ArrowError> {
    let batch = arrow_select::concat::concat_batches(schema, batches)?;
    Ok(DictionaryDeduplicator::default().dedup_batch(batch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::types::Int8Type;
    use arrow_array::{
        BooleanArray, DictionaryArray, FixedSizeListArray, Float64Array, Int8Array, Int32Array,
        LargeListArray, ListArray, MapArray, RecordBatchOptions, StringArray, StructArray,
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

    /// Twelve rows, null at 3, over `entries`.
    fn labels(keys: [i8; 12], entries: &[&str]) -> ArrayRef {
        let keys = keys.iter().enumerate();
        let keys = keys.map(|(row, key)| (row != 3).then_some(*key));
        Arc::new(DictionaryArray::new(
            keys.collect::<Int8Array>(),
            Arc::new(StringArray::from(entries.to_vec())),
        ))
    }

    #[rstest]
    fn dedups_at_every_depth(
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
        let repeated = labels(
            [0, 1, 2, 0, 3, 4, 5, 0, 1, 2, 3, 5],
            &["b", "a", "a", "c", "b", "c"],
        );
        let distinct = labels([0, 1, 1, 0, 2, 0, 2, 0, 1, 1, 2, 2], &["b", "a", "c"]);
        let (repeated, distinct) = (nested(shape, repeated), nested(shape, distinct));
        let (repeated, distinct) = if sliced {
            let rows = repeated.len() - 3;
            (repeated.slice(2, rows), distinct.slice(2, rows))
        } else {
            (repeated, distinct)
        };
        let deduplicated = DictionaryDeduplicator::default().dedup_array(&repeated);
        deduplicated.to_data().validate_full().unwrap();
        // Comparing the data also compares the entries, not only the rows.
        assert_eq!(format!("{deduplicated:?}"), format!("{distinct:?}"));
    }

    #[rstest]
    #[case::bool(Arc::new(BooleanArray::from(vec![true, false, true])), 2)]
    #[case::int(Arc::new(Int32Array::from(vec![7, 5, 7])), 2)]
    #[case::null_entry(Arc::new(StringArray::from(vec![None, Some(""), None])), 2)]
    #[case::zero_signs(Arc::new(Float64Array::from(vec![0.0, -0.0, 0.0])), 2)]
    #[case::nan(Arc::new(Float64Array::from(vec![f64::NAN, 1.0, f64::NAN])), 2)]
    #[case::distinct(Arc::new(StringArray::from(vec!["c", "a", "b"])), 3)]
    #[case::empty(Arc::new(StringArray::from(Vec::<&str>::new())), 0)]
    fn keeps_every_row(#[case] values: ArrayRef, #[case] distinct: usize) {
        let keys = match values.len() {
            0 => Int8Array::from(vec![None, None]),
            _ => Int8Array::from(vec![Some(2), None, Some(1), Some(0)]),
        };
        let array: ArrayRef = Arc::new(DictionaryArray::new(keys, values));
        let result = DictionaryDeduplicator::default().dedup_array(&array);
        assert_eq!(result.as_any_dictionary().values().len(), distinct);
        assert_eq!(
            Arc::ptr_eq(&result, &array),
            distinct == array.as_any_dictionary().values().len()
        );
        let plain = |array: &ArrayRef| {
            let values = array.as_any_dictionary().values().data_type().clone();
            format!("{:?}", arrow_cast::cast(array, &values).unwrap())
        };
        assert_eq!(plain(&result), plain(&array));
    }

    #[test]
    fn batches_that_share_a_dictionary_still_share_one() {
        let repeated = labels([0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0], &["b", "a", "b"]);
        let table = RecordBatch::try_from_iter([
            ("first", tags(128)),
            ("second", repeated.clone()),
            ("third", nested("struct", repeated)),
        ])
        .unwrap();
        let mut dictionaries = DictionaryDeduplicator::default();
        let [left, right] = [(0, 5), (5, 7)]
            .map(|(offset, rows)| dictionaries.dedup_batch(table.slice(offset, rows)));
        let values = |batch: &RecordBatch| batch["second"].to_data().child_data()[0].clone();
        assert_eq!(values(&left).len(), 2);
        assert!(values(&left).ptr_eq(&values(&right)));
        // Another dictionary at the same position is checked on its own.
        let other = labels([2, 1, 0, 0, 2, 1, 0, 2, 2, 1, 0, 2], &["x", "x", "y"]);
        let other = RecordBatch::try_from_iter([("first", other)]).unwrap();
        let other = dictionaries.dedup_batch(other);
        assert_eq!(other["first"].as_any_dictionary().values().len(), 2);
    }

    #[rstest]
    #[case::narrower(DataType::Int16, DataType::Int8)]
    #[case::wider(DataType::Int8, DataType::Int16)]
    fn keys_of_another_type_may_share_the_values(
        #[case] first: DataType,
        #[case] second: DataType,
    ) {
        let values = StringArray::from(vec!["a", "b", "a"]);
        let mut dictionaries = DictionaryDeduplicator::default();
        for key_type in [first, second] {
            let keys = arrow_cast::cast(&Int32Array::from(vec![0, 1, 2]), &key_type).unwrap();
            let data_type = DataType::Dictionary(Box::new(key_type), Box::new(DataType::Utf8));
            let builder = keys.to_data().into_builder().data_type(data_type);
            let data = builder.child_data(vec![values.to_data()]).build().unwrap();
            let batch = RecordBatch::try_from_iter([("column", make_array(data))]).unwrap();
            let batch = dictionaries.dedup_batch(batch);
            let result = &batch["column"];
            assert_eq!(result.as_any_dictionary().values().len(), 2);
            let rows = arrow_cast::cast(result, &DataType::Utf8).unwrap();
            assert_eq!(rows.as_string::<i32>(), &values);
        }
    }

    #[test]
    fn a_new_dictionary_keeps_what_is_known_of_the_other_columns() {
        let shared = labels([0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0], &["b", "a", "b"]);
        let mut dictionaries = DictionaryDeduplicator::default();
        let [left, right] = [["x", "y", "x"], ["y", "x", "x"]].map(|entries| {
            let changing = labels([0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0], &entries);
            let columns = [("changing", changing), ("shared", shared.clone())];
            let batch = RecordBatch::try_from_iter(columns).unwrap();
            let batch = dictionaries.dedup_batch(batch);
            batch["shared"].to_data().child_data()[0].clone()
        });
        assert_eq!(left.len(), 2);
        assert!(left.ptr_eq(&right));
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
