// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{Array, BooleanArray, GenericListArray, OffsetSizeTrait};
use arrow_buffer::{BooleanBufferBuilder, OffsetBuffer, ScalarBuffer};
use arrow_schema::Field;

use crate::dictionary::trim_dictionaries;

pub trait ListArrayExt {
    /// Filters out masked null items from the list array
    ///
    /// It is legal for a list array to have a null entry with a non-zero length.  The
    /// values inside the entry are "garbage" and should be ignored.  This function
    /// filters the values array to remove the garbage values.
    ///
    /// The output list will always have zero-length nulls.
    fn filter_garbage_nulls(&self) -> Self;
    /// Returns a copy of the list's values array that has been sliced to size
    ///
    /// It is legal for a list array's offsets to not start with zero.  It's also legal
    /// for a list array's offsets to not extend to the entire values array.  This function
    /// behaves similarly to `values()` except it slices the array so that it starts at
    /// the first list offset and ends at the last list offset.
    fn trimmed_values(&self) -> Arc<dyn Array>;
    /// The offset type of the underlying list array.
    type Offset: OffsetSizeTrait;
    /// Returns offsets shifted so the first offset is zero, matching
    /// [`Self::trimmed_values`].
    ///
    /// Sliced list arrays (e.g. a filtered batch) keep offsets that reference the
    /// original values buffer, so combining them with trimmed values produces
    /// offsets that exceed the values length. Use this together with
    /// `trimmed_values` when constructing a new list array.
    fn trimmed_offsets(&self) -> OffsetBuffer<Self::Offset>;
}

impl<OffsetSize: OffsetSizeTrait> ListArrayExt for GenericListArray<OffsetSize> {
    fn filter_garbage_nulls(&self) -> Self {
        if self.is_empty() {
            return self.clone();
        }
        let Some(validity) = self.nulls() else {
            return self.clone();
        };
        let offsets = self.offsets();
        let first = offsets.first().unwrap().to_usize().unwrap();
        let last = offsets.last().unwrap().to_usize().unwrap();
        if first == 0 && last == self.values().len() {
            let has_garbage_nulls = validity.null_count() > 0
                && offsets
                    .windows(2)
                    .zip(validity.iter())
                    .any(|(offset, is_valid)| !is_valid && offset[0] != offset[1]);
            if !has_garbage_nulls {
                return Self::new(
                    Arc::new(Field::new(
                        "item",
                        self.value_type(),
                        self.values().is_nullable(),
                    )),
                    offsets.clone(),
                    self.values().clone(),
                    Some(validity.clone()),
                );
            }
        }
        let validity = validity.clone();

        let mut should_keep = BooleanBufferBuilder::new(self.values().len());

        // Handle case where offsets do not start at 0
        let preamble_len = self.offsets().first().unwrap().to_usize().unwrap();
        should_keep.append_n(preamble_len, false);

        let mut new_offsets: Vec<OffsetSize> = Vec::with_capacity(self.len() + 1);
        new_offsets.push(OffsetSize::zero());
        let mut cur_len = OffsetSize::zero();
        for (offset, is_valid) in self.offsets().windows(2).zip(validity.iter()) {
            let len = offset[1] - offset[0];
            if is_valid {
                cur_len += len;
                should_keep.append_n(len.to_usize().unwrap(), true);
                new_offsets.push(cur_len);
            } else {
                should_keep.append_n(len.to_usize().unwrap(), false);
                new_offsets.push(cur_len);
            }
        }

        // Offsets may not reference entire values buffer
        let trailer = self.values().len() - should_keep.len();
        should_keep.append_n(trailer, false);

        let should_keep = should_keep.finish();
        let should_keep = BooleanArray::new(should_keep, None);
        // Arrow cannot filter lists or maps of a dictionary with entries no key addresses.
        let values = trim_dictionaries(self.values());
        let new_values = arrow_select::filter::filter(&values, &should_keep).unwrap();
        let new_offsets = ScalarBuffer::from(new_offsets);
        let new_offsets = OffsetBuffer::new(new_offsets);

        Self::new(
            Arc::new(Field::new(
                "item",
                self.value_type(),
                self.values().is_nullable(),
            )),
            new_offsets,
            new_values,
            Some(validity),
        )
    }

    fn trimmed_values(&self) -> Arc<dyn Array> {
        let first_value = self
            .offsets()
            .first()
            .map(|v| v.to_usize().unwrap())
            .unwrap_or(0);
        let last_value = self
            .offsets()
            .last()
            .map(|v| v.to_usize().unwrap())
            .unwrap_or(0);
        self.values().slice(first_value, last_value - first_value)
    }

    type Offset = OffsetSize;

    fn trimmed_offsets(&self) -> OffsetBuffer<OffsetSize> {
        let offsets = self.offsets();
        let Some(&first) = offsets.first() else {
            return offsets.clone();
        };
        if first == OffsetSize::zero() {
            return offsets.clone();
        }
        let shifted: Vec<OffsetSize> = offsets.iter().map(|&o| o - first).collect();
        OffsetBuffer::new(ScalarBuffer::from(shifted))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Array, GenericListArray, ListArray, OffsetSizeTrait, UInt64Array};
    use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
    use arrow_schema::{DataType, Field};

    use super::ListArrayExt;

    #[test]
    fn test_filter_garbage_nulls() {
        let items = UInt64Array::from(vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let offsets = ScalarBuffer::<i32>::from(vec![2, 5, 8, 9]);
        let offsets = OffsetBuffer::new(offsets);
        let list_validity = NullBuffer::new(BooleanBuffer::from(vec![true, false, true]));
        let list_arr = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt64, true)),
            offsets,
            Arc::new(items),
            Some(list_validity.clone()),
        );

        let filtered = list_arr.filter_garbage_nulls();

        let expected_items = UInt64Array::from(vec![2, 3, 4, 8]);
        let offsets = ScalarBuffer::<i32>::from(vec![0, 3, 3, 4]);
        let expected = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt64, false)),
            OffsetBuffer::new(offsets),
            Arc::new(expected_items),
            Some(list_validity),
        );

        assert_eq!(filtered, expected);
    }

    fn assert_filter_garbage_nulls_zero_length_and_garbage<O: OffsetSizeTrait>() {
        // Zero-length nulls: returns the same logical array without copying values.
        let items = Arc::new(UInt64Array::from(vec![0, 1, 2, 3, 4, 5]));
        let offsets = OffsetBuffer::new(ScalarBuffer::<O>::from(
            [0, 2, 2, 5, 5, 6]
                .into_iter()
                .map(|v| O::from_usize(v).unwrap())
                .collect::<Vec<_>>(),
        ));
        let validity = NullBuffer::new(BooleanBuffer::from(vec![true, false, true, false, true]));
        let list_arr = GenericListArray::<O>::new(
            Arc::new(Field::new("item", DataType::UInt64, true)),
            offsets.clone(),
            items.clone(),
            Some(validity.clone()),
        );
        let filtered = list_arr.filter_garbage_nulls();
        let expected_fast = GenericListArray::<O>::new(
            Arc::new(Field::new("item", DataType::UInt64, false)),
            offsets,
            items,
            Some(validity),
        );
        assert_eq!(filtered, expected_fast);
        assert!(Arc::ptr_eq(filtered.values(), list_arr.values()));

        // Sliced list array with non-zero starting offset falls through to rebuild path
        // so offsets are rebased and unused preamble/trailer values are trimmed.
        let sliced = list_arr.slice(1, 3);
        assert!(sliced.offsets().first().unwrap().to_usize().unwrap() > 0);
        let filtered_sliced = sliced.filter_garbage_nulls();
        let expected_sliced = GenericListArray::<O>::new(
            Arc::new(Field::new("item", DataType::UInt64, false)),
            OffsetBuffer::new(ScalarBuffer::<O>::from(
                [0, 0, 3, 3]
                    .into_iter()
                    .map(|v| O::from_usize(v).unwrap())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(vec![2, 3, 4])),
            Some(NullBuffer::new(BooleanBuffer::from(vec![
                false, true, false,
            ]))),
        );
        assert_eq!(filtered_sliced, expected_sliced);
        assert_eq!(
            filtered_sliced.value_offsets(),
            expected_sliced.value_offsets()
        );
        assert_eq!(filtered_sliced.values().len(), 3);

        // Garbage nulls: non-zero-length null slot is stripped and valid rows preserved.
        let items = UInt64Array::from(vec![10, 11, 12, 13, 14, 15, 16]);
        let offsets = OffsetBuffer::new(ScalarBuffer::<O>::from(
            [1, 3, 5, 7]
                .into_iter()
                .map(|v| O::from_usize(v).unwrap())
                .collect::<Vec<_>>(),
        ));
        let validity = NullBuffer::new(BooleanBuffer::from(vec![true, false, true]));
        let garbage_arr = GenericListArray::<O>::new(
            Arc::new(Field::new("item", DataType::UInt64, true)),
            offsets,
            Arc::new(items),
            Some(validity.clone()),
        );
        let filtered_garbage = garbage_arr.filter_garbage_nulls();
        let expected_items = UInt64Array::from(vec![11, 12, 15, 16]);
        let expected_offsets = OffsetBuffer::new(ScalarBuffer::<O>::from(
            [0, 2, 2, 4]
                .into_iter()
                .map(|v| O::from_usize(v).unwrap())
                .collect::<Vec<_>>(),
        ));
        let expected = GenericListArray::<O>::new(
            Arc::new(Field::new("item", DataType::UInt64, false)),
            expected_offsets,
            Arc::new(expected_items),
            Some(validity),
        );
        assert_eq!(filtered_garbage, expected);
        assert_eq!(filtered_garbage.value_offsets(), expected.value_offsets());
        assert_eq!(filtered_garbage.values().len(), 4);
        assert_eq!(filtered.data_type(), filtered_garbage.data_type());
    }

    #[test]
    fn test_filter_garbage_nulls_all_valid_null_buffer() {
        let items = Arc::new(UInt64Array::from(vec![1, 2, 3, 4]));
        let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 2, 4]));
        let validity = NullBuffer::new(BooleanBuffer::from(vec![true, true]));
        assert_eq!(validity.null_count(), 0);
        let list_arr = ListArray::new(
            Arc::new(Field::new("custom_name", DataType::UInt64, true)),
            offsets.clone(),
            items.clone(),
            Some(validity.clone()),
        );

        let filtered = list_arr.filter_garbage_nulls();
        let expected = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt64, false)),
            offsets,
            items,
            Some(validity),
        );
        assert_eq!(filtered, expected);
        assert!(Arc::ptr_eq(filtered.values(), list_arr.values()));
    }

    #[test]
    fn test_filter_garbage_nulls_list_and_large_list() {
        assert_filter_garbage_nulls_zero_length_and_garbage::<i32>();
        assert_filter_garbage_nulls_zero_length_and_garbage::<i64>();
    }

    #[test]
    fn test_filter_garbage_nulls_all_null() {
        // All-null with zero-length nulls covering all values takes fast path.
        let items = Arc::new(UInt64Array::from(Vec::<u64>::new()));
        let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 0, 0]));
        let validity = NullBuffer::new(BooleanBuffer::from(vec![false, false]));
        let zero_len_all_null = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt64, true)),
            offsets.clone(),
            items.clone(),
            Some(validity.clone()),
        );
        let filtered_zero = zero_len_all_null.filter_garbage_nulls();
        let expected_zero = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt64, false)),
            offsets,
            items,
            Some(validity.clone()),
        );
        assert_eq!(filtered_zero, expected_zero);
        assert!(Arc::ptr_eq(
            filtered_zero.values(),
            zero_len_all_null.values()
        ));

        // Partial slice with zero-length null over an unused nullable child value
        // must fall through to the rebuild path to match baseline output.
        let partial_all_null = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt64, true)),
            OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![1, 1])),
            Arc::new(UInt64Array::from(vec![None])),
            Some(NullBuffer::new(BooleanBuffer::from(vec![false]))),
        );
        let filtered_partial = partial_all_null.filter_garbage_nulls();
        let expected_partial = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt64, true)),
            OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 0])),
            Arc::new(UInt64Array::from(Vec::<u64>::new())),
            Some(NullBuffer::new(BooleanBuffer::from(vec![false]))),
        );
        assert_eq!(filtered_partial, expected_partial);
        assert_eq!(filtered_partial.value_offsets(), &[0, 0]);
        assert_eq!(filtered_partial.values().len(), 0);

        // All-null with garbage nulls strips garbage values.
        let garbage_items = UInt64Array::from(vec![10, 20, 30]);
        let garbage_offsets = OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 2, 3]));
        let garbage_all_null = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt64, true)),
            garbage_offsets,
            Arc::new(garbage_items),
            Some(validity.clone()),
        );
        let filtered_garbage = garbage_all_null.filter_garbage_nulls();
        let expected = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt64, false)),
            OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![0, 0, 0])),
            Arc::new(UInt64Array::from(Vec::<u64>::new())),
            Some(validity),
        );
        assert_eq!(filtered_garbage, expected);
        assert_eq!(filtered_garbage.value_offsets(), &[0, 0, 0]);
        assert_eq!(filtered_garbage.values().len(), 0);
        assert_eq!(filtered_zero.data_type(), filtered_garbage.data_type());
    }

    #[test]
    fn test_trim_values() {
        let items = UInt64Array::from(vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let offsets = ScalarBuffer::<i32>::from(vec![2, 5, 6, 8, 9]);
        let offsets = OffsetBuffer::new(offsets);
        let list_arr = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt64, true)),
            offsets,
            Arc::new(items),
            None,
        );
        let list_arr = list_arr.slice(1, 2);

        let trimmed = list_arr.trimmed_values();

        let expected_items = UInt64Array::from(vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let expected_items = expected_items.slice(5, 3);

        assert_eq!(trimmed.as_ref(), &expected_items);
    }
}
