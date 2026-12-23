// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeMap;

use arrow_array::cast::AsArray;
use arrow_array::{Array, RecordBatch};
use arrow_buffer::Buffer;
use arrow_data::ArrayData;
use arrow_schema::DataType;

/// Counts distinct bytes in the buffer ranges Arrow reports for live arrays and batches.
///
/// Native slices share their backing buffer's full capacity. Imports through the Arrow C Data
/// Interface can expose overlapping parts of a larger allocation. Only exposed bytes count.
/// Keep the recorded buffers alive while accumulating so their addresses cannot be reused.
#[derive(Default)]
pub struct MemoryAccumulator {
    /// Each start maps to its exclusive end. Overlapping and adjacent ranges are merged.
    ranges: BTreeMap<usize, usize>,
    total: usize,
}

impl MemoryAccumulator {
    pub fn record_array(&mut self, array: &dyn Array) {
        visit_buffers(array, &mut |address, size| self.record_range(address, size));
    }

    fn record_range(&mut self, mut start: usize, size: usize) {
        if size == 0 {
            return;
        }
        let mut end = start + size;
        let mut already_counted = 0;
        while let Some((&other_start, &other_end)) = self.ranges.range(..=end).next_back() {
            if other_end < start {
                break;
            }
            self.ranges.remove(&other_start);
            already_counted += other_end - other_start;
            start = start.min(other_start);
            end = end.max(other_end);
        }
        self.ranges.insert(start, end);
        self.total += end - start - already_counted;
    }

    pub fn record_batch(&mut self, batch: &RecordBatch) {
        for array in batch.columns() {
            self.record_array(array);
        }
    }

    pub fn total(&self) -> usize {
        self.total
    }
}

/// Visits data and validity buffers recursively. Shared buffers can be visited more than once.
fn visit_buffers(array: &dyn Array, visit: &mut impl FnMut(usize, usize)) {
    let mut visit = |buffer: &Buffer| {
        // Slicing a Buffer advances `as_ptr()` but preserves `data_ptr()` and `capacity()`.
        visit(buffer.data_ptr().as_ptr() as usize, buffer.capacity());
    };
    visit_data_buffers(&array.to_data(), &mut visit);
    visit_validity_buffers(array, &mut visit);
}

fn visit_data_buffers(data: &ArrayData, visit: &mut impl FnMut(&Buffer)) {
    data.buffers().iter().for_each(&mut *visit);
    for child in data.child_data() {
        visit_data_buffers(child, visit);
    }
}

/// Converting to `ArrayData` can discard an all-valid bitmap that a slice still holds.
fn visit_validity_buffers(array: &dyn Array, visit: &mut impl FnMut(&Buffer)) {
    if let Some(nulls) = array.nulls() {
        visit(nulls.buffer());
    }
    match array.data_type() {
        DataType::Struct(_) => {
            for column in array.as_struct().columns() {
                visit_validity_buffers(column, visit);
            }
        }
        DataType::List(_) => visit_validity_buffers(array.as_list::<i32>().values(), visit),
        DataType::LargeList(_) => visit_validity_buffers(array.as_list::<i64>().values(), visit),
        DataType::ListView(_) => {
            visit_validity_buffers(array.as_list_view::<i32>().values(), visit)
        }
        DataType::LargeListView(_) => {
            visit_validity_buffers(array.as_list_view::<i64>().values(), visit)
        }
        DataType::FixedSizeList(_, _) => {
            visit_validity_buffers(array.as_fixed_size_list().values(), visit)
        }
        DataType::Map(_, _) => visit_validity_buffers(array.as_map().entries(), visit),
        DataType::Dictionary(_, _) => {
            visit_validity_buffers(array.as_any_dictionary().values(), visit)
        }
        DataType::RunEndEncoded(_, _) => visit_validity_buffers(array.as_any_ree().values(), visit),
        DataType::Union(fields, _) => {
            for (type_id, _) in fields.iter() {
                visit_validity_buffers(array.as_union().child(type_id), visit);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;

    use arrow_array::types::Int32Type;
    use arrow_array::{
        ArrayRef, DictionaryArray, FixedSizeListArray, Int32Array, ListArray, ListViewArray,
        MapArray, RunArray, StructArray, UnionArray, record_batch,
    };
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::{DataType, Field};
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::same_start(&[(0..1, 1), (0..8, 8), (0..4, 8)])]
    #[case::partial_overlap(&[(2..6, 4), (0..4, 6), (4..8, 8)])]
    #[case::bridge_gap(&[(6..8, 2), (0..2, 4), (1..7, 8)])]
    #[case::empty(&[(0..0, 0), (2..4, 2), (3..3, 2)])]
    fn test_memory_accumulator_range_union(#[case] steps: &[(Range<usize>, usize)]) {
        let mut acc = MemoryAccumulator::default();
        for (range, expected) in steps {
            acc.record_range(range.start, range.len());
            assert_eq!(acc.total(), *expected, "after adding {range:?}");
        }
    }

    #[test]
    fn test_memory_accumulator() {
        let batch = record_batch!(("a", Int32, vec![1, 2, 3])).unwrap();
        let slice = batch.slice(1, 2);

        let mut acc = MemoryAccumulator::default();

        // Should record whole buffer, not just slice
        acc.record_batch(&slice);
        assert_eq!(acc.total(), 3 * std::mem::size_of::<i32>());

        // Should not double count
        acc.record_batch(&slice);
        assert_eq!(acc.total(), 3 * std::mem::size_of::<i32>());

        acc.record_batch(&batch.slice(0, 1));
        acc.record_batch(&batch);
        assert_eq!(acc.total(), 3 * std::mem::size_of::<i32>());
    }

    #[rstest]
    #[case::primitive(false, false)]
    #[case::nullable(true, false)]
    #[case::nested(true, true)]
    fn test_memory_accumulator_shared_slices(
        #[case] nullable: bool,
        #[case] nested: bool,
        #[values(false, true)] overlapping: bool,
        #[values(false, true)] original_first: bool,
    ) {
        let array: ArrayRef = if nullable {
            Arc::new(Int32Array::from(
                (0..1024)
                    .map(|i| (i % 3 != 0).then_some(i))
                    .collect::<Vec<_>>(),
            ))
        } else {
            Arc::new(Int32Array::from((0..1024).collect::<Vec<_>>()))
        };
        let array: ArrayRef = if nested {
            Arc::new(StructArray::from(vec![(
                Arc::new(Field::new("child", DataType::Int32, true)),
                array,
            )]))
        } else {
            array
        };
        let expected = array.to_data().get_buffer_memory_size();
        let mut acc = MemoryAccumulator::default();
        if original_first {
            acc.record_array(array.as_ref());
        }
        for offset in (0..1024).step_by(64) {
            let length = if overlapping {
                128.min(1024 - offset)
            } else {
                64
            };
            acc.record_array(array.slice(offset, length).as_ref());
            assert_eq!(acc.total(), expected);
        }
        acc.record_array(array.as_ref());
        assert_eq!(acc.total(), expected);
    }

    #[rstest]
    fn test_memory_accumulator_counts_all_valid_bitmaps(
        #[values(
            "primitive",
            "struct",
            "list",
            "list_view",
            "fixed_size_list",
            "map",
            "dictionary",
            "run_end",
            "union"
        )]
        layout: &str,
    ) {
        const ROWS: usize = 2;
        let unsliced: ArrayRef = Arc::new(Int32Array::from(vec![None, Some(1), Some(2)]));
        let bitmap_bytes = unsliced.nulls().unwrap().buffer().capacity();
        let values = unsliced.slice(1, ROWS);

        let item = Arc::new(Field::new("item", DataType::Int32, true));
        let ordinals = Int32Array::from_iter_values(0..ROWS as i32);
        let array: ArrayRef = match layout {
            "primitive" => values,
            "struct" => Arc::new(StructArray::from(vec![(item, values)])),
            "list" => {
                let offsets = OffsetBuffer::from_lengths([ROWS]);
                Arc::new(ListArray::new(item, offsets, values, None))
            }
            "list_view" => Arc::new(ListViewArray::new(
                item,
                vec![0].into(),
                vec![ROWS as i32].into(),
                values,
                None,
            )),
            "fixed_size_list" => Arc::new(FixedSizeListArray::new(item, ROWS as i32, values, None)),
            "map" => {
                let key = Arc::new(Field::new("key", DataType::Int32, false));
                let entries =
                    StructArray::from(vec![(key, Arc::new(ordinals) as ArrayRef), (item, values)]);
                let field = Arc::new(Field::new("entries", entries.data_type().clone(), false));
                let offsets = OffsetBuffer::from_lengths([ROWS]);
                Arc::new(MapArray::new(field, offsets, entries, None, false))
            }
            "dictionary" => Arc::new(DictionaryArray::new(ordinals, values)),
            "run_end" => {
                let run_ends = Int32Array::from_iter_values(1..=ROWS as i32);
                // `try_new` converts values to ArrayData, which drops the all-valid bitmap.
                let array = RunArray::<Int32Type>::try_new(&run_ends, &ordinals).unwrap();
                Arc::new(array.with_values(values))
            }
            "union" => {
                // Slice the sparse union after construction so its child retains the bitmap.
                let fields = [(3, item)].into_iter().collect();
                let type_ids = vec![3; ROWS + 1].into();
                let array = UnionArray::try_new(fields, type_ids, None, vec![unsliced]).unwrap();
                Arc::new(array.slice(1, ROWS))
            }
            _ => unreachable!(),
        };
        let expected = array.get_buffer_memory_size();
        assert_eq!(
            expected,
            array.to_data().get_buffer_memory_size() + bitmap_bytes
        );

        let mut acc = MemoryAccumulator::default();
        acc.record_array(&array);
        assert_eq!(acc.total(), expected);
    }

    #[test]
    fn test_memory_accumulator_distinct_allocations() {
        let first = Int32Array::from(vec![1, 2, 3]);
        let second = Int32Array::from(vec![1, 2, 3]);
        let mut acc = MemoryAccumulator::default();
        acc.record_array(&first);
        acc.record_array(&second);
        assert_eq!(acc.total(), 6 * std::mem::size_of::<i32>());
    }
}
