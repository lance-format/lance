// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! An accumulation queue accumulates arrays until we have enough data to flush.

use arrow_array::cast::AsArray;
use arrow_array::types::{BinaryType, ByteArrayType, LargeBinaryType, LargeUtf8Type, Utf8Type};
use arrow_array::{Array, ArrayRef, GenericByteArray};
use arrow_buffer::{ArrowNativeType, bit_util::round_upto_multiple_of_64};
use arrow_schema::DataType;
use lance_arrow::deepcopy::{deep_copy_array, deep_copy_array_sliced};
use log::{debug, trace};

// Value buffers are rounded to 64 bytes; compact validity buffers use exact byte lengths.
// Inspect lengths without building ArrayData, so the copy decision requires no allocations.
fn flat_copy_sizes(array: &dyn Array) -> Option<(usize, usize)> {
    let (mut copied_bytes, mut compacted_bytes, mut has_unused_bytes) = match array.data_type() {
        DataType::Null => (0, 0, false),
        DataType::Boolean => {
            let buffer_bytes = array.as_boolean().values().inner().len();
            let value_bytes = array.len().div_ceil(8);
            (
                round_upto_multiple_of_64(buffer_bytes),
                round_upto_multiple_of_64(value_bytes),
                buffer_bytes > value_bytes,
            )
        }
        DataType::Utf8 => byte_copy_sizes(array.as_bytes::<Utf8Type>()),
        DataType::LargeUtf8 => byte_copy_sizes(array.as_bytes::<LargeUtf8Type>()),
        DataType::Binary => byte_copy_sizes(array.as_bytes::<BinaryType>()),
        DataType::LargeBinary => byte_copy_sizes(array.as_bytes::<LargeBinaryType>()),
        DataType::FixedSizeBinary(_) => {
            let bytes = round_upto_multiple_of_64(array.as_fixed_size_binary().values().len());
            (bytes, bytes, false)
        }
        data_type => {
            let width = data_type.primitive_width()?;
            let bytes = round_upto_multiple_of_64(array.len() * width);
            (bytes, bytes, false)
        }
    };
    if let Some(nulls) = array.nulls() {
        let validity_bytes = nulls.len().div_ceil(8);
        copied_bytes += round_upto_multiple_of_64(nulls.buffer().len());
        if nulls.null_count() > 0 {
            compacted_bytes += validity_bytes;
        }
        has_unused_bytes |= nulls.buffer().len() > validity_bytes;
    }
    // Reserve compaction for buffers containing data outside the slice.
    if !has_unused_bytes {
        compacted_bytes = copied_bytes;
    }
    let array_bytes = std::mem::size_of_val(array);
    Some((copied_bytes + array_bytes, compacted_bytes + array_bytes))
}

fn byte_copy_sizes<T: ByteArrayType>(array: &GenericByteArray<T>) -> (usize, usize, bool) {
    let offsets = array.value_offsets();
    let offset_bytes = round_upto_multiple_of_64(std::mem::size_of_val(offsets));
    let value_bytes = (offsets[array.len()] - offsets[0]).as_usize();
    let buffer_bytes = array.value_data().len();
    (
        offset_bytes + round_upto_multiple_of_64(buffer_bytes),
        offset_bytes + round_upto_multiple_of_64(value_bytes),
        buffer_bytes > value_bytes,
    )
}

#[derive(Debug)]
pub(crate) struct AccumulatedPage {
    pub(crate) arrays: Vec<ArrayRef>,
    pub(crate) row_number: u64,
    pub(crate) num_rows: u64,
    pub(crate) includes_inserted_array: bool,
}

#[derive(Debug)]
pub struct AccumulationQueue {
    cache_bytes: u64,
    keep_original_array: bool,
    buffered_arrays: Vec<ArrayRef>,
    current_bytes: u64,
    // Row number of the first item in buffered_arrays, reset on flush
    row_number: u64,
    // Number of top level rows represented in buffered_arrays, reset on flush
    num_rows: u64,
    // This is only for logging / debugging purposes
    column_index: u32,
}

impl AccumulationQueue {
    pub fn new(cache_bytes: u64, column_index: u32, keep_original_array: bool) -> Self {
        Self {
            cache_bytes,
            buffered_arrays: Vec::new(),
            current_bytes: 0,
            column_index,
            keep_original_array,
            row_number: u64::MAX,
            num_rows: 0,
        }
    }

    /// Adds an array to the queue, if there is enough data then the queue is flushed
    /// and returned
    pub fn insert(
        &mut self,
        mut array: ArrayRef,
        row_number: u64,
        num_rows: u64,
    ) -> Option<(Vec<ArrayRef>, u64, u64)> {
        let mut is_full = false;
        if !self.keep_original_array {
            match flat_copy_sizes(array.as_ref()) {
                Some((copied_bytes, compacted_bytes)) => {
                    let remaining_bytes = self.remaining_bytes();
                    if copied_bytes <= compacted_bytes && copied_bytes as u64 <= remaining_bytes {
                        array = deep_copy_array(array.as_ref());
                    } else if compacted_bytes as u64 <= remaining_bytes {
                        array = deep_copy_array_sliced(array.as_ref());
                    } else {
                        // Copy alignment can exceed the budget even when the original fits.
                        is_full = true;
                    }
                }
                // Nested and view arrays retain their existing copy policy.
                None if array.get_array_memory_size() as u64 <= self.remaining_bytes() => {
                    array = deep_copy_array(array.as_ref());
                }
                None => {}
            }
        }
        if self.row_number == u64::MAX {
            self.row_number = row_number;
        }
        self.num_rows += num_rows;
        self.current_bytes += array.get_array_memory_size() as u64;
        self.buffered_arrays.push(array);
        if is_full || self.current_bytes > self.cache_bytes {
            debug!(
                "Flushing column {} page of size {} bytes (unencoded)",
                self.column_index, self.current_bytes
            );
            self.current_bytes = 0;
            let row_number = self.row_number;
            self.row_number = u64::MAX;
            let num_rows = self.num_rows;
            self.num_rows = 0;
            Some((
                std::mem::take(&mut self.buffered_arrays),
                row_number,
                num_rows,
            ))
        } else {
            trace!(
                "Accumulating data for column {}.  Now at {} bytes",
                self.column_index, self.current_bytes
            );
            None
        }
    }

    pub(crate) fn insert_with_pages(
        &mut self,
        array: ArrayRef,
        row_number: u64,
        num_rows: u64,
    ) -> Vec<AccumulatedPage> {
        self.insert_with_pages_and_extra_bytes(array, row_number, num_rows, 0, 0)
    }

    pub(crate) fn insert_with_pages_and_extra_bytes(
        &mut self,
        mut array: ArrayRef,
        row_number: u64,
        num_rows: u64,
        coalesce_extra_bytes: u64,
        standalone_extra_bytes: u64,
    ) -> Vec<AccumulatedPage> {
        let mut pages = Vec::with_capacity(2);
        let mut extra_bytes = standalone_extra_bytes;
        if !self.buffered_arrays.is_empty() {
            extra_bytes = coalesce_extra_bytes;
            if !self.keep_original_array || coalesce_extra_bytes > 0 {
                let required_bytes = match flat_copy_sizes(array.as_ref()) {
                    Some((_, compacted_bytes)) => compacted_bytes as u64,
                    None => array.get_array_memory_size() as u64,
                }
                .saturating_add(coalesce_extra_bytes);
                if required_bytes > self.remaining_bytes()
                    && let Some(page) = self.take_page(false)
                {
                    // Do not join a borrowed input or high-rep/def chunk that cannot fit to an
                    // already-buffered page; once flushed, price the new chunk standalone.
                    pages.push(page);
                    extra_bytes = standalone_extra_bytes;
                }
            }
        }

        let mut is_full = false;
        if !self.keep_original_array {
            match flat_copy_sizes(array.as_ref()) {
                Some((copied_bytes, compacted_bytes)) => {
                    let remaining_bytes = self.remaining_bytes();
                    if copied_bytes <= compacted_bytes
                        && (copied_bytes as u64).saturating_add(extra_bytes) <= remaining_bytes
                    {
                        array = deep_copy_array(array.as_ref());
                    } else if (compacted_bytes as u64).saturating_add(extra_bytes)
                        <= remaining_bytes
                    {
                        array = deep_copy_array_sliced(array.as_ref());
                    } else {
                        // Copy alignment or serialization workspace exceeds the budget even when
                        // the original fits.
                        is_full = true;
                    }
                }
                // Nested and view arrays retain their existing copy policy.
                None if (array.get_array_memory_size() as u64).saturating_add(extra_bytes)
                    <= self.remaining_bytes() =>
                {
                    array = deep_copy_array(array.as_ref());
                }
                None if extra_bytes > 0 => {
                    is_full = true;
                }
                None => {}
            }
        }
        if self.row_number == u64::MAX {
            self.row_number = row_number;
        }
        self.num_rows += num_rows;
        self.current_bytes = self
            .current_bytes
            .saturating_add(array.get_array_memory_size() as u64)
            .saturating_add(extra_bytes);
        self.buffered_arrays.push(array);
        if (is_full || self.current_bytes > self.cache_bytes)
            && let Some(page) = self.take_page(true)
        {
            pages.push(page);
        }
        pages
    }

    pub(crate) fn insert_for_page_boundary(
        &mut self,
        array: ArrayRef,
        row_number: u64,
        num_rows: u64,
    ) -> Vec<AccumulatedPage> {
        self.insert_for_page_boundary_with_extra_bytes(array, row_number, num_rows, 0, 0)
    }

    pub(crate) fn insert_for_page_boundary_with_extra_bytes(
        &mut self,
        array: ArrayRef,
        row_number: u64,
        num_rows: u64,
        coalesce_extra_bytes: u64,
        standalone_extra_bytes: u64,
    ) -> Vec<AccumulatedPage> {
        let mut pages = Vec::with_capacity(2);
        let base_input_bytes = flat_copy_sizes(array.as_ref())
            .map(|(_, compacted_bytes)| compacted_bytes as u64)
            .unwrap_or_else(|| array.get_array_memory_size() as u64);
        let mut extra_bytes = if self.buffered_arrays.is_empty() {
            standalone_extra_bytes
        } else {
            coalesce_extra_bytes
        };
        let input_bytes = base_input_bytes.saturating_add(extra_bytes);
        // Keep ordinary page accumulation when the terminal input fits the same budget.
        let coalesce = self.current_bytes.saturating_add(input_bytes) <= self.cache_bytes;
        if !coalesce && let Some(page) = self.take_page(false) {
            pages.push(page);
            extra_bytes = standalone_extra_bytes;
        }
        if self.row_number == u64::MAX {
            self.row_number = row_number;
        }
        self.num_rows += num_rows;
        self.current_bytes = self
            .current_bytes
            .saturating_add(array.get_array_memory_size() as u64)
            .saturating_add(extra_bytes);
        self.buffered_arrays.push(array);
        if let Some(page) = self.take_page(true) {
            pages.push(page);
        }
        pages
    }

    pub fn flush(&mut self) -> Option<(Vec<ArrayRef>, u64, u64)> {
        if self.buffered_arrays.is_empty() {
            trace!(
                "No final flush since no data at column {}",
                self.column_index
            );
            None
        } else {
            trace!(
                "Final flush of column {} which has {} bytes",
                self.column_index, self.current_bytes
            );
            self.current_bytes = 0;
            let row_number = self.row_number;
            self.row_number = u64::MAX;
            let num_rows = self.num_rows;
            self.num_rows = 0;
            Some((
                std::mem::take(&mut self.buffered_arrays),
                row_number,
                num_rows,
            ))
        }
    }

    pub(crate) fn cache_bytes(&self) -> u64 {
        self.cache_bytes
    }

    pub(crate) fn buffered_arrays(&self) -> &[ArrayRef] {
        &self.buffered_arrays
    }

    pub(crate) fn buffered_arrays_capacity(&self) -> usize {
        self.buffered_arrays.capacity()
    }

    pub(crate) fn buffered_row_number(&self) -> u64 {
        self.row_number
    }

    pub(crate) fn buffered_num_rows(&self) -> u64 {
        self.num_rows
    }

    pub(crate) fn clear(&mut self) {
        self.buffered_arrays = Vec::new();
        self.current_bytes = 0;
        self.row_number = u64::MAX;
        self.num_rows = 0;
    }

    /// Predicts whether inserting `array` would push buffered raw bytes past
    /// half of `cache_bytes`, leaving at least half of the column cache as
    /// headroom for bounded streaming dictionary activation.
    pub(crate) fn would_exceed_half_cache(
        &self,
        array: &ArrayRef,
        coalesce_extra_bytes: u64,
        standalone_extra_bytes: u64,
    ) -> bool {
        let half_cache = self.cache_bytes / 2;
        let extra_bytes = if self.buffered_arrays.is_empty() {
            standalone_extra_bytes
        } else {
            coalesce_extra_bytes
        };
        let array_bytes = if self.keep_original_array {
            array.get_array_memory_size() as u64
        } else {
            flat_copy_sizes(array.as_ref())
                .map(|(_, compacted_bytes)| compacted_bytes as u64)
                .unwrap_or_else(|| array.get_array_memory_size() as u64)
        };
        self.current_bytes
            .saturating_add(array_bytes)
            .saturating_add(extra_bytes)
            > half_cache
    }

    /// Predicts whether inserting `array` would flush the currently buffered
    /// arrays as a separate page before processing `array`.
    pub(crate) fn would_flush_buffered_before_insert(
        &self,
        array: &ArrayRef,
        coalesce_extra_bytes: u64,
        page_boundary: bool,
    ) -> bool {
        if self.buffered_arrays.is_empty() {
            return false;
        }
        if !page_boundary && self.keep_original_array && coalesce_extra_bytes == 0 {
            return false;
        }
        let required_bytes = flat_copy_sizes(array.as_ref())
            .map(|(_, compacted_bytes)| compacted_bytes as u64)
            .unwrap_or_else(|| array.get_array_memory_size() as u64)
            .saturating_add(coalesce_extra_bytes);
        if page_boundary {
            self.current_bytes.saturating_add(required_bytes) > self.cache_bytes
        } else {
            required_bytes > self.remaining_bytes()
        }
    }

    /// Predicts whether inserting `array` via `insert_with_pages_and_extra_bytes`
    /// would flush at least one page, without mutating the queue.
    pub(crate) fn would_flush(
        &self,
        array: &ArrayRef,
        coalesce_extra_bytes: u64,
        standalone_extra_bytes: u64,
    ) -> bool {
        let array_mem = array.get_array_memory_size() as u64;
        let compacted_bytes = flat_copy_sizes(array.as_ref())
            .map(|(_, compacted)| compacted as u64)
            .unwrap_or(array_mem);
        let stored_bytes = if self.keep_original_array {
            array_mem
        } else {
            compacted_bytes
        };
        if !self.buffered_arrays.is_empty() {
            if (!self.keep_original_array || coalesce_extra_bytes > 0)
                && compacted_bytes.saturating_add(coalesce_extra_bytes) > self.remaining_bytes()
            {
                return true;
            }
            self.current_bytes
                .saturating_add(stored_bytes)
                .saturating_add(coalesce_extra_bytes)
                > self.cache_bytes
        } else {
            stored_bytes.saturating_add(standalone_extra_bytes) > self.cache_bytes
        }
    }

    fn remaining_bytes(&self) -> u64 {
        self.cache_bytes.saturating_sub(self.current_bytes)
    }

    fn take_page(&mut self, includes_inserted_array: bool) -> Option<AccumulatedPage> {
        if self.buffered_arrays.is_empty() {
            self.current_bytes = 0;
            return None;
        }
        self.current_bytes = 0;
        let row_number = self.row_number;
        self.row_number = u64::MAX;
        let num_rows = self.num_rows;
        self.num_rows = 0;
        Some(AccumulatedPage {
            arrays: std::mem::take(&mut self.buffered_arrays),
            row_number,
            num_rows,
            includes_inserted_array,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Array, ArrayRef, BooleanArray, StringArray, UInt64Array};
    use arrow_schema::DataType;
    use lance_arrow::deepcopy::{deep_copy_array, deep_copy_array_sliced};
    use rstest::rstest;

    use super::AccumulationQueue;

    #[rstest]
    #[case::primitive(DataType::UInt64)]
    #[case::string(DataType::Utf8)]
    #[case::large_string(DataType::LargeUtf8)]
    #[case::binary(DataType::Binary)]
    #[case::large_binary(DataType::LargeBinary)]
    #[case::boolean(DataType::Boolean)]
    fn test_accumulate_slices_by_retained_size(#[case] data_type: DataType) {
        let parent: ArrayRef = match data_type {
            DataType::UInt64 => Arc::new(UInt64Array::from(
                (0..4096)
                    .map(|i| (i % 3 != 0).then_some(i))
                    .collect::<Vec<_>>(),
            )),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => {
                let strings = StringArray::from(
                    (0..4096)
                        .map(|i| (i % 3 != 0).then(|| format!("{i:064}")))
                        .collect::<Vec<_>>(),
                );
                arrow_cast::cast(&strings, &data_type).unwrap()
            }
            DataType::Boolean => Arc::new(BooleanArray::from(
                (0..4096)
                    .map(|i| (i % 3 != 0).then_some(i % 2 == 0))
                    .collect::<Vec<_>>(),
            )),
            _ => unreachable!(),
        };
        let slice = parent.slice(17, 32);
        let copied_bytes = deep_copy_array_sliced(slice.as_ref()).get_array_memory_size() as u64;
        let budget = copied_bytes * 2;
        assert!(slice.get_array_memory_size() as u64 > budget);
        let mut queue = AccumulationQueue::new(budget, 0, false);

        assert!(queue.insert(slice.clone(), 17, 32).is_none());
        assert_eq!(queue.current_bytes, copied_bytes);
        assert!(queue.insert(slice.clone(), 49, 32).is_none());
        let (arrays, first_row, rows) = queue.insert(slice.clone(), 81, 32).unwrap();
        assert_eq!((first_row, rows), (17, 96));
        assert_eq!(arrays.len(), 3);
        for array in arrays {
            assert_eq!(array.as_ref(), slice.as_ref());
        }
        assert!(queue.flush().is_none());

        assert!(queue.insert(slice.clone(), 113, 32).is_none());
        let (arrays, first_row, rows) = queue.flush().unwrap();
        assert_eq!((first_row, rows), (113, 32));
        assert_eq!(arrays[0].as_ref(), slice.as_ref());

        let compact = deep_copy_array_sliced(slice.as_ref());
        let copied_bytes = deep_copy_array(compact.as_ref()).get_array_memory_size() as u64;
        let mut queue = AccumulationQueue::new(copied_bytes, 0, false);
        assert!(queue.insert(compact.clone(), 0, 32).is_none());
        assert_eq!(queue.current_bytes, copied_bytes);
        let (arrays, _, _) = queue.flush().unwrap();
        assert_eq!(arrays[0].as_ref(), compact.as_ref());
        assert_ne!(
            arrays[0].to_data().buffers()[0].as_ptr(),
            compact.to_data().buffers()[0].as_ptr()
        );
    }

    #[test]
    fn test_preflush_keeps_detached_copies_out_of_borrowed_page() {
        let parent: ArrayRef = Arc::new(UInt64Array::from_iter_values(0..4096));
        let slice = parent.slice(17, 32);
        let copied_bytes = deep_copy_array_sliced(slice.as_ref()).get_array_memory_size() as u64;
        let mut queue = AccumulationQueue::new(copied_bytes * 3 / 2, 0, false);

        assert!(queue.insert_with_pages(slice.clone(), 17, 32).is_empty());
        let pages = queue.insert_with_pages(slice.clone(), 49, 32);
        assert_eq!(pages.len(), 1);
        assert!(!pages[0].includes_inserted_array);
        assert_ne!(
            pages[0].arrays[0].to_data().buffers()[0].data_ptr(),
            slice.to_data().buffers()[0].data_ptr()
        );

        let (arrays, row_number, num_rows) = queue.flush().unwrap();
        assert_eq!((row_number, num_rows), (49, 32));
        assert_eq!(arrays[0].as_ref(), slice.as_ref());
        assert_ne!(
            arrays[0].to_data().buffers()[0].data_ptr(),
            slice.to_data().buffers()[0].data_ptr()
        );
    }

    #[test]
    fn test_preflush_can_return_previous_and_current_pages() {
        let parent: ArrayRef = Arc::new(UInt64Array::from_iter_values(0..4096));
        let slice = parent.slice(0, 32);
        let copied_bytes = deep_copy_array_sliced(slice.as_ref()).get_array_memory_size() as u64;
        let mut queue = AccumulationQueue::new(copied_bytes, 0, false);

        assert!(queue.insert_with_pages(slice.clone(), 0, 32).is_empty());
        let pages = queue.insert_with_pages(parent.clone(), 32, 4096);
        assert_eq!(pages.len(), 2);
        assert!(!pages[0].includes_inserted_array);
        assert!(pages[1].includes_inserted_array);
        assert_ne!(
            pages[0].arrays[0].to_data().buffers()[0].data_ptr(),
            slice.to_data().buffers()[0].data_ptr()
        );
        assert!(Arc::ptr_eq(&pages[1].arrays[0], &parent));
    }

    #[test]
    fn test_page_boundary_flushes_borrowed_input_without_copy() {
        let parent: ArrayRef = Arc::new(UInt64Array::from_iter_values(0..2_097_152));
        let slice = parent.slice(17, 32_768);
        let mut queue = AccumulationQueue::new(8 * 1024 * 1024, 0, false);

        assert!(
            queue
                .insert_with_pages(slice.clone(), 17, 32_768)
                .is_empty()
        );
        let pages = queue.insert_for_page_boundary(parent.clone(), 32_785, 2_097_152);
        assert_eq!(pages.len(), 2);
        assert!(!pages[0].includes_inserted_array);
        assert!(pages[1].includes_inserted_array);
        assert!(Arc::ptr_eq(&pages[1].arrays[0], &parent));
        assert!(queue.flush().is_none());
    }

    #[test]
    fn test_page_boundary_coalesces_small_tail() {
        let parent: ArrayRef = Arc::new(UInt64Array::from_iter_values(0..128));
        let slice = parent.slice(0, 96);
        let last = parent.slice(96, 32);
        let mut queue = AccumulationQueue::new(4096, 0, false);

        assert!(queue.insert_with_pages(slice.clone(), 0, 96).is_empty());
        let pages = queue.insert_for_page_boundary(last, 96, 32);
        assert_eq!(pages.len(), 1);
        assert!(pages[0].includes_inserted_array);
        assert_eq!(pages[0].num_rows, 128);
    }

    #[rstest]
    #[case::keep_original(true, 4096, 32, 512)]
    #[case::large_batch(false, 4096, 4096, 512)]
    #[case::array_overhead(false, 4096, 32, 256)]
    #[case::buffer_alignment(false, 1, 1, 128)]
    fn test_flush_without_copy(
        #[case] keep_original: bool,
        #[case] parent_rows: usize,
        #[case] rows: usize,
        #[case] budget: u64,
    ) {
        let parent: ArrayRef = Arc::new(UInt64Array::from(vec![1; parent_rows]));
        let array = parent.slice(0, rows);
        let mut queue = AccumulationQueue::new(budget, 0, keep_original);
        let (arrays, first_row, num_rows) = queue.insert(array.clone(), 0, rows as u64).unwrap();
        assert_eq!((first_row, num_rows), (0, rows as u64));
        assert!(Arc::ptr_eq(&arrays[0], &array));
    }

    #[rstest]
    #[case::copy_mode(false)]
    #[case::keep_original_mode(true)]
    fn test_extra_bytes_triggers_page_flush_before_exceeding_budget(#[case] keep_original: bool) {
        // 32,768 booleans occupy only 4 KiB as a bit-packed array, yet carry 256 KiB of
        // structural rep/def serialization workspace. Under a 512 KiB budget, the queue must
        // flush before accumulating more than ~2 chunks rather than buffering 128 chunks (4 KiB * 128).
        let chunk: ArrayRef = Arc::new(BooleanArray::from(vec![true; 32_768]));
        let repdef_extra = 32_768u64 * 8;
        let mut queue = AccumulationQueue::new(512 * 1024, 0, keep_original);

        assert!(
            queue
                .insert_with_pages_and_extra_bytes(chunk.clone(), 0, 1, repdef_extra, repdef_extra)
                .is_empty()
        );
        // Second chunk pushes total past 512 KiB (2 * (4 KiB + 256 KiB) = 520 KiB), so the
        // first page must flush BEFORE buffering the second chunk.
        let pages =
            queue.insert_with_pages_and_extra_bytes(chunk, 1, 1, repdef_extra, repdef_extra);
        assert_eq!(pages.len(), 1);
        assert!(!pages[0].includes_inserted_array);
        assert_eq!(pages[0].num_rows, 1);
        let tail = queue.flush().unwrap();
        assert_eq!((tail.1, tail.2), (1, 1));
    }

    #[rstest]
    #[case::valid_then_null(false)]
    #[case::null_then_valid(true)]
    fn test_mixed_validity_coalesce_extra_bytes_flushes_prior_page_both_orders(
        #[case] null_first: bool,
    ) {
        // Simulates 512 KiB all-valid Boolean chunk (4M values, 0 standalone def_levels)
        // paired with a 1-row nullable chunk (2 B standalone def_levels) whose combined
        // serialization would allocate 8 MiB of def_levels under a 1 MiB page budget.
        let big_valid: ArrayRef = Arc::new(BooleanArray::from(vec![true; 512 * 1024 * 8]));
        let one_null: ArrayRef = Arc::new(BooleanArray::from(vec![None]));
        let combined_def_bytes = (512 * 1024 * 8 + 1) as u64 * 2;
        let mut queue = AccumulationQueue::new(1024 * 1024, 0, false);

        if !null_first {
            assert!(
                queue
                    .insert_with_pages_and_extra_bytes(big_valid, 0, 1, 0, 0)
                    .is_empty()
            );
            let pages =
                queue.insert_with_pages_and_extra_bytes(one_null, 1, 1, combined_def_bytes, 2);
            assert_eq!(pages.len(), 1);
            assert!(!pages[0].includes_inserted_array);
            assert_eq!(pages[0].row_number, 0);
            let tail = queue.flush().unwrap();
            assert_eq!((tail.1, tail.2), (1, 1));
        } else {
            assert!(
                queue
                    .insert_with_pages_and_extra_bytes(one_null, 0, 1, 2, 2)
                    .is_empty()
            );
            let pages =
                queue.insert_with_pages_and_extra_bytes(big_valid, 1, 1, combined_def_bytes - 2, 0);
            assert_eq!(pages.len(), 1);
            assert!(!pages[0].includes_inserted_array);
            assert_eq!(pages[0].row_number, 0);
            let tail = queue.flush().unwrap();
            assert_eq!((tail.1, tail.2), (1, 1));
        }
    }

    #[test]
    fn test_would_flush_matches_compacted_slice_sizing() {
        // Parent holds 128 KiB of strings (> 64 KiB cache), while each 4-row slice
        // compacts to < 1 KiB. In copy mode (`keep_original_array = false`),
        // `would_flush` and `would_exceed_half_cache` must predict based on the
        // compacted slice rather than the parent buffer size.
        let parent: ArrayRef = Arc::new(StringArray::from_iter_values((0..4096).map(|_| {
            "0123456789abcdef0123456789abcdef" // 32 B * 4096 = 128 KiB
        })));
        assert!(parent.get_array_memory_size() > 64 * 1024);

        let mut copy_queue = AccumulationQueue::new(64 * 1024, 0, false);
        for i in 0..16 {
            let slice = parent.slice(i * 4, 4);
            assert!(
                !copy_queue.would_flush(&slice, 0, 0),
                "compacted narrow slice must not spuriously trigger would_flush"
            );
            assert!(
                !copy_queue.would_exceed_half_cache(&slice, 0, 0),
                "compacted narrow slice must not spuriously trigger would_exceed_half_cache"
            );
            assert!(
                copy_queue
                    .insert_with_pages_and_extra_bytes(slice, (i * 4) as u64, 4, 0, 0)
                    .is_empty()
            );
        }

        // In keep_original_array mode, the parent buffer is retained directly,
        // so `would_flush` must report true.
        let keep_queue = AccumulationQueue::new(64 * 1024, 0, true);
        let slice = parent.slice(0, 4);
        assert!(keep_queue.would_flush(&slice, 0, 0));
    }
}
