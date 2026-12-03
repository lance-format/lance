// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compact per-page chunk index for the mini-block structural encoding.
//!
//! The chunk index is stored on disk in an extremely compressed form that
//! requires a lot of CPU to work with.  However, extracting it out to its full
//! width can be RAM-intensive.  As a compromise we extract into a prefix-sum
//! array that we fit into `u32` if possible and we avoid storing per-block row
//! counts when those are redundant.  The scheduler looks chunks up by index
//! (byte range, leaf value count) and by row (which chunk holds a row).
//!
//! ```text
//! MiniBlockChunkIndex
//! |- base: u64                      absolute file position of the value buffer
//! |- byte_starts: PrefixSums        cumulative chunk byte sizes (all pages)
//! `- rows: RowMapping
//!    |- UniformFlat { .. }          flat page, uniform leaf chunking (arithmetic)
//!    |- Flat { value_starts }       flat page, non-uniform leaf chunking
//!    `- Nested(_)                   repetition present; rows tracked as prefix sums
//! ```

use std::ops::Range;

use arrow_buffer::bit_util;
use lance_core::cache::{Context, DeepSizeOf};
use lance_core::{Error, Result};

use crate::encodings::physical::try_vec_with_capacity;

/// Cumulative (prefix-sum) array of length `num_chunks + 1` (entry `0` is `0`,
/// the last entry is the grand total).  Stored as `u32` when the total fits,
/// else `u64`.
#[derive(Debug, DeepSizeOf)]
pub enum PrefixSums {
    U32(Vec<u32>),
    U64(Vec<u64>),
}

impl PrefixSums {
    /// Builds the cumulative array from per-chunk `deltas`.  `total` selects the
    /// storage width (callers must pass the true sum); `num_chunks` only pre-sizes.
    pub fn from_deltas(deltas: impl Iterator<Item = u64>, num_chunks: usize, total: u64) -> Self {
        if total <= u32::MAX as u64 {
            let mut values = Vec::with_capacity(num_chunks + 1);
            let mut acc = 0u32;
            values.push(0);
            for delta in deltas {
                acc += delta as u32;
                values.push(acc);
            }
            debug_assert_eq!(values.len(), num_chunks + 1);
            debug_assert_eq!(acc as u64, total);
            Self::U32(values)
        } else {
            let mut values = Vec::with_capacity(num_chunks + 1);
            let mut acc = 0u64;
            values.push(0);
            for delta in deltas {
                acc += delta;
                values.push(acc);
            }
            debug_assert_eq!(values.len(), num_chunks + 1);
            debug_assert_eq!(acc, total);
            Self::U64(values)
        }
    }

    /// Builds a `PrefixSums` from an already-cumulative array (`[0, .., total]`),
    /// narrowing to `u32` when the total fits.  Avoids the deltas buffer
    /// [`Self::from_deltas`] would need.
    fn from_prefix(prefix: Vec<u64>) -> Self {
        debug_assert!(!prefix.is_empty());
        debug_assert_eq!(prefix[0], 0);
        let total = prefix.last().copied().unwrap_or(0);
        if total <= u32::MAX as u64 {
            Self::U32(prefix.into_iter().map(|v| v as u32).collect())
        } else {
            Self::U64(prefix)
        }
    }

    /// Cumulative value at position `i` (i.e. the start of chunk `i`).
    pub fn get(&self, i: usize) -> u64 {
        match self {
            Self::U32(values) => values[i] as u64,
            Self::U64(values) => values[i],
        }
    }

    /// Start and end of chunk `i` (positions `i`, `i + 1`) behind one width
    /// match -- halves the branching of two `get` calls on the hot per-chunk path.
    pub fn get_pair(&self, i: usize) -> (u64, u64) {
        match self {
            Self::U32(values) => (values[i] as u64, values[i + 1] as u64),
            Self::U64(values) => (values[i], values[i + 1]),
        }
    }

    /// Number of chunks (array length minus the trailing total).
    pub fn num_chunks(&self) -> usize {
        match self {
            Self::U32(values) => values.len() - 1,
            Self::U64(values) => values.len() - 1,
        }
    }

    /// Size of chunk `i` (the delta between consecutive cumulative values).
    pub fn delta(&self, i: usize) -> u64 {
        let (start, end) = self.get_pair(i);
        end - start
    }

    /// Index of the chunk whose half-open span `[get(i), get(i+1))` contains
    /// `value`.  On an exact hit against a chunk start, returns the *first* chunk
    /// with that start (chunks can share a start row).
    pub fn find(&self, value: u64) -> usize {
        // Match the width once, then binary-search only the starts (not the
        // trailing total).  `partition_point` already yields the first of any
        // duplicated starts.  A malformed index can have no chunks at all, so
        // guard the empty array before indexing.
        match self {
            Self::U32(values) => {
                let starts = &values[..values.len().saturating_sub(1)];
                if starts.is_empty() {
                    return 0;
                }
                let idx = starts.partition_point(|&start| (start as u64) < value);
                if idx < starts.len() && starts[idx] as u64 == value {
                    idx
                } else {
                    idx.saturating_sub(1)
                }
            }
            Self::U64(values) => {
                let starts = &values[..values.len().saturating_sub(1)];
                if starts.is_empty() {
                    return 0;
                }
                let idx = starts.partition_point(|&start| start < value);
                if idx < starts.len() && starts[idx] == value {
                    idx
                } else {
                    idx.saturating_sub(1)
                }
            }
        }
    }
}

/// Leaf value counts per chunk, needed to decode.  Tracked only for nested
/// pages; flat pages read items off the row mapping (rows == items).
#[derive(Debug, DeepSizeOf)]
pub enum ItemCounts {
    /// Every non-last chunk holds the same number of values.
    Uniform {
        values_per_chunk: u64,
        last_chunk_values: u64,
    },
    /// `log2` of each chunk's value count, stored as one byte per chunk rather
    /// than the full count because this index stays cached in RAM; the last
    /// chunk is handled via `last_chunk_values`.
    PerChunkLog {
        logs: Vec<u8>,
        last_chunk_values: u64,
    },
}

impl ItemCounts {
    fn get(&self, i: usize, num_chunks: usize) -> u64 {
        match self {
            Self::Uniform {
                values_per_chunk,
                last_chunk_values,
            } => {
                if i == num_chunks.saturating_sub(1) {
                    *last_chunk_values
                } else {
                    *values_per_chunk
                }
            }
            Self::PerChunkLog {
                logs,
                last_chunk_values,
            } => {
                if i == num_chunks.saturating_sub(1) {
                    *last_chunk_values
                } else {
                    1u64 << logs[i]
                }
            }
        }
    }
}

/// Nested-page-only row metadata, boxed by [`RowMapping`] so flat page indices
/// do not carry its inline footprint.
#[derive(Debug)]
pub struct NestedRowMapping {
    row_starts: PrefixSums,
    has_trailer: Box<[u8]>,
    item_counts: ItemCounts,
}

impl DeepSizeOf for NestedRowMapping {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.row_starts.deep_size_of_children(context)
            + self.has_trailer.len()
            + self.item_counts.deep_size_of_children(context)
    }
}

/// How row ranges map onto chunks.
///
/// Flat pages have row == value index and no preamble/trailer.  Nested pages
/// track rows separately from leaf items and store a trailer bit per chunk; a
/// chunk's preamble is the previous chunk's trailer.
#[derive(Debug, DeepSizeOf)]
pub enum RowMapping {
    /// Flat page whose non-last chunks all hold `values_per_chunk` values, so
    /// row->chunk is pure arithmetic.
    UniformFlat {
        values_per_chunk: u64,
        last_chunk_values: u64,
    },
    /// Flat page with non-uniform chunk sizes; `value_starts` are the cumulative
    /// value counts (final entry == number of items in the page).
    Flat { value_starts: PrefixSums },
    /// Nested page.  `row_starts` are cumulative row counts (final entry ==
    /// number of rows in the page); `has_trailer[i]` is set when chunk `i` ends
    /// with a partial list.
    Nested(Box<NestedRowMapping>),
}

impl RowMapping {
    /// Builds a nested row mapping without inflating the flat enum variants.
    pub fn nested(row_starts: PrefixSums, has_trailer: Box<[u8]>, item_counts: ItemCounts) -> Self {
        Self::Nested(Box::new(NestedRowMapping {
            row_starts,
            has_trailer,
            item_counts,
        }))
    }
}

/// Compact per-page chunk index that avoids fully materializing the repetition
/// index into u64's to save RAM.  See the module docs for the layout.
#[derive(Debug, DeepSizeOf)]
pub struct MiniBlockChunkIndex {
    base: u64,
    byte_starts: PrefixSums,
    rows: RowMapping,
}

impl MiniBlockChunkIndex {
    pub fn new(base: u64, byte_starts: PrefixSums, rows: RowMapping) -> Self {
        Self {
            base,
            byte_starts,
            rows,
        }
    }

    /// Number of chunks in the page.
    pub fn num_chunks(&self) -> usize {
        self.byte_starts.num_chunks()
    }

    /// Absolute byte range of chunk `i` within the file.
    pub fn byte_range(&self, i: usize) -> Range<u64> {
        let (start, end) = self.byte_starts.get_pair(i);
        (self.base + start)..(self.base + end)
    }

    /// Number of leaf values in chunk `i` (passed to the value decompressor).
    pub fn items_in_chunk(&self, i: usize) -> u64 {
        let num_chunks = self.num_chunks();
        match &self.rows {
            RowMapping::UniformFlat {
                values_per_chunk,
                last_chunk_values,
            } => {
                if i == num_chunks.saturating_sub(1) {
                    *last_chunk_values
                } else {
                    *values_per_chunk
                }
            }
            RowMapping::Flat { value_starts } => value_starts.delta(i),
            RowMapping::Nested(mapping) => mapping.item_counts.get(i, num_chunks),
        }
    }

    /// Index of the chunk that contains `row`.
    pub fn find_chunk(&self, row: u64) -> usize {
        match &self.rows {
            RowMapping::UniformFlat {
                values_per_chunk, ..
            } => ((row / values_per_chunk) as usize).min(self.num_chunks().saturating_sub(1)),
            RowMapping::Flat { value_starts } => value_starts.find(row),
            RowMapping::Nested(mapping) => mapping.row_starts.find(row),
        }
    }

    /// First row (relative to the page) that begins in chunk `i`.
    pub fn first_row(&self, i: usize) -> u64 {
        match &self.rows {
            RowMapping::UniformFlat {
                values_per_chunk, ..
            } => i as u64 * values_per_chunk,
            RowMapping::Flat { value_starts } => value_starts.get(i),
            RowMapping::Nested(mapping) => mapping.row_starts.get(i),
        }
    }

    /// Number of rows that start in chunk `i`, including a trailer but not a
    /// preamble (the previous `starts_including_trailer`).
    pub fn rows_in_chunk(&self, i: usize) -> u64 {
        let num_chunks = self.num_chunks();
        match &self.rows {
            RowMapping::UniformFlat {
                values_per_chunk,
                last_chunk_values,
            } => {
                if i == num_chunks.saturating_sub(1) {
                    *last_chunk_values
                } else {
                    *values_per_chunk
                }
            }
            RowMapping::Flat { value_starts } => value_starts.delta(i),
            RowMapping::Nested(mapping) => mapping.row_starts.delta(i),
        }
    }

    /// Whether chunk `i` begins with a preamble (a continuation of the previous
    /// chunk's list).  Always false for flat pages; for nested pages this is the
    /// previous chunk's trailer.
    pub fn has_preamble(&self, i: usize) -> bool {
        match &self.rows {
            RowMapping::Nested(mapping) => {
                i > 0 && bit_util::get_bit(mapping.has_trailer.as_ref(), i - 1)
            }
            _ => false,
        }
    }

    /// Whether chunk `i` ends with a trailer (a partial list continued in the
    /// next chunk).  Always false for flat pages.
    pub fn has_trailer(&self, i: usize) -> bool {
        match &self.rows {
            RowMapping::Nested(mapping) => bit_util::get_bit(mapping.has_trailer.as_ref(), i),
            _ => false,
        }
    }

    /// Name of the active row-mapping variant, used to assert detection in tests.
    #[cfg(test)]
    pub fn row_mapping_debug(&self) -> &'static str {
        match &self.rows {
            RowMapping::UniformFlat { .. } => "uniform_flat",
            RowMapping::Flat { .. } => "flat",
            RowMapping::Nested(_) => "nested",
        }
    }

    /// Builds a nested index from raw repetition-index bytes, using placeholder
    /// byte offsets and item counts.  Only the row axis is populated, which is
    /// all the scheduler exercises.
    #[cfg(test)]
    pub fn new_nested_for_test(rep_bytes: &[u8], stride: usize) -> Self {
        let (row_starts, has_trailer) = parse_nested_rep(rep_bytes, stride);
        let num_chunks = row_starts.num_chunks();
        let byte_starts = PrefixSums::from_deltas(
            std::iter::repeat_n(8u64, num_chunks),
            num_chunks,
            8 * num_chunks as u64,
        );
        Self {
            base: 0,
            byte_starts,
            rows: RowMapping::nested(
                row_starts,
                has_trailer,
                ItemCounts::Uniform {
                    values_per_chunk: 1,
                    last_chunk_values: 1,
                },
            ),
        }
    }
}

/// Parses a mini-block repetition index into the compact nested row mapping.
///
/// Bytes are `u64`s in groups of `stride`; the first two are `ends` (lists
/// finishing in the chunk) and `partial` (leftover items).  Only cumulative row
/// starts and a trailer bit are kept: `has_preamble[i] = has_trailer[i-1]` and
/// `starts_including_trailer = ends + has_trailer - has_preamble`.
pub fn parse_nested_rep(rep_bytes: &[u8], stride: usize) -> (PrefixSums, Box<[u8]>) {
    // Read the two `u64`s per group straight from the little-endian bytes rather
    // than copying the buffer to reinterpret it.  The caller guarantees
    // `rep_bytes.len() % 8 == 0`, so the 8-byte windows stay in bounds.
    const WORD: usize = std::mem::size_of::<u64>();
    let read_word = |word_idx: usize| -> u64 {
        let byte = word_idx * WORD;
        u64::from_le_bytes(rep_bytes[byte..byte + WORD].try_into().unwrap())
    };
    let num_chunks = (rep_bytes.len() / WORD) / stride;

    let mut has_trailer_bits = vec![0u8; num_chunks.div_ceil(8)];
    // Accumulate the cumulative row starts in a single pass (entry 0 is 0, the
    // trailing entry is the total) so there is no separate deltas buffer.
    let mut row_starts = Vec::with_capacity(num_chunks + 1);
    row_starts.push(0u64);
    let mut acc = 0u64;
    let mut chunk_has_preamble = false;

    for i in 0..num_chunks {
        let base_idx = i * stride;
        let ends = read_word(base_idx);
        let partial = read_word(base_idx + 1);

        let has_trailer = partial > 0;
        let starts_including_trailer = ends + (has_trailer as u64) - (chunk_has_preamble as u64);

        if has_trailer {
            bit_util::set_bit(&mut has_trailer_bits, i);
        }
        acc += starts_including_trailer;
        row_starts.push(acc);

        chunk_has_preamble = has_trailer;
    }

    (
        PrefixSums::from_prefix(row_starts),
        has_trailer_bits.into_boxed_slice(),
    )
}

/// Builds the compact row mapping from one `(row ends, has trailer)` entry per chunk.
///
/// Every step is checked so a corrupt index becomes an error rather than a wrong
/// mapping, and the entries must cover exactly `page_rows` top-level rows with no
/// trailing continuation of the last row.
pub(super) fn build_checked_nested_rep(
    entries: impl ExactSizeIterator<Item = Result<(u64, bool)>>,
    page_rows: u64,
) -> Result<(PrefixSums, Box<[u8]>)> {
    fn accumulate<T: TryFrom<u64>>(
        entries: impl ExactSizeIterator<Item = Result<(u64, bool)>>,
        page_rows: u64,
        trailer_bits: &mut [u8],
    ) -> Result<Vec<T>> {
        let capacity = (entries.len() as u64).checked_add(1).ok_or_else(|| {
            Error::corrupt_file_named("miniblock repetition index", "row start count overflows")
        })?;
        let mut row_starts = try_vec_with_capacity(capacity, "Mini-block row starts")?;
        let mut total = 0_u64;
        let mut has_preamble = false;
        for (chunk, entry) in entries.enumerate() {
            let (ends, has_trailer) = entry?;
            let invalid_mapping = || {
                Error::corrupt_file_named(
                    "miniblock repetition index",
                    format!(
                        "invalid row mapping for chunk {chunk}: ends={ends}, preamble={has_preamble}, trailer={has_trailer}, first_row={total}"
                    ),
                )
            };
            let starts = ends
                .checked_add(u64::from(has_trailer))
                .and_then(|ends_and_trailer| ends_and_trailer.checked_sub(u64::from(has_preamble)))
                .ok_or_else(invalid_mapping)?;
            // A chunk holds at least one event, so it ends a row, continues one, or
            // both.  A chunk that does neither cannot be a real chunk.
            if starts == 0 && !has_preamble {
                return Err(invalid_mapping());
            }
            let next_row = total
                .checked_add(starts)
                .filter(|&row| row <= page_rows)
                .ok_or_else(invalid_mapping)?;
            row_starts.push(T::try_from(total).map_err(|_| invalid_mapping())?);
            total = next_row;
            if has_trailer {
                bit_util::set_bit(trailer_bits, chunk);
            }
            has_preamble = has_trailer;
        }
        if total != page_rows || has_preamble {
            return Err(Error::corrupt_file_named(
                "miniblock repetition index",
                format!(
                    "expected {page_rows} rows with no final trailer, got {total} rows and final trailer={has_preamble}"
                ),
            ));
        }
        row_starts.push(T::try_from(total).map_err(|_| {
            Error::corrupt_file_named(
                "miniblock repetition index",
                "row count exceeds index width",
            )
        })?);
        Ok(row_starts)
    }

    let bitmap_len = entries.len().div_ceil(8);
    let mut trailer_bits = try_vec_with_capacity(bitmap_len as u64, "Mini-block trailer bitmap")?;
    trailer_bits.resize(bitmap_len, 0);
    // Choose the width before decoding so the reader never builds another row array to narrow it.
    let row_starts = if u32::try_from(page_rows).is_ok() {
        PrefixSums::U32(accumulate::<u32>(entries, page_rows, &mut trailer_bits)?)
    } else {
        PrefixSums::U64(accumulate::<u64>(entries, page_rows, &mut trailer_bits)?)
    };
    Ok((row_starts, trailer_bits.into_boxed_slice()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::LanceBuffer;

    /// Reference decode: the previous per-block repetition index, used as an
    /// oracle for the compact `parse_nested_rep`.
    struct RefBlock {
        first_row: u64,
        starts_including_trailer: u64,
        has_preamble: bool,
        has_trailer: bool,
    }

    fn reference_decode(rep_bytes: &[u8], stride: usize) -> Vec<RefBlock> {
        let buffer = LanceBuffer::from(rep_bytes.to_vec());
        let u64_slice = buffer.borrow_to_typed_slice::<u64>();
        let n = u64_slice.len() / stride;
        let mut blocks = Vec::with_capacity(n);
        let mut chunk_has_preamble = false;
        let mut offset = 0u64;
        for i in 0..n {
            let base_idx = i * stride;
            let ends = u64_slice[base_idx];
            let partial = u64_slice[base_idx + 1];
            let has_trailer = partial > 0;
            let starts_including_trailer =
                ends + (has_trailer as u64) - (chunk_has_preamble as u64);
            blocks.push(RefBlock {
                first_row: offset,
                starts_including_trailer,
                has_preamble: chunk_has_preamble,
                has_trailer,
            });
            chunk_has_preamble = has_trailer;
            offset += starts_including_trailer;
        }
        blocks
    }

    fn rep_bytes(values: &[u64]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn test_prefix_sums_u32() {
        let sums = PrefixSums::from_deltas([2u64, 3, 5].into_iter(), 3, 10);
        assert!(matches!(sums, PrefixSums::U32(_)));
        assert_eq!(sums.num_chunks(), 3);
        assert_eq!(sums.get(0), 0);
        assert_eq!(sums.get(1), 2);
        assert_eq!(sums.get(3), 10);
        assert_eq!(sums.delta(1), 3);
    }

    #[test]
    fn test_prefix_sums_u64_selected_by_total() {
        let big = u32::MAX as u64 + 1;
        let sums = PrefixSums::from_deltas([big].into_iter(), 1, big);
        assert!(matches!(sums, PrefixSums::U64(_)));
        assert_eq!(sums.get(1), big);
    }

    #[test]
    fn test_prefix_sums_find() {
        // Chunk starts: 0, 5, 5, 12 (a zero-width chunk creates a duplicate start)
        let sums = PrefixSums::from_deltas([5u64, 0, 7].into_iter(), 3, 12);
        // Inside the first chunk
        assert_eq!(sums.find(3), 0);
        // Exact match on a duplicated start returns the first such chunk
        assert_eq!(sums.find(5), 1);
        // Inside the last chunk
        assert_eq!(sums.find(11), 2);
        // Start of the first chunk
        assert_eq!(sums.find(0), 0);
    }

    #[test]
    fn test_parse_nested_rep_matches_reference() {
        let cases: Vec<Vec<u64>> = vec![
            vec![5, 2, 3, 0, 4, 7, 2, 0],
            vec![5, 2, 3, 3, 20, 0],
            vec![0, 5, 0, 3, 10, 0],
            vec![1, 0],
        ];
        for values in cases {
            let bytes = rep_bytes(&values);
            let reference = reference_decode(&bytes, 2);
            let (row_starts, has_trailer) = parse_nested_rep(&bytes, 2);
            assert_eq!(row_starts.num_chunks(), reference.len());
            assert_eq!(has_trailer.len(), reference.len().div_ceil(8));
            for (i, block) in reference.iter().enumerate() {
                assert_eq!(row_starts.get(i), block.first_row, "first_row[{i}]");
                assert_eq!(
                    row_starts.delta(i),
                    block.starts_including_trailer,
                    "starts_including_trailer[{i}]"
                );
                assert_eq!(
                    bit_util::get_bit(has_trailer.as_ref(), i),
                    block.has_trailer,
                    "has_trailer[{i}]"
                );
                let derived_preamble = i > 0 && bit_util::get_bit(has_trailer.as_ref(), i - 1);
                assert_eq!(derived_preamble, block.has_preamble, "has_preamble[{i}]");
            }
        }
    }

    #[test]
    fn flat_row_mapping_does_not_inline_nested_state() {
        assert!(
            std::mem::size_of::<RowMapping>() < std::mem::size_of::<NestedRowMapping>(),
            "flat row mappings should only store a pointer to nested-only state"
        );
    }

    #[test]
    fn find_handles_an_empty_index() {
        // A malformed page can produce a chunk index with no chunks, i.e. a
        // prefix-sum array holding only the trailing total.
        assert_eq!(PrefixSums::U32(vec![0]).find(0), 0);
        assert_eq!(PrefixSums::U32(vec![0]).find(7), 0);
        assert_eq!(PrefixSums::U64(vec![0]).find(0), 0);
        assert_eq!(PrefixSums::U64(vec![0]).find(7), 0);
    }
}
