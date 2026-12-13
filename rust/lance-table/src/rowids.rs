// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
//! Indices for mapping row ids to their corresponding addresses.
//!
//! Each fragment in a table has a [RowIdSequence] that contains the row ids
//! in the order they appear in the fragment. The [RowIdIndex] aggregates these
//! sequences and maps row ids to their corresponding addresses across the
//! whole dataset.
//!
//! [RowIdSequence]s are serialized individually and stored in the fragment
//! metadata. Use [read_row_ids] and [write_row_ids] to read and write these
//! sequences. The on-disk format is designed to align well with the in-memory
//! representation, to avoid unnecessary deserialization.
use std::ops::{Range, RangeInclusive};
// TODO: replace this with Arrow BooleanBuffer.

// These are all internal data structures, and are private.
mod bitmap;
mod encoded_array;
mod index;
mod offsets;
mod runs;
pub mod segment;
mod serde;
pub mod version;
mod wire_index;
mod wire_lookup;

use lance_core::deepsize::DeepSizeOf;
// These are the public API.
pub use index::FragmentRowIdIndex;
pub use index::RowIdIndex;
use lance_core::{Error, Result};
use lance_io::ReadBatchParams;
use lance_select::{RowAddrMask, RowAddrTreeMap, RowSetOps};
pub use offsets::{FragmentRowOffset, compute_row_offset_array};
pub use serde::{is_range_only_inline, parse_single_inline_range, read_row_ids, write_row_ids};
pub use wire_index::InlineRangeWireIndex;
#[doc(hidden)]
pub use wire_lookup::{
    INLINE_WIRE_LOOKUP_MAX_BYTES, INLINE_WIRE_LOOKUP_MAX_SEGMENTS, InlineRowIdSpan,
    inspect_inline_row_id_span, is_first_segment_wire_range, lookup_inline_row_ids,
};

use crate::utils::LanceIteratorExtension;
use roaring::RoaringTreemap;
use segment::{SegmentCursorState, U64Segment};
use tracing::instrument;

/// A sequence of row ids.
///
/// Row ids are u64s that:
///
/// 1. Are **unique** within a table (except for tombstones)
/// 2. Are *often* but not always sorted and/or contiguous.
///
/// This sequence of row ids is optimized to be compact when the row ids are
/// contiguous and sorted. However, it does not require that the row ids are
/// contiguous or sorted.
///
/// We can make optimizations that assume uniqueness.
#[derive(Debug, Clone, DeepSizeOf, PartialEq, Eq, Default)]
pub struct RowIdSequence(Vec<U64Segment>);

/// Stateful reader for selections that usually advance through a sequence.
///
/// Streaming readers reuse this cursor across record batches. If a later
/// selection moves backwards then the cursor rewinds before continuing.
#[derive(Debug, Default)]
pub(crate) struct RowIdSequenceCursor {
    segment_idx: usize,
    rows_passed: usize,
    segment_len: Option<usize>,
    segment_cursor: SegmentCursorState,
    last_index: Option<usize>,
}

impl RowIdSequenceCursor {
    fn advance_segment(&mut self) {
        self.rows_passed += self.segment_len.unwrap_or_default();
        self.segment_idx += 1;
        self.segment_len = None;
        self.segment_cursor = SegmentCursorState::default();
    }

    fn get(&mut self, sequence: &RowIdSequence, index: usize) -> Option<u64> {
        if index < self.rows_passed || self.last_index.is_some_and(|last| index < last) {
            *self = Self::default();
        }
        self.last_index = Some(index);

        loop {
            let segment = sequence.0.get(self.segment_idx)?;
            let segment_len = *self.segment_len.get_or_insert_with(|| segment.len());
            let local_index = index - self.rows_passed;
            if local_index < segment_len {
                return self.segment_cursor.get(segment, local_index);
            }
            self.advance_segment();
        }
    }

    fn extend_range(
        &mut self,
        sequence: &RowIdSequence,
        selection: Range<usize>,
        row_ids: &mut Vec<u64>,
    ) {
        if selection.is_empty() {
            return;
        }
        if selection.start < self.rows_passed
            || self.last_index.is_some_and(|last| selection.start < last)
        {
            *self = Self::default();
        }
        self.last_index = Some(selection.end - 1);

        let mut index = selection.start;
        while index < selection.end {
            let Some(segment) = sequence.0.get(self.segment_idx) else {
                break;
            };
            let segment_len = *self.segment_len.get_or_insert_with(|| segment.len());
            let local_start = index - self.rows_passed;
            if local_start >= segment_len {
                self.advance_segment();
                continue;
            }

            let count = (selection.end - index).min(segment_len - local_start);
            let local_end = local_start + count;
            self.segment_cursor
                .extend_range(segment, local_start..local_end, row_ids);
            index += count;
            if local_end == segment_len {
                self.advance_segment();
            }
        }
    }

    // Keep the sparse loop in `extend_range` unchanged. Sharing this loop with
    // the dense decoder measurably slows sparse system-only scans.
    fn extend_dense_range(
        &mut self,
        sequence: &RowIdSequence,
        selection: Range<usize>,
        row_ids: &mut Vec<u64>,
    ) {
        if selection.is_empty() {
            return;
        }
        if selection.start < self.rows_passed
            || self.last_index.is_some_and(|last| selection.start < last)
        {
            *self = Self::default();
        }
        self.last_index = Some(selection.end - 1);

        let mut index = selection.start;
        while index < selection.end {
            let Some(segment) = sequence.0.get(self.segment_idx) else {
                break;
            };
            let segment_len = *self.segment_len.get_or_insert_with(|| segment.len());
            let local_start = index - self.rows_passed;
            if local_start >= segment_len {
                self.advance_segment();
                continue;
            }

            let count = (selection.end - index).min(segment_len - local_start);
            let local_end = local_start + count;
            self.segment_cursor
                .extend_dense_range(segment, local_start..local_end, row_ids);
            index += count;
            if local_end == segment_len {
                self.advance_segment();
            }
        }
    }
}

impl std::fmt::Display for RowIdSequence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut iter = self.iter();
        let mut first_10 = Vec::new();
        let mut last_10 = Vec::new();
        for row_id in iter.by_ref() {
            first_10.push(row_id);
            if first_10.len() > 10 {
                break;
            }
        }

        while let Some(row_id) = iter.next_back() {
            last_10.push(row_id);
            if last_10.len() > 10 {
                break;
            }
        }
        last_10.reverse();

        let theres_more = iter.next().is_some();

        write!(f, "[")?;
        for row_id in first_10 {
            write!(f, "{}", row_id)?;
        }
        if theres_more {
            write!(f, ", ...")?;
        }
        for row_id in last_10 {
            write!(f, ", {}", row_id)?;
        }
        write!(f, "]")
    }
}

impl From<Range<u64>> for RowIdSequence {
    fn from(range: Range<u64>) -> Self {
        Self(vec![U64Segment::Range(range)])
    }
}

impl From<&[u64]> for RowIdSequence {
    fn from(row_ids: &[u64]) -> Self {
        Self(vec![U64Segment::from_slice(row_ids)])
    }
}

/// Return some value that appears more than once in `row_ids`, if any.
///
/// The already-sorted case is the common one for row id sequences, and is
/// checked in a single pass without allocating.
fn find_duplicate(row_ids: &[u64]) -> Option<u64> {
    if row_ids.windows(2).all(|pair| pair[0] < pair[1]) {
        return None;
    }
    let mut sorted = row_ids.to_vec();
    sorted.sort_unstable();
    sorted
        .windows(2)
        .find(|pair| pair[0] == pair[1])
        .map(|pair| pair[0])
}

impl RowIdSequence {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a sequence from row ids, rejecting duplicates within the sequence.
    ///
    /// The segment encodings represent a sorted run as a range plus its holes,
    /// so a repeated value would be silently encoded as a shorter sequence with
    /// a spurious hole. Callers assembling a sequence from untrusted input
    /// should use this instead of the infallible `From` conversions, which
    /// assume uniqueness.
    ///
    /// Row ids must also be unique across the dataset. That is not checked
    /// here, and commit does not re-check it either.
    pub fn try_from_iter(row_ids: impl IntoIterator<Item = u64>) -> Result<Self> {
        let row_ids: Vec<u64> = row_ids.into_iter().collect();
        if row_ids.is_empty() {
            return Ok(Self::new());
        }
        if let Some(duplicate) = find_duplicate(&row_ids) {
            return Err(Error::invalid_input(format!(
                "Row ids must be unique, but row id {} appears more than once in the sequence of {} row ids",
                duplicate,
                row_ids.len()
            )));
        }
        Ok(Self(vec![U64Segment::from_iter(row_ids)]))
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = u64> + '_ {
        self.0.iter().flat_map(|segment| segment.iter())
    }

    pub fn len(&self) -> u64 {
        self.0.iter().map(|segment| segment.len() as u64).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The row ids as a set, for comparing sequences by membership rather
    /// than by their bounding ranges. A contiguous segment is inserted as one
    /// range.
    pub fn to_treemap(&self) -> RoaringTreemap {
        let mut set = RoaringTreemap::new();
        for segment in &self.0 {
            match segment {
                U64Segment::Range(range) => {
                    set.insert_range(range.clone());
                }
                other => set.extend(other.iter()),
            }
        }
        set
    }

    /// Returns the bounding range `[min, max]` across all row IDs in this sequence,
    /// or `None` if the sequence contains no values.
    ///
    /// This is a conservative bounding box: a value falling within the returned range
    /// is not guaranteed to exist in the sequence (segments may be sparse), but any
    /// value that *does* exist is guaranteed to fall within the range.  This makes
    /// the result suitable as a cheap pre-filter before a full scan.
    pub fn row_id_range(&self) -> Option<RangeInclusive<u64>> {
        let min = self
            .0
            .iter()
            .filter_map(|s| s.range())
            .map(|r| *r.start())
            .min()?;
        let max = self
            .0
            .iter()
            .filter_map(|s| s.range())
            .map(|r| *r.end())
            .max()?;
        Some(min..=max)
    }

    /// Combines this row id sequence with another row id sequence.
    pub fn extend(&mut self, other: Self) {
        // If the last element of this sequence and the first element of next
        // sequence are ranges, we might be able to combine them into a single
        // range.
        if let (Some(U64Segment::Range(range1)), Some(U64Segment::Range(range2))) =
            (self.0.last(), other.0.first())
            && range1.end == range2.start
        {
            let new_range = U64Segment::Range(range1.start..range2.end);
            self.0.pop();
            self.0.push(new_range);
            self.0.extend(other.0.into_iter().skip(1));
            return;
        }
        // TODO: add other optimizations, such as combining two RangeWithHoles.
        self.0.extend(other.0);
    }

    /// The same ids, in sequence order, in the smallest wire encoding every
    /// reader understands.
    ///
    /// Compaction and update encode each segment on its own and never split
    /// one, so a segment whose ids came from far-apart source fragments spans
    /// billions of slots: a bitmap is infeasible, a hole array huge, and it
    /// falls back to a sorted array at four bytes per id. This cuts the
    /// sequence into runs of consecutive ids and, per chunk of 64K ids that
    /// has holes, keeps the cheapest of plain `Range` segments, a hole array,
    /// a bitmap or a sorted array; hole-free stretches become one `Range`.
    ///
    /// Unsorted `Array` segments are kept as they are; the other kinds are
    /// sorted, so the result is never much larger than the input: at most the
    /// piece breakers below. Readers without the compact in-memory `Ranges`
    /// form are slow on many `Range` segments, which is why only tables that
    /// opted in get this (see [`crate::transaction::RANGE_SEGMENTS_CONFIG_KEY`]).
    ///
    /// Every piece (a stretch more than 64K ids past the previous one) opens
    /// with a one-id `RangeWithHoles`, so no reader folds `Range` runs across
    /// the gap into one `Ranges` covering every piece in between; the rest of
    /// the stretch stays a plain `Range`, which the row id index keeps compact.
    pub fn reencode(&self) -> Self {
        // `Range` cannot hold an exclusive end past u64::MAX.
        if self
            .row_id_range()
            .is_some_and(|range| *range.end() == u64::MAX)
        {
            return self.clone();
        }
        let mut encoder = ChunkEncoder::default();
        for segment in &self.0 {
            // Unsorted ids have no runs to speak of: a `Range` per id would
            // be larger, and an array breaks a fold by itself.
            if matches!(segment, U64Segment::Array(_)) {
                encoder.push_verbatim(segment.clone());
                continue;
            }
            for run in segment.runs() {
                encoder.push_run(run);
            }
        }
        Self(encoder.finish())
    }

    /// Whether `Range` runs of this sequence lie more than a chunk apart with
    /// nothing but `Range` runs between them, so a reader folds them into one
    /// `Ranges` covering the gap. [`Self::reencode`] opens every piece with
    /// another kind, so its output never does.
    pub(crate) fn range_runs_span_a_gap(&self) -> bool {
        let mut previous_end: Option<u64> = None;
        for segment in &self.0 {
            if !matches!(segment, U64Segment::Range(_) | U64Segment::Ranges { .. }) {
                previous_end = None;
                continue;
            }
            for run in segment.runs() {
                if let Some(end) = previous_end
                    && run.start > end
                    && run.start - end > REENCODE_CHUNK_IDS
                {
                    return true;
                }
                previous_end = Some(run.end);
            }
        }
        false
    }

    /// Remove a set of row ids from the sequence.
    pub fn delete(&mut self, row_ids: impl IntoIterator<Item = u64>) {
        // Order the row ids by position in which they appear in the sequence.
        let (row_ids, offsets) = self.find_ids(row_ids);

        let capacity = self.0.capacity();
        let old_segments = std::mem::replace(&mut self.0, Vec::with_capacity(capacity));
        let mut remaining_segments = old_segments.as_slice();

        for (segment_idx, range) in offsets {
            let segments_handled = old_segments.len() - remaining_segments.len();
            let segments_to_add = segment_idx - segments_handled;
            self.0
                .extend_from_slice(&remaining_segments[..segments_to_add]);
            remaining_segments = &remaining_segments[segments_to_add..];

            let segment;
            (segment, remaining_segments) = remaining_segments.split_first().unwrap();

            let segment_ids = &row_ids[range];
            self.0.push(segment.delete(segment_ids));
        }

        // Add the remaining segments.
        self.0.extend_from_slice(remaining_segments);
    }

    /// Delete row ids by position.
    pub fn mask(&mut self, positions: impl IntoIterator<Item = u32>) -> Result<()> {
        if let [segment] = self.0.as_mut_slice() {
            // The physical offset starts at zero. Collecting the accepted
            // prefix directly can reuse an owned input vector's allocation.
            let cutoff = segment.len() as u32;
            let local_positions: Vec<_> = positions
                .into_iter()
                .take_while(|&position| position < cutoff)
                .collect();
            if !local_positions.is_empty() {
                segment.mask(&local_positions);
            }
            if segment.is_empty() {
                self.0.clear();
            }
            return Ok(());
        }

        let mut local_positions = Vec::new();
        let mut positions_iter = positions.into_iter();
        let mut curr_position = positions_iter.next();
        let mut offset = 0;
        let mut cutoff = 0;

        for segment in &mut self.0 {
            // Make vector of local positions
            cutoff += segment.len() as u32;
            while let Some(position) = curr_position {
                if position >= cutoff {
                    break;
                }
                local_positions.push(position - offset);
                curr_position = positions_iter.next();
            }

            if !local_positions.is_empty() {
                segment.mask(&local_positions);
                local_positions.clear();
            }
            offset = cutoff;
        }

        self.0.retain(|segment| !segment.is_empty());

        Ok(())
    }

    /// Find the row ids in the sequence.
    ///
    /// Returns the row ids sorted by their appearance in the sequence.
    /// Also returns the segment index and the range where that segment's
    /// row id matches are found in the returned row id vector.
    fn find_ids(
        &self,
        row_ids: impl IntoIterator<Item = u64>,
    ) -> (Vec<u64>, Vec<(usize, Range<usize>)>) {
        // Often, the row ids will already be provided in the order they appear.
        // So the optimal way to search will be to cycle through rather than
        // restarting the search from the beginning each time.
        let mut segment_iter = self.0.iter().enumerate().cycle();

        let mut segment_matches = vec![Vec::new(); self.0.len()];

        row_ids.into_iter().for_each(|row_id| {
            let mut i = 0;
            // If we've cycled through all segments, we know the row id is not in the sequence.
            while i < self.0.len() {
                let (segment_idx, segment) = segment_iter.next().unwrap();
                if segment.range().is_some_and(|range| range.contains(&row_id))
                    && let Some(offset) = segment.position(row_id)
                {
                    segment_matches.get_mut(segment_idx).unwrap().push(offset);
                    // The row id was not found it the segment. It might be in a later segment.
                }
                i += 1;
            }
        });
        for matches in &mut segment_matches {
            matches.sort_unstable();
        }

        let mut offset = 0;
        let segment_ranges = segment_matches
            .iter()
            .enumerate()
            .filter(|(_, matches)| !matches.is_empty())
            .map(|(segment_idx, matches)| {
                let range = offset..offset + matches.len();
                offset += matches.len();
                (segment_idx, range)
            })
            .collect();
        let row_ids = segment_matches
            .into_iter()
            .enumerate()
            .flat_map(|(segment_idx, offset)| {
                offset
                    .into_iter()
                    .map(move |offset| self.0[segment_idx].get(offset).unwrap())
            })
            .collect();

        (row_ids, segment_ranges)
    }

    pub fn slice(&self, offset: usize, len: usize) -> RowIdSeqSlice<'_> {
        if len == 0 {
            return RowIdSeqSlice {
                segments: &[],
                offset_start: 0,
                offset_last: 0,
            };
        }

        // Find the starting position
        let mut offset_start = offset;
        let mut segment_offset = 0;
        for segment in &self.0 {
            let segment_len = segment.len();
            if offset_start < segment_len {
                break;
            }
            offset_start -= segment_len;
            segment_offset += 1;
        }

        // Find the ending position
        let mut offset_last = offset_start + len;
        let mut segment_offset_last = segment_offset;
        for segment in &self.0[segment_offset..] {
            let segment_len = segment.len();
            if offset_last <= segment_len {
                break;
            }
            offset_last -= segment_len;
            segment_offset_last += 1;
        }

        RowIdSeqSlice {
            segments: &self.0[segment_offset..=segment_offset_last],
            offset_start,
            offset_last,
        }
    }

    /// Get the row id at the given index.
    ///
    /// If the index is out of bounds, this will return None.
    /// The segments backing the sequence, in offset order.
    pub fn segments(&self) -> &[U64Segment] {
        &self.0
    }

    pub fn get(&self, index: usize) -> Option<u64> {
        let mut offset = 0;
        for segment in &self.0 {
            let segment_len = segment.len();
            if index < offset + segment_len {
                return segment.get(index - offset);
            }
            offset += segment_len;
        }
        None
    }

    /// Get row ids from the sequence based on the provided _sorted_ offsets
    ///
    /// Any out of bounds offsets will be ignored
    ///
    /// # Panics
    ///
    /// If the input selection is not sorted, this function will panic
    pub fn select<'a>(
        &'a self,
        selection: impl Iterator<Item = usize> + 'a,
    ) -> impl Iterator<Item = u64> + 'a {
        let mut cursor = RowIdSequenceCursor::default();
        let mut last_index = None;
        selection.filter_map(move |index| {
            if last_index.is_some_and(|last| index < last) {
                panic!("Selection is not sorted");
            }
            last_index = Some(index);
            cursor.get(self, index)
        })
    }

    pub(crate) fn cursor(&self) -> RowIdSequenceCursor {
        RowIdSequenceCursor::default()
    }

    /// Choose the dense decoder once for a stream and reuse its cardinality.
    ///
    /// A stream uses one decoder for its lifetime, so multi-segment sequences
    /// conservatively retain the sparse path. For a single bitmap segment, the
    /// cardinality computed for the density decision seeds the cursor instead
    /// of scanning the bitmap again on the first batch.
    pub(crate) fn cursor_with_dense_range_expansion(&self) -> (RowIdSequenceCursor, bool) {
        let mut cursor = self.cursor();
        let [segment @ U64Segment::RangeWithBitmap { .. }] = self.0.as_slice() else {
            return (cursor, false);
        };
        let segment_len = segment.len();
        cursor.segment_len = Some(segment_len);
        let use_dense_range_expansion = segment.use_dense_range_expansion(segment_len);
        (cursor, use_dense_range_expansion)
    }

    /// Get a contiguous range of row ids while preserving scan state from a
    /// previous call.
    pub(crate) fn select_range_with_cursor(
        &self,
        cursor: &mut RowIdSequenceCursor,
        selection: Range<usize>,
    ) -> Vec<u64> {
        let mut row_ids = Vec::with_capacity(selection.len());
        cursor.extend_range(self, selection, &mut row_ids);
        row_ids
    }

    /// Get a contiguous range from a sequence whose bitmap segments are dense.
    pub(crate) fn select_dense_range_with_cursor(
        &self,
        cursor: &mut RowIdSequenceCursor,
        selection: Range<usize>,
    ) -> Vec<u64> {
        let mut row_ids = Vec::with_capacity(selection.len());
        cursor.extend_dense_range(self, selection, &mut row_ids);
        row_ids
    }

    /// Get row ids while preserving scan state from a previous call.
    ///
    /// Decreasing offsets are supported by rewinding the cursor. This matters
    /// for take requests, whose indices are not required to be sorted.
    pub(crate) fn select_with_cursor<'a>(
        &'a self,
        cursor: &'a mut RowIdSequenceCursor,
        selection: impl Iterator<Item = usize> + 'a,
    ) -> impl Iterator<Item = u64> + 'a {
        selection.filter_map(move |index| cursor.get(self, index))
    }

    /// Given a mask of row ids, calculate the offset ranges of the row ids that are present
    /// in the sequence.
    ///
    /// For example, given a mask that selects all even ids and a sequence that is
    /// [80..85, 86..90, 14]
    ///
    /// this will return [0, 2, 4, 5, 7, 9]
    /// because the range expands to
    ///
    /// [80, 81, 82, 83, 84, 86, 87, 88, 89, 14] with offsets
    /// [ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9]
    ///
    /// This function is useful when determining which row offsets to read from a fragment given
    /// a mask.
    #[instrument(level = "debug", skip_all)]
    pub fn mask_to_offset_ranges(&self, mask: &RowAddrMask) -> Vec<Range<u64>> {
        let mut offset = 0;
        let mut ranges = Vec::new();
        let finite_allow_list = mask
            .allow_list()
            .and_then(|allow_list| allow_list.len().map(|len| (allow_list, len)));
        // Bitmap segment count/span and the shared selection below are
        // computed lazily on the first bitmap segment: masks and sequences
        // that never reach the per-id path pay nothing extra.
        let mut bitmap_info: Option<(u64, u64)> = None;
        let mut shared_cache: Option<Option<Vec<u64>>> = None;
        for segment in &self.0 {
            match segment {
                U64Segment::Range(range) => {
                    let mut ids = RowAddrTreeMap::from(range.clone());
                    ids.mask(mask);
                    // Range-aware path: walk the bitmap's runs directly via
                    // iter_runs so the per-row cost collapses to per-run cost.
                    let mut cur: Option<Range<u64>> = None;
                    for (fragment, run) in ids.iter_runs() {
                        let frag = u64::from(fragment);
                        let run_start = (frag << 32) | u64::from(*run.start());
                        let run_end_excl = (frag << 32) + u64::from(*run.end()) + 1;
                        let start = run_start - range.start + offset;
                        let end = run_end_excl - range.start + offset;
                        match cur.as_mut() {
                            Some(c) if c.end == start => c.end = end,
                            Some(c) => {
                                ranges.push(std::mem::replace(c, start..end));
                            }
                            None => cur = Some(start..end),
                        }
                    }
                    if let Some(c) = cur {
                        ranges.push(c);
                    }
                    offset += range.end - range.start;
                }
                U64Segment::RangeWithHoles { range, holes } => {
                    let offset_start = offset;
                    let mut ids = RowAddrTreeMap::from(range.clone());
                    offset += range.end - range.start;
                    for hole in holes.iter() {
                        if ids.remove(hole) {
                            offset -= 1;
                        }
                    }
                    ids.mask(mask);

                    // Sadly we can't just subtract the offset because of the holes
                    let mut sorted_holes = holes.clone().into_iter().collect::<Vec<_>>();
                    sorted_holes.sort_unstable();
                    let mut next_holes_iter = sorted_holes.into_iter().peekable();
                    let mut holes_passed = 0;
                    ranges.extend(GroupingIterator::new(ids.into_addr_iter().map(|addr| {
                        while let Some(next_hole) = next_holes_iter.peek() {
                            if *next_hole < addr {
                                next_holes_iter.next();
                                holes_passed += 1;
                            } else {
                                break;
                            }
                        }
                        addr - range.start + offset_start - holes_passed
                    })));
                }
                U64Segment::RangeWithBitmap { range, bitmap } => {
                    // When the mask is a finite allow-list, walk the selected
                    // ids directly instead of materializing the whole range.
                    // `row_addrs()` yields addresses in sorted order, so bitmap
                    // prefix counts accumulate incrementally. Per-id work grows
                    // with the selection size while the range path grows with
                    // the bitmap span, so selections broader than the span keep
                    // the old range-based path below (a heuristic holding each
                    // call near the old cost), as do masks without finite
                    // cardinality (e.g. full-fragment markers).
                    if let Some((allow_list, num_selected)) = finite_allow_list {
                        // Count/span computed once, on first use, so masks and
                        // sequences that never take this path pay nothing extra.
                        let (bitmap_segments, bitmap_span) =
                            *bitmap_info.get_or_insert_with(|| {
                                let mut info = (0u64, 0u64);
                                for segment in &self.0 {
                                    if let U64Segment::RangeWithBitmap { range, .. } = segment {
                                        info.0 += 1;
                                        info.1 += range.end - range.start;
                                    }
                                }
                                info
                            });
                        if num_selected <= bitmap_span {
                            // Rescanning the whole selection in every bitmap
                            // segment would cost O(segments x selected). With
                            // more than one bitmap segment, the sorted selection
                            // is materialized once so each segment only visits
                            // its own id range (binary search); a single bitmap
                            // segment streams the selection directly with no copy.
                            let offset_start = offset;
                            if bitmap_segments > 1 {
                                let cached = shared_cache.get_or_insert_with(|| {
                                    allow_list
                                        .row_addrs()
                                        .map(|selected| selected.map(u64::from).collect())
                                });
                                if let Some(ids) = cached {
                                    offset += bitmap.count_ones() as u64;
                                    let start = ids.partition_point(|id| *id < range.start);
                                    let end = ids.partition_point(|id| *id < range.end);
                                    ranges.extend(bitmap_selected_offsets(
                                        ids[start..end].iter().copied(),
                                        range,
                                        bitmap,
                                        offset_start,
                                    ));
                                    continue;
                                }
                            } else if let Some(selected) = allow_list.row_addrs() {
                                offset += bitmap.count_ones() as u64;
                                let in_range = selected.filter_map(|address| {
                                    let row_id = u64::from(address);
                                    range.contains(&row_id).then_some(row_id)
                                });
                                ranges.extend(bitmap_selected_offsets(
                                    in_range,
                                    range,
                                    bitmap,
                                    offset_start,
                                ));
                                continue;
                            }
                        }
                    }
                    let mut ids = RowAddrTreeMap::from(range.clone());
                    let offset_start = offset;
                    offset += range.end - range.start;
                    for (i, val) in range.clone().enumerate() {
                        if !bitmap.get(i) && ids.remove(val) {
                            offset -= 1;
                        }
                    }
                    ids.mask(mask);
                    let mut bitmap_iter = bitmap.iter();
                    let mut bitmap_iter_pos = 0;
                    let mut holes_passed = 0;
                    ranges.extend(GroupingIterator::new(ids.into_addr_iter().map(|addr| {
                        let position_in_range = addr - range.start;
                        while bitmap_iter_pos < position_in_range {
                            if !bitmap_iter.next().unwrap() {
                                holes_passed += 1;
                            }
                            bitmap_iter_pos += 1;
                        }
                        offset_start + position_in_range - holes_passed
                    })));
                }
                U64Segment::Ranges { range, runs } => {
                    let offset_start = offset;
                    offset += runs.present_len() as u64;
                    let mut ids = RowAddrTreeMap::new();
                    for present in runs.present_ranges() {
                        ids.insert_range(
                            (range.start + present.start as u64)
                                ..(range.start + present.end as u64),
                        );
                    }
                    ids.mask(mask);
                    ranges.extend(GroupingIterator::new(ids.into_addr_iter().map(|addr| {
                        let position = runs
                            .position((addr - range.start) as u32)
                            .expect("addresses were inserted from the present ranges");
                        offset_start + position as u64
                    })));
                }
                U64Segment::SortedArray(array) | U64Segment::Array(array) => {
                    // TODO: Could probably optimize the sorted array case to be O(N) instead of O(N log N)
                    ranges.extend(GroupingIterator::new(array.iter().enumerate().filter_map(
                        |(off, id)| {
                            if mask.selected(id) {
                                Some(off as u64 + offset)
                            } else {
                                None
                            }
                        },
                    )));
                    offset += array.len() as u64;
                }
            }
        }
        ranges
    }
}

/// An iterator that groups row ids into ranges
///
/// For example, given an input iterator of [1, 2, 3, 5, 6, 7, 10, 11, 12]
/// this will return an iterator of [(1..4), (5..8), (10..13)]
struct GroupingIterator<I: Iterator<Item = u64>> {
    iter: I,
    cur_range: Option<Range<u64>>,
}

impl<I: Iterator<Item = u64>> GroupingIterator<I> {
    fn new(iter: I) -> Self {
        Self {
            iter,
            cur_range: None,
        }
    }
}

impl<I: Iterator<Item = u64>> Iterator for GroupingIterator<I> {
    type Item = Range<u64>;

    fn next(&mut self) -> Option<Self::Item> {
        for id in self.iter.by_ref() {
            if let Some(range) = self.cur_range.as_mut() {
                if range.end == id {
                    range.end = id + 1;
                } else {
                    let ret = Some(range.clone());
                    self.cur_range = Some(id..id + 1);
                    return ret;
                }
            } else {
                self.cur_range = Some(id..id + 1);
            }
        }
        self.cur_range.take()
    }
}

/// Offsets of sorted `ids` (all within `range`) via incremental bitmap
/// prefix counts, grouped into ranges. Every id is visited once; the bitmap
/// slice between consecutive ids is popcounted exactly once overall.
fn bitmap_selected_offsets(
    ids: impl Iterator<Item = u64>,
    range: &Range<u64>,
    bitmap: &bitmap::Bitmap,
    offset_start: u64,
) -> Vec<Range<u64>> {
    let mut previous_position = 0;
    let mut live_before = 0;
    let selected_offsets = ids.filter_map(|row_id| {
        let position = (row_id - range.start) as usize;
        if !bitmap.get(position) {
            return None;
        }
        live_before += bitmap
            .slice(previous_position, position - previous_position)
            .count_ones();
        previous_position = position;
        Some(offset_start + live_before as u64)
    });
    GroupingIterator::new(selected_offsets).collect()
}

impl From<&RowIdSequence> for RowAddrTreeMap {
    fn from(row_ids: &RowIdSequence) -> Self {
        let mut tree_map = Self::new();
        for segment in &row_ids.0 {
            let mut seg = Self::new();
            match segment {
                U64Segment::Range(range) => {
                    seg.insert_range(range.clone());
                }
                U64Segment::RangeWithBitmap { range, bitmap } => {
                    seg.insert_range(range.clone());
                    for (i, val) in range.clone().enumerate() {
                        if !bitmap.get(i) {
                            seg.remove(val);
                        }
                    }
                }
                U64Segment::RangeWithHoles { range, holes } => {
                    seg.insert_range(range.clone());
                    for hole in holes.iter() {
                        seg.remove(hole);
                    }
                }
                U64Segment::Ranges { range, runs } => {
                    for present in runs.present_ranges() {
                        seg.insert_range(
                            (range.start + present.start as u64)
                                ..(range.start + present.end as u64),
                        );
                    }
                }
                U64Segment::SortedArray(array) | U64Segment::Array(array) => {
                    for val in array.iter() {
                        seg.insert(val);
                    }
                }
            }
            tree_map |= seg;
        }
        tree_map
    }
}

#[derive(Debug)]
pub struct RowIdSeqSlice<'a> {
    /// Current slice of the segments we cover
    segments: &'a [U64Segment],
    /// Offset into the first segment to start iterating from
    offset_start: usize,
    /// Offset into the last segment to stop iterating at
    offset_last: usize,
}

impl RowIdSeqSlice<'_> {
    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        let mut known_size = self.segments.iter().map(|segment| segment.len()).sum();
        known_size -= self.offset_start;
        known_size -= self.segments.last().map(|s| s.len()).unwrap_or_default() - self.offset_last;

        let end = self.segments.len().saturating_sub(1);
        self.segments
            .iter()
            .enumerate()
            .flat_map(move |(i, segment)| {
                match i {
                    0 if self.segments.len() == 1 => {
                        let len = self.offset_last - self.offset_start;
                        // TODO: Optimize this so we don't have to use skip
                        // (take is probably fine though.)
                        Box::new(segment.iter().skip(self.offset_start).take(len))
                            as Box<dyn Iterator<Item = u64>>
                    }
                    0 => Box::new(segment.iter().skip(self.offset_start)),
                    i if i == end => Box::new(segment.iter().take(self.offset_last)),
                    _ => Box::new(segment.iter()),
                }
            })
            .exact_size(known_size)
    }
}

/// Ids per chunk [`RowIdSequence::reencode`] picks a wire kind for. Offsets
/// within a chunk fit `u16`, the narrowest packed array width.
const REENCODE_CHUNK_IDS: u64 = 1 << 16;

/// Builds the segments of [`RowIdSequence::reencode`] from runs of
/// consecutive ids fed in sequence order.
#[derive(Default)]
struct ChunkEncoder {
    segments: Vec<U64Segment>,
    /// Hole-free ids not yet written, extended by the next adjacent run, and
    /// whether they open a piece (see `new_piece`).
    pending: Option<(Range<u64>, bool)>,
    /// Runs of the chunk being gathered: sorted, disjoint, not adjacent.
    chunk: Vec<Range<u64>>,
    /// End of the last run pushed, to spot the gap that starts a new piece.
    last_end: Option<u64>,
    /// The next segment written opens a piece: it must not be a plain
    /// `Range`. Readers fold consecutive `Range` wire segments into one
    /// `Ranges` across any gap below 2^32 ids, and the row id index then sees
    /// one interval covering every piece in between: on a compacted table
    /// that put the merged map at 278 GB. A one-id `RangeWithHoles` ahead of
    /// the plain `Range` stops the fold for about 24 bytes, and leaves the
    /// `Range` compact for the index, which expands every other kind row by
    /// row when it merges.
    new_piece: bool,
}

/// A one-id breaker segment at `start` (see `ChunkEncoder::new_piece`).
fn piece_breaker(start: u64) -> U64Segment {
    U64Segment::RangeWithHoles {
        range: start..start + 1,
        holes: Vec::new().into(),
    }
}

impl ChunkEncoder {
    fn push_run(&mut self, run: Range<u64>) {
        let mut start = run.start;
        while start < run.end {
            let chunk_end = (start | (REENCODE_CHUNK_IDS - 1)).saturating_add(1);
            let end = run.end.min(chunk_end);
            self.push_clipped(start..end);
            start = end;
        }
    }

    /// Write out what is gathered, then `segment` as it is. The next run
    /// cannot fold across it, so it does not open a piece.
    fn push_verbatim(&mut self, segment: U64Segment) {
        self.flush_chunk();
        self.flush_pending();
        self.segments.push(segment);
        self.last_end = None;
        self.new_piece = false;
    }

    /// Add a run that lies within one chunk.
    fn push_clipped(&mut self, run: Range<u64>) {
        if let (Some(first), Some(last)) = (self.chunk.first(), self.chunk.last()) {
            let same_chunk = first.start / REENCODE_CHUNK_IDS == run.start / REENCODE_CHUNK_IDS;
            if !same_chunk || run.start < last.end {
                self.flush_chunk();
            }
        }
        // Set after the flush above, which writes the previous piece.
        if let Some(end) = self.last_end
            && run.start > end
            && run.start - end > REENCODE_CHUNK_IDS
        {
            self.new_piece = true;
        }
        self.last_end = Some(run.end);
        match self.chunk.last_mut() {
            Some(last) if last.end == run.start => last.end = run.end,
            _ => self.chunk.push(run),
        }
    }

    fn flush_chunk(&mut self) {
        let runs = std::mem::take(&mut self.chunk);
        let [first, .., last] = runs.as_slice() else {
            if let [only] = runs.as_slice() {
                self.push_range(only.clone());
            }
            return;
        };
        self.flush_pending();
        let range = first.start..last.end;
        let span = last.end - first.start;
        let count: u64 = runs.iter().map(|run| run.end - run.start).sum();
        let holes = || runs.windows(2).flat_map(|pair| pair[0].end..pair[1].start);
        // Wire bytes: ~16 per `Range` segment; otherwise 24 of framing plus
        // two per packed u16 offset, or one per eight bitmap slots.
        // A chunk that opens a piece leads with a one-id breaker (see
        // `new_piece`), about 24 bytes more.
        let opens_piece = std::mem::take(&mut self.new_piece);
        let range_bytes = 16 * runs.len() as u64 + if opens_piece { 24 } else { 0 };
        let holes_bytes = 24 + 2 * (span - count);
        let bitmap_bytes = 24 + span.div_ceil(8);
        let array_bytes = 24 + 2 * count;
        let smallest = range_bytes
            .min(holes_bytes)
            .min(bitmap_bytes)
            .min(array_bytes);
        let segment = if smallest == holes_bytes {
            U64Segment::RangeWithHoles {
                range,
                holes: holes().collect::<Vec<_>>().into(),
            }
        } else if smallest == bitmap_bytes {
            let mut bitmap = bitmap::Bitmap::new_full(span as usize);
            for pair in runs.windows(2) {
                let offset = |id: u64| (id - first.start) as usize;
                bitmap.clear_range(offset(pair[0].end)..offset(pair[1].start));
            }
            U64Segment::RangeWithBitmap { range, bitmap }
        } else if smallest == range_bytes {
            if opens_piece {
                self.segments.push(piece_breaker(first.start));
                let mut rest = runs.clone();
                rest[0].start += 1;
                if rest[0].is_empty() {
                    rest.remove(0);
                }
                match rest.as_slice() {
                    [only] => U64Segment::Range(only.clone()),
                    _ => U64Segment::from_sorted_ranges(&rest)
                        .expect("two or more disjoint ranges within one 64K chunk"),
                }
            } else {
                U64Segment::from_sorted_ranges(&runs)
                    .expect("two or more disjoint ranges within one 64K chunk")
            }
        } else {
            U64Segment::SortedArray(runs.iter().cloned().flatten().collect::<Vec<_>>().into())
        };
        self.segments.push(segment);
    }

    fn push_range(&mut self, run: Range<u64>) {
        match &mut self.pending {
            Some((pending, _)) if pending.end == run.start => pending.end = run.end,
            _ => {
                self.flush_pending();
                self.pending = Some((run, std::mem::take(&mut self.new_piece)));
            }
        }
    }

    fn flush_pending(&mut self) {
        if let Some((mut range, opens_piece)) = self.pending.take() {
            if opens_piece {
                self.segments.push(piece_breaker(range.start));
                range.start += 1;
            }
            if !range.is_empty() {
                self.segments.push(U64Segment::Range(range));
            }
        }
    }

    fn finish(mut self) -> Vec<U64Segment> {
        self.flush_chunk();
        self.flush_pending();
        self.segments
    }
}

/// Re-chunk a sequences of row ids into chunks of a given size.
///
/// The sequences may less than chunk sizes, because the sequences only
/// contains the row ids that we want to keep, they come from the updates records.
/// But the chunk sizes are based on the fragment physical rows(may contain inserted records).
/// So if the sequences are smaller than the chunk sizes, we need to
/// assign the incremental row ids in the further step. This behavior is controlled by the
/// `allow_incomplete` parameter.
///
/// # Errors
///
/// If `allow_incomplete` is false, will return an error if the sum of the chunk sizes
/// is not equal to the total number of row ids in the sequences.
pub fn rechunk_sequences(
    sequences: impl IntoIterator<Item = RowIdSequence>,
    chunk_sizes: impl IntoIterator<Item = u64>,
    allow_incomplete: bool,
) -> Result<Vec<RowIdSequence>> {
    // TODO: return an iterator. (with a good size hint?)
    let chunk_sizes_vec: Vec<u64> = chunk_sizes.into_iter().collect();
    let total_chunks = chunk_sizes_vec.len();
    let mut chunked_sequences = Vec::with_capacity(total_chunks);
    let mut segment_iter = sequences
        .into_iter()
        .flat_map(|sequence| sequence.0.into_iter())
        .peekable();

    let too_few_segments_error = |chunk_index: usize, expected_chunk_size: u64, remaining: u64| {
        Error::invalid_input(format!(
            "Got too few segments for chunk {}. Expected chunk size: {}, remaining needed: {}",
            chunk_index, expected_chunk_size, remaining
        ))
    };

    let too_many_segments_error = |processed_chunks: usize, total_chunk_sizes: usize| {
        Error::invalid_input(format!(
            "Got too many segments for the provided chunk lengths. Processed {} chunks out of {} expected",
            processed_chunks, total_chunk_sizes
        ))
    };

    let mut segment_offset = 0_u64;

    for (chunk_index, chunk_size) in chunk_sizes_vec.iter().enumerate() {
        let chunk_size = *chunk_size;
        let mut sequence = RowIdSequence(Vec::new());
        let mut remaining = chunk_size;

        while remaining > 0 {
            let remaining_in_segment = segment_iter
                .peek()
                .map_or(0, |segment| segment.len() as u64 - segment_offset);

            // Step 1: Handle segment remaining to be empty(also empty seg) - skip and continue
            if remaining_in_segment == 0 {
                if segment_iter.next().is_some() {
                    segment_offset = 0;
                    continue;
                } else {
                    // No more segments available
                    if allow_incomplete {
                        break;
                    } else {
                        return Err(too_few_segments_error(chunk_index, chunk_size, remaining));
                    }
                }
            }

            // Step 2: Handle still remaining segment based on size comparison
            match remaining_in_segment.cmp(&remaining) {
                std::cmp::Ordering::Greater => {
                    // Segment is larger than remaining space - slice it
                    let segment = segment_iter
                        .peek()
                        .ok_or_else(|| too_few_segments_error(chunk_index, chunk_size, remaining))?
                        .slice(segment_offset as usize, remaining as usize);
                    sequence.extend(RowIdSequence(vec![segment]));
                    segment_offset += remaining;
                    remaining = 0;
                }
                std::cmp::Ordering::Equal | std::cmp::Ordering::Less => {
                    // UNIFIED HANDLING: Both equal and less cases subtract from remaining
                    // Equal case: remaining -= remaining_in_segment (remaining becomes 0)
                    // Less case: remaining -= remaining_in_segment (remaining becomes positive)
                    let segment = segment_iter
                        .next()
                        .ok_or_else(|| too_few_segments_error(chunk_index, chunk_size, remaining))?
                        .slice(segment_offset as usize, remaining_in_segment as usize);
                    sequence.extend(RowIdSequence(vec![segment]));
                    segment_offset = 0;
                    remaining -= remaining_in_segment;
                }
            }
        }

        chunked_sequences.push(sequence);
    }

    if segment_iter.peek().is_some() {
        return Err(too_many_segments_error(
            chunked_sequences.len(),
            total_chunks,
        ));
    }

    Ok(chunked_sequences)
}

/// Selects the row ids from a sequence based on the provided offsets.
pub fn select_row_ids<'a>(
    sequence: &'a RowIdSequence,
    offsets: &'a ReadBatchParams,
) -> Result<Vec<u64>> {
    let out_of_bounds_err = |offset: u32| {
        Error::invalid_input(format!(
            "Index out of bounds: {} for sequence of length {}",
            offset,
            sequence.len()
        ))
    };

    match offsets {
        ReadBatchParams::Indices(indices) => {
            let indices = indices.values();
            if indices.windows(2).all(|pair| pair[0] <= pair[1]) {
                // `select` drops out-of-bounds indices instead of erroring.
                if let Some(&last) = indices.last()
                    && last as u64 >= sequence.len()
                {
                    return Err(out_of_bounds_err(last));
                }
                return Ok(sequence
                    .select(indices.iter().map(|&index| index as usize))
                    .collect());
            }
            indices
                .iter()
                .map(|index| {
                    sequence
                        .get(*index as usize)
                        .ok_or_else(|| out_of_bounds_err(*index))
                })
                .collect()
        }
        ReadBatchParams::Range(range) => {
            if range.end > sequence.len() as usize {
                return Err(out_of_bounds_err(range.end as u32));
            }
            let sequence = sequence.slice(range.start, range.end - range.start);
            Ok(sequence.iter().collect())
        }
        ReadBatchParams::Ranges(ranges) => {
            let num_rows = ranges
                .iter()
                .map(|r| (r.end - r.start) as usize)
                .sum::<usize>();
            let mut result = Vec::with_capacity(num_rows);
            for range in ranges.as_ref() {
                if range.end > sequence.len() {
                    return Err(out_of_bounds_err(range.end as u32));
                }
                let sequence =
                    sequence.slice(range.start as usize, (range.end - range.start) as usize);
                result.extend(sequence.iter());
            }
            Ok(result)
        }

        ReadBatchParams::RangeFull => Ok(sequence.iter().collect()),
        ReadBatchParams::RangeTo(to) => {
            if to.end > sequence.len() as usize {
                return Err(out_of_bounds_err(to.end as u32));
            }
            let len = to.end;
            let sequence = sequence.slice(0, len);
            Ok(sequence.iter().collect())
        }
        ReadBatchParams::RangeFrom(from) => {
            let sequence = sequence.slice(from.start, sequence.len() as usize - from.start);
            Ok(sequence.iter().collect())
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    use pretty_assertions::assert_eq;
    use rstest::rstest;
    use test::bitmap::Bitmap;

    #[test]
    fn test_row_id_sequence_from_range() {
        let sequence = RowIdSequence::from(0..10);
        assert_eq!(sequence.len(), 10);
        assert_eq!(sequence.is_empty(), false);

        let iter = sequence.iter();
        assert_eq!(iter.collect::<Vec<_>>(), (0..10).collect::<Vec<_>>());
    }

    #[rstest::rstest]
    #[case::sorted_contiguous(vec![0, 1, 2, 3])]
    #[case::sorted_with_gaps(vec![0, 2, 4])]
    #[case::sparse(vec![0, 1_000_000])]
    #[case::unsorted(vec![12, 11, 10])]
    fn test_row_id_sequence_try_from_iter(#[case] row_ids: Vec<u64>) {
        let sequence = RowIdSequence::try_from_iter(row_ids.clone()).unwrap();
        assert_eq!(sequence.len(), row_ids.len() as u64);
        assert_eq!(sequence.iter().collect::<Vec<_>>(), row_ids);
    }

    #[test]
    fn test_row_id_sequence_try_from_iter_contiguous_is_a_range() {
        let sequence = RowIdSequence::try_from_iter(0..10).unwrap();
        assert_eq!(sequence.0, vec![U64Segment::Range(0..10)]);
    }

    #[test]
    fn test_row_id_sequence_try_from_iter_empty() {
        let sequence = RowIdSequence::try_from_iter(std::iter::empty()).unwrap();
        assert_eq!(sequence.len(), 0);
        assert!(sequence.is_empty());
    }

    #[rstest::rstest]
    #[case::adjacent(vec![1, 1, 2])]
    #[case::separated(vec![1, 2, 3, 1])]
    #[case::unsorted(vec![5, 3, 5])]
    fn test_row_id_sequence_try_from_iter_rejects_duplicates(#[case] row_ids: Vec<u64>) {
        // Without validation these encode to a shorter sequence with a spurious
        // hole rather than failing, so assert the error rather than the output.
        let error = RowIdSequence::try_from_iter(row_ids).unwrap_err();
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "expected InvalidInput, got {:?}",
            error
        );
        assert!(
            error.to_string().contains("must be unique"),
            "unexpected message: {}",
            error
        );
    }

    #[test]
    fn test_row_id_sequence_extend() {
        let mut sequence = RowIdSequence::from(0..10);
        sequence.extend(RowIdSequence::from(10..20));
        assert_eq!(sequence.0, vec![U64Segment::Range(0..20)]);

        let mut sequence = RowIdSequence::from(0..10);
        sequence.extend(RowIdSequence::from(20..30));
        assert_eq!(
            sequence.0,
            vec![U64Segment::Range(0..10), U64Segment::Range(20..30)]
        );
    }

    #[test]
    fn test_row_id_sequence_delete() {
        let mut sequence = RowIdSequence::from(0..10);
        sequence.delete(vec![1, 3, 5, 7, 9]);
        let mut expected_bitmap = Bitmap::new_empty(9);
        for i in [0, 2, 4, 6, 8] {
            expected_bitmap.set(i as usize);
        }
        assert_eq!(
            sequence.0,
            vec![U64Segment::RangeWithBitmap {
                range: 0..9,
                bitmap: expected_bitmap
            },]
        );

        let mut sequence = RowIdSequence::from(0..10);
        sequence.extend(RowIdSequence::from(12..20));
        sequence.delete(vec![0, 9, 10, 11, 12, 13]);
        assert_eq!(
            sequence.0,
            vec![U64Segment::Range(1..9), U64Segment::Range(14..20),]
        );

        let mut sequence = RowIdSequence::from(0..10);
        sequence.delete(vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(sequence.0, vec![U64Segment::Range(0..0)]);
    }

    #[test]
    fn test_row_id_slice() {
        // The type of sequence isn't that relevant to the implementation, so
        // we can just have a single one with all the segment types.
        let sequence = RowIdSequence(vec![
            U64Segment::Range(30..35), // 5
            U64Segment::RangeWithHoles {
                // 8
                range: 50..60,
                holes: vec![53, 54].into(),
            },
            U64Segment::SortedArray(vec![7, 9].into()), // 2
            U64Segment::RangeWithBitmap {
                range: 0..5,
                bitmap: [true, false, true, false, true].as_slice().into(),
            },
            U64Segment::Array(vec![35, 39].into()),
            U64Segment::Range(40..50),
        ]);

        // All possible offsets and lengths
        for offset in 0..sequence.len() as usize {
            for len in 0..sequence.len() as usize {
                if offset + len > sequence.len() as usize {
                    continue;
                }
                let slice = sequence.slice(offset, len);

                let actual = slice.iter().collect::<Vec<_>>();
                let expected = sequence.iter().skip(offset).take(len).collect::<Vec<_>>();
                assert_eq!(
                    actual, expected,
                    "Failed for offset {} and len {}",
                    offset, len
                );

                let (claimed_size, claimed_max) = slice.iter().size_hint();
                assert_eq!(claimed_max, Some(claimed_size)); // Exact size hint
                assert_eq!(claimed_size, actual.len()); // Correct size hint
            }
        }
    }

    #[test]
    fn test_row_id_slice_empty() {
        let sequence = RowIdSequence::from(0..10);
        let slice = sequence.slice(10, 0);
        assert_eq!(slice.iter().collect::<Vec<_>>(), Vec::<u64>::new());
    }

    #[test]
    fn test_row_id_sequence_rechunk() {
        fn assert_rechunked(
            input: Vec<RowIdSequence>,
            chunk_sizes: Vec<u64>,
            expected: Vec<RowIdSequence>,
        ) {
            let chunked = rechunk_sequences(input, chunk_sizes, false).unwrap();
            assert_eq!(chunked, expected);
        }

        // Small pieces to larger ones
        let many_segments = vec![
            RowIdSequence(vec![U64Segment::Range(0..5), U64Segment::Range(35..40)]),
            RowIdSequence::from(10..18),
            RowIdSequence::from(18..28),
            RowIdSequence::from(28..30),
        ];
        let fewer_segments = vec![
            RowIdSequence(vec![U64Segment::Range(0..5), U64Segment::Range(35..40)]),
            RowIdSequence::from(10..30),
        ];
        assert_rechunked(
            many_segments.clone(),
            fewer_segments.iter().map(|seq| seq.len()).collect(),
            fewer_segments.clone(),
        );

        // Large pieces to smaller ones
        assert_rechunked(
            fewer_segments,
            many_segments.iter().map(|seq| seq.len()).collect(),
            many_segments.clone(),
        );

        // Equal pieces
        assert_rechunked(
            many_segments.clone(),
            many_segments.iter().map(|seq| seq.len()).collect(),
            many_segments.clone(),
        );

        // Too few segments -> error
        let result = rechunk_sequences(many_segments.clone(), vec![100], false);
        assert!(result.is_err());

        // Too many segments -> error
        let result = rechunk_sequences(many_segments, vec![5], false);
        assert!(result.is_err());
    }

    #[test]
    fn test_select_row_ids() {
        // All forms of offsets
        let offsets = [
            ReadBatchParams::Indices(vec![1, 3, 9, 5, 7, 6].into()),
            ReadBatchParams::Indices(vec![1, 3, 5, 6, 7, 9].into()),
            ReadBatchParams::Range(2..8),
            ReadBatchParams::RangeFull,
            ReadBatchParams::RangeTo(..5),
            ReadBatchParams::RangeFrom(5..),
            ReadBatchParams::Ranges(vec![2..3, 5..10].into()),
        ];

        // Sequences with all segment types. These have at least 10 elements,
        // so they are valid for all the above offsets.
        let sequences = [
            RowIdSequence(vec![
                U64Segment::Range(0..5),
                U64Segment::RangeWithHoles {
                    range: 50..60,
                    holes: vec![53, 54].into(),
                },
                U64Segment::SortedArray(vec![7, 9].into()),
            ]),
            RowIdSequence(vec![
                U64Segment::RangeWithBitmap {
                    range: 0..5,
                    bitmap: [true, false, true, false, true].as_slice().into(),
                },
                U64Segment::Array(vec![30, 20, 10].into()),
                U64Segment::Range(40..50),
            ]),
        ];

        for params in offsets {
            for sequence in &sequences {
                let row_ids = select_row_ids(sequence, &params).unwrap();
                let flat_sequence = sequence.iter().collect::<Vec<_>>();

                // Transform params into bounded ones
                let selection: Vec<usize> = match &params {
                    ReadBatchParams::RangeFull => (0..flat_sequence.len()).collect(),
                    ReadBatchParams::RangeTo(to) => (0..to.end).collect(),
                    ReadBatchParams::RangeFrom(from) => (from.start..flat_sequence.len()).collect(),
                    ReadBatchParams::Range(range) => range.clone().collect(),
                    ReadBatchParams::Ranges(ranges) => ranges
                        .iter()
                        .flat_map(|r| r.start as usize..r.end as usize)
                        .collect(),
                    ReadBatchParams::Indices(indices) => {
                        indices.values().iter().map(|i| *i as usize).collect()
                    }
                };

                let expected = selection
                    .into_iter()
                    .map(|i| flat_sequence[i])
                    .collect::<Vec<_>>();
                assert_eq!(
                    row_ids, expected,
                    "Failed for params {:?} on the sequence {:?}",
                    &params, sequence
                );
            }
        }
    }

    #[test]
    fn test_select_row_ids_out_of_bounds() {
        let offsets = [
            ReadBatchParams::Indices(vec![1, 1000, 4].into()),
            ReadBatchParams::Indices(vec![1, 4, 1000].into()),
            ReadBatchParams::Range(2..1000),
            ReadBatchParams::RangeTo(..1000),
        ];

        let sequence = RowIdSequence::from(0..10);

        for params in offsets {
            let result = select_row_ids(&sequence, &params);
            assert!(result.is_err());
            assert!(matches!(result.unwrap_err(), Error::InvalidInput { .. }));
        }
    }

    #[test]
    fn test_row_id_sequence_to_treemap() {
        let sequence = RowIdSequence(vec![
            U64Segment::Range(0..5),
            U64Segment::RangeWithHoles {
                range: 50..60,
                holes: vec![53, 54].into(),
            },
            U64Segment::SortedArray(vec![7, 9].into()),
            U64Segment::RangeWithBitmap {
                range: 10..15,
                bitmap: [true, false, true, false, true].as_slice().into(),
            },
            U64Segment::Array(vec![35, 39].into()),
            U64Segment::Range(40..50),
        ]);

        let tree_map = RowAddrTreeMap::from(&sequence);
        let expected = vec![
            0, 1, 2, 3, 4, 7, 9, 10, 12, 14, 35, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
            51, 52, 55, 56, 57, 58, 59,
        ]
        .into_iter()
        .collect::<RowAddrTreeMap>();
        assert_eq!(tree_map, expected);
    }

    #[test]
    fn test_row_id_sequence_to_treemap_overlapping_segments() {
        // Compaction can concatenate segments whose ranges overlap but whose
        // selected ids are disjoint (here: even ids, then odd ids over 0..6).
        // The tree map must contain every id the sequence yields.
        let sequence = RowIdSequence(vec![
            U64Segment::RangeWithBitmap {
                range: 0..6,
                bitmap: [true, false, true, false, true, false].as_slice().into(),
            },
            U64Segment::RangeWithBitmap {
                range: 0..6,
                bitmap: [false, true, false, true, false, true].as_slice().into(),
            },
        ]);

        let expected = sequence.iter().collect::<RowAddrTreeMap>();
        assert_eq!(expected, (0..6).collect::<RowAddrTreeMap>());
        assert_eq!(RowAddrTreeMap::from(&sequence), expected);
    }

    #[test]
    fn test_row_addr_mask() {
        // 0, 1, 2, 3, 4
        // 50, 51, 52, 55, 56, 57, 58, 59
        // 7, 9
        // 10, 12, 14
        // 35, 39
        let sequence = RowIdSequence(vec![
            U64Segment::Range(0..5),
            U64Segment::RangeWithHoles {
                range: 50..60,
                holes: vec![53, 54].into(),
            },
            U64Segment::SortedArray(vec![7, 9].into()),
            U64Segment::RangeWithBitmap {
                range: 10..15,
                bitmap: [true, false, true, false, true].as_slice().into(),
            },
            U64Segment::Array(vec![35, 39].into()),
        ]);

        // Masking one in each segment
        let values_to_remove = [4, 55, 7, 12, 39];
        let positions_to_remove = sequence
            .iter()
            .enumerate()
            .filter_map(|(i, val)| {
                if values_to_remove.contains(&val) {
                    Some(i as u32)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        let mut sequence = sequence;
        sequence.mask(positions_to_remove).unwrap();
        let expected = RowIdSequence(vec![
            U64Segment::Range(0..4),
            U64Segment::RangeWithBitmap {
                range: 50..60,
                bitmap: [
                    true, true, true, false, false, false, true, true, true, true,
                ]
                .as_slice()
                .into(),
            },
            U64Segment::Range(9..10),
            U64Segment::RangeWithBitmap {
                range: 10..15,
                bitmap: [true, false, false, false, true].as_slice().into(),
            },
            U64Segment::Array(vec![35].into()),
        ]);
        assert_eq!(sequence, expected);
    }

    #[test]
    fn test_row_addr_mask_everything() {
        let mut sequence = RowIdSequence(vec![
            U64Segment::Range(0..5),
            U64Segment::SortedArray(vec![7, 9].into()),
        ]);
        sequence.mask(0..sequence.len() as u32).unwrap();
        let expected = RowIdSequence(vec![]);
        assert_eq!(sequence, expected);
    }

    #[test]
    fn single_segment_mask_keeps_physical_order_and_encoding() {
        const ROWS: u32 = 3 * 65_536;
        const FIRST_ID: u64 = 100;
        let removed = |offset| offset % 11 == 0 || matches!(offset, 65_535 | 65_536);
        let offsets: Vec<_> = (0..ROWS).filter(|&offset| removed(offset)).collect();
        let expected: Vec<_> = (0..ROWS)
            .filter(|&offset| !removed(offset))
            .map(|offset| FIRST_ID + u64::from(offset))
            .collect();

        let mut sequence = RowIdSequence::from(FIRST_ID..FIRST_ID + u64::from(ROWS));
        sequence.mask(offsets).unwrap();
        assert!(sequence.iter().eq(expected.iter().copied()));
        assert_eq!(
            write_row_ids(&sequence),
            write_row_ids(&RowIdSequence::from(expected.as_slice()))
        );
    }

    #[test]
    fn single_segment_mask_consumes_only_through_the_cutoff() {
        for (mut sequence, input, expected, consumed) in [
            (RowIdSequence::new(), [0, 1, 0], vec![], 1),
            (RowIdSequence::from(7..7), [0, 1, 0], vec![], 1),
            (RowIdSequence::from(7..9), [0, 1, 2], vec![], 3),
            (RowIdSequence::from(7..10), [1, 3, 2], vec![7, 9], 2),
        ] {
            let mut read_count = 0;
            sequence
                .mask(input.into_iter().inspect(|_| read_count += 1))
                .unwrap();
            assert!(sequence.iter().eq(expected));
            assert_eq!(read_count, consumed);
        }
    }

    #[test]
    fn test_selection() {
        let sequence = RowIdSequence(vec![
            U64Segment::Range(0..5),
            U64Segment::RangeWithHoles {
                range: 10..16,
                holes: vec![12].into(),
            },
            U64Segment::RangeWithBitmap {
                range: 20..28,
                bitmap: [true, false, true, true, false, true, false, true]
                    .as_slice()
                    .into(),
            },
            U64Segment::SortedArray(vec![40, 42, 45].into()),
            U64Segment::Array(vec![60, 50, 70].into()),
        ]);
        let live = sequence.iter().collect::<Vec<_>>();
        let selection = sequence.select(vec![2, 4, 13, 14, 57].into_iter());
        assert_eq!(
            selection.collect::<Vec<_>>(),
            vec![live[2], live[4], live[13], live[14]]
        );

        for chunk_size in [1, 3, 7, 16] {
            let mut cursor = sequence.cursor();
            let mut chunked = Vec::new();
            for start in (0..live.len()).step_by(chunk_size) {
                let end = (start + chunk_size).min(live.len());
                chunked.extend(sequence.select_range_with_cursor(&mut cursor, start..end));
            }
            assert_eq!(chunked, live);
        }

        let mut cursor = sequence.cursor();
        assert_eq!(
            sequence.select_range_with_cursor(&mut cursor, 6..19),
            live[6..19]
        );
        assert_eq!(
            sequence.select_range_with_cursor(&mut cursor, 1..8),
            live[1..8]
        );
        assert_eq!(
            sequence.select_range_with_cursor(&mut cursor, live.len() - 2..live.len() + 5),
            live[live.len() - 2..]
        );
    }

    #[test]
    fn test_selection_over_bitmap_segments() {
        let mut bitmap = Bitmap::new_full(40);
        for hole in [3, 4, 17, 39] {
            bitmap.clear(hole);
        }
        let sequence = RowIdSequence(vec![
            U64Segment::RangeWithBitmap {
                range: 100..140,
                bitmap,
            },
            U64Segment::Range(200..205),
        ]);
        let live: Vec<u64> = sequence.iter().collect();
        assert_eq!(live.len(), 41);

        // Every index, one cursor pass.
        let all = sequence.select(0..live.len()).collect::<Vec<_>>();
        assert_eq!(all, live);
        // Sparse, repeated, and past-the-end indices agree with the full pass.
        let picks = vec![0, 2, 3, 3, 15, 16, 35, 36, 40, 99];
        let got = sequence.select(picks.iter().copied()).collect::<Vec<_>>();
        let want: Vec<u64> = picks.iter().filter_map(|&i| live.get(i).copied()).collect();
        assert_eq!(got, want);

        let mut cursor = sequence.cursor();
        let mut chunked = Vec::new();
        for range in [0..7, 7..30, 30..live.len()] {
            chunked.extend(sequence.select_range_with_cursor(&mut cursor, range));
        }
        assert_eq!(chunked, live);
        assert_eq!(
            sequence.select_range_with_cursor(&mut cursor, 2..6),
            live[2..6]
        );
    }

    #[test]
    fn test_dense_range_cursor_selection() {
        let mut bitmap = Bitmap::new_full(40);
        for hole in [3, 4, 17, 39] {
            bitmap.clear(hole);
        }
        let sequence = RowIdSequence(vec![U64Segment::RangeWithBitmap {
            range: 100..140,
            bitmap,
        }]);
        let expected = sequence.iter().collect::<Vec<_>>();
        let (mut cursor, use_dense_range_expansion) = sequence.cursor_with_dense_range_expansion();
        assert!(use_dense_range_expansion);
        assert_eq!(cursor.segment_len, Some(expected.len()));

        let mut actual = Vec::new();
        for selection in [0..7, 7..8, 8..31, 31..expected.len() + 5] {
            actual.extend(sequence.select_dense_range_with_cursor(&mut cursor, selection));
        }
        assert_eq!(actual, expected);
        assert_eq!(
            sequence.select_dense_range_with_cursor(&mut cursor, 2..9),
            expected[2..9]
        );

        let mut sparse_bitmap = Bitmap::new_empty(40);
        for value in (0..40).step_by(2) {
            sparse_bitmap.set(value);
        }
        let sparse = RowIdSequence(vec![U64Segment::RangeWithBitmap {
            range: 0..40,
            bitmap: sparse_bitmap,
        }]);
        let (sparse_cursor, use_dense_range_expansion) = sparse.cursor_with_dense_range_expansion();
        assert!(!use_dense_range_expansion);
        assert_eq!(sparse_cursor.segment_len, Some(20));

        let mut multiple_segments = sequence.clone();
        multiple_segments.extend(RowIdSequence::from(200..205));
        let (multiple_cursor, use_dense_range_expansion) =
            multiple_segments.cursor_with_dense_range_expansion();
        assert!(!use_dense_range_expansion);
        assert_eq!(multiple_cursor.segment_len, None);
    }

    #[test]
    fn test_selection_over_a_large_bitmap_segment() {
        // A restart-per-index scan of this segment takes tens of seconds, so a
        // regression to that shows up as a test that no longer finishes quickly.
        const ROWS: usize = 1_000_000;
        let mut bitmap = Bitmap::new_full(ROWS);
        for hole in (0..ROWS).step_by(17) {
            bitmap.clear(hole);
        }
        let sequence = RowIdSequence(vec![
            U64Segment::Range(0..8),
            U64Segment::RangeWithBitmap {
                range: 1_000..(1_000 + ROWS as u64),
                bitmap,
            },
        ]);
        let live: Vec<u64> = sequence.iter().collect();

        let all = sequence.select(0..live.len()).collect::<Vec<_>>();
        assert_eq!(all, live);

        // Byte-boundary and tail indices, read through one cursor.
        let mut picks: Vec<usize> = [0, 7, 8, 9, 15, 16, 63, 64, 65]
            .into_iter()
            .chain((0..live.len()).step_by(9973))
            .chain([live.len() - 1, live.len()])
            .collect();
        picks.sort_unstable();
        let got = sequence.select(picks.iter().copied()).collect::<Vec<_>>();
        let want: Vec<u64> = picks.iter().filter_map(|&i| live.get(i).copied()).collect();
        assert_eq!(got, want);

        let tail_start = live.len() - 100_000;
        let mut cursor = sequence.cursor();
        assert_eq!(
            sequence.select_range_with_cursor(&mut cursor, tail_start..live.len()),
            live[tail_start..]
        );

        for chunk_size in [1, 7, 8, 9, 1_024, 4_097] {
            let mut cursor = sequence.cursor();
            let mut chunked = Vec::with_capacity(live.len() - tail_start);
            let mut start = tail_start;
            while start < live.len() {
                let end = (start + chunk_size).min(live.len());
                chunked.extend(sequence.select_range_with_cursor(&mut cursor, start..end));
                start = end;
            }
            assert_eq!(chunked, live[tail_start..]);
        }
    }

    #[test]
    #[should_panic(expected = "Selection is not sorted")]
    fn test_selection_unsorted() {
        let sequence = RowIdSequence(vec![
            U64Segment::Range(0..5),
            U64Segment::Range(10..15),
            U64Segment::Range(20..25),
        ]);
        let _ = sequence
            .select(vec![2, 4, 3].into_iter())
            .collect::<Vec<_>>();
    }

    #[test]
    fn test_mask_to_offset_ranges() {
        // Tests with a simple range segment
        let sequence = RowIdSequence(vec![U64Segment::Range(0..10)]);
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[0, 2, 4, 6, 8]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![0..1, 2..3, 4..5, 6..7, 8..9]);

        let sequence = RowIdSequence(vec![U64Segment::Range(40..60)]);
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[54]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![14..15]);

        let sequence = RowIdSequence(vec![U64Segment::Range(40..60)]);
        let mask = RowAddrMask::from_block(RowAddrTreeMap::from_iter(&[54]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![0..14, 15..20]);

        // Test with a range segment with holes
        // 0, 1, 3, 4, 5, 7, 8, 9
        let sequence = RowIdSequence(vec![U64Segment::RangeWithHoles {
            range: 0..10,
            holes: vec![2, 6].into(),
        }]);
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[0, 2, 4, 6, 8]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![0..1, 3..4, 6..7]);

        let sequence = RowIdSequence(vec![U64Segment::RangeWithHoles {
            range: 40..60,
            holes: vec![47, 43].into(),
        }]);
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[44]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![3..4]);

        let sequence = RowIdSequence(vec![U64Segment::RangeWithHoles {
            range: 40..60,
            holes: vec![47, 43].into(),
        }]);
        let mask = RowAddrMask::from_block(RowAddrTreeMap::from_iter(&[44]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![0..3, 4..18]);

        // Test with a range segment with bitmap
        // 0, 1, 4, 5, 6, 7
        let sequence = RowIdSequence(vec![U64Segment::RangeWithBitmap {
            range: 0..10,
            bitmap: [
                true, true, false, false, true, true, true, true, false, false,
            ]
            .as_slice()
            .into(),
        }]);
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[0, 2, 4, 6, 8]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![0..1, 2..3, 4..5]);

        let sequence = RowIdSequence(vec![U64Segment::RangeWithBitmap {
            range: 40..45,
            bitmap: [true, true, false, false, true].as_slice().into(),
        }]);
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[44]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![2..3]);

        let sequence = RowIdSequence(vec![U64Segment::RangeWithBitmap {
            range: 40..45,
            bitmap: [true, true, false, false, true].as_slice().into(),
        }]);
        let mask = RowAddrMask::from_block(RowAddrTreeMap::from_iter(&[44]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![0..2]);

        // Sparse selections across bitmap bytes must count earlier live ids,
        // skip holes, and include the preceding segment's offset.
        let mut bitmap = Bitmap::new_full(1_024);
        for hole in [3, 7, 64, 1_000] {
            bitmap.clear(hole);
        }
        let sequence = RowIdSequence(vec![
            U64Segment::Range(0..5),
            U64Segment::RangeWithBitmap {
                range: 1_000..2_024,
                bitmap,
            },
        ]);
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[
            999, 1_002, 1_003, 1_063, 1_064, 1_065, 2_000, 2_023, 2_024,
        ]));
        assert_eq!(
            sequence.mask_to_offset_ranges(&mask),
            vec![7..8, 66..68, 1_024..1_025]
        );
        assert!(
            sequence
                .mask_to_offset_ranges(&RowAddrMask::allow_nothing())
                .is_empty()
        );
        let missing = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[999, 2_024]));
        assert!(sequence.mask_to_offset_ranges(&missing).is_empty());

        // A full-fragment allow-list has no finite cardinality and uses the
        // range-based path.
        let mut full_fragment = RowAddrTreeMap::new();
        full_fragment.insert_fragment(0);
        let mask = RowAddrMask::from_allowed(full_fragment);
        assert_eq!(sequence.mask_to_offset_ranges(&mask), vec![0..5, 5..1_025]);

        // Test with a sorted array segment
        let sequence = RowIdSequence(vec![U64Segment::SortedArray(vec![0, 2, 4, 6, 8].into())]);
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[0, 6, 8]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![0..1, 3..5]);

        let sequence = RowIdSequence(vec![U64Segment::Array(vec![8, 2, 6, 0, 4].into())]);
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[0, 6, 8]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![0..1, 2..4]);

        // Test with multiple segments
        // 0, 1, 2, 3, 4, 100, 101, 102, 104, 44, 46, 78
        // *, -, *, -, -, ***, ---, ---, ***, --, **, --
        // 0, 1, 2, 3, 4,   5,   6,   7,   8,  9, 10, 11
        let sequence = RowIdSequence(vec![
            U64Segment::Range(0..5),
            U64Segment::RangeWithHoles {
                range: 100..105,
                holes: vec![103].into(),
            },
            U64Segment::SortedArray(vec![44, 46, 78].into()),
        ]);
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[0, 2, 46, 100, 104]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![0..1, 2..3, 5..6, 8..9, 10..11]);

        // Test with empty mask (should select everything)
        let sequence = RowIdSequence(vec![U64Segment::Range(0..10)]);
        let mask = RowAddrMask::default();
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![0..10]);

        // Test with allow nothing mask
        let sequence = RowIdSequence(vec![U64Segment::Range(0..10)]);
        let mask = RowAddrMask::allow_nothing();
        let ranges = sequence.mask_to_offset_ranges(&mask);
        assert_eq!(ranges, vec![]);
    }

    /// Brute-force oracle for `mask_to_offset_ranges`: expand every live id
    /// in order and keep the offsets selected by the mask. It shares no logic
    /// with the optimized paths, so agreement proves semantic equivalence.
    /// Like the implementation, offsets are grouped per segment, so ranges
    /// adjacent across a segment boundary stay split (e.g. `0..5, 5..1025`).
    fn oracle_mask_to_offset_ranges(
        sequence: &RowIdSequence,
        mask: &RowAddrMask,
    ) -> Vec<Range<u64>> {
        let mut ranges = Vec::new();
        let mut offset = 0u64;
        for segment in &sequence.0 {
            let selected = segment
                .iter()
                .enumerate()
                .filter_map(|(i, row_id)| mask.selected(row_id).then_some(offset + i as u64));
            ranges.extend(GroupingIterator::new(selected));
            offset += segment.len() as u64;
        }
        ranges
    }

    /// Deterministic xorshift64* generator; keeps randomized tests free of new
    /// dev-dependencies.
    struct TestRng(u64);

    impl TestRng {
        fn next(&mut self) -> u64 {
            let mut x = self.0.max(1);
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, bound: u64) -> u64 {
            debug_assert!(bound > 0);
            self.next() % bound
        }
    }

    /// Random multi-segment sequence over disjoint id ranges. Returns the
    /// sequence, every hole id (in-span but absent), and the first id past
    /// the end, for mask generation.
    fn random_sequence(rng: &mut TestRng) -> (RowIdSequence, Vec<u64>, u64) {
        let mut segments = Vec::new();
        let mut holes = Vec::new();
        let mut cursor = rng.below(1_000);
        for _ in 0..(1 + rng.below(4)) {
            match rng.below(5) {
                // Contiguous range.
                0 => {
                    let span = 1 + rng.below(300);
                    segments.push(U64Segment::Range(cursor..cursor + span));
                    cursor += span;
                }
                // Bitmap with 10%-90% holes; first slot stays live so the
                // segment is never empty.
                1 | 2 => {
                    let span = (50 + rng.below(1_950)) as usize;
                    let hole_pct = 10 + rng.below(81);
                    let present: Vec<bool> = (0..span)
                        .map(|i| i == 0 || rng.next() % 100 >= hole_pct)
                        .collect();
                    for (i, live) in present.iter().enumerate() {
                        if !live {
                            holes.push(cursor + i as u64);
                        }
                    }
                    segments.push(U64Segment::RangeWithBitmap {
                        range: cursor..cursor + span as u64,
                        bitmap: present.as_slice().into(),
                    });
                    cursor += span as u64;
                }
                // Range with a few holes.
                3 => {
                    let span = 20 + rng.below(180);
                    let mut hole_ids: Vec<u64> = (0..1 + rng.below(5).min(span - 1))
                        .map(|_| cursor + rng.below(span))
                        .collect();
                    hole_ids.sort_unstable();
                    hole_ids.dedup();
                    if hole_ids.len() as u64 == span {
                        hole_ids.pop();
                    }
                    holes.extend(hole_ids.clone());
                    segments.push(U64Segment::RangeWithHoles {
                        range: cursor..cursor + span,
                        holes: hole_ids.into(),
                    });
                    cursor += span;
                }
                // Sorted or unsorted array of a few ids.
                _ => {
                    let count = 1 + rng.below(8);
                    let span = count * 3 + 1;
                    let mut ids: Vec<u64> = (0..count).map(|_| cursor + rng.below(span)).collect();
                    ids.sort_unstable();
                    ids.dedup();
                    if rng.below(2) == 0 {
                        // Fisher-Yates shuffle for the unsorted encoding.
                        for i in (1..ids.len()).rev() {
                            ids.swap(i, rng.below(i as u64 + 1) as usize);
                        }
                        segments.push(U64Segment::Array(ids.into()));
                    } else {
                        segments.push(U64Segment::SortedArray(ids.into()));
                    }
                    cursor += span;
                }
            }
        }
        (RowIdSequence(segments), holes, cursor)
    }

    /// Random allow-list mixing live ids, hole ids, and ids outside every
    /// segment.
    fn random_allow_mask(
        rng: &mut TestRng,
        live: &[u64],
        holes: &[u64],
        past_end: u64,
        count: usize,
    ) -> RowAddrMask {
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            match rng.below(10) {
                0..=5 => ids.push(live[rng.below(live.len() as u64) as usize]),
                6..=7 if !holes.is_empty() => {
                    ids.push(holes[rng.below(holes.len() as u64) as usize])
                }
                8 if live[0] > 0 => ids.push(live[0] - 1 - rng.below(live[0].min(500))),
                _ => ids.push(past_end + rng.below(500)),
            }
        }
        RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(ids.as_slice()))
    }

    /// A run that ends on the last id of an odd 2^32 block must not wrap into
    /// the block's own start: row id `2 * 2^32 - 1` is followed by `2 * 2^32`.
    #[test]
    fn test_mask_to_offset_ranges_run_ending_on_block_boundary() {
        let boundary = 2_u64 << 32;
        let sequence = RowIdSequence(vec![U64Segment::Range(boundary - 4..boundary + 4)]);

        let mask = RowAddrMask::from_block(RowAddrTreeMap::new());
        assert_eq!(sequence.mask_to_offset_ranges(&mask), vec![0..8]);

        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[
            boundary - 2,
            boundary - 1,
            boundary + 1,
        ]));
        assert_eq!(sequence.mask_to_offset_ranges(&mask), vec![2..4, 5..6]);

        let mask = RowAddrMask::from_block(RowAddrTreeMap::from_iter(&[boundary]));
        assert_eq!(sequence.mask_to_offset_ranges(&mask), vec![0..4, 5..8]);
    }

    #[test]
    fn test_mask_to_offset_ranges_matches_brute_force() {
        for seed in 0..50u64 {
            let mut rng = TestRng(seed);
            let (sequence, holes, past_end) = random_sequence(&mut rng);
            let live: Vec<u64> = sequence.iter().collect();
            assert!(!live.is_empty(), "seed {seed} generated no live ids");

            let blocked: Vec<u64> = (0..30.min(live.len()))
                .map(|_| live[rng.below(live.len() as u64) as usize])
                .collect();
            let mut masks = vec![
                RowAddrMask::allow_nothing(),
                RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(live.as_slice())),
                RowAddrMask::default(),
                RowAddrMask::from_block(RowAddrTreeMap::new()),
                RowAddrMask::from_block(RowAddrTreeMap::from_iter(blocked.as_slice())),
            ];
            for _ in 0..3 {
                let count = 1 + rng.below(20) as usize;
                masks.push(random_allow_mask(&mut rng, &live, &holes, past_end, count));
            }
            let medium = live.len().clamp(1, 1_000);
            masks.push(random_allow_mask(&mut rng, &live, &holes, past_end, medium));
            // Broader than the bitmap span: keeps the old range-based path.
            let min_live = live.iter().min().copied().unwrap_or(0);
            let cover = past_end.saturating_sub(min_live).max(1);
            let mut broad: Vec<u64> = live.clone();
            broad.extend(past_end..past_end + 2 * cover + 50);
            masks.push(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
                broad.as_slice(),
            )));
            // Only missing ids: holes plus ids outside every segment.
            if holes.is_empty() {
                let beyond: Vec<u64> = (0..50).map(|i| past_end + i).collect();
                masks.push(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
                    beyond.as_slice(),
                )));
            } else {
                masks.push(random_allow_mask(&mut rng, &holes, &holes, past_end, 50));
            }

            for (i, mask) in masks.iter().enumerate() {
                assert_eq!(
                    sequence.mask_to_offset_ranges(mask),
                    oracle_mask_to_offset_ranges(&sequence, mask),
                    "seed {seed} mask {i}"
                );
            }
        }
    }

    #[test]
    fn test_mask_to_offset_ranges_multiple_bitmap_segments() {
        // Live ids and their offsets:
        // seg0 Range(0..5):                0..5      -> offsets 0..5
        // seg1 bitmap 100..110, holes
        //   102, 107: 100,101,103,104,105,106,108,109 -> offsets 5..13
        // seg2 bitmap 200..205, hole 200: 201,202,203,204 -> offsets 13..17
        let bitmap_a: Vec<bool> = (0..10).map(|i| i != 2 && i != 7).collect();
        let bitmap_b: Vec<bool> = (0..5).map(|i| i != 0).collect();
        let sequence = RowIdSequence(vec![
            U64Segment::Range(0..5),
            U64Segment::RangeWithBitmap {
                range: 100..110,
                bitmap: bitmap_a.as_slice().into(),
            },
            U64Segment::RangeWithBitmap {
                range: 200..205,
                bitmap: bitmap_b.as_slice().into(),
            },
        ]);
        // Hits in every segment plus hole ids (102, 107, 200) and ids
        // outside every segment (50, 1_000).
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[
            0, 4, 100, 103, 109, 201, 204, 102, 107, 200, 50, 1_000,
        ]));
        let ranges = sequence.mask_to_offset_ranges(&mask);
        // Offsets 0, 4, 5, 7, 12, 13, 16. Ranges stay split at the segment
        // boundaries (4..5 vs 5..6, 12..13 vs 13..14), matching the old path.
        assert_eq!(ranges, vec![0..1, 4..5, 5..6, 7..8, 12..13, 13..14, 16..17]);
        assert_eq!(ranges, oracle_mask_to_offset_ranges(&sequence, &mask));
        // A mask with no live ids selects nothing even across segments.
        let missing = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[102, 200, 50, 1_000]));
        assert!(sequence.mask_to_offset_ranges(&missing).is_empty());

        // A selection broader than the bitmap span (17 live + 100 beyond
        // every segment) keeps the old range-based path; results must match.
        let mut broad: Vec<u64> = (0..5).collect();
        broad.extend((100..110).filter(|id| *id != 102 && *id != 107));
        broad.extend(201..205);
        broad.extend(10_000..10_100);
        let broad_mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(broad.as_slice()));
        assert_eq!(
            sequence.mask_to_offset_ranges(&broad_mask),
            oracle_mask_to_offset_ranges(&sequence, &broad_mask)
        );
    }

    #[test]
    fn test_row_id_sequence_rechunk_with_empty_segments() {
        // equal case (segment exactly fills remaining space)
        let input_sequences = vec![
            RowIdSequence::from(0..2),   // [0, 1] - 2 elements
            RowIdSequence::from(20..23), // [20, 21, 22] - 3 elements
        ];
        let chunk_sizes = vec![2, 3]; // First chunk wants 2, second wants 3

        let result = rechunk_sequences(input_sequences, chunk_sizes, false).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].len(), 2);
        assert_eq!(result[1].len(), 3);

        let first_chunk: Vec<u64> = result[0].iter().collect();
        let second_chunk: Vec<u64> = result[1].iter().collect();
        assert_eq!(first_chunk, vec![0, 1]);
        assert_eq!(second_chunk, vec![20, 21, 22]);

        // less case (segment smaller than remaining space)
        let input_sequences = vec![
            RowIdSequence::from(0..2),   // [0, 1] - 2 elements (less than remaining)
            RowIdSequence::from(20..21), // [20] - 1 element (less than remaining)
            RowIdSequence::from(30..32), // [30, 31] - 2 elements (exactly fills remaining)
        ];
        let chunk_sizes = vec![5]; // Request 5 elements, have exactly 5

        let result = rechunk_sequences(input_sequences, chunk_sizes, false).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].len(), 5);

        let elements: Vec<u64> = result[0].iter().collect();
        assert_eq!(elements, vec![0, 1, 20, 30, 31]);

        // empty segment in the middle
        let input_sequences = vec![
            RowIdSequence::from(0..2),   // [0, 1] - 2 elements
            RowIdSequence::from(10..10), // [] - 0 elements (empty)
            RowIdSequence::from(20..22), // [20, 21] - 2 elements
        ];
        let chunk_sizes = vec![3, 1];
        let result = rechunk_sequences(input_sequences, chunk_sizes, false).unwrap();

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].len(), 3);
        assert_eq!(result[1].len(), 1);

        let first_chunk_elements: Vec<u64> = result[0].iter().collect();
        let second_chunk_elements: Vec<u64> = result[1].iter().collect();
        assert_eq!(first_chunk_elements, vec![0, 1, 20]);
        assert_eq!(second_chunk_elements, vec![21]);

        // multiple empty segments
        let input_sequences = vec![
            RowIdSequence::from(0..1),   // [0] - 1 element
            RowIdSequence::from(10..10), // [] - 0 elements (empty)
            RowIdSequence::from(20..20), // [] - 0 elements (empty)
            RowIdSequence::from(30..32), // [30, 31] - 2 elements
        ];
        let chunk_sizes = vec![3];
        let result = rechunk_sequences(input_sequences, chunk_sizes, false).unwrap();

        assert_eq!(result.len(), 1);
        assert_eq!(result[0].len(), 3);

        let elements: Vec<u64> = result[0].iter().collect();
        assert_eq!(elements, vec![0, 30, 31]);

        // empty segment at chunk boundary
        let input_sequences = vec![
            RowIdSequence::from(0..3), // [0, 1, 2] - 3 elements (exactly fills first chunk)
            RowIdSequence::from(10..10), // [] - 0 elements (empty, at boundary)
            RowIdSequence::from(20..22), // [20, 21] - 2 elements (for second chunk)
        ];
        let chunk_sizes = vec![3, 2];
        let result = rechunk_sequences(input_sequences, chunk_sizes, false).unwrap();

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].len(), 3);
        assert_eq!(result[1].len(), 2);

        let first_chunk_elements: Vec<u64> = result[0].iter().collect();
        let second_chunk_elements: Vec<u64> = result[1].iter().collect();
        assert_eq!(first_chunk_elements, vec![0, 1, 2]);
        assert_eq!(second_chunk_elements, vec![20, 21]);

        // empty segments with allow_incomplete = true
        let input_sequences = vec![
            RowIdSequence::from(0..2),   // [0, 1] - 2 elements
            RowIdSequence::from(10..10), // [] - 0 elements (empty)
        ];
        let chunk_sizes = vec![5]; // Request more than available
        let result = rechunk_sequences(input_sequences, chunk_sizes, true).unwrap();

        assert_eq!(result.len(), 1);
        assert_eq!(result[0].len(), 2);

        let elements: Vec<u64> = result[0].iter().collect();
        assert_eq!(elements, vec![0, 1]);
    }

    #[test]
    fn test_row_id_range_empty() {
        let seq = RowIdSequence::from(0u64..0);
        assert_eq!(seq.row_id_range(), None);
    }

    #[test]
    fn test_row_id_range_single_contiguous() {
        let seq = RowIdSequence::from(10u64..20);
        assert_eq!(seq.row_id_range(), Some(10..=19));
    }

    #[test]
    fn test_row_id_range_unsorted_array() {
        // Array variant: range() returns min..=max as bounding box
        let seq = RowIdSequence::from([50u64, 10, 30].as_slice());
        let r = seq.row_id_range().unwrap();
        assert!(*r.start() <= 10);
        assert!(*r.end() >= 50);
    }

    #[test]
    fn test_row_id_range_multi_segment() {
        // Two disjoint ranges; bounding box should span both
        let mut seq = RowIdSequence::from(0u64..5);
        seq.extend(RowIdSequence::from(100u64..105));
        let r = seq.row_id_range().unwrap();
        assert_eq!(*r.start(), 0);
        assert_eq!(*r.end(), 104);
    }

    fn segment_kind(segment: &U64Segment) -> &'static str {
        match segment {
            U64Segment::Range(_) => "range",
            U64Segment::Ranges { .. } => "ranges",
            U64Segment::RangeWithHoles { .. } => "holes",
            U64Segment::RangeWithBitmap { .. } => "bitmap",
            U64Segment::SortedArray(_) => "sorted_array",
            U64Segment::Array(_) => "array",
        }
    }

    fn sorted_array(values: impl IntoIterator<Item = u64>) -> U64Segment {
        U64Segment::SortedArray(values.into_iter().collect::<Vec<_>>().into())
    }

    #[rstest]
    // Two far-apart source ranges in one sorted array: a hole array per chunk.
    #[case::far_apart_pieces(
        vec![sorted_array((0..1000).chain(5_000_000_000..5_000_001_000).filter(|v| v % 250 != 7))],
        vec!["holes", "holes"], true)]
    // Every third id missing: a bitmap.
    #[case::dense_holes(vec![sorted_array((0..60_000).filter(|v| v % 3 != 0))], vec!["bitmap"], true)]
    // A bitmap whose holes span many bytes as well as single bits.
    #[case::bitmap_long_hole(
        vec![sorted_array((0..60_000).filter(|v| v % 3 != 0 && !(1_001..20_006).contains(v)))],
        vec!["bitmap"], true)]
    // One wide hole: two `Range` segments, folded into `Ranges` in memory.
    #[case::wide_hole(vec![sorted_array((0..100).chain(50_000..65_536))], vec!["ranges"], true)]
    // A span above u16 packs offsets as u32; the gap empties the chunks between,
    // and the piece after it opens with a hole-free `RangeWithHoles` so no
    // reader folds the two `Range` runs across the gap.
    #[case::u32_offsets(
        vec![sorted_array((0..100).chain(1_000_000..1_000_100))],
        vec!["range", "holes", "range"], true)]
    // Hole-free stretches across segments and chunks merge into one `Range`.
    #[case::adjacent(
        vec![U64Segment::Range(0..10), U64Segment::Range(10..70_000), sorted_array(70_000..70_003)],
        vec!["range"], true)]
    // Sequence order is kept when the ids go backwards.
    #[case::backwards(
        vec![U64Segment::Range(1000..2000), U64Segment::Range(0..500)],
        vec!["range", "range"], true)]
    // An unsorted array is kept as it is.
    #[case::unsorted(vec![U64Segment::Array(vec![5, 3, 9].into())], vec!["array"], true)]
    // An array between two far-apart ranges breaks the fold by itself: no breaker.
    #[case::array_between_pieces(
        vec![U64Segment::Range(0..100), U64Segment::Array(vec![7, 5, 3].into()), U64Segment::Range(1_000_000..1_000_100)],
        vec!["range", "array", "range"], true)]
    // `Range` cannot hold an exclusive end past u64::MAX: left as is.
    #[case::max_id(vec![sorted_array([5, u64::MAX])], vec!["sorted_array"], true)]
    // A bitmap whose length is not a multiple of 8, with a run at each end;
    // two bytes of bitmap beat two u16 holes, so it stays a bitmap.
    #[case::bitmap_input(
        vec![U64Segment::RangeWithBitmap { range: 0..13, bitmap: {
            let mut bitmap = Bitmap::new_full(13);
            bitmap.clear(5);
            bitmap.clear(6);
            bitmap
        } }],
        vec!["bitmap"], true)]
    #[case::empty(vec![], vec![], true)]
    fn test_reencode(
        #[case] segments: Vec<U64Segment>,
        #[case] kinds: Vec<&str>,
        #[case] shrinks: bool,
    ) {
        let sequence = RowIdSequence(segments);
        let reencoded = sequence.reencode();
        assert_eq!(
            reencoded.0.iter().map(segment_kind).collect::<Vec<_>>(),
            kinds
        );
        let values = sequence.iter().collect::<Vec<_>>();
        assert_eq!(reencoded.iter().collect::<Vec<_>>(), values);
        let wire = write_row_ids(&reencoded);
        assert_eq!(
            read_row_ids(&wire).unwrap().iter().collect::<Vec<_>>(),
            values
        );
        assert_eq!(wire.len() <= write_row_ids(&sequence).len(), shrinks);
    }

    #[test]
    fn test_reencode_breaks_the_range_fold_between_pieces() {
        // Two hole-free pieces 1M ids apart: on the wire a `Range`, then a
        // one-id `RangeWithHoles` and the rest of the second piece as a
        // `Range`, which `read_row_ids` keeps apart instead of folding into
        // one `Ranges` spanning the gap.
        let sequence = RowIdSequence(vec![sorted_array((0..100).chain(1_000_000..1_000_100))]);
        let decoded = read_row_ids(&write_row_ids(&sequence.reencode())).unwrap();
        assert!(matches!(
            decoded.segments(),
            [
                U64Segment::Range(_),
                U64Segment::RangeWithHoles { range, .. },
                U64Segment::Range(rest)
            ] if range.end - range.start == 1 && rest.start == 1_000_001
        ));
        assert_eq!(
            decoded.iter().collect::<Vec<_>>(),
            sequence.iter().collect::<Vec<_>>()
        );
        // A chunk of `Range` runs that opens a piece leads with the one-id
        // breaker and keeps the rest as runs.
        let sequence = RowIdSequence(vec![sorted_array(
            (0..100)
                .chain(1_048_576..1_048_676)
                .chain(1_100_000..1_114_112),
        )]);
        let decoded = read_row_ids(&write_row_ids(&sequence.reencode())).unwrap();
        assert!(
            matches!(
                decoded.segments(),
                [
                    U64Segment::Range(_),
                    U64Segment::RangeWithHoles { .. },
                    U64Segment::Ranges { .. }
                ]
            ),
            "{:?}",
            decoded
                .segments()
                .iter()
                .map(segment_kind)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_range_runs_span_a_gap() {
        let wide = RowIdSequence(vec![
            U64Segment::Range(0..100),
            U64Segment::Range(1_000_000..1_000_100),
        ]);
        assert!(wide.range_runs_span_a_gap());
        // Folded on read, the same two runs are one `Ranges` segment.
        assert!(
            read_row_ids(&write_row_ids(&wide))
                .unwrap()
                .range_runs_span_a_gap()
        );
        let near = RowIdSequence(vec![
            U64Segment::Range(0..100),
            U64Segment::Range(50_000..50_100),
        ]);
        assert!(!near.range_runs_span_a_gap());
        let broken = RowIdSequence(vec![
            U64Segment::Range(0..100),
            U64Segment::RangeWithHoles {
                range: 1_000_000..1_000_100,
                holes: Vec::new().into(),
            },
        ]);
        assert!(!broken.range_runs_span_a_gap());
        assert!(!wide.reencode().range_runs_span_a_gap());
    }

    #[test]
    fn test_range_segments_sequence_matches_bitmap_sequence() {
        let live: Vec<u64> = (0..600u64)
            .filter(|v| !(50..250).contains(v) && !(300..310).contains(v))
            .collect();
        let bitmap_sequence = RowIdSequence::from(live.as_slice());
        assert!(matches!(
            bitmap_sequence.0.as_slice(),
            [U64Segment::RangeWithBitmap { .. }]
        ));
        let runs_sequence = bitmap_sequence.reencode();
        assert!(matches!(
            runs_sequence.0.as_slice(),
            [U64Segment::Ranges { .. }]
        ));
        // Idempotent: a second pass changes nothing.
        assert_eq!(runs_sequence.reencode(), runs_sequence);

        assert_eq!(runs_sequence.iter().collect::<Vec<_>>(), live);
        assert_eq!(runs_sequence.len(), bitmap_sequence.len());
        let mut cursor = runs_sequence.cursor();
        let mut chunked = Vec::new();
        for start in (0..live.len()).step_by(37) {
            let end = (start + 37).min(live.len());
            chunked.extend(runs_sequence.select_range_with_cursor(&mut cursor, start..end));
        }
        assert_eq!(chunked, live);
        let picks = [0usize, 5, 49, 50, 300];
        assert_eq!(
            runs_sequence
                .select(picks.iter().copied())
                .collect::<Vec<_>>(),
            bitmap_sequence
                .select(picks.iter().copied())
                .collect::<Vec<_>>()
        );

        for mask in [
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[0, 49, 50, 100, 250, 251, 599])),
            RowAddrMask::from_block(RowAddrTreeMap::from_iter(&[0, 250, 305, 599])),
        ] {
            assert_eq!(
                runs_sequence.mask_to_offset_ranges(&mask),
                bitmap_sequence.mask_to_offset_ranges(&mask)
            );
        }
        assert_eq!(
            RowAddrTreeMap::from(&runs_sequence),
            RowAddrTreeMap::from(&bitmap_sequence)
        );
        assert_eq!(
            read_row_ids(write_row_ids(&runs_sequence).as_slice()).unwrap(),
            runs_sequence
        );
    }

    #[test]
    fn encoded_u64_array_roundtrips_full_width_values() {
        use crate::rowids::encoded_array::EncodedU64Array;

        let values = vec![0, u32::MAX as u64, u32::MAX as u64 + 1];
        let array = EncodedU64Array::from(values.clone());
        assert!(matches!(array, EncodedU64Array::U64(_)));

        let sequence = RowIdSequence(vec![U64Segment::SortedArray(array)]);
        let decoded = read_row_ids(write_row_ids(&sequence).as_slice()).unwrap();
        assert_eq!(decoded.iter().collect::<Vec<_>>(), values);
    }
}
