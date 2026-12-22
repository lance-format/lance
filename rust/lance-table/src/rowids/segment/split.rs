// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;

use super::super::bitmap::{self, Bitmap};
use super::super::encoded_array::EncodedU64Array;
use super::super::mask::is_strictly_sorted_in_range;
use super::super::runs::HoleRuns;
use super::{SegmentCursorState, SegmentStats, U64Segment};

/// Stateful splitter that cuts one owned [`U64Segment`] into sequential pieces
/// without rescanning already-consumed prefixes or recomputing segment length.
pub(in crate::rowids) struct SegmentSplit {
    segment: U64Segment,
    offset: usize,
    remaining: usize,
    cursor: SegmentCursorState,
    fast_path: bool,
}

impl SegmentSplit {
    pub(in crate::rowids) fn open(segment: U64Segment) -> Self {
        let remaining = segment.len();
        let fast_path = match &segment {
            U64Segment::Range(_) | U64Segment::SortedArray(_) | U64Segment::Array(_) => true,
            U64Segment::RangeWithBitmap { range, bitmap } => range
                .end
                .checked_sub(range.start)
                .and_then(|span| usize::try_from(span).ok())
                .is_some_and(|span| span == bitmap.len() && bitmap.has_valid_padding()),
            U64Segment::RangeWithHoles { range, holes } => {
                range.start <= range.end
                    && holes_are_valid(range, holes)
                    && (range.end - range.start) >= holes.len() as u64
            }
            U64Segment::Ranges { range, runs } => range
                .end
                .checked_sub(range.start)
                .and_then(|span| u32::try_from(span).ok())
                .is_some_and(|span| span == runs.span()),
        };
        Self {
            segment,
            offset: 0,
            remaining,
            cursor: SegmentCursorState::default(),
            fast_path,
        }
    }

    #[inline]
    pub(in crate::rowids) fn remaining(&self) -> usize {
        self.remaining
    }

    pub(in crate::rowids) fn take_next(&mut self, len: usize) -> U64Segment {
        debug_assert!(len > 0 && len <= self.remaining);
        let start = self.offset;
        let end = start + len;
        let piece = if self.fast_path {
            if let Some(piece) = self.take_fast(start, end) {
                piece
            } else {
                self.fast_path = false;
                self.segment.slice(start, len)
            }
        } else {
            self.segment.slice(start, len)
        };
        self.offset = end;
        self.remaining -= len;
        piece
    }

    fn take_fast(&mut self, start: usize, end: usize) -> Option<U64Segment> {
        let len = end - start;
        let last_rank = end - 1;
        match &self.segment {
            U64Segment::Range(_) => Some(self.segment.slice(start, len)),
            U64Segment::RangeWithBitmap { range, bitmap } => {
                let x = self.cursor.get(&self.segment, start)?;
                let y = if len == 1 {
                    x
                } else {
                    self.cursor.get(&self.segment, last_rank)?
                };
                take_bitmap(range, bitmap, x, y, len)
            }
            U64Segment::RangeWithHoles { range, holes } => {
                take_holes(&self.segment, range, holes, start, last_rank, len)
            }
            U64Segment::Ranges { range, runs } => take_ranges(range, runs, start, last_rank, len),
            U64Segment::SortedArray(_) | U64Segment::Array(_) => {
                let mut values = Vec::with_capacity(len);
                self.cursor
                    .extend_range(&self.segment, start..end, &mut values);
                Some(U64Segment::from_slice(&values))
            }
        }
    }
}

fn holes_are_valid(range: &Range<u64>, holes: &EncodedU64Array) -> bool {
    match holes {
        EncodedU64Array::U16 { base, offsets } => {
            is_strictly_sorted_in_range(*base, offsets, range)
        }
        EncodedU64Array::U32 { base, offsets } => {
            is_strictly_sorted_in_range(*base, offsets, range)
        }
        EncodedU64Array::U64(values) => is_strictly_sorted_in_range(0, values, range),
    }
}

fn take_bitmap(
    range: &Range<u64>,
    bitmap: &Bitmap,
    x: u64,
    y: u64,
    len: usize,
) -> Option<U64Segment> {
    if x < range.start || x > y || y >= range.end {
        return None;
    }
    let start_bit = usize::try_from(x.checked_sub(range.start)?).ok()?;
    let end_bit_excl = usize::try_from(y.checked_sub(range.start)?.checked_add(1)?).ok()?;
    if start_bit >= end_bit_excl || end_bit_excl > bitmap.len() {
        return None;
    }
    let window_len = end_bit_excl - start_bit;
    let span = window_len as u128;
    if span < len as u128 {
        return None;
    }
    let exclusive_end = y.checked_add(1)?;
    if span == len as u128 {
        return Some(U64Segment::Range(x..exclusive_end));
    }

    let stats = SegmentStats {
        min: x,
        max: y,
        count: len as u64,
        sorted: true,
    };
    let [holes_size, bitmap_size, array_size] = U64Segment::sorted_sequence_sizes(&stats);
    if holes_size <= bitmap_size && holes_size <= array_size {
        let n_holes = (span - len as u128) as usize;
        let mut holes = Vec::with_capacity(n_holes);
        let mut bit = bitmap::next_zero_bit(bitmap.bytes(), end_bit_excl, start_bit);
        while bit < end_bit_excl {
            holes.push(range.start + bit as u64);
            bit = bitmap::next_zero_bit(bitmap.bytes(), end_bit_excl, bit + 1);
        }
        Some(U64Segment::RangeWithHoles {
            range: x..exclusive_end,
            holes: EncodedU64Array::from(holes),
        })
    } else if bitmap_size <= array_size {
        Some(U64Segment::RangeWithBitmap {
            range: x..exclusive_end,
            bitmap: bitmap.copy_window(start_bit, window_len),
        })
    } else {
        let mut bit = bitmap::next_set_bit(bitmap.bytes(), end_bit_excl, start_bit);
        let values = std::iter::from_fn(|| {
            if bit >= end_bit_excl {
                return None;
            }
            let id = range.start + bit as u64;
            bit = bitmap::next_set_bit(bitmap.bytes(), end_bit_excl, bit + 1);
            Some(id)
        });
        Some(U64Segment::SortedArray(
            EncodedU64Array::from_nonempty_with_bounds(values, x, y),
        ))
    }
}

fn take_holes(
    segment: &U64Segment,
    range: &Range<u64>,
    holes: &EncodedU64Array,
    start: usize,
    last_rank: usize,
    len: usize,
) -> Option<U64Segment> {
    let x = segment.get(start)?;
    let y = if len == 1 { x } else { segment.get(last_rank)? };
    if x < range.start || x > y || y >= range.end {
        return None;
    }
    let first_hole = x.checked_sub(range.start)?.checked_sub(start as u64)?;
    let last_hole = y.checked_sub(range.start)?.checked_sub(last_rank as u64)?;
    if first_hole > last_hole {
        return None;
    }
    let lo = usize::try_from(first_hole).ok()?;
    let hi = usize::try_from(last_hole).ok()?;
    if hi > holes.len() {
        return None;
    }
    let gaps = (lo..hi).map(|idx| {
        let hole = holes.get(idx).expect("hole index verified within bounds");
        hole..hole + 1
    });
    encode_sorted_with_gaps(x, y, len, gaps)
}

fn take_ranges(
    range: &Range<u64>,
    runs: &HoleRuns,
    start: usize,
    last_rank: usize,
    len: usize,
) -> Option<U64Segment> {
    let first_rank = u32::try_from(start).ok()?;
    let last_rank = u32::try_from(last_rank).ok()?;
    let first_off = runs.offset_at(first_rank)?;
    let last_off = if len == 1 {
        first_off
    } else {
        runs.offset_at(last_rank)?
    };
    let x = range.start.checked_add(u64::from(first_off))?;
    let y = range.start.checked_add(u64::from(last_off))?;
    if x < range.start || x > y || y >= range.end {
        return None;
    }
    let base = range.start;
    let gaps = runs
        .gaps_between(first_rank, last_rank)
        .map(|gap| (base + u64::from(gap.start))..(base + u64::from(gap.end)));
    encode_sorted_with_gaps(x, y, len, gaps)
}

fn encode_sorted_with_gaps<I>(x: u64, y: u64, len: usize, gaps: I) -> Option<U64Segment>
where
    I: Iterator<Item = Range<u64>>,
{
    let exclusive_end = y.checked_add(1)?;
    let span = y as u128 - x as u128 + 1;
    if span < len as u128 {
        return None;
    }
    if span == len as u128 {
        return Some(U64Segment::Range(x..exclusive_end));
    }

    let stats = SegmentStats {
        min: x,
        max: y,
        count: len as u64,
        sorted: true,
    };
    let [holes_size, bitmap_size, array_size] = U64Segment::sorted_sequence_sizes(&stats);
    if holes_size <= bitmap_size && holes_size <= array_size {
        let n_holes = (span - len as u128) as usize;
        let mut hole_values = Vec::with_capacity(n_holes);
        for gap in gaps {
            hole_values.extend(gap);
        }
        Some(U64Segment::RangeWithHoles {
            range: x..exclusive_end,
            holes: EncodedU64Array::from(hole_values),
        })
    } else if bitmap_size <= array_size {
        let window_len = usize::try_from(span).ok()?;
        let mut bitmap = Bitmap::new_full(window_len);
        for gap in gaps {
            let rel_start = (gap.start - x) as usize;
            let rel_end = (gap.end - x) as usize;
            bitmap.clear_range(rel_start..rel_end);
        }
        Some(U64Segment::RangeWithBitmap {
            range: x..exclusive_end,
            bitmap,
        })
    } else {
        let iter = ComplementIter {
            cur: x,
            end: exclusive_end,
            pending: 0..0,
            gaps,
        };
        Some(U64Segment::SortedArray(
            EncodedU64Array::from_nonempty_with_bounds(iter, x, y),
        ))
    }
}

struct ComplementIter<I> {
    cur: u64,
    end: u64,
    pending: Range<u64>,
    gaps: I,
}

impl<I: Iterator<Item = Range<u64>>> Iterator for ComplementIter<I> {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        loop {
            if let Some(id) = self.pending.next() {
                return Some(id);
            }
            if let Some(gap) = self.gaps.next() {
                self.pending = self.cur..gap.start;
                self.cur = gap.end;
            } else if self.cur < self.end {
                self.pending = self.cur..self.end;
                self.cur = self.end;
            } else {
                return None;
            }
        }
    }
}

#[cfg(test)]
mod tests;
