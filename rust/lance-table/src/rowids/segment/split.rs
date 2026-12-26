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
        let first_bit = bitmap::next_zero_bit(bitmap.bytes(), end_bit_excl, start_bit);
        let holes = if first_bit >= end_bit_excl {
            EncodedU64Array::U64(Vec::new())
        } else {
            let last_bit = prev_zero_bit(bitmap.bytes(), first_bit, end_bit_excl)
                .expect("at least one zero bit exists at first_bit");
            let min = range.start + first_bit as u64;
            let max = range.start + last_bit as u64;
            let mut bit = first_bit;
            let values = std::iter::from_fn(|| {
                if bit > last_bit {
                    return None;
                }
                let id = range.start + bit as u64;
                bit = bitmap::next_zero_bit(bitmap.bytes(), last_bit + 1, bit + 1);
                Some(id)
            });
            encode_sorted_holes(n_holes, min, max, values)
        };
        Some(U64Segment::RangeWithHoles {
            range: x..exclusive_end,
            holes,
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

fn encode_holes_slice(holes: &EncodedU64Array, lo: usize, hi: usize) -> EncodedU64Array {
    let n_holes = hi - lo;
    if n_holes == 0 {
        return EncodedU64Array::U64(Vec::new());
    }
    match holes {
        EncodedU64Array::U16 { base, offsets } => {
            let slice = &offsets[lo..hi];
            let first = slice[0];
            let min = *base + first as u64;
            let mut out = Vec::with_capacity(n_holes);
            out.extend(slice.iter().map(|&o| o - first));
            EncodedU64Array::U16 {
                base: min,
                offsets: out,
            }
        }
        EncodedU64Array::U32 { base, offsets } => {
            let slice = &offsets[lo..hi];
            let first = slice[0];
            let last = slice[n_holes - 1];
            let min = *base + first as u64;
            let span = last - first;
            if span <= u16::MAX as u32 {
                let mut out = Vec::with_capacity(n_holes);
                out.extend(slice.iter().map(|&o| (o - first) as u16));
                EncodedU64Array::U16 {
                    base: min,
                    offsets: out,
                }
            } else {
                let mut out = Vec::with_capacity(n_holes);
                out.extend(slice.iter().map(|&o| o - first));
                EncodedU64Array::U32 {
                    base: min,
                    offsets: out,
                }
            }
        }
        EncodedU64Array::U64(values) => {
            let slice = &values[lo..hi];
            let min = slice[0];
            let max = slice[n_holes - 1];
            let span = max - min;
            if span <= u16::MAX as u64 {
                let mut out = Vec::with_capacity(n_holes);
                out.extend(slice.iter().map(|&v| (v - min) as u16));
                EncodedU64Array::U16 {
                    base: min,
                    offsets: out,
                }
            } else if span <= u32::MAX as u64 {
                let mut out = Vec::with_capacity(n_holes);
                out.extend(slice.iter().map(|&v| (v - min) as u32));
                EncodedU64Array::U32 {
                    base: min,
                    offsets: out,
                }
            } else {
                EncodedU64Array::U64(slice.to_vec())
            }
        }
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
        return Some(U64Segment::RangeWithHoles {
            range: x..exclusive_end,
            holes: encode_holes_slice(holes, lo, hi),
        });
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

/// Bit index of the last cleared bit in LSB-first `data` within
/// `[start_bit, end_bit)`, or `None` if none exists.
#[inline]
fn prev_zero_bit(data: &[u8], start_bit: usize, end_bit: usize) -> Option<usize> {
    if start_bit >= end_bit {
        return None;
    }
    let last_bit = end_bit - 1;
    let first_byte = start_bit >> 3;
    let last_byte = last_bit >> 3;
    let tail_mask = 0xFFu8 >> (7 - (last_bit & 7));
    if first_byte == last_byte {
        let head_mask = 0xFFu8 << (start_bit & 7);
        let masked = (!data[last_byte]) & head_mask & tail_mask;
        return (masked != 0).then(|| (last_byte << 3) + (7 - masked.leading_zeros() as usize));
    }
    let masked_tail = (!data[last_byte]) & tail_mask;
    if masked_tail != 0 {
        return Some((last_byte << 3) + (7 - masked_tail.leading_zeros() as usize));
    }
    let mut b = last_byte;
    while b > first_byte + 1 {
        b -= 1;
        let inverted = !data[b];
        if inverted != 0 {
            return Some((b << 3) + (7 - inverted.leading_zeros() as usize));
        }
    }
    let head_mask = 0xFFu8 << (start_bit & 7);
    let masked_head = (!data[first_byte]) & head_mask;
    (masked_head != 0).then(|| (first_byte << 3) + (7 - masked_head.leading_zeros() as usize))
}

fn encode_sorted_holes<I>(n_holes: usize, min: u64, max: u64, values: I) -> EncodedU64Array
where
    I: IntoIterator<Item = u64>,
{
    if n_holes == 0 {
        return EncodedU64Array::U64(Vec::new());
    }
    let span = max - min;
    if span <= u16::MAX as u64 {
        let mut offsets = Vec::with_capacity(n_holes);
        offsets.extend(values.into_iter().map(|v| (v - min) as u16));
        EncodedU64Array::U16 { base: min, offsets }
    } else if span <= u32::MAX as u64 {
        let mut offsets = Vec::with_capacity(n_holes);
        offsets.extend(values.into_iter().map(|v| (v - min) as u32));
        EncodedU64Array::U32 { base: min, offsets }
    } else {
        let mut out = Vec::with_capacity(n_holes);
        out.extend(values);
        EncodedU64Array::U64(out)
    }
}

#[inline(never)]
fn encode_sorted_gaps<I>(n_holes: usize, mut gaps: I) -> EncodedU64Array
where
    I: DoubleEndedIterator<Item = Range<u64>>,
{
    let Some(first_gap) = gaps.find(|g| !g.is_empty()) else {
        return EncodedU64Array::U64(Vec::new());
    };
    let last_gap = gaps.rfind(|g| !g.is_empty());
    let min = first_gap.start;
    let max = last_gap.as_ref().map_or(first_gap.end, |g| g.end) - 1;
    let span = max - min;
    if span <= u16::MAX as u64 {
        let mut offsets = Vec::with_capacity(n_holes);
        offsets.extend(first_gap.map(|v| (v - min) as u16));
        for gap in gaps {
            offsets.extend(gap.map(|v| (v - min) as u16));
        }
        if let Some(last_gap) = last_gap {
            offsets.extend(last_gap.map(|v| (v - min) as u16));
        }
        EncodedU64Array::U16 { base: min, offsets }
    } else if span <= u32::MAX as u64 {
        let mut offsets = Vec::with_capacity(n_holes);
        offsets.extend(first_gap.map(|v| (v - min) as u32));
        for gap in gaps {
            offsets.extend(gap.map(|v| (v - min) as u32));
        }
        if let Some(last_gap) = last_gap {
            offsets.extend(last_gap.map(|v| (v - min) as u32));
        }
        EncodedU64Array::U32 { base: min, offsets }
    } else {
        let mut out = Vec::with_capacity(n_holes);
        out.extend(first_gap);
        for gap in gaps {
            out.extend(gap);
        }
        if let Some(last_gap) = last_gap {
            out.extend(last_gap);
        }
        EncodedU64Array::U64(out)
    }
}

fn encode_sorted_with_gaps<I>(x: u64, y: u64, len: usize, gaps: I) -> Option<U64Segment>
where
    I: DoubleEndedIterator<Item = Range<u64>>,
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
        Some(U64Segment::RangeWithHoles {
            range: x..exclusive_end,
            holes: encode_sorted_gaps(n_holes, gaps),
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
