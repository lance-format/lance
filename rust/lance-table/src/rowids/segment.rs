// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::{Range, RangeInclusive};

use super::{bitmap::Bitmap, encoded_array::EncodedU64Array, runs::HoleRuns};
use lance_core::deepsize::DeepSizeOf;

pub(super) mod split;

/// Convert an estimated serialized byte cost from `u128` to `usize`, saturating
/// at [`usize::MAX`] when the value does not fit (infeasible encodings).
#[inline]
fn u128_byte_cost_to_usize(v: u128) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// Different ways to represent a sequence of distinct u64s.
///
/// This is designed to be especially efficient for sequences that are sorted,
/// but not meaningfully larger than a `Vec<u64>` in the worst case.
///
/// The representation is chosen based on the properties of the sequence:
///                                                           
///  Sorted?───►Yes ───►Contiguous?─► Yes─► Range            
///    │                ▼                                 
///    │                No                                
///    │                ▼                                 
///    │              Dense?─────► Yes─► RangeWithBitmap/RangeWithHoles
///    │                ▼                                 
///    │                No─────────────► SortedArray      
///    ▼                                                    
///    No──────────────────────────────► Array            
///
/// "Dense" is decided based on the estimated byte size of the representation.
///
/// Size of RangeWithBitMap for N values:
///     8 bytes + 8 bytes + ceil((max - min) / 8) bytes
/// Size of SortedArray for N values (assuming u16 packed):
///     8 bytes + 8 bytes + 8 bytes + 2 bytes * N
///
#[derive(Debug, PartialEq, Eq, Clone)]
pub enum U64Segment {
    /// A contiguous sorted range of row ids.
    ///
    /// Total size: 16 bytes
    Range(Range<u64>),
    /// A sorted range of row ids, that is mostly contiguous.
    ///
    /// Total size: 24 bytes + n_holes * 4 bytes
    /// Use when: 32 * n_holes < max - min
    RangeWithHoles {
        range: Range<u64>,
        /// Bitmap of offsets from the start of the range that are holes.
        /// This is sorted, so binary search can be used. It's typically
        /// relatively small.
        holes: EncodedU64Array,
    },
    /// A sorted range of row ids, that is mostly contiguous.
    ///
    /// Bitmap is 1 when the value is present, 0 when it's missing.
    ///
    /// Total size: 24 bytes + ceil((max - min) / 8) bytes
    /// Use when: max - min > 16 * len
    RangeWithBitmap { range: Range<u64>, bitmap: Bitmap },
    /// Two or more sorted, disjoint ranges of row ids, held compactly.
    ///
    /// This is how a run of consecutive `Range` segments is kept in memory:
    /// on the wire it is exactly those `Range` segments, so it needs no format
    /// support (see `read_row_ids` in `serde`). In memory it is two
    /// `u32` per range plus prefix sums, and lookups are a binary search,
    /// where separate segments would cost a heap enum each and linear scans.
    ///
    /// Total size on the wire: ~16 bytes per range.
    /// Use when: cheaper than a hole array or a bitmap, and only for tables
    /// that opted in (see `RowIdSequence::reencode`); `from_slice` never
    /// picks it.
    Ranges { range: Range<u64>, runs: HoleRuns },
    /// A sorted array of row ids, that is sparse.
    ///
    /// Total size: 24 bytes + 2 * n_values bytes
    SortedArray(EncodedU64Array),
    /// An array of row ids, that is not sorted.
    Array(EncodedU64Array),
}

impl DeepSizeOf for U64Segment {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Range(_) => 0,
            Self::RangeWithHoles { holes, .. } => holes.deep_size_of_children(context),
            Self::RangeWithBitmap { bitmap, .. } => bitmap.deep_size_of_children(context),
            Self::Ranges { runs, .. } => runs.deep_size_of_children(context),
            Self::SortedArray(array) => array.deep_size_of_children(context),
            Self::Array(array) => array.deep_size_of_children(context),
        }
    }
}

/// Statistics about a segment of u64s.
#[derive(Debug)]
struct SegmentStats {
    /// Min value in the segment.
    min: u64,
    /// Max value in the segment
    max: u64,
    /// Total number of values in the segment
    count: u64,
    /// Whether the segment is sorted
    sorted: bool,
}

impl SegmentStats {
    /// Number of missing values ("holes") in the range `[min, max]`.
    ///
    /// Returns `u128` because the total slot count `max - min + 1` can be up
    /// to `2^64` (when `min = 0, max = u64::MAX`), which exceeds `u64::MAX`.
    fn n_holes(&self) -> u128 {
        debug_assert!(self.sorted);
        if self.count == 0 {
            0
        } else {
            let total_slots = self.max as u128 - self.min as u128 + 1;
            total_slots - self.count as u128
        }
    }
}

impl U64Segment {
    /// Return the values that are missing from the slice.
    fn holes_in_slice<'a>(
        range: RangeInclusive<u64>,
        existing: impl IntoIterator<Item = u64> + 'a,
    ) -> impl Iterator<Item = u64> + 'a {
        let mut existing = existing.into_iter().peekable();
        range.filter(move |val| {
            if let Some(&existing_val) = existing.peek()
                && existing_val == *val
            {
                existing.next();
                return false;
            }
            true
        })
    }

    fn compute_stats(values: impl IntoIterator<Item = u64>) -> SegmentStats {
        let mut sorted = true;
        let mut min = u64::MAX;
        let mut max = 0;
        let mut count = 0;

        for val in values {
            count += 1;
            if val < min {
                min = val;
            }
            if val > max {
                max = val;
            }
            if sorted && count > 1 && val < max {
                sorted = false;
            }
        }

        if count == 0 {
            min = 0;
            max = 0;
        }

        SegmentStats {
            min,
            max,
            count,
            sorted,
        }
    }

    /// Estimate the serialized byte size of each sorted encoding variant.
    ///
    /// All arithmetic is performed in `u128` to avoid overflow when the range
    /// span `max - min + 1` approaches or exceeds `2^64`. Infeasible sizes
    /// saturate to `usize::MAX` so they always lose the `min()` comparison.
    fn sorted_sequence_sizes(stats: &SegmentStats) -> [usize; 3] {
        let n_holes = stats.n_holes();
        let total_slots = stats.max as u128 - stats.min as u128 + 1;

        let range_with_holes = 24u128.saturating_add(4u128.saturating_mul(n_holes));
        let range_with_bitmap = 24u128.saturating_add(total_slots.div_ceil(8));
        let sorted_array = 24u128.saturating_add(2u128.saturating_mul(stats.count as u128));

        [
            u128_byte_cost_to_usize(range_with_holes),
            u128_byte_cost_to_usize(range_with_bitmap),
            u128_byte_cost_to_usize(sorted_array),
        ]
    }

    fn from_stats_and_sequence(
        stats: SegmentStats,
        sequence: impl IntoIterator<Item = u64>,
    ) -> Self {
        if stats.sorted {
            let n_holes = stats.n_holes();
            // Range-backed encodings store an exclusive end as `Range<u64>`,
            // which cannot represent `u64::MAX + 1`. Compute the end once and
            // gate all range-backed branches on its representability.
            let exclusive_end = stats.max.checked_add(1);
            if stats.count == 0 {
                Self::Range(0..0)
            } else if n_holes == 0 && exclusive_end.is_some() {
                Self::Range(stats.min..exclusive_end.unwrap())
            } else if let Some(end) = exclusive_end {
                let sizes = Self::sorted_sequence_sizes(&stats);
                let min_size = sizes.iter().min().unwrap();
                if min_size == &sizes[0] {
                    let range = stats.min..end;
                    let mut holes =
                        Self::holes_in_slice(stats.min..=stats.max, sequence).collect::<Vec<_>>();
                    holes.sort_unstable();
                    let holes = EncodedU64Array::from(holes);
                    Self::RangeWithHoles { range, holes }
                } else if min_size == &sizes[1] {
                    let range = stats.min..end;
                    let mut bitmap = Bitmap::new_full((stats.max - stats.min) as usize + 1);
                    for hole in Self::holes_in_slice(stats.min..=stats.max, sequence) {
                        let offset = (hole - stats.min) as usize;
                        bitmap.clear(offset);
                    }
                    Self::RangeWithBitmap { range, bitmap }
                } else {
                    Self::SortedArray(EncodedU64Array::from_nonempty_with_bounds(
                        sequence, stats.min, stats.max,
                    ))
                }
            } else {
                // max == u64::MAX: exclusive end is unrepresentable in Range<u64>,
                // so no range-backed encoding can be used.
                Self::SortedArray(EncodedU64Array::from_nonempty_with_bounds(
                    sequence, stats.min, stats.max,
                ))
            }
        } else {
            Self::Array(EncodedU64Array::from_nonempty_with_bounds(
                sequence, stats.min, stats.max,
            ))
        }
    }

    pub fn from_slice(slice: &[u64]) -> Self {
        let values = slice.iter().copied();
        let stats = Self::compute_stats(values.clone());
        Self::from_stats_and_sequence(stats, values)
    }

    /// Two or more sorted, disjoint, non-adjacent ranges as one [`Self::Ranges`]
    /// segment; `None` for fewer ranges or a span that does not fit `u32`.
    pub fn from_sorted_ranges(ranges: &[Range<u64>]) -> Option<Self> {
        let [first, .., last] = ranges else {
            return None;
        };
        let base = first.start;
        let span = u32::try_from(last.end - base).ok()?;
        let hole_starts = ranges[..ranges.len() - 1]
            .iter()
            .map(|range| (range.end - base) as u32)
            .collect();
        let hole_ends = ranges[1..]
            .iter()
            .map(|range| (range.start - base) as u32)
            .collect();
        let runs = HoleRuns::try_new(span, hole_starts, hole_ends).ok()?;
        Some(Self::Ranges {
            range: base..last.end,
            runs,
        })
    }

    /// The maximal runs of consecutive ids, in sequence order.
    ///
    /// Costs the number of runs for every kind but the arrays, which cost
    /// their length; never the span, so a range with a few holes is cheap.
    /// An id of `u64::MAX` has no `Range` form and is skipped; callers check
    /// `row_id_range()` first, as `RowIdSequence::reencode` does.
    pub(crate) fn runs(&self) -> Box<dyn Iterator<Item = Range<u64>> + '_> {
        match self {
            Self::Range(range) => Box::new(std::iter::once(range.clone())),
            Self::Ranges { range, runs } => Box::new(
                runs.present_ranges()
                    .map(move |run| range.start + run.start as u64..range.start + run.end as u64),
            ),
            Self::RangeWithHoles { range, holes } => {
                let mut start = range.start;
                Box::new(
                    holes
                        .iter()
                        .chain(std::iter::once(range.end))
                        .filter_map(move |bound| {
                            let run = start..bound;
                            start = bound.saturating_add(1);
                            (!run.is_empty()).then_some(run)
                        }),
                )
            }
            Self::RangeWithBitmap { range, bitmap } => Box::new(bitmap_runs(range.start, bitmap)),
            Self::SortedArray(EncodedU64Array::U16 { base, offsets }) => {
                Box::new(sorted_runs(*base, offsets))
            }
            Self::SortedArray(EncodedU64Array::U32 { base, offsets }) => {
                Box::new(sorted_runs(*base, offsets))
            }
            Self::SortedArray(EncodedU64Array::U64(values)) => Box::new(sorted_runs(0, values)),
            _ => {
                let mut values = self.iter().peekable();
                Box::new(std::iter::from_fn(move || {
                    let start = values.next()?;
                    let mut end = start.saturating_add(1);
                    while values.next_if_eq(&end).is_some() {
                        end += 1;
                    }
                    Some(start..end)
                }))
            }
        }
    }
}

/// Runs of set bits of `bitmap` as id ranges from `base`. Scans a 64-bit word
/// at a time and jumps to the next edge with `trailing_zeros`, so 64 bits that
/// are all present or all missing cost one step; bits are LSB-first as in
/// [`Bitmap::get`].
fn bitmap_runs(base: u64, bitmap: &Bitmap) -> impl Iterator<Item = Range<u64>> + '_ {
    let len = bitmap.len();
    let bytes = bitmap.bytes();
    // Word `i` of the bitmap; the tail word is zero-padded, and a padded bit
    // can only be reported past `len`, which the callers clamp.
    let word = move |i: usize| -> u64 {
        let start = i * 8;
        if let Some(full) = bytes[start..].first_chunk::<8>() {
            return u64::from_le_bytes(*full);
        }
        let mut buf = [0u8; 8];
        let tail = &bytes[start..];
        buf[..tail.len()].copy_from_slice(tail);
        u64::from_le_bytes(buf)
    };
    let mut bit = 0usize;
    // Advance `bit` to the next bit for which `wanted(word)` has it set.
    let next_edge = move |mut bit: usize, wanted: fn(u64) -> u64| {
        while bit < len {
            let rest = wanted(word(bit / 64)) >> (bit % 64);
            if rest == 0 {
                bit = (bit / 64 + 1) * 64;
            } else {
                return (bit + rest.trailing_zeros() as usize).min(len);
            }
        }
        len
    };
    std::iter::from_fn(move || {
        let start = next_edge(bit, |byte| byte);
        if start >= len {
            return None;
        }
        bit = next_edge(start, |byte| !byte);
        Some(base + start as u64..base + bit as u64)
    })
}

/// Runs of consecutive values of a sorted packed array, read straight from
/// the slice: a boxed iterator call per value costs more than the scan.
fn sorted_runs<T: Copy + Into<u64>>(
    base: u64,
    offsets: &[T],
) -> impl Iterator<Item = Range<u64>> + '_ {
    let mut next = 0;
    std::iter::from_fn(move || {
        let start = base + (*offsets.get(next)?).into();
        let mut end = start.saturating_add(1);
        next += 1;
        while next < offsets.len() && base + offsets[next].into() == end {
            end += 1;
            next += 1;
        }
        Some(start..end)
    })
}

impl FromIterator<u64> for U64Segment {
    fn from_iter<T: IntoIterator<Item = u64>>(iter: T) -> Self {
        let values: Vec<u64> = iter.into_iter().collect();
        let stats = Self::compute_stats(values.iter().copied());
        Self::from_stats_and_sequence(stats, values)
    }
}

impl U64Segment {
    pub fn iter(&self) -> Box<dyn DoubleEndedIterator<Item = u64> + '_> {
        match self {
            Self::Range(range) => Box::new(range.clone()),
            Self::RangeWithHoles { range, holes } => {
                Box::new((range.start..range.end).filter(move |&val| {
                    // TODO: we could write a more optimal version of this
                    // iterator, but would need special handling to make it
                    // double ended.
                    holes.binary_search(val).is_err()
                }))
            }
            Self::RangeWithBitmap { range, bitmap } => {
                Box::new((range.start..range.end).filter(|val| {
                    let offset = (val - range.start) as usize;
                    bitmap.get(offset)
                }))
            }
            Self::Ranges { range, runs } => {
                let start = range.start;
                Box::new(runs.present_ranges().flat_map(move |offsets| {
                    (start + offsets.start as u64)..(start + offsets.end as u64)
                }))
            }
            Self::SortedArray(array) => Box::new(array.iter()),
            Self::Array(array) => Box::new(array.iter()),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Range(range) => (range.end - range.start) as usize,
            Self::RangeWithHoles { range, holes } => {
                (range.end - range.start) as usize - holes.len()
            }
            Self::RangeWithBitmap { range, bitmap } => {
                let holes = bitmap.count_zeros();
                (range.end - range.start) as usize - holes
            }
            Self::Ranges { runs, .. } => runs.present_len() as usize,
            Self::SortedArray(array) => array.len(),
            Self::Array(array) => array.len(),
        }
    }

    pub(crate) fn use_dense_range_expansion(&self, segment_len: usize) -> bool {
        let Self::RangeWithBitmap { bitmap, .. } = self else {
            return false;
        };
        // Keep sparse segments on the compact per-bit decoder. Contiguous-run
        // expansion pays off when dense bytes dominate the segment.
        let dense_threshold = bitmap.len().saturating_sub(bitmap.len() / 4);
        segment_len >= dense_threshold
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get the min and max value of the segment, excluding tombstones.
    ///
    /// Returns `None` for an empty segment, which has no extrema. Decoding accepts an
    /// empty encoding of every variant, so no arm here may assume it holds a value.
    pub fn range(&self) -> Option<RangeInclusive<u64>> {
        match self {
            Self::Range(range)
            | Self::RangeWithBitmap { range, .. }
            | Self::Ranges { range, .. }
            | Self::RangeWithHoles { range, .. } => {
                (!range.is_empty()).then(|| range.start..=(range.end - 1))
            }
            // We can assume that the array is sorted.
            Self::SortedArray(array) => Some(array.first()?..=array.last()?),
            Self::Array(array) => Some(array.min()?..=array.max()?),
        }
    }

    pub fn slice(&self, offset: usize, len: usize) -> Self {
        if len == 0 {
            return Self::Range(0..0);
        }

        // A contiguous subslice of a Range is the Range itself, so computing it
        // directly avoids decoding the values and re-encoding them through
        // from_slice's stats pass: O(1) per slice instead of O(len).
        // Out-of-bounds slices keep the generic path, which silently truncates
        // rather than panicking.
        if let Self::Range(range) = self
            && let Some(end) = offset
                .checked_add(len)
                .and_then(|end| u64::try_from(end).ok())
            && end <= range.end - range.start
        {
            let start = range.start + offset as u64;
            return Self::Range(start..start + len as u64);
        }

        let values: Vec<u64> = self.iter().skip(offset).take(len).collect();

        // `from_slice` will compute stats and select the best representation.
        Self::from_slice(&values)
    }

    pub fn position(&self, val: u64) -> Option<usize> {
        match self {
            Self::Range(range) => {
                if range.contains(&val) {
                    Some((val - range.start) as usize)
                } else {
                    None
                }
            }
            Self::RangeWithHoles { range, holes } => {
                if !range.contains(&val) {
                    return None;
                }
                // binary_search returns Err(idx) where idx is the count of holes
                // strictly less than val (holes are unique and sorted).
                match holes.binary_search(val) {
                    Ok(_) => None,
                    Err(num_holes_before) => {
                        let offset = (val - range.start) as usize;
                        Some(offset - num_holes_before)
                    }
                }
            }
            Self::Ranges { range, runs } => {
                if !range.contains(&val) {
                    return None;
                }
                runs.position((val - range.start) as u32)
                    .map(|position| position as usize)
            }
            Self::RangeWithBitmap { range, bitmap } => {
                if range.contains(&val) && bitmap.get((val - range.start) as usize) {
                    let offset = (val - range.start) as usize;
                    let num_zeros = bitmap.slice(0, offset).count_zeros();
                    Some(offset - num_zeros)
                } else {
                    None
                }
            }
            Self::SortedArray(array) => array.binary_search(val).ok(),
            Self::Array(array) => array.iter().position(|v| v == val),
        }
    }

    pub fn get(&self, i: usize) -> Option<u64> {
        match self {
            Self::Range(range) => match range.start.checked_add(i as u64) {
                Some(val) if val < range.end => Some(val),
                _ => None,
            },
            Self::RangeWithHoles { range, holes } => {
                let len = (range.end - range.start) as usize - holes.len();
                if i >= len {
                    return None;
                }
                // The i-th surviving value v satisfies v = range.start + i + k,
                // where k = |{h ∈ holes : h < v}|. holes[k] - k is monotone
                // non-decreasing in k (holes are sorted and unique), so binary
                // search for the smallest k such that holes[k] - k > range.start + i.
                let target = range.start + i as u64;
                let mut lo = 0usize;
                let mut hi = holes.len();
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    let h = holes.get(mid).unwrap();
                    if h.saturating_sub(mid as u64) > target {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                Some(range.start + i as u64 + lo as u64)
            }
            Self::RangeWithBitmap { .. } => self.cursor().get(i),
            Self::Ranges { range, runs } => u32::try_from(i)
                .ok()
                .and_then(|position| runs.offset_at(position))
                .map(|offset| range.start + offset as u64),
            Self::SortedArray(array) => array.get(i),
            Self::Array(array) => array.get(i),
        }
    }

    /// Reads values at non-decreasing indices in one pass.
    pub fn cursor(&self) -> SegmentCursor<'_> {
        SegmentCursor {
            segment: self,
            state: SegmentCursorState::default(),
        }
    }

    /// Check if a value is contained in the segment
    pub fn contains(&self, val: u64) -> bool {
        match self {
            Self::Range(range) => range.contains(&val),
            Self::RangeWithHoles { range, holes } => {
                if !range.contains(&val) {
                    return false;
                }
                // Holes are unique and sorted, so binary search matches `position()`.
                holes.binary_search(val).is_err()
            }
            Self::RangeWithBitmap { range, bitmap } => {
                if !range.contains(&val) {
                    return false;
                }
                // Check if the bitmap has the value set (not cleared)
                let idx = (val - range.start) as usize;
                bitmap.get(idx)
            }
            Self::Ranges { range, runs } => {
                range.contains(&val) && runs.position((val - range.start) as u32).is_some()
            }
            Self::SortedArray(array) => array.binary_search(val).is_ok(),
            Self::Array(array) => array.iter().any(|v| v == val),
        }
    }

    /// Produce a new segment that has `val` as the new highest value in the segment
    pub fn with_new_high(self, val: u64) -> lance_core::Result<Self> {
        // Check that the new value is higher than the current maximum
        if let Some(range) = self.range()
            && val <= *range.end()
        {
            return Err(lance_core::Error::invalid_input(format!(
                "New value {} must be higher than current maximum {}",
                val,
                range.end()
            )));
        }

        Ok(match self {
            Self::Range(range) => {
                // Special case for empty range: create a range containing only the new value
                if range.start == range.end {
                    Self::Range(Range {
                        start: val,
                        end: val + 1,
                    })
                } else if val == range.end {
                    Self::Range(Range {
                        start: range.start,
                        end: val + 1,
                    })
                } else {
                    Self::RangeWithHoles {
                        range: Range {
                            start: range.start,
                            end: val + 1,
                        },
                        holes: EncodedU64Array::U64((range.end..val).collect()),
                    }
                }
            }
            Self::RangeWithHoles { range, holes } => {
                if val == range.end {
                    Self::RangeWithHoles {
                        range: Range {
                            start: range.start,
                            end: val + 1,
                        },
                        holes,
                    }
                } else {
                    let mut new_holes: Vec<u64> = holes.iter().collect();
                    new_holes.extend(range.end..val);
                    Self::RangeWithHoles {
                        range: Range {
                            start: range.start,
                            end: val + 1,
                        },
                        holes: EncodedU64Array::U64(new_holes),
                    }
                }
            }
            Self::RangeWithBitmap { range, bitmap } => {
                let new_range = Range {
                    start: range.start,
                    end: val + 1,
                };
                let gap_size = (val - range.end) as usize;
                let new_bitmap = bitmap
                    .iter()
                    .chain(std::iter::repeat_n(false, gap_size))
                    .chain(std::iter::once(true))
                    .collect::<Vec<bool>>();

                Self::RangeWithBitmap {
                    range: new_range,
                    bitmap: Bitmap::from(new_bitmap.as_slice()),
                }
            }
            Self::Ranges { range, runs } => {
                // Rare on the append path; rebuild from the values and let
                // `from_slice` pick an encoding (the commit re-encodes runs).
                let current = Self::Ranges { range, runs };
                let mut values: Vec<u64> = current.iter().collect();
                values.push(val);
                Self::from_slice(&values)
            }
            Self::SortedArray(array) => match array {
                EncodedU64Array::U64(mut vec) => {
                    vec.push(val);
                    Self::SortedArray(EncodedU64Array::U64(vec))
                }
                EncodedU64Array::U16 { base, offsets } => {
                    if let Some(offset) = val.checked_sub(base) {
                        if offset <= u16::MAX as u64 {
                            let mut offsets = offsets;
                            offsets.push(offset as u16);
                            return Ok(Self::SortedArray(EncodedU64Array::U16 { base, offsets }));
                        } else if offset <= u32::MAX as u64 {
                            let mut u32_offsets: Vec<u32> =
                                offsets.into_iter().map(|o| o as u32).collect();
                            u32_offsets.push(offset as u32);
                            return Ok(Self::SortedArray(EncodedU64Array::U32 {
                                base,
                                offsets: u32_offsets,
                            }));
                        }
                    }
                    let mut new_array: Vec<u64> =
                        offsets.into_iter().map(|o| base + o as u64).collect();
                    new_array.push(val);
                    Self::SortedArray(EncodedU64Array::from(new_array))
                }
                EncodedU64Array::U32 { base, mut offsets } => {
                    if let Some(offset) = val.checked_sub(base)
                        && offset <= u32::MAX as u64
                    {
                        offsets.push(offset as u32);
                        return Ok(Self::SortedArray(EncodedU64Array::U32 { base, offsets }));
                    }
                    let mut new_array: Vec<u64> =
                        offsets.into_iter().map(|o| base + o as u64).collect();
                    new_array.push(val);
                    Self::SortedArray(EncodedU64Array::from(new_array))
                }
            },
            Self::Array(array) => match array {
                EncodedU64Array::U64(mut vec) => {
                    vec.push(val);
                    Self::Array(EncodedU64Array::U64(vec))
                }
                EncodedU64Array::U16 { base, offsets } => {
                    if let Some(offset) = val.checked_sub(base) {
                        if offset <= u16::MAX as u64 {
                            let mut offsets = offsets;
                            offsets.push(offset as u16);
                            return Ok(Self::Array(EncodedU64Array::U16 { base, offsets }));
                        } else if offset <= u32::MAX as u64 {
                            let mut u32_offsets: Vec<u32> =
                                offsets.into_iter().map(|o| o as u32).collect();
                            u32_offsets.push(offset as u32);
                            return Ok(Self::Array(EncodedU64Array::U32 {
                                base,
                                offsets: u32_offsets,
                            }));
                        }
                    }
                    let mut new_array: Vec<u64> =
                        offsets.into_iter().map(|o| base + o as u64).collect();
                    new_array.push(val);
                    Self::Array(EncodedU64Array::from(new_array))
                }
                EncodedU64Array::U32 { base, mut offsets } => {
                    if let Some(offset) = val.checked_sub(base)
                        && offset <= u32::MAX as u64
                    {
                        offsets.push(offset as u32);
                        return Ok(Self::Array(EncodedU64Array::U32 { base, offsets }));
                    }
                    let mut new_array: Vec<u64> =
                        offsets.into_iter().map(|o| base + o as u64).collect();
                    new_array.push(val);
                    Self::Array(EncodedU64Array::from(new_array))
                }
            },
        })
    }

    /// Delete a set of row ids from the segment.
    /// The row ids are assumed to be in the segment. (within the range, not
    /// already deleted.)
    /// They are also assumed to be ordered by appearance in the segment.
    pub fn delete(&self, vals: &[u64]) -> Self {
        // TODO: can we enforce these assumptions? or make them safer?
        debug_assert!(vals.iter().all(|&val| self.range().unwrap().contains(&val)));

        let make_new_iter = || {
            let mut vals_iter = vals.iter().copied().peekable();
            self.iter().filter(move |val| {
                if let Some(&next_val) = vals_iter.peek()
                    && next_val == *val
                {
                    vals_iter.next();
                    return false;
                }
                true
            })
        };
        let stats = Self::compute_stats(make_new_iter());
        Self::from_stats_and_sequence(stats, make_new_iter())
    }

    pub fn mask(&mut self, positions: &[u32]) {
        if positions.is_empty() {
            return;
        }
        let len = self.len();
        if positions.len() == len {
            *self = Self::Range(0..0);
            return;
        }
        // Direct fast path for masking a contiguous `Range` with sorted unique
        // in-bounds positions: constructs the optimal target segment without
        // double-iterating every surviving value through a boxed iterator.
        if let Self::Range(range) = self
            && positions.len() < len
            && (*positions.last().unwrap() as usize) < len
            && positions.windows(2).all(|w| w[0] < w[1])
        {
            let mut lead = 0usize;
            while lead < positions.len() && positions[lead] as usize == lead {
                lead += 1;
            }
            let mut trail = 0usize;
            while trail < positions.len() - lead
                && positions[positions.len() - 1 - trail] as usize == len - 1 - trail
            {
                trail += 1;
            }
            let min = range.start + lead as u64;
            let max = range.start + (len - 1 - trail) as u64;
            let interior = &positions[lead..positions.len() - trail];
            let exclusive_end = max.checked_add(1);
            if interior.is_empty()
                && let Some(end) = exclusive_end
            {
                *self = Self::Range(min..end);
                return;
            }
            let stats = SegmentStats {
                min,
                max,
                count: (len - positions.len()) as u64,
                sorted: true,
            };
            if let Some(end) = exclusive_end {
                let sizes = Self::sorted_sequence_sizes(&stats);
                let min_size = sizes.iter().min().unwrap();
                if min_size == &sizes[0] {
                    let holes: Vec<u64> =
                        interior.iter().map(|&p| range.start + p as u64).collect();
                    *self = Self::RangeWithHoles {
                        range: min..end,
                        holes: EncodedU64Array::from(holes),
                    };
                } else if min_size == &sizes[1] {
                    let mut bitmap = Bitmap::new_full((max - min) as usize + 1);
                    for &p in interior {
                        bitmap.clear(p as usize - lead);
                    }
                    *self = Self::RangeWithBitmap {
                        range: min..end,
                        bitmap,
                    };
                } else {
                    let mut values = Vec::with_capacity(stats.count as usize);
                    let mut hole_idx = 0usize;
                    for offset in lead..=(len - 1 - trail) {
                        if hole_idx < interior.len() && interior[hole_idx] as usize == offset {
                            hole_idx += 1;
                        } else {
                            values.push(range.start + offset as u64);
                        }
                    }
                    *self = Self::SortedArray(EncodedU64Array::from(values));
                }
            } else {
                let mut values = Vec::with_capacity(stats.count as usize);
                let mut hole_idx = 0usize;
                for offset in lead..=(len - 1 - trail) {
                    if hole_idx < interior.len() && interior[hole_idx] as usize == offset {
                        hole_idx += 1;
                    } else {
                        values.push(range.start + offset as u64);
                    }
                }
                *self = Self::SortedArray(EncodedU64Array::from(values));
            }
            return;
        }
        let mut masked = positions.iter().copied().peekable();
        let sequence = self.iter().enumerate().filter_map(move |(i, val)| {
            if masked.next_if_eq(&(i as u32)).is_some() {
                return None;
            }
            Some(val)
        });
        // An unordered segment can have extrema inside the surviving rows.
        if matches!(self, Self::Array(_)) {
            *self = Self::Array(EncodedU64Array::from_iter(sequence));
            return;
        }

        // To get minimum, need to find the first value that is not masked.
        let first_unmasked = (0..self.len())
            .zip(positions.iter().cycle())
            .find(|(sequential_i, i)| **i != *sequential_i as u32)
            .map(|(sequential_i, _)| sequential_i)
            .unwrap();
        let min = self.get(first_unmasked).unwrap();

        let last_unmasked = (0..self.len())
            .rev()
            .zip(positions.iter().rev().cycle())
            .filter(|(sequential_i, i)| **i != *sequential_i as u32)
            .map(|(sequential_i, _)| sequential_i)
            .next()
            .unwrap();
        let max = self.get(last_unmasked).unwrap();

        let stats = SegmentStats {
            min,
            max,
            count: (len - positions.len()) as u64,
            sorted: true,
        };
        *self = Self::from_stats_and_sequence(stats, sequence)
    }
}

/// Segment reader that keeps its scan position across calls.
pub struct SegmentCursor<'a> {
    segment: &'a U64Segment,
    state: SegmentCursorState,
}

#[derive(Debug, Default)]
pub(crate) struct SegmentCursorState {
    /// Byte the next select1 scan resumes at.
    byte_idx: usize,
    /// Set bits in the bitmap bytes before `byte_idx`.
    ones_before: usize,
}

impl SegmentCursor<'_> {
    /// The value at index `i`. A decreasing index rewinds the scan.
    pub fn get(&mut self, i: usize) -> Option<u64> {
        self.state.get(self.segment, i)
    }
}

impl SegmentCursorState {
    /// Append a contiguous range of values while preserving the bitmap scan
    /// position for the next call.
    pub(crate) fn extend_range(
        &mut self,
        segment: &U64Segment,
        selection: Range<usize>,
        values: &mut Vec<u64>,
    ) {
        let U64Segment::RangeWithBitmap { range, bitmap } = segment else {
            match segment {
                U64Segment::Range(range) => {
                    let segment_len = (range.end - range.start) as usize;
                    let end = selection.end.min(segment_len);
                    if selection.start < end {
                        values.extend(
                            (range.start + selection.start as u64)..(range.start + end as u64),
                        );
                    }
                }
                U64Segment::Ranges { range, runs } => {
                    // Positions are below the span, which fits u32.
                    let clamp = |position: usize| position.min(u32::MAX as usize) as u32;
                    runs.extend_values(
                        range.start,
                        clamp(selection.start)..clamp(selection.end),
                        values,
                    );
                }
                _ => values.extend(selection.filter_map(|index| segment.get(index))),
            }
            return;
        };

        if selection.start < self.ones_before {
            self.byte_idx = 0;
            self.ones_before = 0;
        }

        while let Some(&byte) = bitmap.data.get(self.byte_idx) {
            let ones = byte.count_ones() as usize;
            let ones_after_byte = self.ones_before + ones;
            if selection.start >= ones_after_byte {
                self.ones_before = ones_after_byte;
                self.byte_idx += 1;
                continue;
            }

            let mut remaining_bits = byte;
            let mut rank = self.ones_before;
            while remaining_bits != 0 {
                if rank >= selection.end {
                    return;
                }
                let bit = remaining_bits.trailing_zeros() as usize;
                if rank >= selection.start {
                    values.push(range.start + (self.byte_idx * 8 + bit) as u64);
                }
                remaining_bits &= remaining_bits - 1;
                rank += 1;
            }

            self.ones_before = ones_after_byte;
            self.byte_idx += 1;
            if self.ones_before >= selection.end {
                return;
            }
        }
    }

    pub(crate) fn extend_dense_range(
        &mut self,
        segment: &U64Segment,
        selection: Range<usize>,
        values: &mut Vec<u64>,
    ) {
        let U64Segment::RangeWithBitmap { range, bitmap } = segment else {
            self.extend_range(segment, selection, values);
            return;
        };
        if selection.start < self.ones_before {
            self.byte_idx = 0;
            self.ones_before = 0;
        }
        self.extend_dense_bitmap_range(range.start, bitmap.bytes(), selection, values);
    }

    #[inline]
    fn extend_dense_bitmap_range(
        &mut self,
        range_start: u64,
        bitmap_bytes: &[u8],
        selection: Range<usize>,
        values: &mut Vec<u64>,
    ) {
        while selection.start >= self.ones_before && self.byte_idx + 8 <= bitmap_bytes.len() {
            let chunk: [u8; 8] = bitmap_bytes[self.byte_idx..self.byte_idx + 8]
                .try_into()
                .unwrap();
            let ones = u64::from_le_bytes(chunk).count_ones() as usize;
            if ones <= selection.start - self.ones_before {
                self.ones_before += ones;
                self.byte_idx += 8;
            } else {
                break;
            }
        }

        while let Some(&byte) = bitmap_bytes.get(self.byte_idx) {
            let ones = byte.count_ones() as usize;
            let ones_after_byte = self.ones_before + ones;
            if selection.start >= ones_after_byte {
                self.ones_before = ones_after_byte;
                self.byte_idx += 1;
                continue;
            }

            let includes_entire_byte =
                selection.start <= self.ones_before && selection.end >= ones_after_byte;
            if includes_entire_byte && ones >= 6 {
                let byte_start = range_start + (self.byte_idx * 8) as u64;
                if byte == u8::MAX {
                    values.extend(byte_start..byte_start + 8);
                } else {
                    let mut remaining_bits = byte;
                    let mut bit_offset = 0_u64;
                    while remaining_bits != 0 {
                        let zeros = remaining_bits.trailing_zeros();
                        remaining_bits >>= zeros;
                        bit_offset += u64::from(zeros);
                        let run = remaining_bits.trailing_ones();
                        values.extend(
                            (byte_start + bit_offset)..(byte_start + bit_offset + u64::from(run)),
                        );
                        remaining_bits >>= run;
                        bit_offset += u64::from(run);
                    }
                }
                self.ones_before = ones_after_byte;
                self.byte_idx += 1;
                if self.ones_before >= selection.end {
                    return;
                }
                continue;
            }

            let mut remaining_bits = byte;
            let mut rank = self.ones_before;
            while remaining_bits != 0 {
                if rank >= selection.end {
                    return;
                }
                let bit = remaining_bits.trailing_zeros() as usize;
                if rank >= selection.start {
                    values.push(range_start + (self.byte_idx * 8 + bit) as u64);
                }
                remaining_bits &= remaining_bits - 1;
                rank += 1;
            }

            self.ones_before = ones_after_byte;
            self.byte_idx += 1;
            if self.ones_before >= selection.end {
                return;
            }
        }
    }

    /// The value at index `i`. A decreasing index rewinds the scan.
    pub(crate) fn get(&mut self, segment: &U64Segment, i: usize) -> Option<u64> {
        let U64Segment::RangeWithBitmap { range, bitmap } = segment else {
            return segment.get(i);
        };
        if i < self.ones_before {
            self.byte_idx = 0;
            self.ones_before = 0;
        }
        // Deserialization rejects a bitmap whose padding bits are set, so
        // popcount counts only valid positions.
        let mut remaining = i - self.ones_before;
        let range_start = range.start;
        let bitmap_bytes = bitmap.bytes();
        while let Some(&byte) = bitmap_bytes.get(self.byte_idx) {
            #[cfg(test)]
            super::bitmap::work_counter::record_select_byte_visit();
            let ones = byte.count_ones() as usize;
            if remaining < ones {
                let mut b = byte;
                for _ in 0..remaining {
                    b &= b - 1; // clear lowest set bit
                }
                let bit = b.trailing_zeros() as usize;
                return Some(range_start + (self.byte_idx * 8 + bit) as u64);
            }
            remaining -= ones;
            self.ones_before += ones;
            self.byte_idx += 1;
        }
        None
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn borrowed_row_ids_keep_the_same_segment_encoding() {
        const ROWS: u64 = 3 * 65_536;
        let dense_with_gaps: Vec<_> = (0..ROWS).filter(|value| value % 7 != 0).collect();
        let shuffled: Vec<_> = (0..ROWS).map(|value| (value * 7) % ROWS).collect();
        let ordered_sparse = [0, 1 << 24, 1 << 48, u64::MAX];
        for ids in [
            dense_with_gaps.as_slice(),
            shuffled.as_slice(),
            &ordered_sparse,
            &[],
        ] {
            let owned = U64Segment::from_iter(ids.iter().copied());
            let borrowed = U64Segment::from_slice(ids);
            assert_eq!(borrowed, owned);
            assert!(borrowed.iter().eq(ids.iter().copied()));
        }
        assert!(matches!(
            U64Segment::from_slice(&dense_with_gaps),
            U64Segment::RangeWithBitmap { .. }
        ));
        for ids in [[65_535, 0, 2], [65_536, 0, 2], [u64::MAX, 0, 2]] {
            assert_eq!(
                U64Segment::from_slice(&ids),
                U64Segment::Array(EncodedU64Array::from(ids.to_vec()))
            );
        }
    }

    #[test]
    fn test_range_slice_matches_generic_path() {
        // The fast path must agree with decode-and-re-encode for every
        // in-bounds slice: same representation (a contiguous run re-encodes
        // to a Range) and same values.
        let segment = U64Segment::Range(5..15);
        for (offset, len) in [(0, 10), (3, 4), (9, 1), (10, 0)] {
            let fast = segment.slice(offset, len);
            let slow = {
                let values: Vec<u64> = segment.iter().skip(offset).take(len).collect();
                U64Segment::from_slice(&values)
            };
            assert_eq!(fast, slow, "slice({offset}, {len}) diverged");
            assert_eq!(
                fast.iter().collect::<Vec<_>>(),
                (5 + offset as u64..5 + offset as u64 + len as u64).collect::<Vec<_>>()
            );
        }

        // Out-of-bounds falls back to the truncating generic path.
        assert_eq!(segment.slice(8, 5), U64Segment::Range(13..15));

        // The fast path has to stay Range-only: a gapped segment's span is
        // wider than its length, so slicing it as if it were contiguous would
        // hand back the holes as row ids. Both gapped encodings are covered;
        // the variant assertions also say when the cost model has moved.
        let mut wide: Vec<u64> = (0..100).collect();
        wide.retain(|v| ![50u64, 51].contains(v));
        let with_holes = U64Segment::from_slice(&wide);
        assert!(
            matches!(with_holes, U64Segment::RangeWithHoles { .. }),
            "expected RangeWithHoles, got {with_holes:?}"
        );
        assert_eq!(
            with_holes.slice(48, 4).iter().collect::<Vec<_>>(),
            vec![48, 49, 52, 53]
        );

        let with_bitmap = U64Segment::from_slice(&[5, 6, 9, 10, 11, 12, 13, 14]);
        assert!(
            matches!(with_bitmap, U64Segment::RangeWithBitmap { .. }),
            "expected RangeWithBitmap, got {with_bitmap:?}"
        );
        assert_eq!(
            with_bitmap.slice(1, 3).iter().collect::<Vec<_>>(),
            vec![6, 9, 10]
        );
    }

    #[test]
    fn test_range_with_bitmap_data_remains_publicly_mutable() {
        let mut segment = U64Segment::RangeWithBitmap {
            range: 0..8,
            bitmap: Bitmap::new_empty(8),
        };
        let U64Segment::RangeWithBitmap { bitmap, .. } = &mut segment else {
            unreachable!();
        };

        bitmap.data[0] = 0b1010_0101;
        assert_eq!(bitmap.len, 8);
        assert_eq!(bitmap.count_ones(), 4);
    }

    #[test]
    fn test_extend_range_over_full_and_near_dense_bitmap_bytes() {
        let mut bitmap = Bitmap::new_full(24);
        bitmap.clear(10);
        bitmap.clear(17);
        bitmap.clear(22);
        let segment = U64Segment::RangeWithBitmap {
            range: 100..124,
            bitmap,
        };
        assert!(segment.use_dense_range_expansion(segment.len()));

        let mut sparse_bitmap = Bitmap::new_empty(24);
        for i in [0, 8, 16] {
            sparse_bitmap.set(i);
        }
        let sparse_segment = U64Segment::RangeWithBitmap {
            range: 0..24,
            bitmap: sparse_bitmap,
        };
        assert!(!sparse_segment.use_dense_range_expansion(sparse_segment.len()));
        let expected = segment.iter().collect::<Vec<_>>();

        let mut state = SegmentCursorState::default();
        let mut actual = Vec::new();
        for selection in [0..8, 8..15, 15..21] {
            state.extend_dense_range(&segment, selection, &mut actual);
        }
        assert_eq!(actual, expected);

        let mut state = SegmentCursorState::default();
        let mut partial = Vec::new();
        state.extend_dense_range(&segment, 9..20, &mut partial);
        assert_eq!(partial, expected[9..20]);
    }

    fn extend_dense_bitmap_range_oracle(
        state: &mut SegmentCursorState,
        range_start: u64,
        bitmap_bytes: &[u8],
        selection: Range<usize>,
        values: &mut Vec<u64>,
    ) {
        while let Some(&byte) = bitmap_bytes.get(state.byte_idx) {
            let ones = byte.count_ones() as usize;
            let ones_after_byte = state.ones_before + ones;
            if selection.start >= ones_after_byte {
                state.ones_before = ones_after_byte;
                state.byte_idx += 1;
                continue;
            }

            let includes_entire_byte =
                selection.start <= state.ones_before && selection.end >= ones_after_byte;
            if includes_entire_byte && ones >= 6 {
                let byte_start = range_start + (state.byte_idx * 8) as u64;
                if byte == u8::MAX {
                    values.extend(byte_start..byte_start + 8);
                } else {
                    let mut remaining_bits = byte;
                    let mut bit_offset = 0_u64;
                    while remaining_bits != 0 {
                        let zeros = remaining_bits.trailing_zeros();
                        remaining_bits >>= zeros;
                        bit_offset += u64::from(zeros);
                        let run = remaining_bits.trailing_ones();
                        values.extend(
                            (byte_start + bit_offset)..(byte_start + bit_offset + u64::from(run)),
                        );
                        remaining_bits >>= run;
                        bit_offset += u64::from(run);
                    }
                }
                state.ones_before = ones_after_byte;
                state.byte_idx += 1;
                if state.ones_before >= selection.end {
                    return;
                }
                continue;
            }

            let mut remaining_bits = byte;
            let mut rank = state.ones_before;
            while remaining_bits != 0 {
                if rank >= selection.end {
                    return;
                }
                let bit = remaining_bits.trailing_zeros() as usize;
                if rank >= selection.start {
                    values.push(range_start + (state.byte_idx * 8 + bit) as u64);
                }
                remaining_bits &= remaining_bits - 1;
                rank += 1;
            }

            state.ones_before = ones_after_byte;
            state.byte_idx += 1;
            if state.ones_before >= selection.end {
                return;
            }
        }
    }

    #[test]
    fn test_range_with_holes_contains_boundary_and_scale() {
        let range_start = 100_u64;
        for hole_count in [0_usize, 1, 2, 16, 1024] {
            let span = (hole_count as u64).max(1) * 64;
            let range = range_start..(range_start + span);
            let holes_vec: Vec<u64> = (0..hole_count)
                .map(|i| range.start + 1 + (i as u64) * 32)
                .collect();
            let segment = U64Segment::RangeWithHoles {
                range: range.clone(),
                holes: EncodedU64Array::from(holes_vec.clone()),
            };

            let mut probes = vec![
                0,
                range.start.saturating_sub(1),
                range.start,
                range.end - 1,
                range.end,
                u64::MAX,
            ];
            if let Some(&first) = holes_vec.first() {
                probes.extend([first.saturating_sub(1), first, first + 1]);
            }
            if let Some(&mid) = holes_vec.get(holes_vec.len() / 2) {
                probes.extend([mid.saturating_sub(1), mid, mid + 1]);
            }
            if let Some(&last) = holes_vec.last() {
                probes.extend([last.saturating_sub(1), last, last + 1]);
            }

            for val in probes {
                let expected = range.contains(&val) && !holes_vec.contains(&val);
                assert_eq!(
                    segment.contains(val),
                    expected,
                    "hole_count={hole_count}, val={val}"
                );
            }
        }
    }

    #[test]
    fn test_extend_dense_bitmap_range_matches_oracle() {
        let lengths = [0_usize, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 128];
        for len in lengths {
            let patterns: Vec<(&str, Vec<u8>)> = vec![
                ("all_zero", vec![0x00; len]),
                ("all_ones", vec![0xFF; len]),
                (
                    "alternating",
                    (0..len)
                        .map(|i| if i % 2 == 0 { 0xAA } else { 0x55 })
                        .collect(),
                ),
                (
                    "sparse_words",
                    (0..len)
                        .map(|i| {
                            if i % 16 == 7 || i % 16 == 8 {
                                0b1001_0010
                            } else {
                                0
                            }
                        })
                        .collect(),
                ),
            ];

            for (name, bytes) in patterns {
                let total_ones: usize = bytes.iter().map(|b| b.count_ones() as usize).sum();
                let mut starts = vec![
                    0,
                    1,
                    3,
                    7,
                    8,
                    9,
                    63,
                    64,
                    65,
                    total_ones / 2,
                    total_ones.saturating_sub(1),
                    total_ones,
                    total_ones + 5,
                ];
                starts.sort_unstable();
                starts.dedup();

                for &start in &starts {
                    for end in [start, start + 1, start + 13, total_ones, total_ones + 7] {
                        if end < start {
                            continue;
                        }
                        let mut actual_state = SegmentCursorState::default();
                        let mut oracle_state = SegmentCursorState::default();
                        let mut actual_vals = Vec::new();
                        let mut oracle_vals = Vec::new();
                        actual_state.extend_dense_bitmap_range(
                            10_000,
                            &bytes,
                            start..end,
                            &mut actual_vals,
                        );
                        extend_dense_bitmap_range_oracle(
                            &mut oracle_state,
                            10_000,
                            &bytes,
                            start..end,
                            &mut oracle_vals,
                        );
                        assert_eq!(
                            actual_vals, oracle_vals,
                            "values mismatch: len={len}, pattern={name}, sel={start}..{end}"
                        );
                        assert_eq!(
                            (actual_state.byte_idx, actual_state.ones_before),
                            (oracle_state.byte_idx, oracle_state.ones_before),
                            "state mismatch: len={len}, pattern={name}, sel={start}..{end}"
                        );
                    }
                }

                // Multi-call cursor progression crossing byte and 8-byte boundaries.
                let mut actual_state = SegmentCursorState::default();
                let mut oracle_state = SegmentCursorState::default();
                let mut actual_vals = Vec::new();
                let mut oracle_vals = Vec::new();
                let mut pos = 0_usize;
                for step in [0_usize, 3, 5, 8, 17, 64, 100] {
                    let end = (pos + step).min(total_ones + 2);
                    actual_state.extend_dense_bitmap_range(
                        20_000,
                        &bytes,
                        pos..end,
                        &mut actual_vals,
                    );
                    extend_dense_bitmap_range_oracle(
                        &mut oracle_state,
                        20_000,
                        &bytes,
                        pos..end,
                        &mut oracle_vals,
                    );
                    assert_eq!(
                        actual_vals, oracle_vals,
                        "multi-call values mismatch: len={len}, pattern={name}, sel={pos}..{end}"
                    );
                    assert_eq!(
                        (actual_state.byte_idx, actual_state.ones_before),
                        (oracle_state.byte_idx, oracle_state.ones_before),
                        "multi-call state mismatch: len={len}, pattern={name}, sel={pos}..{end}"
                    );
                    pos = end;
                }
            }
        }
    }

    #[test]
    fn test_segments() {
        fn check_segment(values: &[u64], expected: &U64Segment) {
            let segment = U64Segment::from_slice(values);
            assert_eq!(segment, *expected);
            assert_eq!(values.len(), segment.len());

            let roundtripped = segment.iter().collect::<Vec<_>>();
            assert_eq!(roundtripped, values);

            let expected_min = values.iter().copied().min();
            let expected_max = values.iter().copied().max();
            match segment.range() {
                Some(range) => {
                    assert_eq!(range.start(), &expected_min.unwrap());
                    assert_eq!(range.end(), &expected_max.unwrap());
                }
                None => {
                    assert_eq!(expected_min, None);
                    assert_eq!(expected_max, None);
                }
            }

            for (i, value) in values.iter().enumerate() {
                assert_eq!(segment.get(i), Some(*value), "i = {}", i);
                assert_eq!(segment.position(*value), Some(i), "i = {}", i);
            }

            check_segment_iter(&segment);
        }

        fn check_segment_iter(segment: &U64Segment) {
            // Should be able to iterate forwards and backwards, and get the same thing.
            let forwards = segment.iter().collect::<Vec<_>>();
            let mut backwards = segment.iter().rev().collect::<Vec<_>>();
            backwards.reverse();
            assert_eq!(forwards, backwards);

            // Should be able to pull from both sides in lockstep.
            let mut expected = Vec::with_capacity(segment.len());
            let mut actual = Vec::with_capacity(segment.len());
            let mut iter = segment.iter();
            // Alternating forwards and backwards
            for i in 0..segment.len() {
                if i % 2 == 0 {
                    actual.push(iter.next().unwrap());
                    expected.push(segment.get(i / 2).unwrap());
                } else {
                    let i = segment.len() - 1 - i / 2;
                    actual.push(iter.next_back().unwrap());
                    expected.push(segment.get(i).unwrap());
                };
            }
            assert_eq!(expected, actual);
        }

        // Empty
        check_segment(&[], &U64Segment::Range(0..0));

        // Single value
        check_segment(&[42], &U64Segment::Range(42..43));

        // Contiguous range
        check_segment(
            &(100..200).collect::<Vec<_>>(),
            &U64Segment::Range(100..200),
        );

        // Range with a hole
        let values = (0..1000).filter(|&x| x != 100).collect::<Vec<_>>();
        check_segment(
            &values,
            &U64Segment::RangeWithHoles {
                range: 0..1000,
                holes: vec![100].into(),
            },
        );

        // Range with every other value missing
        let values = (0..1000).filter(|&x| x % 2 == 0).collect::<Vec<_>>();
        check_segment(
            &values,
            &U64Segment::RangeWithBitmap {
                range: 0..999,
                bitmap: Bitmap::from((0..999).map(|x| x % 2 == 0).collect::<Vec<_>>().as_slice()),
            },
        );

        // Sparse but sorted sequence
        check_segment(
            &[1, 7000, 24000],
            &U64Segment::SortedArray(vec![1, 7000, 24000].into()),
        );

        // Sparse unsorted sequence
        check_segment(
            &[7000, 1, 24000],
            &U64Segment::Array(vec![7000, 1, 24000].into()),
        );
    }

    /// Decoding accepts an empty encoding of every variant, so `range()` must report the
    /// absence of extrema for all of them rather than unwrapping a value or computing
    /// `end - 1` on a zero-length range.
    #[test]
    fn test_empty_segments_have_no_range() {
        let empty: Vec<u64> = Vec::new();
        let segments = [
            U64Segment::Range(5..5),
            U64Segment::RangeWithHoles {
                range: 0..0,
                holes: empty.clone().into(),
            },
            U64Segment::RangeWithBitmap {
                range: 0..0,
                bitmap: Bitmap::new_empty(0),
            },
            U64Segment::SortedArray(empty.clone().into()),
            U64Segment::Array(empty.into()),
        ];
        for segment in segments {
            assert_eq!(segment.range(), None, "{segment:?} should have no range");
        }
    }

    #[test]
    fn test_segment_overflow_boundary() {
        // Sparse range spanning i64::MAX — the original overflow reproducer.
        // n_holes ≈ 2^63, which overflows `4 * n_holes as usize` without u128 arithmetic.
        let values: Vec<u64> = vec![0, 1, 2, 100, i64::MAX as u64];
        let segment = U64Segment::from_slice(&values);
        assert!(
            matches!(segment, U64Segment::SortedArray(_)),
            "sparse range spanning i64::MAX should be SortedArray, got {:?}",
            std::mem::discriminant(&segment)
        );
        assert_eq!(segment.len(), 5);
        assert_eq!(segment.iter().collect::<Vec<_>>(), values);

        // Two values at u64 extremes — triggers n_holes() total_slots overflow
        // (u64::MAX - 0 + 1 wraps to 0 without u128).
        let values: Vec<u64> = vec![0, u64::MAX];
        let segment = U64Segment::from_slice(&values);
        assert!(
            matches!(segment, U64Segment::SortedArray(_)),
            "full u64 span should be SortedArray, got {:?}",
            std::mem::discriminant(&segment)
        );
        assert_eq!(segment.len(), 2);
        assert_eq!(segment.iter().collect::<Vec<_>>(), values);

        // Small dense set near u64::MAX — cost estimation correctly prefers a
        // range-backed encoding, but Range<u64> cannot represent u64::MAX + 1
        // as the exclusive end. Must fall back to SortedArray.
        let values: Vec<u64> = vec![u64::MAX - 3, u64::MAX - 1, u64::MAX];
        let segment = U64Segment::from_slice(&values);
        assert!(
            matches!(segment, U64Segment::SortedArray(_)),
            "dense set near u64::MAX should be SortedArray (exclusive end unrepresentable), got {:?}",
            std::mem::discriminant(&segment)
        );
        assert_eq!(segment.len(), 3);
        assert_eq!(segment.iter().collect::<Vec<_>>(), values);

        // Single value at u64::MAX — contiguous range with n_holes == 0, but
        // exclusive end u64::MAX + 1 overflows.
        let values: Vec<u64> = vec![u64::MAX];
        let segment = U64Segment::from_slice(&values);
        assert!(
            matches!(segment, U64Segment::SortedArray(_)),
            "single u64::MAX should be SortedArray, got {:?}",
            std::mem::discriminant(&segment)
        );
        assert_eq!(segment.len(), 1);
        assert_eq!(segment.iter().collect::<Vec<_>>(), values);

        // Contiguous range ending just below u64::MAX — exclusive end is
        // representable, so Range encoding should still be used.
        let values: Vec<u64> = vec![u64::MAX - 3, u64::MAX - 2, u64::MAX - 1];
        let segment = U64Segment::from_slice(&values);
        assert_eq!(segment, U64Segment::Range((u64::MAX - 3)..u64::MAX));
        assert_eq!(segment.len(), 3);
        assert_eq!(segment.iter().collect::<Vec<_>>(), values);

        // Regression: normal dense range with few holes still picks RangeWithHoles.
        // Needs total_slots > 32 * n_holes for RangeWithHoles to beat RangeWithBitmap.
        let values: Vec<u64> = (100..1100).filter(|&x| x != 500).collect();
        let segment = U64Segment::from_slice(&values);
        assert_eq!(
            segment,
            U64Segment::RangeWithHoles {
                range: 100..1100,
                holes: vec![500].into(),
            }
        );
        assert_eq!(segment.len(), 999);
        assert_eq!(segment.iter().collect::<Vec<_>>(), values);

        // Regression: small dense range with hole picks RangeWithBitmap.
        let values: Vec<u64> = vec![100, 101, 102, 103, 105];
        let segment = U64Segment::from_slice(&values);
        assert!(
            matches!(segment, U64Segment::RangeWithBitmap { .. }),
            "small dense range with hole should be RangeWithBitmap, got {:?}",
            std::mem::discriminant(&segment)
        );
        assert_eq!(segment.len(), 5);
        assert_eq!(segment.iter().collect::<Vec<_>>(), values);
    }

    #[test]
    fn test_range_with_holes_len_counts_holes_without_iterating() {
        // Many holes: `len` must equal the range span minus the hole count and
        // agree with the iterator, for every hole encoding width.
        let holes: Vec<u64> = (0..50_000_u64).map(|i| 3 * i + 1).collect();
        let segment = U64Segment::RangeWithHoles {
            range: 0..150_000,
            holes: holes.clone().into(),
        };
        assert_eq!(segment.len(), 150_000 - holes.len());
        assert_eq!(segment.len(), segment.iter().count());

        let wide_holes: Vec<u64> = vec![1 << 40, (1 << 40) + 7];
        let wide = U64Segment::RangeWithHoles {
            range: (1 << 40)..((1 << 40) + 10),
            holes: wide_holes.into(),
        };
        assert_eq!(wide.len(), 8);
        assert_eq!(wide.len(), wide.iter().count());
    }

    #[test]
    fn test_u128_byte_cost_to_usize() {
        assert_eq!(super::u128_byte_cost_to_usize(0), 0);
        assert_eq!(super::u128_byte_cost_to_usize(42), 42);
        assert_eq!(
            super::u128_byte_cost_to_usize(usize::MAX as u128),
            usize::MAX
        );
        assert_eq!(super::u128_byte_cost_to_usize(u128::MAX), usize::MAX);
    }

    #[test]
    fn test_sorted_sequence_sizes_sparse_span_saturates_range_with_holes_cost() {
        let stats = super::SegmentStats {
            min: 0,
            max: i64::MAX as u64,
            count: 5,
            sorted: true,
        };
        let sizes = U64Segment::sorted_sequence_sizes(&stats);
        assert_eq!(sizes[0], usize::MAX);
        assert!(sizes[2] < sizes[0]);
    }

    #[test]
    fn test_sorted_sequence_sizes_sorted_array_cost_saturates() {
        // Nearly full [0, u64::MAX] with one hole: count = u64::MAX, n_holes = 1.
        // SortedArray cost 24 + 2 * u64::MAX does not fit in usize on 64-bit.
        let stats = super::SegmentStats {
            min: 0,
            max: u64::MAX,
            count: u64::MAX,
            sorted: true,
        };
        let sizes = U64Segment::sorted_sequence_sizes(&stats);
        assert_eq!(sizes[2], usize::MAX);
    }

    #[test]
    fn test_sorted_sequence_sizes_full_span_bitmap_cost() {
        // Synthetic stats: full [0, u64::MAX] slot space; exercises `range_with_bitmap`
        // cost path (always fits in `usize` on 64-bit targets).
        let stats = super::SegmentStats {
            min: 0,
            max: u64::MAX,
            count: 1,
            sorted: true,
        };
        let sizes = U64Segment::sorted_sequence_sizes(&stats);
        assert!(sizes[1] < sizes[0]);
        assert!(sizes[1] < usize::MAX);
    }

    #[test]
    fn test_with_new_high() {
        // Test Range: contiguous sequence
        let segment = U64Segment::Range(10..20);

        // Test adding value that extends the range
        let result = segment.clone().with_new_high(20).unwrap();
        assert_eq!(result, U64Segment::Range(10..21));

        // Test adding value that creates holes
        let result = segment.with_new_high(25).unwrap();
        assert_eq!(
            result,
            U64Segment::RangeWithHoles {
                range: 10..26,
                holes: EncodedU64Array::U64(vec![20, 21, 22, 23, 24]),
            }
        );

        // Test RangeWithHoles: sequence with existing holes
        let segment = U64Segment::RangeWithHoles {
            range: 10..20,
            holes: EncodedU64Array::U64(vec![15, 17]),
        };

        // Test adding value that extends the range without new holes
        let result = segment.clone().with_new_high(20).unwrap();
        assert_eq!(
            result,
            U64Segment::RangeWithHoles {
                range: 10..21,
                holes: EncodedU64Array::U64(vec![15, 17]),
            }
        );

        // Test adding value that creates additional holes
        let result = segment.with_new_high(25).unwrap();
        assert_eq!(
            result,
            U64Segment::RangeWithHoles {
                range: 10..26,
                holes: EncodedU64Array::U64(vec![15, 17, 20, 21, 22, 23, 24]),
            }
        );

        // Test RangeWithBitmap: sequence with bitmap representation
        let mut bitmap = Bitmap::new_full(10);
        bitmap.clear(3); // Clear position 3 (value 13)
        bitmap.clear(7); // Clear position 7 (value 17)
        let segment = U64Segment::RangeWithBitmap {
            range: 10..20,
            bitmap,
        };

        // Test adding value that extends the range without new holes
        let result = segment.clone().with_new_high(20).unwrap();
        let expected_bitmap = {
            let mut b = Bitmap::new_full(11);
            b.clear(3); // Clear position 3 (value 13)
            b.clear(7); // Clear position 7 (value 17)
            b
        };
        assert_eq!(
            result,
            U64Segment::RangeWithBitmap {
                range: 10..21,
                bitmap: expected_bitmap,
            }
        );

        // Test adding value that creates additional holes
        let result = segment.with_new_high(25).unwrap();
        let expected_bitmap = {
            let mut b = Bitmap::new_full(16);
            b.clear(3); // Clear position 3 (value 13)
            b.clear(7); // Clear position 7 (value 17)
            // Clear positions 10-14 (values 20-24)
            for i in 10..15 {
                b.clear(i);
            }
            b
        };
        assert_eq!(
            result,
            U64Segment::RangeWithBitmap {
                range: 10..26,
                bitmap: expected_bitmap,
            }
        );

        // Test SortedArray: sparse sorted sequence
        let segment = U64Segment::SortedArray(EncodedU64Array::U64(vec![1, 5, 10]));

        let result = segment.with_new_high(15).unwrap();
        assert_eq!(
            result,
            U64Segment::SortedArray(EncodedU64Array::U64(vec![1, 5, 10, 15]))
        );

        // Test Array: unsorted sequence
        let segment = U64Segment::Array(EncodedU64Array::U64(vec![10, 5, 1]));

        let result = segment.with_new_high(15).unwrap();
        assert_eq!(
            result,
            U64Segment::Array(EncodedU64Array::U64(vec![10, 5, 1, 15]))
        );

        // Test edge cases
        // Empty segment
        let segment = U64Segment::Range(0..0);
        let result = segment.with_new_high(5).unwrap();
        assert_eq!(result, U64Segment::Range(5..6));

        // Single value segment
        let segment = U64Segment::Range(42..43);
        let result = segment.with_new_high(50).unwrap();
        assert_eq!(
            result,
            U64Segment::RangeWithHoles {
                range: 42..51,
                holes: EncodedU64Array::U64(vec![43, 44, 45, 46, 47, 48, 49]),
            }
        );
    }

    #[test]
    fn test_with_new_high_assertion() {
        let segment = U64Segment::Range(10..20);
        // This should return an error because 15 is not higher than the current maximum 19
        let result = segment.with_new_high(15);
        assert!(result.is_err());
        let error = result.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("New value 15 must be higher than current maximum 19")
        );
    }

    #[test]
    fn test_with_new_high_assertion_equal() {
        let segment = U64Segment::Range(1..6);
        // This should return an error because 5 is not higher than the current maximum 5
        let result = segment.with_new_high(5);
        assert!(result.is_err());
        let error = result.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("New value 5 must be higher than current maximum 5")
        );
    }

    #[test]
    fn test_contains() {
        // Test Range: contiguous sequence
        let segment = U64Segment::Range(10..20);
        assert!(segment.contains(10), "Should contain 10");
        assert!(segment.contains(15), "Should contain 15");
        assert!(segment.contains(19), "Should contain 19");
        assert!(!segment.contains(9), "Should not contain 9");
        assert!(!segment.contains(20), "Should not contain 20");
        assert!(!segment.contains(25), "Should not contain 25");

        // Test RangeWithHoles: sequence with holes
        let segment = U64Segment::RangeWithHoles {
            range: 10..20,
            holes: EncodedU64Array::U64(vec![15, 17]),
        };
        assert!(segment.contains(10), "Should contain 10");
        assert!(segment.contains(14), "Should contain 14");
        assert!(!segment.contains(15), "Should not contain 15 (hole)");
        assert!(segment.contains(16), "Should contain 16");
        assert!(!segment.contains(17), "Should not contain 17 (hole)");
        assert!(segment.contains(18), "Should contain 18");
        assert!(
            !segment.contains(20),
            "Should not contain 20 (out of range)"
        );

        // Test RangeWithBitmap: sequence with bitmap
        let mut bitmap = Bitmap::new_full(10);
        bitmap.clear(3); // Clear position 3 (value 13)
        bitmap.clear(7); // Clear position 7 (value 17)
        let segment = U64Segment::RangeWithBitmap {
            range: 10..20,
            bitmap,
        };
        assert!(segment.contains(10), "Should contain 10");
        assert!(segment.contains(12), "Should contain 12");
        assert!(
            !segment.contains(13),
            "Should not contain 13 (cleared in bitmap)"
        );
        assert!(segment.contains(16), "Should contain 16");
        assert!(
            !segment.contains(17),
            "Should not contain 17 (cleared in bitmap)"
        );
        assert!(segment.contains(19), "Should contain 19");
        assert!(
            !segment.contains(20),
            "Should not contain 20 (out of range)"
        );

        // Test SortedArray: sparse sorted sequence
        let segment = U64Segment::SortedArray(EncodedU64Array::U64(vec![1, 5, 10]));
        assert!(segment.contains(1), "Should contain 1");
        assert!(segment.contains(5), "Should contain 5");
        assert!(segment.contains(10), "Should contain 10");
        assert!(!segment.contains(0), "Should not contain 0");
        assert!(!segment.contains(3), "Should not contain 3");
        assert!(!segment.contains(15), "Should not contain 15");

        // Test Array: unsorted sequence
        let segment = U64Segment::Array(EncodedU64Array::U64(vec![10, 5, 1]));
        assert!(segment.contains(1), "Should contain 1");
        assert!(segment.contains(5), "Should contain 5");
        assert!(segment.contains(10), "Should contain 10");
        assert!(!segment.contains(0), "Should not contain 0");
        assert!(!segment.contains(3), "Should not contain 3");
        assert!(!segment.contains(15), "Should not contain 15");

        // Test empty segment
        let segment = U64Segment::Range(0..0);
        assert!(
            !segment.contains(0),
            "Empty segment should not contain anything"
        );
        assert!(
            !segment.contains(5),
            "Empty segment should not contain anything"
        );
    }

    /// Row ids 1000..2000 minus three clusters of holes: dense enough that
    /// `from_slice` picks a bitmap, clustered enough that runs are smaller.
    fn clustered_values() -> Vec<u64> {
        (1000..2000u64)
            .filter(|v| !(1100..1300).contains(v) && !(1500..1650).contains(v) && *v != 1999)
            .collect()
    }

    #[test]
    fn test_ranges_segment_matches_bitmap_semantics() {
        let values = clustered_values();
        let bitmap = U64Segment::from_slice(&values);
        assert!(matches!(bitmap, U64Segment::RangeWithBitmap { .. }));
        let runs = U64Segment::from_sorted_ranges(&bitmap.runs().collect::<Vec<_>>())
            .expect("three runs fit the compact form");
        let U64Segment::Ranges { runs: holes, .. } = &runs else {
            panic!("expected a run-length segment");
        };
        assert_eq!(holes.num_runs(), 2);

        assert_eq!(runs.len(), bitmap.len());
        assert_eq!(runs.range(), bitmap.range());
        assert_eq!(runs.iter().collect::<Vec<_>>(), values);
        assert_eq!(
            runs.iter().rev().collect::<Vec<_>>(),
            values.iter().rev().copied().collect::<Vec<_>>()
        );
        for (position, &value) in values.iter().enumerate() {
            assert_eq!(runs.position(value), Some(position), "value {value}");
            assert_eq!(runs.get(position), Some(value), "position {position}");
            assert!(runs.contains(value));
        }
        for missing in [999, 1100, 1250, 1299, 1500, 1649, 1999, 2000, 5000] {
            assert_eq!(runs.position(missing), None, "missing {missing}");
            assert!(!runs.contains(missing));
        }
        assert_eq!(runs.get(values.len()), None);
        assert_eq!(
            runs.slice(95, 20).iter().collect::<Vec<_>>(),
            values[95..115].to_vec()
        );

        let deleted = [1000, 1050, 1400];
        assert_eq!(
            runs.delete(&deleted).iter().collect::<Vec<_>>(),
            bitmap.delete(&deleted).iter().collect::<Vec<_>>()
        );
        let (mut masked_runs, mut masked_bitmap) = (runs.clone(), bitmap);
        masked_runs.mask(&[0, 1, 7]);
        masked_bitmap.mask(&[0, 1, 7]);
        assert_eq!(
            masked_runs.iter().collect::<Vec<_>>(),
            masked_bitmap.iter().collect::<Vec<_>>()
        );

        // The cursor path streaming readers use.
        let mut cursor = SegmentCursorState::default();
        let mut got = Vec::new();
        cursor.extend_range(&runs, 90..110, &mut got);
        assert_eq!(got, values[90..110].to_vec());
        got.clear();
        cursor.extend_range(&runs, 300..values.len() + 10, &mut got);
        assert_eq!(got, values[300..].to_vec());
        assert_eq!(runs.cursor().get(400), Some(values[400]));

        let higher = runs.clone().with_new_high(2500).unwrap();
        assert_eq!(higher.iter().last(), Some(2500));
        assert_eq!(higher.len(), values.len() + 1);
    }

    #[test]
    fn mask_unsorted_determines_width_from_surviving_values() {
        for outlier in [70_000, u64::from(u32::MAX) + 11] {
            let mut segment = U64Segment::from_slice(&[10, outlier, 12, 11]);
            segment.mask(&[2]);
            assert_eq!(segment.iter().collect::<Vec<_>>(), [10, outlier, 11]);
        }

        let mut segment = U64Segment::from_slice(&[20, 2, 12, 21]);
        segment.mask(&[2]);
        assert_eq!(segment.iter().collect::<Vec<_>>(), [20, 2, 21]);
    }

    #[test]
    fn test_range_mask_fast_path_variants_and_boundaries() {
        // Leading + trailing trim leaves a pure Range.
        let mut seg = U64Segment::Range(100..200);
        seg.mask(&[0, 1, 2, 98, 99]);
        assert_eq!(seg, U64Segment::Range(103..198));

        // Sparse interior holes choose RangeWithHoles.
        let mut seg = U64Segment::Range(1000..2000);
        seg.mask(&[0, 10, 500, 999]);
        assert!(matches!(seg, U64Segment::RangeWithHoles { .. }));
        assert_eq!(
            seg.iter().collect::<Vec<_>>(),
            (1001..1999)
                .filter(|&v| v != 1010 && v != 1500)
                .collect::<Vec<_>>()
        );

        // Dense scattered deletions (10%) choose RangeWithBitmap.
        let mut seg = U64Segment::Range(0..10_000);
        let dels: Vec<u32> = (0..10_000u32).filter(|i| i % 100 < 10).collect();
        seg.mask(&dels);
        assert!(matches!(seg, U64Segment::RangeWithBitmap { .. }));
        assert_eq!(seg.len(), 9_000);
        assert_eq!(
            seg.iter().collect::<Vec<_>>(),
            (0..10_000u64).filter(|i| i % 100 >= 10).collect::<Vec<_>>()
        );

        // Extremely sparse survivors (1% remaining) choose SortedArray.
        let mut seg = U64Segment::Range(0..10_000);
        let dels: Vec<u32> = (0..10_000u32).filter(|i| i % 100 != 50).collect();
        seg.mask(&dels);
        assert!(matches!(seg, U64Segment::SortedArray(_)));
        assert_eq!(
            seg.iter().collect::<Vec<_>>(),
            (0..10_000u64).filter(|i| i % 100 == 50).collect::<Vec<_>>()
        );
    }
}
