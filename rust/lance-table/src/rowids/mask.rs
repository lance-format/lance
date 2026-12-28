// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;

use lance_select::{RowAddrMask, RowAddrSelection, RowSetOps};

use super::bitmap::{self, Bitmap};
use super::encoded_array::EncodedU64Array;
use super::runs::HoleRuns;
use super::segment::U64Segment;

/// Present ranges of `HoleRuns` up to this length probe the fragment bitmap
/// directly via `contains()` instead of setting up a `RoaringBitmap::range`
/// iterator. Queries always stay strictly within `runs.present_ranges()`.
const TINY_PRESENT_RANGE_LEN: u64 = 8;

/// Minimum zero-bit run length in a `RangeWithBitmap` bitmap before invoking
/// `MaskRangeRuns::advance_to` to skip over missing regions.
const BITMAP_ZERO_SKIP_MIN_BITS: usize = 64;

/// Merges contiguous offset ranges within a single segment in registers before
/// pushing to `ranges`, preserving per-segment boundaries.
struct RangeAccumulator<'a> {
    ranges: &'a mut Vec<Range<u64>>,
    cur: Option<Range<u64>>,
}

impl<'a> RangeAccumulator<'a> {
    #[inline]
    fn new(ranges: &'a mut Vec<Range<u64>>) -> Self {
        Self { ranges, cur: None }
    }

    #[inline]
    fn push(&mut self, start: u64, end: u64) {
        debug_assert!(start < end);
        match self.cur.as_mut() {
            Some(c) if c.end == start => c.end = end,
            Some(c) => self.ranges.push(std::mem::replace(c, start..end)),
            None => self.cur = Some(start..end),
        }
    }

    #[inline]
    fn finish(self) {
        if let Some(c) = self.cur {
            self.ranges.push(c);
        }
    }
}

/// First index in `slice[start..]` where `pred` is `false`, using exponential
/// (galloping) search from `start`.
///
/// Costs O(1) when the target is at `start` or `start + 1`, and O(log d) when
/// jumping distance `d`.
#[inline]
fn gallop_partition_point<T>(slice: &[T], start: usize, mut pred: impl FnMut(&T) -> bool) -> usize {
    let len = slice.len();
    if start >= len || !pred(&slice[start]) {
        return start;
    }
    let mut lo = start;
    let mut step = 1usize;
    while step < len - lo && pred(&slice[lo + step]) {
        lo += step;
        step <<= 1;
    }
    let search_lo = lo + 1;
    let search_hi = lo.saturating_add(step).min(len);
    search_lo + slice[search_lo..search_hi].partition_point(pred)
}

pub(super) fn is_strictly_sorted_in_range<T: Copy + Ord + Into<u64>>(
    base: u64,
    values: &[T],
    range: &Range<u64>,
) -> bool {
    let (Some(&first), Some(&last)) = (values.first(), values.last()) else {
        return true;
    };
    let (Some(first_id), Some(last_id)) = (
        base.checked_add(first.into()),
        base.checked_add(last.into()),
    ) else {
        return false;
    };
    first_id >= range.start && last_id < range.end && values.windows(2).all(|w| w[0] < w[1])
}

fn range_offsets(
    range: &Range<u64>,
    mask: &RowAddrMask,
    offset: u64,
    ranges: &mut Vec<Range<u64>>,
) {
    if range.is_empty() {
        return;
    }
    let range_start = range.start;
    // `iter_selected_runs_in_range` yields strictly non-adjacent maximal runs
    // (already coalesced across fragment boundaries), so mapped offsets are
    // strictly non-adjacent and can be pushed directly.
    mask.iter_selected_runs_in_range(range.clone())
        .for_each(|run| {
            let start = offset + (*run.start() - range_start);
            let end = offset + (*run.end() - range_start) + 1;
            ranges.push(start..end);
        });
}

fn range_with_sorted_holes_offsets<T: Copy + Into<u64>>(
    range: &Range<u64>,
    base: u64,
    holes: &[T],
    mask: &RowAddrMask,
    offset: u64,
    ranges: &mut Vec<Range<u64>>,
) {
    if holes.is_empty() {
        range_offsets(range, mask, offset, ranges);
        return;
    }
    let range_start = range.start;
    let mut acc = RangeAccumulator::new(ranges);
    let mut hole_idx = 0usize;
    let mut next_hole = base + holes[0].into();
    mask.iter_selected_runs_in_range(range.clone())
        .for_each(|run| {
            let (run_start, run_end) = (*run.start(), *run.end());
            if run_end < next_hole {
                let holes_so_far = hole_idx as u64;
                let start = offset + ((run_start - range_start) - holes_so_far);
                let end = offset + ((run_end - range_start + 1) - holes_so_far);
                acc.push(start, end);
            } else {
                hole_idx =
                    gallop_partition_point(holes, hole_idx, |&h| base + h.into() < run_start);
                let holes_before_start = hole_idx as u64;
                hole_idx = gallop_partition_point(holes, hole_idx, |&h| base + h.into() <= run_end);
                let holes_through_end = hole_idx as u64;
                next_hole = holes
                    .get(hole_idx)
                    .map(|&h| base + h.into())
                    .unwrap_or(u64::MAX);
                let start = offset + ((run_start - range_start) - holes_before_start);
                let end = offset + ((run_end - range_start + 1) - holes_through_end);
                if start < end {
                    acc.push(start, end);
                }
            }
        });
    acc.finish();
}

fn range_with_holes_offsets(
    range: &Range<u64>,
    holes: &EncodedU64Array,
    mask: &RowAddrMask,
    offset: u64,
    ranges: &mut Vec<Range<u64>>,
) -> u64 {
    if range.is_empty() {
        return 0;
    }
    let span = range.end - range.start;
    match holes {
        EncodedU64Array::U16 { base, offsets }
            if is_strictly_sorted_in_range(*base, offsets, range) =>
        {
            range_with_sorted_holes_offsets(range, *base, offsets, mask, offset, ranges);
            span - offsets.len() as u64
        }
        EncodedU64Array::U32 { base, offsets }
            if is_strictly_sorted_in_range(*base, offsets, range) =>
        {
            range_with_sorted_holes_offsets(range, *base, offsets, mask, offset, ranges);
            span - offsets.len() as u64
        }
        EncodedU64Array::U64(values) if is_strictly_sorted_in_range(0, values, range) => {
            range_with_sorted_holes_offsets(range, 0, values, mask, offset, ranges);
            span - values.len() as u64
        }
        _ => {
            // Defensive fallback for unsorted, duplicate, or out-of-range holes.
            let mut valid_holes: Vec<u64> = holes.iter().filter(|id| range.contains(id)).collect();
            valid_holes.sort_unstable();
            valid_holes.dedup();
            range_with_sorted_holes_offsets(range, 0, &valid_holes, mask, offset, ranges);
            span - valid_holes.len() as u64
        }
    }
}

fn range_with_bitmap_offsets(
    range: &Range<u64>,
    bitmap: &Bitmap,
    mask: &RowAddrMask,
    offset: u64,
    ranges: &mut Vec<Range<u64>>,
    need_live_len: bool,
) -> u64 {
    let bm_len = bitmap
        .len()
        .min((range.end.saturating_sub(range.start)) as usize);
    if bm_len == 0 {
        return 0;
    }
    let range_start = range.start;
    let bytes = bitmap.bytes();
    let mut pos = 0usize;
    let mut live_before = 0u64;
    let mut acc = RangeAccumulator::new(ranges);
    let mut mask_runs =
        mask.iter_selected_runs_in_range(range_start..(range_start + bm_len as u64));

    while let Some(run) = mask_runs.next() {
        let rel_start = (*run.start() - range_start) as usize;
        let rel_end_excl = (*run.end() - range_start + 1) as usize;
        let live_in_run = bitmap::count_ones_range(bytes, rel_start, rel_end_excl) as u64;

        if live_in_run > 0 {
            if rel_start > pos {
                live_before += bitmap::count_ones_range(bytes, pos, rel_start) as u64;
            }
            let start = offset + live_before;
            acc.push(start, start + live_in_run);
            live_before += live_in_run;
            pos = rel_end_excl;
        }

        // If `rel_end_excl` lands inside a zero byte, skip wide zero-bit runs
        // in `bitmap` so dense masks inside missing regions do not rescan them.
        if rel_end_excl < bm_len && bytes[rel_end_excl >> 3] == 0 {
            let next_live = bitmap::next_set_bit(bytes, bm_len, rel_end_excl);
            if next_live >= bm_len {
                if need_live_len && rel_start > pos {
                    live_before += bitmap::count_ones_range(bytes, pos, rel_start) as u64;
                }
                pos = bm_len;
                break;
            }
            if next_live - rel_end_excl >= BITMAP_ZERO_SKIP_MIN_BITS {
                if rel_start > pos {
                    live_before += bitmap::count_ones_range(bytes, pos, rel_start) as u64;
                }
                pos = next_live;
                mask_runs.advance_to(range_start + next_live as u64);
            }
        }
    }
    acc.finish();
    if need_live_len {
        if pos < bm_len {
            live_before += bitmap::count_ones_range(bytes, pos, bm_len) as u64;
        }
        live_before
    } else {
        0
    }
}

fn hole_runs_offsets(
    range: &Range<u64>,
    runs: &HoleRuns,
    mask: &RowAddrMask,
    offset: u64,
    ranges: &mut Vec<Range<u64>>,
) -> u64 {
    let live_len = runs.present_len() as u64;
    if range.is_empty() || live_len == 0 {
        return 0;
    }
    if mask.is_select_all() {
        ranges.push(offset..offset + live_len);
        return live_len;
    }

    let range_start = range.start;
    let (Some(first_present), Some(last_present)) = (
        runs.present_ranges().next(),
        runs.present_ranges().next_back(),
    ) else {
        return 0;
    };
    let first_frag = ((range_start + first_present.start as u64) >> 32) as u32;
    let last_frag = ((range_start + last_present.end as u64 - 1) >> 32) as u32;
    let (tree, is_allow) = match mask {
        RowAddrMask::AllowList(tree) => (tree, true),
        RowAddrMask::BlockList(tree) => (tree, false),
    };

    // Resolve single-fragment segments in O(1) when the fragment is absent or Full.
    let mut cached_frag = Some(first_frag);
    let mut cached_sel = tree.get(&first_frag);
    if first_frag == last_frag {
        match cached_sel {
            None if is_allow => return live_len,
            None => {
                ranges.push(offset..offset + live_len);
                return live_len;
            }
            Some(RowAddrSelection::Full) if is_allow => {
                ranges.push(offset..offset + live_len);
                return live_len;
            }
            Some(RowAddrSelection::Full) => return live_len,
            Some(RowAddrSelection::Partial(_)) => {}
        }
    }

    let mut live_off = offset;
    let mut acc = RangeAccumulator::new(ranges);
    for present in runs.present_ranges() {
        let p_lo = range_start + present.start as u64;
        let p_len = (present.end - present.start) as u64;
        let p_hi = p_lo + p_len;
        let lo_frag = (p_lo >> 32) as u32;
        let hi_frag = ((p_hi - 1) >> 32) as u32;

        if lo_frag == hi_frag {
            if cached_frag != Some(lo_frag) {
                cached_frag = Some(lo_frag);
                cached_sel = tree.get(&lo_frag);
            }
            match cached_sel {
                None => {
                    if !is_allow {
                        acc.push(live_off, live_off + p_len);
                    }
                }
                Some(RowAddrSelection::Full) => {
                    if is_allow {
                        acc.push(live_off, live_off + p_len);
                    }
                }
                Some(RowAddrSelection::Partial(bitmap)) if p_len <= TINY_PRESENT_RANGE_LEN => {
                    for i in 0..p_len {
                        if bitmap.contains((p_lo + i) as u32) == is_allow {
                            acc.push(live_off + i, live_off + i + 1);
                        }
                    }
                }
                Some(RowAddrSelection::Partial(_)) => {
                    mask.iter_selected_runs_in_range(p_lo..p_hi)
                        .for_each(|run| {
                            let start = live_off + (*run.start() - p_lo);
                            let end = live_off + (*run.end() - p_lo) + 1;
                            acc.push(start, end);
                        });
                }
            }
        } else {
            mask.iter_selected_runs_in_range(p_lo..p_hi)
                .for_each(|run| {
                    let start = live_off + (*run.start() - p_lo);
                    let end = live_off + (*run.end() - p_lo) + 1;
                    acc.push(start, end);
                });
        }
        live_off += p_len;
    }
    acc.finish();
    live_len
}

fn slice_offsets<T: Copy + Into<u64>>(
    base: u64,
    values: &[T],
    mask: &RowAddrMask,
    offset: u64,
    ranges: &mut Vec<Range<u64>>,
) {
    if values.is_empty() {
        return;
    }
    if mask.is_select_all() {
        ranges.push(offset..offset + values.len() as u64);
        return;
    }
    let (tree, is_allow) = match mask {
        RowAddrMask::AllowList(tree) => (tree, true),
        RowAddrMask::BlockList(tree) => (tree, false),
    };
    let mut acc = RangeAccumulator::new(ranges);
    let mut cached_frag: Option<u32> = None;
    let mut cached_sel: Option<&RowAddrSelection> = None;
    for (off, &v) in values.iter().enumerate() {
        let id = base + v.into();
        let frag = (id >> 32) as u32;
        if cached_frag != Some(frag) {
            cached_frag = Some(frag);
            cached_sel = tree.get(&frag);
        }
        let selected = match cached_sel {
            None => !is_allow,
            Some(RowAddrSelection::Full) => is_allow,
            Some(RowAddrSelection::Partial(bitmap)) => bitmap.contains(id as u32) == is_allow,
        };
        if selected {
            let pos = offset + off as u64;
            acc.push(pos, pos + 1);
        }
    }
    acc.finish();
}

pub(super) fn mask_to_offset_ranges(
    segments: &[U64Segment],
    mask: &RowAddrMask,
) -> Vec<Range<u64>> {
    if matches!(mask, RowAddrMask::AllowList(tree) if tree.is_empty()) {
        return Vec::new();
    }
    let mut offset = 0u64;
    let mut ranges = Vec::new();
    let num_segments = segments.len();

    for (seg_idx, segment) in segments.iter().enumerate() {
        let has_more_segments = seg_idx + 1 < num_segments;
        match segment {
            U64Segment::Range(range) => {
                range_offsets(range, mask, offset, &mut ranges);
                offset += range.end.saturating_sub(range.start);
            }
            U64Segment::RangeWithHoles { range, holes } => {
                offset += range_with_holes_offsets(range, holes, mask, offset, &mut ranges);
            }
            U64Segment::RangeWithBitmap { range, bitmap } => {
                offset += range_with_bitmap_offsets(
                    range,
                    bitmap,
                    mask,
                    offset,
                    &mut ranges,
                    has_more_segments,
                );
            }
            U64Segment::Ranges { range, runs } => {
                offset += hole_runs_offsets(range, runs, mask, offset, &mut ranges);
            }
            U64Segment::SortedArray(array) | U64Segment::Array(array) => {
                match array {
                    EncodedU64Array::U16 { base, offsets } => {
                        slice_offsets(*base, offsets, mask, offset, &mut ranges)
                    }
                    EncodedU64Array::U32 { base, offsets } => {
                        slice_offsets(*base, offsets, mask, offset, &mut ranges)
                    }
                    EncodedU64Array::U64(values) => {
                        slice_offsets(0, values, mask, offset, &mut ranges)
                    }
                }
                offset += array.len() as u64;
            }
        }
    }

    ranges
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use lance_select::{RowAddrMask, RowAddrTreeMap};

    use super::*;
    use crate::rowids::{RowIdSequence, read_row_ids, write_row_ids};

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
            self.next() % bound
        }
    }

    /// Reference oracle handling all 6 variants including defensive cases
    /// (empty ranges, unsorted/duplicate/out-of-range holes, duplicate sorted
    /// arrays, high fragment ids near `u64::MAX`).
    fn reference_oracle(segments: &[U64Segment], mask: &RowAddrMask) -> Vec<Range<u64>> {
        let mut out: Vec<Range<u64>> = Vec::new();
        let mut offset = 0u64;
        for segment in segments {
            let live: Vec<u64> = match segment {
                U64Segment::Range(r) => r.clone().collect(),
                U64Segment::RangeWithHoles { range, holes } => {
                    let hole_set: BTreeSet<u64> = holes.iter().collect();
                    range.clone().filter(|id| !hole_set.contains(id)).collect()
                }
                U64Segment::RangeWithBitmap { range, bitmap } => range
                    .clone()
                    .enumerate()
                    .filter_map(|(i, id)| bitmap.get(i).then_some(id))
                    .collect(),
                U64Segment::Ranges { range, runs } => runs
                    .present_ranges()
                    .flat_map(|r| (range.start + r.start as u64)..(range.start + r.end as u64))
                    .collect(),
                U64Segment::SortedArray(arr) | U64Segment::Array(arr) => arr.iter().collect(),
            };
            let segment_first = out.len();
            for (i, id) in live.iter().enumerate() {
                if mask.selected(*id) {
                    let pos = offset + i as u64;
                    if out.len() > segment_first
                        && let Some(last) = out.last_mut()
                        && last.end == pos
                    {
                        last.end = pos + 1;
                    } else {
                        out.push(pos..(pos + 1));
                    }
                }
            }
            offset += live.len() as u64;
        }
        out
    }

    fn assert_ranges_well_formed(ranges: &[Range<u64>]) {
        for (i, r) in ranges.iter().enumerate() {
            assert!(r.start < r.end, "empty or inverted range: {r:?}");
            if i > 0 {
                assert!(
                    ranges[i - 1].end <= r.start,
                    "ranges not sorted/disjoint: {:?} then {r:?}",
                    ranges[i - 1]
                );
            }
        }
    }

    fn assert_matches_oracle(segments: &[U64Segment], mask: &RowAddrMask, ctx: &str) {
        let actual = mask_to_offset_ranges(segments, mask);
        assert_ranges_well_formed(&actual);
        let expected = reference_oracle(segments, mask);
        assert_eq!(actual, expected, "{ctx}");
    }

    #[test]
    fn test_empty_and_degenerate_segments() {
        let segments = vec![
            U64Segment::Range(0..0),
            U64Segment::Range(100..100),
            U64Segment::Range(u64::MAX..u64::MAX),
            U64Segment::RangeWithHoles {
                range: 50..50,
                holes: vec![50].into(),
            },
            U64Segment::RangeWithHoles {
                range: 10..13,
                holes: vec![10, 11, 12].into(),
            },
            U64Segment::RangeWithBitmap {
                range: 20..20,
                bitmap: Bitmap::new_empty(0),
            },
            U64Segment::RangeWithBitmap {
                range: 30..40,
                bitmap: Bitmap::new_empty(10),
            },
            U64Segment::RangeWithBitmap {
                range: 40..48,
                bitmap: Bitmap::new_full(8),
            },
            U64Segment::Ranges {
                range: 60..70,
                runs: HoleRuns::try_new(10, vec![0], vec![10]).unwrap(),
            },
            U64Segment::SortedArray(vec![].into()),
            U64Segment::Array(vec![].into()),
        ];

        let mut full_frag = RowAddrTreeMap::new();
        full_frag.insert_fragment(0);
        for mask in [
            RowAddrMask::all_rows(),
            RowAddrMask::allow_nothing(),
            RowAddrMask::from_allowed(full_frag.clone()),
            RowAddrMask::from_block(full_frag),
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[41, 42, 47])),
            RowAddrMask::from_block(RowAddrTreeMap::from_iter(&[42, 43])),
        ] {
            assert_matches_oracle(&segments, &mask, "empty/degenerate");
        }
    }

    #[test]
    fn test_holes_unsorted_duplicate_and_out_of_range() {
        let segments = vec![
            U64Segment::RangeWithHoles {
                range: 100..120,
                holes: EncodedU64Array::U64(vec![115, 50, 105, 105, 200, 100, 119, 105]),
            },
            U64Segment::RangeWithHoles {
                range: 300..315,
                holes: EncodedU64Array::U16 {
                    base: 295,
                    offsets: vec![0, 5, 10, 10, 25],
                },
            },
            U64Segment::Range(200..210),
        ];

        for mask in [
            RowAddrMask::all_rows(),
            RowAddrMask::allow_nothing(),
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[
                100, 101, 104, 105, 106, 114, 115, 116, 118, 119, 200, 205, 300, 304, 305, 306, 314,
            ])),
            RowAddrMask::from_block(RowAddrTreeMap::from_iter(&[102, 105, 110, 203, 305, 310])),
        ] {
            assert_matches_oracle(&segments, &mask, "malformed holes");
        }
    }

    #[test]
    fn test_multi_segment_bitmap_tail_offset_and_u16_cross_boundary_sorted() {
        let boundary = 1_u64 << 32;
        let mut bm1 = Bitmap::new_empty(70);
        for i in [0, 3, 7, 8, 63, 64, 69] {
            bm1.set(i);
        }
        let segments = vec![
            U64Segment::RangeWithBitmap {
                range: 10..80,
                bitmap: bm1,
            },
            U64Segment::SortedArray(EncodedU64Array::U16 {
                base: boundary - 4,
                offsets: vec![0, 1, 3, 4, 5, 6],
            }),
            U64Segment::Range(500..510),
        ];

        // Mask hits only early bit in first bitmap segment (leaving tail
        // unvisited) plus later segments, verifying `need_live_len` offset math.
        let mut wide = RowAddrTreeMap::new();
        wide.insert(10);
        wide.insert_range((boundary - 2)..=(boundary + 1));
        wide.insert_range(502..506);
        wide.insert_range(10_000..20_000);
        let mut full_frag = RowAddrTreeMap::new();
        full_frag.insert_fragment(1);

        for mask in [
            RowAddrMask::allow_nothing(),
            RowAddrMask::all_rows(),
            RowAddrMask::from_allowed(wide.clone()),
            RowAddrMask::from_block(wide.clone()),
            RowAddrMask::from_allowed(full_frag.clone()),
            RowAddrMask::from_block(full_frag.clone()),
            RowAddrMask::from_allowed(full_frag).also_block(wide),
        ] {
            assert_matches_oracle(&segments, &mask, "multi-segment bitmap tail + cross U16");
        }
    }

    #[test]
    fn test_cross_fragment_boundary_and_high_u64_max() {
        let boundary = 1_u64 << 32; // u32::MAX + 1
        let near_max = u64::MAX - 12;

        let segments = vec![
            U64Segment::Range((boundary - 5)..(boundary + 5)),
            U64Segment::RangeWithHoles {
                range: (boundary - 4)..(boundary + 4),
                holes: vec![boundary - 1, boundary + 2].into(),
            },
            U64Segment::RangeWithBitmap {
                range: (boundary - 4)..(boundary + 4),
                bitmap: [true, false, true, true, true, true, false, true]
                    .as_slice()
                    .into(),
            },
            U64Segment::Ranges {
                range: (boundary - 4)..(boundary + 4),
                runs: HoleRuns::try_new(8, vec![2, 6], vec![3, 7]).unwrap(),
            },
            U64Segment::SortedArray(
                vec![
                    boundary - 2,
                    boundary - 1,
                    boundary,
                    boundary + 1,
                    u64::MAX - 1,
                    u64::MAX,
                ]
                .into(),
            ),
            U64Segment::Range(near_max..u64::MAX),
            U64Segment::RangeWithHoles {
                range: near_max..u64::MAX,
                holes: vec![near_max + 2, u64::MAX - 1].into(),
            },
            U64Segment::RangeWithBitmap {
                range: near_max..u64::MAX,
                bitmap: Bitmap::new_full(12),
            },
        ];

        let mut full_two = RowAddrTreeMap::new();
        full_two.insert_fragment(0);
        full_two.insert_fragment(1);
        full_two.insert_fragment(u32::MAX);

        let cross_partial = RowAddrTreeMap::from_iter(&[
            boundary - 3,
            boundary - 2,
            boundary - 1,
            boundary,
            boundary + 1,
            near_max,
            near_max + 1,
            u64::MAX - 1,
            u64::MAX,
        ]);

        let masks = [
            RowAddrMask::all_rows(),
            RowAddrMask::allow_nothing(),
            RowAddrMask::from_allowed(full_two.clone()),
            RowAddrMask::from_block(full_two.clone()),
            RowAddrMask::from_allowed(cross_partial.clone()),
            RowAddrMask::from_block(cross_partial.clone()),
            RowAddrMask::from_allowed(full_two.clone()).also_block(cross_partial.clone()),
            RowAddrMask::from_block(cross_partial).also_allow(full_two),
        ];

        for (i, mask) in masks.iter().enumerate() {
            assert_matches_oracle(&segments, mask, &format!("boundary mask {i}"));
        }

        // Verify adjacent runs across u32::MAX -> u32::MAX + 1 merge into one single range.
        let single_cross = RowIdSequence(vec![U64Segment::Range((boundary - 3)..(boundary + 3))]);
        let mut full01 = RowAddrTreeMap::new();
        full01.insert_fragment(0);
        full01.insert_fragment(1);
        assert_eq!(
            single_cross.mask_to_offset_ranges(&RowAddrMask::from_allowed(full01)),
            vec![0..6]
        );
    }

    #[test]
    fn test_range_with_holes_total_len_u64_max_no_intermediate_overflow() {
        let segments = vec![
            U64Segment::Range(2..u64::MAX),
            U64Segment::RangeWithHoles {
                range: 0..3,
                holes: EncodedU64Array::from(vec![2u64]),
            },
        ];
        // Exercises the slow branch (run crosses hole `2`) with offset = u64::MAX - 2.
        assert_eq!(
            mask_to_offset_ranges(&segments, &RowAddrMask::all_rows()),
            vec![0..(u64::MAX - 2), (u64::MAX - 2)..u64::MAX]
        );
        // Also exercises the fast branch (`run_end < next_hole`) with offset = u64::MAX - 2.
        let block_hole = RowAddrMask::from_block(RowAddrTreeMap::from_iter(&[2u64]));
        assert_eq!(
            mask_to_offset_ranges(&segments, &block_hole),
            vec![1..(u64::MAX - 2), (u64::MAX - 2)..u64::MAX]
        );
    }

    #[test]
    fn test_sorted_array_duplicates_and_sparse_vs_dense_masks() {
        let arr = U64Segment::SortedArray(
            vec![
                0,
                0,
                5,
                5,
                5,
                100,
                100,
                u32::MAX as u64,
                (1u64 << 32),
                u64::MAX,
                u64::MAX,
            ]
            .into(),
        );
        let segments = vec![arr];

        // Dense alternating mask (many runs between sparse array entries) tests advance_to.
        let dense_irrelevant: Vec<u64> = (1..200).step_by(2).collect();
        let mut with_hits = dense_irrelevant.clone();
        with_hits.extend([0, 100, u32::MAX as u64, 1u64 << 32, u64::MAX]);

        for mask in [
            RowAddrMask::all_rows(),
            RowAddrMask::allow_nothing(),
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(dense_irrelevant.as_slice())),
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(with_hits.as_slice())),
            RowAddrMask::from_block(RowAddrTreeMap::from_iter(dense_irrelevant.as_slice())),
            RowAddrMask::from_block(RowAddrTreeMap::from_iter(&[5, u64::MAX])),
        ] {
            assert_matches_oracle(&segments, &mask, "sorted array edge cases");
        }
    }

    #[test]
    fn test_randomized_all_variants_and_mask_shapes_oracle() {
        let mut rng = TestRng(0xDEAD_BEEF_9988_7766);
        let boundary = 1_u64 << 32;

        for case in 0..80u64 {
            let mut cursor = match case % 4 {
                0 => rng.below(200),
                1 => boundary - 80 + rng.below(40),
                2 => (2_u64 << 32) - 50,
                _ => u64::MAX - 500,
            };
            let mut segments = Vec::new();
            let mut all_live = Vec::new();
            let num_segs = 1 + rng.below(5);

            for _ in 0..num_segs {
                let max_avail = u64::MAX - cursor;
                if max_avail < 16 {
                    break;
                }
                let span = (1 + rng.below(max_avail.min(80))).max(1);
                match rng.below(6) {
                    0 => {
                        segments.push(U64Segment::Range(cursor..cursor + span));
                        all_live.extend(cursor..cursor + span);
                    }
                    1 => {
                        let hole_count = rng.below(span.min(12) + 1);
                        let mut holes: Vec<u64> =
                            (0..hole_count).map(|_| cursor + rng.below(span)).collect();
                        if rng.below(3) != 0 {
                            holes.sort_unstable();
                            holes.dedup();
                        }
                        let hole_set: BTreeSet<u64> = holes.iter().copied().collect();
                        all_live
                            .extend((cursor..cursor + span).filter(|id| !hole_set.contains(id)));
                        segments.push(U64Segment::RangeWithHoles {
                            range: cursor..cursor + span,
                            holes: holes.into(),
                        });
                    }
                    2 => {
                        let present: Vec<bool> =
                            (0..span as usize).map(|_| rng.below(100) < 60).collect();
                        for (i, &p) in present.iter().enumerate() {
                            if p {
                                all_live.push(cursor + i as u64);
                            }
                        }
                        segments.push(U64Segment::RangeWithBitmap {
                            range: cursor..cursor + span,
                            bitmap: present.as_slice().into(),
                        });
                    }
                    3 => {
                        let present: Vec<bool> =
                            (0..span as usize).map(|_| rng.below(100) < 65).collect();
                        let bm = Bitmap::from(present.as_slice());
                        let runs = HoleRuns::from_bitmap(&bm);
                        for (i, &p) in present.iter().enumerate() {
                            if p {
                                all_live.push(cursor + i as u64);
                            }
                        }
                        segments.push(U64Segment::Ranges {
                            range: cursor..cursor + span,
                            runs,
                        });
                    }
                    4 => {
                        let count = rng.below(span.min(20) + 1);
                        let mut ids: Vec<u64> =
                            (0..count).map(|_| cursor + rng.below(span)).collect();
                        ids.sort_unstable();
                        if rng.below(2) == 0 {
                            ids.dedup();
                        }
                        all_live.extend(ids.iter().copied());
                        segments.push(U64Segment::SortedArray(ids.into()));
                    }
                    _ => {
                        let count = rng.below(span.min(20) + 1);
                        let ids: Vec<u64> = (0..count).map(|_| cursor + rng.below(span)).collect();
                        all_live.extend(ids.iter().copied());
                        segments.push(U64Segment::Array(ids.into()));
                    }
                }
                cursor = cursor.saturating_add(span + rng.below(10));
            }

            let lo_frag = all_live
                .iter()
                .map(|&id| (id >> 32) as u32)
                .min()
                .unwrap_or(0);
            let hi_frag = all_live
                .iter()
                .map(|&id| (id >> 32) as u32)
                .max()
                .unwrap_or(0);

            let make_map = |rng: &mut TestRng, include_full: bool| {
                let mut map = RowAddrTreeMap::new();
                if include_full {
                    for f in lo_frag..=hi_frag {
                        if rng.below(3) == 0 {
                            map.insert_fragment(f);
                        }
                    }
                }
                if !all_live.is_empty() {
                    let picks = rng.below(all_live.len().min(30) as u64 + 1);
                    for _ in 0..picks {
                        let id = all_live[rng.below(all_live.len() as u64) as usize];
                        let len = rng.below(4);
                        map.insert_range(id..=id.saturating_add(len));
                    }
                }
                map
            };

            let m1 = make_map(&mut rng, true);
            let m2 = make_map(&mut rng, false);
            let masks = [
                RowAddrMask::all_rows(),
                RowAddrMask::allow_nothing(),
                RowAddrMask::from_allowed(m1.clone()),
                RowAddrMask::from_block(m1.clone()),
                RowAddrMask::from_allowed(m2.clone()),
                RowAddrMask::from_block(m2.clone()),
                RowAddrMask::from_allowed(m1.clone()).also_block(m2.clone()),
                RowAddrMask::from_block(m1).also_allow(m2),
            ];

            for (mi, mask) in masks.iter().enumerate() {
                assert_matches_oracle(&segments, mask, &format!("case={case} mask={mi}"));
            }
        }
    }

    #[test]
    fn test_ranges_xuanwo_overlapping_gap_round_trip() {
        // Exact repro from PR #12847 review: 8192 pairs of 2-element ranges
        // folded by `write_row_ids` -> `read_row_ids` into 8192 `Ranges`
        // segments all spanning the same wide gap `16384..49152`.
        let mut raw = RowIdSequence(Vec::with_capacity(8192 * 2));
        for i in 0..8192u64 {
            raw.0.push(U64Segment::Range((2 * i)..(2 * i + 2)));
            raw.0
                .push(U64Segment::Range((49152 + 2 * i)..(49154 + 2 * i)));
        }
        let decoded = read_row_ids(&write_row_ids(&raw)).unwrap();
        assert_eq!(decoded.0.len(), 8192);
        assert!(
            decoded
                .0
                .iter()
                .all(|seg| matches!(seg, U64Segment::Ranges { .. }))
        );

        let alt_gap = RowAddrTreeMap::from_iter((16384u64..49152).step_by(2));

        // 1. Alternating allow-list entirely inside the shared gap: empty output.
        let allow_gap = RowAddrMask::from_allowed(alt_gap.clone());
        assert_eq!(decoded.mask_to_offset_ranges(&allow_gap), Vec::new());
        assert_matches_oracle(&decoded.0, &allow_gap, "xuanwo allow alt gap");

        // 2. Alternating block-list inside the shared gap: all 4 live rows per
        //    segment selected, coalesced within each segment, separated across
        //    distinct segments.
        let block_gap = RowAddrMask::from_block(alt_gap.clone());
        let expected_all: Vec<Range<u64>> = (0..8192u64).map(|i| (4 * i)..(4 * i + 4)).collect();
        assert_eq!(decoded.mask_to_offset_ranges(&block_gap), expected_all);
        assert_matches_oracle(&decoded.0, &block_gap, "xuanwo block alt gap");

        // 3. Alternating gap plus boundary hits before and after the gap.
        let mut allow_hits_map = alt_gap.clone();
        for i in [0u64, 1, 17, 4095, 8190, 8191] {
            allow_hits_map.insert(2 * i + 1);
            allow_hits_map.insert(49152 + 2 * i);
        }
        allow_hits_map.insert(0);
        allow_hits_map.insert(49152 + 2 * 8191 + 1);
        assert_matches_oracle(
            &decoded.0,
            &RowAddrMask::from_allowed(allow_hits_map),
            "xuanwo allow hits + gap",
        );

        // 4. Alternating gap plus blocked live boundary IDs.
        let mut block_hits_map = alt_gap;
        for i in [0u64, 100, 8191] {
            block_hits_map.insert(2 * i);
            block_hits_map.insert(49152 + 2 * i + 1);
        }
        assert_matches_oracle(
            &decoded.0,
            &RowAddrMask::from_block(block_hits_map),
            "xuanwo block hits + gap",
        );
    }

    #[test]
    fn test_ranges_wide_gaps_and_many_present_ranges() {
        // Leading/trailing holes with wide gap and longer present ranges (> TINY_PRESENT_RANGE_LEN).
        let small_num_runs_seg = U64Segment::Ranges {
            range: 100..50_200,
            runs: HoleRuns::try_new(
                50_100,
                vec![0, 50, 49_200, 50_050],
                vec![10, 49_160, 50_000, 50_100],
            )
            .unwrap(),
        };
        let alt_wide = RowAddrTreeMap::from_iter((1000u64..49_100).step_by(2));
        let mut alt_with_edges = alt_wide.clone();
        alt_with_edges.extend([110u64, 149, 49_260, 49_299, 50_100, 50_149]);
        for mask in [
            RowAddrMask::all_rows(),
            RowAddrMask::allow_nothing(),
            RowAddrMask::from_allowed(alt_wide.clone()),
            RowAddrMask::from_block(alt_wide),
            RowAddrMask::from_allowed(alt_with_edges.clone()),
            RowAddrMask::from_block(alt_with_edges),
        ] {
            assert_matches_oracle(
                std::slice::from_ref(&small_num_runs_seg),
                &mask,
                "ranges wide gap with leading/trailing holes",
            );
        }

        // 9-hole Ranges segment with a huge H = 2^31 gap (`live_len = 33`),
        // queried against a mask filling 32,767 containers inside the gap.
        let h = 1u64 << 31;
        let mut nine_hole_ranges = vec![0..1, h..(h + 2), (h + 3)..(h + 5)];
        for j in 0..7u64 {
            let s = h + 8 + j * 8;
            nine_hole_ranges.push(s..(s + 4));
        }
        let nine_hole_seg = U64Segment::from_sorted_ranges(&nine_hole_ranges).unwrap();
        assert_eq!(nine_hole_seg.len(), 33);
        let mut gap_32k_containers = RowAddrTreeMap::new();
        gap_32k_containers.insert_range(65_536..h);
        let mut gap_plus_hits = gap_32k_containers.clone();
        gap_plus_hits.extend([0u64, h + 1, h + 8 + 6 * 8 + 3]);
        for mask in [
            RowAddrMask::all_rows(),
            RowAddrMask::allow_nothing(),
            RowAddrMask::from_allowed(gap_32k_containers.clone()),
            RowAddrMask::from_block(gap_32k_containers),
            RowAddrMask::from_allowed(gap_plus_hits.clone()),
            RowAddrMask::from_block(gap_plus_hits),
        ] {
            assert_matches_oracle(
                std::slice::from_ref(&nine_hole_seg),
                &mask,
                "ranges 9-hole H=2^31 wide gap",
            );
        }

        // Multi-hole wide-gap segments plus leading/trailing holes.
        let mut multi_hole_segs = Vec::new();
        for i in 0..8u64 {
            let rs: Vec<Range<u64>> = (0..17u64)
                .map(|h| {
                    let s = h * 4096 + 2 * i;
                    s..(s + 2)
                })
                .collect();
            multi_hole_segs.push(U64Segment::from_sorted_ranges(&rs).unwrap());
        }
        let mut lead_starts = vec![0u32];
        let mut lead_ends = vec![100u32];
        for h in 0..12u32 {
            lead_starts.push(104 + h * 500);
            lead_ends.push(600 + h * 500);
        }
        lead_starts.push(104 + 12 * 500);
        lead_ends.push(6200);
        multi_hole_segs.push(U64Segment::Ranges {
            range: 100_000..106_200,
            runs: HoleRuns::try_new(6200, lead_starts, lead_ends).unwrap(),
        });

        let mut multi_alt = RowAddrTreeMap::new();
        for h in 0..16u64 {
            let base = h * 4096;
            for v in ((base + 64)..(base + 4096)).step_by(2) {
                multi_alt.insert(v);
            }
        }
        for v in (100_000u64..106_200).step_by(3) {
            multi_alt.insert(v);
        }
        let mut multi_alt_hits = multi_alt.clone();
        multi_alt_hits.extend([0u64, 1, 4096, 16 * 4096 + 1, 100_100, 100_103, 106_103]);
        for mask in [
            RowAddrMask::all_rows(),
            RowAddrMask::allow_nothing(),
            RowAddrMask::from_allowed(multi_alt.clone()),
            RowAddrMask::from_block(multi_alt),
            RowAddrMask::from_allowed(multi_alt_hits.clone()),
            RowAddrMask::from_block(multi_alt_hits),
        ] {
            assert_matches_oracle(&multi_hole_segs, &mask, "ranges multi-hole wide gap");
        }

        // Many present ranges (20_000 small present runs) x sparse/empty allow
        // list, all_rows, and sparse block list.
        let many_rs: Vec<Range<u64>> = (0..20_000u64).map(|k| (4 * k)..(4 * k + 2)).collect();
        let many_seg = vec![U64Segment::from_sorted_ranges(&many_rs).unwrap()];
        let masks = [
            RowAddrMask::allow_nothing(),
            RowAddrMask::all_rows(),
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[999_999u64])),
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[0u64])),
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[2u64])), // inside hole
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[40_001u64])),
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[79_997u64])),
            RowAddrMask::from_block(RowAddrTreeMap::from_iter(&[
                0u64, 2, 10_000, 10_001, 40_002, 79_997,
            ])),
            RowAddrMask::from_block(RowAddrTreeMap::from_iter(1_000u64..5_003)),
        ];
        for (i, mask) in masks.iter().enumerate() {
            assert_matches_oracle(&many_seg, mask, &format!("many_present_ranges mask={i}"));
        }
    }

    #[test]
    fn test_sorted_array_wide_fragment_gap_and_bitmap_zero_skip_oracle() {
        let boundary = 1_u64 << 32;

        // SortedArray of length 33 spanning 16,384 Full fragments in AllowList
        // (empty intersection) plus boundary-hit and BlockList variants.
        let mut wide_frag_vals: Vec<u64> = (0..32u64).collect();
        wide_frag_vals.push(16_385u64 << 32);
        let wide_frag_seg = U64Segment::SortedArray(wide_frag_vals.into());
        let mut full_gap = RowAddrTreeMap::new();
        for frag in 1..=16_384u32 {
            full_gap.insert_fragment(frag);
        }
        let mut full_gap_plus_hits = full_gap.clone();
        full_gap_plus_hits.extend([0u64, 15, 31, 16_385u64 << 32]);
        for mask in [
            RowAddrMask::all_rows(),
            RowAddrMask::allow_nothing(),
            RowAddrMask::from_allowed(full_gap.clone()),
            RowAddrMask::from_block(full_gap),
            RowAddrMask::from_allowed(full_gap_plus_hits.clone()),
            RowAddrMask::from_block(full_gap_plus_hits),
        ] {
            assert_matches_oracle(
                std::slice::from_ref(&wide_frag_seg),
                &mask,
                "sorted array 33 across 16k Full fragments",
            );
        }

        // Larger SortedArray with duplicates, cross-fragment boundary, and u64::MAX.
        let mut large_vals: Vec<u64> = (0..40u64).map(|k| k * 3).collect();
        large_vals.extend([120, 120, 50_000, 50_000, 50_001]);
        large_vals.extend((0..10u64).map(|k| boundary - 5 + k));
        large_vals.extend([u64::MAX - 2, u64::MAX, u64::MAX]);

        // RangeWithBitmap segments with wide zero-bit runs (>= 64 bits,
        // leading zeros, trailing zeros, non-8-aligned length): test both
        // multi-segment (`need_live_len = true`) and standalone last-segment
        // (`need_live_len = false`).
        let mut bm1 = Bitmap::new_empty(1_029);
        for i in [0usize, 1, 7, 250, 251, 900, 901] {
            bm1.set(i);
        }
        let mut bm2 = Bitmap::new_empty(300);
        for i in [150usize, 151, 299] {
            bm2.set(i);
        }
        let rwb1 = U64Segment::RangeWithBitmap {
            range: 10_000..11_029,
            bitmap: bm1,
        };
        let rwb2 = U64Segment::RangeWithBitmap {
            range: 20_000..20_300,
            bitmap: bm2,
        };
        let segments = vec![
            rwb1.clone(),
            rwb2.clone(),
            U64Segment::SortedArray(large_vals.into()),
        ];

        let mut alt = RowAddrTreeMap::new();
        for v in (10_000u64..11_029).step_by(2) {
            alt.insert(v);
        }
        for v in (20_000u64..20_300).step_by(3) {
            alt.insert(v);
        }
        for v in (0u64..250).step_by(2) {
            alt.insert(v);
        }
        alt.insert_range(10_010..10_200); // multi-bit run entirely in zeros
        alt.insert_range(10_240..10_260); // multi-bit run hitting 250..251 then zeros
        alt.insert_range(10_950..11_029); // trailing run entirely in zeros
        alt.insert(50_000);
        alt.insert(boundary);
        alt.insert(u64::MAX);

        for mask in [
            RowAddrMask::all_rows(),
            RowAddrMask::allow_nothing(),
            RowAddrMask::from_allowed(alt.clone()),
            RowAddrMask::from_block(alt),
        ] {
            assert_matches_oracle(&segments, &mask, "multi-segment bitmap zero skip + sorted");
            // Standalone last-segment RangeWithBitmap exercises `need_live_len = false`.
            assert_matches_oracle(
                std::slice::from_ref(&rwb1),
                &mask,
                "standalone last-segment bitmap zero skip (rwb1)",
            );
            assert_matches_oracle(
                std::slice::from_ref(&rwb2),
                &mask,
                "standalone last-segment bitmap zero skip (rwb2)",
            );
        }
    }
}
