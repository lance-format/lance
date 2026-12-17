// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;

use lance_select::{RowAddrMask, RowAddrSelection};

use super::bitmap::{self, Bitmap};
use super::encoded_array::EncodedU64Array;
use super::runs::HoleRuns;
use super::segment::U64Segment;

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

fn is_strictly_sorted_in_range<T: Copy + Ord + Into<u64>>(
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
    if range.is_empty() || bitmap.len() == 0 {
        return 0;
    }
    let range_start = range.start;
    let bytes = bitmap.bytes();
    let mut pos = 0usize;
    let mut live_before = 0u64;
    let mut acc = RangeAccumulator::new(ranges);
    mask.iter_selected_runs_in_range(range.clone())
        .for_each(|run| {
            let rel_start = (*run.start() - range_start) as usize;
            let rel_end_excl = (*run.end() - range_start + 1) as usize;
            if rel_start > pos {
                live_before += bitmap::count_ones_range(bytes, pos, rel_start) as u64;
            }
            let live_in_run = bitmap::count_ones_range(bytes, rel_start, rel_end_excl) as u64;
            if live_in_run > 0 {
                let start = offset + live_before;
                acc.push(start, start + live_in_run);
                live_before += live_in_run;
            }
            pos = rel_end_excl;
        });
    acc.finish();
    if need_live_len {
        if pos < bitmap.len() {
            live_before += bitmap::count_ones_range(bytes, pos, bitmap.len()) as u64;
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
    let range_start = range.start;
    let mut cursor = 0usize;
    let mut acc = RangeAccumulator::new(ranges);
    mask.iter_selected_runs_in_range(range.clone())
        .for_each(|run| {
            let rel_start = (*run.start() - range_start) as u32;
            let rel_end_excl = (*run.end() - range_start + 1) as u32;
            let start = offset + runs.present_before_with_cursor(rel_start, &mut cursor) as u64;
            let end = offset + runs.present_before_with_cursor(rel_end_excl, &mut cursor) as u64;
            if start < end {
                acc.push(start, end);
            }
        });
    acc.finish();
    live_len
}

fn sorted_slice_offsets<T: Copy + Into<u64>>(
    base: u64,
    values: &[T],
    mask: &RowAddrMask,
    offset: u64,
    ranges: &mut Vec<Range<u64>>,
) {
    if values.is_empty() {
        return;
    }
    let first = base + values[0].into();
    let last = base + values[values.len() - 1].into();
    let mut runs = mask.iter_selected_runs_in_range(first..=last);
    let mut idx = 0usize;
    let mut cur_run = runs.next();
    let mut acc = RangeAccumulator::new(ranges);

    while idx < values.len() {
        let Some(run) = cur_run.take() else {
            break;
        };
        let (run_start, run_end) = (*run.start(), *run.end());
        let val = base + values[idx].into();
        if run_end < val {
            runs.advance_to(val);
            cur_run = runs.next();
            continue;
        }
        if val < run_start {
            idx = gallop_partition_point(values, idx + 1, |&v| base + v.into() < run_start);
            if idx >= values.len() {
                break;
            }
            let next_val = base + values[idx].into();
            if next_val > run_end {
                runs.advance_to(next_val);
                cur_run = runs.next();
                continue;
            }
        }
        let match_start = idx;
        let match_end = if last <= run_end {
            values.len()
        } else {
            gallop_partition_point(values, idx + 1, |&v| base + v.into() <= run_end)
        };
        acc.push(offset + match_start as u64, offset + match_end as u64);
        idx = match_end;
        if idx < values.len() {
            cur_run = runs.next();
        }
    }
    acc.finish();
}

fn unsorted_slice_offsets<T: Copy + Into<u64>>(
    base: u64,
    values: &[T],
    mask: &RowAddrMask,
    offset: u64,
    ranges: &mut Vec<Range<u64>>,
) {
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
            U64Segment::SortedArray(array) => {
                match array {
                    EncodedU64Array::U16 { base, offsets } => {
                        sorted_slice_offsets(*base, offsets, mask, offset, &mut ranges)
                    }
                    EncodedU64Array::U32 { base, offsets } => {
                        sorted_slice_offsets(*base, offsets, mask, offset, &mut ranges)
                    }
                    EncodedU64Array::U64(values) => {
                        sorted_slice_offsets(0, values, mask, offset, &mut ranges)
                    }
                }
                offset += array.len() as u64;
            }
            U64Segment::Array(array) => {
                match array {
                    EncodedU64Array::U16 { base, offsets } => {
                        unsorted_slice_offsets(*base, offsets, mask, offset, &mut ranges)
                    }
                    EncodedU64Array::U32 { base, offsets } => {
                        unsorted_slice_offsets(*base, offsets, mask, offset, &mut ranges)
                    }
                    EncodedU64Array::U64(values) => {
                        unsorted_slice_offsets(0, values, mask, offset, &mut ranges)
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
    use crate::rowids::RowIdSequence;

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
}
