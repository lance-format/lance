// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Which fragments could hold a row ID.
//!
//! A snapshot can have many thousands of fragments, and a request usually needs a few of them.
//! [`RowIdRangeMap`] finds those few without visiting the rest. It also finds the fragments that
//! overlap so much that a request would still visit many of them: see [`RowIdRangeMap::crowded`].
//!
//! Nothing here reads storage or a cache.

use std::cmp::Reverse;
use std::ops::{Range, RangeInclusive};

use lance_core::deepsize::{Context, DeepSizeOf};

use super::RowIdSequence;
use super::index::{PROBE_GAP, max_end_tree, probe_spans};
use super::merged_group::GROUP_OVERLAP_THRESHOLD;
use super::prepared::SortedRowIds;
use super::segment::U64Segment;

/// Most ranges kept for one fragment, about 1.5 KB. Compaction leaves a handful, but widely
/// scattered IDs could need one per row. Past this only the widest gaps split a fragment, which
/// can cost extra lookups but never misses an ID.
const MAX_RANGES: usize = 64;

/// The parts of the row-ID space that one fragment covers.
///
/// Compaction gives a fragment IDs from far-apart places, so its smallest and largest ID would
/// say that it covers most of the table. These ranges leave out gaps wider than `PROBE_GAP`.
/// Smaller gaps stay in, so the ranges can only rule a fragment out.
#[doc(hidden)]
#[derive(Debug)]
pub struct FragmentRanges(Vec<IdRange>);

#[derive(Debug, Clone, Copy)]
struct IdRange {
    start: u64,
    /// Inclusive.
    end: u64,
    /// Looking an ID up here is arithmetic, so merging would save nothing. Joined ranges can mix
    /// kinds, so they count as arithmetic only if the whole fragment is.
    is_arithmetic: bool,
}

impl FragmentRanges {
    pub fn new(sequence: &RowIdSequence) -> Self {
        let is_range_only = sequence.is_range_only();
        let mut ranges: Vec<IdRange> = Vec::new();
        for segment in sequence.segments() {
            let Some(bounds) = segment.range() else {
                continue;
            };
            let is_arithmetic = matches!(segment, U64Segment::Range(_));
            let spans = match segment {
                U64Segment::Array(_) => unsorted_spans(segment, &bounds),
                _ => probe_spans(segment, &bounds),
            };
            ranges.extend(spans.into_iter().map(|(start, end)| IdRange {
                start,
                end,
                is_arithmetic,
            }));
        }
        ranges.sort_unstable_by_key(|range| range.start);
        // Nearby ranges of one fragment are one lookup, so they must not count twice.
        ranges.dedup_by(|next, previous| {
            let is_near = next.start.saturating_sub(previous.end) <= PROBE_GAP;
            if is_near {
                previous.is_arithmetic = is_range_only;
                previous.end = previous.end.max(next.end);
            }
            is_near
        });
        if ranges.len() > MAX_RANGES {
            ranges = split_at_widest_gaps(&ranges, is_range_only);
        }
        ranges.shrink_to_fit();
        Self(ranges)
    }

    /// The positions in `ids` that this fragment could hold, ascending and disjoint.
    pub fn candidates(&self, ids: SortedRowIds<'_>) -> Vec<Range<usize>> {
        self.0
            .iter()
            .map(|range| ids.within(range.start..=range.end))
            .filter(|positions| !positions.is_empty())
            .collect()
    }

    /// For a fragment whose IDs are all in contiguous ranges, given only its bounds.
    pub fn from_range_only_bounds(bounds: Option<RangeInclusive<u64>>) -> Self {
        Self(
            bounds
                .into_iter()
                .map(|bounds| IdRange {
                    start: *bounds.start(),
                    end: *bounds.end(),
                    is_arithmetic: true,
                })
                .collect(),
        )
    }
}

/// Join sorted, disjoint `ranges` into [`MAX_RANGES`], leaving out the widest gaps.
fn split_at_widest_gaps(ranges: &[IdRange], is_range_only: bool) -> Vec<IdRange> {
    let gap_before = |slot: usize| ranges[slot].start - ranges[slot - 1].end;
    let mut splits: Vec<usize> = (1..ranges.len()).collect();
    splits.select_nth_unstable_by_key(MAX_RANGES - 1, |&slot| (Reverse(gap_before(slot)), slot));
    splits.truncate(MAX_RANGES - 1);
    splits.extend([0, ranges.len()]);
    splits.sort_unstable();
    splits
        .windows(2)
        .map(|split| {
            let joined = &ranges[split[0]..split[1]];
            IdRange {
                start: joined[0].start,
                end: joined[joined.len() - 1].end,
                is_arithmetic: is_range_only || (joined.len() == 1 && joined[0].is_arithmetic),
            }
        })
        .collect()
}

/// Bounds of the IDs in each equal part of the segment's ID range. Updated and then compacted
/// rows are unsorted, and this avoids sorting them.
///
/// Parts are [`PROBE_GAP`] wide, or wider if that would take many more parts than there are IDs.
fn unsorted_spans(segment: &U64Segment, bounds: &RangeInclusive<u64>) -> Vec<(u64, u64)> {
    let (first, last) = (*bounds.start(), *bounds.end());
    let max_parts = segment.len().max(1024) as u64;
    let width = PROBE_GAP.max((last - first) / max_parts + 1);
    if last - first < width {
        return vec![(first, last)];
    }
    // An empty part has its start after its end.
    let mut parts = vec![(u64::MAX, 0); ((last - first) / width + 1) as usize];
    for id in segment.iter() {
        let (start, end) = &mut parts[((id - first) / width) as usize];
        *start = id.min(*start);
        *end = id.max(*end);
    }
    parts.retain(|(start, end)| start <= end);
    parts
}

impl DeepSizeOf for FragmentRanges {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        self.0.capacity() * std::mem::size_of::<IdRange>()
    }
}

/// Finds the fragments whose ranges contain a row ID.
#[doc(hidden)]
#[derive(Debug)]
pub struct RowIdRangeMap {
    /// Sorted by start.
    entries: Vec<Entry>,
    /// [`max_end_tree`] over `entries`.
    end_tree: Vec<u64>,
}

#[derive(Debug, Clone, Copy)]
struct Entry {
    fragment: u32,
    range: IdRange,
}

impl RowIdRangeMap {
    /// `fragments` pairs each fragment's position, as [`Self::find`] should report it, with its
    /// ranges.
    pub fn new<'a>(fragments: impl IntoIterator<Item = (u32, &'a FragmentRanges)>) -> Self {
        let mut entries: Vec<Entry> = fragments
            .into_iter()
            .flat_map(|(fragment, ranges)| {
                ranges.0.iter().map(move |&range| Entry { fragment, range })
            })
            .collect();
        // Every version of a table caches one of these.
        entries.shrink_to_fit();
        entries.sort_unstable_by_key(|entry| entry.range.start);
        Self {
            end_tree: max_end_tree(entries.iter().map(|entry| entry.range.end)),
            entries,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Fragments, in ascending order, that cover an ID which more than
    /// [`GROUP_OVERLAP_THRESHOLD`] fragments cover. One merged lookup over them is cheaper than
    /// probing each. Ranges that are looked up by arithmetic are neither counted nor returned.
    ///
    /// Fragments elsewhere in the table are left out, so one busy region does not make a caller
    /// merge everything.
    pub fn crowded(&self) -> Vec<u32> {
        self.covered_by_at_least(GROUP_OVERLAP_THRESHOLD + 1)
    }

    /// Fragments that cover an ID which at least `min_depth` fragments cover, ignoring arithmetic
    /// ranges.
    pub(super) fn covered_by_at_least(&self, min_depth: usize) -> Vec<u32> {
        let mergeable = || {
            self.entries
                .iter()
                .filter(|entry| !entry.range.is_arithmetic)
        };
        let mut ends: Vec<u64> = mergeable().map(|entry| entry.range.end).collect();
        ends.sort_unstable();

        // Maximal stretches of IDs where the depth is at least `min_depth`.
        let mut regions: Vec<(u64, u64)> = Vec::new();
        let mut closed = 0;
        for (opened, entry) in mergeable().enumerate() {
            while ends[closed] < entry.range.start {
                closed += 1;
            }
            // The depth stays at `min_depth` or more until all but `min_depth - 1` of the ranges
            // opened so far have ended. Each range that opens later moves that point further out.
            if opened + 1 - closed >= min_depth {
                let until = ends[opened + 1 - min_depth];
                match regions.last_mut() {
                    Some((_, end)) if *end >= entry.range.start => *end = (*end).max(until),
                    _ => regions.push((entry.range.start, until)),
                }
            }
        }

        let mut crowded: Vec<u32> = mergeable()
            .filter(|entry| {
                let first = regions.partition_point(|&(_, end)| end < entry.range.start);
                regions
                    .get(first)
                    .is_some_and(|&(start, _)| start <= entry.range.end)
            })
            .map(|entry| entry.fragment)
            .collect();
        crowded.sort_unstable();
        crowded.dedup();
        crowded
    }

    /// The fragments that could hold any of `ids`, in ascending order.
    pub fn find(&self, ids: SortedRowIds<'_>) -> Vec<u32> {
        let mut found = Vec::new();
        // Depth-first, skipping subtrees that miss all of `ids`. Each range is visited at most
        // once, however many of `ids` it covers.
        let mut stack = vec![(1, 0, self.end_tree.len() / 2, 0..ids.len())];
        while let Some((node, first, width, positions)) = stack.pop() {
            let Some(entry) = self.entries.get(first) else {
                continue;
            };
            // From the smallest start to the largest end in this subtree.
            let covered = ids
                .slice(positions.clone())
                .within(entry.range.start..=self.end_tree[node]);
            if covered.is_empty() {
                continue;
            }
            if width == 1 {
                found.push(entry.fragment);
                continue;
            }
            let covered = positions.start + covered.start..positions.start + covered.end;
            let half = width / 2;
            stack.push((2 * node, first, half, covered.clone()));
            stack.push((2 * node + 1, first + half, half, covered));
        }
        found.sort_unstable();
        found.dedup();
        found
    }
}

impl DeepSizeOf for RowIdRangeMap {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        self.entries.capacity() * std::mem::size_of::<Entry>()
            + self.end_tree.capacity() * std::mem::size_of::<u64>()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use super::super::prepared::RowIdBatch;
    use super::*;

    /// Far enough apart to be separate ranges.
    const FAR: u64 = 10 * PROBE_GAP;

    /// Every other ID, so that the fragment has gaps.
    fn sparse(start: u64, rows: u64) -> Vec<u64> {
        (0..rows).map(|row| start + 2 * row).collect()
    }

    fn ranges(row_ids: impl IntoIterator<Item = u64>) -> FragmentRanges {
        FragmentRanges::new(&RowIdSequence::try_from_iter(row_ids).unwrap())
    }

    fn map(fragments: &[FragmentRanges]) -> RowIdRangeMap {
        RowIdRangeMap::new((0..).zip(fragments))
    }

    #[test]
    fn compacted_fragments_are_not_crowded() {
        // Each fragment has one piece near the start of the table and one near the end, so all
        // of their bounds overlap although no two hold nearby IDs.
        let fragments: Vec<_> = (0..100)
            .map(|fragment| {
                let mut row_ids = sparse(fragment * FAR, 50);
                row_ids.extend(sparse((1_000 + fragment) * FAR, 50));
                ranges(row_ids)
            })
            .collect();
        let map = map(&fragments);
        assert_eq!(map.crowded(), Vec::<u32>::new());

        let batch = RowIdBatch::new(&[7 * FAR + 2, 1_007 * FAR, 500 * FAR], u64::MAX);
        assert_eq!(map.find(batch.ids()), vec![7]);
        assert_eq!(fragments[7].candidates(batch.ids()), vec![0..1, 2..3]);
    }

    #[test]
    fn only_the_busy_region_is_crowded() {
        let quiet = (0..100).map(|fragment| ranges(sparse(fragment * FAR, 50)));
        let busy = (0..GROUP_OVERLAP_THRESHOLD as u64)
            .map(|fragment| ranges(sparse(50 * FAR + fragment, 40)));
        let fragments: Vec<_> = quiet.chain(busy).collect();
        let mut expected = vec![50];
        expected.extend(100..100 + GROUP_OVERLAP_THRESHOLD as u32);
        assert_eq!(map(&fragments).crowded(), expected);
    }

    #[test]
    fn arithmetic_ranges_are_never_crowded() {
        let full = ranges(0..1_000);
        let updates =
            (0..GROUP_OVERLAP_THRESHOLD as u64).map(|fragment| ranges(sparse(fragment, 40)));
        let fragments: Vec<_> = std::iter::once(full).chain(updates).collect();
        assert_eq!(map(&fragments).crowded(), Vec::<u32>::new());
    }

    #[test]
    fn many_ids_find_every_overlapping_fragment() {
        let fragments: Vec<_> = (0..100)
            .map(|fragment| ranges(sparse(fragment, 50)))
            .collect();
        // The first two fragments end before 100.
        let row_ids: Vec<u64> = (0..90).map(|id| 100 + id).collect();
        let batch = RowIdBatch::new(&row_ids, u64::MAX);
        assert_eq!(
            map(&fragments).find(batch.ids()),
            (2..100).collect::<Vec<_>>()
        );
        assert_eq!(map(&[]).find(batch.ids()), Vec::<u32>::new());
    }

    #[test]
    fn unsorted_fragments_split_at_gaps() {
        let mut row_ids = sparse(9 * FAR, 50);
        row_ids.extend(sparse(0, 50));
        row_ids.swap(3, 20);
        assert_eq!(ranges(row_ids).0.len(), 2);
    }

    #[test]
    fn scattered_ids_keep_only_the_widest_gaps() {
        // One gap is much wider than the rest.
        let scattered = |start: u64| (0..1_000).map(move |row| start + row * 2 * PROBE_GAP);
        let ranges = ranges(scattered(0).chain(scattered(100_000 * PROBE_GAP)));
        assert!(ranges.0.len() <= MAX_RANGES);
        assert!(
            ranges
                .0
                .iter()
                .any(|range| range.start == 100_000 * PROBE_GAP)
        );
    }

    #[test]
    fn evenly_spaced_pieces_keep_as_many_ranges_as_allowed() {
        let pieces = MAX_RANGES as u64 + 1;
        let ranges = ranges((0..pieces).flat_map(|piece| sparse(piece * FAR, 5)));
        assert_eq!(ranges.0.len(), MAX_RANGES);
    }

    #[test]
    fn empty_inputs() {
        let empty = map(&[ranges([])]);
        assert_eq!(empty.crowded(), Vec::<u32>::new());
        assert!(empty.find(RowIdBatch::new(&[0, 1], 10).ids()).is_empty());
        assert!(
            map(&[ranges(0..5)])
                .find(RowIdBatch::new(&[], 10).ids())
                .is_empty()
        );
    }

    prop_compose! {
        /// Fragments made of pieces that are near, far apart or on top of each other.
        fn layout()(
            fragments in prop::collection::vec(
                prop::collection::vec((0_u64..12, 0_u64..300, 1_u64..60, any::<bool>()), 0..4),
                1..40,
            )
        ) -> Vec<BTreeSet<u64>> {
            fragments
                .into_iter()
                .map(|pieces| {
                    pieces
                        .into_iter()
                        .flat_map(|(region, offset, rows, is_arithmetic)| {
                            let step = if is_arithmetic { 1 } else { 3 };
                            (0..rows).map(move |row| region * FAR + offset + row * step)
                        })
                        .collect()
                })
                .collect()
        }
    }

    proptest! {
        #[test]
        fn finds_every_fragment_that_holds_an_id(
            layout in layout(),
            requested in prop::collection::vec((0_u64..12, 0_u64..500), 0..200),
        ) {
            let fragments: Vec<_> = layout.iter().map(|ids| ranges(ids.iter().copied())).collect();
            let requested: Vec<u64> =
                requested.into_iter().map(|(region, offset)| region * FAR + offset).collect();
            let batch = RowIdBatch::new(&requested, u64::MAX);
            let ids = batch.ids();
            let found = map(&fragments).find(ids);
            for ((fragment, held), ranges) in (0..).zip(&layout).zip(&fragments) {
                let candidates = ranges.candidates(ids);
                prop_assert_eq!(found.contains(&fragment), !candidates.is_empty());
                for (position, id) in ids.iter().enumerate() {
                    let covering =
                        candidates.iter().filter(|range| range.contains(&position)).count();
                    // Listing a position twice would look like a duplicate live row.
                    prop_assert!(covering <= 1);
                    prop_assert!(covering == 1 || !held.contains(id));
                }
            }
        }

        #[test]
        fn finds_exactly_the_fragments_under_deep_ids(
            layout in layout(),
            min_depth in 1_usize..12,
        ) {
            let fragments: Vec<_> = layout.iter().map(|ids| ranges(ids.iter().copied())).collect();
            // The depth only changes at bounds.
            let mut expected = BTreeSet::new();
            for id in fragments.iter().flat_map(|fragment| &fragment.0).map(|range| range.start) {
                let covering: Vec<u32> = (0..)
                    .zip(&fragments)
                    .filter(|(_, fragment)| {
                        fragment.0.iter().any(|range| {
                            !range.is_arithmetic && (range.start..=range.end).contains(&id)
                        })
                    })
                    .map(|(position, _)| position)
                    .collect();
                if covering.len() >= min_depth {
                    expected.extend(covering);
                }
            }
            prop_assert_eq!(
                map(&fragments).covered_by_at_least(min_depth),
                expected.into_iter().collect::<Vec<_>>()
            );
        }
    }
}
