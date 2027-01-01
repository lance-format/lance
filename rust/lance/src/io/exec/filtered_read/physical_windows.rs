// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

// At most this many physical rows can contribute ranges to an in-flight
// window, regardless of how fragmented the caller's selection is.
pub(super) const WINDOW_ROWS: u64 = 64 * 1024;

// Maximum physical-row span for building an in-flight per-fragment live
// `RoaringBitmap` (4M rows = at most 64 containers * 8 KiB = 512 KiB).
const MAX_COALESCE_SPAN_ROWS: u64 = 4 * 1024 * 1024;

// Maximum deleted/unselected gap (in physical rows) bridged when coalescing a
// dense, highly fragmented selection into a single bounded `read_ranges` call.
const MAX_COALESCE_GAP_ROWS: u64 = 8;

/// Bounded per-fragment materialization result for a streaming `physical_selection`.
pub(super) enum MaterializedFragmentSelection {
    /// Exact disjoint live ranges (`<= max_ranges`); no post-read row filtering needed.
    Direct(Vec<Range<u64>>),
    /// Dense fragmented selection coalesced across small gaps (`<= MAX_COALESCE_GAP_ROWS`
    /// and `<= 4x` row span); caller filters decoded batches against `selected_offsets`.
    Coalesced {
        ranges: Vec<Range<u64>>,
        selected_offsets: Arc<RoaringBitmap>,
    },
    /// Exceeds `max_ranges` even after bounded gap coalescing (or span exceeds
    /// `MAX_COALESCE_SPAN_ROWS`); caller streams via `PhysicalReadWindows`.
    Windowed,
}

#[derive(Clone)]
pub(super) struct PhysicalReadWindows {
    selection: Arc<RowAddrTreeMap>,
    fragment_id: u32,
    deleted: Option<Arc<DeletionVector>>,
    next: u64,
    end: u64,
}

impl PhysicalReadWindows {
    pub(super) fn new(
        selection: Arc<RowAddrTreeMap>,
        fragment_id: u32,
        physical_rows: u64,
        deleted: Option<Arc<DeletionVector>>,
    ) -> Self {
        let (next, end) = match selection.get(&fragment_id) {
            Some(RowAddrSelection::Full) => (0, physical_rows),
            Some(RowAddrSelection::Partial(bitmap)) => bitmap
                .min()
                .zip(bitmap.max())
                .map_or((0, 0), |(first, last)| {
                    (u64::from(first), u64::from(last) + 1)
                }),
            None => (0, 0),
        };
        Self {
            selection,
            fragment_id,
            deleted: deleted.filter(|deleted| !deleted.is_empty()),
            next,
            end: end.min(physical_rows),
        }
    }

    /// Coalesce all live ranges of this fragment into a single `Vec<Range<u64>>`
    /// when the fragment has at most `max_ranges` disjoint runs, merging runs
    /// that meet across `WINDOW_ROWS` boundaries. Returns `None` immediately if
    /// the fragment exceeds `max_ranges` so oversized selections stay on bounded
    /// `PhysicalReadWindows` streaming without allocating an unbounded vector.
    pub(super) fn try_collect_bounded(&self, max_ranges: usize) -> Option<Vec<Range<u64>>> {
        let mut windows = self.clone();
        let mut combined: Vec<Range<u64>> = Vec::new();
        for window_ranges in windows.by_ref() {
            for range in window_ranges {
                if let Some(last) = combined.last_mut().filter(|prev| prev.end == range.start) {
                    last.end = range.end;
                } else {
                    if combined.len() >= max_ranges {
                        return None;
                    }
                    combined.push(range);
                }
            }
        }
        Some(combined)
    }

    fn build_live_bitmap(&self) -> Option<RoaringBitmap> {
        let span = self.end.saturating_sub(self.next);
        if span == 0 {
            return Some(RoaringBitmap::new());
        }
        if span > MAX_COALESCE_SPAN_ROWS || self.end > u64::from(u32::MAX) {
            return None;
        }
        let mut live = match self.selection.get(&self.fragment_id)? {
            RowAddrSelection::Full => {
                let mut bm = RoaringBitmap::new();
                bm.insert_range(self.next as u32..=(self.end - 1) as u32);
                bm
            }
            RowAddrSelection::Partial(bm) => {
                let mut cloned = bm.clone();
                if self.next > 0 && cloned.min().is_some_and(|m| u64::from(m) < self.next) {
                    cloned.remove_range(0..self.next as u32);
                }
                if cloned.max().is_some_and(|m| u64::from(m) >= self.end) {
                    cloned.remove_range(self.end as u32..=u32::MAX);
                }
                cloned
            }
        };
        if let Some(deleted) = &self.deleted {
            match deleted.as_ref() {
                DeletionVector::NoDeletions => {}
                DeletionVector::Bitmap(del_bm) => {
                    live -= del_bm;
                }
                DeletionVector::Set(del_set) => {
                    for &d in del_set {
                        live.remove(d);
                    }
                }
            }
        }
        Some(live)
    }

    /// Materialize this fragment's live selection into a single bounded
    /// `read_ranges` call when possible:
    /// 1. Exact disjoint ranges (`Direct`) if total runs `<= max_ranges`;
    /// 2. Gap-bridged ranges + exact `selected_offsets` bitmap (`Coalesced`)
    ///    when `allow_coalesce` is true and dense tiny gaps (`<= MAX_COALESCE_GAP_ROWS`,
    ///    `<= 4x` span amplification) collapse the fragment into `<= max_ranges`
    ///    ranges so `FragmentReader` issues one I/O wave instead of sequential
    ///    `WINDOW_ROWS` waves;
    /// 3. Bounded `PhysicalReadWindows` streaming (`Windowed`) otherwise.
    pub(super) fn try_materialize_bounded(
        &self,
        max_ranges: usize,
        allow_coalesce: bool,
    ) -> MaterializedFragmentSelection {
        if self.next >= self.end {
            return MaterializedFragmentSelection::Direct(Vec::new());
        }
        if let Some(live) = self.build_live_bitmap() {
            if live.is_empty() {
                return MaterializedFragmentSelection::Direct(Vec::new());
            }
            let mut exact: Vec<Range<u64>> = Vec::new();
            let mut exceeded_exact = false;
            for offset in &live {
                let pos = u64::from(offset);
                if let Some(last) = exact.last_mut().filter(|r| r.end == pos) {
                    last.end = pos + 1;
                } else {
                    if exact.len() >= max_ranges {
                        exceeded_exact = true;
                        break;
                    }
                    exact.push(pos..pos + 1);
                }
            }
            if !exceeded_exact {
                return MaterializedFragmentSelection::Direct(exact);
            }
            if allow_coalesce {
                let max_coalesced_rows = live.len().saturating_mul(4);
                let mut coalesced: Vec<Range<u64>> = Vec::new();
                let mut coalesced_rows = 0u64;
                let mut ok = true;
                for offset in &live {
                    let pos = u64::from(offset);
                    if let Some(last) = coalesced
                        .last_mut()
                        .filter(|r| pos <= r.end.saturating_add(MAX_COALESCE_GAP_ROWS))
                    {
                        let added = (pos + 1) - last.end;
                        coalesced_rows = coalesced_rows.saturating_add(added);
                        if coalesced_rows > max_coalesced_rows {
                            ok = false;
                            break;
                        }
                        last.end = pos + 1;
                    } else {
                        if coalesced.len() >= max_ranges {
                            ok = false;
                            break;
                        }
                        coalesced_rows = coalesced_rows.saturating_add(1);
                        if coalesced_rows > max_coalesced_rows {
                            ok = false;
                            break;
                        }
                        coalesced.push(pos..pos + 1);
                    }
                }
                if ok {
                    return MaterializedFragmentSelection::Coalesced {
                        ranges: coalesced,
                        selected_offsets: Arc::new(live),
                    };
                }
            }
            return MaterializedFragmentSelection::Windowed;
        }
        match self.try_collect_bounded(max_ranges) {
            Some(ranges) => MaterializedFragmentSelection::Direct(ranges),
            None => MaterializedFragmentSelection::Windowed,
        }
    }
}

impl Iterator for PhysicalReadWindows {
    type Item = Vec<Range<u64>>;

    fn next(&mut self) -> Option<Self::Item> {
        let selection = self.selection.get(&self.fragment_id)?;
        while self.next < self.end {
            let start = self.next;
            self.next = (start + WINDOW_ROWS).min(self.end);
            let offsets = start as u32..=(self.next - 1) as u32;
            if self.deleted.as_ref().is_some_and(|deleted| {
                deleted.len() as u64 >= self.next - start
                    && u32::try_from(self.next)
                        .is_ok_and(|end| deleted.contains_range(start as u32..end))
            }) {
                continue;
            }
            if self.deleted.is_none()
                && match selection {
                    RowAddrSelection::Full => true,
                    RowAddrSelection::Partial(bitmap) => bitmap.contains_range(offsets.clone()),
                }
            {
                return Some(std::iter::once(start..self.next).collect());
            }
            let mut ranges: Vec<Range<u64>> = Vec::new();
            let mut add = |offset| {
                if self
                    .deleted
                    .as_ref()
                    .is_some_and(|deleted| deleted.contains(offset))
                {
                    return;
                }
                let offset = u64::from(offset);
                if let Some(previous) = ranges.last_mut().filter(|range| range.end == offset) {
                    previous.end += 1;
                } else {
                    ranges.push(offset..offset + 1);
                }
            };
            match selection {
                RowAddrSelection::Full => offsets.for_each(&mut add),
                RowAddrSelection::Partial(bitmap) => bitmap.range(offsets).for_each(add),
            }
            if !ranges.is_empty() {
                return Some(ranges);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragmented_physical_selection_is_windowed_after_deletions() {
        let rows = WINDOW_ROWS * 5;
        let deletion_start = WINDOW_ROWS * 2 + 4;
        let requested = (0..rows)
            .step_by(5)
            .map(|offset| offset as u32)
            .collect::<RoaringBitmap>();
        let mut selection = RowAddrTreeMap::new();
        selection.insert_bitmap(7, requested);
        let mut deleted = RoaringBitmap::new();
        deleted.insert_range(deletion_start as u32..rows as u32);
        let windows: Vec<_> = PhysicalReadWindows::new(
            Arc::new(selection),
            7,
            rows,
            Some(Arc::new(DeletionVector::Bitmap(deleted))),
        )
        .collect();
        assert_eq!(windows.len(), 3);
        assert!(
            windows
                .iter()
                .all(|ranges| ranges.last().unwrap().end - ranges[0].start <= WINDOW_ROWS)
        );
        assert_eq!(
            windows.into_iter().flatten().flatten().collect::<Vec<_>>(),
            (0..deletion_start).step_by(5).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn fully_deleted_physical_selection_has_no_read_windows() {
        let rows = WINDOW_ROWS * 8;
        let deleted_range = WINDOW_ROWS as u32..(WINDOW_ROWS * 5) as u32;
        let mut deleted = RoaringBitmap::new();
        deleted.insert_range(deleted_range.clone());
        for step in [1, 5] {
            let mut selection = RowAddrTreeMap::new();
            selection.insert_bitmap(7, deleted_range.clone().step_by(step).collect());
            let windows = PhysicalReadWindows::new(
                Arc::new(selection),
                7,
                rows,
                Some(Arc::new(DeletionVector::Bitmap(deleted.clone()))),
            );
            assert_eq!(windows.count(), 0);
        }
    }

    #[test]
    fn try_collect_bounded_coalesces_windows_and_respects_range_cap() {
        let rows = WINDOW_ROWS * 3;
        // 80% selection across 3 windows: every 5th row skipped => 4/5 selected.
        let mut requested = RoaringBitmap::new();
        for offset in 0..rows as u32 {
            if offset % 5 != 4 {
                requested.insert(offset);
            }
        }
        let mut selection = RowAddrTreeMap::new();
        selection.insert_bitmap(3, requested);

        let windows = PhysicalReadWindows::new(Arc::new(selection), 3, rows, None);
        // Total disjoint runs = ceil(rows / 5) = 39_322.
        let expected_runs = (rows as usize).div_ceil(5);
        assert!(
            windows.try_collect_bounded(expected_runs - 1).is_none(),
            "must bail out immediately when fragment runs exceed max_ranges"
        );
        let collected = windows
            .try_collect_bounded(expected_runs)
            .expect("must collect when runs fit within max_ranges");
        assert_eq!(collected.len(), expected_runs);
        let from_windows: Vec<u64> = windows.flatten().flatten().collect();
        let from_collected: Vec<u64> = collected.into_iter().flatten().collect();
        assert_eq!(from_collected, from_windows);

        // Full contiguous selection across 3 windows must coalesce into 1 single range!
        let mut full_sel = RowAddrTreeMap::new();
        full_sel.insert_fragment(3);
        let full_windows = PhysicalReadWindows::new(Arc::new(full_sel), 3, rows, None);
        assert_eq!(full_windows.try_collect_bounded(1), Some(vec![0..rows]));
    }

    #[test]
    fn try_materialize_bounded_coalesces_dense_scattered_deletions_and_guards_sparse() {
        // S1b-shaped fragment: dense [0..524_288) AllowList with every odd row deleted
        // (262,144 single-row runs > 32_768) collapses into 1 contiguous range + exact bitmap.
        let frag_rows = 1_048_576u64;
        let match_rows = 524_288u32;
        let mut sel_bm = RoaringBitmap::new();
        sel_bm.insert_range(0..match_rows);
        let mut selection = RowAddrTreeMap::new();
        selection.insert_bitmap(0, sel_bm);
        let del_bm: RoaringBitmap = (1..match_rows).step_by(2).collect();
        let windows = PhysicalReadWindows::new(
            Arc::new(selection),
            0,
            frag_rows,
            Some(Arc::new(DeletionVector::Bitmap(del_bm))),
        );

        match windows.try_materialize_bounded(32 * 1024, true) {
            MaterializedFragmentSelection::Coalesced {
                ranges,
                selected_offsets,
            } => {
                assert_eq!(ranges, vec![0..u64::from(match_rows - 1)]);
                assert_eq!(selected_offsets.len(), 262_144);
                assert!(selected_offsets.contains(0));
                assert!(!selected_offsets.contains(1));
                assert!(selected_offsets.contains(match_rows - 2));
                assert!(!selected_offsets.contains(match_rows - 1));
            }
            _ => panic!("dense 50%-deleted fragment must coalesce into 1 range + bitmap"),
        }

        assert!(
            matches!(
                windows.try_materialize_bounded(32 * 1024, false),
                MaterializedFragmentSelection::Windowed
            ),
            "disabling coalescing must keep oversized fragmented selection on Windowed"
        );

        // Sparse selection (every 20th row across 1M rows -> 50,000 runs > 32_768,
        // gap = 19 > MAX_COALESCE_GAP_ROWS) must stay Windowed to avoid I/O amplification.
        let sparse_bm: RoaringBitmap = (0..1_000_000u32).step_by(20).collect();
        let mut sparse_sel = RowAddrTreeMap::new();
        sparse_sel.insert_bitmap(1, sparse_bm);
        let sparse_windows = PhysicalReadWindows::new(Arc::new(sparse_sel), 1, 1_000_000, None);
        assert!(
            matches!(
                sparse_windows.try_materialize_bounded(32 * 1024, true),
                MaterializedFragmentSelection::Windowed
            ),
            "sparse selection with wide gaps must not coalesce"
        );
    }
}
