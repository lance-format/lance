// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cmp::Ordering;
use std::collections::{BTreeMap, btree_map};
use std::iter::FusedIterator;
use std::ops::{Bound, RangeBounds, RangeInclusive};

use roaring::RoaringBitmap;

use super::{RowAddrMask, RowAddrSelection, RowAddrTreeMap};

/// Normalizes arbitrary `RangeBounds<u64>` into an inclusive `(lo, hi)` pair,
/// returning `None` if the range is empty.
#[inline]
fn normalize_bounds(bounds: impl RangeBounds<u64>) -> Option<(u64, u64)> {
    let lo = match bounds.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s.checked_add(1)?,
        Bound::Unbounded => 0,
    };
    let hi = match bounds.end_bound() {
        Bound::Included(&e) => e,
        Bound::Excluded(&e) => e.checked_sub(1)?,
        Bound::Unbounded => u64::MAX,
    };
    (lo <= hi).then_some((lo, hi))
}

enum BitmapRunMode {
    Ranges {
        queued: Option<RangeInclusive<u32>>,
    },
    Values {
        peeked: Option<u32>,
        upper_card: u64,
    },
}

/// Folds maximal `u64` runs from a `BitmapRunMode::Values` fragment iterator.
///
/// Probes briefly before switching to `roaring`'s inlined `Iter::fold()` so
/// sparse bitmaps with long contiguous runs (even after leading isolated ids)
/// still transition to `Iter::next_range()` without unfolding millions of ids.
#[inline]
fn fold_values_runs<B, F>(
    base: u64,
    mut peeked: Option<u32>,
    mut iter: roaring::bitmap::Iter<'_>,
    upper_card: u64,
    mut init: B,
    mut f: F,
) -> B
where
    F: FnMut(B, RangeInclusive<u64>) -> B,
{
    let Some(first) = peeked.take().or_else(|| iter.next()) else {
        return init;
    };
    let mut run_start = first;
    let mut run_end = first;
    let probe_limit: u64 = if upper_card <= 1_000_000 {
        16
    } else {
        u64::MAX
    };
    let mut probed = 1u64;
    let mut switched_to_ranges = false;
    let mut next_after_probe = None;

    for v in iter.by_ref() {
        probed += 1;
        if run_end < u32::MAX && v == run_end + 1 {
            run_end = v;
            if run_end - run_start >= 7 {
                switched_to_ranges = true;
                break;
            }
        } else {
            init = f(
                init,
                (base | u64::from(run_start))..=(base | u64::from(run_end)),
            );
            run_start = v;
            run_end = v;
            if probed >= probe_limit {
                next_after_probe = Some(v);
                break;
            }
        }
    }

    if switched_to_ranges {
        if let Some(next_run) = iter.next_range() {
            let (ns, ne) = (*next_run.start(), *next_run.end());
            if run_end < u32::MAX && ns == run_end + 1 {
                init = f(init, (base | u64::from(run_start))..=(base | u64::from(ne)));
            } else {
                init = f(
                    init,
                    (base | u64::from(run_start))..=(base | u64::from(run_end)),
                );
                init = f(init, (base | u64::from(ns))..=(base | u64::from(ne)));
            }
            while let Some(r) = iter.next_range() {
                init = f(
                    init,
                    (base | u64::from(*r.start()))..=(base | u64::from(*r.end())),
                );
            }
        } else {
            init = f(
                init,
                (base | u64::from(run_start))..=(base | u64::from(run_end)),
            );
        }
        return init;
    }

    if let Some(next_start) = next_after_probe {
        let (acc, (s, e)) = iter.fold((init, (next_start, next_start)), |(mut acc, (s, e)), v| {
            // `v` is strictly greater than `e` in `u32`, so `e + 1` cannot overflow.
            if v == e + 1 {
                (acc, (s, v))
            } else {
                acc = f(acc, (base | u64::from(s))..=(base | u64::from(e)));
                (acc, (v, v))
            }
        });
        f(acc, (base | u64::from(s))..=(base | u64::from(e)))
    } else {
        f(
            init,
            (base | u64::from(run_start))..=(base | u64::from(run_end)),
        )
    }
}

enum CurrentFragment<'a> {
    Empty,
    Partial {
        frag: u32,
        base: u64,
        iter: roaring::bitmap::Iter<'a>,
        mode: BitmapRunMode,
    },
}

struct TreeMapRangeRuns<'a> {
    map: &'a BTreeMap<u32, RowAddrSelection>,
    fragments: Option<btree_map::Range<'a, u32, RowAddrSelection>>,
    /// Lowest fragment id not yet yielded by `fragments`, or `None` once
    /// `fragments` is exhausted.
    next_frag_min: Option<u32>,
    current: CurrentFragment<'a>,
    pending: Option<RangeInclusive<u64>>,
    lo: u64,
    hi: u64,
}

impl<'a> TreeMapRangeRuns<'a> {
    fn empty(map: &'a BTreeMap<u32, RowAddrSelection>) -> Self {
        Self {
            map,
            fragments: None,
            next_frag_min: None,
            current: CurrentFragment::Empty,
            pending: None,
            lo: 1,
            hi: 0,
        }
    }

    fn init_partial(
        frag: u32,
        bitmap: &'a RoaringBitmap,
        lo_row: u32,
        hi_row: u32,
    ) -> Option<Result<RangeInclusive<u64>, CurrentFragment<'a>>> {
        let card = bitmap.range_cardinality(lo_row..=hi_row);
        if card == 0 {
            return None;
        }
        let base = u64::from(frag) << 32;
        let span = u64::from(hi_row) - u64::from(lo_row) + 1;
        if card == span {
            return Some(Ok((base | u64::from(lo_row))..=(base | u64::from(hi_row))));
        }
        let iter = bitmap.range(lo_row..=hi_row);
        // Dense ranges (>= 75% set) use `next_range()` directly; sparser ranges
        // start in `Values` mode so `roaring@0.11`'s `ArrayStore::next_range()`
        // does not binary-search per isolated element, and transition to
        // `Ranges` as soon as any run reaches 8 consecutive values.
        let mode = if card.saturating_mul(4) >= span.saturating_mul(3) {
            BitmapRunMode::Ranges { queued: None }
        } else {
            BitmapRunMode::Values {
                peeked: None,
                upper_card: card,
            }
        };
        Some(Err(CurrentFragment::Partial {
            frag,
            base,
            iter,
            mode,
        }))
    }

    fn new(map: &'a RowAddrTreeMap, range: impl RangeBounds<u64>) -> Self {
        let Some((lo, hi)) = normalize_bounds(range) else {
            return Self::empty(&map.inner);
        };
        let lo_frag = (lo >> 32) as u32;
        let hi_frag = (hi >> 32) as u32;
        if lo_frag == hi_frag {
            let mut iter = Self {
                map: &map.inner,
                fragments: None,
                next_frag_min: None,
                current: CurrentFragment::Empty,
                pending: None,
                lo,
                hi,
            };
            match map.inner.get(&lo_frag) {
                Some(RowAddrSelection::Full) => {
                    iter.pending = Some(lo..=hi);
                }
                Some(RowAddrSelection::Partial(bitmap)) => {
                    match Self::init_partial(lo_frag, bitmap, lo as u32, hi as u32) {
                        Some(Ok(full_run)) => iter.pending = Some(full_run),
                        Some(Err(partial)) => iter.current = partial,
                        None => {}
                    }
                }
                None => {}
            }
            return iter;
        }
        Self {
            map: &map.inner,
            fragments: Some(map.inner.range(lo_frag..=hi_frag)),
            next_frag_min: Some(lo_frag),
            current: CurrentFragment::Empty,
            pending: None,
            lo,
            hi,
        }
    }

    fn advance_to(&mut self, target: u64) {
        if target > self.hi {
            self.pending = None;
            self.current = CurrentFragment::Empty;
            self.fragments = None;
            self.next_frag_min = None;
            return;
        }
        if target <= self.lo {
            return;
        }
        self.lo = target;
        if let Some(pending) = self.pending.take()
            && *pending.end() >= target
        {
            let start = (*pending.start()).max(target);
            self.pending = Some(start..=*pending.end());
            return;
        }
        let target_frag = (target >> 32) as u32;
        let target_row = target as u32;
        if let CurrentFragment::Partial {
            frag, iter, mode, ..
        } = &mut self.current
        {
            match target_frag.cmp(frag) {
                Ordering::Less => return,
                Ordering::Equal => {
                    match mode {
                        BitmapRunMode::Ranges { queued } => {
                            if let Some(q) = queued.take()
                                && *q.end() >= target_row
                            {
                                *queued = Some((*q.start()).max(target_row)..=*q.end());
                                return;
                            }
                            iter.advance_to(target_row);
                        }
                        BitmapRunMode::Values { peeked, .. } => {
                            if peeked.is_some_and(|p| p >= target_row) {
                                return;
                            }
                            *peeked = None;
                            iter.advance_to(target_row);
                        }
                    }
                    return;
                }
                Ordering::Greater => {
                    self.current = CurrentFragment::Empty;
                }
            }
        }
        if let Some(next_min) = self.next_frag_min
            && target_frag > next_min
        {
            let hi_frag = (self.hi >> 32) as u32;
            self.next_frag_min = Some(target_frag);
            self.fragments = Some(self.map.range(target_frag..=hi_frag));
        }
    }

    #[inline]
    fn next_raw_run(&mut self) -> Option<RangeInclusive<u64>> {
        loop {
            match &mut self.current {
                CurrentFragment::Partial {
                    base, iter, mode, ..
                } => match mode {
                    BitmapRunMode::Ranges { queued } => {
                        if let Some(run) = queued.take().or_else(|| iter.next_range()) {
                            let start = *base | u64::from(*run.start());
                            let end = *base | u64::from(*run.end());
                            return Some(start..=end);
                        }
                        self.current = CurrentFragment::Empty;
                    }
                    BitmapRunMode::Values { peeked, .. } => {
                        let Some(first) = peeked.take().or_else(|| iter.next()) else {
                            self.current = CurrentFragment::Empty;
                            continue;
                        };
                        let mut end = first;
                        for v in iter.by_ref() {
                            if end < u32::MAX && v == end + 1 {
                                end = v;
                                if end - first >= 7 {
                                    let queued = match iter.next_range() {
                                        Some(nr) if end < u32::MAX && *nr.start() == end + 1 => {
                                            end = *nr.end();
                                            None
                                        }
                                        other => other,
                                    };
                                    *mode = BitmapRunMode::Ranges { queued };
                                    break;
                                }
                            } else {
                                *peeked = Some(v);
                                break;
                            }
                        }
                        return Some((*base | u64::from(first))..=(*base | u64::from(end)));
                    }
                },
                CurrentFragment::Empty => {
                    let fragments = self.fragments.as_mut()?;
                    let Some((&frag, selection)) = fragments.next() else {
                        self.fragments = None;
                        self.next_frag_min = None;
                        return None;
                    };
                    self.next_frag_min = frag.checked_add(1);
                    let lo_frag = (self.lo >> 32) as u32;
                    let hi_frag = (self.hi >> 32) as u32;
                    let frag_lo = if frag == lo_frag { self.lo as u32 } else { 0 };
                    let frag_hi = if frag == hi_frag {
                        self.hi as u32
                    } else {
                        u32::MAX
                    };
                    let base = u64::from(frag) << 32;
                    match selection {
                        RowAddrSelection::Full => {
                            return Some((base | u64::from(frag_lo))..=(base | u64::from(frag_hi)));
                        }
                        RowAddrSelection::Partial(bitmap) => {
                            match Self::init_partial(frag, bitmap, frag_lo, frag_hi) {
                                Some(Ok(full_run)) => return Some(full_run),
                                Some(Err(partial)) => self.current = partial,
                                None => {}
                            }
                        }
                    }
                }
            }
        }
    }
}

impl Iterator for TreeMapRangeRuns<'_> {
    type Item = RangeInclusive<u64>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let first = self.pending.take().or_else(|| self.next_raw_run())?;
        let (start, mut end) = (*first.start(), *first.end());
        // Within one fragment, raw runs are already maximal and non-adjacent,
        // so only a run ending at `u32::MAX` can touch the next fragment.
        while (end as u32) == u32::MAX && end < self.hi {
            match self.next_raw_run() {
                Some(next) if *next.start() == end + 1 => {
                    end = *next.end();
                }
                other => {
                    self.pending = other;
                    break;
                }
            }
        }
        Some(start..=end)
    }

    #[inline]
    fn fold<B, F>(mut self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        if self.fragments.is_some() {
            for run in self.by_ref() {
                init = f(init, run);
            }
            return init;
        }
        if let Some(pending) = self.pending.take() {
            init = f(init, pending);
        }
        if let CurrentFragment::Partial {
            base,
            mut iter,
            mode,
            ..
        } = self.current
        {
            match mode {
                BitmapRunMode::Ranges { queued } => {
                    if let Some(q) = queued {
                        init = f(
                            init,
                            (base | u64::from(*q.start()))..=(base | u64::from(*q.end())),
                        );
                    }
                    while let Some(r) = iter.next_range() {
                        init = f(
                            init,
                            (base | u64::from(*r.start()))..=(base | u64::from(*r.end())),
                        );
                    }
                }
                BitmapRunMode::Values { peeked, upper_card } => {
                    init = fold_values_runs(base, peeked, iter, upper_card, init, f);
                }
            }
        }
        init
    }
}

impl FusedIterator for TreeMapRangeRuns<'_> {}

enum MaskRangeRunsInner<'a> {
    Allow(TreeMapRangeRuns<'a>),
    Block {
        /// Lowest candidate value not yet emitted or skipped, or `None` once
        /// the range is exhausted.
        cursor: Option<u64>,
        hi: u64,
        blocked: TreeMapRangeRuns<'a>,
    },
}

/// Zero-allocation iterator over maximal contiguous `u64` runs selected by a
/// [`RowAddrMask`] within a query range.
///
/// Created by [`RowAddrMask::iter_selected_runs_in_range`]. Works uniformly for
/// both [`RowAddrMask::AllowList`] and [`RowAddrMask::BlockList`] (including
/// [`RowAddrSelection::Full`] fragments), coalescing adjacent runs across
/// `2^32` fragment boundaries.
///
/// # Examples
///
/// ```
/// use lance_select::{RowAddrMask, RowAddrTreeMap};
///
/// let mask = RowAddrMask::from_block(RowAddrTreeMap::from_iter(&[12, 13, 17]));
/// let runs: Vec<_> = mask.iter_selected_runs_in_range(10..20).collect();
/// assert_eq!(runs, vec![10..=11, 14..=16, 18..=19]);
/// ```
pub struct MaskRangeRuns<'a>(MaskRangeRunsInner<'a>);

impl MaskRangeRuns<'_> {
    /// Advances the iterator so all future selected runs contain only values
    /// `>= target`.
    ///
    /// If a remaining selected run straddles `target`, its next yielded range
    /// is trimmed to start at `target`.
    pub fn advance_to(&mut self, target: u64) {
        match &mut self.0 {
            MaskRangeRunsInner::Allow(runs) => runs.advance_to(target),
            MaskRangeRunsInner::Block {
                cursor,
                hi,
                blocked,
            } => {
                let Some(cur) = *cursor else {
                    return;
                };
                if target > *hi {
                    *cursor = None;
                } else if target > cur {
                    *cursor = Some(target);
                    blocked.advance_to(target);
                }
            }
        }
    }
}

impl Iterator for MaskRangeRuns<'_> {
    type Item = RangeInclusive<u64>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.0 {
            MaskRangeRunsInner::Allow(runs) => runs.next(),
            MaskRangeRunsInner::Block {
                cursor,
                hi,
                blocked,
            } => loop {
                let cur = (*cursor)?;
                match blocked.next() {
                    Some(block_run) => {
                        let (b_start, b_end) = (*block_run.start(), *block_run.end());
                        *cursor = (b_end < *hi).then(|| b_end + 1);
                        if cur < b_start {
                            return Some(cur..=(b_start - 1));
                        }
                    }
                    None => {
                        *cursor = None;
                        return Some(cur..=*hi);
                    }
                }
            },
        }
    }

    #[inline]
    fn fold<B, F>(self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        match self.0 {
            MaskRangeRunsInner::Allow(runs) => runs.fold(init, f),
            MaskRangeRunsInner::Block {
                mut cursor,
                hi,
                blocked,
            } => {
                init = blocked.fold(init, |mut acc, block_run| {
                    if let Some(cur) = cursor {
                        let (b_start, b_end) = (*block_run.start(), *block_run.end());
                        if cur < b_start {
                            acc = f(acc, cur..=(b_start - 1));
                        }
                        cursor = (b_end < hi).then(|| b_end + 1);
                    }
                    acc
                });
                if let Some(cur) = cursor {
                    init = f(init, cur..=hi);
                }
                init
            }
        }
    }
}

impl FusedIterator for MaskRangeRuns<'_> {}

impl RowAddrMask {
    /// Iterate maximal contiguous `u64` runs selected by `self` within `range`
    /// without allocating.
    ///
    /// For [`RowAddrMask::AllowList`], this walks the allow-list's runs inside
    /// `range`. For [`RowAddrMask::BlockList`], this walks the complement of
    /// the block-list's runs inside `range`. Adjacent runs across `2^32`
    /// fragment boundaries are coalesced, and [`RowAddrSelection::Full`]
    /// fragments are bounded directly by `range`.
    ///
    /// # Examples
    ///
    /// ```
    /// use lance_select::{RowAddrMask, RowAddrTreeMap};
    ///
    /// let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(&[1, 2, 3, 7, 8]));
    /// let runs: Vec<_> = mask.iter_selected_runs_in_range(2..8).collect();
    /// assert_eq!(runs, vec![2..=3, 7..=7]);
    /// ```
    pub fn iter_selected_runs_in_range(&self, range: impl RangeBounds<u64>) -> MaskRangeRuns<'_> {
        MaskRangeRuns(match self {
            Self::AllowList(allow_list) => {
                MaskRangeRunsInner::Allow(TreeMapRangeRuns::new(allow_list, range))
            }
            Self::BlockList(block_list) => match normalize_bounds(range) {
                Some((lo, hi)) => MaskRangeRunsInner::Block {
                    cursor: Some(lo),
                    hi,
                    blocked: TreeMapRangeRuns::new(block_list, lo..=hi),
                },
                None => MaskRangeRunsInner::Block {
                    cursor: None,
                    hi: 0,
                    blocked: TreeMapRangeRuns::empty(&block_list.inner),
                },
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn oracle_selected_runs(mask: &RowAddrMask, lo: u64, hi: u64) -> Vec<RangeInclusive<u64>> {
        let mut out: Vec<RangeInclusive<u64>> = Vec::new();
        for id in lo..=hi {
            if mask.selected(id) {
                if let Some(last) = out.last_mut()
                    && *last.end() + 1 == id
                {
                    *last = *last.start()..=id;
                    continue;
                }
                out.push(id..=id);
            }
        }
        out
    }

    fn assert_runs_valid(runs: &[RangeInclusive<u64>], lo: u64, hi: u64) {
        for (i, run) in runs.iter().enumerate() {
            assert!(run.start() <= run.end(), "empty/reversed run: {run:?}");
            assert!(
                *run.start() >= lo && *run.end() <= hi,
                "out of bounds: {run:?}"
            );
            if i > 0 {
                let prev_end = *runs[i - 1].end();
                assert!(
                    prev_end < *run.start() && prev_end.saturating_add(1) < *run.start(),
                    "runs not strictly separated/merged: {:?} then {run:?}",
                    runs[i - 1]
                );
            }
        }
    }

    #[test]
    fn test_empty_and_inverted_ranges() {
        let map = RowAddrTreeMap::from_iter(&[0, 1, 2, 10, u64::MAX]);
        let masks = [
            RowAddrMask::from_allowed(map.clone()),
            RowAddrMask::from_block(map),
            RowAddrMask::all_rows(),
            RowAddrMask::allow_nothing(),
        ];
        for mask in &masks {
            assert!(mask.iter_selected_runs_in_range(0..0).next().is_none());
            assert!(mask.iter_selected_runs_in_range(10..10).next().is_none());
            let reversed = std::ops::Range { start: 10, end: 5 };
            assert!(mask.iter_selected_runs_in_range(reversed).next().is_none());
            assert!(
                mask.iter_selected_runs_in_range((Bound::Excluded(u64::MAX), Bound::Unbounded))
                    .next()
                    .is_none()
            );
            assert!(
                mask.iter_selected_runs_in_range((Bound::Unbounded, Bound::Excluded(0)))
                    .next()
                    .is_none()
            );
            let mut it = mask.iter_selected_runs_in_range(10..10);
            it.advance_to(0);
            it.advance_to(10);
            it.advance_to(u64::MAX);
            assert!(it.next().is_none());
        }
    }

    #[test]
    fn test_fragment_boundary_coalescing() {
        let boundary = 1_u64 << 32; // u32::MAX + 1

        // Partial + Partial meeting at u32::MAX -> u32::MAX + 1.
        let map = RowAddrTreeMap::from_iter(&[
            boundary - 3,
            boundary - 2,
            boundary - 1,
            boundary,
            boundary + 1,
            boundary + 4,
        ]);
        let allow = RowAddrMask::from_allowed(map.clone());
        assert_eq!(
            allow
                .iter_selected_runs_in_range((boundary - 4)..(boundary + 6))
                .collect::<Vec<_>>(),
            vec![
                (boundary - 3)..=(boundary + 1),
                (boundary + 4)..=(boundary + 4),
            ]
        );

        let block = RowAddrMask::from_block(map);
        assert_eq!(
            block
                .iter_selected_runs_in_range((boundary - 4)..(boundary + 6))
                .collect::<Vec<_>>(),
            vec![
                (boundary - 4)..=(boundary - 4),
                (boundary + 2)..=(boundary + 3),
                (boundary + 5)..=(boundary + 5),
            ]
        );

        // Full + Full + Partial meeting across two fragment boundaries, plus a
        // fragment starting with a long (>= 8) run after a gap to exercise
        // Values->Ranges transition during cross-fragment lookahead.
        let mut mixed = RowAddrTreeMap::new();
        mixed.insert_fragment(0);
        mixed.insert_fragment(1);
        mixed.insert_range(((2_u64 << 32) + 10)..=((2_u64 << 32) + 19));
        mixed.insert_range(((2_u64 << 32) + 30)..=((2_u64 << 32) + 35));
        let start = (1_u64 << 32) - 5;
        let end = (2_u64 << 32) + 40;
        let allow_mixed = RowAddrMask::from_allowed(mixed.clone());
        assert_eq!(
            allow_mixed
                .iter_selected_runs_in_range(start..end)
                .collect::<Vec<_>>(),
            vec![
                start..=((2_u64 << 32) - 1),
                ((2_u64 << 32) + 10)..=((2_u64 << 32) + 19),
                ((2_u64 << 32) + 30)..=((2_u64 << 32) + 35),
            ]
        );

        let block_mixed = RowAddrMask::from_block(mixed);
        assert_eq!(
            block_mixed
                .iter_selected_runs_in_range(start..end)
                .collect::<Vec<_>>(),
            vec![
                (2_u64 << 32)..=((2_u64 << 32) + 9),
                ((2_u64 << 32) + 20)..=((2_u64 << 32) + 29),
                ((2_u64 << 32) + 36)..=(end - 1),
            ]
        );
    }

    #[test]
    fn test_high_fragment_and_u64_max_no_overflow() {
        let hi_frag = u32::MAX;
        let base = u64::from(hi_frag) << 32;
        let prev_base = u64::from(hi_frag - 1) << 32;

        // Full on both u32::MAX - 1 and u32::MAX.
        let mut full_high = RowAddrTreeMap::new();
        full_high.insert_fragment(hi_frag - 1);
        full_high.insert_fragment(hi_frag);
        let lo = base - 4;
        assert_eq!(
            RowAddrMask::from_allowed(full_high.clone())
                .iter_selected_runs_in_range(lo..=u64::MAX)
                .collect::<Vec<_>>(),
            vec![lo..=u64::MAX]
        );
        assert_eq!(
            RowAddrMask::from_block(full_high)
                .iter_selected_runs_in_range(lo..=u64::MAX)
                .collect::<Vec<_>>(),
            Vec::<RangeInclusive<u64>>::new()
        );

        // Partial at u64::MAX itself (including a run of >= 8 ending at u64::MAX).
        let mut partial_max = RowAddrTreeMap::new();
        partial_max.insert(prev_base | u32::MAX as u64);
        partial_max.insert(base);
        partial_max.insert_range((u64::MAX - 9)..=u64::MAX);
        assert_eq!(
            RowAddrMask::from_allowed(partial_max.clone())
                .iter_selected_runs_in_range((u64::MAX - 15)..=u64::MAX)
                .collect::<Vec<_>>(),
            vec![(u64::MAX - 9)..=u64::MAX]
        );
        assert_eq!(
            RowAddrMask::from_block(partial_max)
                .iter_selected_runs_in_range((u64::MAX - 15)..=u64::MAX)
                .collect::<Vec<_>>(),
            vec![(u64::MAX - 15)..=(u64::MAX - 10)]
        );

        // Unbounded range on all_rows yields the full u64 domain without overflow.
        assert_eq!(
            RowAddrMask::all_rows()
                .iter_selected_runs_in_range(..)
                .collect::<Vec<_>>(),
            vec![0..=u64::MAX]
        );
    }

    fn collect_via_for_each(
        mask: &RowAddrMask,
        range: impl RangeBounds<u64>,
    ) -> Vec<RangeInclusive<u64>> {
        let mut out = Vec::new();
        mask.iter_selected_runs_in_range(range)
            .for_each(|r| out.push(r));
        out
    }

    #[test]
    fn test_short_first_run_followed_by_huge_contiguous_run() {
        // Low overall density (~10%) starts in Values mode; the second run must
        // transition to Ranges mode rather than unfolding 10M ids one by one.
        let mut bm = RoaringBitmap::new();
        bm.insert(0);
        bm.insert_range(65_536..10_065_536);
        bm.optimize();

        let mut map = RowAddrTreeMap::new();
        map.insert_bitmap(0, bm);

        let allow = RowAddrMask::from_allowed(map.clone());
        let expected_allow = vec![0..=0, 65_536..=10_065_535];
        assert_eq!(
            allow
                .iter_selected_runs_in_range(0..100_000_000)
                .collect::<Vec<_>>(),
            expected_allow
        );
        assert_eq!(collect_via_for_each(&allow, 0..100_000_000), expected_allow);

        let block = RowAddrMask::from_block(map);
        let expected_block = vec![1..=65_535, 10_065_536..=99_999_999];
        assert_eq!(
            block
                .iter_selected_runs_in_range(0..100_000_000)
                .collect::<Vec<_>>(),
            expected_block
        );
        assert_eq!(collect_via_for_each(&block, 0..100_000_000), expected_block);
    }

    #[test]
    fn test_roaring_container_types_array_bitmap_run() {
        // Container 0: isolated sparse values (stays Array container after optimize)
        // Container 1: dense alternating values (Bitset container)
        // Container 2: contiguous run with one gap (Run container after optimize)
        let mut bm = RoaringBitmap::new();
        for v in [10u32, 100, 1_000, 10_000, 65_535] {
            bm.insert(v);
        }
        for v in (65_536u32..131_072).step_by(2) {
            bm.insert(v);
        }
        bm.insert_range(131_072..196_608);
        bm.remove(150_000);
        bm.optimize();

        let stats = bm.statistics();
        assert_eq!(stats.n_array_containers, 1);
        assert_eq!(stats.n_bitset_containers, 1);
        assert_eq!(stats.n_run_containers, 1);

        let mut map = RowAddrTreeMap::new();
        map.insert_bitmap(0, bm);
        for mask in [
            RowAddrMask::from_allowed(map.clone()),
            RowAddrMask::from_block(map),
        ] {
            for &(lo, hi) in &[
                (0u64, 1_100u64),
                (9_990, 10_010),
                (65_530, 65_550),
                (131_060, 131_090),
                (149_995, 150_005),
                (196_600, 196_620),
            ] {
                let expected = oracle_selected_runs(&mask, lo, hi);
                let actual: Vec<_> = mask.iter_selected_runs_in_range(lo..=hi).collect();
                assert_runs_valid(&actual, lo, hi);
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn test_advance_to_across_fragments_and_pending() {
        let mut map = RowAddrTreeMap::new();
        map.insert_fragment(0);
        map.insert_fragment(1);
        // Fragment 2 starts with a >= 8-element run after a gap, followed by
        // more runs, exercising both `pending` and `queued` advance_to paths.
        map.insert_range(((2_u64 << 32) + 10)..=((2_u64 << 32) + 20));
        map.insert_range(((2_u64 << 32) + 30)..=((2_u64 << 32) + 35));
        map.insert((2_u64 << 32) + 50);
        map.insert_fragment(4);
        map.insert((5_u64 << 32) | 5);

        let lo = (1_u64 << 32) - 4;
        let hi = (5_u64 << 32) + 10;

        for mask in [
            RowAddrMask::from_allowed(map.clone()),
            RowAddrMask::from_block(map),
        ] {
            let full_runs: Vec<_> = mask.iter_selected_runs_in_range(lo..=hi).collect();
            assert_runs_valid(&full_runs, lo, hi);

            let seek_targets = [
                lo,
                (1_u64 << 32) + 50,
                (2_u64 << 32) + 5,
                (2_u64 << 32) + 15,
                (2_u64 << 32) + 25,
                (2_u64 << 32) + 32,
                (2_u64 << 32) + 50,
                (3_u64 << 32) + 100,
                (4_u64 << 32) + 10,
                (5_u64 << 32) + 5,
                hi,
                hi + 1,
            ];

            for &t1 in &seek_targets {
                for skip_count in [0usize, 1, 2] {
                    let mut it = mask.iter_selected_runs_in_range(lo..=hi);
                    let mut baseline = mask.iter_selected_runs_in_range(lo..=hi);
                    for _ in 0..skip_count {
                        let _ = it.next();
                        let _ = baseline.next();
                    }
                    let expected: Vec<_> = baseline
                        .filter_map(|r| (*r.end() >= t1).then(|| (*r.start()).max(t1)..=*r.end()))
                        .collect();
                    it.advance_to(t1);
                    it.advance_to(t1.saturating_sub(10));
                    let actual: Vec<_> = it.collect();
                    assert_eq!(actual, expected, "skip={skip_count} target={t1}");
                }
            }
        }
    }

    #[test]
    fn test_randomized_oracle_allow_block_combined_and_advance() {
        let mut rng = TestRng(0xCAFE_BABE_1234_5678);
        let boundary = 1_u64 << 32;
        let base_windows = [
            (0_u64, 128_u64),
            (boundary - 64, boundary + 64),
            ((2_u64 << 32) - 40, (2_u64 << 32) + 40),
            (u64::MAX - 100, u64::MAX),
        ];

        for (window_lo, window_hi) in base_windows {
            let span = window_hi - window_lo + 1;
            for _ in 0..25 {
                let build_map = |rng: &mut TestRng| {
                    let mut map = RowAddrTreeMap::new();
                    let lo_frag = (window_lo >> 32) as u32;
                    let hi_frag = (window_hi >> 32) as u32;
                    for frag in lo_frag..=hi_frag {
                        match rng.below(5) {
                            0 => {}
                            1 => map.insert_fragment(frag),
                            _ => {
                                let frag_start = (u64::from(frag) << 32).max(window_lo);
                                let frag_end =
                                    ((u64::from(frag) << 32) | u32::MAX as u64).min(window_hi);
                                let fspan = frag_end - frag_start + 1;
                                let count = rng.below(fspan.min(40) + 1);
                                for _ in 0..count {
                                    let a = frag_start + rng.below(fspan);
                                    let len = rng.below(12);
                                    let b = a.saturating_add(len).min(frag_end);
                                    map.insert_range(a..=b);
                                }
                            }
                        }
                    }
                    map
                };

                let map_a = build_map(&mut rng);
                let map_b = build_map(&mut rng);
                let masks = [
                    RowAddrMask::from_allowed(map_a.clone()),
                    RowAddrMask::from_block(map_a.clone()),
                    RowAddrMask::from_allowed(map_a.clone()).also_block(map_b.clone()),
                    RowAddrMask::from_block(map_a).also_allow(map_b),
                ];

                let q_lo = window_lo + rng.below(span);
                let q_hi = q_lo + rng.below(window_hi - q_lo + 1);

                for mask in &masks {
                    let expected = oracle_selected_runs(mask, q_lo, q_hi);
                    let actual: Vec<_> = mask.iter_selected_runs_in_range(q_lo..=q_hi).collect();
                    assert_runs_valid(&actual, q_lo, q_hi);
                    assert_eq!(actual, expected, "iter q={q_lo}..={q_hi}");
                    assert_eq!(
                        collect_via_for_each(mask, q_lo..=q_hi),
                        expected,
                        "for_each q={q_lo}..={q_hi}"
                    );

                    // Exercise partial consumption via `next()` followed by `for_each()`.
                    let mut it_for_each = mask.iter_selected_runs_in_range(q_lo..=q_hi);
                    let first = it_for_each.next();
                    let mut got_after_first = Vec::new();
                    if let Some(r) = first {
                        got_after_first.push(r);
                    }
                    it_for_each.for_each(|r| got_after_first.push(r));
                    assert_eq!(got_after_first, expected, "next+for_each q={q_lo}..={q_hi}");

                    // Exercise multi-step advance_to against the oracle.
                    let mut it = mask.iter_selected_runs_in_range(q_lo..=q_hi);
                    let mut cursor = q_lo;
                    for _ in 0..4 {
                        let jump = rng.below((q_hi - cursor).min(30) + 1);
                        cursor = cursor.saturating_add(jump);
                        it.advance_to(cursor);
                        let expected_next =
                            oracle_selected_runs(mask, cursor, q_hi).into_iter().next();
                        let got = it.next();
                        assert_eq!(got, expected_next, "advance cursor={cursor}");
                        match got {
                            Some(r) if *r.end() < q_hi => cursor = *r.end() + 1,
                            _ => break,
                        }
                    }
                }
            }
        }
    }
}
