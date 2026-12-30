// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compact reverse lookup (`row address -> DocId`) for partitioned FTS documents.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::Arc;

use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_select::{RowAddrMask, RowAddrSelection, RowAddrTreeMap};
use roaring::RoaringBitmap;

use super::compact::{
    CompactRowAddresses, FragmentSpan, MAX_COMPACT_RUNS, MAX_OVERLAPPING_LOOKUP_RUNS,
};
use super::{
    DocId, DocVisibility, ResidentAddressProjection, RowAddressProjectionOrderError,
    count_row_id_runs,
};

#[inline]
fn gallop_partition_point<T>(slice: &[T], mut pred: impl FnMut(&T) -> bool) -> usize {
    let len = slice.len();
    if len == 0 || !pred(&slice[0]) {
        return 0;
    }
    let mut prev = 0usize;
    let mut step = 1usize;
    let mut hi = 1usize;
    while hi < len && pred(&slice[hi]) {
        prev = hi;
        step = step.saturating_mul(2);
        hi = prev.saturating_add(step);
    }
    let start = prev + 1;
    let end = hi.min(len);
    start + slice[start..end].partition_point(pred)
}

#[inline]
fn fragment_doc_range_in_monotonic_run(
    spans: &[FragmentSpan],
    run_start: u32,
    run_end: u32,
    target_frag: u32,
) -> Range<u32> {
    if run_start >= run_end || spans.is_empty() {
        return 0..0;
    }
    let first_span = spans.partition_point(|s| s.doc_start + s.doc_len <= run_start);
    if first_span >= spans.len() || spans[first_span].doc_start >= run_end {
        return 0..0;
    }
    let after_last_span =
        first_span + spans[first_span..].partition_point(|s| s.doc_start < run_end);
    let run_spans = &spans[first_span..after_last_span];
    let lo_s = run_spans.partition_point(|s| s.fragment_id < target_frag);
    if lo_s >= run_spans.len() || run_spans[lo_s].fragment_id != target_frag {
        return 0..0;
    }
    let mut hi_s = lo_s + 1;
    while hi_s < run_spans.len() && run_spans[hi_s].fragment_id == target_frag {
        hi_s += 1;
    }
    let doc_lo = run_spans[lo_s].doc_start.max(run_start);
    let doc_hi = (run_spans[hi_s - 1].doc_start + run_spans[hi_s - 1].doc_len).min(run_end);
    if doc_lo < doc_hi {
        doc_lo..doc_hi
    } else {
        0..0
    }
}

#[inline]
fn next_live_doc(live: &RoaringBitmap, from: u32, end_excl: u32) -> Option<u32> {
    if from >= end_excl {
        return None;
    }
    if live.contains(from) {
        return Some(from);
    }
    let mut iter = live.iter();
    iter.advance_to(from);
    iter.next().filter(|&doc_id| doc_id < end_excl)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::scalar::inverted) struct AddressLookupRun {
    pub(super) start_doc_id: u32,
    pub(super) end_doc_id: u32,
    pub(super) min_addr: u64,
    pub(super) max_addr: u64,
    pub(super) all_live: bool,
    pub(super) all_slots_monotonic: bool,
    pub(super) unit_stride: bool,
}

// Guarantees `(live_len / 16) * size_of::<AddressLookupRun>() <= 2 * live_len <= 4 * live_len`
// so `AddressDocIdLookup::build` never exceeds the `4 * live_len` byte reverse-lookup reservation.
const _: () = assert!(std::mem::size_of::<AddressLookupRun>() <= 32);

#[inline]
fn collect_live_doc_ids(
    sparse_live: Option<&RoaringBitmap>,
    total_len: usize,
    live_len: usize,
) -> Vec<u32> {
    let mut doc_ids = Vec::with_capacity(live_len);
    match sparse_live {
        Some(live_docs) => doc_ids.extend(live_docs.iter()),
        None => doc_ids.extend(0..total_len as u32),
    }
    doc_ids
}

#[inline]
fn push_bounded_run(
    runs: &mut Vec<AddressLookupRun>,
    run_cap: usize,
    run: AddressLookupRun,
) -> bool {
    if runs.len() >= run_cap {
        return false;
    }
    if runs.len() == runs.capacity() {
        let next_cap = runs.capacity().saturating_mul(2).max(1).min(run_cap);
        runs.reserve_exact(next_cap - runs.len());
    }
    runs.push(run);
    true
}

impl AddressLookupRun {
    fn check_slots_monotonic(
        projection: &ResidentAddressProjection,
        start_doc_id: u32,
        end_doc_id: u32,
        all_live: bool,
    ) -> bool {
        if all_live || end_doc_id <= start_doc_id.saturating_add(1) {
            return true;
        }
        projection
            .compact_addresses()
            .check_range_monotonic(start_doc_id, end_doc_id)
    }

    fn doc_id_range_for_addresses(
        &self,
        projection: &ResidentAddressProjection,
        start: u64,
        end: u64,
    ) -> Range<u32> {
        if start > end
            || end < self.min_addr
            || start > self.max_addr
            || self.start_doc_id >= self.end_doc_id
        {
            return 0..0;
        }
        if self.unit_stride {
            let clamped_start = start.max(self.min_addr);
            let clamped_end = end.min(self.max_addr);
            let first = self.start_doc_id + (clamped_start - self.min_addr) as u32;
            let after_last = self.start_doc_id + (clamped_end - self.min_addr) as u32 + 1;
            return first..after_last;
        }
        if self.all_live || self.all_slots_monotonic {
            match projection.compact_addresses() {
                CompactRowAddresses::FragmentOffsets { spans, offsets }
                    if (start >> 32) == (end >> 32) =>
                {
                    let frag_range = fragment_doc_range_in_monotonic_run(
                        spans,
                        self.start_doc_id,
                        self.end_doc_id,
                        (start >> 32) as u32,
                    );
                    if frag_range.is_empty() {
                        return 0..0;
                    }
                    let slice = &offsets[frag_range.start as usize..frag_range.end as usize];
                    let start_off = start as u32;
                    let end_off = end as u32;
                    let lo = if start_off <= slice[0] {
                        0
                    } else {
                        slice.partition_point(|&off| off < start_off)
                    };
                    if lo >= slice.len() {
                        return 0..0;
                    }
                    if start_off == end_off {
                        if slice[lo] != start_off {
                            return 0..0;
                        }
                        let mut hi = lo + 1;
                        while hi < slice.len() && slice[hi] == start_off {
                            hi += 1;
                        }
                        return (frag_range.start + lo as u32)..(frag_range.start + hi as u32);
                    }
                    let hi = if end_off >= slice[slice.len() - 1] {
                        slice.len()
                    } else {
                        lo + slice[lo..].partition_point(|&off| off <= end_off)
                    };
                    return (frag_range.start + lo as u32)..(frag_range.start + hi as u32);
                }
                CompactRowAddresses::FragmentOffsets { spans, offsets } => {
                    let first_span =
                        spans.partition_point(|s| s.doc_start + s.doc_len <= self.start_doc_id);
                    if first_span >= spans.len() || spans[first_span].doc_start >= self.end_doc_id {
                        return 0..0;
                    }
                    let after_last_span = first_span
                        + spans[first_span..].partition_point(|s| s.doc_start < self.end_doc_id);
                    let run_spans = &spans[first_span..after_last_span];
                    let start_frag = (start >> 32) as u32;
                    let end_frag = (end >> 32) as u32;
                    let lo_s = run_spans.partition_point(|s| s.fragment_id < start_frag);
                    if lo_s >= run_spans.len() {
                        return 0..0;
                    }
                    let first = if run_spans[lo_s].fragment_id > start_frag {
                        run_spans[lo_s].doc_start.max(self.start_doc_id)
                    } else {
                        let mut s_end = lo_s + 1;
                        while s_end < run_spans.len() && run_spans[s_end].fragment_id == start_frag
                        {
                            s_end += 1;
                        }
                        let doc_lo = run_spans[lo_s].doc_start.max(self.start_doc_id);
                        let doc_hi = (run_spans[s_end - 1].doc_start
                            + run_spans[s_end - 1].doc_len)
                            .min(self.end_doc_id);
                        let slice = &offsets[doc_lo as usize..doc_hi as usize];
                        doc_lo + slice.partition_point(|&off| off < start as u32) as u32
                    };
                    let hi_s = run_spans.partition_point(|s| s.fragment_id <= end_frag);
                    if hi_s == 0 {
                        return 0..0;
                    }
                    let after_last = if run_spans[hi_s - 1].fragment_id < end_frag {
                        (run_spans[hi_s - 1].doc_start + run_spans[hi_s - 1].doc_len)
                            .min(self.end_doc_id)
                    } else {
                        let mut s_start = hi_s - 1;
                        while s_start > 0 && run_spans[s_start - 1].fragment_id == end_frag {
                            s_start -= 1;
                        }
                        let doc_lo = run_spans[s_start].doc_start.max(self.start_doc_id);
                        let doc_hi = (run_spans[hi_s - 1].doc_start + run_spans[hi_s - 1].doc_len)
                            .min(self.end_doc_id);
                        let slice = &offsets[doc_lo as usize..doc_hi as usize];
                        doc_lo + slice.partition_point(|&off| off <= end as u32) as u32
                    };
                    return if first < after_last {
                        first..after_last
                    } else {
                        0..0
                    };
                }
                CompactRowAddresses::Raw(array) => {
                    let slice =
                        &array.values()[self.start_doc_id as usize..self.end_doc_id as usize];
                    let lo = if start <= self.min_addr {
                        0
                    } else {
                        slice.partition_point(|&addr| addr < start)
                    };
                    if lo >= slice.len() {
                        return 0..0;
                    }
                    if start == end {
                        if slice[lo] != start {
                            return 0..0;
                        }
                        let mut hi = lo + 1;
                        while hi < slice.len() && slice[hi] == start {
                            hi += 1;
                        }
                        return (self.start_doc_id + lo as u32)..(self.start_doc_id + hi as u32);
                    }
                    let hi = if end >= self.max_addr {
                        slice.len()
                    } else {
                        lo + slice[lo..].partition_point(|&addr| addr <= end)
                    };
                    return (self.start_doc_id + lo as u32)..(self.start_doc_id + hi as u32);
                }
                _ => {}
            }
            let first = if start <= self.min_addr {
                self.start_doc_id
            } else {
                let mut l = self.start_doc_id;
                let mut r = self.end_doc_id;
                while l < r {
                    let m = l + (r - l) / 2;
                    if projection.stored_address(m as usize) < start {
                        l = m + 1;
                    } else {
                        r = m;
                    }
                }
                l
            };
            if first >= self.end_doc_id {
                return 0..0;
            }
            if start == end {
                if projection.stored_address(first as usize) != start {
                    return 0..0;
                }
                let mut last = first + 1;
                while last < self.end_doc_id && projection.stored_address(last as usize) == start {
                    last += 1;
                }
                return first..last;
            }
            let after_last = if end >= self.max_addr {
                self.end_doc_id
            } else {
                let mut l = first;
                let mut r = self.end_doc_id;
                while l < r {
                    let m = l + (r - l) / 2;
                    if projection.stored_address(m as usize) <= end {
                        l = m + 1;
                    } else {
                        r = m;
                    }
                }
                l
            };
            return first..after_last;
        }

        // Sparse run with non-monotonic dead-slot fills: binary-search over
        // `doc_id` using `contains`/`advance_to` (O(log N * log containers),
        // zero `RoaringBitmap::select()` or `len()` scans).
        let live = projection
            .projection
            .live_docs
            .as_deref()
            .expect("sparse AddressLookupRun requires live_docs");
        let first = if start <= self.min_addr {
            self.start_doc_id
        } else {
            let mut l = self.start_doc_id;
            let mut r = self.end_doc_id;
            let mut ans = self.end_doc_id;
            while l < r {
                let m = l + (r - l) / 2;
                match next_live_doc(live, m, r) {
                    Some(d) => {
                        if projection.stored_address(d as usize) < start {
                            l = d + 1;
                        } else {
                            ans = d;
                            r = m;
                        }
                    }
                    None => {
                        r = m;
                    }
                }
            }
            ans
        };
        if first >= self.end_doc_id {
            return 0..0;
        }
        if start == end {
            if projection.stored_address(first as usize) != start {
                return 0..0;
            }
            let mut last = first + 1;
            if last < self.end_doc_id {
                let mut iter = live.iter();
                iter.advance_to(last);
                for doc_id in iter {
                    if doc_id >= self.end_doc_id
                        || projection.stored_address(doc_id as usize) != start
                    {
                        break;
                    }
                    last = doc_id + 1;
                }
            }
            return first..last;
        }
        let after_last = if end >= self.max_addr {
            self.end_doc_id
        } else {
            let mut l = first;
            let mut r = self.end_doc_id;
            let mut ans = self.end_doc_id;
            while l < r {
                let m = l + (r - l) / 2;
                match next_live_doc(live, m, r) {
                    Some(d) => {
                        if projection.stored_address(d as usize) <= end {
                            l = d + 1;
                        } else {
                            ans = d;
                            r = m;
                        }
                    }
                    None => {
                        r = m;
                    }
                }
            }
            ans
        };
        first..after_last
    }

    fn for_each_live_in_range(
        &self,
        projection: &ResidentAddressProjection,
        start: u64,
        end: u64,
        mut visit: impl FnMut(u32),
    ) {
        let range = self.doc_id_range_for_addresses(projection, start, end);
        if range.is_empty() {
            return;
        }
        if self.all_live {
            for doc_id in range {
                visit(doc_id);
            }
        } else {
            let live = projection
                .projection
                .live_docs
                .as_deref()
                .expect("sparse AddressLookupRun requires live_docs");
            if range.end - range.start == 1 {
                if live.contains(range.start) {
                    visit(range.start);
                }
            } else {
                for doc_id in live.range(range) {
                    visit(doc_id);
                }
            }
        }
    }

    fn insert_raw_range(
        &self,
        projection: &ResidentAddressProjection,
        start: u64,
        end: u64,
        selected: &mut RoaringBitmap,
    ) {
        let range = self.doc_id_range_for_addresses(projection, start, end);
        if !range.is_empty() {
            selected.insert_range(range);
        }
    }

    fn insert_fragment_partial(
        &self,
        projection: &ResidentAddressProjection,
        fragment_id: u32,
        filter_offsets: &RoaringBitmap,
        selected: &mut RoaringBitmap,
    ) {
        let mut iter = filter_offsets.iter();
        let mut current_range = iter.next_range();
        self.insert_fragment_partial_from_cursor(
            projection,
            fragment_id,
            &mut iter,
            &mut current_range,
            selected,
        );
    }

    fn insert_fragment_partial_from_cursor(
        &self,
        projection: &ResidentAddressProjection,
        fragment_id: u32,
        iter: &mut roaring::bitmap::Iter<'_>,
        current_range: &mut Option<std::ops::RangeInclusive<u32>>,
        selected: &mut RoaringBitmap,
    ) {
        let frag_start = u64::from(RowAddress::new_from_parts(fragment_id, 0));
        let frag_end = u64::from(RowAddress::new_from_parts(fragment_id, u32::MAX));
        if frag_end < self.min_addr
            || frag_start > self.max_addr
            || self.start_doc_id >= self.end_doc_id
        {
            return;
        }
        let run_lo_off = if self.min_addr > frag_start {
            (self.min_addr - frag_start) as u32
        } else {
            0
        };
        let run_hi_off = if self.max_addr < frag_end {
            (self.max_addr - frag_start) as u32
        } else {
            u32::MAX
        };
        while let Some(range) = current_range.as_ref() {
            if *range.end() < run_lo_off {
                *current_range = iter.next_range();
            } else {
                break;
            }
        }
        if current_range
            .as_ref()
            .is_none_or(|range| *range.start() > run_hi_off)
        {
            return;
        }

        // Advance `current_range` past the portion handled by this run `[run_lo_off, run_hi_off]`.
        // If `range.end() > run_hi_off`, trim `current_range` to `(run_hi_off + 1)..=*range.end()`
        // and return `false` so the caller keeps the tail for the next disjoint run.
        let advance_or_trim = |iter: &mut roaring::bitmap::Iter<'_>,
                               current_range: &mut Option<std::ops::RangeInclusive<u32>>,
                               raw_end: u32|
         -> bool {
            if raw_end <= run_hi_off {
                *current_range = iter.next_range();
                true
            } else {
                *current_range = Some((run_hi_off + 1)..=raw_end);
                false
            }
        };

        if self.unit_stride {
            while let Some(range) = current_range.clone() {
                let raw_start = *range.start();
                let raw_end = *range.end();
                if raw_start > run_hi_off {
                    break;
                }
                let clamped_start = u64::from(RowAddress::new_from_parts(
                    fragment_id,
                    raw_start.max(run_lo_off),
                ));
                let clamped_end = u64::from(RowAddress::new_from_parts(
                    fragment_id,
                    raw_end.min(run_hi_off),
                ));
                let first = self.start_doc_id + (clamped_start - self.min_addr) as u32;
                let after_last = self.start_doc_id + (clamped_end - self.min_addr) as u32 + 1;
                selected.insert_range(first..after_last);
                if !advance_or_trim(iter, current_range, raw_end) {
                    break;
                }
            }
            return;
        }
        if self.all_live || self.all_slots_monotonic {
            match projection.compact_addresses() {
                CompactRowAddresses::FragmentOffsets { spans, offsets } => {
                    let frag_range = fragment_doc_range_in_monotonic_run(
                        spans,
                        self.start_doc_id,
                        self.end_doc_id,
                        fragment_id,
                    );
                    if frag_range.is_empty() {
                        return;
                    }
                    let slice = &offsets[frag_range.start as usize..frag_range.end as usize];
                    let mut cursor = 0usize;
                    while let Some(range) = current_range.clone() {
                        let raw_start = *range.start();
                        let raw_end = *range.end();
                        if raw_start > run_hi_off {
                            break;
                        }
                        let r_start = raw_start.max(run_lo_off);
                        let r_end = raw_end.min(run_hi_off);
                        let lo =
                            cursor + gallop_partition_point(&slice[cursor..], |&off| off < r_start);
                        if lo >= slice.len() {
                            break;
                        }
                        if slice[lo] <= r_end {
                            let hi = lo + gallop_partition_point(&slice[lo..], |&off| off <= r_end);
                            if lo < hi {
                                selected.insert_range(
                                    (frag_range.start + lo as u32)..(frag_range.start + hi as u32),
                                );
                            }
                            cursor = hi;
                        } else {
                            cursor = lo;
                        }
                        if !advance_or_trim(iter, current_range, raw_end) {
                            break;
                        }
                        if cursor >= slice.len() {
                            break;
                        }
                    }
                    return;
                }
                CompactRowAddresses::Raw(array) => {
                    let frag_range =
                        self.doc_id_range_for_addresses(projection, frag_start, frag_end);
                    if frag_range.is_empty() {
                        return;
                    }
                    let slice = &array.values()[frag_range.start as usize..frag_range.end as usize];
                    let mut cursor = 0usize;
                    while let Some(range) = current_range.clone() {
                        let raw_start = *range.start();
                        let raw_end = *range.end();
                        if raw_start > run_hi_off {
                            break;
                        }
                        let start = u64::from(RowAddress::new_from_parts(
                            fragment_id,
                            raw_start.max(run_lo_off),
                        ));
                        let end = u64::from(RowAddress::new_from_parts(
                            fragment_id,
                            raw_end.min(run_hi_off),
                        ));
                        let lo =
                            cursor + gallop_partition_point(&slice[cursor..], |&addr| addr < start);
                        if lo >= slice.len() {
                            break;
                        }
                        if slice[lo] <= end {
                            let hi = lo + gallop_partition_point(&slice[lo..], |&addr| addr <= end);
                            if lo < hi {
                                selected.insert_range(
                                    (frag_range.start + lo as u32)..(frag_range.start + hi as u32),
                                );
                            }
                            cursor = hi;
                        } else {
                            cursor = lo;
                        }
                        if !advance_or_trim(iter, current_range, raw_end) {
                            break;
                        }
                        if cursor >= slice.len() {
                            break;
                        }
                    }
                    return;
                }
                _ => {}
            }
        }
        while let Some(range) = current_range.clone() {
            let raw_start = *range.start();
            let raw_end = *range.end();
            if raw_start > run_hi_off {
                break;
            }
            let start = u64::from(RowAddress::new_from_parts(
                fragment_id,
                raw_start.max(run_lo_off),
            ));
            let end = u64::from(RowAddress::new_from_parts(
                fragment_id,
                raw_end.min(run_hi_off),
            ));
            self.insert_raw_range(projection, start, end, selected);
            if !advance_or_trim(iter, current_range, raw_end) {
                break;
            }
        }
    }

    fn distinct_row_count(&self, projection: &ResidentAddressProjection) -> usize {
        if self.start_doc_id >= self.end_doc_id {
            return 0;
        }
        if self.unit_stride {
            return if self.all_live {
                (self.end_doc_id - self.start_doc_id) as usize
            } else {
                let live = projection
                    .projection
                    .live_docs
                    .as_deref()
                    .expect("sparse AddressLookupRun requires live_docs");
                live.range_cardinality(self.start_doc_id..self.end_doc_id) as usize
            };
        }
        let sparse_live = if self.all_live {
            None
        } else {
            Some(
                projection
                    .projection
                    .live_docs
                    .as_deref()
                    .expect("sparse AddressLookupRun requires live_docs"),
            )
        };
        match projection.compact_addresses() {
            CompactRowAddresses::FragmentOffsets { offsets, .. }
                if (self.min_addr >> 32) == (self.max_addr >> 32) =>
            {
                let mut distinct = 0usize;
                let mut prev: Option<u32> = None;
                match sparse_live {
                    None => {
                        for &off in &offsets[self.start_doc_id as usize..self.end_doc_id as usize] {
                            if prev != Some(off) {
                                distinct += 1;
                                prev = Some(off);
                            }
                        }
                    }
                    Some(live) => {
                        for d in live.range(self.start_doc_id..self.end_doc_id) {
                            let off = offsets[d as usize];
                            if prev != Some(off) {
                                distinct += 1;
                                prev = Some(off);
                            }
                        }
                    }
                }
                distinct
            }
            CompactRowAddresses::Raw(array) => {
                let values = array.values();
                match sparse_live {
                    None => count_row_id_runs(
                        values[self.start_doc_id as usize..self.end_doc_id as usize]
                            .iter()
                            .copied(),
                    ),
                    Some(live) => count_row_id_runs(
                        live.range(self.start_doc_id..self.end_doc_id)
                            .map(|d| values[d as usize]),
                    ),
                }
            }
            _ => {
                let mut hint = 0usize;
                match sparse_live {
                    None => count_row_id_runs(
                        (self.start_doc_id..self.end_doc_id)
                            .map(|d| projection.stored_address_with_hint(d as usize, &mut hint)),
                    ),
                    Some(live) => count_row_id_runs(
                        live.range(self.start_doc_id..self.end_doc_id)
                            .map(|d| projection.stored_address_with_hint(d as usize, &mut hint)),
                    ),
                }
            }
        }
    }

    fn iter_live_at<'a>(
        &self,
        projection: &'a ResidentAddressProjection,
        address: u64,
    ) -> AddressDocIdsIter<'a> {
        let range = self.doc_id_range_for_addresses(projection, address, address);
        if range.is_empty() {
            return AddressDocIdsIter::Empty;
        }
        if self.all_live {
            AddressDocIdsIter::DenseRange(range)
        } else {
            let live = projection
                .projection
                .live_docs
                .as_deref()
                .expect("sparse AddressLookupRun requires live_docs");
            if range.end - range.start == 1 {
                if live.contains(range.start) {
                    AddressDocIdsIter::DenseRange(range)
                } else {
                    AddressDocIdsIter::Empty
                }
            } else {
                AddressDocIdsIter::SparseRange(live.range(range))
            }
        }
    }
}

/// Iterator over live `DocId`s matching a single row address.
pub(super) enum AddressDocIdsIter<'a> {
    Empty,
    DenseRange(Range<u32>),
    SparseRange(roaring::bitmap::Iter<'a>),
    Slice { slice: &'a [u32], index: usize },
    Collected(std::vec::IntoIter<u32>),
}

impl Iterator for AddressDocIdsIter<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::DenseRange(range) => range.next(),
            Self::SparseRange(iter) => iter.next(),
            Self::Slice { slice, index } => {
                if *index < slice.len() {
                    let doc_id = slice[*index];
                    *index += 1;
                    Some(doc_id)
                } else {
                    None
                }
            }
            Self::Collected(iter) => iter.next(),
        }
    }
}

/// A compact address-sorted view of the live DocIds in a projection.
///
/// Ordered, remapped-monotonic, disjoint-run, and low-fanout parallel-built
/// (`<= 16` overlapping runs) partitions avoid allocating a `4N` permutation.
/// Arbitrary permutations fall back to `Sorted(Box<[u32]>)`.
#[derive(Debug)]
pub(in crate::scalar::inverted) enum AddressDocIdLookup {
    Identity,
    MonotonicLive(Option<AddressLookupRun>),
    DisjointRuns(Box<[AddressLookupRun]>),
    OverlappingRuns(Box<[AddressLookupRun]>),
    Sorted(Box<[u32]>),
}

impl DeepSizeOf for AddressDocIdLookup {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Identity | Self::MonotonicLive(_) => 0,
            Self::DisjointRuns(runs) | Self::OverlappingRuns(runs) => {
                std::mem::size_of_val(runs.as_ref())
            }
            Self::Sorted(doc_ids) => std::mem::size_of_val(doc_ids.as_ref()),
        }
    }
}

impl AddressDocIdLookup {
    pub(super) fn build(projection: &ResidentAddressProjection) -> Self {
        const GAP_SPLIT_THRESHOLD: u64 = 64;
        let live_len = projection.live_len();
        let sparse_live = projection
            .projection
            .live_docs
            .as_deref()
            .filter(|live| live.len() as usize != projection.len());
        if live_len == 0 {
            return if sparse_live.is_some() {
                Self::MonotonicLive(None)
            } else {
                Self::Identity
            };
        }

        let max_runs = (live_len / 16).min(MAX_COMPACT_RUNS);
        let addresses = projection.compact_addresses();
        match addresses {
            CompactRowAddresses::Empty => return Self::Identity,
            CompactRowAddresses::SingleRun { base, .. } => {
                let Some(live) = sparse_live else {
                    return Self::Identity;
                };
                if let (Some(first), Some(last)) = (live.min(), live.max())
                    && let Some(end_doc_id) = last.checked_add(1)
                {
                    let all_live = live.len() == u64::from(end_doc_id - first);
                    return Self::MonotonicLive(Some(AddressLookupRun {
                        start_doc_id: first,
                        end_doc_id,
                        min_addr: *base + u64::from(first),
                        max_addr: *base + u64::from(last),
                        all_live,
                        all_slots_monotonic: true,
                        unit_stride: true,
                    }));
                }
            }
            CompactRowAddresses::ContiguousRuns { runs, .. } => {
                let globally_monotonic = runs
                    .windows(2)
                    .all(|w| w[0].addr_start + u64::from(w[0].doc_len - 1) <= w[1].addr_start);
                if globally_monotonic {
                    let Some(live) = sparse_live else {
                        return Self::Identity;
                    };
                    if let (Some(first), Some(last)) = (live.min(), live.max())
                        && let Some(end_doc_id) = last.checked_add(1)
                    {
                        let all_live = live.len() == u64::from(end_doc_id - first);
                        return Self::MonotonicLive(Some(AddressLookupRun {
                            start_doc_id: first,
                            end_doc_id,
                            min_addr: addresses.value(first as usize),
                            max_addr: addresses.value(last as usize),
                            all_live,
                            all_slots_monotonic: true,
                            unit_stride: false,
                        }));
                    }
                } else if max_runs > 0 {
                    let mut lookup_runs = Vec::with_capacity(runs.len().min(max_runs));
                    let mut exceeded = false;
                    for run in runs.iter() {
                        let start = run.doc_start;
                        let last_slot = start + (run.doc_len - 1);
                        let (first, last, all_live) = match sparse_live {
                            None => (start, last_slot, true),
                            Some(live) => {
                                let Some(first) = live.range(start..=last_slot).next() else {
                                    continue;
                                };
                                let last =
                                    live.range(start..=last_slot).next_back().unwrap_or(first);
                                let Some(end_excl) = last.checked_add(1) else {
                                    exceeded = true;
                                    break;
                                };
                                let all_live = live.range_cardinality(first..end_excl)
                                    == u64::from(end_excl - first);
                                (first, last, all_live)
                            }
                        };
                        let Some(end_doc_id) = last.checked_add(1) else {
                            exceeded = true;
                            break;
                        };
                        if !push_bounded_run(
                            &mut lookup_runs,
                            max_runs,
                            AddressLookupRun {
                                start_doc_id: first,
                                end_doc_id,
                                min_addr: run.addr_start + u64::from(first - start),
                                max_addr: run.addr_start + u64::from(last - start),
                                all_live,
                                all_slots_monotonic: true,
                                unit_stride: true,
                            },
                        ) {
                            exceeded = true;
                            break;
                        }
                    }
                    if !exceeded && !lookup_runs.is_empty() {
                        lookup_runs
                            .sort_unstable_by_key(|r| (r.min_addr, r.max_addr, r.start_doc_id));
                        if lookup_runs
                            .windows(2)
                            .all(|pair| pair[0].max_addr < pair[1].min_addr)
                        {
                            return Self::DisjointRuns(lookup_runs.into_boxed_slice());
                        }
                        if lookup_runs.len() <= MAX_OVERLAPPING_LOOKUP_RUNS {
                            return Self::OverlappingRuns(lookup_runs.into_boxed_slice());
                        }
                    }
                    // Free run metadata before allocating the `4 * live_len` permutation
                    // so peak build memory stays strictly `<= 4 * live_len` bytes.
                    drop(lookup_runs);
                    let mut doc_ids = collect_live_doc_ids(sparse_live, projection.len(), live_len);
                    doc_ids.sort_unstable_by_key(|&doc_id| {
                        (projection.stored_address(doc_id as usize), doc_id)
                    });
                    return Self::Sorted(doc_ids.into_boxed_slice());
                } else {
                    let mut doc_ids = collect_live_doc_ids(sparse_live, projection.len(), live_len);
                    doc_ids.sort_unstable_by_key(|&doc_id| {
                        (projection.stored_address(doc_id as usize), doc_id)
                    });
                    return Self::Sorted(doc_ids.into_boxed_slice());
                }
            }
            CompactRowAddresses::FragmentOffsets { .. } | CompactRowAddresses::Raw(_) => {}
        }

        // General scan over `FragmentOffsets` / `Raw` (zero binary searches via
        // `for_each_live_address_while`). Pass 1 splits at fragment changes and
        // forward address jumps (> 64) so out-of-order parallel worker chunks stay
        // `DisjointRuns` while still detecting global monotonicity.
        struct RunScanResult {
            globally_monotonic: bool,
            runs_exceeded: bool,
            runs: Vec<AddressLookupRun>,
            global_span: Option<(u32, u64, u32, u64, u32)>,
        }
        let scan_runs = |split_on_gaps: bool, run_cap: usize| -> RunScanResult {
            let mut runs: Vec<AddressLookupRun> = Vec::new();
            let mut run_start_doc_id = 0u32;
            let mut run_live_count = 0u32;
            let mut run_min_addr = 0u64;
            let mut run_unit_stride = true;
            let mut first_global: Option<(u32, u64)> = None;
            let mut prev: Option<(u32, u64)> = None;
            let mut globally_monotonic = true;
            let mut runs_exceeded = run_cap == 0;

            addresses.for_each_live_address_while(sparse_live, |doc_id, addr| {
                if first_global.is_none() {
                    first_global = Some((doc_id, addr));
                }
                match prev {
                    None => {
                        run_start_doc_id = doc_id;
                        run_live_count = 1;
                        run_min_addr = addr;
                        run_unit_stride = true;
                        prev = Some((doc_id, addr));
                        true
                    }
                    Some((prev_doc_id, prev_addr)) => {
                        let reversal = addr < prev_addr;
                        if reversal {
                            globally_monotonic = false;
                        }
                        if runs_exceeded {
                            prev = Some((doc_id, addr));
                            return globally_monotonic;
                        }
                        let gap_split = split_on_gaps
                            && ((addr >> 32) != (prev_addr >> 32)
                                || addr.saturating_sub(prev_addr) > GAP_SPLIT_THRESHOLD);
                        if !reversal && !gap_split {
                            run_live_count = run_live_count.saturating_add(1);
                            if doc_id != prev_doc_id.saturating_add(1)
                                || Some(addr) != prev_addr.checked_add(1)
                            {
                                run_unit_stride = false;
                            }
                            prev = Some((doc_id, addr));
                            true
                        } else {
                            if runs.len() + 1 >= run_cap {
                                runs_exceeded = true;
                                runs.clear();
                                runs.shrink_to_fit();
                                prev = Some((doc_id, addr));
                                return globally_monotonic;
                            }
                            let Some(end_doc_id) = prev_doc_id.checked_add(1) else {
                                runs_exceeded = true;
                                runs.clear();
                                runs.shrink_to_fit();
                                prev = Some((doc_id, addr));
                                return false;
                            };
                            let all_live = sparse_live.is_none()
                                || run_live_count == end_doc_id - run_start_doc_id;
                            let all_slots_monotonic = AddressLookupRun::check_slots_monotonic(
                                projection,
                                run_start_doc_id,
                                end_doc_id,
                                all_live,
                            );
                            if !push_bounded_run(
                                &mut runs,
                                run_cap,
                                AddressLookupRun {
                                    start_doc_id: run_start_doc_id,
                                    end_doc_id,
                                    min_addr: run_min_addr,
                                    max_addr: prev_addr,
                                    all_live,
                                    all_slots_monotonic,
                                    unit_stride: all_live && run_unit_stride,
                                },
                            ) {
                                runs_exceeded = true;
                                runs.clear();
                                runs.shrink_to_fit();
                                prev = Some((doc_id, addr));
                                return globally_monotonic;
                            }
                            run_start_doc_id = doc_id;
                            run_live_count = 1;
                            run_min_addr = addr;
                            run_unit_stride = true;
                            prev = Some((doc_id, addr));
                            true
                        }
                    }
                }
            });

            if !runs_exceeded
                && let Some((last_doc_id, last_addr)) = prev
                && let Some(end_doc_id) = last_doc_id.checked_add(1)
            {
                let all_live =
                    sparse_live.is_none() || run_live_count == end_doc_id - run_start_doc_id;
                let all_slots_monotonic = AddressLookupRun::check_slots_monotonic(
                    projection,
                    run_start_doc_id,
                    end_doc_id,
                    all_live,
                );
                if !push_bounded_run(
                    &mut runs,
                    run_cap,
                    AddressLookupRun {
                        start_doc_id: run_start_doc_id,
                        end_doc_id,
                        min_addr: run_min_addr,
                        max_addr: last_addr,
                        all_live,
                        all_slots_monotonic,
                        unit_stride: all_live && run_unit_stride,
                    },
                ) {
                    runs_exceeded = true;
                    runs.clear();
                    runs.shrink_to_fit();
                }
            }
            let global_span = first_global.and_then(|(first_doc, first_addr)| {
                prev.map(|(last_doc, last_addr)| {
                    (first_doc, first_addr, last_doc, last_addr, live_len as u32)
                })
            });
            RunScanResult {
                globally_monotonic,
                runs_exceeded,
                runs,
                global_span,
            }
        };

        let RunScanResult {
            globally_monotonic,
            runs_exceeded,
            mut runs,
            global_span,
        } = scan_runs(true, max_runs);

        if globally_monotonic {
            if sparse_live.is_none() {
                return Self::Identity;
            }
            if let Some((first_doc, first_addr, last_doc, last_addr, total_live)) = global_span
                && let Some(end_doc_id) = last_doc.checked_add(1)
            {
                let all_live = total_live == end_doc_id - first_doc;
                let all_slots_monotonic = AddressLookupRun::check_slots_monotonic(
                    projection, first_doc, end_doc_id, all_live,
                );
                let unit_stride =
                    runs.len() == 1 && runs[0].unit_stride && runs[0].start_doc_id == first_doc;
                return Self::MonotonicLive(Some(AddressLookupRun {
                    start_doc_id: first_doc,
                    end_doc_id,
                    min_addr: first_addr,
                    max_addr: last_addr,
                    all_live,
                    all_slots_monotonic,
                    unit_stride,
                }));
            }
        }

        if !runs_exceeded && !runs.is_empty() {
            runs.sort_unstable_by_key(|run| (run.min_addr, run.max_addr, run.start_doc_id));
            if runs
                .windows(2)
                .all(|pair| pair[0].max_addr < pair[1].min_addr)
            {
                return Self::DisjointRuns(runs.into_boxed_slice());
            }
            if runs.len() <= MAX_OVERLAPPING_LOOKUP_RUNS {
                return Self::OverlappingRuns(runs.into_boxed_slice());
            }
        }

        // Pass 2: if gap-splitting broke a low-fanout overlapping build into
        // > MAX_OVERLAPPING_LOOKUP_RUNS pieces, retry splitting only on true
        // reversals with cap = MAX_OVERLAPPING_LOOKUP_RUNS (exits in <= 17 docs
        // on random inputs).
        drop(runs);
        let overlap_cap = max_runs.min(MAX_OVERLAPPING_LOOKUP_RUNS);
        if overlap_cap >= 2 {
            let RunScanResult {
                runs_exceeded: rev_exceeded,
                runs: mut rev_runs,
                ..
            } = scan_runs(false, overlap_cap);
            if !rev_exceeded && !rev_runs.is_empty() {
                rev_runs.sort_unstable_by_key(|run| (run.min_addr, run.max_addr, run.start_doc_id));
                if rev_runs
                    .windows(2)
                    .all(|pair| pair[0].max_addr < pair[1].min_addr)
                {
                    return Self::DisjointRuns(rev_runs.into_boxed_slice());
                }
                if rev_runs.len() <= MAX_OVERLAPPING_LOOKUP_RUNS {
                    return Self::OverlappingRuns(rev_runs.into_boxed_slice());
                }
            }
            drop(rev_runs);
        }

        // `Sorted` fallback: strictly `<= 4 * live_len` bytes (exact capacity,
        // in-place sort, zero concurrent scratch allocations alongside `doc_ids`).
        let mut doc_ids = collect_live_doc_ids(sparse_live, projection.len(), live_len);
        match addresses {
            CompactRowAddresses::FragmentOffsets { spans, offsets } if spans.len() == 1 => {
                doc_ids.sort_unstable_by_key(|&doc_id| (offsets[doc_id as usize], doc_id));
            }
            CompactRowAddresses::Raw(array) => {
                let values = array.values();
                doc_ids.sort_unstable_by_key(|&doc_id| (values[doc_id as usize], doc_id));
            }
            _ => {
                doc_ids.sort_unstable_by_key(|&doc_id| {
                    (projection.stored_address(doc_id as usize), doc_id)
                });
            }
        }
        Self::Sorted(doc_ids.into_boxed_slice())
    }

    fn partition_point_linear(
        projection: &ResidentAddressProjection,
        len: usize,
        mut doc_at: impl FnMut(usize) -> u32,
        mut predicate: impl FnMut(u64) -> bool,
    ) -> usize {
        let mut left = 0;
        let mut right = len;
        while left < right {
            let middle = left + (right - left) / 2;
            if predicate(projection.stored_address(doc_at(middle) as usize)) {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        left
    }

    fn range_linear(
        projection: &ResidentAddressProjection,
        len: usize,
        mut doc_at: impl FnMut(usize) -> u32,
        start: u64,
        end: u64,
    ) -> Range<usize> {
        let first = Self::partition_point_linear(projection, len, &mut doc_at, |addr| addr < start);
        if start == end {
            if first >= len || projection.stored_address(doc_at(first) as usize) != start {
                return first..first;
            }
            let mut last = first + 1;
            while last < len && projection.stored_address(doc_at(last) as usize) == start {
                last += 1;
            }
            return first..last;
        }
        let after_last =
            Self::partition_point_linear(projection, len, &mut doc_at, |addr| addr <= end);
        first..after_last
    }

    /// The positions of every live DocId whose address falls in `start..=end`.
    /// Only valid for dense linear views (`Identity`, `Sorted`).
    pub(super) fn positions_in_address_range(
        &self,
        projection: &ResidentAddressProjection,
        start: u64,
        end: u64,
    ) -> Range<usize> {
        match self {
            Self::Identity => {
                Self::range_linear(projection, projection.len(), |pos| pos as u32, start, end)
            }
            Self::Sorted(doc_ids) => {
                Self::range_linear(projection, doc_ids.len(), |pos| doc_ids[pos], start, end)
            }
            Self::MonotonicLive(_) | Self::DisjointRuns(_) | Self::OverlappingRuns(_) => {
                unreachable!("positions_in_address_range is only valid on dense linear views")
            }
        }
    }

    pub(super) fn address_bounds(&self, projection: &ResidentAddressProjection) -> (u64, u64) {
        match self {
            Self::Identity => {
                if projection.len() == 0 {
                    (1, 0)
                } else {
                    (
                        projection.stored_address(0),
                        projection.stored_address(projection.len() - 1),
                    )
                }
            }
            Self::MonotonicLive(None) => (1, 0),
            Self::MonotonicLive(Some(run)) => (run.min_addr, run.max_addr),
            Self::DisjointRuns(runs) => (runs[0].min_addr, runs[runs.len() - 1].max_addr),
            Self::OverlappingRuns(runs) => (
                runs[0].min_addr,
                runs.iter().map(|run| run.max_addr).max().unwrap_or(0),
            ),
            Self::Sorted(doc_ids) => {
                if doc_ids.is_empty() {
                    (1, 0)
                } else {
                    (
                        projection.stored_address(doc_ids[0] as usize),
                        projection.stored_address(doc_ids[doc_ids.len() - 1] as usize),
                    )
                }
            }
        }
    }

    #[inline]
    pub(super) fn for_each_doc_id_at(
        &self,
        projection: &ResidentAddressProjection,
        address: u64,
        visit: impl FnMut(u32),
    ) {
        let mut hint = 0usize;
        self.for_each_doc_id_at_with_hint(projection, address, &mut hint, visit);
    }

    #[inline]
    pub(super) fn for_each_doc_id_at_with_hint(
        &self,
        projection: &ResidentAddressProjection,
        address: u64,
        run_hint: &mut usize,
        mut visit: impl FnMut(u32),
    ) {
        match self {
            Self::Identity => {
                for pos in self.positions_in_address_range(projection, address, address) {
                    visit(pos as u32);
                }
            }
            Self::MonotonicLive(None) => {}
            Self::MonotonicLive(Some(run)) => {
                run.for_each_live_in_range(projection, address, address, visit);
            }
            Self::DisjointRuns(runs) => {
                let idx = *run_hint;
                if let Some(run) = runs.get(idx)
                    && address >= run.min_addr
                    && address <= run.max_addr
                {
                    run.for_each_live_in_range(projection, address, address, visit);
                    return;
                }
                if let Some(next_idx) = idx.checked_add(1)
                    && let Some(run) = runs.get(next_idx)
                    && address >= run.min_addr
                    && address <= run.max_addr
                {
                    *run_hint = next_idx;
                    run.for_each_live_in_range(projection, address, address, visit);
                    return;
                }
                let found = runs.partition_point(|run| run.max_addr < address);
                if found < runs.len() {
                    *run_hint = found;
                    if runs[found].min_addr <= address {
                        runs[found].for_each_live_in_range(projection, address, address, visit);
                    }
                }
            }
            Self::OverlappingRuns(runs) => {
                for run in runs.iter() {
                    if run.min_addr > address {
                        break;
                    }
                    if run.max_addr < address {
                        continue;
                    }
                    run.for_each_live_in_range(projection, address, address, &mut visit);
                }
            }
            Self::Sorted(doc_ids) => {
                for pos in self.positions_in_address_range(projection, address, address) {
                    visit(doc_ids[pos]);
                }
            }
        }
    }

    pub(super) fn doc_ids_at<'a>(
        &'a self,
        projection: &'a ResidentAddressProjection,
        address: u64,
    ) -> AddressDocIdsIter<'a> {
        match self {
            Self::Identity => {
                let range = self.positions_in_address_range(projection, address, address);
                AddressDocIdsIter::DenseRange(range.start as u32..range.end as u32)
            }
            Self::MonotonicLive(None) => AddressDocIdsIter::Empty,
            Self::MonotonicLive(Some(run)) => run.iter_live_at(projection, address),
            Self::DisjointRuns(runs) => {
                let idx = runs.partition_point(|run| run.max_addr < address);
                if idx < runs.len() && runs[idx].min_addr <= address {
                    runs[idx].iter_live_at(projection, address)
                } else {
                    AddressDocIdsIter::Empty
                }
            }
            Self::OverlappingRuns(runs) => {
                let mut matched = Vec::new();
                for run in runs.iter() {
                    if run.min_addr > address {
                        break;
                    }
                    if run.max_addr < address {
                        continue;
                    }
                    run.for_each_live_in_range(projection, address, address, |doc_id| {
                        matched.push(doc_id);
                    });
                }
                if matched.len() > 1 {
                    matched.sort_unstable();
                }
                AddressDocIdsIter::Collected(matched.into_iter())
            }
            Self::Sorted(doc_ids) => {
                let range = self.positions_in_address_range(projection, address, address);
                AddressDocIdsIter::Slice {
                    slice: &doc_ids[range],
                    index: 0,
                }
            }
        }
    }

    pub(super) fn num_distinct_rows(&self, projection: &ResidentAddressProjection) -> usize {
        match self {
            Self::Identity => match projection.compact_addresses() {
                CompactRowAddresses::Empty => 0,
                CompactRowAddresses::SingleRun { len, .. } => *len,
                CompactRowAddresses::ContiguousRuns { len, runs } => {
                    let dup_boundaries = runs
                        .windows(2)
                        .filter(|w| {
                            w[0].addr_start + u64::from(w[0].doc_len - 1) == w[1].addr_start
                        })
                        .count();
                    *len - dup_boundaries
                }
                addresses => {
                    let mut distinct = 0usize;
                    let mut prev: Option<u64> = None;
                    addresses.for_each_address_while(|_, addr| {
                        if prev != Some(addr) {
                            distinct += 1;
                            prev = Some(addr);
                        }
                        true
                    });
                    distinct
                }
            },
            Self::MonotonicLive(None) => 0,
            Self::MonotonicLive(Some(run)) => run.distinct_row_count(projection),
            Self::DisjointRuns(runs) => runs
                .iter()
                .map(|run| run.distinct_row_count(projection))
                .sum(),
            Self::OverlappingRuns(runs) => {
                enum RunIter<'a> {
                    Dense(Range<u32>),
                    Sparse(roaring::bitmap::Iter<'a>),
                }
                impl Iterator for RunIter<'_> {
                    type Item = u32;
                    fn next(&mut self) -> Option<u32> {
                        match self {
                            Self::Dense(range) => range.next(),
                            Self::Sparse(iter) => iter.next(),
                        }
                    }
                }
                let mut iters: Vec<(RunIter<'_>, usize)> = runs
                    .iter()
                    .map(|run| {
                        let iter = if run.all_live {
                            RunIter::Dense(run.start_doc_id..run.end_doc_id)
                        } else {
                            let live = projection
                                .projection
                                .live_docs
                                .as_deref()
                                .expect("sparse OverlappingRuns requires live_docs");
                            RunIter::Sparse(live.range(run.start_doc_id..run.end_doc_id))
                        };
                        (iter, 0usize)
                    })
                    .collect();
                let mut heap: BinaryHeap<Reverse<(u64, usize)>> =
                    BinaryHeap::with_capacity(runs.len());
                for (run_idx, (iter, hint)) in iters.iter_mut().enumerate() {
                    if let Some(doc_id) = iter.next() {
                        let run = &runs[run_idx];
                        let addr = if run.unit_stride {
                            run.min_addr + u64::from(doc_id - run.start_doc_id)
                        } else {
                            projection.stored_address_with_hint(doc_id as usize, hint)
                        };
                        heap.push(Reverse((addr, run_idx)));
                    }
                }
                let mut distinct = 0usize;
                let mut prev_addr: Option<u64> = None;
                while let Some(Reverse((addr, run_idx))) = heap.pop() {
                    if prev_addr != Some(addr) {
                        distinct += 1;
                        prev_addr = Some(addr);
                    }
                    let (iter, hint) = &mut iters[run_idx];
                    if let Some(next_doc) = iter.next() {
                        let run = &runs[run_idx];
                        let next_addr = if run.unit_stride {
                            run.min_addr + u64::from(next_doc - run.start_doc_id)
                        } else {
                            projection.stored_address_with_hint(next_doc as usize, hint)
                        };
                        heap.push(Reverse((next_addr, run_idx)));
                    }
                }
                distinct
            }
            Self::Sorted(doc_ids) => count_row_id_runs(
                doc_ids
                    .iter()
                    .map(|&doc_id| projection.stored_address(doc_id as usize)),
            ),
        }
    }

    fn insert_address_range(
        &self,
        projection: &ResidentAddressProjection,
        start: u64,
        end: u64,
        selected: &mut RoaringBitmap,
    ) {
        match self {
            Self::Identity => {
                let range = self.positions_in_address_range(projection, start, end);
                if !range.is_empty() {
                    selected.insert_range(range.start as u32..range.end as u32);
                }
            }
            Self::MonotonicLive(None) => {}
            Self::MonotonicLive(Some(run)) => {
                run.insert_raw_range(projection, start, end, selected);
            }
            Self::DisjointRuns(runs) => {
                let mut idx = runs.partition_point(|run| run.max_addr < start);
                while idx < runs.len() && runs[idx].min_addr <= end {
                    runs[idx].insert_raw_range(projection, start, end, selected);
                    idx += 1;
                }
            }
            Self::OverlappingRuns(runs) => {
                for run in runs.iter() {
                    if run.min_addr > end {
                        break;
                    }
                    if run.max_addr < start {
                        continue;
                    }
                    run.insert_raw_range(projection, start, end, selected);
                }
            }
            Self::Sorted(doc_ids) => {
                for position in self.positions_in_address_range(projection, start, end) {
                    selected.insert(doc_ids[position]);
                }
            }
        }
    }

    fn insert_fragment_partial(
        &self,
        projection: &ResidentAddressProjection,
        fragment_id: u32,
        filter_offsets: &RoaringBitmap,
        selected: &mut RoaringBitmap,
    ) {
        let frag_start = u64::from(RowAddress::new_from_parts(fragment_id, 0));
        let frag_end = u64::from(RowAddress::new_from_parts(fragment_id, u32::MAX));
        match self {
            Self::Identity => {
                let frag_pos = self.positions_in_address_range(projection, frag_start, frag_end);
                if frag_pos.is_empty() {
                    return;
                }
                match projection.compact_addresses() {
                    CompactRowAddresses::FragmentOffsets { offsets, .. } => {
                        let slice = &offsets[frag_pos.start..frag_pos.end];
                        let mut cursor = 0usize;
                        let mut iter = filter_offsets.iter();
                        while let Some(range) = iter.next_range() {
                            let r_start = *range.start();
                            let r_end = *range.end();
                            let lo = cursor
                                + gallop_partition_point(&slice[cursor..], |&off| off < r_start);
                            if lo >= slice.len() {
                                break;
                            }
                            if slice[lo] > r_end {
                                cursor = lo;
                                continue;
                            }
                            let hi = lo + gallop_partition_point(&slice[lo..], |&off| off <= r_end);
                            if lo < hi {
                                selected.insert_range(
                                    (frag_pos.start + lo) as u32..(frag_pos.start + hi) as u32,
                                );
                            }
                            cursor = hi;
                            if cursor >= slice.len() {
                                break;
                            }
                        }
                    }
                    CompactRowAddresses::Raw(array) => {
                        let slice = &array.values()[frag_pos.start..frag_pos.end];
                        let mut cursor = 0usize;
                        let mut iter = filter_offsets.iter();
                        while let Some(range) = iter.next_range() {
                            let start =
                                u64::from(RowAddress::new_from_parts(fragment_id, *range.start()));
                            let end =
                                u64::from(RowAddress::new_from_parts(fragment_id, *range.end()));
                            let lo = cursor
                                + gallop_partition_point(&slice[cursor..], |&addr| addr < start);
                            if lo >= slice.len() {
                                break;
                            }
                            if slice[lo] > end {
                                cursor = lo;
                                continue;
                            }
                            let hi = lo + gallop_partition_point(&slice[lo..], |&addr| addr <= end);
                            if lo < hi {
                                selected.insert_range(
                                    (frag_pos.start + lo) as u32..(frag_pos.start + hi) as u32,
                                );
                            }
                            cursor = hi;
                            if cursor >= slice.len() {
                                break;
                            }
                        }
                    }
                    _ => {
                        let mut iter = filter_offsets.iter();
                        while let Some(range) = iter.next_range() {
                            let start =
                                u64::from(RowAddress::new_from_parts(fragment_id, *range.start()));
                            let end =
                                u64::from(RowAddress::new_from_parts(fragment_id, *range.end()));
                            self.insert_address_range(projection, start, end, selected);
                        }
                    }
                }
            }
            Self::MonotonicLive(None) => {}
            Self::MonotonicLive(Some(run)) => {
                run.insert_fragment_partial(projection, fragment_id, filter_offsets, selected);
            }
            Self::DisjointRuns(runs) => {
                let mut iter = filter_offsets.iter();
                let mut current_range = iter.next_range();
                let mut idx = runs.partition_point(|run| run.max_addr < frag_start);
                while idx < runs.len() && runs[idx].min_addr <= frag_end {
                    if current_range.is_none() {
                        break;
                    }
                    runs[idx].insert_fragment_partial_from_cursor(
                        projection,
                        fragment_id,
                        &mut iter,
                        &mut current_range,
                        selected,
                    );
                    idx += 1;
                }
            }
            Self::OverlappingRuns(runs) => {
                for run in runs.iter() {
                    if run.min_addr > frag_end {
                        break;
                    }
                    if run.max_addr < frag_start {
                        continue;
                    }
                    run.insert_fragment_partial(projection, fragment_id, filter_offsets, selected);
                }
            }
            Self::Sorted(doc_ids) => {
                let frag_pos = self.positions_in_address_range(projection, frag_start, frag_end);
                if frag_pos.is_empty() {
                    return;
                }
                let sub = &doc_ids[frag_pos];
                let mut cursor = 0usize;
                let mut iter = filter_offsets.iter();
                match projection.compact_addresses() {
                    CompactRowAddresses::FragmentOffsets { offsets, .. } => {
                        while let Some(range) = iter.next_range() {
                            let r_start = *range.start();
                            let r_end = *range.end();
                            let lo = cursor
                                + gallop_partition_point(&sub[cursor..], |&d| {
                                    offsets[d as usize] < r_start
                                });
                            if lo >= sub.len() {
                                break;
                            }
                            if offsets[sub[lo] as usize] > r_end {
                                cursor = lo;
                                continue;
                            }
                            let hi = lo
                                + gallop_partition_point(&sub[lo..], |&d| {
                                    offsets[d as usize] <= r_end
                                });
                            for &doc_id in &sub[lo..hi] {
                                selected.insert(doc_id);
                            }
                            cursor = hi;
                            if cursor >= sub.len() {
                                break;
                            }
                        }
                    }
                    CompactRowAddresses::Raw(array) => {
                        let values = array.values();
                        while let Some(range) = iter.next_range() {
                            let start =
                                u64::from(RowAddress::new_from_parts(fragment_id, *range.start()));
                            let end =
                                u64::from(RowAddress::new_from_parts(fragment_id, *range.end()));
                            let lo = cursor
                                + gallop_partition_point(&sub[cursor..], |&d| {
                                    values[d as usize] < start
                                });
                            if lo >= sub.len() {
                                break;
                            }
                            if values[sub[lo] as usize] > end {
                                cursor = lo;
                                continue;
                            }
                            let hi = lo
                                + gallop_partition_point(&sub[lo..], |&d| {
                                    values[d as usize] <= end
                                });
                            for &doc_id in &sub[lo..hi] {
                                selected.insert(doc_id);
                            }
                            cursor = hi;
                            if cursor >= sub.len() {
                                break;
                            }
                        }
                    }
                    _ => {
                        while let Some(range) = iter.next_range() {
                            let start =
                                u64::from(RowAddress::new_from_parts(fragment_id, *range.start()));
                            let end =
                                u64::from(RowAddress::new_from_parts(fragment_id, *range.end()));
                            let lo = cursor
                                + gallop_partition_point(&sub[cursor..], |&d| {
                                    projection.stored_address(d as usize) < start
                                });
                            if lo >= sub.len() {
                                break;
                            }
                            if projection.stored_address(sub[lo] as usize) > end {
                                cursor = lo;
                                continue;
                            }
                            let hi = lo
                                + gallop_partition_point(&sub[lo..], |&d| {
                                    projection.stored_address(d as usize) <= end
                                });
                            for &doc_id in &sub[lo..hi] {
                                selected.insert(doc_id);
                            }
                            cursor = hi;
                            if cursor >= sub.len() {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    fn matching_doc_ids_raw(
        &self,
        projection: &ResidentAddressProjection,
        addresses: &RowAddrTreeMap,
    ) -> RoaringBitmap {
        let mut selected = RoaringBitmap::new();
        for (&fragment_id, selection) in addresses.iter() {
            match selection {
                RowAddrSelection::Full => {
                    let start = u64::from(RowAddress::new_from_parts(fragment_id, 0));
                    let end = u64::from(RowAddress::new_from_parts(fragment_id, u32::MAX));
                    self.insert_address_range(projection, start, end, &mut selected);
                }
                RowAddrSelection::Partial(offsets) => {
                    self.insert_fragment_partial(projection, fragment_id, offsets, &mut selected);
                }
            }
        }
        selected
    }

    pub(super) fn matching_doc_ids(
        &self,
        projection: &ResidentAddressProjection,
        addresses: &RowAddrTreeMap,
    ) -> RoaringBitmap {
        let mut selected = self.matching_doc_ids_raw(projection, addresses);
        if !selected.is_empty()
            && !matches!(self, Self::Identity | Self::Sorted(_))
            && let Some(live) = projection.projection.live_docs.as_deref()
            && live.len() as usize != projection.len()
        {
            selected &= live;
        }
        selected
    }

    pub(super) fn matching_sorted_addresses(
        &self,
        projection: &ResidentAddressProjection,
        addresses: &[u64],
    ) -> std::result::Result<RoaringBitmap, RowAddressProjectionOrderError> {
        let mut selected = RoaringBitmap::new();
        for &address in addresses {
            let mut first: Option<u32> = None;
            let mut second: Option<u32> = None;
            self.for_each_doc_id_at(projection, address, |doc_id| match (first, second) {
                (None, _) => first = Some(doc_id),
                (Some(a), None) => {
                    if doc_id < a {
                        second = Some(a);
                        first = Some(doc_id);
                    } else {
                        second = Some(doc_id);
                    }
                }
                (Some(a), Some(b)) => {
                    if doc_id < a {
                        second = Some(a);
                        first = Some(doc_id);
                    } else if doc_id < b {
                        second = Some(doc_id);
                    }
                }
            });
            if let (Some(first_doc_id), Some(duplicate_doc_id)) = (first, second) {
                return Err(RowAddressProjectionOrderError::Duplicate {
                    first_doc_id: DocId::new(first_doc_id),
                    duplicate_doc_id: DocId::new(duplicate_doc_id),
                    address: RowAddress::new_from_u64(address),
                });
            }
            if let Some(doc_id) = first {
                selected.insert(doc_id);
            }
        }
        Ok(selected)
    }

    pub(super) fn visibility(
        &self,
        projection: &ResidentAddressProjection,
        mask: &RowAddrMask,
    ) -> DocVisibility {
        match mask {
            RowAddrMask::AllowList(allowed) => {
                DocVisibility::Selected(Arc::new(self.matching_doc_ids(projection, allowed)))
            }
            RowAddrMask::BlockList(blocked) => {
                // `live - blocked` already excludes dead slots, so skip the redundant `blocked &= live`.
                let blocked = self.matching_doc_ids_raw(projection, blocked);
                let mut selected = (*projection.live_doc_ids()).clone();
                selected -= &blocked;
                DocVisibility::Selected(Arc::new(selected))
            }
        }
    }
}
