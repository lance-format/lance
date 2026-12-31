// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compact RAM-only representations for partitioned FTS document columns.

use std::sync::{Arc, OnceLock};

use arrow::buffer::ScalarBuffer;
use arrow_array::UInt64Array;
use datafusion_execution::memory_pool::MemoryReservation;
use lance_core::Result;
use lance_core::deepsize::DeepSizeOf;
use roaring::RoaringBitmap;

use super::super::index::{NUM_TOKEN_COL, dequantize_doc_length, quantize_doc_length};
use super::super::search_memory::{FtsSearchMemory, PostingAllocations};
use super::{DocId, TOTAL_TOKENS_KEY, corrupt_docs};

/// Minimum partition size for compacting resident document columns.
/// Smaller partitions keep zero-copy Arrow buffers (`Raw` / `U32`).
pub(super) const COMPACT_MIN_DOCS: usize = 4_096;

/// Row-count threshold and default window size for unbudgeted, unpooled
/// document column reads when `num_docs > DOC_READ_WINDOW_ROWS`.
pub(super) const DOC_READ_WINDOW_ROWS: usize = 1_048_576;

/// Bounded concurrent `read_range` window pipeline depth for document column reads.
pub(super) const DOC_READ_WINDOW_CONCURRENCY: usize = 3;

/// Maximum run or fragment-span count for compact address and lookup tables.
pub(super) const MAX_COMPACT_RUNS: usize = 4_096;

/// Maximum overlapping non-decreasing runs kept in [`super::AddressDocIdLookup::OverlappingRuns`]
/// before falling back to [`super::AddressDocIdLookup::Sorted`].
pub(super) const MAX_OVERLAPPING_LOOKUP_RUNS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::scalar::inverted) struct ContiguousRun {
    pub(super) doc_start: u32,
    pub(super) doc_len: u32,
    pub(super) addr_start: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::scalar::inverted) struct FragmentSpan {
    pub(super) doc_start: u32,
    pub(super) doc_len: u32,
    pub(super) fragment_id: u32,
}

/// Compact RAM-only representation of one partition's `DocId -> row address`
/// column. Small, strict-budgeted, cold-pooled, or fragmented partitions keep
/// zero-copy Arrow [`UInt64Array`] backing.
#[derive(Debug)]
pub(in crate::scalar::inverted) enum CompactRowAddresses {
    Empty,
    /// Single unit-stride run: `addr[i] = base + i`. Heap: 0 B.
    SingleRun {
        len: usize,
        base: u64,
    },
    /// `2..=cap` unit-stride runs (`cap = (len / 16).min(MAX_COMPACT_RUNS)`).
    ContiguousRuns {
        len: usize,
        runs: Box<[ContiguousRun]>,
    },
    /// Contiguous high-32-bit fragment spans (`<= cap`) + plain `u32` row offsets.
    FragmentOffsets {
        spans: Box<[FragmentSpan]>,
        offsets: Box<[u32]>,
    },
    /// Zero-copy fallback (`N < COMPACT_MIN_DOCS`, strict budgeted / cold pooled
    /// loads, or `> MAX_COMPACT_RUNS` fragment spans).
    Raw(Arc<UInt64Array>),
}

impl CompactRowAddresses {
    pub(super) fn from_raw_array(array: Arc<UInt64Array>) -> Self {
        if array.is_empty() {
            Self::Empty
        } else {
            Self::Raw(array)
        }
    }

    pub(super) fn from_array_compact(array: Arc<UInt64Array>) -> Self {
        let len = array.len();
        if len == 0 {
            return Self::Empty;
        }
        if len < COMPACT_MIN_DOCS {
            return Self::Raw(array);
        }
        let mut builder = CompactRowAddressesBuilder::new(len);
        for &addr in array.values() {
            if !builder.push_or_abort_on_raw(addr) {
                return Self::Raw(array);
            }
        }
        builder.finish()
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::SingleRun { len, .. } | Self::ContiguousRuns { len, .. } => *len,
            Self::FragmentOffsets { offsets, .. } => offsets.len(),
            Self::Raw(array) => array.len(),
        }
    }

    #[inline]
    pub(super) fn value(&self, index: usize) -> u64 {
        match self {
            Self::Empty => panic!("index {index} out of bounds for empty CompactRowAddresses"),
            Self::SingleRun { len, base } => {
                debug_assert!(index < *len);
                *base + index as u64
            }
            Self::ContiguousRuns { len, runs } => {
                debug_assert!(index < *len);
                let doc_id = index as u32;
                let pos = runs.partition_point(|run| run.doc_start <= doc_id) - 1;
                let run = runs[pos];
                run.addr_start + u64::from(doc_id - run.doc_start)
            }
            Self::FragmentOffsets { spans, offsets } => {
                debug_assert!(index < offsets.len());
                let frag_id = if spans.len() == 1 {
                    spans[0].fragment_id
                } else {
                    let doc_id = index as u32;
                    let pos = spans.partition_point(|span| span.doc_start <= doc_id) - 1;
                    spans[pos].fragment_id
                };
                (u64::from(frag_id) << 32) | u64::from(offsets[index])
            }
            Self::Raw(array) => array.value(index),
        }
    }

    /// Look up the row address at `index`, exploiting a caller-maintained run/span
    /// hint for O(1) amortized sequential / monotonic `doc_id` scans.
    #[inline]
    pub(super) fn value_with_hint(&self, index: usize, run_hint: &mut usize) -> u64 {
        match self {
            Self::Empty => panic!("index {index} out of bounds for empty CompactRowAddresses"),
            Self::SingleRun { len, base } => {
                debug_assert!(index < *len);
                *base + index as u64
            }
            Self::ContiguousRuns { len, runs } => {
                debug_assert!(index < *len);
                let doc_id = index as u32;
                let idx = *run_hint;
                if let Some(run) = runs.get(idx)
                    && doc_id >= run.doc_start
                    && doc_id - run.doc_start < run.doc_len
                {
                    return run.addr_start + u64::from(doc_id - run.doc_start);
                }
                if let Some(next_idx) = idx.checked_add(1)
                    && let Some(run) = runs.get(next_idx)
                    && doc_id >= run.doc_start
                    && doc_id - run.doc_start < run.doc_len
                {
                    *run_hint = next_idx;
                    return run.addr_start + u64::from(doc_id - run.doc_start);
                }
                let pos = runs.partition_point(|run| run.doc_start <= doc_id) - 1;
                *run_hint = pos;
                let run = runs[pos];
                run.addr_start + u64::from(doc_id - run.doc_start)
            }
            Self::FragmentOffsets { spans, offsets } => {
                debug_assert!(index < offsets.len());
                let frag_id = if spans.len() == 1 {
                    spans[0].fragment_id
                } else {
                    let doc_id = index as u32;
                    let idx = *run_hint;
                    if let Some(span) = spans.get(idx)
                        && doc_id >= span.doc_start
                        && doc_id - span.doc_start < span.doc_len
                    {
                        span.fragment_id
                    } else if let Some(next_idx) = idx.checked_add(1)
                        && let Some(span) = spans.get(next_idx)
                        && doc_id >= span.doc_start
                        && doc_id - span.doc_start < span.doc_len
                    {
                        *run_hint = next_idx;
                        span.fragment_id
                    } else {
                        let pos = spans.partition_point(|span| span.doc_start <= doc_id) - 1;
                        *run_hint = pos;
                        spans[pos].fragment_id
                    }
                };
                (u64::from(frag_id) << 32) | u64::from(offsets[index])
            }
            Self::Raw(array) => array.value(index),
        }
    }

    pub(super) fn backing_bytes(&self) -> usize {
        match self {
            Self::Empty | Self::SingleRun { .. } => 0,
            Self::ContiguousRuns { runs, .. } => std::mem::size_of_val(runs.as_ref()),
            Self::FragmentOffsets { spans, offsets } => {
                std::mem::size_of_val(spans.as_ref()) + std::mem::size_of_val(offsets.as_ref())
            }
            Self::Raw(array) => array.len() * std::mem::size_of::<u64>(),
        }
    }

    pub(super) fn for_each_address_while(&self, mut visit: impl FnMut(u32, u64) -> bool) -> bool {
        match self {
            Self::Empty => true,
            Self::SingleRun { len, base } => {
                for i in 0..*len {
                    if !visit(i as u32, *base + i as u64) {
                        return false;
                    }
                }
                true
            }
            Self::ContiguousRuns { runs, .. } => {
                for run in runs.iter() {
                    for off in 0..run.doc_len {
                        if !visit(run.doc_start + off, run.addr_start + u64::from(off)) {
                            return false;
                        }
                    }
                }
                true
            }
            Self::FragmentOffsets { spans, offsets } => {
                for span in spans.iter() {
                    let high = u64::from(span.fragment_id) << 32;
                    let start = span.doc_start as usize;
                    let end = start + span.doc_len as usize;
                    for (offset_idx, &lo) in offsets[start..end].iter().enumerate() {
                        if !visit(span.doc_start + offset_idx as u32, high | u64::from(lo)) {
                            return false;
                        }
                    }
                }
                true
            }
            Self::Raw(array) => {
                for (i, &addr) in array.values().iter().enumerate() {
                    if !visit(i as u32, addr) {
                        return false;
                    }
                }
                true
            }
        }
    }

    pub(super) fn for_each_live_address_while(
        &self,
        live: Option<&RoaringBitmap>,
        mut visit: impl FnMut(u32, u64) -> bool,
    ) -> bool {
        let Some(live) = live else {
            return self.for_each_address_while(visit);
        };
        match self {
            Self::Empty => true,
            Self::SingleRun { base, .. } => {
                for doc_id in live.iter() {
                    if !visit(doc_id, *base + u64::from(doc_id)) {
                        return false;
                    }
                }
                true
            }
            Self::ContiguousRuns { runs, .. } => {
                for run in runs.iter() {
                    let last = run.doc_start + (run.doc_len - 1);
                    for doc_id in live.range(run.doc_start..=last) {
                        if !visit(doc_id, run.addr_start + u64::from(doc_id - run.doc_start)) {
                            return false;
                        }
                    }
                }
                true
            }
            Self::FragmentOffsets { spans, offsets } => {
                for span in spans.iter() {
                    let high = u64::from(span.fragment_id) << 32;
                    let last = span.doc_start + (span.doc_len - 1);
                    for doc_id in live.range(span.doc_start..=last) {
                        if !visit(doc_id, high | u64::from(offsets[doc_id as usize])) {
                            return false;
                        }
                    }
                }
                true
            }
            Self::Raw(array) => {
                let values = array.values();
                for doc_id in live.iter() {
                    if !visit(doc_id, values[doc_id as usize]) {
                        return false;
                    }
                }
                true
            }
        }
    }

    pub(super) fn live_address_hull(&self, live: Option<&RoaringBitmap>) -> Option<(u64, u64)> {
        match self {
            Self::Empty => None,
            Self::SingleRun { len, base } => match live {
                None => Some((*base, *base + (*len - 1) as u64)),
                Some(live) => Some((
                    *base + u64::from(live.min()?),
                    *base + u64::from(live.max()?),
                )),
            },
            Self::ContiguousRuns { runs, .. } => {
                let mut hull: Option<(u64, u64)> = None;
                for run in runs.iter() {
                    let (lo, hi) = match live {
                        None => (run.addr_start, run.addr_start + u64::from(run.doc_len - 1)),
                        Some(live) => {
                            let last_slot = run.doc_start + (run.doc_len - 1);
                            let Some(first) = live.range(run.doc_start..=last_slot).next() else {
                                continue;
                            };
                            let last = live
                                .range(run.doc_start..=last_slot)
                                .next_back()
                                .unwrap_or(first);
                            (
                                run.addr_start + u64::from(first - run.doc_start),
                                run.addr_start + u64::from(last - run.doc_start),
                            )
                        }
                    };
                    hull = Some(match hull {
                        Some((min_a, max_a)) => (min_a.min(lo), max_a.max(hi)),
                        None => (lo, hi),
                    });
                }
                hull
            }
            Self::FragmentOffsets { .. } | Self::Raw(_) => {
                let mut hull: Option<(u64, u64)> = None;
                self.for_each_live_address_while(live, |_, addr| {
                    hull = Some(match hull {
                        Some((min_a, max_a)) => (min_a.min(addr), max_a.max(addr)),
                        None => (addr, addr),
                    });
                    true
                });
                hull
            }
        }
    }

    pub(super) fn check_range_monotonic(&self, start_doc_id: u32, end_doc_id: u32) -> bool {
        if end_doc_id <= start_doc_id.saturating_add(1) {
            return true;
        }
        match self {
            Self::Empty | Self::SingleRun { .. } => true,
            Self::ContiguousRuns { runs, .. } => {
                let mut idx = runs.partition_point(|r| r.doc_start <= start_doc_id) - 1;
                loop {
                    let run = runs[idx];
                    let run_end_excl = run.doc_start.saturating_add(run.doc_len);
                    let seg_last = run_end_excl.min(end_doc_id) - 1;
                    let prev = run.addr_start + u64::from(seg_last - run.doc_start);
                    if run_end_excl >= end_doc_id {
                        return true;
                    }
                    idx += 1;
                    if runs[idx].addr_start < prev {
                        return false;
                    }
                }
            }
            Self::FragmentOffsets { spans, offsets } => {
                let mut idx = spans.partition_point(|s| s.doc_start <= start_doc_id) - 1;
                let mut prev = (u64::from(spans[idx].fragment_id) << 32)
                    | u64::from(offsets[start_doc_id as usize]);
                let mut cursor = start_doc_id as usize + 1;
                let end = end_doc_id as usize;
                while cursor < end {
                    let span = spans[idx];
                    let span_end = (span.doc_start as usize + span.doc_len as usize).min(end);
                    let high = u64::from(span.fragment_id) << 32;
                    for &lo in &offsets[cursor..span_end] {
                        let cur = high | u64::from(lo);
                        if cur < prev {
                            return false;
                        }
                        prev = cur;
                    }
                    cursor = span_end;
                    idx += 1;
                }
                true
            }
            Self::Raw(array) => array.values()[start_doc_id as usize..end_doc_id as usize]
                .windows(2)
                .all(|pair| pair[0] <= pair[1]),
        }
    }

    pub(super) fn fill_window(&self, start: usize, end: usize, out: &mut Vec<u64>) {
        out.clear();
        if start >= end {
            return;
        }
        match self {
            Self::Empty => {}
            Self::SingleRun { base, .. } => {
                out.extend((start..end).map(|i| *base + i as u64));
            }
            Self::ContiguousRuns { runs, .. } => {
                let mut idx = runs.partition_point(|r| r.doc_start as usize <= start) - 1;
                let mut cursor = start;
                while cursor < end {
                    let run = runs[idx];
                    let run_start = run.doc_start as usize;
                    let seg_end = (run_start + run.doc_len as usize).min(end);
                    let base = run.addr_start + (cursor - run_start) as u64;
                    out.extend((0..(seg_end - cursor) as u64).map(|off| base + off));
                    cursor = seg_end;
                    idx += 1;
                }
            }
            Self::FragmentOffsets { spans, offsets } => {
                let mut idx = spans.partition_point(|s| s.doc_start as usize <= start) - 1;
                let mut cursor = start;
                while cursor < end {
                    let span = spans[idx];
                    let span_end = (span.doc_start as usize + span.doc_len as usize).min(end);
                    let high = u64::from(span.fragment_id) << 32;
                    out.extend(
                        offsets[cursor..span_end]
                            .iter()
                            .map(|&lo| high | u64::from(lo)),
                    );
                    cursor = span_end;
                    idx += 1;
                }
            }
            Self::Raw(array) => {
                out.extend_from_slice(&array.values()[start..end]);
            }
        }
    }

    pub(super) fn slice_u64_window(&self, start: usize, len: usize) -> UInt64Array {
        match self {
            Self::Raw(array) => array.slice(start, len),
            _ => {
                let mut out = Vec::with_capacity(len);
                self.fill_window(start, start + len, &mut out);
                UInt64Array::from(out)
            }
        }
    }
}

impl DeepSizeOf for CompactRowAddresses {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.backing_bytes()
    }
}

enum CompactRowAddressesBuilderState {
    Empty,
    Runs {
        len: usize,
        runs: Vec<ContiguousRun>,
    },
    FragmentOffsets {
        spans: Vec<FragmentSpan>,
        offsets: Vec<u32>,
    },
    Raw(Vec<u64>),
}

pub(super) struct CompactRowAddressesBuilder {
    expected_len: usize,
    max_runs: usize,
    state: CompactRowAddressesBuilderState,
}

impl CompactRowAddressesBuilder {
    pub(super) fn new(expected_len: usize) -> Self {
        Self {
            expected_len,
            max_runs: (expected_len / 16).min(MAX_COMPACT_RUNS),
            state: CompactRowAddressesBuilderState::Empty,
        }
    }

    fn expand_runs_to_fragment_offsets(
        expected_len: usize,
        max_runs: usize,
        runs: Vec<ContiguousRun>,
        next_addr: u64,
    ) -> std::result::Result<(Vec<FragmentSpan>, Vec<u32>), Vec<u64>> {
        let mut spans: Vec<FragmentSpan> = Vec::new();
        let mut offsets = Vec::with_capacity(expected_len);
        let push_to_spans =
            |spans: &mut Vec<FragmentSpan>, offsets: &mut Vec<u32>, addr: u64| -> bool {
                let frag_id = (addr >> 32) as u32;
                let lo = addr as u32;
                let doc_id = offsets.len() as u32;
                if let Some(last) = spans.last_mut()
                    && last.fragment_id == frag_id
                    && last.doc_len < u32::MAX
                {
                    last.doc_len += 1;
                    offsets.push(lo);
                    return true;
                }
                if spans.len() >= max_runs {
                    return false;
                }
                spans.push(FragmentSpan {
                    doc_start: doc_id,
                    doc_len: 1,
                    fragment_id: frag_id,
                });
                offsets.push(lo);
                true
            };

        let mut overflowed_at: Option<(usize, u32)> = None;
        'outer: for (run_idx, run) in runs.iter().enumerate() {
            for offset in 0..run.doc_len {
                let addr = run.addr_start + u64::from(offset);
                if !push_to_spans(&mut spans, &mut offsets, addr) {
                    overflowed_at = Some((run_idx, offset));
                    break 'outer;
                }
            }
        }
        if overflowed_at.is_none() && push_to_spans(&mut spans, &mut offsets, next_addr) {
            return Ok((spans, offsets));
        }

        drop(spans);
        drop(offsets);
        let mut raw = Vec::with_capacity(expected_len);
        for run in runs {
            for offset in 0..run.doc_len {
                raw.push(run.addr_start + u64::from(offset));
            }
        }
        raw.push(next_addr);
        Err(raw)
    }

    /// Push one address. Returns `false` if this address would force fallback to `Raw`
    /// (used by [`CompactRowAddresses::from_array_compact`] to reuse the existing Arrow buffer).
    fn push_or_abort_on_raw(&mut self, addr: u64) -> bool {
        let state = std::mem::replace(&mut self.state, CompactRowAddressesBuilderState::Empty);
        match state {
            CompactRowAddressesBuilderState::Empty => {
                self.state = CompactRowAddressesBuilderState::Runs {
                    len: 1,
                    runs: vec![ContiguousRun {
                        doc_start: 0,
                        doc_len: 1,
                        addr_start: addr,
                    }],
                };
                true
            }
            CompactRowAddressesBuilderState::Runs { mut len, mut runs } => {
                let last = runs.last_mut().expect("Runs state is non-empty");
                if last.doc_len < u32::MAX
                    && last.addr_start.checked_add(u64::from(last.doc_len)) == Some(addr)
                {
                    last.doc_len += 1;
                    len += 1;
                    self.state = CompactRowAddressesBuilderState::Runs { len, runs };
                    true
                } else if runs.len() < self.max_runs {
                    runs.push(ContiguousRun {
                        doc_start: len as u32,
                        doc_len: 1,
                        addr_start: addr,
                    });
                    len += 1;
                    self.state = CompactRowAddressesBuilderState::Runs { len, runs };
                    true
                } else {
                    match Self::expand_runs_to_fragment_offsets(
                        self.expected_len,
                        self.max_runs,
                        runs,
                        addr,
                    ) {
                        Ok((spans, offsets)) => {
                            self.state =
                                CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets };
                            true
                        }
                        Err(_) => false,
                    }
                }
            }
            CompactRowAddressesBuilderState::FragmentOffsets {
                mut spans,
                mut offsets,
            } => {
                let frag_id = (addr >> 32) as u32;
                let lo = addr as u32;
                let doc_id = offsets.len() as u32;
                if let Some(last) = spans.last_mut()
                    && last.fragment_id == frag_id
                    && last.doc_len < u32::MAX
                {
                    last.doc_len += 1;
                    offsets.push(lo);
                    self.state =
                        CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets };
                    true
                } else if spans.len() < self.max_runs {
                    spans.push(FragmentSpan {
                        doc_start: doc_id,
                        doc_len: 1,
                        fragment_id: frag_id,
                    });
                    offsets.push(lo);
                    self.state =
                        CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets };
                    true
                } else {
                    false
                }
            }
            CompactRowAddressesBuilderState::Raw(_) => false,
        }
    }

    #[inline]
    pub(super) fn push(&mut self, addr: u64) {
        match &mut self.state {
            CompactRowAddressesBuilderState::Runs { len, runs } => {
                let last = runs.last_mut().expect("Runs state is non-empty");
                if last.doc_len < u32::MAX
                    && last.addr_start.checked_add(u64::from(last.doc_len)) == Some(addr)
                {
                    last.doc_len += 1;
                    *len += 1;
                    return;
                }
                if runs.len() < self.max_runs {
                    runs.push(ContiguousRun {
                        doc_start: *len as u32,
                        doc_len: 1,
                        addr_start: addr,
                    });
                    *len += 1;
                    return;
                }
            }
            CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets } => {
                let frag_id = (addr >> 32) as u32;
                let lo = addr as u32;
                let doc_id = offsets.len() as u32;
                if let Some(last) = spans.last_mut()
                    && last.fragment_id == frag_id
                    && last.doc_len < u32::MAX
                {
                    last.doc_len += 1;
                    offsets.push(lo);
                    return;
                }
                if spans.len() < self.max_runs {
                    spans.push(FragmentSpan {
                        doc_start: doc_id,
                        doc_len: 1,
                        fragment_id: frag_id,
                    });
                    offsets.push(lo);
                    return;
                }
            }
            CompactRowAddressesBuilderState::Raw(raw) => {
                raw.push(addr);
                return;
            }
            CompactRowAddressesBuilderState::Empty => {
                self.state = CompactRowAddressesBuilderState::Runs {
                    len: 1,
                    runs: vec![ContiguousRun {
                        doc_start: 0,
                        doc_len: 1,
                        addr_start: addr,
                    }],
                };
                return;
            }
        }
        self.push_transition(addr);
    }

    #[cold]
    #[inline(never)]
    fn push_transition(&mut self, addr: u64) {
        let state = std::mem::replace(&mut self.state, CompactRowAddressesBuilderState::Empty);
        self.state = match state {
            CompactRowAddressesBuilderState::Runs { runs, .. } => {
                match Self::expand_runs_to_fragment_offsets(
                    self.expected_len,
                    self.max_runs,
                    runs,
                    addr,
                ) {
                    Ok((spans, offsets)) => {
                        CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets }
                    }
                    Err(raw) => CompactRowAddressesBuilderState::Raw(raw),
                }
            }
            CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets } => {
                // Expand accumulated `(spans, offsets)` in memory with zero S3 reread.
                let mut raw = Vec::with_capacity(self.expected_len);
                for span in &spans {
                    let high = u64::from(span.fragment_id) << 32;
                    let start = span.doc_start as usize;
                    let end = start + span.doc_len as usize;
                    raw.extend(offsets[start..end].iter().map(|&v| high | u64::from(v)));
                }
                drop(spans);
                drop(offsets);
                raw.push(addr);
                CompactRowAddressesBuilderState::Raw(raw)
            }
            other => other,
        };
    }

    pub(super) fn push_slice(&mut self, values: &[u64]) {
        let mut offset = 0usize;
        let total = values.len();
        while offset < total {
            match &mut self.state {
                CompactRowAddressesBuilderState::Empty => {
                    self.state = CompactRowAddressesBuilderState::Runs {
                        len: 1,
                        runs: vec![ContiguousRun {
                            doc_start: 0,
                            doc_len: 1,
                            addr_start: values[offset],
                        }],
                    };
                    offset += 1;
                }
                CompactRowAddressesBuilderState::Runs { len, runs } => {
                    let max_runs = self.max_runs;
                    let mut transitioned = false;
                    let mut last = *runs.last().expect("Runs state is non-empty");
                    let mut cur_len = *len;
                    while offset < total {
                        let addr = values[offset];
                        if last.doc_len < u32::MAX
                            && last.addr_start.checked_add(u64::from(last.doc_len)) == Some(addr)
                        {
                            last.doc_len += 1;
                            cur_len += 1;
                            offset += 1;
                        } else if runs.len() < max_runs {
                            *runs.last_mut().unwrap() = last;
                            last = ContiguousRun {
                                doc_start: cur_len as u32,
                                doc_len: 1,
                                addr_start: addr,
                            };
                            runs.push(last);
                            cur_len += 1;
                            offset += 1;
                        } else {
                            *runs.last_mut().unwrap() = last;
                            *len = cur_len;
                            transitioned = true;
                            break;
                        }
                    }
                    if !transitioned {
                        *runs.last_mut().unwrap() = last;
                        *len = cur_len;
                    } else {
                        let addr = values[offset];
                        offset += 1;
                        self.push_transition(addr);
                    }
                }
                CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets } => {
                    let max_runs = self.max_runs;
                    let mut transitioned = false;
                    let mut last = *spans.last().expect("FragmentOffsets state is non-empty");
                    while offset < total {
                        let addr = values[offset];
                        let frag_id = (addr >> 32) as u32;
                        let lo = addr as u32;
                        if last.fragment_id == frag_id && last.doc_len < u32::MAX {
                            last.doc_len += 1;
                            offsets.push(lo);
                            offset += 1;
                        } else if spans.len() < max_runs {
                            *spans.last_mut().unwrap() = last;
                            last = FragmentSpan {
                                doc_start: offsets.len() as u32,
                                doc_len: 1,
                                fragment_id: frag_id,
                            };
                            spans.push(last);
                            offsets.push(lo);
                            offset += 1;
                        } else {
                            *spans.last_mut().unwrap() = last;
                            transitioned = true;
                            break;
                        }
                    }
                    if !transitioned {
                        *spans.last_mut().unwrap() = last;
                    } else {
                        let addr = values[offset];
                        offset += 1;
                        self.push_transition(addr);
                    }
                }
                CompactRowAddressesBuilderState::Raw(raw) => {
                    raw.extend_from_slice(&values[offset..]);
                    offset = total;
                }
            }
        }
    }

    pub(super) fn finish(self) -> CompactRowAddresses {
        match self.state {
            CompactRowAddressesBuilderState::Empty => CompactRowAddresses::Empty,
            CompactRowAddressesBuilderState::Runs { len, runs } => {
                if runs.len() == 1 {
                    CompactRowAddresses::SingleRun {
                        len,
                        base: runs[0].addr_start,
                    }
                } else {
                    CompactRowAddresses::ContiguousRuns {
                        len,
                        runs: runs.into_boxed_slice(),
                    }
                }
            }
            CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets } => {
                CompactRowAddresses::FragmentOffsets {
                    spans: spans.into_boxed_slice(),
                    offsets: offsets.into_boxed_slice(),
                }
            }
            CompactRowAddressesBuilderState::Raw(raw) => {
                CompactRowAddresses::Raw(Arc::new(UInt64Array::from(raw)))
            }
        }
    }
}

#[derive(Debug)]
pub(super) enum ExactDocLengths {
    /// V3 only: every doc has `dequantize_doc_length(norms[i]) == exact_len`. Heap: 0 B.
    ExactFromNorms,
    /// V3 only: `exact(i) = dequantize_doc_length(norms[i]) + residuals[i]` when
    /// `residuals[i] < u8::MAX`, else binary-search sorted `exceptions` by `doc_id`.
    NormResidualU8 {
        residuals: Box<[u8]>,
        exceptions: Box<[(u32, u32)]>,
    },
    /// V3 only: `exact(i) = dequantize_doc_length(norms[i]) + residuals[i]`.
    NormResidualU16(Box<[u16]>),
    /// V2 only (`quantized_scoring == false`): `max_len <= u8::MAX`.
    U8(Box<[u8]>),
    /// V2 only (`quantized_scoring == false`): `max_len <= u16::MAX`.
    U16(Box<[u16]>),
    /// Zero-copy fallback (`N < COMPACT_MIN_DOCS`, strict budgeted stores,
    /// `try_new_for_test` unnormalized V3, or dense `>1M`-token corpora).
    U32(ScalarBuffer<u32>),
}

impl DeepSizeOf for ExactDocLengths {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::ExactFromNorms => 0,
            Self::NormResidualU8 {
                residuals,
                exceptions,
            } => {
                std::mem::size_of_val(residuals.as_ref())
                    + std::mem::size_of_val(exceptions.as_ref())
            }
            Self::NormResidualU16(residuals) => std::mem::size_of_val(residuals.as_ref()),
            Self::U8(values) => std::mem::size_of_val(values.as_ref()),
            Self::U16(values) => std::mem::size_of_val(values.as_ref()),
            Self::U32(values) => values.deep_size_of_children(context),
        }
    }
}

enum DocLengthsBuilderV3 {
    AllZero,
    ResidualU8 {
        residuals: Vec<u8>,
        exceptions: Vec<(u32, u32)>,
        max_residual: u32,
    },
    ResidualU16(Vec<u16>),
    RawU32(Vec<u32>),
}

enum DocLengthsBuilderV2 {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
}

enum DocLengthsBuilderMode {
    V3 {
        norms: Vec<u8>,
        exact: DocLengthsBuilderV3,
    },
    V2(DocLengthsBuilderV2),
}

pub(super) struct DocLengthsBuilder {
    expected_num_docs: usize,
    doc_count: usize,
    total_tokens: u64,
    mode: DocLengthsBuilderMode,
}

impl DocLengthsBuilder {
    pub(super) fn new(expected_num_docs: usize, quantized_scoring: bool) -> Self {
        let mode = if quantized_scoring {
            DocLengthsBuilderMode::V3 {
                norms: Vec::with_capacity(expected_num_docs),
                exact: DocLengthsBuilderV3::AllZero,
            }
        } else {
            DocLengthsBuilderMode::V2(DocLengthsBuilderV2::U8(Vec::with_capacity(
                expected_num_docs,
            )))
        };
        Self {
            expected_num_docs,
            doc_count: 0,
            total_tokens: 0,
            mode,
        }
    }

    #[inline(always)]
    pub(super) fn quantize_and_residual(length: u32) -> (u8, u32) {
        if length < 16 {
            (length as u8, 0)
        } else {
            let shift = 28 - length.leading_zeros();
            let norm = (((length >> shift) as u8) & 0x07) | (((shift + 1) as u8) << 3);
            let residual = length & ((1u32 << shift) - 1);
            (norm, residual)
        }
    }

    #[cold]
    #[inline(never)]
    fn promote_v3_residual_u8(
        expected_num_docs: usize,
        norms: &[u8],
        exact: &mut DocLengthsBuilderV3,
    ) {
        let current = std::mem::replace(exact, DocLengthsBuilderV3::AllZero);
        *exact = match current {
            DocLengthsBuilderV3::ResidualU8 {
                residuals,
                exceptions,
                max_residual,
            } => {
                if max_residual <= u32::from(u16::MAX) {
                    let mut promoted = Vec::with_capacity(expected_num_docs);
                    let mut exc_idx = 0usize;
                    for (i, &r) in residuals.iter().enumerate() {
                        if r < u8::MAX {
                            promoted.push(u16::from(r));
                        } else {
                            let (_, exact_len) = exceptions[exc_idx];
                            exc_idx += 1;
                            let res = exact_len - dequantize_doc_length(norms[i]);
                            promoted.push(res as u16);
                        }
                    }
                    drop(residuals);
                    drop(exceptions);
                    DocLengthsBuilderV3::ResidualU16(promoted)
                } else {
                    let mut promoted = Vec::with_capacity(expected_num_docs);
                    let mut exc_idx = 0usize;
                    for (i, &r) in residuals.iter().enumerate() {
                        if r < u8::MAX {
                            promoted.push(dequantize_doc_length(norms[i]) + u32::from(r));
                        } else {
                            let (_, exact_len) = exceptions[exc_idx];
                            exc_idx += 1;
                            promoted.push(exact_len);
                        }
                    }
                    drop(residuals);
                    drop(exceptions);
                    DocLengthsBuilderV3::RawU32(promoted)
                }
            }
            other => other,
        };
    }

    #[cold]
    #[inline(never)]
    fn promote_v3_residual_u16(
        expected_num_docs: usize,
        norms: &[u8],
        exact: &mut DocLengthsBuilderV3,
        next_length: u32,
    ) {
        let current = std::mem::replace(exact, DocLengthsBuilderV3::AllZero);
        *exact = match current {
            DocLengthsBuilderV3::ResidualU16(residuals) => {
                let mut promoted = Vec::with_capacity(expected_num_docs);
                for (i, &r) in residuals.iter().enumerate() {
                    promoted.push(dequantize_doc_length(norms[i]) + u32::from(r));
                }
                drop(residuals);
                promoted.push(next_length);
                DocLengthsBuilderV3::RawU32(promoted)
            }
            other => other,
        };
    }

    pub(super) fn push_slice(&mut self, values: &[u32], path: &str) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        // Sum in <= 2^30-element chunks: u32::MAX * 2^30 < 2^62 < u64::MAX,
        // enabling SIMD auto-vectorization with one overflow check per chunk.
        let mut next_total = self.total_tokens;
        for chunk in values.chunks(1 << 30) {
            let chunk_sum: u64 = chunk.iter().map(|&v| u64::from(v)).sum();
            next_total = next_total
                .checked_add(chunk_sum)
                .ok_or_else(|| corrupt_docs(path, format!("{NUM_TOKEN_COL} sum overflows u64")))?;
        }
        self.total_tokens = next_total;

        let base_doc_id = self.doc_count;
        let len = values.len();
        self.doc_count += len;
        let expected_num_docs = self.expected_num_docs;
        let mut offset = 0usize;

        match &mut self.mode {
            DocLengthsBuilderMode::V3 { norms, exact } => {
                norms.reserve(len);
                while offset < len {
                    match exact {
                        DocLengthsBuilderV3::AllZero => {
                            let mut transition: Option<(usize, u8, u32, u32)> = None;
                            for (i, &length) in values[offset..].iter().enumerate() {
                                let (norm, residual) = Self::quantize_and_residual(length);
                                norms.push(norm);
                                if residual != 0 {
                                    transition = Some((offset + i, norm, residual, length));
                                    break;
                                }
                            }
                            if let Some((idx, _norm, residual, length)) = transition {
                                let doc_id = (base_doc_id + idx) as u32;
                                let mut residuals = Vec::with_capacity(expected_num_docs);
                                residuals.resize(doc_id as usize, 0u8);
                                let mut exceptions = Vec::new();
                                if residual < u32::from(u8::MAX) {
                                    residuals.push(residual as u8);
                                } else {
                                    residuals.push(u8::MAX);
                                    exceptions.push((doc_id, length));
                                }
                                let should_promote =
                                    exceptions.len().saturating_mul(8) >= expected_num_docs;
                                *exact = DocLengthsBuilderV3::ResidualU8 {
                                    residuals,
                                    exceptions,
                                    max_residual: residual,
                                };
                                if should_promote {
                                    Self::promote_v3_residual_u8(expected_num_docs, norms, exact);
                                }
                                offset = idx + 1;
                            } else {
                                offset = len;
                            }
                        }
                        DocLengthsBuilderV3::ResidualU8 {
                            residuals,
                            exceptions,
                            max_residual,
                        } => {
                            residuals.reserve(len - offset);
                            let mut promoted_at: Option<usize> = None;
                            for (i, &length) in values[offset..].iter().enumerate() {
                                let (norm, residual) = Self::quantize_and_residual(length);
                                norms.push(norm);
                                if residual < u32::from(u8::MAX) {
                                    residuals.push(residual as u8);
                                } else {
                                    let doc_id = (base_doc_id + offset + i) as u32;
                                    residuals.push(u8::MAX);
                                    exceptions.push((doc_id, length));
                                    if residual > *max_residual {
                                        *max_residual = residual;
                                    }
                                    if exceptions.len().saturating_mul(8) >= expected_num_docs {
                                        promoted_at = Some(offset + i + 1);
                                        break;
                                    }
                                }
                            }
                            if let Some(next_offset) = promoted_at {
                                Self::promote_v3_residual_u8(expected_num_docs, norms, exact);
                                offset = next_offset;
                            } else {
                                offset = len;
                            }
                        }
                        DocLengthsBuilderV3::ResidualU16(residuals) => {
                            residuals.reserve(len - offset);
                            let mut promoted_at: Option<(usize, u32)> = None;
                            for (i, &length) in values[offset..].iter().enumerate() {
                                let (norm, residual) = Self::quantize_and_residual(length);
                                norms.push(norm);
                                if residual <= u32::from(u16::MAX) {
                                    residuals.push(residual as u16);
                                } else {
                                    promoted_at = Some((offset + i, length));
                                    break;
                                }
                            }
                            if let Some((idx, length)) = promoted_at {
                                Self::promote_v3_residual_u16(
                                    expected_num_docs,
                                    norms,
                                    exact,
                                    length,
                                );
                                offset = idx + 1;
                            } else {
                                offset = len;
                            }
                        }
                        DocLengthsBuilderV3::RawU32(raw) => {
                            for &length in &values[offset..] {
                                norms.push(quantize_doc_length(length));
                            }
                            raw.extend_from_slice(&values[offset..]);
                            offset = len;
                        }
                    }
                }
            }
            DocLengthsBuilderMode::V2(state) => {
                while offset < len {
                    match state {
                        DocLengthsBuilderV2::U8(vec) => {
                            vec.reserve(len - offset);
                            let mut promoted_at: Option<(usize, u32)> = None;
                            for (i, &length) in values[offset..].iter().enumerate() {
                                if length <= u32::from(u8::MAX) {
                                    vec.push(length as u8);
                                } else {
                                    promoted_at = Some((offset + i, length));
                                    break;
                                }
                            }
                            if let Some((idx, length)) = promoted_at {
                                let current =
                                    std::mem::replace(state, DocLengthsBuilderV2::U8(Vec::new()));
                                let DocLengthsBuilderV2::U8(old) = current else {
                                    unreachable!()
                                };
                                *state = if length <= u32::from(u16::MAX) {
                                    let mut promoted = Vec::with_capacity(expected_num_docs);
                                    promoted.extend(old.into_iter().map(u16::from));
                                    promoted.push(length as u16);
                                    DocLengthsBuilderV2::U16(promoted)
                                } else {
                                    let mut promoted = Vec::with_capacity(expected_num_docs);
                                    promoted.extend(old.into_iter().map(u32::from));
                                    promoted.push(length);
                                    DocLengthsBuilderV2::U32(promoted)
                                };
                                offset = idx + 1;
                            } else {
                                offset = len;
                            }
                        }
                        DocLengthsBuilderV2::U16(vec) => {
                            vec.reserve(len - offset);
                            let mut promoted_at: Option<(usize, u32)> = None;
                            for (i, &length) in values[offset..].iter().enumerate() {
                                if length <= u32::from(u16::MAX) {
                                    vec.push(length as u16);
                                } else {
                                    promoted_at = Some((offset + i, length));
                                    break;
                                }
                            }
                            if let Some((idx, length)) = promoted_at {
                                let current =
                                    std::mem::replace(state, DocLengthsBuilderV2::U8(Vec::new()));
                                let DocLengthsBuilderV2::U16(old) = current else {
                                    unreachable!()
                                };
                                let mut promoted = Vec::with_capacity(expected_num_docs);
                                promoted.extend(old.into_iter().map(u32::from));
                                promoted.push(length);
                                *state = DocLengthsBuilderV2::U32(promoted);
                                offset = idx + 1;
                            } else {
                                offset = len;
                            }
                        }
                        DocLengthsBuilderV2::U32(vec) => {
                            vec.extend_from_slice(&values[offset..]);
                            offset = len;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn finish(
        self,
        persisted_total_tokens: Option<u64>,
        path: &str,
    ) -> Result<DocLengths> {
        if self.doc_count != self.expected_num_docs {
            return Err(corrupt_docs(
                path,
                format!(
                    "{NUM_TOKEN_COL} has {} rows but the file footer reports {}",
                    self.doc_count, self.expected_num_docs
                ),
            ));
        }
        if let Some(expected) = persisted_total_tokens
            && expected != self.total_tokens
        {
            return Err(corrupt_docs(
                path,
                format!(
                    "{TOTAL_TOKENS_KEY} metadata is {expected}, but {NUM_TOKEN_COL} sums to {}",
                    self.total_tokens
                ),
            ));
        }
        match self.mode {
            DocLengthsBuilderMode::V3 { norms, exact } => {
                let values = match exact {
                    DocLengthsBuilderV3::AllZero => ExactDocLengths::ExactFromNorms,
                    DocLengthsBuilderV3::ResidualU8 {
                        residuals,
                        exceptions,
                        ..
                    } => ExactDocLengths::NormResidualU8 {
                        residuals: residuals.into_boxed_slice(),
                        exceptions: exceptions.into_boxed_slice(),
                    },
                    DocLengthsBuilderV3::ResidualU16(residuals) => {
                        ExactDocLengths::NormResidualU16(residuals.into_boxed_slice())
                    }
                    DocLengthsBuilderV3::RawU32(raw) => {
                        ExactDocLengths::U32(ScalarBuffer::from(raw))
                    }
                };
                Ok(DocLengths {
                    num_docs: self.doc_count,
                    values,
                    total_tokens: self.total_tokens,
                    quantized_scoring: true,
                    norms: OnceLock::from(norms.into_boxed_slice()),
                    admitted_norms: None,
                })
            }
            DocLengthsBuilderMode::V2(state) => {
                let values = match state {
                    DocLengthsBuilderV2::U8(vec) => ExactDocLengths::U8(vec.into_boxed_slice()),
                    DocLengthsBuilderV2::U16(vec) => ExactDocLengths::U16(vec.into_boxed_slice()),
                    DocLengthsBuilderV2::U32(vec) => ExactDocLengths::U32(ScalarBuffer::from(vec)),
                };
                Ok(DocLengths {
                    num_docs: self.doc_count,
                    values,
                    total_tokens: self.total_tokens,
                    quantized_scoring: false,
                    norms: OnceLock::new(),
                    admitted_norms: None,
                })
            }
        }
    }
}

/// Exact document lengths plus the optional quantized scoring representation.
pub(in crate::scalar::inverted) struct DocLengths {
    num_docs: usize,
    pub(super) values: ExactDocLengths,
    total_tokens: u64,
    quantized_scoring: bool,
    norms: OnceLock<Box<[u8]>>,
    pub(super) admitted_norms: Option<Box<dyn Send + Sync>>,
}

impl std::fmt::Debug for DocLengths {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DocLengths")
            .field("num_docs", &self.num_docs)
            .field("total_tokens", &self.total_tokens)
            .field("quantized_scoring", &self.quantized_scoring)
            .finish()
    }
}

impl DeepSizeOf for DocLengths {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // Conservatively charge quantized `norms` at insert time so lazy
        // `OnceLock` initialization never exceeds Moka's recorded weight.
        self.values.deep_size_of_children(context)
            + if self.quantized_scoring {
                self.num_docs
            } else {
                0
            }
    }
}

impl DocLengths {
    pub(super) fn try_new(
        values: ScalarBuffer<u32>,
        expected_num_docs: usize,
        persisted_total_tokens: Option<u64>,
        quantized_scoring: bool,
        path: &str,
    ) -> Result<Self> {
        if values.len() != expected_num_docs {
            return Err(corrupt_docs(
                path,
                format!(
                    "{NUM_TOKEN_COL} has {} rows but the file footer reports {expected_num_docs}",
                    values.len()
                ),
            ));
        }
        let total_tokens = values.iter().try_fold(0_u64, |total, &value| {
            total
                .checked_add(u64::from(value))
                .ok_or_else(|| corrupt_docs(path, format!("{NUM_TOKEN_COL} sum overflows u64")))
        })?;
        if let Some(expected) = persisted_total_tokens
            && expected != total_tokens
        {
            return Err(corrupt_docs(
                path,
                format!(
                    "{TOTAL_TOKENS_KEY} metadata is {expected}, but {NUM_TOKEN_COL} sums to {total_tokens}"
                ),
            ));
        }
        let num_docs = values.len();
        Ok(Self {
            num_docs,
            values: ExactDocLengths::U32(values),
            total_tokens,
            quantized_scoring,
            norms: OnceLock::new(),
            admitted_norms: None,
        })
    }

    pub(super) fn try_new_compact(
        values: &[u32],
        expected_num_docs: usize,
        persisted_total_tokens: Option<u64>,
        quantized_scoring: bool,
        path: &str,
    ) -> Result<Self> {
        let mut builder = DocLengthsBuilder::new(expected_num_docs, quantized_scoring);
        builder.push_slice(values, path)?;
        builder.finish(persisted_total_tokens, path)
    }

    pub(crate) fn len(&self) -> usize {
        self.num_docs
    }

    pub(crate) fn total_tokens(&self) -> u64 {
        self.total_tokens
    }

    pub(in crate::scalar::inverted) fn pin_for_search(
        self: &Arc<Self>,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<Vec<Arc<MemoryReservation>>> {
        let Some(memory) = memory else {
            return Ok(Vec::new());
        };
        let mut allocations = PostingAllocations::default();
        match &self.values {
            ExactDocLengths::ExactFromNorms => {}
            ExactDocLengths::NormResidualU8 {
                residuals,
                exceptions,
            } => {
                allocations.add(
                    residuals.as_ptr() as usize,
                    std::mem::size_of_val(residuals.as_ref()),
                );
                allocations.add(
                    exceptions.as_ptr() as usize,
                    std::mem::size_of_val(exceptions.as_ref()),
                );
            }
            ExactDocLengths::NormResidualU16(residuals) => {
                allocations.add(
                    residuals.as_ptr() as usize,
                    std::mem::size_of_val(residuals.as_ref()),
                );
            }
            ExactDocLengths::U8(values) => {
                allocations.add(
                    values.as_ptr() as usize,
                    std::mem::size_of_val(values.as_ref()),
                );
            }
            ExactDocLengths::U16(values) => {
                allocations.add(
                    values.as_ptr() as usize,
                    std::mem::size_of_val(values.as_ref()),
                );
            }
            ExactDocLengths::U32(values) => {
                let buffer = values.inner();
                allocations.add(buffer.data_ptr().as_ptr() as usize, buffer.capacity());
            }
        }
        if self.quantized_scoring && self.admitted_norms.is_none() {
            if let Some(norms) = self.norms.get() {
                allocations.add(
                    norms.as_ptr() as usize,
                    std::mem::size_of_val(norms.as_ref()),
                );
                allocations.add(
                    Arc::as_ptr(self) as usize,
                    2 * size_of::<usize>() + size_of::<Self>(),
                );
            } else {
                allocations.add(
                    Arc::as_ptr(self) as usize,
                    2 * size_of::<usize>() + size_of::<Self>() + self.num_docs,
                );
            }
        } else {
            allocations.add(
                Arc::as_ptr(self) as usize,
                2 * size_of::<usize>() + size_of::<Self>(),
            );
        }
        memory.pin_lengths(allocations)
    }

    #[inline]
    pub(crate) fn exact(&self, doc_id: DocId) -> u32 {
        let index = doc_id.as_usize();
        match &self.values {
            ExactDocLengths::ExactFromNorms => {
                let norms = self
                    .norms
                    .get()
                    .expect("ExactFromNorms requires initialized norms");
                dequantize_doc_length(norms[index])
            }
            ExactDocLengths::NormResidualU8 {
                residuals,
                exceptions,
            } => {
                let residual = residuals[index];
                if residual < u8::MAX {
                    let norms = self
                        .norms
                        .get()
                        .expect("NormResidualU8 requires initialized norms");
                    dequantize_doc_length(norms[index]) + u32::from(residual)
                } else {
                    let pos = exceptions
                        .binary_search_by_key(&doc_id.get(), |&(id, _)| id)
                        .expect("NormResidualU8 exception table missing sentinel doc_id");
                    exceptions[pos].1
                }
            }
            ExactDocLengths::NormResidualU16(residuals) => {
                let norms = self
                    .norms
                    .get()
                    .expect("NormResidualU16 requires initialized norms");
                dequantize_doc_length(norms[index]) + u32::from(residuals[index])
            }
            ExactDocLengths::U8(values) => u32::from(values[index]),
            ExactDocLengths::U16(values) => u32::from(values[index]),
            ExactDocLengths::U32(values) => values[index],
        }
    }

    pub(crate) fn scoring_norms(&self) -> Option<&[u8]> {
        if !self.quantized_scoring {
            return None;
        }
        Some(
            self.norms
                .get_or_init(|| {
                    (0..self.num_docs)
                        .map(|index| quantize_doc_length(self.exact(DocId::new(index as u32))))
                        .collect()
                })
                .as_ref(),
        )
    }

    #[cfg(test)]
    pub(in crate::scalar::inverted) fn try_new_for_test(
        lengths: ScalarBuffer<u32>,
        expected_docs: usize,
        persisted_total_tokens: Option<u64>,
        quantized_scoring: bool,
        path: &str,
    ) -> Result<Self> {
        Self::try_new(
            lengths,
            expected_docs,
            persisted_total_tokens,
            quantized_scoring,
            path,
        )
    }

    pub(in crate::scalar::inverted) fn scoring_ready(&self) -> bool {
        !self.quantized_scoring || self.norms.get().is_some()
    }

    #[inline]
    pub(crate) fn scoring(&self, doc_id: DocId) -> u32 {
        match self.scoring_norms() {
            Some(norms) => dequantize_doc_length(norms[doc_id.as_usize()]),
            None => self.exact(doc_id),
        }
    }
}
