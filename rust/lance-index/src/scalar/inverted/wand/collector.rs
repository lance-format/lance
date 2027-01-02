// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Top-k result collection with reusable (term, frequency) slots.
//!
//! This is cut 1 of the four a bounded FTS query passes through. What it does
//! with a tie -- the posting doc id normally, the resolved `_rowaddr` under
//! search-after -- is the key every level above it has to agree with; see
//! "Ordering and cutoffs in a bounded search" in the
//! [`inverted`](crate::scalar::inverted) module docs before changing what it
//! keeps or discards.

#[cfg(test)]
use std::cell::Cell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use arrow_array::UInt32Array;
use datafusion_execution::memory_pool::MemoryReservation;
use lance_core::{Error, Result};
use smallvec::SmallVec;

use crate::scalar::inverted::FtsSearchMemory;
use crate::scalar::inverted::builder::ScoredDoc;
use crate::scalar::inverted::query::{FtsSearchAfter, normalize_fts_score};
use crate::scalar::inverted::search_memory::{
    next_reserved_capacity, next_smallvec_capacity, reserve_heap, reserve_smallvec, reserve_vec,
    shrink_bytes, shrink_bytes_clamped, smallvec_heap_bytes,
};

use super::CandidateFreqs;
use super::bounds::CompetitiveFloorMode;
use super::doc_source::{CANDIDATE_FREQS_INLINE, DocCandidate};

/// Maximum cutoff-tier tie entries buffered in [`DeferredTieSidecar`] before
/// transitioning the local WAND search into Overflow-to-Exclusive mode.
pub(in crate::scalar::inverted) const SPARSE_TIE_SIDECAR_MAX_ENTRIES: usize = 4096;

/// Maximum retained byte footprint buffered in [`DeferredTieSidecar`] before
/// transitioning the local WAND search into Overflow-to-Exclusive mode.
pub(in crate::scalar::inverted) const SPARSE_TIE_SIDECAR_MAX_BYTES: usize = 2 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::scalar::inverted) enum SidecarOverflowReason {
    EntryCap,
    ByteCap,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::scalar::inverted) struct DeferredTieConfig {
    pub boost: f32,
    pub max_entries: usize,
    pub max_bytes: usize,
}

impl DeferredTieConfig {
    pub(in crate::scalar::inverted) fn new(boost: f32) -> Self {
        Self {
            boost,
            max_entries: SPARSE_TIE_SIDECAR_MAX_ENTRIES,
            max_bytes: SPARSE_TIE_SIDECAR_MAX_BYTES,
        }
    }

    #[cfg(test)]
    pub(in crate::scalar::inverted) fn with_caps(
        mut self,
        max_entries: usize,
        max_bytes: usize,
    ) -> Self {
        if max_entries != 0 {
            self.max_entries = max_entries;
        }
        if max_bytes != 0 {
            self.max_bytes = max_bytes;
        }
        self
    }
}

/// Summary of a [`TopKCollector`] pass configured with [`DeferredTieConfig`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(in crate::scalar::inverted) struct DeferredWandSummary {
    /// `Some((overflow_tier_boosted, overflow_tier_heap_count, reason))` when
    /// the final k-th tier overflowed the sidecar and remained incomplete at
    /// the end of WAND scoring.
    pub overflow: Option<(f32, usize, SidecarOverflowReason)>,
    /// Total number of sidecar overflow transitions observed during this WAND
    /// pass (including transient overflows subsequently cleared by higher hits).
    pub overflow_count: usize,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ThresholdUpdate {
    pub local_kth: f32,
    pub shared_kth: f32,
    pub local_mode: CompetitiveFloorMode,
}

/// Resolves a candidate's `document_key` (`DocId` on modern partitions, stored
/// `row_id`/`row_addr` on legacy partitions) to its canonical snapshot `_rowaddr`.
pub type RowAddrResolver<'a> = &'a (dyn Fn(u64) -> Result<Option<u64>> + Sync);

#[cfg(test)]
thread_local! {
    static LAST_SEARCH_AFTER_COLLECTOR_PEAK_LEN: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(in crate::scalar::inverted) fn last_search_after_collector_peak_len() -> usize {
    LAST_SEARCH_AFTER_COLLECTOR_PEAK_LEN.with(Cell::get)
}

#[cfg(test)]
pub(in crate::scalar::inverted) fn reset_search_after_collector_peak_len() {
    LAST_SEARCH_AFTER_COLLECTOR_PEAK_LEN.with(|peak| peak.set(0));
}

#[inline]
fn apply_search_after_boost(raw_score: f32, boost: f32) -> f32 {
    if boost == 1.0 {
        raw_score
    } else {
        raw_score * boost
    }
}

/// Conservatively map a boosted top-k floor back into unboosted BM25 units so
/// WAND's inclusive threshold pruning never drops any candidate whose boosted
/// score is `>= kth_boosted`.
#[inline]
pub(in crate::scalar::inverted) fn unboosted_floor(kth_boosted: f32, boost: f32) -> f32 {
    if !kth_boosted.is_finite() || kth_boosted <= 0.0 || kth_boosted.is_subnormal() {
        return 0.0;
    }
    if boost == 1.0 {
        return kth_boosted;
    }
    let floor_f64 = f64::from(kth_boosted) / f64::from(boost);
    let mut f = floor_f64 as f32;
    if !f.is_finite() || f <= 0.0 || f.is_subnormal() {
        return 0.0;
    }
    while f > 0.0 && !f.is_subnormal() && normalize_fts_score(f * boost) >= kth_boosted {
        f = f.next_down();
    }
    if f.is_subnormal() { 0.0 } else { f }
}

/// Exact greatest finite raw BM25 score whose normalized boosted value remains
/// `<= kth_boosted`. Used strictly for local `Overflow-to-Exclusive` pruning
/// inside a partition (never published to sibling partitions or Inclusive replay).
#[inline]
pub(in crate::scalar::inverted) fn unboosted_exclusive_floor(kth_boosted: f32, boost: f32) -> f32 {
    if !kth_boosted.is_finite()
        || kth_boosted <= 0.0
        || kth_boosted.is_subnormal()
        || !boost.is_finite()
        || boost <= 0.0
    {
        return 0.0;
    }
    if boost == 1.0 {
        return kth_boosted;
    }
    if kth_boosted == f32::MAX {
        return if boost <= 1.0 {
            f32::MAX
        } else {
            unboosted_floor(kth_boosted, boost)
        };
    }
    crate::scalar::inverted::compound::exclusive_scaled_score_floor(kth_boosted.next_up(), boost)
        .unwrap_or(0.0)
}

/// Pagination search-after filter configuring exact `(score DESC, _rowaddr ASC)`
/// top-k selection inside [`TopKCollector`] and [`super::Wand`].
#[derive(Clone, Copy)]
pub struct SearchAfterConfig<'a> {
    /// Optional exclusive cursor from the previous page (`None` on page 1,
    /// where ties still break by `_rowaddr ASC`).
    pub after: Option<FtsSearchAfter>,
    /// Resolves a candidate's `document_key` to its canonical snapshot `_rowaddr`.
    pub resolve_row_addr: RowAddrResolver<'a>,
    /// Positive finite query boost multiplier applied before cursor comparison
    /// and top-k heap admission (`1.0` for unboosted queries).
    pub boost: f32,
}

/// Top-k heap entry: (scored doc, tie key reversed, posting doc id, doc length, frequency slot).
///
/// In standard mode (`search_after.is_none()`), `tie_key` is `posting_doc_id`,
/// matching Lucene's `(score DESC, doc_id ASC)`. In search-after mode, `tie_key`
/// is the resolved canonical snapshot `_rowaddr`, matching `(score DESC, _rowaddr ASC)`.
type TopKHeap = BinaryHeap<Reverse<HeapCandidate>>;

struct HeapCandidate {
    document: ScoredDoc,
    tie_key: u64,
    posting_doc_id: u64,
    doc_length: u32,
    frequency_slot: u32,
}

#[cfg(test)]
pub(super) const HEAP_CANDIDATE_SIZE: usize = std::mem::size_of::<Reverse<HeapCandidate>>();

impl Ord for HeapCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.document
            .score
            .cmp(&other.document.score)
            .then_with(|| other.tie_key.cmp(&self.tie_key))
            .then_with(|| other.document.doc_index.cmp(&self.document.doc_index))
            .then_with(|| self.posting_doc_id.cmp(&other.posting_doc_id))
            .then_with(|| self.doc_length.cmp(&other.doc_length))
            .then_with(|| self.frequency_slot.cmp(&other.frequency_slot))
    }
}

impl PartialOrd for HeapCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for HeapCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for HeapCandidate {}

/// Reusable (term, freq) storage for live heap candidates. Replacing the k-th
/// result reuses its slot and retained heap capacity, so memory stays bounded
/// by the live top-k rather than every historical heap admission.
struct FrequencySlots {
    slots: Vec<CandidateFreqs>,
}

impl FrequencySlots {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
        }
    }

    fn collect_exact_uncharged(pairs: impl Iterator<Item = (u32, u32)>) -> CandidateFreqs {
        let mut slot = CandidateFreqs::new();
        let (lower, upper) = pairs.size_hint();
        if upper == Some(lower) && lower > slot.inline_size() {
            slot.reserve_exact(lower);
        }
        slot.extend(pairs);
        slot
    }

    fn push(
        &mut self,
        pairs: impl Iterator<Item = (u32, u32)>,
        slots: Option<&MemoryReservation>,
        frequencies: Option<&MemoryReservation>,
    ) -> Result<u32> {
        let slot = u32::try_from(self.slots.len()).map_err(|_| {
            Error::internal(format!(
                "FTS top-k frequency slot count {} exceeds u32::MAX",
                self.slots.len()
            ))
        })?;
        reserve_vec(&mut self.slots, 1, slots)?;
        let slot_frequencies = if frequencies.is_some() {
            let mut slot_frequencies = CandidateFreqs::new();
            if let Err(err) = Self::fill(&mut slot_frequencies, pairs, frequencies) {
                let charged = smallvec_heap_bytes(&slot_frequencies);
                drop(slot_frequencies);
                shrink_bytes(frequencies, charged);
                return Err(err);
            }
            slot_frequencies
        } else {
            Self::collect_exact_uncharged(pairs)
        };
        self.slots.push(slot_frequencies);
        Ok(slot)
    }

    fn push_slice(
        &mut self,
        pairs: &[(u32, u32)],
        slots: Option<&MemoryReservation>,
        frequencies: Option<&MemoryReservation>,
    ) -> Result<u32> {
        let slot = u32::try_from(self.slots.len()).map_err(|_| {
            Error::internal(format!(
                "FTS top-k frequency slot count {} exceeds u32::MAX",
                self.slots.len()
            ))
        })?;
        reserve_vec(&mut self.slots, 1, slots)?;
        let mut slot_frequencies = CandidateFreqs::new();
        if !pairs.is_empty() {
            if frequencies.is_some() {
                reserve_smallvec(&mut slot_frequencies, pairs.len(), frequencies)?;
            } else if pairs.len() > slot_frequencies.inline_size() {
                slot_frequencies.reserve_exact(pairs.len());
            }
            slot_frequencies.extend_from_slice(pairs);
        }
        self.slots.push(slot_frequencies);
        Ok(slot)
    }

    /// Roll back the most recently pushed slot when an optional sidecar
    /// admission hits a finite memory-pool limit before committing.
    fn pop_last_slot(&mut self, expected_slot: u32, frequencies: Option<&MemoryReservation>) {
        if self.slots.len() == expected_slot as usize + 1
            && let Some(popped) = self.slots.pop()
        {
            let freed_freq_bytes = smallvec_heap_bytes(&popped);
            drop(popped);
            shrink_bytes_clamped(frequencies, freed_freq_bytes);
        }
    }

    fn replace(
        &mut self,
        slot: u32,
        pairs: impl Iterator<Item = (u32, u32)>,
        reservation: Option<&MemoryReservation>,
    ) -> Result<()> {
        let num_slots = self.slots.len();
        let slot = self.slots.get_mut(slot as usize).ok_or_else(|| {
            Error::internal(format!(
                "FTS top-k frequency slot {slot} is out of bounds for {num_slots} slots"
            ))
        })?;
        slot.clear();
        if let Err(err) = Self::fill(slot, pairs, reservation) {
            let old = std::mem::take(slot);
            let freed = smallvec_heap_bytes(&old);
            drop(old);
            shrink_bytes_clamped(reservation, freed);
            return Err(err);
        }
        Ok(())
    }

    fn replace_slice(
        &mut self,
        slot: u32,
        pairs: &[(u32, u32)],
        reservation: Option<&MemoryReservation>,
    ) -> Result<()> {
        let num_slots = self.slots.len();
        let slot = self.slots.get_mut(slot as usize).ok_or_else(|| {
            Error::internal(format!(
                "FTS top-k frequency slot {slot} is out of bounds for {num_slots} slots"
            ))
        })?;
        let target_heap_cap = fresh_slot_heap_capacity(pairs.len(), reservation.is_some());
        let current_heap_cap = if slot.spilled() { slot.capacity() } else { 0 };
        if current_heap_cap == target_heap_cap {
            slot.clear();
            slot.extend_from_slice(pairs);
            return Ok(());
        }
        // Normalize retained heap capacity to match a freshly allocated slot
        // for `pairs.len()`, eliminating mixed-width capacity hysteresis across
        // obsolete-tier recycling (Case 3a) and subsequent sidecar eviction
        // (Case 3b).
        let old = std::mem::take(slot);
        let old_bytes = smallvec_heap_bytes(&old);
        drop(old);
        shrink_bytes_clamped(reservation, old_bytes);
        if !pairs.is_empty() {
            if reservation.is_some() {
                reserve_smallvec(slot, pairs.len(), reservation)?;
            } else if pairs.len() > slot.inline_size() {
                slot.reserve_exact(pairs.len());
            }
            slot.extend_from_slice(pairs);
        }
        Ok(())
    }

    fn fill(
        slot: &mut CandidateFreqs,
        pairs: impl Iterator<Item = (u32, u32)>,
        reservation: Option<&MemoryReservation>,
    ) -> Result<()> {
        if reservation.is_none() {
            let (lower, upper) = pairs.size_hint();
            if upper == Some(lower) && lower > slot.capacity() {
                slot.reserve_exact(lower - slot.len());
            }
            slot.extend(pairs);
        } else {
            for pair in pairs {
                reserve_smallvec(slot, 1, reservation)?;
                slot.push(pair);
            }
        }
        Ok(())
    }

    fn take(&mut self, slot: u32) -> Result<CandidateFreqs> {
        let num_slots = self.slots.len();
        self.slots
            .get_mut(slot as usize)
            .map(std::mem::take)
            .ok_or_else(|| {
                Error::internal(format!(
                    "FTS top-k frequency slot {slot} is out of bounds for {num_slots} slots"
                ))
            })
    }
}

struct DeferredTieSidecar {
    config: DeferredTieConfig,
    entries: Vec<HeapCandidate>,
    per_entry_bytes: usize,
    incomplete_tier: Option<(f32, SidecarOverflowReason)>,
    overflow_count: usize,
    fresh_slots_cap: usize,
}

#[inline]
fn fresh_vec_capacity(len: usize, charged: bool) -> usize {
    if len == 0 {
        0
    } else if charged {
        next_reserved_capacity(0, 0, len)
    } else {
        len
    }
}

#[inline]
fn fresh_slot_heap_capacity(len: usize, charged: bool) -> usize {
    if len <= CANDIDATE_FREQS_INLINE {
        0
    } else if charged {
        next_smallvec_capacity(0, CANDIDATE_FREQS_INLINE, len)
    } else {
        len
    }
}

/// Owns the top-k heap and the frequency slots referenced by its entries.
pub(super) struct TopKCollector<'a> {
    limit: usize,
    heap: TopKHeap,
    frequency_slots: FrequencySlots,
    search_after: Option<SearchAfterConfig<'a>>,
    deferred_tie: Option<DeferredTieSidecar>,
    tiebreak_coordinates: &'a [UInt32Array],
    scratch: Option<MemoryReservation>,
    results: Option<&'a MemoryReservation>,
}

impl<'a> TopKCollector<'a> {
    #[cfg(test)]
    pub(super) fn new(limit: usize, initial_capacity: usize) -> Self {
        Self::new_with_search_after(limit, initial_capacity, None, &[], None, None)
    }

    #[cfg(test)]
    pub(super) fn new_with_search_after(
        limit: usize,
        initial_capacity: usize,
        search_after: Option<SearchAfterConfig<'a>>,
        tiebreak_coordinates: &'a [UInt32Array],
        memory: Option<&FtsSearchMemory>,
        results: Option<&'a MemoryReservation>,
    ) -> Self {
        Self::new_with_options(
            limit,
            initial_capacity,
            search_after,
            None,
            tiebreak_coordinates,
            memory,
            results,
        )
    }

    pub(super) fn new_with_options(
        limit: usize,
        initial_capacity: usize,
        search_after: Option<SearchAfterConfig<'a>>,
        deferred_tie: Option<DeferredTieConfig>,
        tiebreak_coordinates: &'a [UInt32Array],
        memory: Option<&FtsSearchMemory>,
        results: Option<&'a MemoryReservation>,
    ) -> Self {
        let scratch = memory.map(FtsSearchMemory::reservation);
        // A governed search grows with competitive hits, including when it
        // retries an exact tie with no limit.
        let capacity = if scratch.is_some() {
            0
        } else {
            initial_capacity.min(limit)
        };
        Self {
            limit,
            heap: BinaryHeap::with_capacity(capacity),
            frequency_slots: FrequencySlots::with_capacity(capacity),
            search_after,
            deferred_tie: deferred_tie.map(|config| DeferredTieSidecar {
                config,
                entries: Vec::new(),
                per_entry_bytes: 0,
                incomplete_tier: None,
                overflow_count: 0,
                fresh_slots_cap: 0,
            }),
            tiebreak_coordinates,
            scratch,
            results,
        }
    }

    #[cfg(test)]
    pub(super) fn sidecar_current_bytes_for_test(&self) -> usize {
        self.deferred_tie
            .as_ref()
            .map_or(0, |sidecar| self.sidecar_current_bytes(sidecar))
    }

    fn sidecar_current_bytes(&self, sidecar: &DeferredTieSidecar) -> usize {
        let entries_bytes = sidecar
            .entries
            .capacity()
            .saturating_mul(size_of::<HeapCandidate>());
        let extra_outer_slots = self
            .frequency_slots
            .slots
            .capacity()
            .saturating_sub(self.limit)
            .saturating_mul(size_of::<CandidateFreqs>());
        entries_bytes
            .saturating_add(extra_outer_slots)
            .saturating_add(sidecar.per_entry_bytes)
    }

    /// Complete-transaction preflight before mutating `sidecar` or
    /// `frequency_slots`. Covers both Case 2 (`norm == kth`, where `added_entry_bytes`
    /// is the incoming sidecar entry's exact allocated frequency+coord bytes) and
    /// Case 3b (`norm > kth`, `new_kth == kth`, where `added_entry_bytes` is the
    /// evicted heap entry's retained frequency+coord bytes), including exact outer
    /// `frequency_slots.slots` growth beyond `self.limit`.
    fn preflight_sidecar_admit(
        &self,
        sidecar: &DeferredTieSidecar,
        added_entry_bytes: usize,
    ) -> std::result::Result<(), SidecarOverflowReason> {
        if sidecar.entries.len() >= sidecar.config.max_entries {
            return Err(SidecarOverflowReason::EntryCap);
        }
        let current_bytes = self.sidecar_current_bytes(sidecar);
        let next_entries_cap =
            next_reserved_capacity(sidecar.entries.len(), sidecar.entries.capacity(), 1);
        let entries_growth = next_entries_cap
            .saturating_sub(sidecar.entries.capacity())
            .saturating_mul(size_of::<HeapCandidate>());

        let slots_len = self.frequency_slots.slots.len();
        let slots_cap = self.frequency_slots.slots.capacity();
        let next_slots_cap = next_reserved_capacity(slots_len, slots_cap, 1);
        let cur_extra = slots_cap.saturating_sub(self.limit);
        let next_extra = next_slots_cap.saturating_sub(self.limit);
        let outer_slots_growth = next_extra
            .saturating_sub(cur_extra)
            .saturating_mul(size_of::<CandidateFreqs>());

        let projected = current_bytes
            .saturating_add(entries_growth)
            .saturating_add(outer_slots_growth)
            .saturating_add(added_entry_bytes);
        if projected > sidecar.config.max_bytes {
            return Err(SidecarOverflowReason::ByteCap);
        }
        Ok(())
    }

    /// Drain all sidecar entries and compact `frequency_slots.slots` in-place
    /// back to `fresh_slots_cap` containing only live heap slots (plus an
    /// optional popped `evicted_slot` being reused in-place), with zero
    /// intermediate O(K) allocation overlap. Guarantees subsequent `ByteCap`
    /// decisions match a fresh collector bit-for-bit in both bounded and
    /// unbounded modes.
    fn drain_sidecar_entries(&mut self, evicted_slot: Option<&mut u32>) {
        let Some(sidecar) = self.deferred_tie.as_mut() else {
            return;
        };
        let target_len = self.heap.len() + usize::from(evicted_slot.is_some());
        let target_cap = sidecar.fresh_slots_cap.max(target_len);
        if sidecar.entries.is_empty()
            && sidecar.entries.capacity() == 0
            && self.frequency_slots.slots.capacity() <= target_cap
        {
            return;
        }
        let mut drained = std::mem::take(&mut sidecar.entries);
        sidecar.per_entry_bytes = 0;
        let entries_cap_bytes = drained
            .capacity()
            .saturating_mul(size_of::<HeapCandidate>());
        let mut freed_coord_bytes = 0usize;
        let mut freed_freq_bytes = 0usize;
        for entry in &mut drained {
            let coords = std::mem::take(&mut entry.document.doc_index);
            freed_coord_bytes = freed_coord_bytes
                .saturating_add(coords.capacity().saturating_mul(size_of::<u32>()));
            drop(coords);
            let slot = entry.frequency_slot;
            if let Some(slot_vec) = self.frequency_slots.slots.get_mut(slot as usize) {
                let freed = std::mem::take(slot_vec);
                freed_freq_bytes = freed_freq_bytes.saturating_add(smallvec_heap_bytes(&freed));
                drop(freed);
            }
        }
        // In-place zero-allocation compaction of `frequency_slots.slots`:
        // Live slots (heap + optional `evicted_slot`) and drained sidecar slots
        // form an exact disjoint partition of `0..slots.len()`, so the count of
        // dead holes in `0..target_len` equals the count of tail live slots in
        // `target_len..slots.len()`. Relocate each tail live slot into a hole,
        // truncate to `target_len`, and shrink in-place to `fresh_slots_cap`.
        {
            let mut holes = drained
                .iter()
                .map(|entry| entry.frequency_slot)
                .filter(|&slot| (slot as usize) < target_len);
            let mut heap_vec = std::mem::take(&mut self.heap).into_vec();
            for Reverse(candidate) in &mut heap_vec {
                if (candidate.frequency_slot as usize) >= target_len {
                    let dst = holes
                        .next()
                        .expect("drained sidecar holes must match tail live frequency slots");
                    self.frequency_slots.slots[dst as usize] = std::mem::take(
                        &mut self.frequency_slots.slots[candidate.frequency_slot as usize],
                    );
                    candidate.frequency_slot = dst;
                }
            }
            self.heap = BinaryHeap::from(heap_vec);
            if let Some(evicted_slot_ref) = evicted_slot
                && (*evicted_slot_ref as usize) >= target_len
            {
                let dst = holes
                    .next()
                    .expect("drained sidecar holes must match tail live frequency slots");
                self.frequency_slots.slots[dst as usize] =
                    std::mem::take(&mut self.frequency_slots.slots[*evicted_slot_ref as usize]);
                *evicted_slot_ref = dst;
            }
            debug_assert!(holes.next().is_none());
        }
        drop(drained);

        let old_slots_cap = self.frequency_slots.slots.capacity();
        self.frequency_slots.slots.truncate(target_len);
        self.frequency_slots.slots.shrink_to(target_cap);
        let new_slots_cap = self.frequency_slots.slots.capacity();
        let freed_outer_bytes = old_slots_cap
            .saturating_sub(new_slots_cap)
            .saturating_mul(size_of::<CandidateFreqs>());

        shrink_bytes_clamped(self.results, freed_freq_bytes);
        let freed_scratch = entries_cap_bytes
            .saturating_add(freed_coord_bytes)
            .saturating_add(freed_outer_bytes);
        shrink_bytes_clamped(self.scratch.as_ref(), freed_scratch);
    }

    fn fill_doc_coordinates(&self, doc_index: &mut Vec<u32>, posting_doc_id: u64) -> Result<()> {
        let coord_len = self.tiebreak_coordinates.len();
        if coord_len == 0 {
            return Ok(());
        }
        if self.scratch.is_some() {
            reserve_vec(doc_index, coord_len, self.scratch.as_ref())?;
        } else if doc_index.capacity() < coord_len {
            doc_index.reserve_exact(coord_len - doc_index.len());
        }
        doc_index.extend(
            self.tiebreak_coordinates
                .iter()
                .map(|col| col.value(posting_doc_id as usize)),
        );
        Ok(())
    }

    /// Reserve all optional storage needed for one sidecar-backed admission
    /// (one `sidecar.entries` slot, one frequency slot for `collected_pairs`,
    /// and coordinate storage for `doc_index`). Budget refusals roll back any
    /// newly pushed slot and classify as `Ok(Err(SidecarOverflowReason::ByteCap))`
    /// so the caller transitions cleanly to `Overflow-to-Exclusive`; non-budget
    /// errors propagate unchanged.
    fn try_reserve_sidecar_admission(
        &mut self,
        collected_pairs: &[(u32, u32)],
        doc_index: &mut Vec<u32>,
        posting_doc_id: u64,
    ) -> Result<std::result::Result<u32, SidecarOverflowReason>> {
        let entries_res = {
            let sidecar = self.deferred_tie.as_mut().unwrap();
            reserve_vec(&mut sidecar.entries, 1, self.scratch.as_ref())
        };
        if let Err(err) = entries_res {
            return if FtsSearchMemory::is_budget_error(&err) {
                Ok(Err(SidecarOverflowReason::ByteCap))
            } else {
                Err(err)
            };
        }
        let slot = match self.frequency_slots.push_slice(
            collected_pairs,
            self.scratch.as_ref(),
            self.results,
        ) {
            Ok(slot) => slot,
            Err(err) if FtsSearchMemory::is_budget_error(&err) => {
                return Ok(Err(SidecarOverflowReason::ByteCap));
            }
            Err(err) => return Err(err),
        };
        if let Err(err) = self.fill_doc_coordinates(doc_index, posting_doc_id) {
            self.frequency_slots.pop_last_slot(slot, self.results);
            return if FtsSearchMemory::is_budget_error(&err) {
                Ok(Err(SidecarOverflowReason::ByteCap))
            } else {
                Err(err)
            };
        }
        Ok(Ok(slot))
    }

    fn insert_deferred_tie(
        &mut self,
        mut doc: ScoredDoc,
        doc_length: u32,
        posting_doc_id: u64,
        pairs: impl Iterator<Item = (u32, u32)>,
    ) -> Result<bool> {
        let boost = self
            .deferred_tie
            .as_ref()
            .expect("insert_deferred_tie requires deferred_tie state")
            .config
            .boost;
        let norm_score = normalize_fts_score(apply_search_after_boost(doc.score.0, boost));
        if norm_score.is_nan() {
            return Ok(false);
        }
        doc.score = crate::vector::graph::OrderedFloat(norm_score);
        let tie_key = posting_doc_id;
        let coord_len = self.tiebreak_coordinates.len();

        // Case 0: heap not yet full.
        if self.heap.len() < self.limit {
            reserve_heap(&mut self.heap, self.scratch.as_ref())?;
            self.fill_doc_coordinates(&mut doc.doc_index, posting_doc_id)?;
            let collected_pairs: SmallVec<[(u32, u32); 16]> = pairs.collect();
            let frequency_slot = self.frequency_slots.push_slice(
                &collected_pairs,
                self.scratch.as_ref(),
                self.results,
            )?;
            self.heap.push(Reverse(HeapCandidate {
                document: doc,
                tie_key,
                posting_doc_id,
                doc_length,
                frequency_slot,
            }));
            if self.heap.len() == self.limit
                && let Some(sidecar) = self.deferred_tie.as_mut()
            {
                sidecar.fresh_slots_cap = self.frequency_slots.slots.capacity();
            }
            return Ok(true);
        }

        let Some(worst) = self.heap.peek() else {
            return Err(Error::internal(
                "FTS top-k heap is empty while its nonzero limit is reached",
            ));
        };
        let kth_score = worst.0.document.score.0;

        match norm_score.total_cmp(&kth_score) {
            // Case 1: strictly below k-th score.
            Ordering::Less => Ok(false),
            // Case 2: ties the current k-th score -> admit to sidecar or trigger Overflow-to-Exclusive.
            Ordering::Equal => {
                let already_incomplete = self
                    .deferred_tie
                    .as_ref()
                    .and_then(|s| s.incomplete_tier)
                    .is_some_and(|(tier, _)| tier.to_bits() == kth_score.to_bits());
                if already_incomplete {
                    return Ok(false);
                }
                let collected_pairs: SmallVec<[(u32, u32); 16]> = pairs.collect();
                let added_entry_bytes =
                    fresh_slot_heap_capacity(collected_pairs.len(), self.results.is_some())
                        .saturating_mul(size_of::<(u32, u32)>())
                        .saturating_add(
                            fresh_vec_capacity(coord_len, self.scratch.is_some())
                                .saturating_mul(size_of::<u32>()),
                        );
                let preflight = {
                    let sidecar = self.deferred_tie.as_ref().unwrap();
                    self.preflight_sidecar_admit(sidecar, added_entry_bytes)
                };
                let admission = match preflight {
                    Ok(()) => self.try_reserve_sidecar_admission(
                        &collected_pairs,
                        &mut doc.doc_index,
                        posting_doc_id,
                    )?,
                    Err(reason) => Err(reason),
                };
                let frequency_slot = match admission {
                    Ok(slot) => slot,
                    Err(reason) => {
                        self.drain_sidecar_entries(None);
                        let sidecar = self.deferred_tie.as_mut().unwrap();
                        sidecar.incomplete_tier = Some((kth_score, reason));
                        sidecar.overflow_count = sidecar.overflow_count.saturating_add(1);
                        // Return `true` so `Wand::on_candidate_inserted` immediately
                        // transitions the local floor to `Exclusive`.
                        return Ok(true);
                    }
                };
                let entry_bytes = self
                    .frequency_slots
                    .slots
                    .get(frequency_slot as usize)
                    .map_or(0, smallvec_heap_bytes)
                    .saturating_add(doc.doc_index.capacity().saturating_mul(size_of::<u32>()));
                {
                    let sidecar = self.deferred_tie.as_mut().unwrap();
                    sidecar.entries.push(HeapCandidate {
                        document: doc,
                        tie_key,
                        posting_doc_id,
                        doc_length,
                        frequency_slot,
                    });
                    sidecar.per_entry_bytes = sidecar.per_entry_bytes.saturating_add(entry_bytes);
                }
                debug_assert!(
                    self.sidecar_current_bytes(self.deferred_tie.as_ref().unwrap())
                        <= self.deferred_tie.as_ref().unwrap().config.max_bytes
                );
                Ok(false)
            }
            // Case 3: strictly beats the current k-th score.
            Ordering::Greater => {
                let Some(Reverse(mut evicted)) = self.heap.pop() else {
                    return Err(Error::internal(
                        "FTS top-k heap entry disappeared during replacement",
                    ));
                };
                let new_kth = match self.heap.peek() {
                    Some(next_worst) => {
                        let s = next_worst.0.document.score.0;
                        if s.total_cmp(&norm_score) == Ordering::Less {
                            s
                        } else {
                            norm_score
                        }
                    }
                    None => norm_score,
                };
                if new_kth.total_cmp(&kth_score) == Ordering::Greater {
                    // Case 3a: k-th cutoff strictly advanced -> entire old tier
                    // is obsolete; drain sidecar, compact slots back to `limit`,
                    // clear any prior overflow, and reuse `evicted.frequency_slot`.
                    self.drain_sidecar_entries(Some(&mut evicted.frequency_slot));
                    let sidecar = self.deferred_tie.as_mut().unwrap();
                    sidecar.incomplete_tier = None;
                    let collected_pairs: SmallVec<[(u32, u32); 16]> = pairs.collect();
                    self.frequency_slots.replace_slice(
                        evicted.frequency_slot,
                        &collected_pairs,
                        self.results,
                    )?;
                    doc.doc_index = evicted.document.doc_index;
                    doc.doc_index.clear();
                    self.fill_doc_coordinates(&mut doc.doc_index, posting_doc_id)?;
                    self.heap.push(Reverse(HeapCandidate {
                        document: doc,
                        tie_key,
                        posting_doc_id,
                        doc_length,
                        frequency_slot: evicted.frequency_slot,
                    }));
                    Ok(true)
                } else {
                    // Case 3b: `new_kth == kth_score` -> `evicted` still sits at
                    // the active cutoff tier. Either drop `evicted` if already
                    // overflowed, or preflight the complete transaction (retaining
                    // `evicted` in sidecar AND admitting the incoming winner)
                    // BEFORE allocating any slot.
                    let already_incomplete = self
                        .deferred_tie
                        .as_ref()
                        .and_then(|s| s.incomplete_tier)
                        .is_some_and(|(tier, _)| tier.to_bits() == kth_score.to_bits());
                    if already_incomplete {
                        let collected_pairs: SmallVec<[(u32, u32); 16]> = pairs.collect();
                        self.frequency_slots.replace_slice(
                            evicted.frequency_slot,
                            &collected_pairs,
                            self.results,
                        )?;
                        doc.doc_index = evicted.document.doc_index;
                        doc.doc_index.clear();
                        self.fill_doc_coordinates(&mut doc.doc_index, posting_doc_id)?;
                        self.heap.push(Reverse(HeapCandidate {
                            document: doc,
                            tie_key,
                            posting_doc_id,
                            doc_length,
                            frequency_slot: evicted.frequency_slot,
                        }));
                        return Ok(false);
                    }

                    let collected_pairs: SmallVec<[(u32, u32); 16]> = pairs.collect();
                    let evicted_slot_bytes = self
                        .frequency_slots
                        .slots
                        .get(evicted.frequency_slot as usize)
                        .map_or(0, smallvec_heap_bytes)
                        .saturating_add(
                            evicted
                                .document
                                .doc_index
                                .capacity()
                                .saturating_mul(size_of::<u32>()),
                        );
                    let preflight = {
                        let sidecar = self.deferred_tie.as_ref().unwrap();
                        self.preflight_sidecar_admit(sidecar, evicted_slot_bytes)
                    };
                    let admission = match preflight {
                        Ok(()) => self.try_reserve_sidecar_admission(
                            &collected_pairs,
                            &mut doc.doc_index,
                            posting_doc_id,
                        )?,
                        Err(reason) => Err(reason),
                    };
                    let frequency_slot = match admission {
                        Ok(slot) => slot,
                        Err(reason) => {
                            self.drain_sidecar_entries(Some(&mut evicted.frequency_slot));
                            let sidecar = self.deferred_tie.as_mut().unwrap();
                            sidecar.incomplete_tier = Some((kth_score, reason));
                            sidecar.overflow_count = sidecar.overflow_count.saturating_add(1);
                            // Reuse `evicted.frequency_slot` in-place: zero new slot
                            // allocation and zero `4096 -> 8192` overshoot!
                            self.frequency_slots.replace_slice(
                                evicted.frequency_slot,
                                &collected_pairs,
                                self.results,
                            )?;
                            doc.doc_index = std::mem::take(&mut evicted.document.doc_index);
                            doc.doc_index.clear();
                            self.fill_doc_coordinates(&mut doc.doc_index, posting_doc_id)?;
                            self.heap.push(Reverse(HeapCandidate {
                                document: doc,
                                tie_key,
                                posting_doc_id,
                                doc_length,
                                frequency_slot: evicted.frequency_slot,
                            }));
                            // Return `true` so `Wand::on_candidate_inserted` switches
                            // local pruning to `Exclusive`.
                            return Ok(true);
                        }
                    };

                    // Complete transaction admitted: retain `evicted` in sidecar
                    // and push the incoming winner into the heap.
                    {
                        let sidecar = self.deferred_tie.as_mut().unwrap();
                        sidecar.entries.push(evicted);
                        sidecar.per_entry_bytes =
                            sidecar.per_entry_bytes.saturating_add(evicted_slot_bytes);
                    }
                    self.heap.push(Reverse(HeapCandidate {
                        document: doc,
                        tie_key,
                        posting_doc_id,
                        doc_length,
                        frequency_slot,
                    }));
                    debug_assert!(
                        self.sidecar_current_bytes(self.deferred_tie.as_ref().unwrap())
                            <= self.deferred_tie.as_ref().unwrap().config.max_bytes
                    );
                    Ok(false)
                }
            }
        }
    }

    /// Insert a competitive result. When the heap is full, its evicted entry's
    /// frequency slot is cleared and reused before the replacement is pushed.
    pub(super) fn insert(
        &mut self,
        mut doc: ScoredDoc,
        doc_length: u32,
        posting_doc_id: u64,
        pairs: impl Iterator<Item = (u32, u32)>,
    ) -> Result<bool> {
        if self.limit == 0 {
            return Ok(false);
        }
        if self.heap.len() > self.limit {
            return Err(Error::internal(format!(
                "FTS top-k heap length {} exceeds limit {}",
                self.heap.len(),
                self.limit
            )));
        }
        if self.deferred_tie.is_some() {
            return self.insert_deferred_tie(doc, doc_length, posting_doc_id, pairs);
        }

        let tie_key = if let Some(cfg) = self.search_after {
            let norm_score = normalize_fts_score(apply_search_after_boost(doc.score.0, cfg.boost));
            if norm_score.is_nan() {
                return Ok(false);
            }
            let Some(row_addr) = (cfg.resolve_row_addr)(doc.row_id)? else {
                return Ok(false);
            };
            if let Some(after) = cfg.after
                && !after.accepts(norm_score, row_addr)
            {
                return Ok(false);
            }
            doc.score = crate::vector::graph::OrderedFloat(norm_score);
            row_addr
        } else {
            posting_doc_id
        };

        let coordinates = || {
            self.tiebreak_coordinates
                .iter()
                .map(|col| col.value(posting_doc_id as usize))
        };
        let frequency_slot = if self.heap.len() == self.limit {
            let Some(worst) = self.heap.peek() else {
                return Err(Error::internal(
                    "FTS top-k heap is empty while its nonzero limit is reached",
                ));
            };
            let kth_score = worst.0.document.score.0;
            let kth_tie = worst.0.tie_key;
            let beats_worst = if self.search_after.is_some() {
                match doc.score.0.total_cmp(&kth_score) {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Equal => tie_key
                        .cmp(&kth_tie)
                        .then_with(|| coordinates().cmp(worst.0.document.doc_index.iter().copied()))
                        .is_lt(),
                    std::cmp::Ordering::Less => false,
                }
            } else {
                // Preserve the existing collector semantics for non-finite custom
                // scorer output: only a strictly greater raw f32 replaces k-th.
                doc.score.0.partial_cmp(&kth_score) == Some(std::cmp::Ordering::Greater)
            };
            if !beats_worst {
                return Ok(false);
            }
            let Some(Reverse(evicted)) = self.heap.pop() else {
                return Err(Error::internal(
                    "FTS top-k heap entry disappeared during replacement",
                ));
            };
            doc.doc_index = evicted.document.doc_index;
            doc.doc_index.clear();
            self.fill_doc_coordinates(&mut doc.doc_index, posting_doc_id)?;
            self.frequency_slots
                .replace(evicted.frequency_slot, pairs, self.results)?;
            evicted.frequency_slot
        } else {
            reserve_heap(&mut self.heap, self.scratch.as_ref())?;
            self.fill_doc_coordinates(&mut doc.doc_index, posting_doc_id)?;
            self.frequency_slots
                .push(pairs, self.scratch.as_ref(), self.results)?
        };

        self.heap.push(Reverse(HeapCandidate {
            document: doc,
            tie_key,
            posting_doc_id,
            doc_length,
            frequency_slot,
        }));
        #[cfg(test)]
        if self.search_after.is_some() {
            let len = self.heap.len();
            LAST_SEARCH_AFTER_COLLECTOR_PEAK_LEN.with(|peak| {
                if len > peak.get() {
                    peak.set(len);
                }
            });
        }
        Ok(true)
    }

    pub(super) fn rejects_score(&self, score: f32) -> bool {
        if let Some(sidecar) = &self.deferred_tie {
            let norm = normalize_fts_score(apply_search_after_boost(score, sidecar.config.boost));
            if norm.is_nan() {
                return true;
            }
            if self.heap.len() < self.limit {
                return false;
            }
            let Some(kth_score) = self.heap.peek().map(|entry| entry.0.document.score.0) else {
                return false;
            };
            return match norm.total_cmp(&kth_score) {
                Ordering::Less => true,
                Ordering::Equal => sidecar
                    .incomplete_tier
                    .is_some_and(|(tier, _)| tier.to_bits() == kth_score.to_bits()),
                Ordering::Greater => false,
            };
        }
        if let Some(cfg) = self.search_after {
            let norm = normalize_fts_score(apply_search_after_boost(score, cfg.boost));
            if norm.is_nan() {
                return true;
            }
            if let Some(after) = cfg.after
                && norm.total_cmp(&after.score()) == std::cmp::Ordering::Greater
            {
                return true;
            }
            if self.heap.len() < self.limit {
                return false;
            }
            let Some(kth_score) = self.heap.peek().map(|entry| entry.0.document.score.0) else {
                return false;
            };
            // Under search-after mode, ties at `kth_score` may beat the worst
            // incumbent on `_rowaddr ASC`, so reject only strictly `< kth_score`.
            return norm.total_cmp(&kth_score) == std::cmp::Ordering::Less;
        }
        if self.heap.len() < self.limit {
            return false;
        }
        let Some(kth_score) = self.heap.peek().map(|entry| entry.0.document.score.0) else {
            return false;
        };
        score.partial_cmp(&kth_score) != Some(std::cmp::Ordering::Greater)
    }

    pub(super) fn kth_score_if_full(&self) -> Option<f32> {
        if self.heap.len() == self.limit {
            self.heap.peek().and_then(|entry| {
                let kth = entry.0.document.score.0;
                if let Some(sidecar) = &self.deferred_tie {
                    let boost = sidecar.config.boost;
                    if boost <= 0.0 || !boost.is_finite() {
                        None
                    } else if boost != 1.0 {
                        Some(unboosted_floor(kth, boost))
                    } else {
                        Some(kth)
                    }
                } else {
                    match self.search_after {
                        Some(cfg) if cfg.boost <= 0.0 => None,
                        Some(cfg) if cfg.boost != 1.0 => Some(unboosted_floor(kth, cfg.boost)),
                        _ => Some(kth),
                    }
                }
            })
        } else {
            None
        }
    }

    pub(super) fn threshold_update(
        &self,
        default_mode: CompetitiveFloorMode,
    ) -> Option<ThresholdUpdate> {
        if self.heap.len() != self.limit {
            return None;
        }
        if let Some(sidecar) = &self.deferred_tie {
            let kth_boosted = self.heap.peek()?.0.document.score.0;
            let boost = sidecar.config.boost;
            if boost <= 0.0 || !boost.is_finite() {
                return None;
            }
            let shared_kth = if boost == 1.0 {
                kth_boosted
            } else {
                unboosted_floor(kth_boosted, boost)
            };
            if sidecar
                .incomplete_tier
                .is_some_and(|(tier, _)| tier.to_bits() == kth_boosted.to_bits())
            {
                return Some(ThresholdUpdate {
                    local_kth: unboosted_exclusive_floor(kth_boosted, boost),
                    shared_kth,
                    local_mode: CompetitiveFloorMode::Exclusive,
                });
            }
            return Some(ThresholdUpdate {
                local_kth: shared_kth,
                shared_kth,
                local_mode: CompetitiveFloorMode::Inclusive,
            });
        }
        let kth = self.kth_score_if_full()?;
        Some(ThresholdUpdate {
            local_kth: kth,
            shared_kth: kth,
            local_mode: default_mode,
        })
    }

    /// When a bounded search-after collector has filled all `limit` slots at
    /// the exact exclusive cursor score tier (`worst.score == cursor.score()`),
    /// return the k-th (largest) accepted `_rowaddr` among those ties.
    ///
    /// Because `after.accepts` rejects every document with `score > cursor.score()`,
    /// a full heap whose worst entry sits at `cursor.score()` proves every
    /// entry in the heap sits at `cursor.score()` with `row_addr <= worst.tie_key`.
    /// Under strictly increasing local `_rowaddr`, no later document in this
    /// partition—and no other partition whose `min_row_addr > worst.tie_key` or
    /// `max_row_addr <= cursor.row_addr`—can displace any entry.
    pub(super) fn kth_cursor_tie_row_addr(&self) -> Option<u64> {
        if self.heap.len() != self.limit {
            return None;
        }
        let after = self.search_after?.after?;
        let worst = self.heap.peek()?;
        (worst.0.document.score.0.to_bits() == after.score_bits).then_some(worst.0.tie_key)
    }

    #[cfg(test)]
    pub(super) fn into_candidates<C>(
        self,
        to_candidate: impl FnMut(u64) -> C,
    ) -> Result<Vec<DocCandidate<C>>> {
        self.into_candidates_with_summary(to_candidate)
            .map(|(candidates, _)| candidates)
    }

    pub(super) fn into_candidates_with_summary<C>(
        mut self,
        mut to_candidate: impl FnMut(u64) -> C,
    ) -> Result<(Vec<DocCandidate<C>>, Option<DeferredWandSummary>)> {
        let mut candidates = Vec::new();
        let mut candidates_reserved = false;
        if let Some(sidecar) = self.deferred_tie.as_ref()
            && sidecar.incomplete_tier.is_none()
            && !sidecar.entries.is_empty()
            && self.results.is_some()
        {
            let emit_count = self.heap.len().saturating_add(sidecar.entries.len());
            match reserve_vec(&mut candidates, emit_count, self.results) {
                Ok(()) => candidates_reserved = true,
                Err(err) if FtsSearchMemory::is_budget_error(&err) => {
                    // Optional sidecar buffering fit during insertion, but
                    // materializing the combined candidate vector would exceed
                    // the finite pool. Drain the sidecar, mark the cutoff tier
                    // incomplete, and fall through to emit strictly higher
                    // winners only so Phase 2A performs a bounded replay.
                    let kth_score = self
                        .heap
                        .peek()
                        .ok_or_else(|| {
                            Error::internal(
                                "FTS deferred-tie heap is empty while sidecar has entries",
                            )
                        })?
                        .0
                        .document
                        .score
                        .0;
                    self.drain_sidecar_entries(None);
                    let sidecar = self.deferred_tie.as_mut().unwrap();
                    sidecar.incomplete_tier = Some((kth_score, SidecarOverflowReason::ByteCap));
                    sidecar.overflow_count = sidecar.overflow_count.saturating_add(1);
                }
                Err(err) => return Err(err),
            }
        }

        let Self {
            heap,
            mut frequency_slots,
            deferred_tie,
            scratch,
            results,
            ..
        } = self;

        let (overflow_tier_filter, summary, emit_count, sidecar_entries) =
            if let Some(sidecar) = deferred_tie {
                if let Some((overflow_tier, reason)) = sidecar.incomplete_tier {
                    let mut above_count = 0usize;
                    let mut overflow_tier_heap_count = 0usize;
                    for Reverse(entry) in heap.iter() {
                        if entry.document.score.0.total_cmp(&overflow_tier) == Ordering::Greater {
                            above_count += 1;
                        } else if entry.document.score.0.to_bits() == overflow_tier.to_bits() {
                            overflow_tier_heap_count += 1;
                        }
                    }
                    (
                        Some(overflow_tier),
                        Some(DeferredWandSummary {
                            overflow: Some((overflow_tier, overflow_tier_heap_count, reason)),
                            overflow_count: sidecar.overflow_count,
                        }),
                        above_count,
                        Vec::new(),
                    )
                } else {
                    let count = heap.len().saturating_add(sidecar.entries.len());
                    (
                        None,
                        Some(DeferredWandSummary {
                            overflow: None,
                            overflow_count: sidecar.overflow_count,
                        }),
                        count,
                        sidecar.entries,
                    )
                }
            } else {
                let count = heap.len();
                (None, None, count, Vec::new())
            };

        if !candidates_reserved {
            if results.is_some() {
                reserve_vec(&mut candidates, emit_count, results)?;
            } else {
                candidates.reserve_exact(emit_count);
            }
        }

        for Reverse(entry) in heap.into_vec() {
            if let Some(overflow_tier) = overflow_tier_filter
                && entry.document.score.0.total_cmp(&overflow_tier) != Ordering::Greater
            {
                let skipped = frequency_slots.take(entry.frequency_slot)?;
                let skipped_bytes = smallvec_heap_bytes(&skipped);
                drop(skipped);
                shrink_bytes_clamped(results, skipped_bytes);
                continue;
            }
            candidates.push(DocCandidate {
                document: to_candidate(entry.document.row_id),
                freqs: frequency_slots.take(entry.frequency_slot)?,
                doc_length: entry.doc_length,
                #[cfg(test)]
                score: entry.document.score.0,
            });
        }
        for entry in sidecar_entries {
            candidates.push(DocCandidate {
                document: to_candidate(entry.document.row_id),
                freqs: frequency_slots.take(entry.frequency_slot)?,
                doc_length: entry.doc_length,
                #[cfg(test)]
                score: entry.document.score.0,
            });
        }
        // The heap's allocation and the outer slot vector are gone. The
        // candidate vector and the slots it took stay charged through rescore.
        drop(frequency_slots);
        drop(scratch);
        Ok((candidates, summary))
    }

    #[cfg(test)]
    pub(super) fn num_frequency_slots(&self) -> usize {
        self.frequency_slots.slots.len()
    }

    #[cfg(test)]
    pub(super) fn frequency_slots_capacity(&self) -> usize {
        self.frequency_slots.slots.capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subnormal_exclusive_floor_never_prunes_higher_subnormal_winner() {
        let boost = f32::MIN_POSITIVE;
        let kth_boosted = 0.5 * boost;
        assert!(kth_boosted.is_subnormal());
        let floor = unboosted_exclusive_floor(kth_boosted, boost);
        assert_eq!(floor, 0.0, "subnormal cutoff must never over-prune");
        assert!(
            0.75_f32 > floor && normalize_fts_score(0.75_f32 * boost) > kth_boosted,
            "raw score 0.75 must survive local overflow-to-exclusive pruning"
        );
        assert_eq!(unboosted_exclusive_floor(0.0, boost), 0.0);
    }
}
