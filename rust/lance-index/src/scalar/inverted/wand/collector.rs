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

use crate::scalar::inverted::FtsSearchMemory;
use crate::scalar::inverted::builder::ScoredDoc;
use crate::scalar::inverted::query::{FtsSearchAfter, normalize_fts_score};
use crate::scalar::inverted::search_memory::{reserve_heap, reserve_vec};

use super::doc_source::DocCandidate;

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
/// result reuses its slot and retained `Vec` capacity, so memory stays bounded
/// by the live top-k rather than every historical heap admission.
struct FrequencySlots {
    slots: Vec<Vec<(u32, u32)>>,
}

impl FrequencySlots {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
        }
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
            let mut slot_frequencies = Vec::new();
            Self::fill(&mut slot_frequencies, pairs, frequencies)?;
            slot_frequencies
        } else {
            pairs.collect()
        };
        self.slots.push(slot_frequencies);
        Ok(slot)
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
        Self::fill(slot, pairs, reservation)
    }

    fn fill(
        slot: &mut Vec<(u32, u32)>,
        pairs: impl Iterator<Item = (u32, u32)>,
        reservation: Option<&MemoryReservation>,
    ) -> Result<()> {
        if reservation.is_none() {
            slot.extend(pairs);
        } else {
            for pair in pairs {
                reserve_vec(slot, 1, reservation)?;
                slot.push(pair);
            }
        }
        Ok(())
    }

    fn take(&mut self, slot: u32) -> Result<Vec<(u32, u32)>> {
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

/// Owns the top-k heap and the frequency slots referenced by its entries.
pub(super) struct TopKCollector<'a> {
    limit: usize,
    heap: TopKHeap,
    frequency_slots: FrequencySlots,
    search_after: Option<SearchAfterConfig<'a>>,
    tiebreak_coordinates: &'a [UInt32Array],
    scratch: Option<MemoryReservation>,
    results: Option<&'a MemoryReservation>,
}

impl<'a> TopKCollector<'a> {
    #[cfg(test)]
    pub(super) fn new(limit: usize, initial_capacity: usize) -> Self {
        Self::new_with_search_after(limit, initial_capacity, None, &[], None, None)
    }

    pub(super) fn new_with_search_after(
        limit: usize,
        initial_capacity: usize,
        search_after: Option<SearchAfterConfig<'a>>,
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
            tiebreak_coordinates,
            scratch,
            results,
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
            self.frequency_slots
                .replace(evicted.frequency_slot, pairs, self.results)?;
            doc.doc_index = evicted.document.doc_index;
            doc.doc_index.clear();
            evicted.frequency_slot
        } else {
            reserve_heap(&mut self.heap, self.scratch.as_ref())?;
            self.frequency_slots
                .push(pairs, self.scratch.as_ref(), self.results)?
        };

        if !self.tiebreak_coordinates.is_empty() {
            reserve_vec(
                &mut doc.doc_index,
                self.tiebreak_coordinates.len(),
                self.scratch.as_ref(),
            )?;
            doc.doc_index.extend(coordinates());
        }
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
                match self.search_after {
                    Some(cfg) if cfg.boost <= 0.0 => None,
                    Some(cfg) if cfg.boost != 1.0 => Some(unboosted_floor(kth, cfg.boost)),
                    _ => Some(kth),
                }
            })
        } else {
            None
        }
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

    pub(super) fn into_candidates<C>(
        self,
        mut to_candidate: impl FnMut(u64) -> C,
    ) -> Result<Vec<DocCandidate<C>>> {
        let Self {
            heap,
            mut frequency_slots,
            scratch,
            results,
            ..
        } = self;
        let into_candidates = heap.into_iter().map(|Reverse(entry)| {
            Ok(DocCandidate {
                document: to_candidate(entry.document.row_id),
                freqs: frequency_slots.take(entry.frequency_slot)?,
                doc_length: entry.doc_length,
                #[cfg(test)]
                score: entry.document.score.0,
            })
        });
        if results.is_none() {
            return into_candidates.collect();
        }
        let mut candidates = Vec::new();
        reserve_vec(&mut candidates, into_candidates.len(), results)?;
        for candidate in into_candidates {
            candidates.push(candidate?);
        }
        // The heap's allocation and the outer slot vector are gone. The
        // candidate vector and the slots it took stay charged through rescore.
        drop(frequency_slots);
        drop(scratch);
        Ok(candidates)
    }

    #[cfg(test)]
    pub(super) fn num_frequency_slots(&self) -> usize {
        self.frequency_slots.slots.len()
    }
}
