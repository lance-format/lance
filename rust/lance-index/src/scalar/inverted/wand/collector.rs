// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Top-k result collection with reusable (term, frequency) slots.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use lance_core::{Error, Result};

use crate::scalar::inverted::builder::ScoredDoc;

use super::doc_source::DocCandidate;

/// Top-k heap entry: (scored doc, doc length, posting doc id, frequency slot).
/// The (term, freq) pairs live outside the heap so heap churn moves a compact
/// tuple instead of a `Vec`.
type TopKHeap = BinaryHeap<Reverse<(ScoredDoc, u32, u64, u32)>>;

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

    fn push(&mut self, pairs: impl Iterator<Item = (u32, u32)>) -> Result<u32> {
        let slot = u32::try_from(self.slots.len()).map_err(|_| {
            Error::internal(format!(
                "FTS top-k frequency slot count {} exceeds u32::MAX",
                self.slots.len()
            ))
        })?;
        self.slots.push(pairs.collect());
        Ok(slot)
    }

    fn replace(&mut self, slot: u32, pairs: impl Iterator<Item = (u32, u32)>) -> Result<()> {
        let num_slots = self.slots.len();
        let slot = self.slots.get_mut(slot as usize).ok_or_else(|| {
            Error::internal(format!(
                "FTS top-k frequency slot {slot} is out of bounds for {num_slots} slots"
            ))
        })?;
        slot.clear();
        slot.extend(pairs);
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

/// How many candidates tying the k-th score a collector may hold past `limit`
/// when tie retention is on. See [`TopKCollector::retaining_ties`].
///
/// **Why there is a cap at all.** Retention needs the competitive floor to be
/// inclusive, which stops pruning documents that score exactly at the cutoff,
/// so every tied document reaches `insert`. Holding all of them is unbounded
/// in the one direction this whole path exists to avoid: a query whose matches
/// all score alike -- a single term over documents of equal length and term
/// frequency, say -- would retain the entire match set, each entry carrying
/// its own `(term, frequency)` list. That is the candidate materialization
/// being removed, reintroduced by another route. The cap keeps a collector's
/// memory at `limit + TIE_RETENTION_LIMIT` whatever the corpus or query does.
///
/// **What the size buys.** The two guarantees retention provides cost very
/// different amounts:
///
///   - *Pagination stays consistent* -- a wider `limit` extends the narrower
///     answer rather than reshuffling it -- from **one** slot of slack,
///     whatever the size of the tie. One spare candidate is enough for the
///     caller's re-cut to advance by a row per page. This is the property a
///     user notices, and it survives ties of any size.
///   - *The k kept are the lowest k by the caller's own key* only while the
///     tie fits in the budget. Past it the partition falls back to its own
///     posting order for that tie, which is what every partition did before
///     retention existed.
///
/// So this constant is a comfortable margin for the second guarantee on
/// ordinary ties, not a threshold the first depends on. Lowering it degrades
/// exactness for large ties; it does not reintroduce the paging bug.
pub(super) const TIE_RETENTION_LIMIT: usize = 32;

/// One retained tie, owning its `(term, frequency)` pairs rather than a slot.
/// The slots are sized for the live top-k, and a tie set is dropped whole as
/// soon as the k-th score rises, so there is nothing to reuse.
type RetainedTie = (ScoredDoc, u32, u64, Vec<(u32, u32)>);

/// Owns the top-k heap and the frequency slots referenced by its entries.
pub(super) struct TopKCollector {
    limit: usize,
    heap: TopKHeap,
    frequency_slots: FrequencySlots,
    /// Candidates equal to the current k-th score, held only when retention is
    /// on; see [`Self::retaining_ties`]. Empty otherwise, so a collector that
    /// did not opt in returns exactly `limit` candidates as it always has.
    ties: Vec<RetainedTie>,
    retain_ties: bool,
}

impl TopKCollector {
    pub(super) fn new(limit: usize, initial_capacity: usize) -> Self {
        let initial_capacity = initial_capacity.min(limit);
        Self {
            limit,
            heap: BinaryHeap::with_capacity(initial_capacity),
            frequency_slots: FrequencySlots::with_capacity(initial_capacity),
            ties: Vec::new(),
            retain_ties: false,
        }
    }

    /// Also hold up to [`TIE_RETENTION_LIMIT`] candidates that tie the k-th
    /// score, so a caller that ranks by something other than posting order can
    /// settle the tie itself.
    ///
    /// A partition breaks a tie at its cutoff by posting doc id, which is only
    /// the row-address order the caller emits in when the partition's documents
    /// were written in scan order -- consolidation, the parallel build pipeline
    /// and any remap all leave the two out of step. Dropping the tie here would
    /// therefore discard the member the caller's own order would have kept.
    ///
    /// Only exact ties at the k-th score are held, so the published threshold
    /// stays the k-th score: widening the heap instead would lower that
    /// threshold and cost the term split its selectivity. Reaching a tie does
    /// need the competitive floor to be inclusive, which the caller arranges
    /// (`Wand::with_tie_retention`) -- that admits the scores equal to the
    /// floor and nothing below it.
    ///
    /// **Opt in only where the caller cuts again on its own identity.** The
    /// output then carries more than `limit` candidates, which a caller that
    /// treats it as the final top-k would surface as too many rows.
    pub(super) fn retaining_ties(mut self, retain: bool) -> Self {
        self.retain_ties = retain;
        self
    }

    /// Insert a competitive result. When the heap is full, its evicted entry's
    /// frequency slot is cleared and reused before the replacement is pushed.
    pub(super) fn insert(
        &mut self,
        doc: ScoredDoc,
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

        let frequency_slot = if self.heap.len() == self.limit {
            let Some(kth_score) = self.heap.peek().map(|entry| entry.0.0.score.0) else {
                return Err(Error::internal(
                    "FTS top-k heap is empty while its nonzero limit is reached",
                ));
            };
            // Preserve the existing collector semantics for non-finite custom
            // scorer output: only a strictly greater raw f32 replaces k-th.
            match doc.score.0.partial_cmp(&kth_score) {
                Some(std::cmp::Ordering::Greater) => {}
                Some(std::cmp::Ordering::Equal) if self.admits_tie() => {
                    self.ties
                        .push((doc, doc_length, posting_doc_id, pairs.collect()));
                    return Ok(false);
                }
                _ => return Ok(false),
            }
            let Some(Reverse((_, _, _, frequency_slot))) = self.heap.pop() else {
                return Err(Error::internal(
                    "FTS top-k heap entry disappeared during replacement",
                ));
            };
            // The k-th score only rises, so everything tied to the old one is
            // now strictly below the cutoff and can never be competitive again.
            self.ties.clear();
            self.frequency_slots.replace(frequency_slot, pairs)?;
            frequency_slot
        } else {
            self.frequency_slots.push(pairs)?
        };

        self.heap
            .push(Reverse((doc, doc_length, posting_doc_id, frequency_slot)));
        Ok(true)
    }

    /// Whether [`Self::insert`] would certainly discard `score` -- a cheap
    /// short-circuit for callers that would otherwise build a candidate's
    /// frequency list first.
    ///
    /// It must stay in step with `insert`: while retention still has budget, a
    /// score tying the k-th is kept, so reporting it as rejected here would
    /// drop the tie before `insert` ever saw it.
    pub(super) fn rejects_score(&self, score: f32) -> bool {
        if self.heap.len() < self.limit {
            return false;
        }
        let Some(kth_score) = self.heap.peek().map(|entry| entry.0.0.score.0) else {
            return false;
        };
        match score.partial_cmp(&kth_score) {
            Some(std::cmp::Ordering::Greater) => false,
            Some(std::cmp::Ordering::Equal) => !self.admits_tie(),
            _ => true,
        }
    }

    /// Whether a candidate tying the k-th score would still be retained.
    fn admits_tie(&self) -> bool {
        self.retain_ties && self.ties.len() < TIE_RETENTION_LIMIT
    }

    pub(super) fn kth_score_if_full(&self) -> Option<f32> {
        if self.heap.len() == self.limit {
            self.heap.peek().map(|entry| entry.0.0.score.0)
        } else {
            None
        }
    }

    pub(super) fn into_candidates<C>(
        self,
        mut to_candidate: impl FnMut(u64) -> C,
    ) -> Result<Vec<DocCandidate<C>>> {
        let Self {
            heap,
            mut frequency_slots,
            ties,
            ..
        } = self;
        let mut candidates = Vec::with_capacity(heap.len() + ties.len());
        for Reverse((doc, doc_length, posting_doc_id, frequency_slot)) in heap {
            candidates.push(DocCandidate {
                document: to_candidate(doc.row_id),
                posting_doc_id,
                freqs: frequency_slots.take(frequency_slot)?,
                doc_length,
            });
        }
        // Retained ties are candidates too: the caller cuts to `limit` on its
        // own identity once they are resolved. Empty unless retention is on.
        for (doc, doc_length, posting_doc_id, freqs) in ties {
            candidates.push(DocCandidate {
                document: to_candidate(doc.row_id),
                posting_doc_id,
                freqs,
                doc_length,
            });
        }
        Ok(candidates)
    }

    #[cfg(test)]
    pub(super) fn num_frequency_slots(&self) -> usize {
        self.frequency_slots.slots.len()
    }
}
