// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A conjunction whose every clause is a same-position group, read by
//! document range: in each window of `WINDOW_DOCS` documents each group's
//! members, in member order, add their postings to the group's accumulator
//! across their own block ends, a few instructions a posting instead of a
//! cursor advance a document. The documents every group is on then take the
//! classic loop's per-document rule, score, pairs and insert in document order.
//! Under a floor, the members of least window bound across all groups may be
//! non-essential, as MaxScore splits clauses: they are not read, and are moved
//! only to the documents that pass a bound check, as the classic loop's member
//! split moves them.

use std::ops::Range;

use datafusion_execution::memory_pool::MemoryReservation;
use lance_core::Result;
use smallvec::SmallVec;

use crate::metrics::MetricsCollector;
use crate::scalar::inverted::builder::{BLOCK_SIZE, ScoredDoc};
use crate::scalar::inverted::index::dequantize_doc_length;
use crate::scalar::inverted::query::FtsSearchParams;
use crate::scalar::inverted::scorer::Scorer;
use crate::scalar::inverted::search_memory::{reserve_bytes, reserve_vec};
use crate::scalar::inverted::wand::bounds::{
    next_up_f32, score_sum_cannot_compete, score_sum_upper_bound_factor, widened_score_sum,
};
use crate::scalar::inverted::wand::collector::TopKCollector;
use crate::scalar::inverted::wand::conjunction::member_split_rule;
use crate::scalar::inverted::wand::doc_source::{DocCandidate, WandDocuments};
use crate::scalar::inverted::wand::posting::PostingIterator;
use crate::scalar::inverted::wand::{TERMINATED_DOC_ID, Wand};
use crate::scalar::inverted::{DocInfo, FtsSearchMemory, QueryPosting, RawDocInfo};

use super::clause_score;

/// Documents a window spans. Lucene's `BooleanScorer` accumulates its windows
/// over 2,048 documents too; on the densest query of `invert_fuzzy_and_search`
/// (`benches/inverted.rs`), 512, 2,048 and 4,096 were measured and 2,048 kept.
const WINDOW_DOCS: usize = 2048;
const WINDOW_WORDS: usize = WINDOW_DOCS / u64::BITS as usize;

/// The most members a group on this path may have: the members on a document
/// are the bits of one `u64`. Fuzzy terms expand to at most 50 by default
/// (`FtsSearchParams::new`).
pub(in crate::scalar::inverted) const MAX_WINDOW_GROUP_MEMBERS: usize = u64::BITS as usize;

/// A member expected to hold more than this many postings per candidate
/// document in a window's range is moved to each candidate instead of read
/// through. Of 2, 4, 8, 16 and 32 on the three queries of
/// `invert_fuzzy_and_search`, 2 to 8 read within 1% of the fewest
/// instructions, 16 and 32 up to 4% more.
const PROBE_POSTINGS_PER_CANDIDATE: u64 = 8;

/// After `n` windows in a row that do not split, the next `2^n - 1` skip the
/// split test, `n` at most this. Of 2, 3, 4 and 6 on the first two queries of
/// `invert_fuzzy_and_search`, where no window splits, 3 to 6 read within 0.4%
/// of the fewest instructions and 2 up to 0.8% more. On fuzzy queries for an
/// identifier beside its near-universal subwords under `preserve_original`,
/// where every window after the first splits, each value split the same
/// windows.
const MAX_SPLIT_MISSES: u32 = 3;

/// One group's postings in the current window, by document slot
/// (`doc - window start`).
struct GroupAccumulator {
    /// Bit `m` set when member `m` is on the document.
    members_on: Box<[u64]>,
    /// The block bounds of the members on the document, summed in `f64` in
    /// member order, as `conservative_score_sum` sums them.
    bound_sums: Box<[f64]>,
    /// The slots with at least one member.
    occupied: [u64; WINDOW_WORDS],
    /// Each member's postings in the window, member after member and each in
    /// document order: the document's slot and the frequency.
    slots: Vec<u16>,
    freqs: Vec<u32>,
    /// The block bound of each posting in `slots`, kept while the group has a
    /// non-essential member: its bound on a document then sums the members on
    /// it in member order, those moved there included.
    bounds: Vec<f32>,
    /// The members the window's split leaves unread (bit `m` for member `m`),
    /// and their window bounds summed in `f64`.
    non_essential: u64,
    non_essential_sum: f64,
    /// Where each member's postings start in `slots`, one more for the end.
    starts: Vec<usize>,
    /// Each member's next posting for pass B, which reads documents in order.
    cursors: Vec<usize>,
    /// Members moved to the candidates instead of read through.
    #[cfg(test)]
    probes: usize,
}

impl GroupAccumulator {
    /// Add each essential member's postings on the documents of `range` (slots
    /// from `base`), in member order. A member streams them, or, given
    /// `candidates` (the slots every earlier group is on and their probe
    /// cost), is moved to each candidate when its expected postings in the
    /// range cost more.
    fn fill<S: Scorer + ?Sized>(
        &mut self,
        members: &mut [PostingIterator],
        scorer: &S,
        base: u32,
        range: Range<u64>,
        candidates: Option<(&[u64; WINDOW_WORDS], u64)>,
        memory: Option<&MemoryReservation>,
    ) -> Result<()> {
        for (member_index, member) in members.iter_mut().enumerate() {
            self.starts[member_index] = self.slots.len();
            if (self.non_essential >> member_index) & 1 == 1
                || member.current_doc_id().is_none_or(|doc| doc >= range.end)
            {
                continue;
            }
            // A member adds at most one posting per document of the window.
            reserve_vec(&mut self.slots, WINDOW_DOCS, memory)?;
            reserve_vec(&mut self.freqs, WINDOW_DOCS, memory)?;
            if self.non_essential != 0 {
                reserve_vec(&mut self.bounds, WINDOW_DOCS, memory)?;
            }
            let bit = 1_u64 << member_index;
            match candidates {
                Some((candidates, probe_cost))
                    if probe_cost < member.cost() as u64 * (range.end - range.start) =>
                {
                    self.probe_member(member, bit, scorer, base, candidates);
                }
                _ => {
                    if member.current_doc_id().is_some_and(|doc| doc < range.start) {
                        member.next_doc_id(range.start, false);
                    }
                    self.stream_member(member, bit, scorer, base, range.end);
                }
            }
        }
        self.starts[members.len()] = self.slots.len();
        self.cursors.copy_from_slice(&self.starts[..members.len()]);
        Ok(())
    }

    /// Add `member`'s postings before `end`, decoding its next block when it
    /// crosses a block end, and leave it on its first document from `end` on.
    fn stream_member<S: Scorer + ?Sized>(
        &mut self,
        member: &mut PostingIterator,
        bit: u64,
        scorer: &S,
        base: u32,
        end: u64,
    ) {
        if let QueryPosting::Singleton(ref singleton) = member.list {
            if member.current_doc_id().is_some_and(|doc| doc < end) {
                member.block_idx = 0;
                let bound = member.block_max_score(scorer);
                debug_assert!(
                    singleton.doc_id >= base,
                    "a member is moved to the window first"
                );
                let slot = (singleton.doc_id - base) as u16;
                self.slots.push(slot);
                self.freqs.push(singleton.frequency);
                if self.non_essential != 0 {
                    self.bounds.push(bound);
                }
                let slot = usize::from(slot);
                self.members_on[slot] |= bit;
                self.bound_sums[slot] += f64::from(bound);
                self.occupied[slot / 64] |= 1 << (slot % 64);
                member.index = 1;
                member.block_idx = 0;
                member.current_doc = None;
            }
            return;
        }
        let QueryPosting::Compressed(ref list) = member.list else {
            unreachable!("a window group's members are compressed");
        };
        let shift = list.block_shift();
        while member.current_doc_id().is_some_and(|doc| doc < end) {
            let block_idx = member.index >> shift;
            member.block_idx = block_idx;
            // The bound of the block a posting comes from, as the classic
            // `doc_max_score` reads it with the member on that posting.
            let bound = member.block_max_score(scorer);
            // SAFETY: the member owns its live state cell, and no other
            // reference to it is live while its block is decoded.
            let state = unsafe { &*member.ensure_compressed_block_ptr(list, block_idx) };
            let (docs, freqs) = (state.doc_ids.as_slice(), state.freqs.as_slice());
            let first = member.index & list.block_mask();
            let stop = if docs.last().is_some_and(|&doc| u64::from(doc) < end) {
                docs.len()
            } else {
                first + docs[first..].partition_point(|&doc| u64::from(doc) < end)
            };
            // Copy the run first, then mark its slots: the two simple loops
            // cost fewer instructions a posting than one loop doing both.
            let run_start = self.slots.len();
            self.slots.extend(docs[first..stop].iter().map(|&doc| {
                debug_assert!(doc >= base, "a member is moved to the window first");
                (doc - base) as u16
            }));
            self.freqs.extend_from_slice(&freqs[first..stop]);
            if self.non_essential != 0 {
                self.bounds.resize(self.slots.len(), bound);
            }
            for &slot in &self.slots[run_start..] {
                let slot = usize::from(slot);
                self.members_on[slot] |= bit;
                self.bound_sums[slot] += f64::from(bound);
                self.occupied[slot / 64] |= 1 << (slot % 64);
            }
            // Every block but the last is full: past the run the member is on
            // a posting here, the next block's first, or past its last.
            member.index = (block_idx << shift) + stop;
            member.block_idx = member.index >> shift;
            member.current_doc = match docs.get(stop) {
                Some(&doc_id) => Some((doc_id, freqs[stop])),
                None => (member.index < list.length as usize)
                    .then(|| (list.block_least_doc_id(member.block_idx), 0)),
            }
            .map(|(doc_id, frequency)| DocInfo::Raw(RawDocInfo { doc_id, frequency }));
        }
    }

    /// Move `member` to each candidate slot in turn and add its posting there.
    fn probe_member<S: Scorer + ?Sized>(
        &mut self,
        member: &mut PostingIterator,
        bit: u64,
        scorer: &S,
        base: u32,
        candidates: &[u64; WINDOW_WORDS],
    ) {
        #[cfg(test)]
        {
            self.probes += 1;
        }
        for (word, &bits) in candidates.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let slot = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let doc = u64::from(base) + slot as u64;
                if member.current_doc_id().is_some_and(|at| at < doc) {
                    member.next_doc_id(doc, false);
                }
                match member.current_doc_id() {
                    None => return,
                    Some(at) if at == doc => {
                        let bound = member.block_max_score(scorer);
                        self.members_on[slot] |= bit;
                        self.bound_sums[slot] += f64::from(bound);
                        self.occupied[slot / 64] |= 1 << (slot % 64);
                        self.slots.push(slot as u16);
                        self.freqs
                            .push(member.doc().map_or(0, |info| info.frequency()));
                        if self.non_essential != 0 {
                            self.bounds.push(bound);
                        }
                    }
                    Some(_) => {}
                }
            }
        }
    }

    /// The frequency of `member`'s posting on `slot`, which it is on; pass B
    /// asks for each member's slots in ascending order.
    fn frequency_on(&mut self, member: usize, slot: usize) -> u32 {
        let (cursor, end) = (self.cursors[member], self.starts[member + 1]);
        let at = if usize::from(self.slots[cursor]) == slot {
            cursor
        } else {
            cursor + self.slots[cursor..end].partition_point(|&at| usize::from(at) < slot)
        };
        debug_assert!(
            at < end && usize::from(self.slots[at]) == slot,
            "a member on a document has a posting there"
        );
        self.cursors[member] = at + 1;
        self.freqs[at]
    }

    /// The group's term on `slot`: a fold from `0.0` in member order over the
    /// members on the document (with the non-essential ones in `caught`, moved
    /// there), as the classic `group_score`; each member's `(term_index,
    /// frequency)` goes to `pairs`, as `current_term_freqs`.
    fn term<S: Scorer + ?Sized>(
        &mut self,
        members: &[PostingIterator],
        slot: usize,
        caught: u64,
        scorer: &S,
        (norm_addend, doc_length): (Option<f32>, u32),
        pairs: &mut Vec<(u32, u32)>,
    ) -> f32 {
        let mut on = self.members_on[slot] | caught;
        let mut score = 0.0_f32;
        while on != 0 {
            let member = on.trailing_zeros() as usize;
            on &= on - 1;
            let frequency = if (caught >> member) & 1 == 1 {
                members[member].doc().map_or(0, |info| info.frequency())
            } else {
                self.frequency_on(member, slot)
            };
            score += clause_score(&members[member], scorer, frequency, norm_addend, doc_length);
            pairs.push((members[member].term_index(), frequency));
        }
        score
    }

    /// The group's bound on `slot`: `doc_max_score`'s sum over the members on
    /// the document of the bounds of their blocks there, and over the
    /// non-essential members, which may be there too, of their window bounds;
    /// one step up then covers the other order, as in the classic member split.
    fn doc_bound(&self, slot: usize) -> f32 {
        let num_on = (self.members_on[slot] | self.non_essential).count_ones() as usize;
        let bound = widened_score_sum(num_on, self.bound_sums[slot] + self.non_essential_sum);
        if self.non_essential == 0 {
            bound
        } else {
            next_up_f32(bound)
        }
    }

    /// Move each non-essential member to `doc` unless it is past it, as
    /// `probe_member` moves a member; returns those now on it.
    fn catch_up(&self, members: &mut [PostingIterator], doc: u64) -> u64 {
        let (mut caught, mut bits) = (0, self.non_essential);
        while bits != 0 {
            let member = &mut members[bits.trailing_zeros() as usize];
            if member.current_doc_id().is_some_and(|at| at < doc) {
                member.next_doc_id(doc, false);
            }
            if member.current_doc_id() == Some(doc) {
                caught |= bits.isolate_lowest_one();
            }
            bits &= bits - 1;
        }
        caught
    }

    /// The group's bound on `slot` with the non-essential members in `caught`
    /// on it: `doc_max_score`'s sum over the members on the document, in
    /// member order, of the bounds of their blocks there.
    fn caught_up_bound<S: Scorer + ?Sized>(
        &self,
        members: &[PostingIterator],
        slot: usize,
        caught: u64,
        scorer: &S,
    ) -> f32 {
        let on = self.members_on[slot] | caught;
        let (mut sum, mut bits) = (0.0_f64, on);
        while bits != 0 {
            let member = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let (cursor, end) = (self.cursors[member], self.starts[member + 1]);
            sum += f64::from(if (caught >> member) & 1 == 1 {
                members[member].block_max_score(scorer)
            } else {
                let at = self.slots[cursor..end].partition_point(|&at| usize::from(at) < slot);
                self.bounds[cursor + at]
            });
        }
        widened_score_sum(on.count_ones() as usize, sum)
    }

    /// Reset the slots the window touched.
    fn clear(&mut self) {
        for (word, bits) in self.occupied.iter_mut().enumerate() {
            while *bits != 0 {
                let slot = word * 64 + bits.trailing_zeros() as usize;
                *bits &= *bits - 1;
                self.members_on[slot] = 0;
                self.bound_sums[slot] = 0.0;
            }
        }
        self.slots.clear();
        self.freqs.clear();
        self.bounds.clear();
    }
}

impl<'a, S: Scorer, D: WandDocuments> Wand<'a, S, D> {
    /// MaxScore's essential / non-essential split (`maxscore.rs`) over the
    /// members of every group in the window before `end`: the members of least
    /// window bound, across all groups, become non-essential while the
    /// per-document rule, each group at its non-essential members' widened sum
    /// (one step up for `doc_max_score`'s order), rejects a document holding
    /// only those. The rule is monotone in each group's count and sum and the
    /// floor only rises within a window, so a document that can compete holds
    /// an essential member. Returns whether the window splits.
    fn split_window_members(
        &self,
        groups: &mut [GroupAccumulator],
        end: u64,
        by_bound: &mut Vec<u64>,
    ) -> bool {
        by_bound.clear();
        let mut group_costs: SmallVec<[u64; 8]> = SmallVec::from_elem(0, groups.len());
        for (clause, (posting, group)) in self.lead.iter().zip(groups.iter_mut()).enumerate() {
            (group.non_essential, group.non_essential_sum) = (0, 0.0);
            for (member_index, member) in posting.group_members().iter().enumerate() {
                if member.current_doc_id().is_some_and(|doc| doc < end) {
                    // Ascending by bound, then clause and member; a negative
                    // bound's sign bit sorts it last.
                    let bound = member.window_max_score(Some(end - 1), &self.scorer);
                    by_bound.push(
                        u64::from(bound.to_bits()) << 32 | (clause << 8 | member_index) as u64,
                    );
                    group_costs[clause] += member.cost() as u64;
                }
            }
        }
        by_bound.sort_unstable();
        let mut group_bounds: SmallVec<[f32; 8]> = SmallVec::from_elem(0.0, groups.len());
        let mut non_essential_cost = 0;
        for &key in by_bound.iter() {
            let (bound, clause, member) = (
                f32::from_bits((key >> 32) as u32),
                (key as usize & 0xFF_FFFF) >> 8,
                key & 0xFF,
            );
            // A bound that is not finite and non-negative ends the split.
            if !(0.0..f32::INFINITY).contains(&bound) {
                break;
            }
            let group = &mut groups[clause];
            let sum = group.non_essential_sum + f64::from(bound);
            let num = group.non_essential.count_ones() as usize + 1;
            let group_bound = next_up_f32(widened_score_sum(num, sum));
            if !member_split_rule(&group_bounds, clause, self.threshold, self.floor_mode)(
                group_bound,
            ) {
                break;
            }
            (group.non_essential, group.non_essential_sum) =
                (group.non_essential | 1 << member, sum);
            group_bounds[clause] = group_bound;
            non_essential_cost += self.lead[clause].group_members()[member as usize].cost() as u64;
        }
        // The window splits when its candidates, at most the essential members'
        // postings, are fewer than an unsplit window's, at most the least
        // group's postings, and when moving the non-essential members to those
        // candidates costs less than reading them, by the same ratio as a probe;
        // all estimated from list lengths. A group with no non-essential member
        // therefore keeps the window unsplit, where the probes of `fill` already
        // move the later groups' members.
        let essential_cost = group_costs.iter().sum::<u64>() - non_essential_cost;
        let is_split = essential_cost < group_costs.iter().copied().min().unwrap_or(0)
            && essential_cost * PROBE_POSTINGS_PER_CANDIDATE < non_essential_cost;
        if !is_split {
            for group in groups.iter_mut() {
                (group.non_essential, group.non_essential_sum) = (0, 0.0);
            }
        }
        is_split
    }

    /// The conjunction of same-position groups, window by window of
    /// `WINDOW_DOCS` documents. The first group in `lead` (the cheapest) reads
    /// the whole window; each later group reads only the range between the
    /// first and the last document the earlier groups share, and a member
    /// sparse beside those documents is moved to each of them instead.
    pub(in crate::scalar::inverted::wand) fn and_group_window_search(
        &mut self,
        params: &FtsSearchParams,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<DocCandidate<D::Candidate>>> {
        // `search` has already answered a limit of zero.
        let limit = params.limit.unwrap_or(usize::MAX);
        let num_lists = self.lead.len();
        debug_assert!(
            (self.lead.iter())
                .all(|posting| posting.group_members().len() <= MAX_WINDOW_GROUP_MEMBERS),
            "a member's presence is one bit of a `u64`"
        );
        // The window splits members itself, and has no score-first window.
        self.has_splittable_groups = false;
        self.invalidate_score_first_and_window();
        self.score_first_and_enabled = false;
        let mut score_order = (0..num_lists).collect::<Vec<_>>();
        score_order.sort_unstable_by_key(|&index| {
            let posting = &self.lead[index];
            (posting.position, posting.token_id)
        });
        let mut groups = (self.lead.iter())
            .map(|posting| GroupAccumulator {
                members_on: vec![0; WINDOW_DOCS].into_boxed_slice(),
                bound_sums: vec![0.0; WINDOW_DOCS].into_boxed_slice(),
                occupied: [0; WINDOW_WORDS],
                slots: Vec::new(),
                freqs: Vec::new(),
                bounds: Vec::new(),
                non_essential: 0,
                non_essential_sum: 0.0,
                starts: vec![0; posting.group_members().len() + 1],
                cursors: vec![0; posting.group_members().len()],
                #[cfg(test)]
                probes: 0,
            })
            .collect::<Vec<_>>();
        let num_members = (self.lead.iter()).map(|posting| posting.group_members().len());
        let mut by_bound = Vec::with_capacity(num_members.sum());
        let mut terms: SmallVec<[f32; 8]> = SmallVec::from_elem(0.0, num_lists);
        let mut doc_bounds: SmallVec<[f32; 8]> = SmallVec::from_elem(0.0, num_lists);
        let mut caught: SmallVec<[u64; 8]> = SmallVec::from_elem(0, num_lists);
        let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(num_lists * 4);
        let workspace_memory = self.memory.map(FtsSearchMemory::reservation);
        reserve_bytes(
            workspace_memory.as_ref(),
            (groups.iter())
                .map(|group| {
                    (group.members_on.len() + group.bound_sums.len()) * size_of::<u64>()
                        + (group.starts.len() + group.cursors.len()) * size_of::<usize>()
                })
                .sum::<usize>()
                + groups.capacity() * size_of::<GroupAccumulator>()
                + score_order.capacity() * size_of::<usize>()
                + by_bound.capacity() * size_of::<u64>()
                + pairs.capacity() * size_of::<(u32, u32)>(),
        )?;
        let num_docs = (self.documents.len() as u64).max(1);
        let upper_bound_factor = score_sum_upper_bound_factor(num_lists);
        let mut candidates = TopKCollector::new_with_search_after(
            limit,
            std::cmp::min(limit, BLOCK_SIZE * 10),
            self.search_after,
            self.tiebreak_coordinates,
            self.memory,
            self.candidate_memory,
        );
        let mut num_comparisons: usize = 0;
        let mut norm_k = None;
        let (mut split_misses, mut windows_to_skip) = (0_u32, 0_u32);

        let Some(mut target) = (self.lead.iter()).try_fold(0, |target: u64, posting| {
            Some(target.max(posting.current_doc_id()?))
        }) else {
            return Ok(vec![]);
        };
        'window: loop {
            if self.max_doc_id_exclusive.is_some_and(|max| target >= max) {
                break;
            }
            #[cfg(test)]
            {
                self.and_window_stats.windows_sliced += 1;
            }
            self.raise_to_shared_floor(params.wand_factor);
            if self.cursor_tie_prunes_remaining() {
                break;
            }
            if self.threshold > 0.0 {
                target = self.and_advance_target(target);
            }
            if self.max_doc_id_exclusive.is_some_and(|max| target >= max) {
                break;
            }
            // Past the last document: `TERMINATED_DOC_ID`, or a window end at 2^32.
            let Ok(base) = u32::try_from(target) else {
                break;
            };
            let mut end = (target + WINDOW_DOCS as u64).min(u64::from(u32::MAX) + 1);
            if let Some(max) = self.max_doc_id_exclusive {
                end = end.min(max);
            }
            // A window that does not split reads every member, so skipping the
            // test changes no result; a skipped window follows one that did not
            // split, whose test left every group's non-essential set empty.
            let is_split = self.threshold > 0.0
                && if windows_to_skip > 0 {
                    windows_to_skip -= 1;
                    #[cfg(test)]
                    {
                        self.and_window_stats.group_windows_split_test_skipped += 1;
                    }
                    false
                } else if self.split_window_members(&mut groups, end, &mut by_bound) {
                    (split_misses, windows_to_skip) = (0, 0);
                    true
                } else {
                    split_misses = (split_misses + 1).min(MAX_SPLIT_MISSES);
                    windows_to_skip = (1 << split_misses) - 1;
                    false
                };
            caught.fill(0);
            #[cfg(test)]
            {
                let stats = &mut self.and_window_stats;
                if is_split {
                    (stats.split_tests_skipped_before_a_split)
                        .get_or_insert(stats.group_windows_split_test_skipped);
                }
                stats.windows_with_non_essential_members += usize::from(is_split);
                stats.group_members_non_essential += (groups.iter())
                    .map(|group| group.non_essential.count_ones() as usize)
                    .sum::<usize>();
            }

            // Fill the groups in `lead` order while every document of the
            // window may still hold all of them; `shared` keeps the slots
            // every group filled so far is on. Split, the groups show only
            // their essential members, and a candidate holds one of them.
            let mut next_target = Some(end);
            let mut range = target..end;
            let mut shared = [u64::MAX; WINDOW_WORDS];
            let mut essential = [0; WINDOW_WORDS];
            for (clause, group) in groups.iter_mut().enumerate() {
                let probe_cost = (clause > 0 && !is_split).then(|| {
                    let num_shared = shared.iter().map(|bits| u64::from(bits.count_ones()));
                    num_shared.sum::<u64>() * PROBE_POSTINGS_PER_CANDIDATE * num_docs
                });
                group.fill(
                    self.lead[clause].group_members_mut(),
                    &self.scorer,
                    base,
                    range.clone(),
                    probe_cost.map(|probe_cost| (&shared, probe_cost)),
                    workspace_memory.as_ref(),
                )?;
                if is_split {
                    for (bits, occupied) in essential.iter_mut().zip(&group.occupied) {
                        *bits |= occupied;
                    }
                    continue;
                }
                for (bits, occupied) in shared.iter_mut().zip(&group.occupied) {
                    *bits &= occupied;
                }
                let first_word = shared.iter().position(|&bits| bits != 0);
                let last_word = shared.iter().rposition(|&bits| bits != 0);
                let (Some(first_word), Some(last_word)) = (first_word, last_word) else {
                    // No document here holds every group so far (`shared` is
                    // empty); the next is at or after this group's members' next.
                    next_target = (self.lead[clause].group_members().iter())
                        .filter_map(PostingIterator::current_doc_id)
                        .min()
                        .map(|doc| doc.max(end));
                    break;
                };
                let first_slot = first_word * 64 + shared[first_word].trailing_zeros() as usize;
                let last_slot = last_word * 64 + 63 - shared[last_word].leading_zeros() as usize;
                range = target + first_slot as u64..target + last_slot as u64 + 1;
            }
            if is_split {
                shared = essential;
            }

            // Pass B: the classic loop's per-document rule, score, pairs and
            // insert, in document order.
            for (word, &bits) in shared.iter().enumerate() {
                let mut bits = bits;
                while bits != 0 {
                    let slot = word * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let doc = base + slot as u32;
                    #[cfg(test)]
                    {
                        self.and_window_stats.group_window_documents += 1;
                    }
                    // The rule first with every group at its bound here (the
                    // first clause's term is at most its bound), from what the
                    // window holds, so most documents need neither the
                    // non-essential members nor a term.
                    if self.threshold > 0.0 {
                        for (bound, group) in doc_bounds.iter_mut().zip(&groups) {
                            *bound = group.doc_bound(slot);
                        }
                        if score_sum_cannot_compete(
                            doc_bounds[0],
                            doc_bounds[1..]
                                .iter()
                                .map(|&bound| f64::from(bound))
                                .sum::<f64>(),
                            self.threshold,
                            upper_bound_factor,
                            self.floor_mode,
                        ) {
                            #[cfg(test)]
                            {
                                self.and_window_stats.per_document_rejections += 1;
                            }
                            continue;
                        }
                    }
                    if is_split {
                        let mut is_on_every_group = true;
                        for ((group, posting), caught) in
                            groups.iter().zip(&mut self.lead).zip(caught.iter_mut())
                        {
                            *caught = group.catch_up(posting.group_members_mut(), u64::from(doc));
                            is_on_every_group &= (group.members_on[slot] | *caught) != 0;
                        }
                        #[cfg(test)]
                        {
                            self.and_window_stats.member_catch_ups += 1;
                        }
                        if !is_on_every_group {
                            continue;
                        }
                    }
                    let norm = match norm_k.get_or_insert_with(|| self.norm_k_cache()) {
                        Some((norms, cache)) => {
                            let code = norms[doc as usize];
                            (Some(cache[code as usize]), dequantize_doc_length(code))
                        }
                        None => match self.documents.scoring_norms() {
                            Some(norms) => (None, dequantize_doc_length(norms[doc as usize])),
                            None => (None, self.documents.scoring_num_tokens(doc)),
                        },
                    };
                    pairs.clear();
                    let lead_term = groups[0].term(
                        self.lead[0].group_members(),
                        slot,
                        caught[0],
                        &self.scorer,
                        norm,
                        &mut pairs,
                    );
                    // `and_candidate_cannot_beat_threshold`: the first clause
                    // exact, each later one at its bound here.
                    if self.threshold > 0.0 {
                        for (clause, group) in groups.iter().enumerate().skip(1) {
                            if group.non_essential != 0 {
                                doc_bounds[clause] = group.caught_up_bound(
                                    self.lead[clause].group_members(),
                                    slot,
                                    caught[clause],
                                    &self.scorer,
                                );
                            }
                        }
                        if score_sum_cannot_compete(
                            lead_term,
                            doc_bounds[1..]
                                .iter()
                                .map(|&bound| f64::from(bound))
                                .sum::<f64>(),
                            self.threshold,
                            upper_bound_factor,
                            self.floor_mode,
                        ) {
                            #[cfg(test)]
                            {
                                self.and_window_stats.per_document_rejections += 1;
                            }
                            continue;
                        }
                    }
                    #[cfg(test)]
                    {
                        self.and_window_stats.candidates_returned += 1;
                    }
                    num_comparisons += 1;
                    let Some(document_key) = self.documents.document_key_for_doc_id(doc) else {
                        continue;
                    };
                    terms[0] = lead_term;
                    for (clause, posting) in self.lead.iter().enumerate().skip(1) {
                        terms[clause] = groups[clause].term(
                            posting.group_members(),
                            slot,
                            caught[clause],
                            &self.scorer,
                            norm,
                            &mut pairs,
                        );
                    }
                    let score =
                        (score_order.iter()).fold(0.0_f32, |score, &clause| score + terms[clause]);
                    if candidates.insert(
                        ScoredDoc::new(document_key, score),
                        norm.1,
                        u64::from(doc),
                        pairs.iter().copied(),
                    )? && self.on_candidate_inserted(&candidates, params.wand_factor)
                    {
                        for group in &mut groups {
                            group.clear();
                        }
                        break 'window;
                    }
                }
            }
            for group in &mut groups {
                group.clear();
            }
            match next_target {
                Some(next) if next != TERMINATED_DOC_ID => target = next,
                _ => break 'window,
            }
        }
        #[cfg(test)]
        {
            self.and_window_stats.group_members_probed +=
                groups.iter().map(|group| group.probes).sum::<usize>();
        }

        metrics.record_comparisons(num_comparisons);

        candidates.into_candidates(|key| self.documents.candidate_from_key(key))
    }
}
