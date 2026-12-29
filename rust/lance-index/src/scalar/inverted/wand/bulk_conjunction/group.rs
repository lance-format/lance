// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A same-position group of two members on the bulk AND path. In each window
//! the group gives the merge kernels one list built from its members' slices:
//! the essential member's when the member split holds (no document with only
//! the other member can compete), otherwise the union of both. After the
//! merge each match learns which members are on it, so pass B bounds, scores,
//! records and parks the group as the doc-at-a-time loop does.

use crate::scalar::inverted::encoding::MAX_POSTING_BLOCK_SIZE;
use crate::scalar::inverted::scorer::Scorer;
use crate::scalar::inverted::wand::bounds::{
    CompetitiveFloorMode, conservative_score_sum, score_sum_cannot_compete,
    score_sum_upper_bound_factor,
};
use crate::scalar::inverted::wand::conjunction::member_split_rule;
use crate::scalar::inverted::wand::posting::{PostingIterator, find_next_geq};
use crate::scalar::inverted::{DocInfo, QueryPosting, RawDocInfo};

use super::{BlockDocs, BlockSlice, WindowFreqs, clause_score, first_doc_from, slice_block};

/// A member's offset in its block on a match where it is not on the document.
const ABSENT: u16 = u16::MAX;

/// What the group leaves of a window.
pub(super) enum GroupWindow {
    /// The group's list for the merge is ready (`BulkGroup::window_list`).
    Merge,
    /// No document in the window can compete; the next window starts after
    /// this one, or at `jump_to` when that is later.
    Skip { jump_to: u64 },
    /// Neither member has a document left.
    Exhausted,
}

/// A same-position group of two members and its state in the current window.
pub(super) struct BulkGroup {
    /// The group's slot in `lead`.
    pub(super) clause: usize,
    is_split_allowed: bool,
    /// Each member's slice of the window, and the block sliced last with the
    /// end of that slice.
    slices: [BlockSlice; 2],
    slice_prev: [(usize, usize); 2],
    /// The member whose slice is the group's list; `None` for the union.
    source: Option<usize>,
    /// The union of both slices, and each entry's offset in each member's block.
    union_docs: Vec<u32>,
    union_offsets: Vec<[u16; 2]>,
    /// Each match's offset in each member's block.
    match_offsets: Vec<[u16; 2]>,
    /// Each member's decoded frequencies, set when a match holds the member.
    member_freqs: [WindowFreqs; 2],
    /// Each clause's block bound in the window, the group's slot at both
    /// members' sum.
    clause_bounds: Vec<f32>,
    /// The group's bound on a document by the members on it (bit `m` for
    /// member `m`), summed as `doc_max_score` sums it.
    doc_bounds: [f32; 4],
    /// Windows with the split in force, of them those without an essential
    /// document, and unions cut at one block's worth.
    #[cfg(test)]
    pub(super) split_windows: usize,
    #[cfg(test)]
    pub(super) windows_without_essential: usize,
    #[cfg(test)]
    pub(super) union_cuts: usize,
}

impl BulkGroup {
    pub(super) fn new(clause: usize, is_split_allowed: bool, num_clauses: usize) -> Self {
        let empty = BlockSlice {
            docs: BlockDocs::Slice(std::ptr::null()),
            len: 0,
            lo: 0,
            hi: 0,
            block_start: 0,
        };
        Self {
            clause,
            is_split_allowed,
            slices: [empty; 2],
            slice_prev: [(usize::MAX, 0); 2],
            source: None,
            union_docs: Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
            union_offsets: Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
            match_offsets: Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
            member_freqs: [WindowFreqs::None; 2],
            clause_bounds: vec![0.0; num_clauses],
            doc_bounds: [0.0; 4],
            #[cfg(test)]
            split_windows: 0,
            #[cfg(test)]
            windows_without_essential: 0,
            #[cfg(test)]
            union_cuts: 0,
        }
    }

    /// Heap bytes the group holds, for the search's reservation. None of its
    /// buffers grows: a window's list and matches fit one block.
    pub(super) fn retained_bytes(&self) -> usize {
        self.union_docs.capacity() * size_of::<u32>()
            + (self.union_offsets.capacity() + self.match_offsets.capacity())
                * size_of::<[u16; 2]>()
            + self.clause_bounds.capacity() * size_of::<f32>()
    }

    /// Slice both members to `[target, win_end]`, read the window's bounds,
    /// take the member split when the window starts under a floor, and choose
    /// the group's list: the split's essential member, the only member with
    /// documents in the window, or the union of both.
    pub(super) fn enter_window<S: Scorer + ?Sized>(
        &mut self,
        lead: &mut [Box<PostingIterator>],
        scorer: &S,
        target: u32,
        win_end: &mut u64,
        floor: Option<(f32, CompetitiveFloorMode)>,
    ) -> GroupWindow {
        let win_end32 = u32::try_from(*win_end).unwrap_or(u32::MAX);
        let members = lead[self.clause].group_members();
        for (member, (slice, prev)) in members
            .iter()
            .zip(self.slices.iter_mut().zip(&mut self.slice_prev))
        {
            *slice = slice_block(member, prev, target, win_end32);
        }
        self.read_bounds(lead, scorer);
        // Over both members: one with no document in the window may still be
        // the essential one, and then no document in it can compete.
        let mut essential = None;
        if let Some((threshold, floor_mode)) = floor
            && self.is_split_allowed
        {
            let rule = member_split_rule(&self.clause_bounds, self.clause, threshold, floor_mode);
            // Where a zero bound can compete, no member is non-essential.
            if rule(0.0)
                && lead[self.clause].split_members_in_window(scorer, *win_end, |_| true, rule)
            {
                essential = lead[self.clause].split_essential_members().first().copied();
            }
        }
        let has_docs = self.slices.map(|slice| slice.lo < slice.hi);
        #[cfg(test)]
        {
            self.split_windows += usize::from(essential.is_some());
            self.windows_without_essential +=
                usize::from(essential.is_some_and(|member| !has_docs[member]));
        }
        match (essential, has_docs) {
            // The split holds for this window only.
            (Some(member), _) if !has_docs[member] => GroupWindow::Skip { jump_to: 0 },
            (Some(member), _) => {
                self.source = Some(member);
                GroupWindow::Merge
            }
            (None, [true, true]) => {
                self.source = None;
                self.merge_slices(win_end);
                GroupWindow::Merge
            }
            (None, [false, false]) => {
                let members = lead[self.clause].group_members();
                let next_doc = (members.iter().zip(&self.slices))
                    .filter_map(|(member, slice)| first_doc_from(member, slice, slice.hi))
                    .min();
                match next_doc {
                    Some(doc) => GroupWindow::Skip {
                        jump_to: u64::from(doc),
                    },
                    None => GroupWindow::Exhausted,
                }
            }
            (None, [has_first, _]) => {
                self.source = Some(usize::from(!has_first));
                GroupWindow::Merge
            }
        }
    }

    /// Put each member's cursor on its first document after the window, so
    /// the shared window advance bounds the group by the members that can be
    /// in the next window. Run at the window's end, after the position checks
    /// that park the members. Nothing on this path reads its frequency.
    pub(super) fn leave_window(&self, posting: &mut PostingIterator) {
        let members = posting.group_members_mut();
        for (member, slice) in members.iter_mut().zip(&self.slices) {
            let next_doc = first_doc_from(member, slice, slice.hi);
            member.current_doc = next_doc.map(|doc_id| {
                DocInfo::Raw(RawDocInfo {
                    doc_id,
                    frequency: 0,
                })
            });
        }
    }

    /// Park the group and each member on match `index`, document `doc`, so
    /// the position check reads the members on it as the doc-at-a-time loop
    /// does. A member not on it stays after the window or on an earlier match.
    pub(super) fn park_members(&self, posting: &mut PostingIterator, index: usize, doc: u32) {
        let offsets = self.match_offsets[index];
        let members = posting.group_members_mut().iter_mut().zip(&self.slices);
        for ((member, slice), (offset, freq)) in
            members.zip(offsets.into_iter().zip(self.freqs_on_match(index)))
        {
            if let Some(frequency) = freq {
                member.index = slice.block_start + usize::from(offset);
                member.current_doc = Some(DocInfo::Raw(RawDocInfo {
                    doc_id: doc,
                    frequency,
                }));
            }
        }
        posting.current_doc = Some(DocInfo::Raw(RawDocInfo {
            doc_id: doc,
            frequency: 0,
        }));
    }

    /// The group's list for the merge: documents, first and end offsets.
    pub(super) fn window_list(&self) -> (BlockDocs, usize, usize) {
        match self.source {
            Some(member) => {
                let slice = &self.slices[member];
                (slice.docs, slice.lo, slice.hi)
            }
            None => (
                BlockDocs::Slice(self.union_docs.as_ptr()),
                0,
                self.union_docs.len(),
            ),
        }
    }

    /// The window's block bounds: every clause and member is on the block
    /// that holds the window.
    fn read_bounds<S: Scorer + ?Sized>(&mut self, lead: &[Box<PostingIterator>], scorer: &S) {
        let members = lead[self.clause].group_members();
        let member_bounds: [f32; 2] =
            std::array::from_fn(|member| members[member].block_max_score(scorer));
        self.doc_bounds = std::array::from_fn(|on_doc| {
            conservative_score_sum(
                (0..2)
                    .filter(|member| (on_doc >> member) & 1 == 1)
                    .map(|member| member_bounds[member]),
            )
        });
        for (clause, (bound, posting)) in self.clause_bounds.iter_mut().zip(lead).enumerate() {
            *bound = if clause == self.clause {
                self.doc_bounds[3]
            } else {
                posting.block_max_score(scorer)
            };
        }
    }

    /// The block bounds of the clauses after the first, summed; the group's
    /// at both members' sum.
    pub(super) fn others_block_max(&self) -> f64 {
        self.clause_bounds[1..]
            .iter()
            .map(|bound| f64::from(*bound))
            .sum()
    }

    /// Whether the group's slot in `others_block_max` bounds its term on every
    /// document: with no negative or non-finite member bound, no set of
    /// members sums higher than both.
    pub(super) fn bounds_every_member_set(&self) -> bool {
        self.doc_bounds[1..3]
            .iter()
            .all(|bound| (0.0..f32::INFINITY).contains(bound))
    }

    /// Merge both slices into `union_docs`, at most one block's worth since the
    /// kernels record offsets as `u8`; a longer union ends the window at its
    /// last document kept, and both members resume after it.
    fn merge_slices(&mut self, win_end: &mut u64) {
        self.union_docs.clear();
        self.union_offsets.clear();
        let [first, second] = self.slices;
        let doc_at = |slice: &BlockSlice, offset: usize| {
            // SAFETY: the slice holds a live decoded block of at least `hi`
            // documents or a by-value singleton doc ID.
            (offset < slice.hi).then(|| unsafe { slice.docs.get_unchecked(offset) })
        };
        let (mut i, mut j) = (first.lo, second.lo);
        while self.union_docs.len() < MAX_POSTING_BLOCK_SIZE {
            let (first_doc, second_doc) = (doc_at(&first, i), doc_at(&second, j));
            let Some(doc) = first_doc.into_iter().chain(second_doc).min() else {
                break;
            };
            let (is_first, is_second) = (first_doc == Some(doc), second_doc == Some(doc));
            self.union_docs.push(doc);
            self.union_offsets.push([
                if is_first { i as u16 } else { ABSENT },
                if is_second { j as u16 } else { ABSENT },
            ]);
            i += usize::from(is_first);
            j += usize::from(is_second);
        }
        if (i < first.hi || j < second.hi)
            && let Some(&last) = self.union_docs.last()
        {
            #[cfg(test)]
            {
                self.union_cuts += 1;
            }
            *win_end = u64::from(last);
            for (member, hi) in [i, j].into_iter().enumerate() {
                self.slices[member].hi = hi;
                self.slice_prev[member].1 = hi;
            }
        }
    }

    /// After the merge: each match's member offsets, the member that is not
    /// the list found on the matches only, and the frequencies of every member
    /// on a match.
    pub(super) fn locate_members(&mut self, posting: &PostingIterator, docs: &[u32], offs: &[u8]) {
        let group_offs = offs
            .iter()
            .skip(self.clause)
            .step_by(self.clause_bounds.len());
        self.match_offsets.clear();
        match self.source {
            None => {
                let union_offsets = &self.union_offsets;
                self.match_offsets
                    .extend(group_offs.map(|&off| union_offsets[usize::from(off)]));
            }
            Some(member) => {
                // A forward walk of the other member's slice over the
                // ascending matches.
                let other = self.slices[1 - member];
                let other_singleton_doc: [u32; 1];
                let other_docs_ptr = match other.docs {
                    BlockDocs::Slice(ptr) => ptr,
                    BlockDocs::Singleton(doc) => {
                        other_singleton_doc = [doc];
                        other_singleton_doc.as_ptr()
                    }
                };
                let mut pos = other.lo;
                for (&doc, &off) in docs.iter().zip(group_offs) {
                    let mut offsets = [ABSENT; 2];
                    offsets[member] = u16::from(off);
                    if pos < other.hi {
                        // SAFETY: `pos < hi`, and `hi` documents of the other
                        // member's live decoded block (or stack-bound singleton
                        // array) are readable.
                        pos = unsafe { find_next_geq(other_docs_ptr, pos, other.hi, doc) };
                        // SAFETY: read only below `hi`, as above.
                        if pos < other.hi && unsafe { *other_docs_ptr.add(pos) } == doc {
                            offsets[1 - member] = pos as u16;
                        }
                    }
                    self.match_offsets.push(offsets);
                }
            }
        }
        let mut is_on_a_match = [false; 2];
        for offsets in &self.match_offsets {
            for (is_on, offset) in is_on_a_match.iter_mut().zip(offsets) {
                *is_on |= *offset != ABSENT;
            }
        }
        let members = posting.group_members().iter().zip(is_on_a_match);
        for (freqs, (member, is_on)) in self.member_freqs.iter_mut().zip(members) {
            if is_on {
                *freqs = match &member.list {
                    QueryPosting::Compressed(list) => {
                        // SAFETY: each member owns its live state cell, and its doc-ID
                        // block is prepared, so decoding the frequencies keeps the
                        // buffer the slices point into.
                        let state =
                            unsafe { &*member.ensure_compressed_block_ptr(list, member.block_idx) };
                        WindowFreqs::Slice(state.freqs.as_ptr())
                    }
                    QueryPosting::Singleton(singleton) => {
                        WindowFreqs::Singleton(singleton.frequency)
                    }
                    QueryPosting::Plain(_) => {
                        unreachable!("a bulk group's members are compressed");
                    }
                };
            }
        }
    }

    /// Each member's frequency on match `index`, `None` where it is absent.
    fn freqs_on_match(&self, index: usize) -> [Option<u32>; 2] {
        let offsets = self.match_offsets[index];
        std::array::from_fn(|member| {
            (offsets[member] != ABSENT).then(|| {
                // SAFETY: `locate_members` set the frequencies of every member
                // on a match, and the offset lies in its decoded block.
                unsafe { self.member_freqs[member].get_unchecked(usize::from(offsets[member])) }
            })
        })
    }

    /// The group's term on match `index`: a fold from `0.0` in member order
    /// over the members on the document, as the classic `group_score`.
    pub(super) fn term_score<S: Scorer + ?Sized>(
        &self,
        posting: &PostingIterator,
        index: usize,
        scorer: &S,
        norm_addend: Option<f32>,
        doc_length: u32,
    ) -> f32 {
        let members = posting.group_members().iter();
        members
            .zip(self.freqs_on_match(index))
            .fold(0.0_f32, |score, (member, freq)| match freq {
                Some(freq) => score + clause_score(member, scorer, freq, norm_addend, doc_length),
                None => score,
            })
    }

    /// `(term_index, frequency)` of each member on match `index`, in member
    /// order, as the classic `current_term_freqs`.
    pub(super) fn member_pairs<'a>(
        &self,
        posting: &'a PostingIterator,
        index: usize,
    ) -> impl Iterator<Item = (u32, u32)> + 'a {
        let members = posting.group_members().iter();
        members
            .zip(self.freqs_on_match(index))
            .filter_map(|(member, freq)| Some((member.term_index(), freq?)))
    }

    /// The classic per-document rule (`and_candidate_cannot_beat_threshold`)
    /// on match `index` with the first clause's exact score: every later
    /// clause at its block bound, the group at its members' on the document.
    pub(super) fn cannot_compete(
        &self,
        index: usize,
        first_score: f32,
        threshold: f32,
        floor_mode: CompetitiveFloorMode,
    ) -> bool {
        let offsets = self.match_offsets[index];
        let on_doc = usize::from(offsets[0] != ABSENT) | (usize::from(offsets[1] != ABSENT) << 1);
        let remaining_upper_bound = (1..self.clause_bounds.len())
            .map(|clause| {
                f64::from(if clause == self.clause {
                    self.doc_bounds[on_doc]
                } else {
                    self.clause_bounds[clause]
                })
            })
            .sum::<f64>();
        score_sum_cannot_compete(
            first_score,
            remaining_upper_bound,
            threshold,
            score_sum_upper_bound_factor(self.clause_bounds.len()),
            floor_mode,
        )
    }
}
