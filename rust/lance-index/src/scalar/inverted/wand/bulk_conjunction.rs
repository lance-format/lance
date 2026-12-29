// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bulk conjunction: block-wise AND over decompressed posting blocks.

use arrow_array::Array;
use lance_core::Result;
use smallvec::SmallVec;

use crate::metrics::MetricsCollector;
use crate::scalar::inverted::builder::{BLOCK_SIZE, ScoredDoc};
use crate::scalar::inverted::encoding::MAX_POSTING_BLOCK_SIZE;
use crate::scalar::inverted::index::dequantize_doc_length;
use crate::scalar::inverted::query::FtsSearchParams;
use crate::scalar::inverted::scorer::{Scorer, bm25_doc_weight_with_norm};
use crate::scalar::inverted::search_memory::{reserve_bytes, reserve_vec};
use crate::scalar::inverted::{DocInfo, FtsSearchMemory, QueryPosting, RawDocInfo};

use super::WideWindowMode;
use super::bounds::{
    CompetitiveFloorMode, exclusive_partial_score_limit, score_sum_cannot_compete,
    score_sum_upper_bound_factor, widened_score_sum,
};
use super::collector::TopKCollector;
use super::doc_source::{DocCandidate, WandDocuments};
#[cfg(target_arch = "x86_64")]
use super::posting::find_next_geq_avx2;
#[cfg(target_arch = "aarch64")]
use super::posting::find_next_geq_neon;
use super::posting::{PackedDeltaSeek, PostingIterator, find_next_geq, find_next_geq_scalar};
use super::posting_reuse::{PostingReuse, replay_logical_offsets};
use super::wide_window::{WIDE_MAX_SPAN, WideState, wide_auto_gate, wide_gate_inputs};
use super::{TERMINATED_DOC_ID, Wand, intersection};

mod group;
mod group_window;

use group::{BulkGroup, GroupWindow};
pub(super) use group_window::MAX_WINDOW_GROUP_MEMBERS;

/// At most 16 logical clauses may share postings or open wide windows.
///
/// Detection and column movement are O(C²). Phrase wide windows keep three
/// matrices of 4+4+8-byte rows; with a 256-row cap, 16 clauses use at most
/// 64 KiB. Grouped queries, search-after pagination, and searches outside
/// this budget stay on the original unshared narrow windows.
pub(super) const SHARED_AND_MAX_LOGICAL_CLAUSES: usize = 16;

impl<'a, S: Scorer, D: WandDocuments> Wand<'a, S, D> {
    /// True when reuse and wide windows are admitted: at most 16 logical
    /// clauses, no search-after pagination, and no memory reservation.
    fn shared_and_admitted(&self) -> bool {
        self.lead.len() <= SHARED_AND_MAX_LOGICAL_CLAUSES
            && self.search_after.is_none()
            && self.max_doc_id_exclusive.is_none()
            && self.memory.is_none()
            && self.candidate_memory.is_none()
    }

    /// Bulk conjunction search. The window ends at the nearest next-block
    /// boundary across the clauses, so within a window every clause
    /// contributes exactly one decompressed block and the intersection is a
    /// plain merge over `u32` slices — the per-candidate cost drops from a
    /// full `PostingIterator::next` call per clause to a couple of loads.
    /// Window skipping, per-candidate pruning, scoring, and heap semantics
    /// mirror the classic loop exactly, so results are identical. A group of
    /// two members gives the kernels one list per window (`BulkGroup`).
    pub(super) fn and_bulk_search(
        &mut self,
        params: &FtsSearchParams,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<DocCandidate<D::Candidate>>> {
        let limit = params.limit.unwrap_or(usize::MAX);
        if limit == 0 {
            return Ok(vec![]);
        }
        // One instance per case, so a conjunction without a group runs no
        // group test in its window and candidate loops. An ungrouped query
        // without a shared source keeps `HAS_REUSE = false` and `reuse = None`.
        // Ordinary queries that cannot open a wide window take an instance
        // whose `ALLOW_WIDE` flag is false, so that monomorphization contains
        // neither wide scratch nor the per-window wide check.
        match self
            .lead
            .iter()
            .position(|posting| posting.has_grouped_terms())
        {
            Some(clause) => {
                self.and_bulk_search_with::<true, false, false>(params, metrics, Some(clause), None)
            }
            None => {
                // Searches outside the shared-AND budget skip reuse.
                let reuse = if self.shared_and_admitted() {
                    PostingReuse::detect(&self.lead)
                } else {
                    None
                };
                match reuse.as_ref() {
                    Some(reuse) => self.and_bulk_search_with::<false, true, true>(
                        params,
                        metrics,
                        None,
                        Some(reuse),
                    ),
                    None if self.should_open_wide(None) => {
                        self.and_bulk_search_with::<false, false, true>(params, metrics, None, None)
                    }
                    None => self
                        .and_bulk_search_with::<false, false, false>(params, metrics, None, None),
                }
            }
        }
    }

    /// Query-level wide-window admission, honoring `LANCE_FTS_WIDE_WINDOW`
    /// (`Off`, `Auto`, `On`) without relaxing any safety boundary.
    ///
    /// Grouped clauses never call this helper: they take the grouped
    /// instance, which is compiled without wide windows.
    fn should_open_wide(&self, reuse: Option<&PostingReuse>) -> bool {
        if self.wide_window_mode == WideWindowMode::Off {
            return false;
        }
        let num_phys = reuse.map_or(self.lead.len(), PostingReuse::physical_count);
        let wide_supported = num_phys >= 2
            && self.shared_and_admitted()
            && !self.has_grouped_terms
            && self
                .lead
                .iter()
                .all(|posting| posting.is_compressed() && !posting.has_grouped_terms());
        if self.wide_window_mode == WideWindowMode::On {
            return wide_supported;
        }
        if !wide_supported {
            return false;
        }
        let (lead_cost, max_follower_cost, block_size) = wide_gate_inputs(&self.lead, reuse);
        wide_auto_gate(
            lead_cost,
            max_follower_cost,
            block_size,
            self.documents.len() as u64,
        )
    }

    /// Prepare a fresh, ungrouped narrow window. On a low bound, leave the
    /// narrow or wide skip window for the caller's `and_advance_target`.
    #[inline]
    pub(super) fn prepare_bulk_narrow_window(&mut self, target: u32) -> Option<(u64, f64)> {
        let (first, followers) = self.lead.split_first_mut()?;
        let mut end = position_block(first, target);
        // Accumulate in clause order, starting at +0.0 as in conservative_score_sum.
        let mut full = 0.0 + f64::from(first.block_max_score(&self.scorer));
        // The followers' f64::sum starts at -0.0.
        let mut others = -0.0;
        for posting in followers {
            end = end.min(position_block(posting, target));
            let bound = f64::from(posting.block_max_score(&self.scorer));
            full += bound;
            others += bound;
        }
        let max_score = widened_score_sum(self.lead.len(), full);
        if !self.and_window_upper_bound_rejected(max_score) {
            self.up_to = Some(end);
            self.and_max_score = max_score;
            #[cfg(test)]
            {
                self.and_window_stats.windows_narrow += 1;
            }
            Some((end, others))
        } else {
            self.prepare_and_skip_window(u64::from(target), end, max_score);
            None
        }
    }

    fn and_bulk_search_with<
        const HAS_GROUP: bool,
        const HAS_REUSE: bool,
        const ALLOW_WIDE: bool,
    >(
        &mut self,
        params: &FtsSearchParams,
        metrics: &dyn MetricsCollector,
        group_clause: Option<usize>,
        reuse: Option<&PostingReuse>,
    ) -> Result<Vec<DocCandidate<D::Candidate>>> {
        let limit = params.limit.unwrap_or(usize::MAX);
        debug_assert!(!HAS_GROUP || !HAS_REUSE);
        debug_assert!(!HAS_GROUP || !ALLOW_WIDE);
        let reuse = if HAS_REUSE {
            Some(reuse.expect("HAS_REUSE requires a detected PostingReuse"))
        } else {
            None
        };
        debug_assert!(
            self.lead.iter().enumerate().all(|(clause, posting)| {
                !posting.has_grouped_terms()
                    || (group_clause == Some(clause) && posting.group_members().len() == 2)
            }),
            "the bulk AND kernels read each clause's own posting list or a group's two members"
        );
        let num_lists = self.lead.len();
        let phrase_slop = params.phrase_slop;
        // Groups and unproven sources stay on the original per-clause decode.
        // A query with no shared source keeps `None` and the original hot loops.
        // Phrases reuse the same physical decode; each logical clause still
        // parks its own iterator for an independent position cursor.
        //
        // Ordinary wide-capable queries already passed `should_open_wide` at
        // dispatch, so `!HAS_REUSE` skips a second scan. Shared queries keep
        // the runtime decision here. The ordinary narrow instance sets
        // `ALLOW_WIDE` false and never builds wide scratch.
        let wide_enabled = ALLOW_WIDE && (!HAS_REUSE || self.should_open_wide(reuse));
        let wide_always = wide_enabled && self.wide_window_mode == WideWindowMode::On;
        let mut group = group_clause
            .filter(|_| HAS_GROUP)
            .map(|clause| BulkGroup::new(clause, self.lead[clause].may_split_members(), num_lists));
        if group.is_some() {
            // The group's split is taken per window from its members' slices;
            // the doc-at-a-time split would step the members' cursors.
            self.has_splittable_groups = false;
        }
        // A group leading has no frequency block of its own to prune by.
        let has_lead_frequencies = !HAS_GROUP || group_clause != Some(0);
        let merge_lists = reuse.map_or(num_lists, PostingReuse::physical_count);
        let use_pairwise_intersection =
            merge_lists >= 4 && self.lead.iter().all(|posting| posting.has_impacts());
        // The bulk path never evaluates score-first windows, so keep the block
        // advance from preparing suffix bounds it would not use.
        self.invalidate_score_first_and_window();
        self.score_first_and_enabled = false;
        let mut score_order = (0..num_lists).collect::<Vec<_>>();
        score_order.sort_unstable_by_key(|&index| {
            let posting = &self.lead[index];
            (posting.position, posting.token_id)
        });

        // Per-window view of one clause's current block. Raw pointers into the
        // clause's `CompressedState`; valid for the whole window because the
        // block cursor does not move within a window (position decoding writes
        // to separate fields of the same state).
        #[derive(Clone, Copy)]
        struct WindowList {
            docs: *const u32,
            freqs: *const u32,
            // Cursor and exclusive end, as offsets within the block.
            pos: usize,
            end: usize,
            // Absolute posting index of the block's first entry.
            block_start: usize,
        }

        /// Sum one bulk-AND candidate's per-clause BM25 contributions in score
        /// order, a group's term (`group_term`: its slot and its score) at its
        /// place. Nested so it can name the block-local `WindowList`; the
        /// caller may run it before or after position confirmation.
        // Run for every candidate; `#[inline]` no longer inlines it into the
        // search without a group, which then costs a short AND about 1%.
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn window_bm25_score<S: Scorer + ?Sized>(
            lead: &[Box<PostingIterator>],
            wins: &[WindowList],
            offs: &[u8],
            score_order: &[usize],
            scorer: &S,
            norm_addend: Option<f32>,
            doc_length: u32,
            group_term: Option<(usize, f32)>,
        ) -> f32 {
            let mut score = 0.0_f32;
            for &clause_index in score_order {
                if let Some((group_clause, term)) = group_term
                    && group_clause == clause_index
                {
                    score += term;
                    continue;
                }
                let win = &wins[clause_index];
                let off = offs[clause_index];
                // SAFETY: merge kernels record each offset from the matching
                // decoded block; its frequency vector remains live for the window.
                let freq = unsafe { *win.freqs.add(off as usize) };
                score += clause_score(&lead[clause_index], scorer, freq, norm_addend, doc_length);
            }
            score
        }

        // Merge kernels: intersect the window's per-clause slices and record
        // each match as (doc, per-clause block offsets). Hand-specialized for
        // two and three clauses so cursors and bounds stay in registers; the
        // generic kernel covers other widths. Offsets fit u8 because a block
        // holds at most `MAX_POSTING_BLOCK_SIZE` (256) entries. The macro
        // stamps a scalar variant plus x86_64 AVX2 and aarch64 NEON variants
        // — `#[target_feature]` must
        // cover the whole kernel for the vector catch-up scans to inline.
        // Kernels prune a lead doc before any follower advance when its
        // frequency-bucketed score bound (plus the other clauses' block
        // maxes) cannot beat the threshold — the score-first ordering
        // Lucene's conjunction scorer uses, with doc length dropped from the
        // bound so no doc-length load is involved. The bound is monotone
        // (doc length only shrinks a BM25 weight, and the last bucket holds
        // the clause sup), so every skipped doc would also fail the exact
        // per-candidate prune: results are unchanged, the work never happens.
        // The kernels are safe fn, as `target_kernel!` requires, even
        // though they read through `WindowList` pointers: that type is local
        // to this method, which only builds it over live blocks.
        macro_rules! merge_kernels {
            (
                #[target_features($($feature:literal),*)]
                $geq:ident,
                $merge2:ident = $name2:ident,
                $merge3:ident = $name3:ident,
                $merge_n:ident = $name_n:ident,
                $docs2:ident = $docs_name2:ident,
                $docs3:ident = $docs_name3:ident,
                $docs_n:ident = $docs_name_n:ident $(,)?
            ) => {
                lance_core::target_kernel! {
                    #[target_features($($feature),*)]
                    #[candidate($merge2: MergeWindowFn)]
                    fn $name2(
                        wins: &[WindowList],
                        freq_cannot_beat: &[bool; FREQ_LUT_BUCKETS],
                        docs_out: &mut Vec<u32>,
                        offs_out: &mut Vec<u8>,
                    ) {
                        let (d0, mut p0, e0) = (wins[0].docs, wins[0].pos, wins[0].end);
                        let (d1, mut p1, e1) = (wins[1].docs, wins[1].pos, wins[1].end);
                        let f0 = wins[0].freqs;
                        // SAFETY: each WindowList points into a live decoded block.
                        // Cursors stay below their matching end before dereference,
                        // and both vectors have the same block length.
                        unsafe {
                            while p0 < e0 {
                                let doc = *d0.add(p0);
                                let freq = (*f0.add(p0) as usize).min(FREQ_LUT_BUCKETS - 1);
                                if freq_cannot_beat[freq] {
                                    p0 += 1;
                                    continue;
                                }
                                p1 = $geq(d1, p1, e1, doc);
                                if p1 >= e1 {
                                    return;
                                }
                                let second = *d1.add(p1);
                                if second > doc {
                                    p0 = $geq(d0, p0 + 1, e0, second);
                                    continue;
                                }
                                docs_out.push(doc);
                                offs_out.push(p0 as u8);
                                offs_out.push(p1 as u8);
                                p0 += 1;
                            }
                        }
                    }
                }

                lance_core::target_kernel! {
                    #[target_features($($feature),*)]
                    #[candidate($merge3: MergeWindowFn)]
                    fn $name3(
                        wins: &[WindowList],
                        freq_cannot_beat: &[bool; FREQ_LUT_BUCKETS],
                        docs_out: &mut Vec<u32>,
                        offs_out: &mut Vec<u8>,
                    ) {
                        let (d0, mut p0, e0) = (wins[0].docs, wins[0].pos, wins[0].end);
                        let (d1, mut p1, e1) = (wins[1].docs, wins[1].pos, wins[1].end);
                        let (d2, mut p2, e2) = (wins[2].docs, wins[2].pos, wins[2].end);
                        let f0 = wins[0].freqs;
                        // SAFETY: each WindowList points into a live decoded block.
                        // Cursors stay below their matching end before dereference,
                        // and both vectors have the same block length.
                        unsafe {
                            'outer: while p0 < e0 {
                                let doc = *d0.add(p0);
                                let freq = (*f0.add(p0) as usize).min(FREQ_LUT_BUCKETS - 1);
                                if freq_cannot_beat[freq] {
                                    p0 += 1;
                                    continue 'outer;
                                }
                                p1 = $geq(d1, p1, e1, doc);
                                if p1 >= e1 {
                                    return;
                                }
                                let second = *d1.add(p1);
                                if second > doc {
                                    p0 = $geq(d0, p0 + 1, e0, second);
                                    continue 'outer;
                                }
                                p2 = $geq(d2, p2, e2, doc);
                                if p2 >= e2 {
                                    return;
                                }
                                let third = *d2.add(p2);
                                if third > doc {
                                    p0 = $geq(d0, p0 + 1, e0, third);
                                    continue 'outer;
                                }
                                docs_out.push(doc);
                                offs_out.push(p0 as u8);
                                offs_out.push(p1 as u8);
                                offs_out.push(p2 as u8);
                                p0 += 1;
                            }
                        }
                    }
                }

                lance_core::target_kernel! {
                    #[target_features($($feature),*)]
                    #[candidate($merge_n: MergeWindowNFn)]
                    fn $name_n(
                        wins: &[WindowList],
                        freq_cannot_beat: &[bool; FREQ_LUT_BUCKETS],
                        cursors: &mut Vec<usize>,
                        docs_out: &mut Vec<u32>,
                        offs_out: &mut Vec<u8>,
                    ) {
                        cursors.clear();
                        cursors.extend(wins.iter().map(|win| win.pos));
                        let (d0, mut p0, e0) = (wins[0].docs, wins[0].pos, wins[0].end);
                        let f0 = wins[0].freqs;
                        // SAFETY: each WindowList points into a live decoded block.
                        // Cursors stay below their matching end before dereference,
                        // and both vectors have the same block length.
                        unsafe {
                            'outer: while p0 < e0 {
                                let doc = *d0.add(p0);
                                let freq = (*f0.add(p0) as usize).min(FREQ_LUT_BUCKETS - 1);
                                if freq_cannot_beat[freq] {
                                    p0 += 1;
                                    continue 'outer;
                                }
                                for j in 1..wins.len() {
                                    let win = wins.get_unchecked(j);
                                    let pos = $geq(win.docs, *cursors.get_unchecked(j), win.end, doc);
                                    *cursors.get_unchecked_mut(j) = pos;
                                    if pos >= win.end {
                                        return;
                                    }
                                    let clause_doc = *win.docs.add(pos);
                                    if clause_doc > doc {
                                        p0 = $geq(d0, p0 + 1, e0, clause_doc);
                                        continue 'outer;
                                    }
                                }
                                docs_out.push(doc);
                                offs_out.push(p0 as u8);
                                for j in 1..wins.len() {
                                    offs_out.push(*cursors.get_unchecked(j) as u8);
                                }
                                p0 += 1;
                            }
                        }
                    }
                }

                lance_core::target_kernel! {
                    #[target_features($($feature),*)]
                    #[candidate($docs2: MergeWindowDocsFn)]
                    fn $docs_name2(
                        wins: &[WindowList],
                        docs_out: &mut Vec<u32>,
                        offs_out: &mut Vec<u8>,
                    ) {
                        let (d0, mut p0, e0) = (wins[0].docs, wins[0].pos, wins[0].end);
                        let (d1, mut p1, e1) = (wins[1].docs, wins[1].pos, wins[1].end);
                        // SAFETY: each WindowList points into a live decoded block.
                        // Cursors stay below their matching end before dereference,
                        // and the search functions return positions no greater than end.
                        unsafe {
                            while p0 < e0 {
                                let doc = *d0.add(p0);
                                p1 = $geq(d1, p1, e1, doc);
                                if p1 >= e1 {
                                    return;
                                }
                                let second = *d1.add(p1);
                                if second > doc {
                                    p0 = $geq(d0, p0 + 1, e0, second);
                                    continue;
                                }
                                docs_out.push(doc);
                                offs_out.push(p0 as u8);
                                offs_out.push(p1 as u8);
                                p0 += 1;
                            }
                        }
                    }
                }

                lance_core::target_kernel! {
                    #[target_features($($feature),*)]
                    #[candidate($docs3: MergeWindowDocsFn)]
                    fn $docs_name3(
                        wins: &[WindowList],
                        docs_out: &mut Vec<u32>,
                        offs_out: &mut Vec<u8>,
                    ) {
                        let (d0, mut p0, e0) = (wins[0].docs, wins[0].pos, wins[0].end);
                        let (d1, mut p1, e1) = (wins[1].docs, wins[1].pos, wins[1].end);
                        let (d2, mut p2, e2) = (wins[2].docs, wins[2].pos, wins[2].end);
                        // SAFETY: each WindowList points into a live decoded block.
                        // Cursors stay below their matching end before dereference,
                        // and the search functions return positions no greater than end.
                        unsafe {
                            'outer: while p0 < e0 {
                                let doc = *d0.add(p0);
                                p1 = $geq(d1, p1, e1, doc);
                                if p1 >= e1 {
                                    return;
                                }
                                let second = *d1.add(p1);
                                if second > doc {
                                    p0 = $geq(d0, p0 + 1, e0, second);
                                    continue 'outer;
                                }
                                p2 = $geq(d2, p2, e2, doc);
                                if p2 >= e2 {
                                    return;
                                }
                                let third = *d2.add(p2);
                                if third > doc {
                                    p0 = $geq(d0, p0 + 1, e0, third);
                                    continue 'outer;
                                }
                                docs_out.push(doc);
                                offs_out.push(p0 as u8);
                                offs_out.push(p1 as u8);
                                offs_out.push(p2 as u8);
                                p0 += 1;
                            }
                        }
                    }
                }

                lance_core::target_kernel! {
                    #[target_features($($feature),*)]
                    #[candidate($docs_n: MergeWindowDocsNFn)]
                    fn $docs_name_n(
                        wins: &[WindowList],
                        _: &(),
                        cursors: &mut Vec<usize>,
                        docs_out: &mut Vec<u32>,
                        offs_out: &mut Vec<u8>,
                    ) {
                        cursors.clear();
                        cursors.extend(wins.iter().map(|win| win.pos));
                        let (d0, mut p0, e0) = (wins[0].docs, wins[0].pos, wins[0].end);
                        // SAFETY: each `WindowList` points to `win.end` readable
                        // doc IDs in a live decoded block, `cursors.len() ==
                        // wins.len()` from the `extend` above so `get_unchecked`
                        // indices `1..wins.len()` are in bounds, and `$geq`
                        // returns positions in `[pos, end]`.
                        unsafe {
                            'outer: while p0 < e0 {
                                let doc = *d0.add(p0);
                                for j in 1..wins.len() {
                                    let win = wins.get_unchecked(j);
                                    let pos = $geq(win.docs, *cursors.get_unchecked(j), win.end, doc);
                                    *cursors.get_unchecked_mut(j) = pos;
                                    if pos >= win.end {
                                        return;
                                    }
                                    let clause_doc = *win.docs.add(pos);
                                    if clause_doc > doc {
                                        p0 = $geq(d0, p0 + 1, e0, clause_doc);
                                        continue 'outer;
                                    }
                                }
                                docs_out.push(doc);
                                offs_out.push(p0 as u8);
                                for j in 1..wins.len() {
                                    offs_out.push(*cursors.get_unchecked(j) as u8);
                                }
                                p0 += 1;
                            }
                        }
                    }
                }
            };
        }
        merge_kernels!(
            #[target_features()]
            find_next_geq_scalar,
            MERGE_WINDOW_2_PORTABLE = merge_window_2,
            MERGE_WINDOW_3_PORTABLE = merge_window_3,
            MERGE_WINDOW_N_PORTABLE = merge_window_n,
            MERGE_WINDOW_DOCS_2_PORTABLE = merge_window_docs_2,
            MERGE_WINDOW_DOCS_3_PORTABLE = merge_window_docs_3,
            MERGE_WINDOW_DOCS_N_PORTABLE = merge_window_docs_n,
        );
        #[cfg(target_arch = "x86_64")]
        merge_kernels!(
            #[target_features("avx2")]
            find_next_geq_avx2,
            MERGE_WINDOW_2_AVX2 = merge_window_2_avx2,
            MERGE_WINDOW_3_AVX2 = merge_window_3_avx2,
            MERGE_WINDOW_N_AVX2 = merge_window_n_avx2,
            MERGE_WINDOW_DOCS_2_AVX2 = merge_window_docs_2_avx2,
            MERGE_WINDOW_DOCS_3_AVX2 = merge_window_docs_3_avx2,
            MERGE_WINDOW_DOCS_N_AVX2 = merge_window_docs_n_avx2,
        );
        #[cfg(target_arch = "aarch64")]
        merge_kernels!(
            #[target_features("neon")]
            find_next_geq_neon,
            MERGE_WINDOW_2_NEON = merge_window_2_neon,
            MERGE_WINDOW_3_NEON = merge_window_3_neon,
            MERGE_WINDOW_N_NEON = merge_window_n_neon,
            MERGE_WINDOW_DOCS_2_NEON = merge_window_docs_2_neon,
            MERGE_WINDOW_DOCS_3_NEON = merge_window_docs_3_neon,
            MERGE_WINDOW_DOCS_N_NEON = merge_window_docs_n_neon,
        );

        type MergeWindowFn =
            unsafe fn(&[WindowList], &[bool; FREQ_LUT_BUCKETS], &mut Vec<u32>, &mut Vec<u8>);
        type MergeWindowNFn = unsafe fn(
            &[WindowList],
            &[bool; FREQ_LUT_BUCKETS],
            &mut Vec<usize>,
            &mut Vec<u32>,
            &mut Vec<u8>,
        );
        type MergeWindowDocsFn = unsafe fn(&[WindowList], &mut Vec<u32>, &mut Vec<u8>);
        // Dummy `&()` parameter reuses `lance_core::utils::cpu::Kernel::call`'s
        // existing 5-arg `(&A, &B, &mut C, &mut D, &mut E)` dispatch impl.
        type MergeWindowDocsNFn =
            unsafe fn(&[WindowList], &(), &mut Vec<usize>, &mut Vec<u32>, &mut Vec<u8>);

        // One dispatch per kernel, so each picks its AVX2 or NEON variant
        // whenever the host supports it.
        crate::arch_dispatch! {
            static MERGE_WINDOW_2: Dispatch<MergeWindowFn> =
                x86_64[MERGE_WINDOW_2_AVX2], aarch64[MERGE_WINDOW_2_NEON], portable MERGE_WINDOW_2_PORTABLE;
            static MERGE_WINDOW_3: Dispatch<MergeWindowFn> =
                x86_64[MERGE_WINDOW_3_AVX2], aarch64[MERGE_WINDOW_3_NEON], portable MERGE_WINDOW_3_PORTABLE;
            static MERGE_WINDOW_N: Dispatch<MergeWindowNFn> =
                x86_64[MERGE_WINDOW_N_AVX2], aarch64[MERGE_WINDOW_N_NEON], portable MERGE_WINDOW_N_PORTABLE;
            static MERGE_WINDOW_DOCS_2: Dispatch<MergeWindowDocsFn> =
                x86_64[MERGE_WINDOW_DOCS_2_AVX2], aarch64[MERGE_WINDOW_DOCS_2_NEON], portable MERGE_WINDOW_DOCS_2_PORTABLE;
            static MERGE_WINDOW_DOCS_3: Dispatch<MergeWindowDocsFn> =
                x86_64[MERGE_WINDOW_DOCS_3_AVX2], aarch64[MERGE_WINDOW_DOCS_3_NEON], portable MERGE_WINDOW_DOCS_3_PORTABLE;
            static MERGE_WINDOW_DOCS_N: Dispatch<MergeWindowDocsNFn> =
                x86_64[MERGE_WINDOW_DOCS_N_AVX2], aarch64[MERGE_WINDOW_DOCS_N_NEON], portable MERGE_WINDOW_DOCS_N_PORTABLE;
        }
        #[cfg(all(test, target_arch = "aarch64"))]
        {
            assert_eq!(MERGE_WINDOW_2.selected().name(), "merge_window_2_neon");
            assert_eq!(MERGE_WINDOW_3.selected().name(), "merge_window_3_neon");
            assert_eq!(MERGE_WINDOW_N.selected().name(), "merge_window_n_neon");
            assert_eq!(
                MERGE_WINDOW_DOCS_2.selected().name(),
                "merge_window_docs_2_neon"
            );
            assert_eq!(
                MERGE_WINDOW_DOCS_3.selected().name(),
                "merge_window_docs_3_neon"
            );
            assert_eq!(
                MERGE_WINDOW_DOCS_N.selected().name(),
                "merge_window_docs_n_neon"
            );
        }

        #[inline]
        fn merge_window_1(wins: &[WindowList], docs_out: &mut Vec<u32>, offs_out: &mut Vec<u8>) {
            let win = &wins[0];
            for pos in win.pos..win.end {
                // SAFETY: pos is inside this window's live decoded doc-ID block.
                docs_out.push(unsafe { *win.docs.add(pos) });
                offs_out.push(pos as u8);
            }
        }

        #[inline]
        fn merge_window_docs_pairwise(
            wins: &[WindowList],
            scratch: &mut Vec<u32>,
            docs_out: &mut Vec<u32>,
            offs_out: &mut Vec<u8>,
        ) {
            // Every slice belongs to one decoded block and has at most 256
            // entries. Shrink candidates clause by clause, so later clauses
            // only intersect documents that survived the earlier clauses.
            let first = &wins[0];
            // SAFETY: window construction keeps these decoded blocks alive
            // and unchanged until both intersection and scoring complete.
            docs_out.extend_from_slice(unsafe {
                std::slice::from_raw_parts(first.docs.add(first.pos), first.end - first.pos)
            });
            for win in &wins[1..] {
                // SAFETY: window construction keeps each decoded block alive and
                // unchanged through intersection; pos <= end within that block.
                let slice =
                    unsafe { std::slice::from_raw_parts(win.docs.add(win.pos), win.end - win.pos) };
                let first_doc = slice[0];
                let last_doc = slice[slice.len() - 1];
                // Sorted distinct IDs with this span contain every integer
                // in the interval. This exact certificate also handles a
                // dense follower covering a sparse set of candidates.
                if u64::from(last_doc) - u64::from(first_doc) + 1 == slice.len() as u64 {
                    if docs_out[0] >= first_doc && docs_out[docs_out.len() - 1] <= last_doc {
                        continue;
                    }
                    let lo = docs_out.partition_point(|&doc| doc < first_doc);
                    let hi = docs_out.partition_point(|&doc| doc <= last_doc);
                    if lo != 0 {
                        docs_out.copy_within(lo..hi, 0);
                    }
                    docs_out.truncate(hi - lo);
                } else {
                    intersection::intersect(docs_out, slice, scratch);
                    std::mem::swap(docs_out, scratch);
                }
                if docs_out.is_empty() {
                    return;
                }
            }

            // Recover posting offsets only for the final intersection. No
            // frequencies or intermediate per-clause offset tables are needed.
            offs_out.resize(docs_out.len() * wins.len(), 0);
            for (clause, win) in wins.iter().enumerate() {
                // SAFETY: window construction pushed only nonempty ranges, so
                // win.pos is a readable document offset in this live block.
                let first_doc = unsafe { *win.docs.add(win.pos) };
                // SAFETY: the same nonempty range makes win.end - 1 readable.
                let last_doc = unsafe { *win.docs.add(win.end - 1) };
                let is_dense =
                    u64::from(last_doc) - u64::from(first_doc) + 1 == (win.end - win.pos) as u64;
                let mut pos = win.pos;
                for (candidate, &doc) in docs_out.iter().enumerate() {
                    pos = if is_dense {
                        win.pos + (doc - first_doc) as usize
                    } else {
                        // SAFETY: win.docs addresses win.end readable values;
                        // pos starts at win.pos and each search returns at most win.end.
                        unsafe { find_next_geq(win.docs, pos, win.end, doc) }
                    };
                    debug_assert!(
                        pos < win.end,
                        "intersection must be present in every clause"
                    );
                    offs_out[candidate * wins.len() + clause] = pos as u8;
                }
            }
        }

        let mut candidates = TopKCollector::new_with_search_after(
            limit,
            std::cmp::min(limit, BLOCK_SIZE * 10),
            self.search_after,
            self.tiebreak_coordinates,
            self.memory,
            self.candidate_memory,
        );
        let mut num_comparisons: usize = 0;
        // Narrow-window scratch buffers. Pure-wide queries (`wide_enabled ==
        // true`, which requires `self.memory.is_none()`) defer these heap
        // allocations until the first narrow window so short wide queries avoid
        // paying dual narrow + wide scratch setup.
        let mut wins: Vec<WindowList> = Vec::new();
        let mut phys_wins: Vec<WindowList> = Vec::new();
        let mut phys_offs: Vec<u8> = Vec::new();
        // Per-window candidate batch. The merge kernel only records matches;
        // scoring then runs in two passes so the doc-length gather issues
        // independent loads (their cache misses overlap) instead of
        // serializing behind per-candidate branching. A window spans at most
        // one block per clause, so a batch holds at most one block's worth.
        let mut batch_docs: Vec<u32> = Vec::new();
        let mut batch_offs: Vec<u8> = Vec::new();
        let mut batch_lens: Vec<u32> = Vec::new();
        let mut batch_norms: Vec<u8> = Vec::new();
        let mut cursor_scratch: Vec<usize> = Vec::new();
        let mut intersection_scratch: Vec<u32> = Vec::new();
        // Shared phrase queries copy PackedDelta seeks for one candidate.
        // Ordinary phrases keep the original no-seek confirmation path.
        let mut phrase_seeks: Vec<Option<PackedDeltaSeek>> = Vec::new();
        if !wide_enabled {
            wins.reserve(num_lists);
            if reuse.is_some() {
                phys_wins.reserve(merge_lists);
                phys_offs.reserve(MAX_POSTING_BLOCK_SIZE * merge_lists);
            }
            batch_docs.reserve(MAX_POSTING_BLOCK_SIZE);
            batch_offs.reserve(MAX_POSTING_BLOCK_SIZE * num_lists);
            batch_lens.reserve(MAX_POSTING_BLOCK_SIZE);
            batch_norms.reserve(MAX_POSTING_BLOCK_SIZE);
            cursor_scratch.reserve(num_lists);
            if phrase_slop.is_some() && reuse.is_some() {
                phrase_seeks.resize(num_lists, None);
            }
        }
        // The frequency-bucket prune decisions only depend on the floor and
        // the followers' block maxes, which rarely change between windows.
        let mut freq_cannot_beat = [false; FREQ_LUT_BUCKETS];
        // Keyed separately from the score limit: the per-candidate prune can
        // refresh the limit in the middle of a window without touching the
        // table, so an unchanged limit key does not mean the table is current.
        let mut freq_cannot_beat_key: Option<(u32, u64, bool)> = None;
        // Per clause: the block that was sliced last and the end of that
        // slice. Windows are contiguous, so the next slice of the same block
        // starts where the previous one ended instead of at a binary search.
        let mut slice_prev: SmallVec<[(usize, usize); 8]> =
            std::iter::repeat_n((usize::MAX, 0), num_lists).collect();
        // Fixed-size per-clause backing buffers for singleton clauses/groups so
        // merge kernels can read `*const u32` without aliasing mutable writes:
        // Phase 1 writes `singleton_docs[j]` while collecting `win_doc_sources`,
        // and Phase 2 derives raw pointers strictly immutably after Phase 1 ends.
        // `singleton_freqs` is immutable for the entire search.
        let mut singleton_docs: SmallVec<[u32; 8]> = std::iter::repeat_n(0u32, num_lists).collect();
        let singleton_freqs: SmallVec<[u32; 8]> = self
            .lead
            .iter()
            .map(|posting| match &posting.list {
                QueryPosting::Singleton(singleton) => singleton.frequency,
                _ => 0,
            })
            .collect();
        let mut win_doc_sources: SmallVec<[BlockDocs; 8]> = SmallVec::with_capacity(num_lists);
        let workspace_memory = self.memory.map(FtsSearchMemory::reservation);
        reserve_bytes(
            workspace_memory.as_ref(),
            wins.capacity() * size_of::<WindowList>()
                + phys_wins.capacity() * size_of::<WindowList>()
                + phys_offs.capacity()
                + (batch_docs.capacity() + batch_lens.capacity()) * size_of::<u32>()
                + batch_offs.capacity()
                + batch_norms.capacity()
                + (score_order.capacity() + cursor_scratch.capacity()) * size_of::<usize>()
                + if slice_prev.spilled() {
                    slice_prev.capacity() * size_of::<(usize, usize)>()
                } else {
                    0
                }
                + if singleton_docs.spilled() {
                    singleton_docs.capacity() * size_of::<u32>()
                } else {
                    0
                }
                + if singleton_freqs.spilled() {
                    singleton_freqs.capacity() * size_of::<u32>()
                } else {
                    0
                }
                + if win_doc_sources.spilled() {
                    win_doc_sources.capacity() * size_of::<BlockDocs>()
                } else {
                    0
                }
                + group.as_ref().map_or(0, BulkGroup::retained_bytes)
                + phrase_seeks.capacity() * size_of::<Option<PackedDeltaSeek>>(),
        )?;
        // Norm cache: one byte-norm load plus a cached addend replaces the
        // per-clause BM25 denominator recompute in pass B.
        let mut norm_k = None;
        let mut norm_k_initialized = false;

        // Per-window prune LUT for the merge kernels: an upper bound of the
        // first (rarest) clause's score by clamped frequency. Lead docs whose
        // bound plus the remaining clauses' block maxes cannot beat the
        // threshold are skipped before any follower advances — the same
        // score-first ordering Lucene's conjunction scorer uses, with the
        // doc-length dropped from the bound so no doc-length load is needed.
        // The last bucket holds the frequency-independent sup, so clamping
        // stays a valid upper bound. Skips only avoid work; every emitted
        // candidate still goes through the exact per-candidate prune below.
        const FREQ_LUT_BUCKETS: usize = 64;
        // Cached lead frequency bounds and the smallest positive-frequency
        // bucket bound (ignoring NaN, which never satisfies `<= limit`).
        let mut freq_bound_lut: Option<([f32; FREQ_LUT_BUCKETS], f32)> = None;
        let mut wide_state: Option<WideState> = None;
        // A narrow pair can finish without opening wide windows. Only look
        // up the global impacts once a local top-k can actually use them.
        let can_stop_at_max = !ALLOW_WIDE
            && !HAS_GROUP
            && num_lists == 2
            && self.wide_window_mode == WideWindowMode::Auto
            && self.shared_and_admitted()
            && phrase_slop.is_none()
            && params.limit.is_some()
            && params.wand_factor == 1.0
            && self.lead.iter().all(|posting| {
                posting.query_weight > 0.0
                    && matches!(&posting.list, QueryPosting::Compressed(list)
                        if list.blocks.len() > 1 && list.impacts.is_some())
            });
        let mut pair_max = None;
        // Exclusive limit on the first clause's partial score for the current
        // window: scores at or below it cannot beat the floor. Recomputed only
        // when the floor or the followers' block maxes change.
        let mut first_score_limit: Option<f32> = None;
        let mut first_score_limit_key: Option<(u32, u64, bool)> = None;

        let max_doc_inclusive = match self.max_doc_id_exclusive {
            Some(0) => return Ok(vec![]),
            Some(max) => Some(max - 1),
            None => None,
        };
        // The conjunction can only start at the max of the clauses' first docs.
        let mut target: u64 = 0;
        for posting in &self.lead {
            match posting.current_doc_id() {
                Some(doc) => target = target.max(doc),
                None => return Ok(vec![]),
            }
        }

        'window: loop {
            if max_doc_inclusive.is_some_and(|max| target > max) {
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
            let window_started_with_floor = self.threshold > 0.0;
            let mut prepared = None;
            if window_started_with_floor {
                if can_stop_at_max
                    && !self.floor_mode.is_inclusive()
                    && let Some(kth) = candidates.kth_score_if_full()
                {
                    // For two terms, window_bm25_score does one f32 addition.
                    // It is monotone in both inputs even when it rounds down.
                    // Only the full local heap can rule out later ties.
                    let upper = *pair_max.get_or_insert_with(|| {
                        self.lead[0].global_upper_bound(&self.scorer)
                            + self.lead[1].global_upper_bound(&self.scorer)
                    });
                    if upper.is_finite() && kth >= upper {
                        break;
                    }
                }
                if !HAS_GROUP && self.up_to.is_none_or(|up_to| target > up_to) {
                    debug_assert!(target <= u32::MAX as u64);
                    prepared = self.prepare_bulk_narrow_window(target as u32);
                }
                if prepared.is_none() {
                    let advanced = self.and_advance_target(target);
                    if advanced == TERMINATED_DOC_ID
                        || max_doc_inclusive.is_some_and(|max| advanced > max)
                    {
                        break;
                    }
                    target = advanced;
                }
            }
            debug_assert!(target <= u32::MAX as u64);
            let target32 = target as u32;

            // Position every clause's block cursor at the block that can hold
            // `target`, and end the window at the nearest next-block boundary.
            let mut win_end = if let Some((end, _)) = prepared {
                end
            } else {
                let mut end = TERMINATED_DOC_ID;
                for j in 0..num_lists {
                    if HAS_GROUP && group_clause == Some(j) {
                        // No window spans two blocks of either member.
                        for member in self.lead[j].group_members_mut() {
                            end = end.min(position_block(member, target32));
                        }
                        continue;
                    }
                    end = end.min(position_block(&mut self.lead[j], target32));
                }
                end
            };
            if let Some(max_doc) = max_doc_inclusive {
                win_end = win_end.min(max_doc);
            }

            // A wide window runs to the lead block's end instead of the nearest
            // follower block end, so the window setup is paid once per lead block.
            if ALLOW_WIDE && wide_enabled {
                let lead_block = self.lead[0].block_idx;
                let lead_block_end = match &self.lead[0].list {
                    QueryPosting::Compressed(list) => {
                        if lead_block + 1 < list.blocks.len() {
                            u64::from(list.block_least_doc_id(lead_block + 1)).saturating_sub(1)
                        } else {
                            // The wide window ends the query once it reaches the
                            // end of the u32 doc id space.
                            u64::from(u32::MAX)
                        }
                    }
                    QueryPosting::Singleton(_) => u64::from(u32::MAX),
                    QueryPosting::Plain(_) => {
                        unreachable!("bulk AND requires compressed postings");
                    }
                };
                // Never shrink a wide window below the single-block narrow
                // window end `win_end`: when sparse clauses already share one
                // block beyond `WIDE_MAX_SPAN`, splitting it only multiplies
                // window setup without reducing block decodes.
                let wide_end =
                    lead_block_end.min(win_end.max(target.saturating_add(WIDE_MAX_SPAN - 1)));
                if wide_always || win_end < wide_end {
                    #[cfg(test)]
                    {
                        self.and_window_stats.wide_windows += 1;
                    }
                    self.up_to = None;
                    let state = wide_state.get_or_insert_with(|| {
                        WideState::new(self.lead.len(), merge_lists, phrase_slop.is_some(), reuse)
                    });
                    let (next_target, done) = self.run_wide_window(
                        state,
                        target,
                        wide_end,
                        lead_block,
                        &score_order,
                        &mut norm_k,
                        &mut norm_k_initialized,
                        &mut candidates,
                        &mut num_comparisons,
                        params,
                        reuse,
                    )?;
                    if done {
                        break 'window;
                    }
                    target = next_target;
                    continue 'window;
                }
                #[cfg(test)]
                {
                    self.and_window_stats.wide_fit_windows += 1;
                }
            }

            if wide_enabled && wins.capacity() == 0 {
                wins.reserve(num_lists);
                if reuse.is_some() {
                    phys_wins.reserve(merge_lists);
                    phys_offs.reserve(MAX_POSTING_BLOCK_SIZE * merge_lists);
                }
                batch_docs.reserve(MAX_POSTING_BLOCK_SIZE);
                batch_offs.reserve(MAX_POSTING_BLOCK_SIZE * num_lists);
                batch_lens.reserve(MAX_POSTING_BLOCK_SIZE);
                batch_norms.reserve(MAX_POSTING_BLOCK_SIZE);
                cursor_scratch.reserve(num_lists);
                if phrase_slop.is_some() && reuse.is_some() {
                    phrase_seeks.resize(num_lists, None);
                }
            }
            if window_started_with_floor
                && num_lists >= 2
                && has_lead_frequencies
                && freq_bound_lut.is_none()
            {
                let mut lut = [f32::INFINITY; FREQ_LUT_BUCKETS];
                for (freq, slot) in lut.iter_mut().enumerate().take(FREQ_LUT_BUCKETS - 1) {
                    *slot = self.lead[0].score(&self.scorer, freq as u32, 0);
                }
                lut[FREQ_LUT_BUCKETS - 1] = self.lead[0].frequency_clamp_upper_bound(&self.scorer);
                // Compute the exact minimum across positive buckets (1..64,
                // including the clamp bucket) without assuming scorer or
                // f32 monotonicity; NaN entries never prune so skip them.
                let mut min_pos_bound = f32::INFINITY;
                for &bound in &lut[1..] {
                    if bound < min_pos_bound {
                        min_pos_bound = bound;
                    }
                }
                freq_bound_lut = Some((lut, min_pos_bound));
            }

            // Decompress each clause's block and slice it to [target, win_end].
            wins.clear();
            win_doc_sources.clear();
            let mut skip_window = false;
            let mut exhausted = false;
            // When a clause has no document in the window, the conjunction
            // cannot match before that clause's next document, so the next
            // window starts there instead of at the next block boundary. A
            // sparse lead then drives the traversal and dense followers skip
            // whole blocks by metadata instead of being sliced block by block.
            let mut jump_to: u64 = 0;
            // First, as it may end the window earlier.
            if HAS_GROUP && let Some(group) = group.as_mut() {
                let floor = window_started_with_floor.then_some((self.threshold, self.floor_mode));
                match group.enter_window(
                    &mut self.lead,
                    &self.scorer,
                    target32,
                    &mut win_end,
                    floor,
                ) {
                    GroupWindow::Merge => {}
                    GroupWindow::Skip { jump_to: next } => {
                        skip_window = true;
                        jump_to = next;
                    }
                    GroupWindow::Exhausted => break 'window,
                }
            }
            let win_end32 = u32::try_from(win_end).unwrap_or(u32::MAX);
            // Phase 1: slice every clause and write any singleton doc IDs into
            // `singleton_docs` without deriving raw pointers into it yet.
            for (j, posting) in self.lead.iter().enumerate() {
                // The group may have ruled the window out.
                if skip_window {
                    break;
                }
                if HAS_GROUP
                    && let Some(group) = group.as_ref()
                    && j == group.clause
                {
                    let (docs, pos, end) = group.window_list();
                    if let BlockDocs::Singleton(doc) = docs {
                        singleton_docs[j] = doc;
                    }
                    win_doc_sources.push(docs);
                    // Only its documents are read: pass B scores, records and
                    // parks the group through its members.
                    let block_start = 0;
                    wins.push(WindowList {
                        docs: std::ptr::null(),
                        freqs: std::ptr::null(),
                        pos,
                        end,
                        block_start,
                    });
                    continue;
                }
                // A later copy of a proven source reuses the representative
                // slice. Lead order visits that representative first.
                if let Some(reuse) = reuse
                    && !reuse.is_representative(j)
                {
                    let representative = reuse.representative(j);
                    debug_assert!(representative < j);
                    let rep_source = win_doc_sources[representative];
                    if let BlockDocs::Singleton(doc) = rep_source {
                        singleton_docs[j] = doc;
                    }
                    win_doc_sources.push(rep_source);
                    wins.push(wins[representative]);
                    continue;
                }
                let slice = slice_block(posting, &mut slice_prev[j], target32, win_end32);
                if slice.lo == slice.hi {
                    // No docs of this clause in the window: the whole window
                    // has no conjunction match. If this was the clause's last
                    // block and it is fully behind the target, the clause is
                    // exhausted and the conjunction is done.
                    match first_doc_from(posting, &slice, slice.hi) {
                        Some(doc) => jump_to = u64::from(doc),
                        None => exhausted = true,
                    }
                    skip_window = true;
                    break;
                }
                if let BlockDocs::Singleton(doc) = slice.docs {
                    singleton_docs[j] = doc;
                }
                win_doc_sources.push(slice.docs);
                wins.push(WindowList {
                    docs: std::ptr::null(),
                    freqs: std::ptr::null(),
                    pos: slice.lo,
                    end: slice.hi,
                    block_start: slice.block_start,
                });
            }
            if exhausted {
                break 'window;
            }
            // Phase 2: `singleton_docs` is strictly immutable until the next
            // window iteration, so deriving raw pointers into it is alias-free.
            if !skip_window {
                let singleton_docs_ref = singleton_docs.as_slice();
                for (j, (win, &source)) in wins.iter_mut().zip(win_doc_sources.iter()).enumerate() {
                    win.docs = match source {
                        BlockDocs::Slice(ptr) => ptr,
                        BlockDocs::Singleton(_) => &singleton_docs_ref[j] as *const u32,
                    };
                }
            }
            if !skip_window {
                // Constant within the window (block-anchored); mirrors
                // `and_candidate_cannot_beat_threshold`'s remaining-clause
                // bound of first-clause-exact + rest-block-max.
                let mut others_block_max = if let Some((_, others)) = prepared {
                    Some(others)
                } else if window_started_with_floor {
                    Some(if HAS_GROUP && let Some(group) = group.as_ref() {
                        group.others_block_max()
                    } else {
                        self.lead[1..]
                            .iter()
                            .map(|posting| f64::from(posting.block_max_score(&self.scorer)))
                            .sum::<f64>()
                    })
                } else {
                    None
                };
                let floor_prune_eligible = window_started_with_floor
                    && num_lists >= 2
                    && has_lead_frequencies
                    && group
                        .as_ref()
                        .filter(|_| HAS_GROUP)
                        .is_none_or(BulkGroup::bounds_every_member_set);

                batch_docs.clear();
                batch_offs.clear();
                // Precompute the conservative decision once per frequency
                // bucket so the scalar and SIMD merge kernels stay
                // floating-point-free. Skip both table construction and early
                // lead frequency decode whenever no positive frequency bucket
                // can be pruned (inclusive floor, non-finite bounds, or even
                // the smallest positive bucket still competes).
                let mut use_frequency_prune = false;
                if floor_prune_eligible {
                    let others_block_max =
                        others_block_max.expect("positive floor should initialize bounds");
                    let (freq_bound_lut, min_pos_bound) = freq_bound_lut
                        .as_ref()
                        .expect("positive threshold should initialize the frequency bound LUT");
                    // `exclusive_partial_score_limit` inverts the *exclusive* predicate
                    // (`score <= limit` rejects), so it cannot express an inclusive
                    // floor. While a sibling partition holds the floor up, a tie at it
                    // may still win on partition ordinal in the merge, so disable this
                    // fast path rather than prune the candidate away.
                    let can_prune_pos = !self.floor_mode.is_inclusive()
                        && self.threshold.is_finite()
                        && others_block_max.is_finite()
                        && *min_pos_bound < f32::INFINITY
                        && score_sum_cannot_compete(
                            *min_pos_bound,
                            others_block_max,
                            self.threshold,
                            score_sum_upper_bound_factor(num_lists),
                            CompetitiveFloorMode::Exclusive,
                        );
                    if can_prune_pos {
                        let key = (self.threshold.to_bits(), others_block_max.to_bits(), false);
                        if first_score_limit_key != Some(key) {
                            first_score_limit = exclusive_partial_score_limit(
                                others_block_max,
                                self.threshold,
                                score_sum_upper_bound_factor(num_lists),
                            );
                            first_score_limit_key = Some(key);
                        }
                        if let Some(limit) = first_score_limit {
                            if freq_cannot_beat_key != Some(key) {
                                freq_cannot_beat = std::array::from_fn(|frequency| {
                                    freq_bound_lut[frequency] <= limit
                                });
                                freq_cannot_beat_key = Some(key);
                            }
                            let posting = &self.lead[0];
                            wins[0].freqs = match &posting.list {
                                QueryPosting::Compressed(list) => {
                                    // SAFETY: this posting owns the live state cell. Its doc-ID
                                    // block is already prepared and nonempty, so adding frequencies
                                    // does not replace the doc-ID buffer referenced by wins[0].
                                    let state = unsafe {
                                        &*posting
                                            .ensure_compressed_block_ptr(list, posting.block_idx)
                                    };
                                    state.freqs.as_ptr()
                                }
                                QueryPosting::Singleton(_) => &singleton_freqs[0] as *const u32,
                                QueryPosting::Plain(_) => {
                                    unreachable!("bulk AND requires compressed postings");
                                }
                            };
                            use_frequency_prune = true;
                        }
                    }
                }
                #[cfg(test)]
                if use_frequency_prune && freq_cannot_beat.iter().any(|&pruned| pruned) {
                    self.and_window_stats.windows_frequency_pruned += 1;
                }
                #[cfg(test)]
                if window_started_with_floor && !floor_prune_eligible {
                    self.and_window_stats.windows_floor_unpruned += 1;
                }
                if let Some(reuse) = reuse {
                    phys_wins.clear();
                    for physical in 0..merge_lists {
                        phys_wins.push(wins[reuse.physical_rep(physical)]);
                    }
                    phys_offs.clear();
                }
                let merge_wins = if reuse.is_some() {
                    phys_wins.as_slice()
                } else {
                    wins.as_slice()
                };
                let merge_offs = if reuse.is_some() {
                    &mut phys_offs
                } else {
                    &mut batch_offs
                };
                match (merge_lists, use_frequency_prune) {
                    // After sharing, a physical one-list merge can still need the LUT.
                    // MERGE_WINDOW_N with only the lead has empty follower loops.
                    (1, false) => merge_window_1(merge_wins, &mut batch_docs, merge_offs),
                    (2, false) => self.merge_kernel(&MERGE_WINDOW_DOCS_2).call(
                        merge_wins,
                        &mut batch_docs,
                        merge_offs,
                    ),
                    (3, false) => self.merge_kernel(&MERGE_WINDOW_DOCS_3).call(
                        merge_wins,
                        &mut batch_docs,
                        merge_offs,
                    ),
                    // Pairwise doc-ID intersection targets unpruned startup
                    // windows (`threshold == 0`); once a floor exists but
                    // cannot prune lead frequencies, use the SIMD `DOCS_N`
                    // leapfrog kernel directly.
                    (_, false) if !window_started_with_floor && use_pairwise_intersection => {
                        #[cfg(test)]
                        {
                            self.and_window_stats.pairwise_intersections += 1;
                        }
                        let additional =
                            MAX_POSTING_BLOCK_SIZE.saturating_sub(intersection_scratch.len());
                        reserve_vec(
                            &mut intersection_scratch,
                            additional,
                            workspace_memory.as_ref(),
                        )?;
                        merge_window_docs_pairwise(
                            merge_wins,
                            &mut intersection_scratch,
                            &mut batch_docs,
                            merge_offs,
                        )
                    }
                    (_, false) => self.merge_kernel(&MERGE_WINDOW_DOCS_N).call(
                        merge_wins,
                        &(),
                        &mut cursor_scratch,
                        &mut batch_docs,
                        merge_offs,
                    ),
                    (2, true) => self.merge_kernel(&MERGE_WINDOW_2).call(
                        merge_wins,
                        &freq_cannot_beat,
                        &mut batch_docs,
                        merge_offs,
                    ),
                    (3, true) => self.merge_kernel(&MERGE_WINDOW_3).call(
                        merge_wins,
                        &freq_cannot_beat,
                        &mut batch_docs,
                        merge_offs,
                    ),
                    (_, true) => self.merge_kernel(&MERGE_WINDOW_N).call(
                        merge_wins,
                        &freq_cannot_beat,
                        &mut cursor_scratch,
                        &mut batch_docs,
                        merge_offs,
                    ),
                }
                if let Some(reuse) = reuse {
                    replay_logical_offsets(
                        &phys_offs,
                        merge_lists,
                        reuse,
                        num_lists,
                        &mut batch_offs,
                    );
                }

                if !batch_docs.is_empty() {
                    if HAS_GROUP && let Some(group) = group.as_mut() {
                        group.locate_members(&self.lead[group.clause], &batch_docs, &batch_offs);
                    }
                    for j in 0..wins.len() {
                        if HAS_GROUP && group_clause == Some(j) {
                            continue;
                        }
                        if let Some(reuse) = reuse
                            && !reuse.is_representative(j)
                        {
                            let representative = reuse.representative(j);
                            debug_assert!(representative < j);
                            let freqs = wins[representative].freqs;
                            debug_assert!(!freqs.is_null());
                            wins[j].freqs = freqs;
                            continue;
                        }
                        let posting = &self.lead[j];
                        wins[j].freqs = match &posting.list {
                            QueryPosting::Compressed(list) => {
                                // SAFETY: each posting owns its live state cell. The
                                // doc-ID block is already prepared and nonempty, so decoding
                                // frequencies preserves the buffer referenced by this window.
                                let state = unsafe {
                                    &mut *posting
                                        .ensure_compressed_block_ptr(list, posting.block_idx)
                                };
                                state.freqs.as_ptr()
                            }
                            QueryPosting::Singleton(_) => &singleton_freqs[j] as *const u32,
                            QueryPosting::Plain(_) => {
                                unreachable!("bulk AND requires compressed postings");
                            }
                        };
                    }
                    if !norm_k_initialized {
                        norm_k = self.norm_k_cache();
                        norm_k_initialized = true;
                    }
                }

                // Pass A: gather doc norms/lengths for the whole batch up
                // front so the loads issue back-to-back and their cache
                // misses overlap. With the norm cache, only the byte code is
                // gathered; the exact length decodes from a tiny LUT.
                batch_lens.clear();
                batch_norms.clear();
                let norm_k_ref = norm_k
                    .as_ref()
                    .map(|(norms, cache)| (*norms, cache.as_ref()));
                match norm_k_ref {
                    Some((norms, _)) => {
                        for &doc in batch_docs.iter() {
                            batch_norms.push(norms[doc as usize]);
                        }
                    }
                    None => match self.documents.scoring_norms() {
                        Some(norms) => {
                            for &doc in batch_docs.iter() {
                                batch_lens.push(dequantize_doc_length(norms[doc as usize]));
                            }
                        }
                        None => {
                            for &doc in batch_docs.iter() {
                                batch_lens.push(self.documents.scoring_num_tokens(doc));
                            }
                        }
                    },
                }

                // Pass B: prune / verify / score / insert, in doc order, with
                // exactly the classic loop's semantics.
                for (index, &doc) in batch_docs.iter().enumerate() {
                    let (norm_addend, doc_length) = match norm_k_ref {
                        Some((_, cache)) => {
                            let code = batch_norms[index];
                            (Some(cache[code as usize]), dequantize_doc_length(code))
                        }
                        None => (None, batch_lens[index]),
                    };
                    let offs = &batch_offs[index * num_lists..(index + 1) * num_lists];
                    // With a group, the classic per-document rule in either
                    // floor mode, the group at the bounds of its members on the
                    // document, so the candidates are the classic loop's.
                    let mut lead_group_term = None;
                    if HAS_GROUP
                        && let Some(group) = group.as_ref()
                        && self.threshold > 0.0
                    {
                        let first_score = if group.clause == 0 {
                            *lead_group_term.insert(group.term_score(
                                &self.lead[0],
                                index,
                                &self.scorer,
                                norm_addend,
                                doc_length,
                            ))
                        } else {
                            // SAFETY: frequency preparation filled the plain
                            // lead's pointer, and offs[0] came from its merge.
                            let first_freq = unsafe { *wins[0].freqs.add(offs[0] as usize) };
                            clause_score(
                                &self.lead[0],
                                &self.scorer,
                                first_freq,
                                norm_addend,
                                doc_length,
                            )
                        };
                        if group.cannot_compete(index, first_score, self.threshold, self.floor_mode)
                        {
                            continue;
                        }
                    }
                    if !HAS_GROUP
                        && self.threshold > 0.0
                        && num_lists >= 2
                        && others_block_max.is_none()
                    {
                        others_block_max = Some(
                            self.lead[1..]
                                .iter()
                                .map(|posting| f64::from(posting.block_max_score(&self.scorer)))
                                .sum::<f64>(),
                        );
                    }
                    if !HAS_GROUP
                        && self.threshold > 0.0
                        && num_lists >= 2
                        && let Some(others_block_max) = others_block_max
                    {
                        // SAFETY: frequency preparation filled every WindowList
                        // freq pointer, and offs[0] came from that lead block's merge.
                        let first_freq = unsafe { *wins[0].freqs.add(offs[0] as usize) };
                        let first_score = match norm_addend {
                            Some(addend) => {
                                self.lead[0].query_weight
                                    * bm25_doc_weight_with_norm(first_freq, addend)
                            }
                            None => self.lead[0].score(&self.scorer, first_freq, doc_length),
                        };
                        let key = (
                            self.threshold.to_bits(),
                            others_block_max.to_bits(),
                            self.floor_mode.is_inclusive(),
                        );
                        if first_score_limit_key != Some(key) {
                            // Exclusive by construction; see the sibling-floor note above.
                            first_score_limit = if self.floor_mode.is_inclusive() {
                                None
                            } else {
                                exclusive_partial_score_limit(
                                    others_block_max,
                                    self.threshold,
                                    score_sum_upper_bound_factor(num_lists),
                                )
                            };
                            first_score_limit_key = Some(key);
                        }
                        if first_score_limit.is_some_and(|limit| first_score <= limit) {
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
                    let group_term = group.as_ref().filter(|_| HAS_GROUP).map(|group| {
                        let term = lead_group_term.unwrap_or_else(|| {
                            group.term_score(
                                &self.lead[group.clause],
                                index,
                                &self.scorer,
                                norm_addend,
                                doc_length,
                            )
                        });
                        (group.clause, term)
                    });

                    // Only front-load the BM25 total when a floor exists: the
                    // skip below can only fire then, and scoring before
                    // position confirmation would otherwise make every
                    // position-failing candidate pay for a score it never uses.
                    let early_score = (self.threshold > 0.0).then(|| {
                        window_bm25_score(
                            &self.lead,
                            &wins,
                            offs,
                            &score_order,
                            &self.scorer,
                            norm_addend,
                            doc_length,
                            group_term,
                        )
                    });
                    if let Some(slop) = phrase_slop {
                        // Lance phrase score is term-frequency BM25, so this
                        // total is exact. Skip position decode when it cannot
                        // enter the exclusive top-k heap.
                        if early_score
                            .is_some_and(|score| self.exclusive_score_cannot_beat_floor(score))
                        {
                            continue;
                        }
                        // Park every clause's iterator on this doc so
                        // `position_cursor` reads the right posting entry. The
                        // window block is already decompressed; position blocks
                        // decode lazily and are cached per block.
                        for (j, ((win, posting), &off)) in wins
                            .iter()
                            .zip(self.lead.iter_mut())
                            .zip(offs.iter())
                            .enumerate()
                        {
                            if HAS_GROUP
                                && let Some(group) = group.as_ref()
                                && j == group.clause
                            {
                                group.park_members(posting, index, doc);
                                continue;
                            }
                            park_logical_phrase_posting(
                                posting,
                                win.block_start,
                                win.freqs,
                                off,
                                doc,
                            );
                        }
                        // Window freqs may alias the representative block.
                        // PackedDelta duplicates take a copied seek from the
                        // representative's already decoded frequencies. Other
                        // codecs keep the previous per-leaf prepare. Ordinary
                        // phrases skip this buffer and use the original check.
                        let matched = if let Some(reuse) = reuse.as_ref() {
                            phrase_seeks.fill(None);
                            for (j, seek) in phrase_seeks.iter_mut().enumerate() {
                                if reuse.is_representative(j) {
                                    continue;
                                }
                                let src = reuse.representative(j);
                                debug_assert_eq!(self.lead[j].index, self.lead[src].index);
                                if let Some(parked) = self.lead[src].packed_delta_parked_range()? {
                                    *seek = Some(parked);
                                } else {
                                    prepare_logical_position_block(&self.lead[j]);
                                }
                            }
                            if slop == 0 {
                                self.check_exact_positions_bulk_with_seeks(Some(&phrase_seeks))?
                            } else {
                                self.check_positions_with_seeks(slop, Some(&phrase_seeks))?
                            }
                        } else if slop == 0 {
                            self.check_exact_positions_bulk()?
                        } else {
                            self.check_positions(slop)?
                        };
                        if !matched {
                            continue;
                        }
                    }
                    let score = early_score.unwrap_or_else(|| {
                        window_bm25_score(
                            &self.lead,
                            &wins,
                            offs,
                            &score_order,
                            &self.scorer,
                            norm_addend,
                            doc_length,
                            group_term,
                        )
                    });

                    let is_inserted = if HAS_GROUP && let Some(group) = group.as_ref() {
                        // One pair per clause in `lead` order, and the group's
                        // one per member on the document (`current_term_freqs`).
                        let mut pairs = SmallVec::<[(u32, u32); 4]>::new();
                        for (j, ((win, posting), &off)) in wins
                            .iter()
                            .zip(self.lead.iter())
                            .zip(offs.iter())
                            .enumerate()
                        {
                            if j == group.clause {
                                pairs.extend(group.member_pairs(posting, index));
                            } else {
                                // SAFETY: off is this candidate's offset in win's
                                // decoded block, whose frequency buffer is live.
                                pairs.push((posting.term_index(), unsafe {
                                    *win.freqs.add(off as usize)
                                }));
                            }
                        }
                        candidates.insert(
                            ScoredDoc::new(document_key, score),
                            doc_length,
                            u64::from(doc),
                            pairs.into_iter(),
                        )?
                    } else {
                        candidates.insert(
                            ScoredDoc::new(document_key, score),
                            doc_length,
                            u64::from(doc),
                            wins.iter().zip(self.lead.iter()).zip(offs.iter()).map(
                                |((win, posting), &off)| {
                                    // SAFETY: off is this candidate's offset in win's
                                    // decoded block, whose frequency buffer is live.
                                    (posting.term_index(), unsafe {
                                        *win.freqs.add(off as usize)
                                    })
                                },
                            ),
                        )?
                    };
                    if is_inserted && self.on_candidate_inserted(&candidates, params.wand_factor) {
                        if HAS_GROUP && let Some(group) = group.as_ref() {
                            group.leave_window(&mut self.lead[group.clause]);
                        }
                        break 'window;
                    }
                }
            }

            if HAS_GROUP && let Some(group) = group.as_ref() {
                group.leave_window(&mut self.lead[group.clause]);
            }
            if win_end == TERMINATED_DOC_ID {
                break;
            }
            target = (win_end + 1).max(jump_to);
        }
        #[cfg(test)]
        if let Some(group) = &group {
            let stats = &mut self.and_window_stats;
            stats.windows_with_non_essential_members += group.split_windows;
            stats.group_windows_without_essential += group.windows_without_essential;
            stats.group_union_cuts += group.union_cuts;
        }

        metrics.record_comparisons(num_comparisons);

        candidates.into_candidates(|key| self.documents.candidate_from_key(key))
    }
}

/// One clause's BM25 term on a document; the norm-cache form has the same
/// bits as the scorer's.
#[inline]
fn clause_score<S: Scorer + ?Sized>(
    posting: &PostingIterator,
    scorer: &S,
    freq: u32,
    norm_addend: Option<f32>,
    doc_length: u32,
) -> f32 {
    match norm_addend {
        Some(addend) => posting.query_weight * bm25_doc_weight_with_norm(freq, addend),
        None => posting.score(scorer, freq, doc_length),
    }
}

/// Park one logical clause on `doc` for a phrase position check.
///
/// `freqs` may alias another clause's decoded block after posting reuse.
/// The frequency is read from that live window view. The iterator keeps its
/// own query position; `position_cursor` must not read the aliased buffer.
fn park_logical_phrase_posting(
    posting: &mut PostingIterator,
    block_start: usize,
    freqs: *const u32,
    off: u8,
    doc: u32,
) {
    debug_assert!(!freqs.is_null());
    posting.index = block_start + off as usize;
    posting.current_doc = Some(DocInfo::Raw(RawDocInfo {
        doc_id: doc,
        // SAFETY: `off` is this candidate's offset in the live decoded block
        // addressed by `freqs`. Reuse aliases share that representative buffer
        // for the rest of the window.
        frequency: unsafe { *freqs.add(off as usize) },
    }));
}

/// Decode this iterator's own compressed block for a phrase position read.
///
/// Posting reuse may have decoded the same source only on the representative.
/// Window views can alias that representative's frequency buffer, but
/// `position_cursor` reads this iterator's `CompressedState` and must not
/// observe an unprepared cell.
fn prepare_logical_position_block(posting: &PostingIterator) {
    let QueryPosting::Compressed(ref list) = posting.list else {
        return;
    };
    let block_idx = posting.index >> list.block_shift();
    // The parked `index` selects this iterator's own block. The decode call
    // is safe; only a later dereference of the returned pointer needs unsafe.
    // Reuse does not share this state cell with another clause.
    posting.ensure_compressed_block_ptr(list, block_idx);
}

/// Put `posting`'s block cursor on the block that can hold `target`; returns
/// the last document that block covers (at least `target`).
#[inline]
fn position_block(posting: &mut PostingIterator, target: u32) -> u64 {
    let QueryPosting::Compressed(ref list) = posting.list else {
        if matches!(posting.list, QueryPosting::Singleton(_)) {
            posting.block_idx = 0;
            return TERMINATED_DOC_ID;
        }
        unreachable!("bulk AND requires compressed postings");
    };
    let next_block_idx = posting.block_idx + 1;
    if next_block_idx >= list.blocks.len() {
        return TERMINATED_DOC_ID;
    }

    // Most windows stay in the same block. Its next boundary answers both
    // the positioning check and the inclusive window-end calculation.
    let first_docs = list.block_first_docs();
    let mut next_first_doc = first_docs[next_block_idx];
    if next_first_doc <= target {
        posting.block_idx = posting.block_idx_for_doc(list, next_block_idx, target);
        let Some(&first_doc) = first_docs.get(posting.block_idx + 1) else {
            return TERMINATED_DOC_ID;
        };
        next_first_doc = first_doc;
    }
    u64::from(next_first_doc)
        .saturating_sub(1)
        .max(u64::from(target))
}

/// Document-ID source for a clause's or member's current block.
/// Singletons are carried by value so no raw pointer points into transient
/// locals or mutable scratch before the window's immutable merge phase.
#[derive(Clone, Copy)]
enum BlockDocs {
    Slice(*const u32),
    Singleton(u32),
}

impl BlockDocs {
    #[inline(always)]
    unsafe fn get_unchecked(self, offset: usize) -> u32 {
        match self {
            Self::Slice(ptr) => {
                // SAFETY: caller guarantees `ptr` points to a live decoded block
                // slice and `offset` is strictly within that block's length.
                unsafe { *ptr.add(offset) }
            }
            Self::Singleton(doc) => {
                debug_assert_eq!(offset, 0);
                doc
            }
        }
    }
}

/// Frequency source for a group member on the bulk conjunction path.
#[derive(Clone, Copy)]
enum WindowFreqs {
    None,
    Slice(*const u32),
    Singleton(u32),
}

impl WindowFreqs {
    #[inline(always)]
    unsafe fn get_unchecked(self, offset: usize) -> u32 {
        match self {
            Self::Slice(ptr) => {
                // SAFETY: caller guarantees `ptr` points to a live decoded
                // frequency slice and `offset` is strictly within its length.
                unsafe { *ptr.add(offset) }
            }
            Self::Singleton(freq) => {
                debug_assert_eq!(offset, 0);
                freq
            }
            Self::None => unreachable!("member frequencies must be populated before read"),
        }
    }
}

/// A clause's or member's decoded doc-ID block in a window: `len` documents
/// at `docs`, of which `[lo, hi)` lie in the window.
#[derive(Clone, Copy)]
struct BlockSlice {
    docs: BlockDocs,
    len: usize,
    lo: usize,
    hi: usize,
    /// Absolute posting index of the block's first entry.
    block_start: usize,
}

// Compare the last doc of each group independently, then count in a single
// contiguous group. The caller has already checked the last doc of group eight.
#[inline(always)]
fn grouped_upper_bound<const GROUP_SIZE: usize>(docs: &[u32], win_end: u32) -> usize {
    debug_assert_eq!(docs.len(), GROUP_SIZE * 8);
    let (groups, _) = docs.as_chunks::<GROUP_SIZE>();
    let group = groups[..7]
        .iter()
        .map(|docs| usize::from(docs[GROUP_SIZE - 1] <= win_end))
        .sum::<usize>();

    group * GROUP_SIZE
        + groups[group]
            .iter()
            .map(|&doc| u32::from(doc <= win_end))
            .sum::<u32>() as usize
}

/// Decode `posting`'s current block of doc IDs and cut it to
/// `[target, win_end]`; `prev` is the block sliced last and the end of that
/// slice.
// Run for every clause in every window; `#[inline]` no longer inlines it into
// the search without a group, which then costs a short AND about 1%.
#[inline(always)]
fn slice_block(
    posting: &PostingIterator,
    prev: &mut (usize, usize),
    target: u32,
    win_end: u32,
) -> BlockSlice {
    let list = match &posting.list {
        QueryPosting::Compressed(list) => list,
        QueryPosting::Singleton(singleton) => {
            let doc = singleton.doc_id;
            let start = if prev.0 == 0 { prev.1.min(1) } else { 0 };
            let lo = if start == 0 && doc >= target { 0 } else { 1 };
            let hi = if lo == 0 && doc <= win_end { 1 } else { lo };
            *prev = (0, hi);
            return BlockSlice {
                docs: BlockDocs::Singleton(doc),
                len: 1,
                lo,
                hi,
                block_start: 0,
            };
        }
        QueryPosting::Plain(_) => unreachable!("bulk AND requires compressed postings"),
    };
    let block_idx = posting.block_idx;
    // SAFETY: each posting owns a distinct live state cell, and no other
    // reference to it is live while its block is prepared.
    let state = unsafe { &*posting.ensure_compressed_doc_ids_ptr(list, block_idx) };
    let doc_ids = state.doc_ids.as_slice();
    let len = doc_ids.len();
    // Everything before the previous slice's end of this block is below the
    // current target (windows are contiguous), so resume from there.
    let start = if prev.0 == block_idx {
        prev.1.min(len)
    } else {
        0
    };
    let lo = if start < len && doc_ids[start] >= target {
        start
    } else {
        start + doc_ids[start..].partition_point(|&doc| doc < target)
    };
    let hi = if win_end == u32::MAX || len == 0 || doc_ids[len - 1] <= win_end {
        len
    } else {
        // Docs before lo are below target, which is <= win_end. The upper
        // bound over the entire sorted block is therefore also valid here.
        debug_assert!(target <= win_end);
        match len {
            // When the lower bound is near the end, the last eight docs
            // contain the boundary. Avoid probing the rest of the block.
            _ if len - lo <= 8 && len >= 8 => {
                len - 8
                    + doc_ids[len - 8..]
                        .iter()
                        .map(|&doc| u32::from(doc <= win_end))
                        .sum::<u32>() as usize
            }
            128 => grouped_upper_bound::<16>(doc_ids, win_end),
            256 => grouped_upper_bound::<32>(doc_ids, win_end),
            _ => lo + doc_ids[lo..].partition_point(|&doc| doc <= win_end),
        }
    };
    *prev = (block_idx, hi);
    BlockSlice {
        docs: BlockDocs::Slice(doc_ids.as_ptr()),
        len,
        lo,
        hi,
        block_start: block_idx << list.block_shift(),
    }
}

/// The first document of `posting` at offset `at` of `slice` or in a later
/// block; `None` past its last document.
fn first_doc_from(posting: &PostingIterator, slice: &BlockSlice, at: usize) -> Option<u32> {
    if at < slice.len {
        // SAFETY: `docs` holds the `len` documents of a live decoded block or
        // a by-value singleton doc ID.
        return Some(unsafe { slice.docs.get_unchecked(at) });
    }
    match &posting.list {
        QueryPosting::Compressed(list) => (posting.block_idx + 1 < list.blocks.len())
            .then(|| list.block_least_doc_id(posting.block_idx + 1)),
        QueryPosting::Singleton(_) => None,
        QueryPosting::Plain(_) => unreachable!("bulk AND requires compressed postings"),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::super::tests::generate_impact_posting_list_with_freqs_and_block_size;
    use super::*;
    use crate::scalar::inverted::LEGACY_BLOCK_SIZE;
    use crate::scalar::inverted::PostingList;
    use crate::scalar::inverted::impact::IMPACT_LEVEL1_BLOCKS;

    #[rstest]
    fn position_block_tracks_the_next_boundary(
        #[values(LEGACY_BLOCK_SIZE, MAX_POSTING_BLOCK_SIZE)] block_size: usize,
        #[values(false, true)] with_impacts: bool,
    ) {
        let group = IMPACT_LEVEL1_BLOCKS * block_size;
        let len = 3 * group + 1;
        let ids: Vec<_> = (0..len as u32).map(|i| 3 * i).collect();
        let mut list = generate_impact_posting_list_with_freqs_and_block_size(
            ids.clone(),
            vec![1; len],
            vec![1; len],
            block_size,
        );
        if !with_impacts && let PostingList::Compressed(posting) = &mut list {
            posting.impacts = None;
        }
        let mut posting = PostingIterator::new("term".into(), 0, 0, list, len);

        // Stay in a block, land on its successor, jump across impact groups,
        // and finally reach the one-document tail.
        for target in [
            0,
            ids[block_size] - 1,
            ids[block_size],
            ids[9 * block_size],
            ids[18 * block_size],
            ids[2 * group - 1],
            ids[2 * group] - 1,
            ids[2 * group],
            ids[len - 1],
            u32::MAX,
        ] {
            let expected = (ids.partition_point(|&id| id <= target) - 1) / block_size;
            let end = ids
                .get((expected + 1) * block_size)
                .map_or(TERMINATED_DOC_ID, |&id| u64::from(id - 1));
            assert_eq!(position_block(&mut posting, target), end);
            assert_eq!(posting.block_idx, expected);
        }
    }

    #[rstest]
    #[case::short_tail(LEGACY_BLOCK_SIZE, 7)]
    #[case::eight_docs(LEGACY_BLOCK_SIZE, 8)]
    #[case::legacy(LEGACY_BLOCK_SIZE, 9)]
    #[case::modern(MAX_POSTING_BLOCK_SIZE, LEGACY_BLOCK_SIZE)]
    fn slice_block_inclusive_bounds(#[case] block_size: usize, #[case] tail: usize) {
        // Cross the signed boundary and leave a gap before each document.
        let len = block_size + tail;
        let ids: Vec<_> = (0..len as u32)
            .map(|i| (1_u32 << 31) - block_size as u32 + 3 * i)
            .collect();
        let list = generate_impact_posting_list_with_freqs_and_block_size(
            ids.clone(),
            vec![1; len],
            vec![1; len],
            block_size,
        );
        let mut posting = PostingIterator::new("term".into(), 0, 0, list, len);
        let mut prev = (usize::MAX, 0);
        for (block, docs) in ids.chunks(block_size).enumerate() {
            posting.block_idx = block;
            for (i, &doc) in docs.iter().enumerate() {
                // Check both a fresh search and a cursor resumed from the previous cut.
                let wide = slice_block(&posting, &mut (usize::MAX, 0), docs[0], doc);
                assert_eq!((wide.lo, wide.hi), (0, i + 1));
                let gap = slice_block(&posting, &mut prev, doc - 1, doc - 1);
                assert_eq!((gap.lo, gap.hi), (i, i));
                let hit = slice_block(&posting, &mut prev, doc, doc);
                assert_eq!((hit.lo, hit.hi), (i, i + 1));
                assert_eq!(prev, (block, i + 1));
            }
        }
        let empty = slice_block(&posting, &mut prev, ids[len - 1] + 1, u32::MAX);
        assert_eq!((empty.lo, empty.hi), (tail, tail));
    }
}
