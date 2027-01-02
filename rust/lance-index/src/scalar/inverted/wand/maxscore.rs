// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bulk MAXSCORE disjunction: clause partitioning, the outer window loop and
//! the inner-window completion kernel.

use arrow_array::Array;
use datafusion_execution::memory_pool::MemoryReservation;
use lance_core::Result;
use smallvec::SmallVec;

use crate::metrics::MetricsCollector;
use crate::scalar::inverted::builder::{BLOCK_SIZE, ScoredDoc};
use crate::scalar::inverted::encoding::MAX_POSTING_BLOCK_SIZE;
use crate::scalar::inverted::query::FtsSearchParams;
use crate::scalar::inverted::scorer::{Scorer, bm25_doc_weight_with_norm};
use crate::scalar::inverted::search_memory::{reserve_bytes, reserve_smallvec};
use crate::scalar::inverted::{DocInfo, FtsSearchMemory, RawDocInfo};

use super::bounds::{
    CompetitiveFloorMode, exclusive_partial_score_limit, score_sum_cannot_compete,
    score_sum_upper_bound, score_sum_upper_bound_factor,
};
use super::collector::TopKCollector;
use super::doc_source::{DocCandidate, WandDocuments};
use super::posting::PostingIterator;
use super::{TERMINATED_DOC_ID, Wand};

impl PostingIterator {
    /// Bulk-score every posting in `[current doc, up_to]` into the window
    /// accumulator (slot = doc - window_min) and leave the iterator on the
    /// first doc beyond `up_to`. This is the Lucene `nextDocsAndScores`
    /// equivalent: it walks the decompressed block arrays directly, with no
    /// per-doc heap traffic.
    // The norm cache arg tips this hot-path fn over the limit; bundling the
    // scoring inputs isn't worth the churn here.
    #[allow(clippy::too_many_arguments)]
    fn collect_window_scores<S: Scorer + ?Sized, D: WandDocuments>(
        &mut self,
        window_min: u64,
        up_to: u64,
        clause_idx: usize,
        docs: &D,
        scorer: &S,
        norm_k: Option<(&[u8], &[f32; 256])>,
        acc: &mut WindowAccumulator,
    ) -> Result<()> {
        if self.doc().is_some_and(|doc| doc.doc_id() < window_min) {
            self.next(window_min);
        }
        match self.list {
            crate::scalar::inverted::QueryPosting::Compressed(ref list) => {
                let shift = list.block_shift();
                let mask = list.block_mask();
                'blocks: while let Some(doc) = self.current_doc {
                    if doc.doc_id() > up_to {
                        break;
                    }
                    let block_idx = self.index >> shift;
                    let block_offset = self.index & mask;
                    // SAFETY: this iterator owns the live state cell and has
                    // exclusive logical access while decoding and scoring the block.
                    let compressed =
                        unsafe { &mut *self.ensure_compressed_block_ptr(list, block_idx) };
                    // Only gather complete groups inside the current window. The scalar
                    // tail below also positions the cursor on the first excluded doc.
                    let mut offset = block_offset;
                    while let Some(ids) = compressed.doc_ids[offset..].first_chunk::<8>() {
                        if u64::from(ids[7]) > up_to {
                            break;
                        }
                        let freqs = &compressed.freqs[offset..offset + 8];
                        let scores = match norm_k {
                            Some((norms, cache)) => score_eight(
                                |i| cache[norms[ids[i] as usize] as usize],
                                |i, norm| {
                                    self.query_weight * bm25_doc_weight_with_norm(freqs[i], norm)
                                },
                            ),
                            None => score_eight(
                                |i| docs.scoring_num_tokens(ids[i]),
                                |i, len| self.query_weight * scorer.doc_weight(freqs[i], len),
                            ),
                        };
                        for i in 0..8 {
                            let slot = (u64::from(ids[i]) - window_min) as usize;
                            acc.add(clause_idx, slot, scores[i], freqs[i])?;
                        }
                        offset += 8;
                    }
                    for offset in offset..compressed.doc_ids.len() {
                        let doc_id = compressed.doc_ids[offset];
                        if u64::from(doc_id) > up_to {
                            self.index = (block_idx << shift) + offset;
                            self.block_idx = block_idx;
                            self.current_doc = Some(DocInfo::Raw(RawDocInfo {
                                doc_id,
                                frequency: compressed.freqs[offset],
                            }));
                            break 'blocks;
                        }
                        let freq = compressed.freqs[offset];
                        // One byte-norm load plus a cached addend replaces
                        // recomputing the BM25 denominator per doc.
                        let doc_weight = match norm_k {
                            Some((norms, cache)) => bm25_doc_weight_with_norm(
                                freq,
                                cache[norms[doc_id as usize] as usize],
                            ),
                            None => scorer.doc_weight(freq, docs.scoring_num_tokens(doc_id)),
                        };
                        let score = self.query_weight * doc_weight;
                        let slot = (u64::from(doc_id) - window_min) as usize;
                        acc.add(clause_idx, slot, score, freq)?;
                    }
                    // Block exhausted: step into the next block (or finish).
                    let next_start = (block_idx + 1) << shift;
                    if next_start >= list.length as usize {
                        self.index = list.length as usize;
                        self.block_idx = self.index >> shift;
                        self.current_doc = None;
                        break;
                    }
                    self.index = next_start;
                    self.block_idx = block_idx + 1;
                    self.current_doc = Some(DocInfo::Raw(RawDocInfo {
                        doc_id: list.block_least_doc_id(block_idx + 1),
                        frequency: 0,
                    }));
                }
            }
            crate::scalar::inverted::QueryPosting::Singleton(ref singleton) => {
                if self.current_doc.is_some() && u64::from(singleton.doc_id) <= up_to {
                    let doc_id = singleton.doc_id;
                    let freq = singleton.frequency;
                    let doc_weight = match norm_k {
                        Some((norms, cache)) => {
                            bm25_doc_weight_with_norm(freq, cache[norms[doc_id as usize] as usize])
                        }
                        None => scorer.doc_weight(freq, docs.scoring_num_tokens(doc_id)),
                    };
                    let score = self.query_weight * doc_weight;
                    let slot = (u64::from(doc_id) - window_min) as usize;
                    acc.add(clause_idx, slot, score, freq)?;
                    self.index = 1;
                    self.block_idx = 0;
                    self.current_doc = None;
                }
            }
            crate::scalar::inverted::QueryPosting::Plain(_) => {
                while let Some(doc) = self.doc() {
                    let doc_id = doc.doc_id();
                    if doc_id > up_to {
                        break;
                    }
                    let doc_length = docs.doc_length(&doc);
                    let score = self.score(scorer, doc.frequency(), doc_length);
                    let slot = (doc_id - window_min) as usize;
                    acc.add(clause_idx, slot, score, doc.frequency())?;
                    self.next(doc_id + 1);
                }
            }
        }
        Ok(())
    }
}

/// Inner window span (in doc ids) of the bulk MAXSCORE path. Same as Lucene's
/// `MaxScoreBulkScorer.INNER_WINDOW_SIZE`.
pub(super) const MAXSCORE_INNER_WINDOW: usize = 1 << 12;

/// One MAXSCORE clause: posting plus the current window bound / prefix used
/// to pick essential vs optional and to complete scores in query order.
pub(super) struct MaxScoreClause {
    pub(super) posting: Box<PostingIterator>,
    pub(super) query_rank: usize,
    pub(super) bound: f32,
    pub(super) prefix_bound: f64,
}

/// Per-window score/frequency accumulator for the bulk MAXSCORE path. Slot i
/// covers doc id `window_min + i`; `freqs` is laid out doc-major as `u16`
/// (with `u16::MAX` spilling to `overflow_freqs`) to halve cache footprint on
/// high-clause OR queries. A per-slot `touched` bitmask records which clauses
/// wrote to each slot in the current inner window so `clear_slot` never zeroes
/// `freqs` and survivors iterate only touched clauses.
struct WindowAccumulator {
    scores: Vec<f32>,
    freqs: Vec<u16>,
    touched: Vec<u64>,
    mask_words: usize,
    overflow_freqs: SmallVec<[(usize, u32); 4]>,
    words: Vec<u64>,
    num_clauses: usize,
    memory: Option<MemoryReservation>,
}

struct TouchedFreqIter<'a> {
    acc: &'a WindowAccumulator,
    start: usize,
    mstart: usize,
    word_idx: usize,
    current_word: u64,
}

impl Iterator for TouchedFreqIter<'_> {
    type Item = (usize, u32);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.current_word != 0 {
                let bit = self.current_word.trailing_zeros() as usize;
                self.current_word &= self.current_word - 1;
                let clause_idx = (self.word_idx << 6) | bit;
                let freq = self.acc.read_freq(self.start + clause_idx);
                if freq > 0 {
                    return Some((clause_idx, freq));
                }
                continue;
            }
            self.word_idx += 1;
            if self.word_idx >= self.acc.mask_words {
                return None;
            }
            self.current_word = self.acc.touched[self.mstart + self.word_idx];
        }
    }
}

impl WindowAccumulator {
    fn new(num_clauses: usize, memory: Option<&FtsSearchMemory>) -> Result<Self> {
        let memory = memory.map(FtsSearchMemory::reservation);
        let mask_words = num_clauses.div_ceil(64).max(1);
        let bytes = MAXSCORE_INNER_WINDOW
            * (size_of::<f32>() + num_clauses * size_of::<u16>() + mask_words * size_of::<u64>())
            + MAXSCORE_INNER_WINDOW / 64 * size_of::<u64>();
        reserve_bytes(memory.as_ref(), bytes)?;
        Ok(Self {
            scores: vec![0.0; MAXSCORE_INNER_WINDOW],
            freqs: vec![0; num_clauses * MAXSCORE_INNER_WINDOW],
            touched: vec![0; MAXSCORE_INNER_WINDOW * mask_words],
            mask_words,
            overflow_freqs: SmallVec::new(),
            words: vec![0; MAXSCORE_INNER_WINDOW / 64],
            num_clauses,
            memory,
        })
    }

    // Keep memory reservation off the common per-hit accumulation path.
    #[cold]
    fn push_overflow(&mut self, idx: usize, freq: u32) -> Result<()> {
        reserve_smallvec(&mut self.overflow_freqs, 1, self.memory.as_ref())?;
        self.overflow_freqs.push((idx, freq));
        Ok(())
    }

    #[inline]
    fn add(&mut self, clause_idx: usize, slot: usize, score: f32, freq: u32) -> Result<()> {
        self.scores[slot] += score;
        // Doc-major layout: one slot's clause frequencies share a cache line.
        let idx = slot * self.num_clauses + clause_idx;
        if freq < u32::from(u16::MAX) {
            self.freqs[idx] = freq as u16;
        } else {
            self.freqs[idx] = u16::MAX;
            self.push_overflow(idx, freq)?;
        }
        if self.mask_words == 1 {
            self.touched[slot] |= 1u64 << clause_idx;
        } else {
            self.touched[slot * self.mask_words + (clause_idx >> 6)] |= 1u64 << (clause_idx & 63);
        }
        self.words[slot >> 6] |= 1u64 << (slot & 63);
        Ok(())
    }

    #[inline]
    fn read_freq(&self, idx: usize) -> u32 {
        let freq = self.freqs[idx];
        if freq < u16::MAX {
            u32::from(freq)
        } else {
            self.overflow_freqs
                .iter()
                .rev()
                .find_map(|&(k, v)| (k == idx).then_some(v))
                .unwrap_or(u32::from(u16::MAX))
        }
    }

    #[inline]
    fn iter_touched(&self, slot: usize) -> TouchedFreqIter<'_> {
        let mstart = slot * self.mask_words;
        TouchedFreqIter {
            acc: self,
            start: slot * self.num_clauses,
            mstart,
            word_idx: 0,
            current_word: self.touched[mstart],
        }
    }

    #[inline]
    fn clear_slot(&mut self, slot: usize) {
        self.scores[slot] = 0.0;
        if self.mask_words == 1 {
            self.touched[slot] = 0;
        } else {
            let mstart = slot * self.mask_words;
            self.touched[mstart..mstart + self.mask_words].fill(0);
        }
        if !self.overflow_freqs.is_empty() {
            let start = slot * self.num_clauses;
            let end = start + self.num_clauses;
            self.overflow_freqs
                .retain(|entry| entry.0 < start || entry.0 >= end);
        }
    }
}

impl<'a, S: Scorer, D: WandDocuments> Wand<'a, S, D> {
    /// Bulk MAXSCORE top-k disjunction, mirroring Lucene's MaxScoreBulkScorer.
    ///
    /// Per outer window (bounded by the essential clauses' block boundaries):
    /// clauses are partitioned into a non-essential prefix — sorted by window
    /// max score, as many as fit under the threshold — and the essential rest.
    /// Essential clauses stream their postings into a window accumulator in
    /// bulk; only accumulated candidates that could still beat the threshold
    /// probe the non-essential clauses. No per-doc heap maintenance happens
    /// anywhere on this path.
    pub(super) fn maxscore_search(
        &mut self,
        params: &FtsSearchParams,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<DocCandidate<D::Candidate>>> {
        let limit = params.limit.unwrap_or(usize::MAX);
        let head_bytes = self.head.capacity() * size_of::<super::HeadPosting>();
        let mut clauses = std::mem::take(&mut self.head)
            .into_vec()
            .into_iter()
            .map(|head| MaxScoreClause {
                posting: head.posting,
                query_rank: 0,
                bound: 0.0,
                prefix_bound: 0.0,
            })
            .collect::<Vec<_>>();
        // Before a competitive floor exists every clause is essential. Keep
        // that exhaustive accumulator in canonical query order so its score
        // can be emitted directly instead of recomputing every contribution.
        clauses.sort_unstable_by_key(|clause| (clause.posting.position, clause.posting.token_id));
        for (query_rank, clause) in clauses.iter_mut().enumerate() {
            clause.query_rank = query_rank;
        }
        let num_query_terms = clauses.len();
        let total_sum_upper_bound_factor = score_sum_upper_bound_factor(num_query_terms);

        let mut acc: Option<WindowAccumulator> = None;
        let mut essential_chunk = Vec::with_capacity(MAX_POSTING_BLOCK_SIZE);
        let mut soa_scratch = MaxScoreSoaScratch::with_query_terms(num_query_terms);
        let workspace_memory = self.memory.map(FtsSearchMemory::reservation);
        if let Some(scratch) = &self.scratch {
            scratch.shrink(head_bytes);
        }
        reserve_bytes(
            workspace_memory.as_ref(),
            clauses.capacity() * size_of::<MaxScoreClause>()
                + essential_chunk.capacity() * size_of::<(u64, u32)>()
                + soa_scratch.retained_bytes(),
        )?;
        let mut candidates = self.new_collector(limit, std::cmp::min(limit, BLOCK_SIZE * 10));
        let norm_k = self.norm_k_cache();
        let norm_k_ref = norm_k
            .as_ref()
            .map(|(norms, cache)| (*norms, cache.as_ref()));
        let mut num_comparisons = 0usize;
        // Adaptive minimum window size (Lucene): grow windows when they yield
        // too few candidates to amortize the per-window bound computations.
        let mut min_window_size = 1u64;
        let mut num_windows = 0u64;
        let mut prev_first_essential = 0usize;

        let max_doc_inclusive = match self.max_doc_id_exclusive {
            Some(0) => return Ok(vec![]),
            Some(max) => Some(max - 1),
            None => None,
        };
        let mut window_min = clauses
            .iter()
            .filter_map(|clause| clause.posting.current_doc_id())
            .min()
            .unwrap_or(TERMINATED_DOC_ID);

        'outer: while window_min < TERMINATED_DOC_ID {
            if max_doc_inclusive.is_some_and(|max| window_min > max) {
                break;
            }
            clauses.retain(|clause| clause.posting.current_doc_id().is_some());
            if clauses.is_empty() {
                break;
            }
            self.raise_to_shared_floor(params.wand_factor);
            if self.cursor_tie_prunes_remaining() {
                break;
            }

            // Window boundary from the previous window's essential clauses
            // only: dense non-essential clauses must not fragment the window.
            let first_window_lead = prev_first_essential.min(clauses.len() - 1);
            let mut window_max = TERMINATED_DOC_ID;
            for clause in &mut clauses {
                let doc = clause
                    .posting
                    .current_doc_id()
                    .expect("exhausted clauses were retained out");
                clause.posting.shallow_next(doc.max(window_min));
            }
            for clause in &clauses[first_window_lead..] {
                window_max = window_max.min(clause.posting.block_end_doc());
            }
            if clauses.len() > 1 {
                // Target at least 32 candidates per clause per window on
                // average before shrinking windows back to block granularity.
                if (num_comparisons as u64) < num_windows * 32 * clauses.len() as u64 {
                    min_window_size = (min_window_size * 2).min(MAXSCORE_INNER_WINDOW as u64);
                } else {
                    min_window_size = 1;
                }
                window_max = window_max.max(window_min.saturating_add(min_window_size - 1));
            }
            if let Some(max_doc) = max_doc_inclusive {
                window_max = window_max.min(max_doc);
            }

            for clause in &mut clauses {
                let doc = clause
                    .posting
                    .doc()
                    .map(|doc| doc.doc_id())
                    .expect("exhausted clauses were retained out");
                clause.bound = if doc > window_max {
                    0.0
                } else {
                    clause
                        .posting
                        .block_max_score_up_to_with_stats(window_max, &self.scorer)
                        .score
                };
            }
            let mut clauses_in_query_order = true;
            let mut first_essential = 0;
            let mut prefix = 0.0_f64;
            if self.threshold > 0.0 {
                clauses.sort_unstable_by(|a, b| a.bound.total_cmp(&b.bound));
                clauses_in_query_order = clauses
                    .windows(2)
                    .all(|window| window[0].query_rank <= window[1].query_rank);
                for (i, clause) in clauses.iter_mut().enumerate() {
                    let next_prefix = prefix + f64::from(clause.bound);
                    let widened = f64::from(score_sum_upper_bound(
                        0.0,
                        next_prefix,
                        score_sum_upper_bound_factor(i + 1),
                    ));
                    if !self.floor_mode.rejects_upper_bound(widened, self.threshold) {
                        break;
                    }
                    prefix = next_prefix;
                    clause.prefix_bound = prefix;
                    first_essential = i + 1;
                }
            }
            prev_first_essential = first_essential;
            num_windows += 1;

            if first_essential == clauses.len() {
                // No clause combination inside this window can beat the
                // threshold: skip it wholesale.
                window_min = match window_max {
                    TERMINATED_DOC_ID => TERMINATED_DOC_ID,
                    max => max + 1,
                };
                // Single live clause: instead of re-running the window
                // machinery once per block, scan the baked per-block bounds
                // for the next block that can beat the threshold. This is the
                // slab form of Lucene's getSkipUpTo and turns dead stretches
                // of a dominant term into a tight load-mul-compare loop.
                if clauses.len() == 1 && window_min != TERMINATED_DOC_ID && self.threshold > 0.0 {
                    let posting = &clauses[0].posting;
                    if let crate::scalar::inverted::QueryPosting::Compressed(ref list) =
                        posting.list
                        && let Some(impacts) = list.impacts.as_ref()
                    {
                        // SAFETY: the posting owns this live state cell; only
                        // its score cache is mutated and no reference escapes.
                        let compressed = unsafe { &mut *posting.compressed_state_ptr() };
                        let bounds = impacts.level0_doc_weight_bounds_cached(
                            &self.scorer,
                            &mut compressed.block_max_window.impact_score_cache,
                        );
                        let query_weight = posting.query_weight;
                        // Position by binary search on the first-doc slab: the
                        // deep cursor lags arbitrarily far behind during long
                        // skip runs, and walking from it re-scans the same
                        // blocks on every dead window.
                        let first_docs = list.block_first_docs();
                        let block_limit = match max_doc_inclusive {
                            Some(max_doc) => first_docs
                                .partition_point(|&first| u64::from(first) <= max_doc)
                                .min(bounds.len()),
                            None => bounds.len(),
                        };
                        let mut block_idx = first_docs
                            .partition_point(|&first| u64::from(first) <= window_min)
                            .saturating_sub(1);
                        while block_idx < block_limit
                            && self.floor_mode.rejects_upper_bound(
                                f64::from(query_weight * bounds[block_idx]),
                                self.threshold,
                            )
                        {
                            block_idx += 1;
                        }
                        window_min = if block_idx < block_limit {
                            window_min.max(u64::from(list.block_least_doc_id(block_idx)))
                        } else {
                            TERMINATED_DOC_ID
                        };
                    }
                }
                continue;
            }

            let total_non_essential_bound = if first_essential > 0 {
                clauses[first_essential - 1].prefix_bound
            } else {
                0.0
            };

            // Single essential clause (the common case once the threshold is
            // competitive): skip dead blocks, take one posting block at a
            // time, and complete ≤2 optionals in SoA buffers. More optionals
            // keep the per-doc LiveHit completion below.
            if first_essential + 1 == clauses.len() {
                #[cfg(test)]
                {
                    self.maxscore_single_essential_windows += 1;
                }
                if first_essential <= 2 {
                    let essential_query_rank = clauses[first_essential].query_rank;
                    let essential_term = clauses[first_essential].posting.term_index();
                    let essential_weight = clauses[first_essential].posting.query_weight;
                    let essential_window_bound = clauses[first_essential].bound;
                    if clauses[first_essential]
                        .posting
                        .current_doc_id()
                        .is_some_and(|doc| doc < window_min)
                    {
                        clauses[first_essential]
                            .posting
                            .next_doc_id(window_min, true);
                    }
                    if self.score_single_essential_upto(
                        &mut clauses,
                        first_essential,
                        first_essential,
                        window_max,
                        essential_query_rank,
                        essential_term,
                        essential_weight,
                        essential_window_bound,
                        total_non_essential_bound,
                        total_sum_upper_bound_factor,
                        norm_k_ref,
                        &mut essential_chunk,
                        &mut soa_scratch,
                        &mut candidates,
                        &mut num_comparisons,
                        params.wand_factor,
                    )? {
                        break 'outer;
                    }
                    window_min = match window_max {
                        TERMINATED_DOC_ID => TERMINATED_DOC_ID,
                        max => max + 1,
                    };
                    continue;
                }
                let (non_essential, essential) = clauses.split_at_mut(first_essential);
                let essential_query_rank = essential[0].query_rank;
                let posting = &mut essential[0].posting;
                if posting.doc().is_some_and(|doc| doc.doc_id() < window_min) {
                    posting.next(window_min);
                }
                let essential_term = posting.term_index();
                let essential_weight = posting.query_weight;
                let sole_query_clause = non_essential.is_empty();
                let scores_by_query_rank = soa_scratch.scores_by_query_rank.as_mut_slice();

                macro_rules! consider_candidate {
                    ($doc:expr, $freq:expr) => {{
                        let doc = $doc;
                        let freq = $freq;
                        num_comparisons += 1;
                        // One byte-norm load + cached addend when available;
                        // the exact doc length is only needed at insert time.
                        let norm_addend =
                            norm_k_ref.map(|(norms, cache)| cache[norms[doc as usize] as usize]);
                        let score = match norm_addend {
                            Some(addend) => {
                                essential_weight * bm25_doc_weight_with_norm(freq, addend)
                            }
                            None => {
                                essential_weight
                                    * self.scorer.doc_weight(
                                        freq,
                                        self.documents.scoring_num_tokens(doc as u32),
                                    )
                            }
                        };
                        if !(self.threshold > 0.0
                            && score_sum_cannot_compete(
                                score,
                                total_non_essential_bound,
                                self.threshold,
                                total_sum_upper_bound_factor,
                                self.floor_mode,
                            ))
                        {
                            if let Some(document_key) =
                                self.documents.document_key_for_doc_id(doc as u32)
                            {
                                let mut total = score;
                                if !sole_query_clause {
                                    scores_by_query_rank.fill(0.0);
                                    scores_by_query_rank[essential_query_rank] = score;
                                }
                                let mut rejected = false;
                                for i in (0..non_essential.len()).rev() {
                                    if self.threshold > 0.0
                                        && score_sum_cannot_compete(
                                            total,
                                            non_essential[i].prefix_bound,
                                            self.threshold,
                                            total_sum_upper_bound_factor,
                                            self.floor_mode,
                                        )
                                    {
                                        rejected = true;
                                        break;
                                    }
                                    let query_rank = non_essential[i].query_rank;
                                    let probe = &mut non_essential[i].posting;
                                    if probe.current_doc_id().is_some_and(|d| d < doc) {
                                        probe.next_doc_id(doc, true);
                                    }
                                    if probe.current_doc_id() == Some(doc)
                                        && let Some(d) = probe.doc()
                                    {
                                        let contribution = match norm_addend {
                                            Some(addend) => {
                                                probe.query_weight
                                                    * bm25_doc_weight_with_norm(
                                                        d.frequency(),
                                                        addend,
                                                    )
                                            }
                                            None => probe.score(
                                                &self.scorer,
                                                d.frequency(),
                                                self.documents.scoring_num_tokens(doc as u32),
                                            ),
                                        };
                                        total += contribution;
                                        scores_by_query_rank[query_rank] = contribution;
                                    }
                                }

                                // Apply the caller's floor mode only after the
                                // canonical query-order score is available.
                                if !rejected {
                                    let canonical_score = if sole_query_clause {
                                        score
                                    } else {
                                        scores_by_query_rank
                                            .iter()
                                            .copied()
                                            .fold(0.0_f32, |sum, contribution| sum + contribution)
                                    };
                                    if self.threshold <= 0.0
                                        || self
                                            .floor_mode
                                            .accepts_score(canonical_score, self.threshold)
                                    {
                                        let doc_length =
                                            self.documents.scoring_num_tokens(doc as u32);
                                        if candidates.insert(
                                            ScoredDoc::new(document_key, canonical_score),
                                            doc_length,
                                            doc,
                                            std::iter::once((essential_term, freq)).chain(
                                                non_essential.iter().filter_map(|clause| {
                                                    clause.posting.doc().and_then(|d| {
                                                        (d.doc_id() == doc).then(|| {
                                                            (
                                                                clause.posting.term_index(),
                                                                d.frequency(),
                                                            )
                                                        })
                                                    })
                                                }),
                                            ),
                                        )? && self
                                            .on_candidate_inserted(&candidates, params.wand_factor)
                                        {
                                            break 'outer;
                                        }
                                    }
                                }
                            }
                        }
                    }};
                }

                match posting.list {
                    crate::scalar::inverted::QueryPosting::Compressed(ref list) => {
                        let shift = list.block_shift();
                        let mask = list.block_mask();
                        'stream: while let Some(cur) = posting.current_doc {
                            if cur.doc_id() > window_max {
                                break;
                            }
                            let block_idx = posting.index >> shift;
                            let block_offset = posting.index & mask;
                            // SAFETY: the posting owns this live state cell and
                            // has exclusive logical access while scoring this block.
                            let compressed = unsafe {
                                &mut *posting.ensure_compressed_block_ptr(list, block_idx)
                            };
                            for offset in block_offset..compressed.doc_ids.len() {
                                let doc_id = compressed.doc_ids[offset];
                                if u64::from(doc_id) > window_max {
                                    posting.index = (block_idx << shift) + offset;
                                    posting.block_idx = block_idx;
                                    posting.current_doc = Some(DocInfo::Raw(RawDocInfo {
                                        doc_id,
                                        frequency: compressed.freqs[offset],
                                    }));
                                    break 'stream;
                                }
                                consider_candidate!(u64::from(doc_id), compressed.freqs[offset]);
                            }
                            let next_start = (block_idx + 1) << shift;
                            if next_start >= list.length as usize {
                                posting.index = list.length as usize;
                                posting.block_idx = posting.index >> shift;
                                posting.current_doc = None;
                                break;
                            }
                            posting.index = next_start;
                            posting.block_idx = block_idx + 1;
                            posting.current_doc = Some(DocInfo::Raw(RawDocInfo {
                                doc_id: list.block_least_doc_id(block_idx + 1),
                                frequency: 0,
                            }));
                        }
                    }
                    crate::scalar::inverted::QueryPosting::Singleton(ref singleton) => {
                        if posting.current_doc.is_some()
                            && u64::from(singleton.doc_id) <= window_max
                        {
                            let doc_id = u64::from(singleton.doc_id);
                            let freq = singleton.frequency;
                            consider_candidate!(doc_id, freq);
                            posting.index = 1;
                            posting.block_idx = 0;
                            posting.current_doc = None;
                        }
                    }
                    crate::scalar::inverted::QueryPosting::Plain(_) => {
                        while let Some(cur) = posting.doc() {
                            let doc = cur.doc_id();
                            if doc > window_max {
                                break;
                            }
                            consider_candidate!(doc, cur.frequency());
                            posting.next(doc + 1);
                        }
                    }
                }

                window_min = match window_max {
                    TERMINATED_DOC_ID => TERMINATED_DOC_ID,
                    max => max + 1,
                };
                continue;
            }

            // Stream the essential clauses through inner windows.
            #[cfg(test)]
            {
                self.maxscore_general_windows += 1;
            }
            let mut inner_min = window_min;
            loop {
                // Lucene `scoreInnerWindow`: when the second essential is at
                // least INNER_WINDOW/2 ahead of the first, the prefix matches
                // a single clause. Complete it with the SoA path instead of
                // scattering two sparse lists into a 4096-slot accumulator.
                //
                // One pass serves both purposes: `top_doc` is also the closest
                // essential cursor, which is what raises `inner_min` to the
                // window floor.
                let mut top_idx = None;
                let mut top_doc = TERMINATED_DOC_ID;
                let mut top2_doc = TERMINATED_DOC_ID;
                for (idx, clause) in clauses.iter().enumerate().skip(first_essential) {
                    let Some(id) = clause.posting.current_doc_id() else {
                        continue;
                    };
                    if id < top_doc {
                        top2_doc = top_doc;
                        top_doc = id;
                        top_idx = Some(idx);
                    } else if id < top2_doc {
                        top2_doc = id;
                    }
                }
                inner_min = inner_min.max(top_doc);
                if inner_min == TERMINATED_DOC_ID || inner_min > window_max {
                    break;
                }
                if let Some(ess_idx) = top_idx
                    && top2_doc.saturating_sub(top_doc) >= (MAXSCORE_INNER_WINDOW / 2) as u64
                    && first_essential <= 2
                    // Reachable, not merely defensive. `shallow_next` only moves
                    // `block_idx` and leaves `current_doc` where it was, so a
                    // window that ends early -- wholesale skip, `inner_min >
                    // window_max`, or the single-essential stream -- can advance
                    // `window_min` past cursors that were never consumed. The
                    // next window then starts with `inner_min` above the smallest
                    // essential doc. Since `upto` is `top2_doc - 1`, the span is
                    // empty when `top2_doc == inner_min` (the call would return
                    // without advancing, leaving `inner_min` stuck) and ends
                    // below `inner_min` when `top2_doc < inner_min` (it would
                    // move `inner_min` backwards onto a span this window has
                    // already passed). Both fall through to the general path.
                    && {
                        let non_empty_span = top2_doc > inner_min;
                        #[cfg(test)]
                        if !non_empty_span {
                            self.maxscore_top2_gap_empty_span += 1;
                        }
                        non_empty_span
                    }
                {
                    let upto = window_max.min(top2_doc.saturating_sub(1));
                    if clauses[ess_idx]
                        .posting
                        .doc()
                        .is_some_and(|doc| doc.doc_id() < inner_min)
                    {
                        clauses[ess_idx].posting.next(inner_min);
                    }
                    let essential_query_rank = clauses[ess_idx].query_rank;
                    let essential_term = clauses[ess_idx].posting.term_index();
                    let essential_weight = clauses[ess_idx].posting.query_weight;
                    let essential_window_bound = clauses[ess_idx].bound;
                    #[cfg(test)]
                    {
                        self.maxscore_single_essential_windows += 1;
                        self.maxscore_top2_gap_windows += 1;
                    }
                    if self.score_single_essential_upto(
                        &mut clauses,
                        first_essential,
                        ess_idx,
                        upto,
                        essential_query_rank,
                        essential_term,
                        essential_weight,
                        essential_window_bound,
                        total_non_essential_bound,
                        total_sum_upper_bound_factor,
                        norm_k_ref,
                        &mut essential_chunk,
                        &mut soa_scratch,
                        &mut candidates,
                        &mut num_comparisons,
                        params.wand_factor,
                    )? {
                        break 'outer;
                    }
                    inner_min = match upto {
                        TERMINATED_DOC_ID => TERMINATED_DOC_ID,
                        max => max + 1,
                    };
                    continue;
                }
                let inner_max =
                    window_max.min(inner_min.saturating_add(MAXSCORE_INNER_WINDOW as u64 - 1));
                if acc.is_none() {
                    acc = Some(WindowAccumulator::new(clauses.len(), self.memory)?);
                }
                let acc = acc
                    .as_mut()
                    .ok_or_else(|| lance_core::Error::internal("missing MAXSCORE accumulator"))?;

                for (clause_idx, clause) in clauses.iter_mut().enumerate().skip(first_essential) {
                    clause.posting.collect_window_scores(
                        inner_min,
                        inner_max,
                        clause_idx,
                        self.documents,
                        &self.scorer,
                        norm_k_ref,
                        acc,
                    )?;
                }

                // Drain candidates in doc order, completing them with the
                // non-essential clauses ordered by descending bound.
                let scores_by_query_rank = soa_scratch.scores_by_query_rank.as_mut_slice();
                for word_idx in 0..acc.words.len() {
                    let mut word = acc.words[word_idx];
                    if word == 0 {
                        continue;
                    }
                    acc.words[word_idx] = 0;
                    while word != 0 {
                        let bit = word.trailing_zeros() as usize;
                        word &= word - 1;
                        let slot = (word_idx << 6) | bit;
                        let doc = inner_min + slot as u64;
                        let mut score = acc.scores[slot];
                        num_comparisons += 1;

                        if self.threshold > 0.0
                            && score_sum_cannot_compete(
                                score,
                                total_non_essential_bound,
                                self.threshold,
                                total_sum_upper_bound_factor,
                                self.floor_mode,
                            )
                        {
                            acc.clear_slot(slot);
                            continue;
                        }

                        let Some(document_key) = self.documents.document_key_for_doc_id(doc as u32)
                        else {
                            acc.clear_slot(slot);
                            continue;
                        };

                        // Doc length is only needed at heap-insert time; the
                        // non-essential completion scores go through the norm
                        // cache when available.
                        let norm_addend =
                            norm_k_ref.map(|(norms, cache)| cache[norms[doc as usize] as usize]);
                        let mut doc_length_cell: Option<u32> = None;
                        let needs_canonical_rescore =
                            first_essential != 0 || !clauses_in_query_order;
                        if needs_canonical_rescore {
                            scores_by_query_rank.fill(0.0);
                        }
                        let mut rejected = false;
                        for i in (0..first_essential).rev() {
                            if self.threshold > 0.0
                                && score_sum_cannot_compete(
                                    score,
                                    clauses[i].prefix_bound,
                                    self.threshold,
                                    total_sum_upper_bound_factor,
                                    self.floor_mode,
                                )
                            {
                                rejected = true;
                                break;
                            }
                            let query_rank = clauses[i].query_rank;
                            let posting = &mut clauses[i].posting;
                            if posting.current_doc_id().is_some_and(|d| d < doc) {
                                posting.next_doc_id(doc, true);
                            }
                            if posting.current_doc_id() == Some(doc)
                                && let Some(d) = posting.doc()
                            {
                                let contribution = match norm_addend {
                                    Some(addend) => {
                                        posting.query_weight
                                            * bm25_doc_weight_with_norm(d.frequency(), addend)
                                    }
                                    None => {
                                        let doc_length =
                                            *doc_length_cell.get_or_insert_with(|| {
                                                self.documents.scoring_num_tokens(doc as u32)
                                            });
                                        posting.score(&self.scorer, d.frequency(), doc_length)
                                    }
                                };
                                score += contribution;
                                if needs_canonical_rescore {
                                    scores_by_query_rank[query_rank] = contribution;
                                }
                            }
                        }

                        if !rejected {
                            let doc_length = doc_length_cell
                                .unwrap_or_else(|| self.documents.scoring_num_tokens(doc as u32));
                            let score = if !needs_canonical_rescore {
                                // `collect_window_scores` visited every
                                // essential clause in query order, so the
                                // accumulator already contains the canonical
                                // f32 fold. Avoid rescoring exhaustive hits.
                                score
                            } else {
                                for (i, freq) in acc.iter_touched(slot) {
                                    let clause = &clauses[i];
                                    let contribution = match norm_addend {
                                        Some(addend) => {
                                            clause.posting.query_weight
                                                * bm25_doc_weight_with_norm(freq, addend)
                                        }
                                        None => {
                                            clause.posting.score(&self.scorer, freq, doc_length)
                                        }
                                    };
                                    scores_by_query_rank[clause.query_rank] = contribution;
                                }
                                scores_by_query_rank
                                    .iter()
                                    .copied()
                                    .fold(0.0_f32, |sum, contribution| sum + contribution)
                            };
                            if self.threshold > 0.0
                                && !self.floor_mode.accepts_score(score, self.threshold)
                            {
                                acc.clear_slot(slot);
                                continue;
                            }
                            let non_essential_freqs =
                                clauses[..first_essential].iter().filter_map(|clause| {
                                    clause.posting.doc().and_then(|d| {
                                        (d.doc_id() == doc)
                                            .then(|| (clause.posting.term_index(), d.frequency()))
                                    })
                                });
                            let essential_freqs = acc
                                .iter_touched(slot)
                                .map(|(i, freq)| (clauses[i].posting.term_index(), freq));
                            if candidates.insert(
                                ScoredDoc::new(document_key, score),
                                doc_length,
                                doc,
                                non_essential_freqs.chain(essential_freqs),
                            )? && self.on_candidate_inserted(&candidates, params.wand_factor)
                            {
                                acc.clear_slot(slot);
                                break 'outer;
                            }
                        }
                        acc.clear_slot(slot);
                    }
                }
                if inner_max >= window_max {
                    break;
                }
                inner_min = inner_max + 1;
            }

            window_min = match window_max {
                TERMINATED_DOC_ID => TERMINATED_DOC_ID,
                max => max + 1,
            };
        }

        metrics.record_comparisons(num_comparisons);

        self.finish_collector(candidates)
    }
}

// Inner-window work for MAXSCORE: block skip, two-pointer optional freqs,
// and SoA completion for one essential plus at most two optionals.
//
// Lucene's `scoreInnerWindowSingleEssentialClause`. Two-essential compact
// union is intentionally not ported.

/// `floor_mode` is the caller's, not a constant: a floor held up by a sibling
/// partition must admit equal scores so the cross-partition merge can rank them
/// on the partition ordinal. Hardcoding `Exclusive` here prunes a tied winner
/// before it is ever scored, and no later comparator can recover it.
#[inline]
pub(super) fn cannot_compete(
    partial: f32,
    remaining_upper_bound: f64,
    floor: f32,
    upper_bound_factor: f64,
    floor_mode: CompetitiveFloorMode,
) -> bool {
    floor > 0.0
        && score_sum_cannot_compete(
            partial,
            remaining_upper_bound,
            floor,
            upper_bound_factor,
            floor_mode,
        )
}

fn bm25_tf_from_caches(
    query_weight: f32,
    freq: u32,
    doc: u32,
    quantized: Option<(&[u8], &[f32; 256])>,
) -> Option<f32> {
    let (norms, cache) = quantized?;
    Some(query_weight * bm25_doc_weight_with_norm(freq, cache[norms[doc as usize] as usize]))
}

/// The collector does not advance during this pass, so the floor and
/// optional bound are fixed. Invert the widened comparison once per batch,
/// then visit the surviving lanes from low to high to preserve posting order.
#[inline]
fn for_each_competitive_hit(
    mut hits: &[(u64, u32)],
    mut scores: &[f32],
    remaining: f64,
    floor: f32,
    factor: f64,
    mode: CompetitiveFloorMode,
    mut visit: impl FnMut((u64, u32), f32),
) {
    debug_assert_eq!(hits.len(), scores.len());
    // Match score_sum_cannot_compete: an inclusive floor still admits ties.
    // Use the scalar predicate for exceptional inputs and partial groups.
    if floor > 0.0 && floor.is_finite() && hits.len() >= 8 {
        let cutoff = if mode.is_inclusive() {
            floor.next_down()
        } else {
            floor
        };
        if let Some(limit) = exclusive_partial_score_limit(remaining, cutoff, factor) {
            let (groups, tail) = hits.as_chunks::<8>();
            let (values, rest) = scores.as_chunks::<8>();
            for (group, block) in groups.iter().zip(values) {
                let mut rejected = 0u8;
                for (i, &score) in block.iter().enumerate() {
                    rejected |= u8::from(score <= limit) << i;
                }
                let mut keep = !rejected;
                while keep != 0 {
                    let i = keep.trailing_zeros() as usize;
                    visit(group[i], block[i]);
                    keep &= keep - 1;
                }
            }
            hits = tail;
            scores = rest;
        }
    }
    for (&hit, &score) in hits.iter().zip(scores) {
        if !cannot_compete(score, remaining, floor, factor, mode) {
            visit(hit, score);
        }
    }
}

// Gather document data before the arithmetic so independent scores can
// vectorize without changing the order of operations within a document.
#[inline]
fn score_eight<T: Copy>(lookup: impl Fn(usize) -> T, score: impl Fn(usize, T) -> f32) -> [f32; 8] {
    let values: [T; 8] = std::array::from_fn(lookup);
    std::array::from_fn(|i| score(i, values[i]))
}

fn bulk_bm25_tf(
    query_weight: f32,
    hits: &[(u64, u32)],
    quantized: Option<(&[u8], &[f32; 256])>,
    doc_length: impl Fn(u64) -> u32,
    doc_weight: impl Fn(u32, u32) -> f32,
    out: &mut Vec<f32>,
) {
    #[inline]
    fn append_scores<T: Copy>(
        hits: &[(u64, u32)],
        lookup: impl Fn(u64) -> T,
        score: impl Fn(u32, T) -> f32,
        out: &mut Vec<f32>,
    ) {
        let (chunks, tail) = hits.as_chunks::<8>();
        for chunk in chunks {
            let scores = score_eight(|i| lookup(chunk[i].0), |i, value| score(chunk[i].1, value));
            out.extend_from_slice(&scores);
        }
        for &(doc, freq) in tail {
            out.push(score(freq, lookup(doc)));
        }
    }

    out.clear();
    out.reserve(hits.len());
    if let Some((norms, cache)) = quantized {
        append_scores(
            hits,
            |doc| cache[norms[doc as usize] as usize],
            |freq, norm| query_weight * bm25_doc_weight_with_norm(freq, norm),
            out,
        );
    } else {
        append_scores(
            hits,
            doc_length,
            |freq, len| query_weight * doc_weight(freq, len),
            out,
        );
    }
}

/// Sum 1..=3 `(query_rank, score)` pairs with distinct `query_rank`s in
/// canonical ascending `query_rank` order, folding from `+0.0_f32` so the
/// IEEE-754 result is bit-identical to zero-initializing a
/// `num_query_terms`-wide buffer and folding left-to-right.
#[inline]
fn canonical_small_score_sum(terms: &mut [(usize, f32)]) -> f32 {
    for i in 1..terms.len() {
        let mut j = i;
        while j > 0 && terms[j - 1].0 > terms[j].0 {
            terms.swap(j - 1, j);
            j -= 1;
        }
    }
    debug_assert!(
        terms.windows(2).all(|w| w[0].0 < w[1].0),
        "canonical_small_score_sum requires distinct query_rank entries"
    );
    terms.iter().fold(0.0_f32, |sum, &(_, score)| sum + score)
}

/// Lucene `DocAndScoreAccBuffer`: SoA vectors reused across essential blocks,
/// plus `scores_by_query_rank` reused by `maxscore_search` canonical rescoring.
pub(super) struct MaxScoreSoaScratch {
    docs: Vec<u64>,
    ess_scores: Vec<f32>,
    ess_freqs: Vec<u32>,
    raw_scores: Vec<f32>,
    opt_scores: Vec<f32>,
    opt_freqs: Vec<u32>,
    opt_s: [Vec<f32>; 2],
    opt_f: [Vec<u32>; 2],
    partial: Vec<f32>,
    scores_by_query_rank: SmallVec<[f32; 16]>,
}

impl MaxScoreSoaScratch {
    fn retained_bytes(&self) -> usize {
        self.docs.capacity() * size_of::<u64>()
            + (self.ess_scores.capacity()
                + self.ess_freqs.capacity()
                + self.raw_scores.capacity()
                + self.opt_scores.capacity()
                + self.opt_freqs.capacity()
                + self.partial.capacity()
                + self.opt_s.iter().map(Vec::capacity).sum::<usize>()
                + self.opt_f.iter().map(Vec::capacity).sum::<usize>())
                * size_of::<u32>()
            + if self.scores_by_query_rank.spilled() {
                self.scores_by_query_rank.capacity() * size_of::<f32>()
            } else {
                0
            }
    }

    pub(super) fn with_query_terms(num_query_terms: usize) -> Self {
        // One decompressed posting block is the largest chunk
        // `take_docs_one_block_upto` can hand over, so sizing to it keeps the
        // dense case off the allocator's path.
        Self {
            docs: Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
            ess_scores: Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
            ess_freqs: Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
            raw_scores: Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
            opt_scores: Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
            opt_freqs: Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
            opt_s: [
                Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
                Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
            ],
            opt_f: [
                Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
                Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
            ],
            partial: Vec::with_capacity(MAX_POSTING_BLOCK_SIZE),
            scores_by_query_rank: SmallVec::from_elem(0.0, num_query_terms),
        }
    }
}

impl PostingIterator {
    /// Lucene `ScorerUtil.applyOptionalClause`: fill `out_freqs[i]` with this
    /// clause's frequency at sorted `docs[i]`, or 0 on a miss.
    pub(super) fn merge_optional_freqs(&mut self, docs: &[u64], out_freqs: &mut [u32]) {
        debug_assert_eq!(docs.len(), out_freqs.len());
        out_freqs.fill(0);
        if docs.is_empty() {
            return;
        }
        if self.current_doc_id().is_some_and(|cur| cur < docs[0]) {
            self.next_doc_id(docs[0], true);
        }
        if let crate::scalar::inverted::QueryPosting::Singleton(ref singleton) = self.list {
            if self.current_doc.is_some() {
                let target = u64::from(singleton.doc_id);
                if let Ok(pos) = docs.binary_search(&target) {
                    out_freqs[pos] = singleton.frequency;
                    self.index = 1;
                    self.block_idx = 0;
                    self.current_doc = None;
                } else if *docs.last().unwrap() >= target {
                    self.index = 1;
                    self.block_idx = 0;
                    self.current_doc = None;
                }
            }
            return;
        }
        if matches!(self.list, crate::scalar::inverted::QueryPosting::Plain(_)) {
            for (i, &doc) in docs.iter().enumerate() {
                if self.doc().is_some_and(|cur| cur.doc_id() < doc) {
                    self.next(doc);
                }
                if let Some(cur) = self.doc()
                    && cur.doc_id() == doc
                {
                    out_freqs[i] = cur.frequency();
                }
            }
            return;
        }
        // Give each frequency slice the same extent as its doc IDs so
        // the merge can check both arrays with a single index per side.
        let out_freqs = &mut out_freqs[..docs.len()];
        let shift = match &self.list {
            crate::scalar::inverted::QueryPosting::Compressed(list) => list.block_shift(),
            _ => return,
        };
        let length = match &self.list {
            crate::scalar::inverted::QueryPosting::Compressed(list) => list.length as usize,
            _ => return,
        };
        let mut i = 0usize;
        while i < docs.len() {
            let Some(cur) = self.current_doc else {
                return;
            };
            let cur_id = cur.doc_id();
            while i < docs.len() && docs[i] < cur_id {
                i += 1;
            }
            if i >= docs.len() {
                return;
            }
            if docs[i] > cur_id {
                self.next_doc_id(docs[i], true);
                continue;
            }
            let block_idx = self.index >> shift;
            let mask = match &self.list {
                crate::scalar::inverted::QueryPosting::Compressed(list) => list.block_mask(),
                _ => return,
            };
            let (stay, end_of_block) = match &self.list {
                crate::scalar::inverted::QueryPosting::Compressed(list) => {
                    // SAFETY: the prepared block pointer is valid for this
                    // iterator's live state; only shared access is used in this loop.
                    let compressed = unsafe { &*self.ensure_compressed_block_ptr(list, block_idx) };
                    let mut j = self.index & mask;
                    let n = compressed.doc_ids.len();
                    let freqs = &compressed.freqs[..n];
                    while i < docs.len() && j < n {
                        let block_doc = u64::from(compressed.doc_ids[j]);
                        if block_doc < docs[i] {
                            j += 1;
                        } else if block_doc == docs[i] {
                            out_freqs[i] = freqs[j];
                            i += 1;
                            j += 1;
                        } else {
                            i += 1;
                        }
                    }
                    let stay = (j < n).then(|| (compressed.doc_ids[j], freqs[j]));
                    (stay, j)
                }
                _ => return,
            };
            if let Some((doc_id, frequency)) = stay {
                self.index = (block_idx << shift) + end_of_block;
                self.block_idx = block_idx;
                self.current_doc = Some(DocInfo::Raw(RawDocInfo { doc_id, frequency }));
            } else {
                let next_start = (block_idx + 1) << shift;
                if next_start >= length {
                    self.index = length;
                    self.block_idx = self.index >> shift;
                    self.current_doc = None;
                } else {
                    self.index = next_start;
                    self.block_idx = block_idx + 1;
                    let next_doc_id = match &self.list {
                        crate::scalar::inverted::QueryPosting::Compressed(list) => {
                            list.block_least_doc_id(block_idx + 1)
                        }
                        _ => return,
                    };
                    self.current_doc = Some(DocInfo::Raw(RawDocInfo {
                        doc_id: next_doc_id,
                        frequency: 0,
                    }));
                }
            }
        }
    }

    /// Copy one decompressed posting block (or a 128-doc Plain slice) with
    /// `doc_id <= window_max` into `out`. Leaves the cursor on the first doc
    /// beyond that chunk.
    pub(super) fn take_docs_one_block_upto(&mut self, window_max: u64, out: &mut Vec<(u64, u32)>) {
        out.clear();
        match self.list {
            crate::scalar::inverted::QueryPosting::Compressed(ref list) => {
                let Some(cur) = self.current_doc else {
                    return;
                };
                if cur.doc_id() > window_max {
                    return;
                }
                let shift = list.block_shift();
                let mask = list.block_mask();
                let block_idx = self.index >> shift;
                let block_offset = self.index & mask;
                // SAFETY: this iterator owns the live state cell and has
                // exclusive logical access while copying the prepared block.
                let compressed = unsafe { &mut *self.ensure_compressed_block_ptr(list, block_idx) };
                for offset in block_offset..compressed.doc_ids.len() {
                    let doc_id = compressed.doc_ids[offset];
                    if u64::from(doc_id) > window_max {
                        self.index = (block_idx << shift) + offset;
                        self.block_idx = block_idx;
                        self.current_doc = Some(DocInfo::Raw(RawDocInfo {
                            doc_id,
                            frequency: compressed.freqs[offset],
                        }));
                        return;
                    }
                    out.push((u64::from(doc_id), compressed.freqs[offset]));
                }
                let next_start = (block_idx + 1) << shift;
                if next_start >= list.length as usize {
                    self.index = list.length as usize;
                    self.block_idx = self.index >> shift;
                    self.current_doc = None;
                    return;
                }
                self.index = next_start;
                self.block_idx = block_idx + 1;
                self.current_doc = Some(DocInfo::Raw(RawDocInfo {
                    doc_id: list.block_least_doc_id(block_idx + 1),
                    frequency: 0,
                }));
            }
            crate::scalar::inverted::QueryPosting::Singleton(ref singleton) => {
                if self.current_doc.is_some() && u64::from(singleton.doc_id) <= window_max {
                    out.push((u64::from(singleton.doc_id), singleton.frequency));
                    self.index = 1;
                    self.block_idx = 0;
                    self.current_doc = None;
                }
            }
            crate::scalar::inverted::QueryPosting::Plain(_) => {
                while let Some(cur) = self.doc() {
                    let doc = cur.doc_id();
                    if doc > window_max {
                        break;
                    }
                    out.push((doc, cur.frequency()));
                    self.next(doc + 1);
                    if out.len() >= 128 {
                        break;
                    }
                }
            }
        }
    }

    /// Advance to the first doc of the next posting block, or exhaust.
    pub(super) fn skip_current_block(&mut self) -> bool {
        match self.list {
            crate::scalar::inverted::QueryPosting::Compressed(ref list) => {
                let next_block = self.block_idx + 1;
                if next_block < list.blocks.len() {
                    let next_doc = list.block_least_doc_id(next_block);
                    self.block_idx = next_block;
                    self.index = next_block << list.block_shift();
                    self.current_doc = Some(DocInfo::Raw(RawDocInfo {
                        doc_id: next_doc,
                        frequency: 0,
                    }));
                    true
                } else {
                    self.index = list.length as usize;
                    self.block_idx = self.index >> list.block_shift();
                    self.current_doc = None;
                    false
                }
            }
            crate::scalar::inverted::QueryPosting::Singleton(_) => {
                self.index = 1;
                self.block_idx = 0;
                self.current_doc = None;
                false
            }
            crate::scalar::inverted::QueryPosting::Plain(_) => {
                self.current_doc = None;
                false
            }
        }
    }
}

impl<'a, S: Scorer, D: WandDocuments> Wand<'a, S, D> {
    /// Skip dead essential blocks and complete surviving docs with at most
    /// two optional clauses via SoA buffers.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn score_single_essential_upto(
        &mut self,
        clauses: &mut [MaxScoreClause],
        first_essential: usize,
        ess_idx: usize,
        upto: u64,
        essential_query_rank: usize,
        essential_term: u32,
        essential_weight: f32,
        essential_window_bound: f32,
        total_non_essential_bound: f64,
        total_sum_upper_bound_factor: f64,
        norm_k_ref: Option<(&[u8], &[f32; 256])>,
        essential_chunk: &mut Vec<(u64, u32)>,
        scratch: &mut MaxScoreSoaScratch,
        candidates: &mut TopKCollector<'_>,
        num_comparisons: &mut usize,
        wand_factor: f32,
    ) -> Result<bool> {
        // Deleted rows are still named by the posting list and are only
        // rejected when the hit is inserted, so on a partition with deletions
        // this path would merge and score the optionals for documents it is
        // about to drop -- the per-document path it replaced asked about
        // visibility before touching any optional. Asking up front cannot
        // change a result (an invisible document is dropped either way), but it
        // is only worth doing when something can actually be invisible: on a
        // fully visible partition it is a scan that rejects nothing.
        // `any_invisible` is O(1) and conservative -- it errs towards probing,
        // so skipping the probe can only give up the saving, never a document.
        // (`visible_cost_upper_bound` cannot stand in for it: a deletion
        // vector too large to materialize still reports the full count.)
        let probe_visibility = self.documents.any_invisible();
        loop {
            // Lucene `nextPostings(upTo)`: do not advance past this call's
            // exclusive end. After `take_docs` the cursor already sits on the
            // first doc of the next block, which may belong to a later window
            // whose optional remainder is larger.
            if clauses[ess_idx]
                .posting
                .current_doc_id()
                .is_none_or(|doc| doc > upto)
            {
                break;
            }
            if self.threshold > 0.0 {
                let block_max = clauses[ess_idx].posting.block_max_score(&self.scorer);
                if cannot_compete(
                    block_max,
                    total_non_essential_bound,
                    self.threshold,
                    total_sum_upper_bound_factor,
                    self.floor_mode,
                ) {
                    // `skip_current_block()` also drops the documents past `upto`,
                    // which belong to a later window. Meeting them again through a
                    // different essential would score them without this clause's
                    // contribution, so only skip wholesale when the whole block
                    // lies inside the span this call was asked to complete.
                    if upto < clauses[ess_idx].posting.block_end_doc() {
                        // `upto` can be the terminator, in which case there is
                        // nothing left for this call to complete.
                        if upto >= u32::MAX as u64 {
                            break;
                        }
                        clauses[ess_idx].posting.next_doc_id(upto + 1, true);
                        break;
                    }
                    #[cfg(test)]
                    {
                        self.maxscore_essential_blocks_skipped += 1;
                    }
                    let more = clauses[ess_idx].posting.skip_current_block();
                    if !more
                        || clauses[ess_idx]
                            .posting
                            .current_doc_id()
                            .is_none_or(|doc| doc > upto)
                    {
                        break;
                    }
                    continue;
                }
            }
            clauses[ess_idx]
                .posting
                .take_docs_one_block_upto(upto, essential_chunk);
            if essential_chunk.is_empty() {
                break;
            }
            if probe_visibility {
                essential_chunk.retain(|(doc, _)| {
                    self.documents
                        .document_key_for_doc_id(*doc as u32)
                        .is_some()
                });
                if essential_chunk.is_empty() {
                    // The whole block was invisible; `take_docs` already left
                    // the cursor on the next one.
                    continue;
                }
            }
            let (non_essential, _) = clauses.split_at_mut(first_essential);
            if self.complete_maxscore_single_essential(
                essential_chunk,
                non_essential,
                essential_query_rank,
                essential_term,
                essential_weight,
                essential_window_bound,
                total_non_essential_bound,
                total_sum_upper_bound_factor,
                norm_k_ref,
                scratch,
                candidates,
                num_comparisons,
                wand_factor,
            )? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_maxscore_single_essential(
        &mut self,
        hits: &[(u64, u32)],
        non_essential: &mut [MaxScoreClause],
        essential_query_rank: usize,
        essential_term: u32,
        essential_weight: f32,
        essential_window_bound: f32,
        total_non_essential_bound: f64,
        total_sum_upper_bound_factor: f64,
        norm_k_ref: Option<(&[u8], &[f32; 256])>,
        scratch: &mut MaxScoreSoaScratch,
        candidates: &mut TopKCollector<'_>,
        num_comparisons: &mut usize,
        wand_factor: f32,
    ) -> Result<bool> {
        debug_assert!(non_essential.len() <= 2);
        scratch.docs.clear();
        scratch.ess_scores.clear();
        scratch.ess_freqs.clear();
        scratch.opt_scores.clear();
        scratch.opt_freqs.clear();
        bulk_bm25_tf(
            essential_weight,
            hits,
            norm_k_ref,
            |doc| self.documents.scoring_num_tokens(doc as u32),
            |freq, len| self.scorer.doc_weight(freq, len),
            &mut scratch.raw_scores,
        );
        *num_comparisons += hits.len();
        for_each_competitive_hit(
            hits,
            &scratch.raw_scores,
            total_non_essential_bound,
            self.threshold,
            total_sum_upper_bound_factor,
            self.floor_mode,
            |(doc, freq), score| {
                scratch.docs.push(doc);
                scratch.ess_scores.push(score);
                scratch.ess_freqs.push(freq);
            },
        );
        if scratch.docs.is_empty() {
            return Ok(false);
        }

        let mut opt_term = 0u32;
        let mut opt_rank = 0usize;

        if non_essential.len() == 1 {
            let optional = &mut non_essential[0];
            opt_term = optional.posting.term_index();
            opt_rank = optional.query_rank;
            let require_best = essential_window_bound.is_finite()
                && essential_window_bound > 0.0
                && cannot_compete(
                    essential_window_bound,
                    0.0,
                    self.threshold,
                    total_sum_upper_bound_factor,
                    self.floor_mode,
                );
            let query_weight = optional.posting.query_weight;
            // With a single optional clause `total_non_essential_bound` is that
            // clause's own `prefix_bound`, so the entry filter above already
            // applied this predicate; re-running it here was a no-op pass.
            scratch.opt_scores.clear();
            scratch.opt_scores.resize(scratch.docs.len(), 0.0);
            scratch.opt_freqs.clear();
            scratch.opt_freqs.resize(scratch.docs.len(), 0);
            let probe = &mut optional.posting;
            probe.merge_optional_freqs(&scratch.docs, &mut scratch.opt_freqs);
            let mut w = 0usize;
            for r in 0..scratch.docs.len() {
                let freq = scratch.opt_freqs[r];
                if freq == 0 && require_best {
                    continue;
                }
                let contribution = if freq == 0 {
                    0.0
                } else {
                    bm25_tf_from_caches(query_weight, freq, scratch.docs[r] as u32, norm_k_ref)
                        .unwrap_or_else(|| {
                            probe.score(
                                &self.scorer,
                                freq,
                                self.documents.scoring_num_tokens(scratch.docs[r] as u32),
                            )
                        })
                };
                scratch.docs[w] = scratch.docs[r];
                scratch.ess_scores[w] = scratch.ess_scores[r];
                scratch.ess_freqs[w] = scratch.ess_freqs[r];
                scratch.opt_scores[w] = contribution;
                scratch.opt_freqs[w] = freq;
                w += 1;
            }
            scratch.docs.truncate(w);
            scratch.ess_scores.truncate(w);
            scratch.ess_freqs.truncate(w);
            scratch.opt_scores.truncate(w);
            scratch.opt_freqs.truncate(w);
        } else if non_essential.len() == 2 {
            let n_live = scratch.docs.len();
            for slot in 0..2 {
                scratch.opt_s[slot].clear();
                scratch.opt_s[slot].resize(n_live, 0.0);
                scratch.opt_f[slot].clear();
                scratch.opt_f[slot].resize(n_live, 0);
            }
            scratch.partial.clear();
            scratch.partial.extend_from_slice(&scratch.ess_scores);
            let opt_term = [
                non_essential[0].posting.term_index(),
                non_essential[1].posting.term_index(),
            ];
            let opt_rank = [non_essential[0].query_rank, non_essential[1].query_rank];
            let remaining_without_best = non_essential[0].prefix_bound;
            let require_best = essential_window_bound.is_finite()
                && essential_window_bound > 0.0
                && remaining_without_best.is_finite()
                && cannot_compete(
                    essential_window_bound,
                    remaining_without_best,
                    self.threshold,
                    total_sum_upper_bound_factor,
                    self.floor_mode,
                );
            let apply = [1usize, 0];
            for (step, &idx) in apply.iter().enumerate() {
                let required = require_best && step == 0;
                let query_weight = non_essential[idx].posting.query_weight;
                // Step 0 probes the second optional, whose `prefix_bound` is
                // `total_non_essential_bound`; the entry filter already applied
                // that predicate while `partial` still equalled the essential
                // score, so re-filtering here would be a no-op pass.
                if !required && step > 0 {
                    let prefix_bound = non_essential[idx].prefix_bound;
                    let mut w = 0usize;
                    for r in 0..scratch.docs.len() {
                        if cannot_compete(
                            scratch.partial[r],
                            prefix_bound,
                            self.threshold,
                            total_sum_upper_bound_factor,
                            self.floor_mode,
                        ) {
                            continue;
                        }
                        scratch.docs[w] = scratch.docs[r];
                        scratch.ess_scores[w] = scratch.ess_scores[r];
                        scratch.ess_freqs[w] = scratch.ess_freqs[r];
                        scratch.opt_s[0][w] = scratch.opt_s[0][r];
                        scratch.opt_s[1][w] = scratch.opt_s[1][r];
                        scratch.opt_f[0][w] = scratch.opt_f[0][r];
                        scratch.opt_f[1][w] = scratch.opt_f[1][r];
                        scratch.partial[w] = scratch.partial[r];
                        w += 1;
                    }
                    scratch.docs.truncate(w);
                    scratch.ess_scores.truncate(w);
                    scratch.ess_freqs.truncate(w);
                    scratch.partial.truncate(w);
                    scratch.opt_s[0].truncate(w);
                    scratch.opt_s[1].truncate(w);
                    scratch.opt_f[0].truncate(w);
                    scratch.opt_f[1].truncate(w);
                    if scratch.docs.is_empty() {
                        return Ok(false);
                    }
                }
                let n = scratch.docs.len();
                scratch.opt_f[idx].clear();
                scratch.opt_f[idx].resize(n, 0);
                let probe = &mut non_essential[idx].posting;
                probe.merge_optional_freqs(&scratch.docs, &mut scratch.opt_f[idx]);
                let mut w = 0usize;
                for r in 0..n {
                    let freq = scratch.opt_f[idx][r];
                    if freq == 0 && required {
                        continue;
                    }
                    let contribution = if freq == 0 {
                        0.0
                    } else {
                        bm25_tf_from_caches(query_weight, freq, scratch.docs[r] as u32, norm_k_ref)
                            .unwrap_or_else(|| {
                                probe.score(
                                    &self.scorer,
                                    freq,
                                    self.documents.scoring_num_tokens(scratch.docs[r] as u32),
                                )
                            })
                    };
                    scratch.docs[w] = scratch.docs[r];
                    scratch.ess_scores[w] = scratch.ess_scores[r];
                    scratch.ess_freqs[w] = scratch.ess_freqs[r];
                    scratch.opt_s[0][w] = scratch.opt_s[0][r];
                    scratch.opt_s[1][w] = scratch.opt_s[1][r];
                    scratch.opt_f[0][w] = scratch.opt_f[0][r];
                    scratch.opt_f[1][w] = scratch.opt_f[1][r];
                    scratch.opt_s[idx][w] = contribution;
                    scratch.opt_f[idx][w] = freq;
                    scratch.partial[w] = scratch.partial[r] + contribution;
                    w += 1;
                }
                scratch.docs.truncate(w);
                scratch.ess_scores.truncate(w);
                scratch.ess_freqs.truncate(w);
                scratch.partial.truncate(w);
                scratch.opt_s[0].truncate(w);
                scratch.opt_s[1].truncate(w);
                scratch.opt_f[0].truncate(w);
                scratch.opt_f[1].truncate(w);
                if scratch.docs.is_empty() {
                    return Ok(false);
                }
            }
            for i in 0..scratch.docs.len() {
                let mut active = [(essential_query_rank, scratch.ess_scores[i]); 3];
                let mut active_len = 1usize;
                for (o, &rank) in opt_rank.iter().enumerate() {
                    if scratch.opt_f[o][i] > 0 {
                        active[active_len] = (rank, scratch.opt_s[o][i]);
                        active_len += 1;
                    }
                }
                let canonical = canonical_small_score_sum(&mut active[..active_len]);
                if (self.threshold > 0.0
                    && !self.floor_mode.accepts_score(canonical, self.threshold))
                    || candidates.rejects_score(canonical)
                {
                    continue;
                }
                let Some(document_key) = self
                    .documents
                    .document_key_for_doc_id(scratch.docs[i] as u32)
                else {
                    continue;
                };
                let doc_length = self.documents.scoring_num_tokens(scratch.docs[i] as u32);
                let mut freqs = SmallVec::<[(u32, u32); 3]>::new();
                freqs.push((essential_term, scratch.ess_freqs[i]));
                for (o, &term) in opt_term.iter().enumerate() {
                    if scratch.opt_f[o][i] > 0 {
                        freqs.push((term, scratch.opt_f[o][i]));
                    }
                }
                if candidates.insert(
                    ScoredDoc::new(document_key, canonical),
                    doc_length,
                    scratch.docs[i],
                    freqs.into_iter(),
                )? && self.on_candidate_inserted(candidates, wand_factor)
                {
                    return Ok(true);
                }
            }
            return Ok(false);
        }

        for i in 0..scratch.docs.len() {
            let opt_freq = if non_essential.len() == 1 {
                scratch.opt_freqs.get(i).copied().unwrap_or(0)
            } else {
                0
            };
            let canonical = if non_essential.is_empty() {
                scratch.ess_scores[i]
            } else if opt_freq > 0 {
                let mut active = [
                    (essential_query_rank, scratch.ess_scores[i]),
                    (opt_rank, scratch.opt_scores[i]),
                ];
                canonical_small_score_sum(&mut active)
            } else {
                0.0_f32 + scratch.ess_scores[i]
            };
            if (self.threshold > 0.0 && !self.floor_mode.accepts_score(canonical, self.threshold))
                || candidates.rejects_score(canonical)
            {
                continue;
            }
            let Some(document_key) = self
                .documents
                .document_key_for_doc_id(scratch.docs[i] as u32)
            else {
                continue;
            };
            let doc_length = self.documents.scoring_num_tokens(scratch.docs[i] as u32);
            let mut freqs = SmallVec::<[(u32, u32); 2]>::new();
            freqs.push((essential_term, scratch.ess_freqs[i]));
            if opt_freq > 0 {
                freqs.push((opt_term, opt_freq));
            }
            if candidates.insert(
                ScoredDoc::new(document_key, canonical),
                doc_length,
                scratch.docs[i],
                freqs.into_iter(),
            )? && self.on_candidate_inserted(candidates, wand_factor)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expected_base_bytes(num_clauses: usize) -> usize {
        let mask_words = num_clauses.div_ceil(64).max(1);
        MAXSCORE_INNER_WINDOW
            * (size_of::<f32>() + num_clauses * size_of::<u16>() + mask_words * size_of::<u64>())
            + MAXSCORE_INNER_WINDOW / 64 * size_of::<u64>()
    }

    #[test]
    fn window_scoring_resumes_at_the_first_excluded_doc() {
        use super::super::tests::generate_impact_posting_list_with_freqs_and_block_size;
        use crate::scalar::inverted::{DocSet, LEGACY_BLOCK_SIZE, scorer::MemBM25Scorer};

        let scorer = MemBM25Scorer::new(5000, 100, Default::default());
        let cache = std::array::from_fn(|i| 0.3 + i as f32 * 0.01);
        for size in [LEGACY_BLOCK_SIZE, MAX_POSTING_BLOCK_SIZE] {
            let n = size + 17;
            let mut docs = DocSet::default();
            let freqs: Vec<u32> = (0..n)
                .map(|i| if i % 11 == 0 { 65537 } else { 1 + i as u32 % 7 })
                .collect();
            let lengths: Vec<_> = freqs
                .iter()
                .enumerate()
                .map(|(i, f)| f + i as u32)
                .collect();
            for (i, &len) in lengths.iter().enumerate() {
                docs.append(i as u64, len);
            }
            let norms: Vec<_> = (0..n).map(|i| i as u8).collect();
            for norm_k in [None, Some((norms.as_slice(), &cache))] {
                let list = generate_impact_posting_list_with_freqs_and_block_size(
                    (0..n as u32).collect(),
                    freqs.clone(),
                    lengths.clone(),
                    size,
                );
                let mut posting =
                    PostingIterator::with_query_weight("term".into(), 0, 0, 0.7, list, n);
                let mut first = 0;
                for end in [7, 15, 24, size - 3, size + 9, n] {
                    let mut acc = WindowAccumulator::new(2, None).unwrap();
                    posting
                        .collect_window_scores(
                            first as u64,
                            end as u64 - 1,
                            1,
                            &docs,
                            &scorer,
                            norm_k,
                            &mut acc,
                        )
                        .unwrap();
                    for i in first..end {
                        let score = match norm_k {
                            Some(_) => {
                                bm25_doc_weight_with_norm(freqs[i], cache[norms[i] as usize])
                            }
                            None => scorer.doc_weight(freqs[i], lengths[i]),
                        };
                        let slot = i - first;
                        assert_eq!(acc.scores[slot].to_bits(), (0.7 * score).to_bits());
                        assert_eq!(acc.iter_touched(slot).collect::<Vec<_>>(), [(1, freqs[i])]);
                    }
                    assert_eq!(acc.touched[end - first], 0);
                    assert_eq!(posting.current_doc_id(), (end < n).then_some(end as u64));
                    first = end;
                }
            }
        }
    }

    #[test]
    fn test_window_accumulator_roundtrip_and_multi_window_reuse() {
        for num_clauses in [1usize, 2, 4, 16, 64, 65, 130] {
            let mut acc = WindowAccumulator::new(num_clauses, None).unwrap();

            // Window 1: populate several slots including boundary clauses.
            let slot_a = 0usize;
            let slot_b = 63usize;
            let slot_c = MAXSCORE_INNER_WINDOW - 1;
            let mut expected_a = std::collections::BTreeMap::new();
            acc.add(0, slot_a, 1.5, 1).unwrap();
            expected_a.insert(0usize, 1u32);
            if num_clauses > 1 {
                let last = num_clauses - 1;
                acc.add(last, slot_a, 2.25, 7).unwrap();
                expected_a.insert(last, 7);
            }
            if num_clauses > 64 {
                acc.add(63, slot_a, 0.5, 3).unwrap();
                expected_a.insert(63, 3);
                acc.add(64, slot_a, 0.75, 9).unwrap();
                expected_a.insert(64, 9);
            }
            acc.add(0, slot_b, 4.0, 12).unwrap();
            acc.add(num_clauses - 1, slot_c, 3.0, 5).unwrap();

            assert_eq!(
                acc.iter_touched(slot_a).collect::<Vec<_>>(),
                expected_a.into_iter().collect::<Vec<_>>()
            );
            assert_eq!(acc.iter_touched(slot_b).collect::<Vec<_>>(), vec![(0, 12)]);
            assert_eq!(
                acc.iter_touched(slot_c).collect::<Vec<_>>(),
                vec![(num_clauses - 1, 5)]
            );

            // Clear all touched slots without touching `freqs`.
            acc.clear_slot(slot_a);
            acc.clear_slot(slot_b);
            acc.clear_slot(slot_c);
            assert_eq!(acc.scores[slot_a], 0.0);
            assert_eq!(acc.scores[slot_b], 0.0);
            assert_eq!(acc.scores[slot_c], 0.0);
            assert!(acc.iter_touched(slot_a).next().is_none());
            assert!(acc.iter_touched(slot_b).next().is_none());
            assert!(acc.iter_touched(slot_c).next().is_none());

            // Window 2: reuse the same slots with a different clause subset.
            // Stale `freqs` from Window 1 must never leak.
            let reuse_clause = if num_clauses > 2 { 1 } else { 0 };
            acc.add(reuse_clause, slot_a, 0.25, 42).unwrap();
            assert_eq!(acc.scores[slot_a], 0.25);
            assert_eq!(
                acc.iter_touched(slot_a).collect::<Vec<_>>(),
                vec![(reuse_clause, 42)]
            );
            acc.clear_slot(slot_a);
            assert!(acc.iter_touched(slot_a).next().is_none());
        }
    }

    #[test]
    fn test_window_accumulator_overflow_freqs_and_isolation() {
        let num_clauses = 70;
        let mut acc = WindowAccumulator::new(num_clauses, None).unwrap();
        let slot1 = 10;
        let slot2 = 11;

        let big1 = u32::from(u16::MAX);
        let big2 = u32::from(u16::MAX) + 1234;
        let big3 = 500_000;

        acc.add(0, slot1, 1.0, big1).unwrap();
        acc.add(69, slot1, 2.0, big2).unwrap();
        acc.add(64, slot2, 3.0, big3).unwrap();
        // Second overflow write for the same (clause, slot) returns the latest.
        acc.add(69, slot1, 0.5, big2 + 5).unwrap();

        assert_eq!(
            acc.iter_touched(slot1).collect::<Vec<_>>(),
            vec![(0, big1), (69, big2 + 5)]
        );
        assert_eq!(
            acc.iter_touched(slot2).collect::<Vec<_>>(),
            vec![(64, big3)]
        );

        // Clearing slot1 must drop slot1 overflows without touching slot2.
        acc.clear_slot(slot1);
        assert!(acc.iter_touched(slot1).next().is_none());
        assert_eq!(
            acc.iter_touched(slot2).collect::<Vec<_>>(),
            vec![(64, big3)]
        );

        // Reusing slot1 with a normal freq must not see old overflow entries.
        acc.add(0, slot1, 1.0, 2).unwrap();
        assert_eq!(acc.iter_touched(slot1).collect::<Vec<_>>(), vec![(0, 2)]);

        acc.clear_slot(slot2);
        assert!(acc.overflow_freqs.is_empty());
    }

    #[test]
    fn test_window_accumulator_zero_freq_is_skipped() {
        let mut acc = WindowAccumulator::new(66, None).unwrap();
        acc.add(1, 5, 1.0, 0).unwrap();
        acc.add(65, 5, 2.0, 4).unwrap();
        assert_eq!(acc.iter_touched(5).collect::<Vec<_>>(), vec![(65, 4)]);
        acc.clear_slot(5);
        assert!(acc.iter_touched(5).next().is_none());
    }

    #[test]
    fn test_window_accumulator_memory_accounting() {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use std::sync::Arc;

        for num_clauses in [4usize, 64, 65] {
            let expected = expected_base_bytes(num_clauses);
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(expected * 2));
            let mem = FtsSearchMemory::for_pool(&pool).unwrap();
            {
                let mut acc = WindowAccumulator::new(num_clauses, Some(&mem)).unwrap();
                assert_eq!(pool.reserved(), expected);
                // Force overflow_freqs to spill past inline capacity (4).
                for c in 0..6.min(num_clauses) {
                    acc.add(c, 0, 1.0, u32::from(u16::MAX) + c as u32).unwrap();
                }
                assert!(pool.reserved() >= expected);
                acc.clear_slot(0);
            }
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[test]
    fn competitive_hit_masks_match_scalar_in_posting_order() {
        let hits: Vec<_> = (0..32)
            .map(|i| ((1u64 << 32) + i as u64, 100 + i))
            .collect();
        let check = |scores: &[f32], remaining, floor, factor, mode| {
            let hits = &hits[..scores.len()];
            let expected: Vec<_> = hits
                .iter()
                .copied()
                .zip(scores.iter().copied())
                .filter(|&(_, s)| !cannot_compete(s, remaining, floor, factor, mode))
                .map(|(hit, score)| (hit, score.to_bits()))
                .collect();
            let mut actual = Vec::new();
            for_each_competitive_hit(
                hits,
                scores,
                remaining,
                floor,
                factor,
                mode,
                |hit, score| {
                    actual.push((hit, score.to_bits()));
                },
            );
            assert_eq!(
                actual, expected,
                "{mode:?}, floor={floor}, remaining={remaining}"
            );
        };

        for mode in [
            CompetitiveFloorMode::Exclusive,
            CompetitiveFloorMode::Inclusive,
        ] {
            let rejected = if mode.is_inclusive() {
                0.5f32.next_down()
            } else {
                0.5
            };
            for mask in 0u32..256 {
                // Invert the tie-boundary pattern in the second group.
                let scores: [f32; 16] = std::array::from_fn(|i| {
                    if (mask & (1 << (i % 8)) != 0) ^ (i >= 8) {
                        rejected
                    } else {
                        rejected.next_up()
                    }
                });
                check(&scores, 0.0, 0.5, 1.0, mode);
            }
            for floor in [
                0.0,
                f32::from_bits(1),
                0.75,
                1.0,
                f32::MAX,
                f32::INFINITY,
                f32::NAN,
            ] {
                let scores = [
                    floor.next_down(),
                    floor,
                    floor.next_up(),
                    0.0,
                    0.5f32.next_down(),
                    0.5,
                    0.5f32.next_up(),
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    -0.0,
                    -0.25,
                    -1.0,
                    0.75,
                    1.0,
                    2.0,
                ];
                for n in 0..=scores.len() {
                    for remaining in [0.0, 0.25, 0.5, f64::INFINITY] {
                        for factor in [1.0, score_sum_upper_bound_factor(3)] {
                            check(&scores[..n], remaining, floor, factor, mode);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_bulk_bm25_tf_matches_scalar_bits_and_preserves_order() {
        let norms: Vec<u8> = (0..=255).rev().collect();
        let cache = std::array::from_fn(|code| 0.3 + 0.9 * code as f32 / 71.5);
        let freqs = [1, 2, 7, 63, 64, 16_777_217, 1 << 31, u32::MAX];
        let hits: Vec<_> = (0..256)
            .map(|i| (i as u64, freqs[i % freqs.len()]))
            .collect();
        let mut out = vec![f32::NAN];
        for weight in [0.0, f32::from_bits(1), 0.6371, 10.0] {
            for n in (0..=17).chain([31, 127, 128, 129, 255, 256, 1, 0]) {
                let batch = &hits[..n];
                bulk_bm25_tf(
                    weight,
                    batch,
                    Some((&norms, &cache)),
                    |_| panic!("cached norms must bypass length lookup"),
                    |_, _| panic!("cached norms must bypass the scorer"),
                    &mut out,
                );
                let expected = batch.iter().map(|&(doc, freq)| {
                    let norm = cache[norms[doc as usize] as usize];
                    (weight * bm25_doc_weight_with_norm(freq, norm)).to_bits()
                });
                assert!(out.iter().map(|s| s.to_bits()).eq(expected), "len={n}");
            }
        }

        // A custom scorer may have no BM25 factorization. It must receive
        // the original doc IDs and frequencies exactly once, in order.
        let hits: Vec<_> = hits.iter().map(|&(d, f)| (d + (1 << 32), f)).collect();
        let loads = std::cell::Cell::new(0);
        let calls = std::cell::Cell::new(0);
        let batch = &hits[..19];
        bulk_bm25_tf(
            0.25,
            batch,
            None,
            |doc| {
                let i = loads.get();
                assert_eq!(doc, batch[i].0);
                loads.set(i + 1);
                i as u32
            },
            |freq, len| {
                let i = calls.get();
                assert_eq!((freq, len), (batch[i].1, i as u32));
                calls.set(i + 1);
                -(i as f32)
            },
            &mut out,
        );
        assert_eq!(loads.get(), batch.len());
        assert_eq!(calls.get(), batch.len());
        assert!(
            out.iter()
                .copied()
                .eq((0..batch.len()).map(|i| -0.25 * i as f32))
        );
    }

    #[test]
    fn test_canonical_small_score_sum_bit_exact() {
        let num_query_terms = 64usize;
        let reference = |entries: &[(usize, f32)]| -> f32 {
            let mut by_rank = vec![0.0_f32; num_query_terms];
            for &(rank, score) in entries {
                by_rank[rank] = score;
            }
            by_rank.into_iter().fold(0.0_f32, |sum, c| sum + c)
        };

        let subnormal = f32::from_bits(1);
        let cases: &[&[(usize, f32)]] = &[
            &[(0, -0.0_f32)],
            &[(42, 1.25_f32)],
            &[(15, subnormal)],
            &[(50, 1.0e-7_f32), (3, 1.0_f32)],
            &[(3, 1.0_f32), (50, 1.0e-7_f32)],
            &[(10, -0.5_f32), (2, 1.25_f32), (31, -0.0_f32)],
            &[(1, 1.0_f32), (5, -1.0_f32), (20, -0.0_f32)],
            &[(63, subnormal), (17, -0.0_f32), (1, subnormal)],
            &[(40, f32::INFINITY), (2, 1.0_f32), (19, -5.0_f32)],
            &[(40, f32::NEG_INFINITY), (2, 1.0_f32)],
        ];
        for &case in cases {
            let mut buf = case.to_vec();
            let actual = canonical_small_score_sum(&mut buf);
            let expected = reference(case);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "mismatch for case {case:?}: actual={actual} expected={expected}"
            );
        }

        // NaN propagates as NaN.
        let mut nan_case = vec![(20, 1.0_f32), (3, f32::NAN), (11, 2.0_f32)];
        assert!(canonical_small_score_sum(&mut nan_case).is_nan());

        // Genuinely non-associative triples across all 6 permutations:
        // ((1e7 + 0.4) + 0.4) = 0x4b18_9680 != ((0.4 + 0.4) + 1e7) = 0x4b18_9681.
        let perms = [
            [0usize, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let low_rank_large = [(1, 1.0e7_f32), (17, 0.4_f32), (63, 0.4_f32)];
        let high_rank_large = [(1, 0.4_f32), (17, 0.4_f32), (63, 1.0e7_f32)];
        let expected_low = reference(&low_rank_large);
        let expected_high = reference(&high_rank_large);
        assert_ne!(expected_low.to_bits(), expected_high.to_bits());

        let mut saw_unsorted_mismatch = false;
        for base in [
            low_rank_large,
            high_rank_large,
            [
                (1, 0.002_972_301_6_f32),
                (17, 0.001_982_450_7_f32),
                (63, 0.001_882_293_f32),
            ],
            [
                (1, 0.001_882_293_f32),
                (17, 0.002_972_301_6_f32),
                (63, 0.001_982_450_7_f32),
            ],
        ] {
            let expected = reference(&base);
            for p in perms {
                let mut permuted = [base[p[0]], base[p[1]], base[p[2]]];
                let unsorted = permuted.iter().fold(0.0_f32, |sum, &(_, s)| sum + s);
                if unsorted.to_bits() != expected.to_bits() {
                    saw_unsorted_mismatch = true;
                }
                let actual = canonical_small_score_sum(&mut permuted);
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
        assert!(
            saw_unsorted_mismatch,
            "expected at least one out-of-order permutation to differ from canonical fold"
        );
    }

    #[test]
    fn test_maxscore_soa_scratch_retained_bytes_tracks_spill() {
        let base = MaxScoreSoaScratch::with_query_terms(0).retained_bytes();
        // Up to 16 query terms fit inline without heap allocation.
        let inline_16 = MaxScoreSoaScratch::with_query_terms(16);
        assert!(!inline_16.scores_by_query_rank.spilled());
        assert_eq!(inline_16.retained_bytes(), base);

        // Beyond 16 terms spills once and is reflected in retained_bytes().
        let spilled_24 = MaxScoreSoaScratch::with_query_terms(24);
        assert!(spilled_24.scores_by_query_rank.spilled());
        assert_eq!(
            spilled_24.retained_bytes(),
            base + spilled_24.scores_by_query_rank.capacity() * size_of::<f32>()
        );
    }
}
