// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Wide windows for the bulk conjunction: one window per lead block.
//!
//! The narrow bulk window ends at the nearest block end across all clauses.
//! When the followers are much denser than the lead, their block boundaries
//! cut every lead block into many windows, and each one pays the window setup
//! again. A wide window spans the whole lead block instead, like Lucene's
//! `BlockMaxConjunctionBulkScorer`: the lead's documents are the candidates,
//! the followers filter them one clause at a time, and a follower block is
//! decoded only when a candidate that can still compete falls into it.

use arrow_array::Array;
use lance_core::Result;
use smallvec::SmallVec;

use crate::scalar::inverted::builder::ScoredDoc;
use crate::scalar::inverted::encoding::MAX_POSTING_BLOCK_SIZE;
use crate::scalar::inverted::index::dequantize_doc_length;
use crate::scalar::inverted::query::FtsSearchParams;
use crate::scalar::inverted::scorer::{Scorer, bm25_doc_weight_with_norm};
use crate::scalar::inverted::{DocInfo, QueryPosting, RawDocInfo};

use super::bounds::{next_up_f64, score_sum_cannot_compete, score_sum_upper_bound_factor};
use super::collector::TopKCollector;
use super::doc_source::WandDocuments;
use super::posting::{FREQ_LUT_BUCKETS, PackedDeltaSeek, PostingIterator, find_next_geq};
use super::posting_reuse::PostingReuse;
use super::{NormKCache, Wand};

/// Widest span of one wide window, the `MAX_WINDOW_SIZE` of Lucene's
/// `BlockMaxConjunctionBulkScorer`, so a very sparse lead block is split.
pub(super) const WIDE_MAX_SPAN: u64 = 1 << 16;

/// Minimum densest-follower to lead posting ratio for `Auto` to open wide
/// windows. Because every compressed posting list uses the same block size, the
/// densest physical follower crosses roughly `max_follower_cost / lead_cost`
/// blocks per lead block regardless of block size. Once that ratio reaches 4,
/// wide windows amortize their setup over skipped narrow windows while keeping
/// balanced queries (where narrow synchronized leapfrog wins) on the narrow
/// path.
const WIDE_AUTO_MIN_RATIO: u64 = 4;

/// Whether the densest physical follower is dense enough relative to the lead
/// for wide windows to pay off.
pub(super) fn wide_gate(lead_cost: u64, max_follower_cost: u64) -> bool {
    lead_cost > 0 && max_follower_cost / WIDE_AUTO_MIN_RATIO >= lead_cost
}

/// Auto also requires the densest physical follower to cover at least two
/// follower blocks per estimated [`WIDE_MAX_SPAN`] window so very sparse
/// `<1ms` queries do not pay `WideState` setup to span ~1 follower block.
///
/// This estimate assumes postings are spread uniformly over `num_docs` and does
/// not read visibility or filter counts.
pub(super) fn wide_span_gate(
    lead_cost: u64,
    max_follower_cost: u64,
    block_size: u64,
    num_docs: u64,
) -> bool {
    let spans = lead_cost.min(num_docs.div_ceil(WIDE_MAX_SPAN));
    max_follower_cost >= 2u64.saturating_mul(spans).saturating_mul(block_size)
}

/// Auto opens wide windows only when both [`wide_gate`] and [`wide_span_gate`]
/// pass. Always and Off stay outside this check.
pub(super) fn wide_auto_gate(
    lead_cost: u64,
    max_follower_cost: u64,
    block_size: u64,
    num_docs: u64,
) -> bool {
    wide_gate(lead_cost, max_follower_cost)
        && wide_span_gate(lead_cost, max_follower_cost, block_size, num_docs)
}

/// Lead cost, densest physical follower cost, and block size fed to
/// [`wide_auto_gate`].
///
/// Shared posting sources contribute one physical representative. Scoring
/// still walks every logical clause. Without reuse the inputs are the
/// logical clause costs.
pub(super) fn wide_gate_inputs(
    lead: &[Box<super::posting::PostingIterator>],
    reuse: Option<&PostingReuse>,
) -> (u64, u64, u64) {
    let block_size = lead
        .iter()
        .map(|posting| match &posting.list {
            QueryPosting::Compressed(list) => list.block_size,
            QueryPosting::Singleton(singleton) => singleton.block_size,
            QueryPosting::Plain(_) => MAX_POSTING_BLOCK_SIZE,
        })
        .max()
        .unwrap_or(MAX_POSTING_BLOCK_SIZE) as u64;
    let max_follower_cost = if let Some(reuse) = reuse {
        (1..reuse.physical_count())
            .map(|index| lead[reuse.physical_rep(index)].cost() as u64)
            .max()
            .unwrap_or(0)
    } else {
        lead[1..]
            .iter()
            .map(|posting| posting.cost() as u64)
            .max()
            .unwrap_or(0)
    };
    (lead[0].cost() as u64, max_follower_cost, block_size)
}

const NO_POSITION_HINT: u64 = u64::MAX;

/// A posting's position delta start (high half) and its block's delta total
/// (low half), or `NO_POSITION_HINT` when either does not fit 32 bits.
fn position_hint(start: u64, total: u64) -> u64 {
    match (u32::try_from(start), u32::try_from(total)) {
        (Ok(start), Ok(total)) => (u64::from(start) << 32) | u64::from(total),
        _ => NO_POSITION_HINT,
    }
}

/// Absolute posting index `(block << shift) | offset`, the same encoding as
/// `PostingIterator.index`. A posting list length is `u32`, so a real hit
/// always fits in `u32`. 128-document blocks use that list's shift 7 and mask
/// 127; 256-document blocks use shift 8 and mask 255.
fn pack_follower_index(
    block: usize,
    shift: u32,
    mask: usize,
    offset: usize,
    num_blocks: usize,
) -> u32 {
    debug_assert!(block < num_blocks);
    debug_assert!(offset <= mask);
    let packed = (block << shift) | offset;
    debug_assert_eq!(packed >> shift, block);
    debug_assert_eq!(packed & mask, offset);
    u32::try_from(packed).expect("posting index fits in u32")
}

fn unpack_follower_index(packed: u32, shift: u32, mask: usize) -> (usize, usize) {
    let packed = packed as usize;
    (packed >> shift, packed & mask)
}

/// Per-query scratch of the wide window, allocated by its first window.
pub(super) struct WideState {
    docs: Vec<u32>,
    // Physical-group columns (`0..num_phys`) of `MAX_POSTING_BLOCK_SIZE` rows,
    // one row per candidate. Duplicate logical clauses share their physical
    // representative's column instead of copying or compacting redundant data.
    freq: Vec<u32>,
    // Phrase queries only: the absolute posting index the position check
    // reads, and for followers the candidate's position delta start (high
    // half) and its block's delta total (low half), or `NO_POSITION_HINT`. By
    // the time positions are checked a follower's cursor has moved past most
    // candidate blocks, so the hint lets the check seek without decoding those
    // blocks again.
    pidx: Vec<u32>,
    phint: Vec<u64>,
    // Per-clause PackedDelta seeks for the candidate currently under the
    // phrase check. Filled from `phint` and used only for that call.
    seeks: Vec<Option<PackedDeltaSeek>>,
    // Per physical follower: the (block, position) where its next probe starts.
    fcur: SmallVec<[(usize, usize); 8]>,
    // Number of logical clauses sharing each physical group (`0..num_phys`).
    mult: SmallVec<[u32; 8]>,
    // Per-window conservative suffix upper bounds (`0..=num_phys`), reused
    // across windows so 8+ physical clauses do not heap-allocate per window.
    suffix: SmallVec<[f64; 8]>,
    // Per physical group `0..(num_phys - 1)` `frequency_bound_lut` scaled by
    // group multiplicity, built once a floor exists. The last physical group
    // (`num_phys - 1`) is never queried as a prefix column `q < p`.
    lut: Vec<f64>,
    // Whether physical group 0's `lut` is non-decreasing across buckets,
    // enabling a single integer `min_freq` cutoff on the first follower.
    lead_lut_monotone: bool,
    lens: Vec<u32>,
    norms: Vec<u8>,
}

impl WideState {
    pub(super) fn new(
        num_lists: usize,
        num_phys: usize,
        phrase: bool,
        reuse: Option<&PostingReuse>,
    ) -> Self {
        let cap = MAX_POSTING_BLOCK_SIZE;
        let phrase_rows = if phrase { cap * num_phys } else { 0 };
        let mut mult = SmallVec::<[u32; 8]>::new();
        mult.resize(num_phys, 0);
        if let Some(reuse) = reuse {
            for c in 0..num_lists {
                mult[reuse.physical_of(c)] += 1;
            }
        } else {
            mult.fill(1);
        }
        Self {
            docs: vec![0; cap],
            freq: vec![0; cap * num_phys],
            pidx: vec![0; phrase_rows],
            // Allocated lazily on the first unpruned (`hints == true`) phrase
            // window with `(num_phys - 1) * cap` entries (physical followers
            // `1..num_phys` only; column 0 never stores a hint).
            phint: Vec::new(),
            seeks: Vec::new(),
            fcur: std::iter::repeat_n((usize::MAX, 0), num_phys).collect(),
            mult,
            suffix: SmallVec::new(),
            lut: Vec::new(),
            lead_lut_monotone: false,
            lens: Vec::with_capacity(cap),
            norms: Vec::with_capacity(cap),
        }
    }
}

impl<'a, S: Scorer, D: WandDocuments> Wand<'a, S, D> {
    /// Intersect the wide window `[target, wide_end]` of lead block
    /// `lead_block`, then score and collect its matches with the narrow path's
    /// semantics. Returns the next target and whether the conjunction ended.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_wide_window(
        &mut self,
        st: &mut WideState,
        target: u64,
        wide_end: u64,
        lead_block: usize,
        score_order: &[usize],
        norm_k: &mut Option<NormKCache<'a>>,
        norm_k_initialized: &mut bool,
        candidates: &mut TopKCollector,
        num_comparisons: &mut usize,
        params: &FtsSearchParams,
        reuse: Option<&PostingReuse>,
    ) -> Result<(u64, bool)> {
        let num_lists = self.lead.len();
        let num_phys = reuse.map_or(num_lists, PostingReuse::physical_count);
        debug_assert!(num_phys >= 2);
        let cap = MAX_POSTING_BLOCK_SIZE;
        let factor = score_sum_upper_bound_factor(num_lists);
        let mode = self.floor_mode;
        let target32 = target as u32;
        let wide_end32 = u32::try_from(wide_end).unwrap_or(u32::MAX);
        let phrase = params.phrase_slop.is_some();

        // A narrow window may have moved a follower's block cursor past the wide
        // cursor; then the block cursor is the better start. Both only move
        // forward.
        for p in 1..num_phys {
            let rep = reuse.map_or(p, |reuse| reuse.physical_rep(p));
            let start = self.lead[rep].block_idx;
            if st.fcur[p].0 == usize::MAX || start > st.fcur[p].0 {
                st.fcur[p] = (start, 0);
            }
        }

        // (a) The lead's documents in the window are the candidates. Without
        // one, block metadata alone gives the next target. Borrow the decoded
        // lead slice directly during `p == 1` instead of copying all `n` rows
        // into `st.docs`, `st.freq`, and `st.pidx` up front.
        let (lead_lo, mut n, lead_shift) = {
            let posting = &self.lead[0];
            match &posting.list {
                QueryPosting::Compressed(list) => {
                    // SAFETY: bulk AND requires compressed postings; the returned
                    // pointer addresses this iterator's live decoded lead block.
                    let state =
                        unsafe { &*posting.ensure_compressed_doc_ids_ptr(list, lead_block) };
                    let docs = state.doc_ids.as_slice();
                    let lo = if docs.first().is_none_or(|&doc| doc >= target32) {
                        0
                    } else {
                        docs.partition_point(|&doc| doc < target32)
                    };
                    let hi = if lo == docs.len() || docs[docs.len() - 1] <= wide_end32 {
                        docs.len()
                    } else {
                        lo + docs[lo..].partition_point(|&doc| doc <= wide_end32)
                    };
                    if lo == hi {
                        if hi < docs.len() {
                            return Ok((u64::from(docs[hi]), false));
                        }
                        if lead_block + 1 < list.blocks.len() {
                            return Ok((u64::from(list.block_least_doc_id(lead_block + 1)), false));
                        }
                        return Ok((0, true));
                    }
                    debug_assert!(hi - lo <= cap);
                    (lo, hi - lo, list.block_shift())
                }
                QueryPosting::Singleton(singleton) => {
                    let doc = singleton.doc_id;
                    if doc < target32 {
                        return Ok((0, true));
                    }
                    if doc > wide_end32 {
                        return Ok((u64::from(doc), false));
                    }
                    (0, 1, singleton.block_shift())
                }
                QueryPosting::Plain(_) => unreachable!("bulk AND requires compressed postings"),
            }
        };

        // (b) Pruning uses the floor the narrow path uses and, like it, waits
        // for a positive floor. A window whose lead block bound (including any
        // lead duplicates) plus the followers' list-wide bounds cannot beat it
        // retires before any frequency is decoded.
        let floor = self.threshold;
        let mut prunable = floor > 0.0;
        let mut prefix_bound = 0.0_f64;
        if prunable {
            st.suffix.resize(num_phys + 1, 0.0);
            st.suffix[num_phys] = 0.0;
            for p in (0..num_phys).rev() {
                let rep = reuse.map_or(p, |reuse| reuse.physical_rep(p));
                let posting = &self.lead[rep];
                let bound = if p == 0 {
                    posting.block_bound_at(lead_block, &self.scorer)
                } else {
                    posting.global_upper_bound(&self.scorer)
                };
                if !(bound.is_finite() && bound > 0.0) {
                    prunable = false;
                    break;
                }
                // `st.mult[p] <= SHARED_AND_MAX_LOGICAL_CLAUSES (16)`, so
                // scaling an `f32` bound in `f64` is exact (24 + 5 <= 53
                // mantissa bits).
                let scaled = f64::from(bound) * f64::from(st.mult[p]);
                if p == 0 {
                    prefix_bound = scaled;
                }
                st.suffix[p] = next_up_f64(scaled + st.suffix[p + 1]);
            }
        }
        if prunable {
            if score_sum_cannot_compete(0.0, st.suffix[0], floor, factor, mode) {
                return Ok((wide_end + 1, wide_end >= u32::MAX as u64));
            }
            if st.lut.is_empty() {
                let lut_cols = num_phys - 1;
                st.lut.reserve(lut_cols * FREQ_LUT_BUCKETS);
                for p in 0..lut_cols {
                    let rep = reuse.map_or(p, |reuse| reuse.physical_rep(p));
                    let scale = f64::from(st.mult[p]);
                    st.lut.extend(
                        self.lead[rep]
                            .frequency_bound_lut(&self.scorer)
                            .into_iter()
                            .map(|bound| f64::from(bound) * scale),
                    );
                }
                st.lead_lut_monotone =
                    (0..FREQ_LUT_BUCKETS - 1).all(|f| st.lut[f] <= st.lut[f + 1]);
            }
        }

        // (b') Derive the borrowed lead doc-id pointer after step (b) so it
        // never spans `self.lead[0].block_bound_at`'s mutable cache borrow.
        // Lead frequencies stay undecoded until either a `weakest + rem` prune
        // actually needs them or surviving candidates reach scoring. While
        // `lead_freqs_resolved` is false, column 0 of `st.freq` stores raw lead
        // block offsets (`lead_lo + x`); once true, it stores decoded
        // frequencies.
        let lead_singleton_doc: [u32; 1];
        let lead_singleton_freq: [u32; 1];
        let (mut lead_docs_ptr, mut lead_freqs_ptr, mut lead_freqs_resolved) = {
            let posting = &self.lead[0];
            match &posting.list {
                QueryPosting::Compressed(list) => {
                    // SAFETY: `lead_block` was decoded in step (a) and stays live on
                    // `self.lead[0]` for the entire window; if frequencies are lazily
                    // decoded later, `lead_docs_ptr` is refreshed from the returned
                    // state pointer while no `&[u32]` borrow of `self.lead[0]` is live.
                    let state =
                        unsafe { &*posting.ensure_compressed_doc_ids_ptr(list, lead_block) };
                    debug_assert!(lead_lo + n <= state.doc_ids.len());
                    // SAFETY: `lead_lo < lead_lo + n <= state.doc_ids.len()`.
                    (unsafe { state.doc_ids.as_ptr().add(lead_lo) }, None, false)
                }
                QueryPosting::Singleton(singleton) => {
                    lead_singleton_doc = [singleton.doc_id];
                    lead_singleton_freq = [singleton.frequency];
                    (
                        lead_singleton_doc.as_ptr(),
                        Some(lead_singleton_freq.as_ptr()),
                        true,
                    )
                }
                QueryPosting::Plain(_) => unreachable!("bulk AND requires compressed postings"),
            }
        };

        // Position hints spare a phrase check a second decode of a follower
        // block that the follower's cursor has already left. Without a floor
        // every candidate that clears the followers gets that check; with one,
        // most fail on score first and the second decode stays rare.
        let hints = phrase && !prunable;
        if hints && st.phint.is_empty() {
            st.phint.resize(cap * (num_phys - 1), NO_POSITION_HINT);
        }
        // Pure AND without a usable competitive floor intersects document ids
        // only. Earlier physical follower `freq` columns hold packed posting
        // indices until every follower has filtered. The last physical follower
        // has no later probe that can reject a hit, so it takes frequencies on
        // first hit. Phrase queries keep frequency, `pidx` and `phint` writes
        // on the hit path.
        let late_ids = !phrase && !prunable;
        let last_late_follower = late_ids.then_some(num_phys - 1);

        // (c) Filter the candidates by one physical follower at a time. A
        // follower block is decoded only when a candidate that can still
        // compete falls into it, and survivors are compacted in place across
        // physical columns `0..p` only.
        let mut max_next: u64 = 0;
        let mut query_done = false;
        let mut pruned = [false; MAX_POSTING_BLOCK_SIZE];
        // Frequency one is the weakest a posting can be: maintained
        // incrementally in ascending `0..p` order so the `f64` sum matches
        // `(0..p).map(...).sum()` bit for bit.
        let mut weakest = 0.0_f64;
        for p in 1..num_phys {
            let borrowed_lead = p == 1;
            let rep = reuse.map_or(p, |reuse| reuse.physical_rep(p));
            let posting = &self.lead[rep];
            let follower_singleton_doc: [u32; 1];
            let follower_singleton_freq: [u32; 1];
            let (compressed_follower, num_blocks, shift, block_mask) = match &posting.list {
                QueryPosting::Compressed(list) => {
                    follower_singleton_doc = [0];
                    follower_singleton_freq = [0];
                    (
                        Some(list),
                        list.blocks.len(),
                        list.block_shift(),
                        list.block_mask(),
                    )
                }
                QueryPosting::Singleton(singleton) => {
                    follower_singleton_doc = [singleton.doc_id];
                    follower_singleton_freq = [singleton.frequency];
                    (None, 1, singleton.block_shift(), singleton.block_size - 1)
                }
                QueryPosting::Plain(_) => unreachable!("bulk AND requires compressed postings"),
            };
            let mult_p = st.mult[p];
            let mult_p_f64 = f64::from(mult_p);
            let suffix_next = if prunable { st.suffix[p + 1] } else { 0.0 };
            // Earlier late-id followers pack posting indices. The last physical
            // follower writes frequencies, matching the prune and phrase paths.
            let pack_ids = late_ids && last_late_follower != Some(p);
            if prunable {
                weakest += st.lut[(p - 1) * FREQ_LUT_BUCKETS + 1];
            }
            let mut cached_min_freq: Option<(u64, u32)> = None;
            let mut max_hit_block_bound = 0.0_f32;
            let (mut fb, mut fpos) = st.fcur[p];
            let mut i = 0usize;
            let mut out = 0usize;
            let mut max_next_j: u64 = 0;
            let mut last_decoded: Option<usize> = None;
            while i < n {
                let (i_end, segment_last) = {
                    let cand_docs: &[u32] = if borrowed_lead {
                        // SAFETY: when `borrowed_lead`, `lead_docs_ptr` addresses
                        // `n` live decoded lead doc ids and no mutable access to
                        // `self.lead[0]` happens inside this scope.
                        unsafe { std::slice::from_raw_parts(lead_docs_ptr, n) }
                    } else {
                        &st.docs[..n]
                    };
                    let doc = cand_docs[i];
                    let mut next_block_least = match compressed_follower {
                        Some(list) if fb + 1 < num_blocks => Some(list.block_least_doc_id(fb + 1)),
                        _ => None,
                    };
                    if let (Some(list), Some(next_least)) = (compressed_follower, next_block_least)
                        && doc >= next_least
                    {
                        fb = posting.block_idx_for_doc(list, fb, doc);
                        fpos = 0;
                        next_block_least = if fb + 1 < num_blocks {
                            Some(list.block_least_doc_id(fb + 1))
                        } else {
                            None
                        };
                    }
                    let i_end = match next_block_least {
                        None => n,
                        Some(next_least) => {
                            if i + 1 == n || cand_docs[i + 1] >= next_least {
                                i + 1
                            } else if cand_docs[n - 1] < next_least {
                                n
                            } else {
                                i + 2
                                    + cand_docs[i + 2..n - 1]
                                        .partition_point(|&doc| doc < next_least)
                            }
                        }
                    };
                    // The cursor must skip the whole block, not just its last
                    // survivor, so remember this before any compaction.
                    (i_end, cand_docs[i_end - 1])
                };
                let seg_len = i_end - i;
                let fb_bound = if prunable {
                    posting.block_bound_at(fb, &self.scorer)
                } else {
                    0.0
                };
                let mut has_pruned = false;
                if prunable {
                    let rem = next_up_f64(f64::from(fb_bound) * mult_p_f64 + suffix_next);
                    if (seg_len >= 4 || mult_p > 1)
                        && score_sum_cannot_compete(
                            0.0,
                            next_up_f64(prefix_bound + rem),
                            floor,
                            factor,
                            mode,
                        )
                    {
                        #[cfg(test)]
                        {
                            self.and_window_stats.wide_blocks_skipped += 1;
                        }
                        i = i_end;
                        continue;
                    }
                    if score_sum_cannot_compete(
                        0.0,
                        next_up_f64(weakest + rem),
                        floor,
                        factor,
                        mode,
                    ) {
                        let mut keep = seg_len;
                        if borrowed_lead {
                            if lead_freqs_ptr.is_none() {
                                let (new_docs_ptr, new_freqs_ptr) = decode_lead_freqs_borrowed(
                                    &self.lead[0],
                                    lead_block,
                                    lead_lo,
                                    &mut st.freq[..out],
                                );
                                #[cfg(test)]
                                {
                                    self.and_window_stats.wide_lead_freq_decodes += 1;
                                }
                                lead_docs_ptr = new_docs_ptr;
                                lead_freqs_ptr = Some(new_freqs_ptr);
                                lead_freqs_resolved = true;
                            }
                            // SAFETY: `lead_freqs_ptr` was populated above and
                            // points to `n` live decoded lead frequencies.
                            let lead_freqs = unsafe {
                                std::slice::from_raw_parts(
                                    lead_freqs_ptr.expect("lead frequencies decoded above"),
                                    n,
                                )
                            };
                            if st.lead_lut_monotone {
                                let rem_bits = rem.to_bits();
                                let cutoff = cached_min_freq
                                    .filter(|&(bits, _)| bits == rem_bits)
                                    .map(|(_, cached)| cached)
                                    .or_else(|| {
                                        (seg_len >= 8).then(|| {
                                            // Bucket 1 (`weakest`) already failed to
                                            // compete, so the first competing bucket
                                            // lies in `2..=FREQ_LUT_BUCKETS`.
                                            let mut lo = 2usize;
                                            let mut hi = FREQ_LUT_BUCKETS;
                                            while lo < hi {
                                                let mid = lo + (hi - lo) / 2;
                                                if score_sum_cannot_compete(
                                                    0.0,
                                                    next_up_f64(st.lut[mid] + rem),
                                                    floor,
                                                    factor,
                                                    mode,
                                                ) {
                                                    lo = mid + 1;
                                                } else {
                                                    hi = mid;
                                                }
                                            }
                                            let computed = lo as u32;
                                            cached_min_freq = Some((rem_bits, computed));
                                            computed
                                        })
                                    });
                                if let Some(cutoff) = cutoff {
                                    if cutoff >= FREQ_LUT_BUCKETS as u32 {
                                        #[cfg(test)]
                                        {
                                            self.and_window_stats.wide_blocks_skipped += 1;
                                        }
                                        i = i_end;
                                        continue;
                                    }
                                    for (pruned_slot, &freq) in
                                        pruned[i..i_end].iter_mut().zip(&lead_freqs[i..i_end])
                                    {
                                        let drop = freq < cutoff;
                                        *pruned_slot = drop;
                                        keep -= usize::from(drop);
                                    }
                                } else {
                                    // Short uncached segment (`seg_len < 8`, common
                                    // on unquantized 128-doc blocks): direct LUT
                                    // checks avoid a 6-step binary search for a
                                    // handful of candidates.
                                    for (pruned_slot, &freq) in
                                        pruned[i..i_end].iter_mut().zip(&lead_freqs[i..i_end])
                                    {
                                        let bound =
                                            st.lut[(freq as usize).min(FREQ_LUT_BUCKETS - 1)];
                                        let drop = score_sum_cannot_compete(
                                            0.0,
                                            next_up_f64(bound + rem),
                                            floor,
                                            factor,
                                            mode,
                                        );
                                        *pruned_slot = drop;
                                        keep -= usize::from(drop);
                                    }
                                }
                            } else {
                                for (pruned_slot, &freq) in
                                    pruned[i..i_end].iter_mut().zip(&lead_freqs[i..i_end])
                                {
                                    let bound = st.lut[(freq as usize).min(FREQ_LUT_BUCKETS - 1)];
                                    let drop = score_sum_cannot_compete(
                                        0.0,
                                        next_up_f64(bound + rem),
                                        floor,
                                        factor,
                                        mode,
                                    );
                                    *pruned_slot = drop;
                                    keep -= usize::from(drop);
                                }
                            }
                        } else {
                            if !lead_freqs_resolved {
                                let (prefix, rest) = st.freq[..n].split_at_mut(i);
                                resolve_lead_freqs_split(
                                    &self.lead[0],
                                    lead_block,
                                    &mut prefix[..out],
                                    rest,
                                );
                                #[cfg(test)]
                                {
                                    self.and_window_stats.wide_lead_freq_decodes += 1;
                                }
                                lead_freqs_resolved = true;
                            }
                            // The index addresses the candidate columns and the
                            // marks alike. `factor` covers >10^8x of any f64
                            // summation rounding across `<=15` physical groups,
                            // so accumulate in plain `f64` and apply a single
                            // `next_up_f64` at the final bound check.
                            #[allow(clippy::needless_range_loop)]
                            for x in i..i_end {
                                let mut bound = 0.0_f64;
                                for q in 0..p {
                                    let freq =
                                        (st.freq[q * cap + x] as usize).min(FREQ_LUT_BUCKETS - 1);
                                    bound += st.lut[q * FREQ_LUT_BUCKETS + freq];
                                }
                                let drop = score_sum_cannot_compete(
                                    0.0,
                                    next_up_f64(bound + rem),
                                    floor,
                                    factor,
                                    mode,
                                );
                                pruned[x] = drop;
                                keep -= usize::from(drop);
                            }
                        }
                        if keep == 0 {
                            // The bound covers the whole block, so it is
                            // neither decoded nor passed by the cursor.
                            #[cfg(test)]
                            {
                                self.and_window_stats.wide_blocks_skipped += 1;
                            }
                            i = i_end;
                            continue;
                        }
                        has_pruned = keep < seg_len;
                    }
                }
                let (docs_b, len_b) = match compressed_follower {
                    Some(list) => {
                        // SAFETY: bulk AND requires compressed postings; the
                        // returned pointer addresses this iterator's live decoded
                        // follower block.
                        let state = unsafe { &*posting.ensure_compressed_doc_ids_ptr(list, fb) };
                        (state.doc_ids.as_ptr(), state.doc_ids.len())
                    }
                    None => (follower_singleton_doc.as_ptr(), 1),
                };
                last_decoded = Some(fb);
                // Frequencies stay packed until the first hit: a block that no
                // candidate lands in costs one doc id decode only. Packed
                // late-id followers skip that first-hit decode.
                let mut freqs: Option<&[u32]> = None;
                // With hints: the block's position delta total, and the delta
                // sum up to `delta_pos`; hits arrive in posting order.
                let (mut block_deltas, mut delta_pos, mut delta_sum) = (0u64, 0usize, 0u64);
                let seg_out_start = out;
                #[allow(clippy::needless_range_loop)]
                for x in i..i_end {
                    if has_pruned && pruned[x] {
                        continue;
                    }
                    let doc = if borrowed_lead {
                        // SAFETY: `x < i_end <= n` and `lead_docs_ptr` points
                        // to `n` live decoded lead doc ids.
                        unsafe { *lead_docs_ptr.add(x) }
                    } else {
                        st.docs[x]
                    };
                    // SAFETY: docs_b points at `len_b` live decoded document
                    // ids, and fpos stays within that block.
                    fpos = unsafe { find_next_geq(docs_b, fpos, len_b, doc) };
                    // SAFETY: `find_next_geq` returns an index in `[0, len_b]`,
                    // and `docs_b` still points at that live decoded follower
                    // block, so `fpos < len_b` makes `docs_b.add(fpos)` readable.
                    if fpos < len_b && unsafe { *docs_b.add(fpos) } == doc {
                        if !pack_ids && freqs.is_none() {
                            match compressed_follower {
                                Some(list) => {
                                    // SAFETY: the follower block's doc ids are
                                    // already decoded; this adds its frequencies.
                                    // `decompress_frequencies` keeps `doc_ids`,
                                    // so `docs_b` stays valid for the rest of
                                    // this block.
                                    let state =
                                        unsafe { &*posting.ensure_compressed_block_ptr(list, fb) };
                                    if hints {
                                        block_deltas =
                                            state.freqs.iter().map(|&freq| u64::from(freq)).sum();
                                    }
                                    freqs = Some(state.freqs.as_slice());
                                }
                                None => {
                                    if hints {
                                        block_deltas = u64::from(follower_singleton_freq[0]);
                                    }
                                    freqs = Some(&follower_singleton_freq);
                                }
                            }
                        }
                        if borrowed_lead {
                            st.docs[out] = doc;
                            st.freq[out] = match lead_freqs_ptr {
                                // SAFETY: `x < i_end <= n` and `lead_freqs_ptr`
                                // points to `n` live decoded lead frequencies.
                                Some(ptr) => unsafe { *ptr.add(x) },
                                None => (lead_lo + x) as u32,
                            };
                            if phrase {
                                st.pidx[out] =
                                    u32::try_from((lead_block << lead_shift) | (lead_lo + x))
                                        .unwrap_or(u32::MAX);
                            }
                        } else if out != x {
                            st.docs[out] = doc;
                            for q in 0..p {
                                st.freq[q * cap + out] = st.freq[q * cap + x];
                            }
                            if phrase {
                                for q in 0..p {
                                    st.pidx[q * cap + out] = st.pidx[q * cap + x];
                                }
                            }
                            if hints {
                                for q in 1..p {
                                    st.phint[(q - 1) * cap + out] = st.phint[(q - 1) * cap + x];
                                }
                            }
                        }
                        if pack_ids {
                            st.freq[p * cap + out] =
                                pack_follower_index(fb, shift, block_mask, fpos, num_blocks);
                        } else {
                            let freqs = freqs.expect("frequency path decodes on the first hit");
                            st.freq[p * cap + out] = freqs[fpos];
                            if phrase {
                                st.pidx[p * cap + out] =
                                    u32::try_from((fb << shift) | fpos).unwrap_or(u32::MAX);
                            }
                            if hints {
                                delta_sum += freqs[delta_pos..fpos]
                                    .iter()
                                    .map(|&freq| u64::from(freq))
                                    .sum::<u64>();
                                delta_pos = fpos;
                                st.phint[(p - 1) * cap + out] =
                                    position_hint(delta_sum, block_deltas);
                            }
                        }
                        out += 1;
                    }
                }
                if prunable && out > seg_out_start {
                    if !fb_bound.is_finite() {
                        max_hit_block_bound = f32::INFINITY;
                    } else if fb_bound > max_hit_block_bound {
                        max_hit_block_bound = fb_bound;
                    }
                }
                if i_end < n {
                    // Non-final segment: `cand_docs[i_end] >= block_least_doc_id(fb + 1)`
                    // guarantees the next iteration moves to `fb + 1` or beyond,
                    // and every doc in block `fb` is below `wide_end + 1`.
                    fb += 1;
                    fpos = 0;
                    i = i_end;
                    continue;
                }
                if segment_last == u32::MAX {
                    query_done = true;
                    break;
                }
                // SAFETY: docs_b still addresses the live decoded block.
                fpos = unsafe { find_next_geq(docs_b, fpos, len_b, segment_last + 1) };
                if fpos < len_b {
                    // SAFETY: `find_next_geq` returns an index in `[0, len_b]`,
                    // and `docs_b` still points at that live decoded follower
                    // block, so `fpos < len_b` makes `docs_b.add(fpos)` readable.
                    max_next_j = max_next_j.max(u64::from(unsafe { *docs_b.add(fpos) }));
                } else if fb + 1 == num_blocks {
                    // Nothing after this follower's last document can match, but
                    // the survivors still have to clear the remaining clauses.
                    query_done = true;
                    break;
                } else {
                    let list = compressed_follower
                        .expect("singletons only have one block and exit in the branch above");
                    max_next_j = max_next_j.max(u64::from(list.block_least_doc_id(fb + 1)));
                    fb += 1;
                    fpos = 0;
                }
                i = i_end;
            }
            st.fcur[p] = (fb, fpos);
            // Only a decoded block moves the clause's block cursor, and only
            // forward: the block holding the next target is at or after it.
            if let Some(block) = last_decoded {
                self.lead[rep].block_idx = self.lead[rep].block_idx.max(block);
                if let Some(reuse) = reuse {
                    for c in (rep + 1)..num_lists {
                        if reuse.physical_of(c) == p {
                            self.lead[c].block_idx = self.lead[c].block_idx.max(block);
                        }
                    }
                }
            }
            max_next = max_next.max(max_next_j);
            n = out;
            if n == 0 {
                break;
            }
            if prunable {
                prefix_bound =
                    next_up_f64(prefix_bound + f64::from(max_hit_block_bound) * mult_p_f64);
            }
        }

        // (d) Score and collect in doc order: gather lengths first, then sum in
        // query order with the narrow path's per-clause expression, so the f32
        // total is bit-identical.
        if n > 0 {
            if !lead_freqs_resolved {
                resolve_lead_freqs_split(&self.lead[0], lead_block, &mut st.freq[..n], &mut []);
                #[cfg(test)]
                {
                    self.and_window_stats.wide_lead_freq_decodes += 1;
                }
            }
            if late_ids {
                self.resolve_late_follower_freqs(st, n, num_phys, reuse, last_late_follower);
            }
            if !*norm_k_initialized {
                *norm_k = self.norm_k_cache();
                *norm_k_initialized = true;
            }
            let norm_k_ref = norm_k
                .as_ref()
                .map(|(norms, cache)| (*norms, cache.as_ref()));
            st.lens.clear();
            st.norms.clear();
            match norm_k_ref {
                Some((norms, _)) => st
                    .norms
                    .extend(st.docs[..n].iter().map(|&doc| norms[doc as usize])),
                None => match self.documents.scoring_norms() {
                    Some(norms) => st.lens.extend(
                        st.docs[..n]
                            .iter()
                            .map(|&doc| dequantize_doc_length(norms[doc as usize])),
                    ),
                    None => st.lens.extend(
                        st.docs[..n]
                            .iter()
                            .map(|&doc| self.documents.scoring_num_tokens(doc)),
                    ),
                },
            }
            for i in 0..n {
                let doc = st.docs[i];
                *num_comparisons += 1;
                let Some(document_key) = self.documents.document_key_for_doc_id(doc) else {
                    continue;
                };
                let (norm_addend, doc_length) = match norm_k_ref {
                    Some((_, cache)) => {
                        let code = st.norms[i];
                        (Some(cache[code as usize]), dequantize_doc_length(code))
                    }
                    None => (None, st.lens[i]),
                };
                // As in the narrow path, score before the position check only
                // when a floor can skip it; otherwise a candidate that fails
                // the check never pays for its score.
                let early_score = (self.threshold > 0.0).then(|| {
                    self.wide_candidate_score(st, i, score_order, norm_addend, doc_length, reuse)
                });
                if let Some(slop) = params.phrase_slop {
                    if early_score
                        .is_some_and(|score| self.exclusive_score_cannot_beat_floor(score))
                    {
                        continue;
                    }
                    // The position check needs every clause parked on this
                    // candidate.
                    if hints {
                        if st.seeks.is_empty() {
                            st.seeks.resize(num_lists, None);
                        } else {
                            st.seeks.fill(None);
                        }
                    }
                    for (c, posting) in self.lead.iter_mut().enumerate() {
                        let col = reuse.map_or(c, |reuse| reuse.physical_of(c));
                        let index = st.pidx[col * cap + i] as usize;
                        let frequency = st.freq[col * cap + i];
                        posting.index = index;
                        posting.current_doc = Some(DocInfo::Raw(RawDocInfo {
                            doc_id: doc,
                            frequency,
                        }));
                        // The lead block stays decoded for the whole window.
                        // Duplicate clauses keep their own compressed state:
                        // a copied seek lets PackedDelta skip a second decode,
                        // otherwise this iterator prepares its own block.
                        if let Some(hint) = (hints && col > 0)
                            .then(|| st.phint[(col - 1) * cap + i])
                            .filter(|&hint| hint != NO_POSITION_HINT)
                        {
                            let start = (hint >> 32) as usize;
                            st.seeks[c] = Some(PackedDeltaSeek {
                                delta_start: start,
                                delta_end: start + frequency as usize,
                                total_deltas: (hint & u64::from(u32::MAX)) as usize,
                            });
                        } else if reuse.is_some_and(|reuse| !reuse.is_representative(c)) {
                            Self::prepare_logical_position_block(posting);
                        }
                    }
                    let seeks = hints.then_some(st.seeks.as_slice());
                    let matched = if slop == 0 {
                        self.check_exact_positions_bulk_with_seeks(seeks)?
                    } else {
                        self.check_positions_with_seeks(slop, seeks)?
                    };
                    if !matched {
                        continue;
                    }
                }
                let score = early_score.unwrap_or_else(|| {
                    self.wide_candidate_score(st, i, score_order, norm_addend, doc_length, reuse)
                });
                if candidates.insert(
                    ScoredDoc::new(document_key, score),
                    doc_length,
                    u64::from(doc),
                    (0..num_lists).map(|c| {
                        let col = reuse.map_or(c, |reuse| reuse.physical_of(c));
                        (self.lead[c].term_index(), st.freq[col * cap + i])
                    }),
                )? && let Some(kth) = candidates.kth_score_if_full()
                {
                    self.update_threshold(kth, params.wand_factor);
                }
            }
        }

        // (e) The next target clears the window end and every follower's next
        // document: no conjunction can start below the latter.
        let next_target = (wide_end + 1).max(max_next);
        debug_assert!(next_target > target);
        Ok((next_target, query_done || wide_end >= u32::MAX as u64))
    }

    /// The score of candidate row `row`, summed in query order with the narrow
    /// path's per-clause expression, so the f32 total is bit-identical.
    #[inline(always)]
    fn wide_candidate_score(
        &self,
        st: &WideState,
        row: usize,
        score_order: &[usize],
        norm_addend: Option<f32>,
        doc_length: u32,
        reuse: Option<&PostingReuse>,
    ) -> f32 {
        let mut score = 0.0_f32;
        for &c in score_order {
            let col = reuse.map_or(c, |reuse| reuse.physical_of(c));
            let freq = st.freq[col * MAX_POSTING_BLOCK_SIZE + row];
            score += match norm_addend {
                Some(addend) => self.lead[c].query_weight * bm25_doc_weight_with_norm(freq, addend),
                None => self.lead[c].score(&self.scorer, freq, doc_length),
            };
        }
        score
    }

    /// Decode this iterator's own compressed block for a phrase position read.
    ///
    /// Posting reuse may have decoded the same source only on the representative.
    /// `position_cursor` reads this iterator's `CompressedState` and must not
    /// observe an unprepared cell.
    fn prepare_logical_position_block(posting: &PostingIterator) {
        let QueryPosting::Compressed(ref list) = posting.list else {
            return;
        };
        let block_idx = posting.index >> list.block_shift();
        // This iterator owns its live state cell. The parked `index` selects
        // the block; reuse does not share this cell with another clause.
        posting.ensure_compressed_block_ptr(list, block_idx);
    }

    /// Replace packed follower posting indices with frequencies for the `n`
    /// surviving rows across physical columns `1..num_phys`. The last physical
    /// follower already wrote frequencies on first hit, so this loop skips that
    /// column. Survivors stay in document order, so each remaining follower
    /// block is decoded once and reused. Intersection cursors already sit on
    /// the last probed block; this restore may revisit an earlier block of the
    /// same iterator and leaves `posting.block_idx` at the intersection cursor.
    fn resolve_late_follower_freqs(
        &mut self,
        st: &mut WideState,
        n: usize,
        num_phys: usize,
        reuse: Option<&PostingReuse>,
        last_late_follower: Option<usize>,
    ) {
        let cap = MAX_POSTING_BLOCK_SIZE;
        debug_assert!(n > 0);
        for p in 1..num_phys {
            if last_late_follower == Some(p) {
                continue;
            }
            let rep = reuse.map_or(p, |reuse| reuse.physical_rep(p));
            let posting = &self.lead[rep];
            let list = match &posting.list {
                QueryPosting::Compressed(list) => list,
                QueryPosting::Singleton(singleton) => {
                    st.freq[p * cap..p * cap + n].fill(singleton.frequency);
                    continue;
                }
                QueryPosting::Plain(_) => unreachable!("bulk AND requires compressed postings"),
            };
            let shift = list.block_shift();
            let mask = list.block_mask();
            let num_blocks = list.blocks.len();
            let mut i = 0usize;
            while i < n {
                let packed = st.freq[p * cap + i];
                let (block, _) = unpack_follower_index(packed, shift, mask);
                debug_assert!(block < num_blocks);
                // SAFETY: intersection has released its decoded-state borrows.
                // Read this block's frequencies before decoding another block
                // of the same iterator.
                let state = unsafe { &*posting.ensure_compressed_block_ptr(list, block) };
                let freqs = state.freqs.as_slice();
                while i < n {
                    let packed = st.freq[p * cap + i];
                    let (row_block, offset) = unpack_follower_index(packed, shift, mask);
                    if row_block != block {
                        break;
                    }
                    debug_assert!(offset <= mask);
                    debug_assert!(offset < freqs.len());
                    st.freq[p * cap + i] = freqs[offset];
                    i += 1;
                }
            }
        }
    }
}

/// Lazily decode `lead_block`'s frequencies on `lead_posting`, resolving any
/// raw block offsets already written in `already_written` (`0..out`) and
/// returning refreshed raw pointers to `doc_ids[lead_lo..]` and
/// `freqs[lead_lo..]`.
///
/// Callers must not hold any live `&[u32]` slice into `lead_posting`'s
/// compressed state across this call.
fn decode_lead_freqs_borrowed(
    lead_posting: &PostingIterator,
    lead_block: usize,
    lead_lo: usize,
    already_written: &mut [u32],
) -> (*const u32, *const u32) {
    let QueryPosting::Compressed(ref list) = lead_posting.list else {
        unreachable!("singleton lead frequencies are resolved upfront");
    };
    // SAFETY: no borrow of `lead_posting`'s compressed state is live across
    // this call; `lead_block` remains the live decoded block for the window.
    let state = unsafe { &*lead_posting.ensure_compressed_block_ptr(list, lead_block) };
    let freqs = state.freqs.as_slice();
    for slot in already_written.iter_mut() {
        *slot = freqs[*slot as usize];
    }
    debug_assert!(lead_lo < state.doc_ids.len() && state.doc_ids.len() == freqs.len());
    // SAFETY: `lead_lo < state.doc_ids.len() == freqs.len()`.
    unsafe {
        (
            state.doc_ids.as_ptr().add(lead_lo),
            freqs.as_ptr().add(lead_lo),
        )
    }
}

/// Replace raw lead block offsets in two disjoint slices (`0..out` and `i..n`,
/// or `0..n` with an empty tail) with decoded frequencies in one block decode.
fn resolve_lead_freqs_split(
    lead_posting: &PostingIterator,
    lead_block: usize,
    prefix: &mut [u32],
    tail: &mut [u32],
) {
    let QueryPosting::Compressed(ref list) = lead_posting.list else {
        unreachable!("singleton lead frequencies are resolved upfront");
    };
    // SAFETY: the lead block stays decoded for the whole wide window.
    let state = unsafe { &*lead_posting.ensure_compressed_block_ptr(list, lead_block) };
    let freqs = state.freqs.as_slice();
    for slot in prefix.iter_mut() {
        *slot = freqs[*slot as usize];
    }
    for slot in tail.iter_mut() {
        *slot = freqs[*slot as usize];
    }
}
