// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Posting-list traversal: block decoding, block-max bounds and position cursors.

#[cfg(test)]
use std::cell::Cell;
use std::cell::{RefCell, UnsafeCell};
use std::collections::VecDeque;
use std::fmt::Debug;
use std::sync::Arc;

use arrow::array::AsArray;
use arrow::datatypes::Int32Type;
use arrow_array::Array;
use datafusion_execution::memory_pool::MemoryReservation;
use lance_core::{Error, Result};
use smallvec::{SmallVec, smallvec};

use crate::scalar::inverted::builder::BLOCK_SIZE;
use crate::scalar::inverted::encoding::{
    MAX_POSTING_BLOCK_SIZE, decode_position_stream_block, decompress_positions,
    decompress_positions_into, decompress_posting_block_doc_ids_direct,
    decompress_posting_block_frequencies_direct, decompress_posting_remainder_doc_ids,
    decompress_posting_remainder_frequencies, read_num_positions, seek_packed_doc_positions,
};
use crate::scalar::inverted::impact::{IMPACT_LEVEL1_BLOCKS, ImpactScoreCache, ImpactSkipData};
use crate::scalar::inverted::index::PositionStreamCodec;
use crate::scalar::inverted::scorer::{
    BM25_DOC_WEIGHT_UPPER_BOUND, Scorer, finite_doc_weight_upper_bound, idf,
};
use crate::scalar::inverted::search_memory::{FtsSearchMemory, reserve_bytes, reserve_vec};
use crate::scalar::inverted::{
    CompressedPositionStorage, CompressedPostingList, DocInfo, PostingList, QueryPosting,
    RawDocInfo,
};

use super::TERMINATED_DOC_ID;
use super::bounds::conservative_score_sum;

mod member_split;

pub(in crate::scalar::inverted) use member_split::MemberSplit;

const LINEAR_BLOCK_SKIP_LIMIT: usize = 8;

/// Buckets of the conjunction frequency prune table. Buckets below the last
/// hold the score bound at that exact frequency; the last covers every larger
/// frequency.
pub(super) const FREQ_LUT_BUCKETS: usize = 64;

/// First index in `[pos, end)` where `docs[index] >= target` (scalar).
#[inline]
pub(super) unsafe fn find_next_geq_scalar(
    docs: *const u32,
    mut pos: usize,
    end: usize,
    target: u32,
) -> usize {
    // SAFETY: the caller provides end readable u32 values, and this loop
    // dereferences docs only while pos < end.
    unsafe {
        while pos < end && *docs.add(pos) < target {
            pos += 1;
        }
    }
    pos
}

/// AVX2 `find_next_geq` (the analogue of Lucene's VectorUtil.findNextGEQ):
/// scalar lookahead skips windows wholly before the target, then an 8-wide
/// compare locates the first matching lane.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn find_next_geq_avx2(
    docs: *const u32,
    mut pos: usize,
    end: usize,
    target: u32,
) -> usize {
    use core::arch::x86_64::*;
    // SAFETY: the caller provides end readable values and pos <= end. Every
    // lookahead and unaligned vector load stays within that slice; AVX2 is enabled.
    unsafe {
        // Bias unsigned values around the sign bit so the signed AVX2 compare
        // preserves the ordering of the full u32 domain.
        let sign_bit = _mm256_set1_epi32(i32::MIN);
        let target_lanes = _mm256_xor_si256(_mm256_set1_epi32(target as i32), sign_bit);
        while pos + 8 < end {
            // Skip nine-document groups that end before the target. Only the
            // group containing the lower bound needs a vector load/compare.
            if *docs.add(pos + 8) < target {
                pos += 9;
                continue;
            }
            let docs_lanes = _mm256_xor_si256(
                _mm256_loadu_si256(docs.add(pos) as *const __m256i),
                sign_bit,
            );
            // Lane mask of docs[i] < target.
            let below = _mm256_cmpgt_epi32(target_lanes, docs_lanes);
            let mask = _mm256_movemask_ps(_mm256_castsi256_ps(below)) as u32;
            // The movemask sets only the low eight bits. If all lanes are
            // below target, trailing_ones returns 8 and the lookahead matches.
            return pos + mask.trailing_ones() as usize;
        }
        find_next_geq_scalar(docs, pos, end, target)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn count_below_4_neon(docs: *const u32, target: std::arch::aarch64::uint32x4_t) -> usize {
    use std::arch::aarch64::*;
    // SAFETY: the caller guarantees four readable `u32` values at `docs` and
    // NEON is enabled by `target_feature`. Each `< target` lane is `u32::MAX`
    // (`-1` mod 2^32), so `-sum` equals the prefix count in `0..=4` for sorted
    // inputs without signedness conversion across the full `u32` domain.
    unsafe { 0u32.wrapping_sub(vaddvq_u32(vcltq_u32(vld1q_u32(docs), target))) as usize }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn count_below_8_neon(docs: *const u32, target: std::arch::aarch64::uint32x4_t) -> usize {
    use std::arch::aarch64::*;
    // SAFETY: the caller guarantees eight readable `u32` values at `docs` and
    // NEON is enabled by `target_feature`. Summing `-1`/`0` masks across eight
    // lanes yields `-(count)` in `-8..=0` mod 2^32.
    unsafe {
        let lo = vld1q_u32(docs);
        let hi = vld1q_u32(docs.add(4));
        let below = vaddq_u32(vcltq_u32(lo, target), vcltq_u32(hi, target));
        0u32.wrapping_sub(vaddvq_u32(below)) as usize
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn count_below_16_neon(docs: *const u32, target: std::arch::aarch64::uint32x4_t) -> usize {
    use std::arch::aarch64::*;
    // SAFETY: the caller guarantees sixteen readable `u32` values at `docs`
    // and NEON is enabled by `target_feature`. Summing `-1`/`0` masks across
    // sixteen lanes yields `-(count)` in `-16..=0` mod 2^32.
    unsafe {
        let v0 = vld1q_u32(docs);
        let v1 = vld1q_u32(docs.add(4));
        let v2 = vld1q_u32(docs.add(8));
        let v3 = vld1q_u32(docs.add(12));
        let b01 = vaddq_u32(vcltq_u32(v0, target), vcltq_u32(v1, target));
        let b23 = vaddq_u32(vcltq_u32(v2, target), vcltq_u32(v3, target));
        0u32.wrapping_sub(vaddvq_u32(vaddq_u32(b01, b23))) as usize
    }
}

/// NEON `find_next_geq` for sequential cursor sweeps (such as bulk-AND merges):
/// checks the first four elements with scalar loads to avoid the NEON-to-GP
/// horizontal reduction latency (`vaddvq_u32`) on tight catch-up steps, then
/// skips 16-document chunks before counting lanes `< target` with unsigned NEON
/// comparisons (no sign-bit bias required).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn find_next_geq_neon(
    docs: *const u32,
    mut pos: usize,
    end: usize,
    target: u32,
) -> usize {
    use std::arch::aarch64::vdupq_n_u32;
    // SAFETY: the caller provides `end` readable values and `pos <= end`, with
    // `docs[pos..end]` sorted ascending. Every load stays strictly below `end`;
    // NEON is enabled by `target_feature`.
    unsafe {
        for _ in 0..4 {
            if pos >= end || *docs.add(pos) >= target {
                return pos;
            }
            pos += 1;
        }
        let target_lanes = vdupq_n_u32(target);
        while pos + 16 <= end {
            if *docs.add(pos + 15) < target {
                pos += 16;
                continue;
            }
            return pos + count_below_16_neon(docs.add(pos), target_lanes);
        }
        if pos + 8 <= end {
            if *docs.add(pos + 7) < target {
                pos += 8;
            } else {
                return pos + count_below_8_neon(docs.add(pos), target_lanes);
            }
        }
        if pos + 4 <= end {
            if *docs.add(pos + 3) < target {
                pos += 4;
            } else {
                return pos + count_below_4_neon(docs.add(pos), target_lanes);
            }
        }
        find_next_geq_scalar(docs, pos, end, target)
    }
}

/// NEON `find_next_geq` for whole-block seeks (up to 256 sorted DocIDs):
/// skips 32-document chunks before halving to a 16-wide unsigned NEON count.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn find_next_geq_in_block_neon(
    docs: *const u32,
    mut pos: usize,
    end: usize,
    target: u32,
) -> usize {
    use std::arch::aarch64::vdupq_n_u32;
    // SAFETY: the caller provides `end` readable values and `pos <= end`, with
    // `docs[pos..end]` sorted ascending. Every load stays strictly below `end`;
    // NEON is enabled by `target_feature`.
    unsafe {
        let target_lanes = vdupq_n_u32(target);
        while pos + 32 <= end {
            if *docs.add(pos + 31) < target {
                pos += 32;
                continue;
            }
            if *docs.add(pos + 15) < target {
                return pos + 16 + count_below_16_neon(docs.add(pos + 16), target_lanes);
            }
            return pos + count_below_16_neon(docs.add(pos), target_lanes);
        }
        if pos + 16 <= end {
            if *docs.add(pos + 15) < target {
                pos += 16;
            } else {
                return pos + count_below_16_neon(docs.add(pos), target_lanes);
            }
        }
        if pos + 8 <= end {
            if *docs.add(pos + 7) < target {
                pos += 8;
            } else {
                return pos + count_below_8_neon(docs.add(pos), target_lanes);
            }
        }
        if pos + 4 <= end {
            if *docs.add(pos + 3) < target {
                pos += 4;
            } else {
                return pos + count_below_4_neon(docs.add(pos), target_lanes);
            }
        }
        find_next_geq_scalar(docs, pos, end, target)
    }
}

/// First index in `[pos, docs.len())` where `docs[index] >= target`, or
/// `docs.len()` if there is none; `docs[pos..]` must be sorted.
type FindNextGeqFn = unsafe fn(&[u32], usize, u32) -> usize;

lance_core::dispatch! {
    pub(super) static FIND_NEXT_GEQ: Dispatch<FindNextGeqFn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[FIND_NEXT_GEQ_LINEAR_AVX2, FIND_NEXT_GEQ_LINEAR]
        }
        #[cfg(target_arch = "aarch64")]
        {
            &[FIND_NEXT_GEQ_LINEAR_NEON, FIND_NEXT_GEQ_LINEAR]
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            &[FIND_NEXT_GEQ_LINEAR]
        }
    };
}

lance_core::dispatch! {
    /// For a whole posting block. Without AVX2 or NEON, a binary search beats
    /// the linear catch-up.
    pub(super) static FIND_NEXT_GEQ_IN_BLOCK: Dispatch<FindNextGeqFn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[FIND_NEXT_GEQ_LINEAR_AVX2, FIND_NEXT_GEQ_BINARY]
        }
        #[cfg(target_arch = "aarch64")]
        {
            &[FIND_NEXT_GEQ_BLOCK_NEON, FIND_NEXT_GEQ_BINARY]
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            &[FIND_NEXT_GEQ_BINARY]
        }
    };
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(FIND_NEXT_GEQ_LINEAR: FindNextGeqFn)]
    fn find_next_geq_linear(docs: &[u32], pos: usize, target: u32) -> usize {
        assert!(
            pos <= docs.len(),
            "posting position {pos} exceeds document count {}",
            docs.len()
        );
        // SAFETY: the scalar search reads only `docs[pos..docs.len()]`.
        unsafe { find_next_geq_scalar(docs.as_ptr(), pos, docs.len(), target) }
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(FIND_NEXT_GEQ_BINARY: FindNextGeqFn)]
    fn find_next_geq_binary(docs: &[u32], pos: usize, target: u32) -> usize {
        assert!(
            pos <= docs.len(),
            "posting position {pos} exceeds document count {}",
            docs.len()
        );
        pos + docs[pos..].partition_point(|&doc_id| doc_id < target)
    }
}

#[cfg(target_arch = "x86_64")]
lance_core::target_kernel! {
    #[target_features("avx2")]
    #[candidate(FIND_NEXT_GEQ_LINEAR_AVX2: FindNextGeqFn)]
    fn find_next_geq_linear_avx2(docs: &[u32], pos: usize, target: u32) -> usize {
        assert!(
            pos <= docs.len(),
            "posting position {pos} exceeds document count {}",
            docs.len()
        );
        // SAFETY: the AVX2 search reads only `docs[pos..docs.len()]`.
        unsafe { find_next_geq_avx2(docs.as_ptr(), pos, docs.len(), target) }
    }
}

#[cfg(target_arch = "aarch64")]
lance_core::target_kernel! {
    #[target_features("neon")]
    #[candidate(FIND_NEXT_GEQ_LINEAR_NEON: FindNextGeqFn)]
    fn find_next_geq_linear_neon(docs: &[u32], pos: usize, target: u32) -> usize {
        assert!(
            pos <= docs.len(),
            "posting position {pos} exceeds document count {}",
            docs.len()
        );
        // SAFETY: the assertion guarantees `pos <= docs.len()`, and the NEON
        // search reads only `docs[pos..docs.len()]`.
        unsafe { find_next_geq_neon(docs.as_ptr(), pos, docs.len(), target) }
    }
}

#[cfg(target_arch = "aarch64")]
lance_core::target_kernel! {
    #[target_features("neon")]
    #[candidate(FIND_NEXT_GEQ_BLOCK_NEON: FindNextGeqFn)]
    fn find_next_geq_block_neon(docs: &[u32], pos: usize, target: u32) -> usize {
        assert!(
            pos <= docs.len(),
            "posting position {pos} exceeds document count {}",
            docs.len()
        );
        // SAFETY: the assertion guarantees `pos <= docs.len()`, and the NEON
        // search reads only `docs[pos..docs.len()]`.
        unsafe { find_next_geq_in_block_neon(docs.as_ptr(), pos, docs.len(), target) }
    }
}

/// # Safety
/// `docs` points at `end` readable values.
#[inline]
pub(super) unsafe fn find_next_geq(docs: *const u32, pos: usize, end: usize, target: u32) -> usize {
    // SAFETY: guaranteed by the caller.
    let docs = unsafe { std::slice::from_raw_parts(docs, end) };
    FIND_NEXT_GEQ.get().call(docs, pos, target)
}

/// Search a sorted posting block for the first doc at or after `pos` that is
/// `>= target`.
#[inline]
pub(super) fn find_next_geq_in_block(docs: &[u32], pos: usize, target: u32) -> usize {
    debug_assert!(pos <= docs.len());
    FIND_NEXT_GEQ_IN_BLOCK.get().call(docs, pos, target)
}

#[inline]
fn conservative_bm25_upper_bound(query_weight: f32) -> f32 {
    if query_weight <= 0.0 {
        0.0
    } else {
        query_weight * BM25_DOC_WEIGHT_UPPER_BOUND
    }
}

#[inline]
fn scorer_upper_bound<S: Scorer + ?Sized>(query_weight: f32, scorer: &S) -> f32 {
    if query_weight.is_nan() {
        return f32::INFINITY;
    }
    if query_weight <= 0.0 {
        return 0.0;
    }
    finite_doc_weight_upper_bound(scorer)
        .map(|bound| query_weight * bound)
        .unwrap_or(f32::INFINITY)
}

/// Per-term data retained after same-position postings are unioned.
#[derive(Debug)]
pub(in crate::scalar::inverted) struct GroupedTermScorer {
    query_weight: f32,
    // The term index this term's frequency is recorded under on a candidate,
    // after every query position (see `GroupedExpansionTerms`). 0 until set
    // by `with_term_index`.
    term_index: u32,
    freqs_by_posting_doc_id: Vec<(u64, u32)>,
    _memory: Option<MemoryReservation>,
}

impl GroupedTermScorer {
    pub(in crate::scalar::inverted) fn new(query_weight: f32, posting: &PostingList) -> Self {
        let freqs_by_posting_doc_id = posting
            .iter()
            .map(|(posting_doc_id, freq, _)| (posting_doc_id, freq))
            .collect();
        Self {
            query_weight,
            term_index: 0,
            freqs_by_posting_doc_id,
            _memory: None,
        }
    }

    pub(in crate::scalar::inverted) fn for_query(
        query_weight: f32,
        posting: &PostingList,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<Self> {
        let (Some(memory), PostingList::Compressed(posting)) = (memory, posting) else {
            return Ok(Self::new(query_weight, posting));
        };
        let reservation = memory.reservation();
        let size = posting.length as usize;
        reserve_bytes(Some(&reservation), size * size_of::<(u64, u32)>())?;
        let mut freqs_by_posting_doc_id = Vec::with_capacity(size);
        let mut iterator = PostingIterator::with_query_weight(
            String::new(),
            0,
            0,
            query_weight,
            PostingList::Compressed(posting.clone()),
            size,
        )
        .with_memory(Some(memory))?;
        while let Some(doc) = iterator.doc() {
            freqs_by_posting_doc_id.push((doc.doc_id(), doc.frequency()));
            iterator.next(doc.doc_id() + 1);
        }
        Ok(Self {
            query_weight,
            term_index: 0,
            freqs_by_posting_doc_id,
            _memory: Some(reservation),
        })
    }

    pub(in crate::scalar::inverted) fn with_term_index(mut self, term_index: u32) -> Self {
        self.term_index = term_index;
        self
    }

    pub(in crate::scalar::inverted) fn query_weight(&self) -> f32 {
        self.query_weight
    }

    pub(in crate::scalar::inverted) fn frequency(&self, posting_doc_id: u64) -> Option<u32> {
        self.freqs_by_posting_doc_id
            .binary_search_by_key(&posting_doc_id, |(doc_id, _)| *doc_id)
            .ok()
            .map(|index| self.freqs_by_posting_doc_id[index].1)
    }

    fn score<S: Scorer + ?Sized>(&self, posting_doc_id: u64, doc_length: u32, scorer: &S) -> f32 {
        self.frequency(posting_doc_id)
            .map(|freq| self.query_weight * scorer.doc_weight(freq, doc_length))
            .unwrap_or_default()
    }
}

pub struct PostingIterator {
    token: String,
    pub(super) token_id: u32,
    pub(super) position: u32,
    pub(super) query_weight: f32,
    pub(super) list: QueryPosting,
    // the index of current doc, this can be changed only by `next()`
    pub(super) index: usize,
    // the index of current block, this can be changed by `next() and shallow_next()`
    pub(super) block_idx: usize,
    pub(super) current_doc: Option<DocInfo>,
    approximate_upper_bound: f32,
    // Stored block maxima may use partition-local statistics. Queries scored
    // with corpus-wide statistics must use a scorer-provided bound instead.
    pub(super) use_scorer_upper_bound: bool,
    // The union posting drives iteration and pruning; these terms produce the
    // exact score for each candidate document.
    grouped_terms: Option<Arc<[GroupedTermScorer]>>,
    // Same-position alternatives of one AND or phrase position, such as a code
    // identifier and its first subword, each iterated with its own block
    // skipping and bounds. `list` holds the first member's payload only so that
    // `is_compressed` reports the members' format; `has_grouped_terms` keeps
    // groups off the score-first path, which reads `list` directly, and the
    // bulk AND path reads a group of two through its members.
    // `None` for an ordinary posting list, an eagerly merged union included.
    members: Option<Box<[Self]>>,
    // A group's member split for the current conjunction window; `None` for a
    // posting that is not a group.
    member_split: Option<Box<MemberSplit>>,
    // Whether a split is in force: the one flag a group's step tests.
    has_non_essential_members: bool,
    // Position cursors temporarily own this buffer and return it on drop. This
    // keeps repeated cursor creation allocation-free without lending a slice
    // out of the interior-mutable compressed state.
    pub(super) position_scratch: RefCell<Option<Vec<u32>>>,

    // for compressed posting list
    pub(super) compressed: Option<UnsafeCell<CompressedState>>,
    memory: Option<MemoryReservation>,
}

/// PackedDelta seek range for one parked posting.
///
/// Phrase confirmation copies this from a representative or a wide-window
/// column and passes it into that call's position cursor. It is not stored on
/// the iterator.
#[derive(Clone, Copy)]
pub(super) struct PackedDeltaSeek {
    pub(super) delta_start: usize,
    pub(super) delta_end: usize,
    pub(super) total_deltas: usize,
}

#[derive(Clone)]
pub(super) struct CompressedState {
    pub(super) block_idx: usize,
    pub(super) doc_ids: Vec<u32>,
    pub(super) freqs: Vec<u32>,
    frequency_offset: usize,
    frequency_block_idx: Option<usize>,
    #[cfg(test)]
    frequency_blocks_decoded: usize,
    #[cfg(test)]
    impact_bound_computations: usize,
    position_block_idx: Option<usize>,
    position_values: Vec<u32>,
    position_offsets: Vec<usize>,
    // Seek state for PackedDelta position blocks: the lazily-built group
    // header index, the last unpacked group (memoized), the decoded varint
    // tail, and the block's total delta count. Together these let a phrase
    // check decode just the candidate doc's positions instead of the whole
    // 256-doc position block.
    position_group_offsets: Vec<usize>,
    position_unpacked_group: Option<Box<[u32; BLOCK_SIZE]>>,
    position_unpacked_group_idx: Option<usize>,
    position_tail: Vec<u32>,
    position_total_deltas: usize,
    pub(super) block_max_window: BlockMaxWindow,
    // Lucene-style anchored impact score caches: one slot per level, keyed by
    // the entry the block cursor currently sits in. Each holds
    // (entry_idx, doc_up_to, max_score). See `impact_level0`/`impact_level1`.
    pub(super) level0_cache: Option<(usize, u32, f32)>,
    level1_cache: Option<(usize, u32, f32)>,
}

impl CompressedState {
    fn new_singleton(doc_id: u32, frequency: u32) -> Self {
        Self {
            block_idx: 0,
            doc_ids: vec![doc_id],
            freqs: vec![frequency],
            frequency_offset: 0,
            frequency_block_idx: Some(0),
            #[cfg(test)]
            frequency_blocks_decoded: 0,
            #[cfg(test)]
            impact_bound_computations: 0,
            position_block_idx: None,
            position_values: Vec::new(),
            position_offsets: Vec::new(),
            position_group_offsets: Vec::new(),
            position_unpacked_group: None,
            position_unpacked_group_idx: None,
            position_tail: Vec::new(),
            position_total_deltas: 0,
            block_max_window: BlockMaxWindow::new(),
            level0_cache: None,
            level1_cache: None,
        }
    }

    fn new(block_size: usize) -> Self {
        Self {
            block_idx: 0,
            doc_ids: Vec::with_capacity(block_size),
            freqs: Vec::with_capacity(block_size),
            frequency_offset: 0,
            frequency_block_idx: None,
            #[cfg(test)]
            frequency_blocks_decoded: 0,
            #[cfg(test)]
            impact_bound_computations: 0,
            position_block_idx: None,
            position_values: Vec::new(),
            position_offsets: Vec::new(),
            position_group_offsets: Vec::new(),
            position_unpacked_group: None,
            position_unpacked_group_idx: None,
            position_tail: Vec::new(),
            position_total_deltas: 0,
            block_max_window: BlockMaxWindow::new(),
            level0_cache: None,
            level1_cache: None,
        }
    }

    #[inline]
    fn decompress_doc_ids(
        &mut self,
        block: &[u8],
        block_idx: usize,
        num_blocks: usize,
        length: u32,
        tail_codec: crate::scalar::inverted::PostingTailCodec,
        block_size: usize,
    ) {
        self.doc_ids.clear();
        self.freqs.clear();
        self.frequency_block_idx = None;

        let remainder = length as usize % block_size;
        self.frequency_offset = if block_idx + 1 == num_blocks && remainder != 0 {
            decompress_posting_remainder_doc_ids(
                block,
                remainder,
                tail_codec,
                block_size,
                &mut self.doc_ids,
            )
        } else {
            decompress_posting_block_doc_ids_direct(block, &mut self.doc_ids, block_size)
        };
        self.block_idx = block_idx;
        self.position_block_idx = None;
        self.position_values.clear();
        self.position_offsets.clear();
    }

    #[inline]
    fn decompress_frequencies(
        &mut self,
        block: &[u8],
        block_idx: usize,
        num_blocks: usize,
        length: u32,
        tail_codec: crate::scalar::inverted::PostingTailCodec,
        block_size: usize,
    ) {
        debug_assert_eq!(self.block_idx, block_idx);
        if self.frequency_block_idx == Some(block_idx) {
            return;
        }
        self.freqs.clear();
        let remainder = length as usize % block_size;
        if block_idx + 1 == num_blocks && remainder != 0 {
            decompress_posting_remainder_frequencies(
                block,
                self.frequency_offset,
                remainder,
                tail_codec,
                &mut self.freqs,
            );
        } else {
            decompress_posting_block_frequencies_direct(
                block,
                self.frequency_offset,
                &mut self.freqs,
                block_size,
            );
        }
        self.frequency_block_idx = Some(block_idx);
        #[cfg(test)]
        {
            self.frequency_blocks_decoded += 1;
        }
    }
}

/// Reset PackedDelta seek state when the position cursor enters `block_idx`.
///
/// Frequencies and document ids stay in place. Only the lazily built group
/// index, unpacked group, varint tail and prefix offsets belong to this block.
fn reset_packed_delta_position_block(
    compressed: &mut CompressedState,
    block_idx: usize,
    memory: Option<&MemoryReservation>,
) -> Result<()> {
    if compressed.position_block_idx != Some(block_idx) {
        compressed.position_group_offsets.clear();
        reserve_vec(&mut compressed.position_group_offsets, 1, memory)?;
        compressed.position_group_offsets.push(0);
        compressed.position_tail.clear();
        compressed.position_unpacked_group_idx = None;
        compressed.position_offsets.clear();
        compressed.position_block_idx = Some(block_idx);
    }
    Ok(())
}

/// Prefix-sum a decoded frequency block into `position_offsets`.
///
/// `position_offsets[i]` is the start delta of posting `i`, and the last entry
/// is the block's delta total. The frequency buffer is only read.
fn fill_position_offsets(
    compressed: &mut CompressedState,
    memory: Option<&MemoryReservation>,
) -> Result<()> {
    let offset_count = compressed.freqs.len() + 1;
    reserve_vec(&mut compressed.position_offsets, offset_count, memory)?;
    compressed.position_offsets.clear();
    compressed.position_offsets.reserve(offset_count);
    compressed.position_offsets.push(0);
    let mut offset = 0usize;
    for &freq in &compressed.freqs {
        offset += freq as usize;
        compressed.position_offsets.push(offset);
    }
    compressed.position_total_deltas = offset;
    Ok(())
}

#[derive(Clone)]
pub(super) struct BlockMaxWindow {
    // Sliding block range used for Lucene-style getMaxScore(upTo). The deque is
    // monotonic by score and covers blocks in [start_block_idx, next_block_idx).
    start_block_idx: usize,
    next_block_idx: usize,
    max_scores: VecDeque<(usize, f32)>,
    pub(super) impact_score_cache: ImpactScoreCache,
}

pub(super) struct BlockMaxScore {
    pub(super) score: f32,
    #[cfg(test)]
    pub(super) blocks_scanned: usize,
}

impl BlockMaxWindow {
    fn new() -> Self {
        Self {
            start_block_idx: 0,
            next_block_idx: 0,
            max_scores: VecDeque::new(),
            impact_score_cache: ImpactScoreCache::default(),
        }
    }

    fn reset(&mut self, start_block_idx: usize) {
        self.start_block_idx = start_block_idx;
        self.next_block_idx = start_block_idx;
        self.max_scores.clear();
    }

    fn max_score_up_to<S: Scorer + ?Sized>(
        &mut self,
        list: &CompressedPostingList,
        start_block_idx: usize,
        up_to: u64,
        query_weight: f32,
        scorer: &S,
    ) -> BlockMaxScore {
        if start_block_idx >= list.blocks.len() {
            self.reset(start_block_idx);
            return BlockMaxScore {
                score: 0.0,
                #[cfg(test)]
                blocks_scanned: 0,
            };
        }
        if start_block_idx < self.start_block_idx || start_block_idx > self.next_block_idx {
            self.reset(start_block_idx);
        }
        self.start_block_idx = start_block_idx;
        while matches!(self.max_scores.front(), Some((block_idx, _)) if *block_idx < start_block_idx)
        {
            self.max_scores.pop_front();
        }

        if list.block_least_doc_id(start_block_idx) as u64 > up_to {
            self.reset(start_block_idx);
            return BlockMaxScore {
                score: 0.0,
                #[cfg(test)]
                blocks_scanned: 0,
            };
        }

        // 256-document-block postings score quantized document lengths, which can be shorter than
        // the exact lengths used to bake a legacy max score. Without impacts,
        // use the score-independent BM25 ceiling instead of that stale bound.
        if list.block_size == MAX_POSTING_BLOCK_SIZE && list.impacts.is_none() {
            self.reset(start_block_idx);
            return BlockMaxScore {
                score: scorer_upper_bound(query_weight, scorer),
                #[cfg(test)]
                blocks_scanned: 0,
            };
        }

        self.next_block_idx = self.next_block_idx.max(start_block_idx);
        #[cfg(test)]
        let mut blocks_scanned = 0;
        while self.next_block_idx < list.blocks.len()
            && list.block_least_doc_id(self.next_block_idx) as u64 <= up_to
        {
            let score = match list.impacts.as_ref() {
                Some(impacts) => impacts.level0_score_cached(
                    self.next_block_idx,
                    query_weight,
                    scorer,
                    &mut self.impact_score_cache,
                ),
                None => list.block_max_score(self.next_block_idx),
            };
            while matches!(self.max_scores.back(), Some((_, old_score)) if *old_score <= score) {
                self.max_scores.pop_back();
            }
            self.max_scores.push_back((self.next_block_idx, score));
            self.next_block_idx += 1;
            #[cfg(test)]
            {
                blocks_scanned += 1;
            }
        }

        let score = self
            .max_scores
            .front()
            .map(|(_, score)| *score)
            .unwrap_or(0.0);
        BlockMaxScore {
            score,
            #[cfg(test)]
            blocks_scanned,
        }
    }
}

impl Debug for PostingIterator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PostingIterator")
            .field(
                "doc",
                &self
                    .doc()
                    .map(|doc| doc.doc_id())
                    .unwrap_or(TERMINATED_DOC_ID),
            )
            .field("approximate_upper_bound", &self.approximate_upper_bound)
            .field("token_id", &self.token_id)
            .finish()
    }
}

impl PartialEq for PostingIterator {
    fn eq(&self, other: &Self) -> bool {
        self.token_id == other.token_id && self.position == other.position
    }
}

impl Eq for PostingIterator {}

impl PartialOrd for PostingIterator {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PostingIterator {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self.doc(), other.doc()) {
            (Some(doc1), Some(doc2)) => doc1
                .cmp(&doc2)
                .then(
                    self.approximate_upper_bound
                        .total_cmp(&other.approximate_upper_bound),
                )
                .then(self.token_id.cmp(&other.token_id))
                .then(self.position.cmp(&other.position)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => self
                .approximate_upper_bound
                .total_cmp(&other.approximate_upper_bound)
                .then(self.token_id.cmp(&other.token_id))
                .then(self.position.cmp(&other.position)),
        }
    }
}

/// Immutable posting metadata parked between Phase A (suffix) and optional
/// Phase B (prefix) of a cursor-guided search without retaining any
/// `CompressedState` decode buffers.
#[derive(Debug, Clone)]
pub(in crate::scalar::inverted) struct PostingSeed {
    token: String,
    token_id: u32,
    position: u32,
    query_weight: f32,
    list: QueryPosting,
    approximate_upper_bound: f32,
    use_scorer_upper_bound: bool,
}

fn init_compressed_state(list: &QueryPosting) -> Option<UnsafeCell<CompressedState>> {
    match list {
        QueryPosting::Compressed(list) => {
            Some(UnsafeCell::new(CompressedState::new(list.block_size)))
        }
        QueryPosting::Singleton(singleton)
            if matches!(
                singleton.positions,
                Some(CompressedPositionStorage::SharedStream(_))
            ) =>
        {
            Some(UnsafeCell::new(CompressedState::new_singleton(
                singleton.doc_id,
                singleton.frequency,
            )))
        }
        QueryPosting::Singleton(_) | QueryPosting::Plain(_) => None,
    }
}

impl PostingSeed {
    pub(in crate::scalar::inverted) fn token_capacity(&self) -> usize {
        self.token.capacity()
    }

    pub(in crate::scalar::inverted) fn into_iterator(
        self,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<PostingIterator> {
        let compressed = init_compressed_state(&self.list);
        let mut posting = PostingIterator {
            token: self.token,
            token_id: self.token_id,
            position: self.position,
            query_weight: self.query_weight,
            list: self.list,
            index: 0,
            block_idx: 0,
            current_doc: None,
            approximate_upper_bound: self.approximate_upper_bound,
            use_scorer_upper_bound: self.use_scorer_upper_bound,
            grouped_terms: None,
            members: None,
            member_split: None,
            has_non_essential_members: false,
            position_scratch: RefCell::new(Some(Vec::new())),
            compressed,
            memory: None,
        };
        posting = posting.with_memory(memory)?;
        posting.refresh_current_doc();
        Ok(posting)
    }

    pub(in crate::scalar::inverted) fn to_iterator(
        &self,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<PostingIterator> {
        self.clone().into_iterator(memory)
    }
}

impl PostingIterator {
    pub(super) fn block_idx_for_doc(
        &self,
        list: &CompressedPostingList,
        mut block_idx: usize,
        least_id: u32,
    ) -> usize {
        let mut linear_skips = 0;
        while block_idx + 1 < list.blocks.len() && linear_skips < LINEAR_BLOCK_SKIP_LIMIT {
            if list.block_least_doc_id(block_idx + 1) > least_id {
                return block_idx;
            }
            block_idx += 1;
            linear_skips += 1;
        }

        if block_idx + 1 >= list.blocks.len() {
            return block_idx;
        }

        if let Some(impacts) = list.impacts.as_ref()
            && let Some(block_idx) =
                self.block_idx_for_doc_with_impacts(list, impacts, block_idx, least_id)
        {
            return block_idx;
        }

        self.block_idx_for_doc_by_least_doc_id(list, block_idx, least_id, list.blocks.len())
    }

    fn block_idx_for_doc_with_impacts(
        &self,
        list: &CompressedPostingList,
        impacts: &ImpactSkipData,
        mut block_idx: usize,
        least_id: u32,
    ) -> Option<usize> {
        while block_idx + 1 < list.blocks.len() {
            let group_idx = (block_idx + 1) / IMPACT_LEVEL1_BLOCKS;
            let group_end = ((group_idx + 1) * IMPACT_LEVEL1_BLOCKS).min(list.blocks.len());
            let group_doc_up_to = impacts.level1_doc_up_to(group_idx)?;
            if group_doc_up_to < least_id {
                block_idx = group_end - 1;
                continue;
            }
            if group_doc_up_to == least_id {
                return Some(group_end - 1);
            }
            return Some(
                self.block_idx_for_doc_by_least_doc_id(list, block_idx, least_id, group_end),
            );
        }
        Some(block_idx)
    }

    fn block_idx_for_doc_by_least_doc_id(
        &self,
        list: &CompressedPostingList,
        block_idx: usize,
        least_id: u32,
        right: usize,
    ) -> usize {
        let mut left = block_idx + 1;
        let mut right = right;
        while left < right {
            let mid = left + (right - left) / 2;
            if list.block_least_doc_id(mid) <= least_id {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        left - 1
    }

    #[inline]
    pub(super) fn block_end_doc(&self) -> u64 {
        self.next_block_first_doc()
            .map(|doc| doc.saturating_sub(1))
            .unwrap_or(TERMINATED_DOC_ID)
    }

    /// Level1 bound of the group holding the current block, for group-wide
    /// skipping: (group doc_up_to, group max score). `None` when the list has
    /// no impact skip data or the group entry is missing/malformed.
    pub(super) fn impact_group_bound<S: Scorer + ?Sized>(&self, scorer: &S) -> Option<(u64, f32)> {
        // Members' level1 groups do not cover one common document range.
        if self.members.is_some() {
            return None;
        }
        match self.list {
            QueryPosting::Compressed(ref list) => {
                let impacts = list.impacts.as_ref()?;
                let (doc_up_to, score) = self.impact_level1(impacts, scorer);
                if doc_up_to == u32::MAX {
                    return None;
                }
                Some((u64::from(doc_up_to), score))
            }
            QueryPosting::Singleton(ref singleton) => singleton
                .impact_score(self.query_weight, scorer)
                .map(|score| (u64::from(singleton.doc_id), score)),
            QueryPosting::Plain(_) => None,
        }
    }

    #[inline]
    pub(super) fn compressed_state_ptr(&self) -> *mut CompressedState {
        debug_assert!(self.compressed.is_some());
        // this method is called very frequently, so we prefer to use `UnsafeCell` instead of
        // `RefCell` to avoid the overhead of runtime borrow checking
        self.compressed.as_ref().unwrap().get()
    }

    #[inline]
    pub(super) fn ensure_compressed_block_ptr(
        &self,
        list: &CompressedPostingList,
        block_idx: usize,
    ) -> *mut CompressedState {
        // SAFETY: ensure_compressed_doc_ids_ptr returns this iterator's live
        // state pointer; no other state reference is live while frequencies are added.
        let compressed = unsafe { &mut *self.ensure_compressed_doc_ids_ptr(list, block_idx) };
        if compressed.frequency_block_idx != Some(block_idx) {
            let block = list.blocks.value(block_idx);
            compressed.decompress_frequencies(
                block,
                block_idx,
                list.blocks.len(),
                list.length,
                list.posting_tail_codec,
                list.block_size,
            );
        }
        compressed as *mut CompressedState
    }

    #[inline]
    pub(super) fn ensure_compressed_doc_ids_ptr(
        &self,
        list: &CompressedPostingList,
        block_idx: usize,
    ) -> *mut CompressedState {
        // SAFETY: the compressed variant owns this live state cell, and the
        // caller has exclusive logical access while preparing its doc-ID block.
        let compressed = unsafe { &mut *self.compressed_state_ptr() };
        if compressed.block_idx != block_idx || compressed.doc_ids.is_empty() {
            let block = list.blocks.value(block_idx);
            compressed.decompress_doc_ids(
                block,
                block_idx,
                list.blocks.len(),
                list.length,
                list.posting_tail_codec,
                list.block_size,
            );
        }
        compressed as *mut CompressedState
    }

    #[cfg(test)]
    pub(crate) fn new(
        token: String,
        token_id: u32,
        position: u32,
        list: impl Into<QueryPosting>,
        num_doc: usize,
    ) -> Self {
        Self::with_query_weight(token, token_id, position, 1.0, list, num_doc)
    }

    pub(crate) fn with_query_weight(
        token: String,
        token_id: u32,
        position: u32,
        query_weight: f32,
        list: impl Into<QueryPosting>,
        num_doc: usize,
    ) -> Self {
        let list = list.into();
        // Keep a finite scorer-independent BM25 ceiling even when index stats
        // drift after appends.  The ceiling includes f32 evaluation error; an
        // INFINITY bound can never park the iterator in the WAND tail.
        let approximate_upper_bound = match &list {
            QueryPosting::Compressed(posting) if posting.impacts.is_some() => f32::INFINITY,
            QueryPosting::Compressed(posting) if posting.block_size == MAX_POSTING_BLOCK_SIZE => {
                conservative_bm25_upper_bound(query_weight)
            }
            QueryPosting::Singleton(posting) if posting.impact_norm.is_some() => f32::INFINITY,
            QueryPosting::Singleton(posting) if posting.block_size == MAX_POSTING_BLOCK_SIZE => {
                conservative_bm25_upper_bound(query_weight)
            }
            _ => match list.max_score() {
                Some(max_score) => max_score,
                None => conservative_bm25_upper_bound(idf(list.len(), num_doc)),
            },
        };
        let compressed = init_compressed_state(&list);

        let mut posting = Self {
            token,
            token_id,
            position,
            query_weight,
            list,
            index: 0,
            block_idx: 0,
            current_doc: None,
            approximate_upper_bound,
            use_scorer_upper_bound: false,
            grouped_terms: None,
            members: None,
            member_split: None,
            has_non_essential_members: false,
            position_scratch: RefCell::new(Some(Vec::new())),
            compressed,
            memory: None,
        };
        posting.refresh_current_doc();
        posting
    }

    pub(in crate::scalar::inverted) fn with_memory(
        mut self,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<Self> {
        if let Some(memory) = memory {
            let reservation = memory.reservation();
            let block_bytes = self.compressed.as_mut().map_or(0, |state| {
                let state = state.get_mut();
                (state.doc_ids.capacity() + state.freqs.capacity()) * size_of::<u32>()
            });
            // A same-position group owns the slice that holds its members and
            // the state of their split; each member reserved its own buffers
            // when it was created.
            let member_bytes = self.members.as_deref().map_or(0, size_of_val);
            let split_bytes = self
                .member_split
                .as_deref()
                .map_or(0, MemberSplit::retained_bytes);
            reserve_bytes(
                Some(&reservation),
                block_bytes + member_bytes + split_bytes + self.token.capacity(),
            )?;
            self.memory = Some(reservation);
        }
        Ok(self)
    }

    /// One required clause over the non-empty compressed postings of
    /// same-position alternatives, iterated lazily. `members` are in the order
    /// the exact score folds them (by token id within the position), and each
    /// carries its own query weight and, as its `term_index`, the term index
    /// its frequency is recorded under (see `current_term_freqs`). Returns
    /// `None` when there is no member.
    pub(in crate::scalar::inverted) fn same_position_union(
        token: String,
        token_id: u32,
        position: u32,
        members: Vec<Self>,
    ) -> Option<Self> {
        debug_assert!(
            members
                .iter()
                .all(|member| member.is_compressed() && member.current_doc.is_some()),
            "same-position members must be non-empty compressed postings"
        );
        let members = members.into_boxed_slice();
        let list = members.first()?.list.clone();
        let mut posting = Self {
            token,
            token_id,
            position,
            query_weight: members
                .iter()
                .fold(0.0_f32, |sum, member| sum + member.query_weight),
            list,
            index: 0,
            block_idx: 0,
            current_doc: None,
            approximate_upper_bound: conservative_score_sum(
                members.iter().map(Self::approximate_upper_bound),
            ),
            use_scorer_upper_bound: false,
            grouped_terms: None,
            member_split: Some(Box::new(MemberSplit::new(members.len()))),
            has_non_essential_members: false,
            members: Some(members),
            position_scratch: RefCell::new(Some(Vec::new())),
            compressed: None,
            memory: None,
        };
        posting.refresh_member_doc();
        Some(posting)
    }

    pub(in crate::scalar::inverted) fn with_scorer_upper_bound(mut self) -> Self {
        self.use_scorer_upper_bound = true;
        self
    }

    pub(in crate::scalar::inverted) fn with_grouped_terms(
        mut self,
        terms: Arc<[GroupedTermScorer]>,
    ) -> Self {
        // Grouped postings are built at query time with the same scoring
        // lengths and scorer as this cursor.  Their baked list maximum is the
        // authoritative bound, including on 256-document blocks where normal
        // persisted postings must fall back to a scorer-wide ceiling.
        self.approximate_upper_bound = self.list.max_score().unwrap_or(f32::INFINITY);
        self.grouped_terms = Some(terms);
        self
    }

    /// Lightweight immutable recipe for reconstructing a fresh [`PostingIterator`]
    /// starting at document 0 without retaining mutable decode buffers
    /// (`CompressedState`) while parked.
    pub(in crate::scalar::inverted) fn to_seed(&self) -> Option<PostingSeed> {
        if self.has_grouped_terms() {
            return None;
        }
        Some(PostingSeed {
            token: String::from(self.token.as_str()),
            token_id: self.token_id,
            position: self.position,
            query_weight: self.query_weight,
            list: self.list.clone(),
            approximate_upper_bound: self.approximate_upper_bound,
            use_scorer_upper_bound: self.use_scorer_upper_bound,
        })
    }

    /// Lower-bound memory footprint in bytes for parking this iterator as a
    /// [`PostingSeed`] (struct storage plus owned token buffer).
    pub(in crate::scalar::inverted) fn seed_memory_bytes(&self) -> usize {
        std::mem::size_of::<PostingSeed>().saturating_add(self.token.len())
    }

    /// Seek this iterator to the first document with `doc_id >= min_doc_id`
    /// before WAND enters its main search loop.
    pub(in crate::scalar::inverted) fn seek_lower_bound(&mut self, min_doc_id: u64) {
        if min_doc_id == 0 {
            return;
        }
        if self
            .current_doc_id()
            .is_some_and(|doc_id| doc_id < min_doc_id)
        {
            self.next_doc_id(min_doc_id, true);
        }
    }

    /// Create an independent cursor over the same immutable posting payload.
    ///
    /// Staged cross-column execution uses one cursor to enumerate exact
    /// membership before asynchronous candidate-side document reads, then a
    /// fresh cursor to compute the canonical score. Arrow buffers and grouped
    /// term tables remain shared; only mutable decode and position state is
    /// recreated.
    pub(in crate::scalar::inverted) fn fork_from_start(&self) -> Self {
        if let Some(members) = &self.members {
            let mut posting = Self {
                token: self.token.clone(),
                token_id: self.token_id,
                position: self.position,
                query_weight: self.query_weight,
                list: self.list.clone(),
                index: 0,
                block_idx: 0,
                current_doc: None,
                approximate_upper_bound: self.approximate_upper_bound,
                use_scorer_upper_bound: false,
                grouped_terms: None,
                members: Some(members.iter().map(Self::fork_from_start).collect()),
                member_split: Some(Box::new(MemberSplit::new(members.len()))),
                has_non_essential_members: false,
                position_scratch: RefCell::new(Some(Vec::new())),
                compressed: None,
                memory: None,
            };
            posting.refresh_member_doc();
            return posting;
        }
        let compressed = init_compressed_state(&self.list);
        let mut posting = Self {
            token: self.token.clone(),
            token_id: self.token_id,
            position: self.position,
            query_weight: self.query_weight,
            list: self.list.clone(),
            index: 0,
            block_idx: 0,
            current_doc: None,
            approximate_upper_bound: self.approximate_upper_bound,
            use_scorer_upper_bound: self.use_scorer_upper_bound,
            grouped_terms: self.grouped_terms.clone(),
            members: None,
            member_split: None,
            has_non_essential_members: false,
            position_scratch: RefCell::new(Some(Vec::new())),
            compressed,
            memory: None,
        };
        posting.refresh_current_doc();
        posting
    }

    #[inline]
    pub(crate) fn term_index(&self) -> u32 {
        self.position
    }

    #[inline]
    pub(crate) fn token(&self) -> &str {
        &self.token
    }

    #[inline]
    pub(super) fn approximate_upper_bound(&self) -> f32 {
        self.approximate_upper_bound
    }

    /// [`Self::block_max_score`] for the block at index `block` instead of the
    /// cursor's block. The wide conjunction window bounds follower blocks by
    /// index, so the cursor-anchored level0 memo would answer for another block.
    pub(super) fn block_bound_at<S: Scorer + ?Sized>(&self, block: usize, scorer: &S) -> f32 {
        match self.list {
            QueryPosting::Singleton(ref singleton) => {
                if self.has_grouped_terms() {
                    return self.approximate_upper_bound;
                }
                if block >= 1 {
                    return f32::INFINITY;
                }
                if let Some(score) = singleton.impact_score(self.query_weight, scorer) {
                    return score;
                }
                if self.use_scorer_upper_bound || singleton.block_size == MAX_POSTING_BLOCK_SIZE {
                    return scorer_upper_bound(self.query_weight, scorer);
                }
                singleton.max_score
            }
            QueryPosting::Compressed(ref list) => {
                // Grouped terms have no per-block bound for their exact score.
                if self.has_grouped_terms() {
                    return self.approximate_upper_bound;
                }
                // Callers prune with the answer, so a block past the list must not
                // read as a finite bound.
                if block >= list.blocks.len() {
                    return f32::INFINITY;
                }
                if let Some(impacts) = list.impacts.as_ref() {
                    // SAFETY: the compressed variant owns this state cell. The cache
                    // mutation is exclusive for this call and no state reference escapes.
                    let compressed = unsafe { &mut *self.compressed_state_ptr() };
                    let level0 = impacts.level0_doc_weight_bounds_cached(
                        scorer,
                        &mut compressed.block_max_window.impact_score_cache,
                    );
                    return match level0.get(block) {
                        Some(_) if self.query_weight <= 0.0 => 0.0,
                        Some(&doc_weight) => self.query_weight * doc_weight,
                        None => f32::INFINITY,
                    };
                }
                if self.use_scorer_upper_bound || list.block_size == MAX_POSTING_BLOCK_SIZE {
                    return scorer_upper_bound(self.query_weight, scorer);
                }
                list.block_max_score(block)
            }
            QueryPosting::Plain(_) => self.block_max_score(scorer),
        }
    }

    /// Score upper bounds by frequency with the document length dropped: entry
    /// `f` bounds a posting with frequency `f`, and the last entry bounds every
    /// larger frequency. Grouped terms ignore the frequency and a negative query
    /// weight would make the table a lower bound, so neither may prune.
    pub(super) fn frequency_bound_lut<S: Scorer + ?Sized>(
        &self,
        scorer: &S,
    ) -> [f32; FREQ_LUT_BUCKETS] {
        let mut lut = [f32::INFINITY; FREQ_LUT_BUCKETS];
        if self.has_grouped_terms() || self.query_weight < 0.0 {
            return lut;
        }
        for (freq, slot) in lut.iter_mut().enumerate().take(FREQ_LUT_BUCKETS - 1) {
            *slot = self.score(scorer, freq as u32, 0);
        }
        // Impact lists store no frequency clamp; the scorer ceiling still bounds
        // every frequency.
        let clamp = self.frequency_clamp_upper_bound(scorer);
        lut[FREQ_LUT_BUCKETS - 1] = if clamp.is_finite() {
            clamp
        } else {
            scorer_upper_bound(self.query_weight, scorer)
        };
        lut
    }

    /// PackedDelta seek range for the posting this iterator is parked on.
    ///
    /// Frequencies must already be decoded on this iterator. The prefix table
    /// is built once per block from those frequencies and then reused. The
    /// returned values are copied out; callers must not borrow this state.
    /// `None` means this list is not PackedDelta, the compressed cell is
    /// missing, or the current block's frequencies are not decoded.
    pub(super) fn packed_delta_parked_range(&self) -> Result<Option<PackedDeltaSeek>> {
        match self.list {
            QueryPosting::Singleton(ref singleton) => {
                let Some(CompressedPositionStorage::SharedStream(stream)) =
                    singleton.positions.as_ref()
                else {
                    return Ok(None);
                };
                if !matches!(stream.codec(), PositionStreamCodec::PackedDelta) || self.index != 0 {
                    return Ok(None);
                }
                let freq = singleton.frequency as usize;
                Ok(Some(PackedDeltaSeek {
                    delta_start: 0,
                    delta_end: freq,
                    total_deltas: freq,
                }))
            }
            QueryPosting::Compressed(ref list) => {
                let Some(CompressedPositionStorage::SharedStream(stream)) = list.positions.as_ref()
                else {
                    return Ok(None);
                };
                if !matches!(stream.codec(), PositionStreamCodec::PackedDelta) {
                    return Ok(None);
                }
                if self.compressed.is_none() {
                    return Ok(None);
                }
                let block_idx = self.index >> list.block_shift();
                let block_offset = self.index & list.block_mask();
                // SAFETY: this iterator owns the live state cell. Frequencies for the
                // parked block are already decoded; this only writes prefix offsets
                // and PackedDelta seek fields, and does not touch the frequency buffer.
                let compressed = unsafe { &mut *self.compressed_state_ptr() };
                if compressed.frequency_block_idx != Some(block_idx)
                    || block_offset >= compressed.freqs.len()
                {
                    return Ok(None);
                }
                reset_packed_delta_position_block(compressed, block_idx, self.memory.as_ref())?;
                if compressed.position_offsets.is_empty() {
                    fill_position_offsets(compressed, self.memory.as_ref())?;
                }
                Ok(Some(PackedDeltaSeek {
                    delta_start: compressed.position_offsets[block_offset],
                    delta_end: compressed.position_offsets[block_offset + 1],
                    total_deltas: compressed.position_total_deltas,
                }))
            }
            QueryPosting::Plain(_) => Ok(None),
        }
    }

    /// Upper bound for the frequency clamp used by bulk conjunction search.
    /// No-impact postings scored in a corpus-global scorer space cannot reuse
    /// their persisted partition-local maximum. Impact-backed postings retain
    /// their existing fast path.
    #[inline]
    pub(super) fn frequency_clamp_upper_bound<S: Scorer + ?Sized>(&self, scorer: &S) -> f32 {
        if self.use_scorer_upper_bound {
            scorer_upper_bound(self.query_weight, scorer)
        } else {
            self.approximate_upper_bound
        }
    }

    /// Tightest known list-wide score bound. Impact lists answer from the
    /// baked doc-weight slab (the data-driven equivalent of the max_score the
    /// non-impact format bakes at build time); everything else falls back to
    /// `approximate_upper_bound`. A finite, tight global bound lets lagging
    /// iterators park in the WAND tail instead of being force-advanced.
    #[inline]
    pub(super) fn global_upper_bound<S: Scorer + ?Sized>(&self, scorer: &S) -> f32 {
        if let Some(members) = &self.members {
            return conservative_score_sum(
                members
                    .iter()
                    .map(|member| member.global_upper_bound(scorer)),
            );
        }
        if self.has_grouped_terms() {
            return self.approximate_upper_bound;
        }
        if self.query_weight <= 0.0 {
            return 0.0;
        }
        match self.list {
            QueryPosting::Compressed(ref list) => {
                if let Some(impacts) = list.impacts.as_ref() {
                    // SAFETY: the compressed variant owns this state cell. The cache
                    // mutation is exclusive for this call and no state reference escapes.
                    let compressed = unsafe { &mut *self.compressed_state_ptr() };
                    return self.query_weight
                        * impacts.global_max_doc_weight_cached(
                            scorer,
                            &mut compressed.block_max_window.impact_score_cache,
                        );
                }
                if self.use_scorer_upper_bound || list.block_size == MAX_POSTING_BLOCK_SIZE {
                    return scorer_upper_bound(self.query_weight, scorer);
                }
            }
            QueryPosting::Singleton(ref singleton) => {
                if let Some(score) = singleton.impact_score(self.query_weight, scorer) {
                    return score;
                }
                if self.use_scorer_upper_bound || singleton.block_size == MAX_POSTING_BLOCK_SIZE {
                    return scorer_upper_bound(self.query_weight, scorer);
                }
            }
            QueryPosting::Plain(_) => {
                if self.use_scorer_upper_bound {
                    return scorer_upper_bound(self.query_weight, scorer);
                }
            }
        }
        self.approximate_upper_bound
    }

    #[inline]
    pub(super) fn score<S: Scorer + ?Sized>(&self, scorer: &S, freq: u32, doc_length: u32) -> f32 {
        if let (Some(grouped_terms), Some(doc)) = (&self.grouped_terms, self.current_doc) {
            return grouped_terms
                .iter()
                .map(|term| term.score(doc.doc_id(), doc_length, scorer))
                .sum();
        }
        if self.members.is_some() && self.current_doc.is_some() {
            return self.group_score(scorer, doc_length);
        }
        self.query_weight * scorer.doc_weight(freq, doc_length)
    }

    // A method that calls itself on its members cannot be inlined into the
    // search loops, which every query without a group would pay for. So the
    // hot cursor methods hand their group branch to helpers like this one,
    // kept out of line.
    #[inline(never)]
    fn group_score<S: Scorer + ?Sized>(&self, scorer: &S, doc_length: u32) -> f32 {
        let (Some(members), Some(doc)) = (&self.members, self.current_doc) else {
            debug_assert!(false, "`score` calls this only on a group on a document");
            return 0.0;
        };
        // Fold from 0.0 in member order, as the final rescore does, so the
        // score WAND compares with the threshold is the published one.
        members
            .iter()
            .fold(0.0_f32, |score, member| match member.doc_at(doc.doc_id()) {
                Some(member_doc) => {
                    score + member.score(scorer, member_doc.frequency(), doc_length)
                }
                None => score,
            })
    }

    /// `(term_index, frequency)` pairs this clause contributes to a candidate
    /// for the final rescore. A same-position group reports one pair for each
    /// alternative on the document, in member order, under that alternative's
    /// own term index, so the rescore can apply its query weight; alternatives
    /// that are not on the document take no space.
    pub(super) fn current_term_freqs(&self) -> SmallVec<[(u32, u32); 2]> {
        let Some(doc) = self.doc() else {
            return SmallVec::new();
        };
        if let Some(members) = &self.members {
            return members
                .iter()
                .filter_map(|member| {
                    member
                        .doc_at(doc.doc_id())
                        .map(|member_doc| (member.term_index(), member_doc.frequency()))
                })
                .collect();
        }
        if let Some(grouped_terms) = &self.grouped_terms {
            return grouped_terms
                .iter()
                .filter_map(|term| {
                    term.frequency(doc.doc_id())
                        .map(|frequency| (term.term_index, frequency))
                })
                .collect();
        }
        smallvec![(self.term_index(), doc.frequency())]
    }

    #[inline]
    pub(in crate::scalar::inverted) fn has_grouped_terms(&self) -> bool {
        self.grouped_terms.is_some() || self.members.is_some()
    }

    /// A same-position group's members, which the bulk AND path reads
    /// directly; empty for any other posting.
    pub(super) fn group_members(&self) -> &[Self] {
        self.members.as_deref().unwrap_or_default()
    }

    /// See `group_members`.
    pub(super) fn group_members_mut(&mut self) -> &mut [Self] {
        self.members.as_deref_mut().unwrap_or_default()
    }

    #[inline]
    pub(super) fn has_impacts(&self) -> bool {
        if let Some(members) = &self.members {
            return members.iter().all(Self::has_impacts);
        }
        self.list.has_impacts()
    }

    #[cfg(test)]
    pub(in crate::scalar::inverted) fn impact_block_size_for_test(&self) -> Option<usize> {
        match &self.list {
            QueryPosting::Compressed(list) if list.impacts.is_some() => Some(list.block_size),
            QueryPosting::Singleton(singleton) if singleton.impact_norm.is_some() => {
                Some(singleton.block_size)
            }
            _ => None,
        }
    }

    #[inline]
    pub(super) fn cost(&self) -> usize {
        if let Some(members) = &self.members {
            return members.iter().map(Self::cost).sum();
        }
        self.list.len()
    }

    #[inline]
    fn empty(&self) -> bool {
        self.index >= self.list.len()
    }

    /// Current document frequency without copying the 24-byte `DocInfo` enum
    /// onto the stack on the common non-grouped, non-zero path.
    #[inline(always)]
    pub(super) fn doc_frequency(&self) -> Option<u32> {
        let current_doc = self.current_doc.as_ref()?;
        if self.members.is_none() {
            let freq = current_doc.frequency();
            if freq != 0 || matches!(self.list, QueryPosting::Plain(_)) {
                return Some(freq);
            }
        }
        self.doc().map(|doc| doc.frequency())
    }

    // Read for every scored document in the search loops; with its group test
    // it is no longer small enough for `#[inline]` to inline it there.
    #[inline(always)]
    pub(in crate::scalar::inverted) fn doc(&self) -> Option<DocInfo> {
        let current_doc = self.current_doc?;
        if self.members.is_some() {
            return Some(self.group_doc(current_doc));
        }
        match self.list {
            QueryPosting::Compressed(ref list) => {
                if current_doc.frequency() != 0 {
                    return Some(current_doc);
                }
                let block_idx = self.index >> list.block_shift();
                let block_offset = self.index & list.block_mask();
                // SAFETY: this iterator owns the live state cell and has
                // exclusive logical access while reading the current document frequency.
                let compressed = unsafe { &mut *self.ensure_compressed_block_ptr(list, block_idx) };
                Some(DocInfo::Raw(RawDocInfo {
                    doc_id: current_doc.doc_id() as u32,
                    frequency: compressed.freqs[block_offset],
                }))
            }
            QueryPosting::Singleton(_) | QueryPosting::Plain(_) => Some(current_doc),
        }
    }

    // Out of line, see `group_score`. Same total as the frequency of an
    // eagerly merged union, which orders exact-phrase clauses.
    #[inline(never)]
    fn group_doc(&self, current_doc: DocInfo) -> DocInfo {
        debug_assert!(self.members.is_some(), "`doc` calls this only on a group");
        let frequency = self
            .members
            .as_deref()
            .unwrap_or_default()
            .iter()
            .filter_map(|member| member.doc_at(current_doc.doc_id()))
            .map(|member_doc| member_doc.frequency())
            .sum();
        DocInfo::Raw(RawDocInfo {
            doc_id: current_doc.doc_id() as u32,
            frequency,
        })
    }

    #[cfg(test)]
    pub(super) fn frequency_blocks_decoded(&self) -> usize {
        self.compressed
            .as_ref()
            // SAFETY: the cell is live for self's lifetime and this shared
            // counter read has no concurrently borrowed mutable state.
            .map(|compressed| unsafe { &*compressed.get() }.frequency_blocks_decoded)
            .unwrap_or_default()
    }

    #[cfg(test)]
    pub(super) fn impact_bound_computations(&self) -> usize {
        self.compressed
            .as_ref()
            // SAFETY: the cell is live for self's lifetime and this shared
            // counter read has no concurrently borrowed mutable state.
            .map(|compressed| unsafe { &*compressed.get() }.impact_bound_computations)
            .unwrap_or_default()
    }

    /// The posting's current local document before it is moved into a scorer.
    ///
    /// Cross-partition row-address merging uses this only to derive a
    /// conservative lower bound for lazy source activation. It is not an
    /// exact match decision: visibility and phrase confirmation still happen
    /// in [`WandCursor`].
    pub(in crate::scalar::inverted) fn current_doc_id(&self) -> Option<u64> {
        self.current_doc.map(|doc| doc.doc_id())
    }

    /// The current document, with its frequency, when this cursor is on `doc_id`.
    #[inline]
    fn doc_at(&self, doc_id: u64) -> Option<DocInfo> {
        if self.current_doc_id() == Some(doc_id) {
            self.doc()
        } else {
            None
        }
    }

    /// A group is on the least document any member is on.
    fn refresh_member_doc(&mut self) {
        let doc_id = self
            .members
            .as_deref()
            .unwrap_or_default()
            .iter()
            .filter_map(Self::current_doc_id)
            .min();
        self.current_doc = doc_id.map(|doc_id| {
            DocInfo::Raw(RawDocInfo {
                doc_id: doc_id as u32,
                frequency: 0,
            })
        });
    }

    /// Members that still have postings; an exhausted member bounds nothing.
    fn live_members(&self) -> impl Iterator<Item = &Self> {
        self.members
            .as_deref()
            .unwrap_or_default()
            .iter()
            .filter(|member| member.current_doc.is_some())
    }

    fn refresh_current_doc(&mut self) {
        if self.empty() {
            self.current_doc = None;
            return;
        }

        let current_doc = match self.list {
            QueryPosting::Compressed(ref list) => {
                let block_idx = self.index >> list.block_shift();
                let block_offset = self.index & list.block_mask();
                let compressed =
                    // SAFETY: this iterator owns the live state cell and has exclusive
                    // logical access while searching its prepared doc-ID block.
                    unsafe { &mut *self.ensure_compressed_doc_ids_ptr(list, block_idx) };

                // Frequency decoding is deferred until a scoring or position
                // consumer calls `doc()` / `ensure_compressed_block_ptr`.
                let doc_id = compressed.doc_ids[block_offset];
                let doc = DocInfo::Raw(RawDocInfo {
                    doc_id,
                    frequency: 0,
                });
                Some(doc)
            }
            QueryPosting::Singleton(ref singleton) => Some(DocInfo::Raw(RawDocInfo {
                doc_id: singleton.doc_id,
                frequency: singleton.frequency,
            })),
            QueryPosting::Plain(ref list) => Some(DocInfo::Located(list.doc(self.index))),
        };
        self.current_doc = current_doc;
    }

    pub(super) fn position_cursor(&self) -> Result<PositionCursor<'_>> {
        self.position_cursor_with_seek(None)
    }

    /// Decode this iterator's positions for the posting it is parked on.
    ///
    /// `seek` is used only for this call. A PackedDelta cursor can then skip
    /// the frequency decode when a phrase check already copied the range.
    /// Other codecs ignore `seek` and keep the ordinary decode path.
    pub(super) fn position_cursor_with_seek(
        &self,
        seek: Option<PackedDeltaSeek>,
    ) -> Result<PositionCursor<'_>> {
        #[cfg(test)]
        {
            POSITION_CURSOR_CALLS.with(|calls| calls.set(calls.get() + 1));
        }
        if let Some(members) = &self.members {
            return self.merged_member_position_cursor(members);
        }
        match self.list {
            QueryPosting::Plain(ref list) => {
                let positions = list.positions.as_ref().ok_or_else(|| {
                    Error::index(format!(
                        "positions are missing for token {:?} (token id {}, query position {})",
                        self.token, self.token_id, self.position
                    ))
                })?;
                let start = positions.value_offsets()[self.index] as usize;
                let end = positions.value_offsets()[self.index + 1] as usize;
                Ok(PositionCursor::new(
                    PositionValues::Owned(
                        positions.values().as_primitive::<Int32Type>().values()[start..end]
                            .iter()
                            .map(|value| *value as u32)
                            .collect(),
                    ),
                    self.position,
                ))
            }
            QueryPosting::Compressed(ref list) => {
                match list.positions.as_ref().ok_or_else(|| {
                    Error::index(format!(
                        "positions are missing for token {:?} (token id {}, query position {})",
                        self.token, self.token_id, self.position
                    ))
                })? {
                    CompressedPositionStorage::LegacyPerDoc(positions) => {
                        let positions = positions.value(self.index);
                        let positions = positions.as_binary();
                        let values = if self.memory.is_some() {
                            let mut values = self.recycled_positions();
                            values.values.clear();
                            reserve_vec(
                                &mut values.values,
                                read_num_positions(positions) as usize,
                                self.memory.as_ref(),
                            )?;
                            decompress_positions_into(positions, &mut values.values);
                            PositionValues::Recycled(values)
                        } else {
                            PositionValues::Owned(decompress_positions(positions))
                        };
                        Ok(PositionCursor::new(values, self.position))
                    }
                    CompressedPositionStorage::SharedStream(stream) => {
                        let block_idx = self.index >> list.block_shift();
                        let block_offset = self.index & list.block_mask();
                        let seek = seek
                            .filter(|_| matches!(stream.codec(), PositionStreamCodec::PackedDelta));
                        // A caller-supplied PackedDelta seek needs neither the doc
                        // ids nor the frequencies of the block.
                        let compressed = match seek {
                            Some(_) => {
                                // SAFETY: this iterator owns the live state cell and has
                                // exclusive logical access while seeking with a copied range.
                                unsafe { &mut *self.compressed_state_ptr() }
                            }
                            None => {
                                // SAFETY: this iterator owns the live state cell and has exclusive
                                // logical access while preparing positions for the current block.
                                unsafe { &mut *self.ensure_compressed_block_ptr(list, block_idx) }
                            }
                        };
                        self.decode_shared_position_stream(
                            stream,
                            compressed,
                            block_idx,
                            block_offset,
                            seek,
                        )
                    }
                }
            }
            QueryPosting::Singleton(ref singleton) => {
                match singleton.positions.as_ref().ok_or_else(|| {
                    Error::index(format!(
                        "positions are missing for token {:?} (token id {}, query position {})",
                        self.token, self.token_id, self.position
                    ))
                })? {
                    CompressedPositionStorage::LegacyPerDoc(positions) => {
                        let positions = positions.value(self.index);
                        let positions = positions.as_binary();
                        let values = if self.memory.is_some() {
                            let mut values = self.recycled_positions();
                            values.values.clear();
                            reserve_vec(
                                &mut values.values,
                                read_num_positions(positions) as usize,
                                self.memory.as_ref(),
                            )?;
                            decompress_positions_into(positions, &mut values.values);
                            PositionValues::Recycled(values)
                        } else {
                            PositionValues::Owned(decompress_positions(positions))
                        };
                        Ok(PositionCursor::new(values, self.position))
                    }
                    CompressedPositionStorage::SharedStream(stream) => {
                        let seek = seek
                            .filter(|_| matches!(stream.codec(), PositionStreamCodec::PackedDelta));
                        // SAFETY: SharedStream singletons always initialize
                        // `self.compressed` with `CompressedState::new_singleton`
                        // (`doc_ids = [doc_id]`, `freqs = [freq]`, `frequency_block_idx = Some(0)`).
                        let compressed = unsafe { &mut *self.compressed_state_ptr() };
                        self.decode_shared_position_stream(stream, compressed, 0, 0, seek)
                    }
                }
            }
        }
    }

    fn decode_shared_position_stream(
        &self,
        stream: &crate::scalar::inverted::SharedPositionStream,
        compressed: &mut CompressedState,
        block_idx: usize,
        block_offset: usize,
        seek: Option<PackedDeltaSeek>,
    ) -> Result<PositionCursor<'_>> {
        match stream.codec() {
            PositionStreamCodec::PackedDelta => {
                // Seekable layout: decode only the candidate doc's
                // positions. Per-block seek state resets when the
                // block cursor moves; the group header index and
                // varint tail fill in lazily as candidates touch
                // them.
                reset_packed_delta_position_block(compressed, block_idx, self.memory.as_ref())?;
                let (delta_start, delta_end) = match seek {
                    Some(seek) => {
                        compressed.position_total_deltas = seek.total_deltas;
                        (seek.delta_start, seek.delta_end)
                    }
                    None => {
                        // A previous seek may have set up this
                        // block without its offsets.
                        if compressed.position_offsets.is_empty() {
                            fill_position_offsets(compressed, self.memory.as_ref())?;
                        }
                        (
                            compressed.position_offsets[block_offset],
                            compressed.position_offsets[block_offset + 1],
                        )
                    }
                };
                let mut values = self.recycled_positions();
                if compressed.position_unpacked_group.is_none() {
                    reserve_bytes(self.memory.as_ref(), size_of::<[u32; BLOCK_SIZE]>())?;
                }
                seek_packed_doc_positions(
                    stream.block(block_idx),
                    compressed.position_total_deltas,
                    delta_start..delta_end,
                    &mut compressed.position_group_offsets,
                    compressed
                        .position_unpacked_group
                        .get_or_insert_with(|| Box::new([0; BLOCK_SIZE])),
                    &mut compressed.position_unpacked_group_idx,
                    &mut compressed.position_tail,
                    &mut values.values,
                    self.memory.as_ref(),
                )
                .map_err(|error| match error {
                    Error::External { .. } => error,
                    other => Error::index(format!(
                        "failed to decode positions for token {:?} (token id {}, query position {}) at posting index {}: {other}",
                        self.token, self.token_id, self.position, self.index
                    )),
                })?;
                Ok(PositionCursor::new(
                    PositionValues::Recycled(values),
                    self.position,
                ))
            }
            PositionStreamCodec::VarintDocDelta => {
                if compressed.position_block_idx != Some(block_idx) {
                    compressed.position_values.clear();
                    if self.memory.is_some() {
                        let count = compressed.freqs.iter().map(|&freq| freq as usize).sum();
                        reserve_vec(&mut compressed.position_values, count, self.memory.as_ref())?;
                    }
                    decode_position_stream_block(
                        stream.block(block_idx),
                        compressed.freqs.as_slice(),
                        stream.codec(),
                        &mut compressed.position_values,
                    )
                    .map_err(|error| {
                        Error::index(format!(
                            "failed to decode positions for token {:?} (token id {}, query position {}) in block {block_idx}: {error}",
                            self.token, self.token_id, self.position
                        ))
                    })?;
                    fill_position_offsets(compressed, self.memory.as_ref())?;
                    compressed.position_block_idx = Some(block_idx);
                }
                let start = compressed.position_offsets[block_offset];
                let end = compressed.position_offsets[block_offset + 1];
                let mut values = self.recycled_positions();
                values.values.clear();
                reserve_vec(&mut values.values, end - start, self.memory.as_ref())?;
                values
                    .values
                    .extend_from_slice(&compressed.position_values[start..end]);
                Ok(PositionCursor::new(
                    PositionValues::Recycled(values),
                    self.position,
                ))
            }
        }
    }

    pub(in crate::scalar::inverted) fn append_current_positions(
        &self,
        positions: &mut Vec<u32>,
        memory: &MemoryReservation,
    ) -> Result<()> {
        let cursor = self.position_cursor()?;
        reserve_vec(positions, cursor.len(), Some(memory))?;
        positions.extend_from_slice(cursor.positions.as_slice());
        Ok(())
    }

    fn recycled_positions(&self) -> RecycledPositionValues<'_> {
        RecycledPositionValues {
            values: self
                .position_scratch
                .borrow_mut()
                .take()
                .unwrap_or_default(),
            scratch: &self.position_scratch,
            memory: self.memory.as_ref(),
        }
    }

    /// Positions of every member on the current document, merged and sorted
    /// with duplicates kept: an identifier and its first subword at one
    /// document position both report it, exactly as an eager union does.
    fn merged_member_position_cursor(&self, members: &[Self]) -> Result<PositionCursor<'_>> {
        let mut values = self.recycled_positions();
        values.values.clear();
        if let Some(doc_id) = self.current_doc_id() {
            for member in members {
                if member.current_doc_id() == Some(doc_id) {
                    let cursor = member.position_cursor()?;
                    reserve_vec(&mut values.values, cursor.len(), self.memory.as_ref())?;
                    values.values.extend_from_slice(cursor.positions.as_slice());
                }
            }
        }
        values.values.sort_unstable();
        Ok(PositionCursor::new(
            PositionValues::Recycled(values),
            self.position,
        ))
    }

    // move to the next doc id that is greater than or equal to least_id
    pub(in crate::scalar::inverted) fn next(&mut self, least_id: u64) {
        if let Some(members) = self.members.as_deref_mut() {
            for member in members {
                if member
                    .current_doc_id()
                    .is_some_and(|doc_id| doc_id < least_id)
                {
                    member.next(least_id);
                }
            }
            self.refresh_member_doc();
            return;
        }
        match self.list {
            QueryPosting::Compressed(ref list) => {
                debug_assert!(least_id <= u32::MAX as u64);
                let least_id = least_id as u32;
                let shift = list.block_shift();
                let block_idx = self.block_idx_for_doc(list, self.index >> shift, least_id);
                self.index = self.index.max(block_idx << shift);
                let length = list.length as usize;
                while self.index < length {
                    let block_idx = self.index >> shift;
                    let block_offset = self.index & list.block_mask();
                    // Decode only doc IDs during block search and use SIMD
                    // `find_next_geq_in_block`; frequency decoding stays lazy
                    // until `doc()` is called, avoiding wasted PFOR work on
                    // MustNot / miss advances.
                    let compressed =
                        // SAFETY: this iterator owns the live state cell and has exclusive
                        // logical access while searching its prepared doc-ID block.
                        unsafe { &mut *self.ensure_compressed_doc_ids_ptr(list, block_idx) };
                    let new_offset =
                        find_next_geq_in_block(&compressed.doc_ids, block_offset, least_id);
                    if new_offset < compressed.doc_ids.len() {
                        self.index = (block_idx << shift) + new_offset;
                        self.block_idx = block_idx;
                        let frequency = if compressed.frequency_block_idx == Some(block_idx) {
                            compressed.freqs[new_offset]
                        } else {
                            0
                        };
                        self.current_doc = Some(DocInfo::Raw(RawDocInfo {
                            doc_id: compressed.doc_ids[new_offset],
                            frequency,
                        }));
                        return;
                    }
                    if block_idx + 1 >= list.blocks.len() {
                        self.index = length;
                        self.block_idx = self.index >> shift;
                        self.current_doc = None;
                        break;
                    }
                    self.index = (block_idx + 1) << shift;
                }
                self.block_idx = self.index >> shift;
                self.current_doc = None;
            }
            QueryPosting::Singleton(ref singleton) => {
                if self.index == 0 && u64::from(singleton.doc_id) >= least_id {
                    self.block_idx = 0;
                    self.current_doc = Some(DocInfo::Raw(RawDocInfo {
                        doc_id: singleton.doc_id,
                        frequency: singleton.frequency,
                    }));
                } else {
                    self.index = 1;
                    self.block_idx = 0;
                    self.current_doc = None;
                }
            }
            QueryPosting::Plain(ref list) => {
                self.index += list.row_ids[self.index..].partition_point(|&id| id < least_id);
                self.current_doc = (!self.empty()).then(|| DocInfo::Located(list.doc(self.index)));
            }
        }
    }

    /// Move to the next document without materializing its frequency. AND
    /// intersection uses this until a document survives every required list.
    pub(super) fn next_doc_id(&mut self, least_id: u64, is_vectorized_search_enabled: bool) {
        if let Some(members) = self.members.as_deref_mut() {
            if self.has_non_essential_members
                && let Some(split) = self.member_split.as_deref()
            {
                let doc_id = Self::next_essential_doc_id(
                    members,
                    split,
                    &mut self.has_non_essential_members,
                    least_id,
                    is_vectorized_search_enabled,
                );
                self.current_doc = doc_id.map(|doc_id| {
                    DocInfo::Raw(RawDocInfo {
                        doc_id: doc_id as u32,
                        frequency: 0,
                    })
                });
                return;
            }
            for member in members {
                if member
                    .current_doc_id()
                    .is_some_and(|doc_id| doc_id < least_id)
                {
                    member.next_doc_id(least_id, is_vectorized_search_enabled);
                }
            }
            self.refresh_member_doc();
            return;
        }
        match self.list {
            QueryPosting::Compressed(ref list) => {
                debug_assert!(least_id <= u32::MAX as u64);
                let least_id = least_id as u32;
                let shift = list.block_shift();
                let block_idx = self.block_idx_for_doc(list, self.index >> shift, least_id);
                self.index = self.index.max(block_idx << shift);
                let length = list.length as usize;
                while self.index < length {
                    let block_idx = self.index >> shift;
                    let block_offset = self.index & list.block_mask();
                    let compressed =
                        // SAFETY: this iterator owns the live state cell and has exclusive
                        // logical access while searching its prepared doc-ID block.
                        unsafe { &mut *self.ensure_compressed_doc_ids_ptr(list, block_idx) };
                    let new_offset = if is_vectorized_search_enabled {
                        find_next_geq_in_block(&compressed.doc_ids, block_offset, least_id)
                    } else {
                        block_offset
                            + compressed.doc_ids[block_offset..]
                                .partition_point(|&doc_id| doc_id < least_id)
                    };
                    if new_offset < compressed.doc_ids.len() {
                        self.index = (block_idx << shift) + new_offset;
                        self.block_idx = block_idx;
                        // Frequencies stay lazy, but once this block's stream is
                        // decoded every later candidate in it can carry its
                        // frequency for free instead of re-materializing in `doc`.
                        let frequency = if compressed.frequency_block_idx == Some(block_idx) {
                            compressed.freqs[new_offset]
                        } else {
                            0
                        };
                        self.current_doc = Some(DocInfo::Raw(RawDocInfo {
                            doc_id: compressed.doc_ids[new_offset],
                            frequency,
                        }));
                        return;
                    }
                    if block_idx + 1 >= list.blocks.len() {
                        self.index = length;
                        self.block_idx = self.index >> shift;
                        self.current_doc = None;
                        break;
                    }
                    self.index = (block_idx + 1) << shift;
                }
                self.block_idx = self.index >> shift;
                self.current_doc = None;
            }
            QueryPosting::Singleton(ref singleton) => {
                if self.index == 0 && u64::from(singleton.doc_id) >= least_id {
                    self.block_idx = 0;
                    self.current_doc = Some(DocInfo::Raw(RawDocInfo {
                        doc_id: singleton.doc_id,
                        frequency: singleton.frequency,
                    }));
                } else {
                    self.index = 1;
                    self.block_idx = 0;
                    self.current_doc = None;
                }
            }
            QueryPosting::Plain(ref list) => {
                self.index += list.row_ids[self.index..].partition_point(|&id| id < least_id);
                self.current_doc = (!self.empty()).then(|| DocInfo::Located(list.doc(self.index)));
            }
        }
    }

    pub(super) fn shallow_next(&mut self, least_id: u64) {
        if self.members.is_some() {
            self.group_shallow_next(least_id);
            return;
        }
        match self.list {
            QueryPosting::Compressed(ref list) => {
                debug_assert!(least_id <= u32::MAX as u64);
                let least_id = least_id as u32;
                self.block_idx = self.block_idx_for_doc(list, self.block_idx, least_id);
            }
            QueryPosting::Singleton(_) | QueryPosting::Plain(_) => {
                // Singletons have only block 0; plain lists have no blocks.
            }
        }
    }

    // Out of line, see `group_score`.
    #[inline(never)]
    fn group_shallow_next(&mut self, least_id: u64) {
        debug_assert!(
            self.members.is_some(),
            "`shallow_next` calls this only on a group"
        );
        for member in self.members.as_deref_mut().unwrap_or_default() {
            member.shallow_next(least_id);
        }
    }

    /// Anchored level0 impact bound of the current block: (doc_up_to, max_score),
    /// memoized until the block cursor moves. Malformed entries degrade to
    /// (u32::MAX, INFINITY), which keeps pruning safe by making the block look
    /// unskippable.
    #[inline]
    fn impact_level0<S: Scorer + ?Sized>(
        &self,
        impacts: &ImpactSkipData,
        scorer: &S,
    ) -> (u32, f32) {
        // SAFETY: the compressed variant owns this state cell. The cache
        // mutation is exclusive for this call and no state reference escapes.
        let compressed = unsafe { &mut *self.compressed_state_ptr() };
        if let Some((block_idx, doc_up_to, score)) = compressed.level0_cache
            && block_idx == self.block_idx
        {
            return (doc_up_to, score);
        }
        let doc_up_to = impacts.level0_doc_up_to(self.block_idx).unwrap_or(u32::MAX);
        let score = impacts.level0_score_cached(
            self.block_idx,
            self.query_weight,
            scorer,
            &mut compressed.block_max_window.impact_score_cache,
        );
        #[cfg(test)]
        {
            compressed.impact_bound_computations += 1;
        }
        compressed.level0_cache = Some((self.block_idx, doc_up_to, score));
        (doc_up_to, score)
    }

    /// Anchored level1 impact bound of the group holding the current block,
    /// memoized until the cursor crosses a group boundary.
    #[inline]
    fn impact_level1<S: Scorer + ?Sized>(
        &self,
        impacts: &ImpactSkipData,
        scorer: &S,
    ) -> (u32, f32) {
        let group_idx = self.block_idx / IMPACT_LEVEL1_BLOCKS;
        // SAFETY: the compressed variant owns this state cell. The cache
        // mutation is exclusive for this call and no state reference escapes.
        let compressed = unsafe { &mut *self.compressed_state_ptr() };
        if let Some((cached_group_idx, doc_up_to, score)) = compressed.level1_cache
            && cached_group_idx == group_idx
        {
            return (doc_up_to, score);
        }
        let doc_up_to = impacts.level1_doc_up_to(group_idx).unwrap_or(u32::MAX);
        let score = impacts.level1_score_cached(
            group_idx,
            self.query_weight,
            scorer,
            &mut compressed.block_max_window.impact_score_cache,
        );
        #[cfg(test)]
        {
            compressed.impact_bound_computations += 1;
        }
        compressed.level1_cache = Some((group_idx, doc_up_to, score));
        (doc_up_to, score)
    }

    #[inline]
    pub(super) fn block_max_score<S: Scorer + ?Sized>(&self, scorer: &S) -> f32 {
        // A group's score is the sum of its members' scores on the document,
        // so the sum of their bounds over the same window bounds it; the
        // maximum would not. A member already past the group's window has no
        // document in it and adds nothing.
        if self.members.is_some() {
            return self.group_block_max_score(scorer);
        }
        match self.list {
            QueryPosting::Compressed(ref list) => {
                if self.has_grouped_terms() && list.block_size == MAX_POSTING_BLOCK_SIZE {
                    return self.approximate_upper_bound;
                }
                if let Some(impacts) = list.impacts.as_ref() {
                    return self.impact_level0(impacts, scorer).1;
                }
                if self.use_scorer_upper_bound {
                    return scorer_upper_bound(self.query_weight, scorer);
                }
                if list.block_size == MAX_POSTING_BLOCK_SIZE {
                    return scorer_upper_bound(self.query_weight, scorer);
                }
                list.block_max_score(self.block_idx)
            }
            QueryPosting::Singleton(ref singleton) => {
                if self.has_grouped_terms() && singleton.block_size == MAX_POSTING_BLOCK_SIZE {
                    return self.approximate_upper_bound;
                }
                if let Some(score) = singleton.impact_score(self.query_weight, scorer) {
                    return score;
                }
                if self.use_scorer_upper_bound || singleton.block_size == MAX_POSTING_BLOCK_SIZE {
                    return scorer_upper_bound(self.query_weight, scorer);
                }
                singleton.max_score
            }
            QueryPosting::Plain(_) if self.use_scorer_upper_bound => {
                scorer_upper_bound(self.query_weight, scorer)
            }
            QueryPosting::Plain(_) => self.approximate_upper_bound,
        }
    }

    // Out of line, see `group_score`.
    #[inline(never)]
    fn group_block_max_score<S: Scorer + ?Sized>(&self, scorer: &S) -> f32 {
        let window_end = self.block_end_doc();
        conservative_score_sum(
            self.live_members()
                .filter(|member| {
                    member
                        .current_doc_id()
                        .is_some_and(|doc_id| doc_id <= window_end)
                })
                .map(|member| member.block_max_score(scorer)),
        )
    }

    /// Bound of this clause's score on `doc_id`, the document it is on. A group
    /// counts only its members on that document, each with the bound of the
    /// block that holds it: a member past the document scores nothing there,
    /// whatever its block bound.
    #[inline]
    pub(super) fn doc_max_score<S: Scorer + ?Sized>(&self, doc_id: u64, scorer: &S) -> f32 {
        if self.members.is_some() {
            return conservative_score_sum(
                self.live_members()
                    .filter(|member| member.current_doc_id() == Some(doc_id))
                    .map(|member| member.block_max_score(scorer)),
            );
        }
        self.block_max_score(scorer)
    }

    /// Tight max-score bound over `[current block, up_to]`. The common case —
    /// a window ending inside the current block — answers from the anchored
    /// level0 memo; wider windows fall back to the sliding block-max deque,
    /// which scores each block once as it slides forward.
    #[inline]
    pub(super) fn block_max_score_up_to_with_stats<S: Scorer + ?Sized>(
        &self,
        up_to: u64,
        scorer: &S,
    ) -> BlockMaxScore {
        if self.members.is_some() {
            #[cfg(test)]
            let mut blocks_scanned = 0;
            let members_in_window = self.live_members().filter(|member| {
                member
                    .current_doc_id()
                    .is_some_and(|doc_id| doc_id <= up_to)
            });
            let score = conservative_score_sum(members_in_window.map(|member| {
                let bound = member.block_max_score_up_to_with_stats(up_to, scorer);
                #[cfg(test)]
                {
                    blocks_scanned += bound.blocks_scanned;
                }
                bound.score
            }));
            return BlockMaxScore {
                score,
                #[cfg(test)]
                blocks_scanned,
            };
        }
        match self.list {
            QueryPosting::Compressed(ref list) => {
                if self.has_grouped_terms() && list.block_size == MAX_POSTING_BLOCK_SIZE {
                    return BlockMaxScore {
                        score: self.approximate_upper_bound,
                        #[cfg(test)]
                        blocks_scanned: 0,
                    };
                }
                if let Some(impacts) = list.impacts.as_ref() {
                    let (level0_up_to, level0_score) = self.impact_level0(impacts, scorer);
                    if up_to <= u64::from(level0_up_to) {
                        return BlockMaxScore {
                            score: level0_score,
                            #[cfg(test)]
                            blocks_scanned: 0,
                        };
                    }
                }
                if self.use_scorer_upper_bound {
                    return BlockMaxScore {
                        score: scorer_upper_bound(self.query_weight, scorer),
                        #[cfg(test)]
                        blocks_scanned: 0,
                    };
                }
                // SAFETY: the compressed variant owns this state cell. The cache
                // mutation is exclusive for this call and no state reference escapes.
                let compressed = unsafe { &mut *self.compressed_state_ptr() };
                compressed.block_max_window.max_score_up_to(
                    list,
                    self.block_idx,
                    up_to,
                    self.query_weight,
                    scorer,
                )
            }
            QueryPosting::Singleton(ref singleton) => {
                let score = if self.has_grouped_terms()
                    && singleton.block_size == MAX_POSTING_BLOCK_SIZE
                {
                    self.approximate_upper_bound
                } else if let Some(impact_score) = singleton.impact_score(self.query_weight, scorer)
                {
                    impact_score
                } else if self.use_scorer_upper_bound {
                    scorer_upper_bound(self.query_weight, scorer)
                } else if self.block_idx >= 1 || u64::from(singleton.doc_id) > up_to {
                    0.0
                } else if singleton.block_size == MAX_POSTING_BLOCK_SIZE {
                    scorer_upper_bound(self.query_weight, scorer)
                } else {
                    singleton.max_score
                };
                BlockMaxScore {
                    score,
                    #[cfg(test)]
                    blocks_scanned: 0,
                }
            }
            QueryPosting::Plain(_) => BlockMaxScore {
                score: if self.use_scorer_upper_bound {
                    scorer_upper_bound(self.query_weight, scorer)
                } else {
                    self.approximate_upper_bound
                },
                #[cfg(test)]
                blocks_scanned: 0,
            },
        }
    }

    pub(super) fn window_max_score<S: Scorer + ?Sized>(
        &self,
        up_to: Option<u64>,
        scorer: &S,
    ) -> f32 {
        if let Some(up_to) = up_to
            && matches!(
                self.list,
                QueryPosting::Compressed(_) | QueryPosting::Singleton(_)
            )
        {
            // The window end can come from other postings' block ends, so it can
            // cover several of this posting's blocks; bound all of them,
            // impacts or not.
            return self.block_max_score_up_to_with_stats(up_to, scorer).score;
        }
        self.block_max_score(scorer)
    }

    #[inline]
    pub(super) fn is_compressed(&self) -> bool {
        matches!(
            self.list,
            QueryPosting::Compressed(_) | QueryPosting::Singleton(_)
        )
    }

    #[inline]
    pub(super) fn has_next_compressed_block(&self) -> bool {
        if self.members.is_some() {
            return self.live_members().any(Self::has_next_compressed_block);
        }
        match self.list {
            QueryPosting::Compressed(ref list) => self.block_idx + 1 < list.blocks.len(),
            QueryPosting::Singleton(_) | QueryPosting::Plain(_) => false,
        }
    }

    pub(super) fn block_first_doc(&self) -> Option<u64> {
        if self.members.is_some() {
            return self.live_members().filter_map(Self::block_first_doc).min();
        }
        match self.list {
            QueryPosting::Compressed(ref list) => {
                Some(list.block_least_doc_id(self.block_idx) as u64)
            }
            QueryPosting::Singleton(ref singleton) => Some(u64::from(singleton.doc_id)),
            QueryPosting::Plain(ref plain) => plain.row_ids.get(self.index).copied(),
        }
    }

    #[inline]
    pub(super) fn next_block_first_doc(&self) -> Option<u64> {
        // The earliest member block boundary ends the window, so no window
        // spans two blocks of any member.
        if self.members.is_some() {
            return self.group_next_block_first_doc();
        }
        match self.list {
            QueryPosting::Compressed(ref list) => {
                if self.block_idx + 1 >= list.blocks.len() {
                    return None;
                }
                Some(list.block_least_doc_id(self.block_idx + 1) as u64)
            }
            // Singletons have only one block; plain lists have one score bound.
            QueryPosting::Singleton(_) | QueryPosting::Plain(_) => None,
        }
    }

    // Out of line, see `group_score`.
    #[inline(never)]
    fn group_next_block_first_doc(&self) -> Option<u64> {
        self.live_members()
            .filter_map(Self::next_block_first_doc)
            .min()
    }

    #[cfg(test)]
    pub(super) fn validate_modern_doc_ids(&self, num_docs: usize) -> Result<()> {
        validate_modern_query_posting_doc_ids(&self.list, &self.token, num_docs)
    }
}

/// Reusable validator for modern dense-DocId boundaries across many posting
/// lists (e.g., packed prewarm groups), avoiding per-token buffer allocation
/// and avoiding constructing full `PostingList` views or `ImpactSkipData`.
pub(in crate::scalar::inverted) struct ModernPostingValidator {
    state: CompressedState,
}

impl ModernPostingValidator {
    pub(in crate::scalar::inverted) fn new(block_size: usize) -> Self {
        Self {
            state: CompressedState::new(block_size),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::scalar::inverted) fn validate_compressed(
        &mut self,
        last_block: Option<&[u8]>,
        block_count: usize,
        length: u32,
        posting_tail_codec: crate::scalar::inverted::PostingTailCodec,
        block_size: usize,
        token: &str,
        num_docs: usize,
    ) -> Result<()> {
        if length == 0 {
            return Ok(());
        }
        let last_block_idx = block_count.checked_sub(1).ok_or_else(|| {
            Error::index(format!(
                "modern FTS posting for token {token:?} has length {length} but no blocks"
            ))
        })?;
        let last_block = last_block.ok_or_else(|| {
            Error::index(format!(
                "modern FTS posting for token {token:?} has length {length} but no blocks"
            ))
        })?;
        self.state.decompress_doc_ids(
            last_block,
            last_block_idx,
            block_count,
            length,
            posting_tail_codec,
            block_size,
        );
        let max_doc_id = self.state.doc_ids.last().copied().ok_or_else(|| {
            Error::index(format!(
                "modern FTS posting for token {token:?} has an empty final block"
            ))
        })?;
        if max_doc_id as usize >= num_docs {
            return Err(Error::index(format!(
                "modern FTS posting for token {token:?} contains DocId {max_doc_id}, outside [0, {num_docs})"
            )));
        }
        Ok(())
    }
}

/// Validate the dense-DocId boundary for a crate-private [`QueryPosting`],
/// avoiding Arrow reconstruction for canonical [`QueryPosting::Singleton`].
pub(in crate::scalar::inverted) fn validate_modern_query_posting_doc_ids(
    posting: &QueryPosting,
    token: &str,
    num_docs: usize,
) -> Result<()> {
    match posting {
        QueryPosting::Singleton(singleton) => {
            if singleton.doc_id as usize >= num_docs {
                return Err(Error::index(format!(
                    "modern FTS posting for token {token:?} contains DocId {}, outside [0, {num_docs})",
                    singleton.doc_id
                )));
            }
            Ok(())
        }
        QueryPosting::Compressed(list) => {
            if list.length == 0 {
                return Ok(());
            }
            let last_block = list
                .blocks
                .len()
                .checked_sub(1)
                .map(|idx| list.blocks.value(idx));
            let mut validator = ModernPostingValidator::new(list.block_size);
            validator.validate_compressed(
                last_block,
                list.blocks.len(),
                list.length,
                list.posting_tail_codec,
                list.block_size,
                token,
                num_docs,
            )
        }
        QueryPosting::Plain(_) => Err(Error::index(format!(
            "modern FTS posting for token {token:?} uses a legacy row-address layout"
        ))),
    }
}

/// Validate the dense-DocId boundary before any document-length lookup.
/// Modern postings are sorted, so decoding only the final physical block is
/// sufficient to validate their maximum DocId.
pub(in crate::scalar::inverted) fn validate_modern_posting_doc_ids(
    posting: &PostingList,
    token: &str,
    num_docs: usize,
) -> Result<()> {
    let PostingList::Compressed(list) = posting else {
        return Err(Error::index(format!(
            "modern FTS posting for token {token:?} uses a legacy row-address layout"
        )));
    };
    if list.length == 0 {
        return Ok(());
    }
    let last_block = list
        .blocks
        .len()
        .checked_sub(1)
        .map(|idx| list.blocks.value(idx));
    let mut validator = ModernPostingValidator::new(list.block_size);
    validator.validate_compressed(
        last_block,
        list.blocks.len(),
        list.length,
        list.posting_tail_codec,
        list.block_size,
        token,
        num_docs,
    )
}

#[cfg(test)]
thread_local! {
    static POSITION_CURSOR_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(super) fn take_position_cursor_calls() -> usize {
    POSITION_CURSOR_CALLS.with(|calls| calls.replace(0))
}

#[derive(Debug)]
pub(super) struct RecycledPositionValues<'a> {
    values: Vec<u32>,
    scratch: &'a RefCell<Option<Vec<u32>>>,
    memory: Option<&'a MemoryReservation>,
}

impl RecycledPositionValues<'_> {
    fn as_slice(&self) -> &[u32] {
        &self.values
    }
}

impl Drop for RecycledPositionValues<'_> {
    fn drop(&mut self) {
        let values = std::mem::take(&mut self.values);
        let mut scratch = self.scratch.borrow_mut();
        if scratch.is_none() {
            *scratch = Some(values);
        } else if let Some(memory) = self.memory {
            let bytes = values.capacity() * size_of::<u32>();
            drop(values);
            memory.shrink(bytes);
        }
    }
}

#[derive(Debug)]
pub(super) enum PositionValues<'a> {
    Recycled(RecycledPositionValues<'a>),
    Owned(Vec<u32>),
}

impl<'a> PositionValues<'a> {
    pub(super) fn as_slice(&self) -> &[u32] {
        match self {
            Self::Recycled(values) => values.as_slice(),
            Self::Owned(values) => values.as_slice(),
        }
    }

    fn len(&self) -> usize {
        self.as_slice().len()
    }
}

#[derive(Debug)]
pub(super) struct PositionCursor<'a> {
    pub(super) positions: PositionValues<'a>,
    pub position_in_query: u32,
    index: usize,
}

impl<'a> PositionCursor<'a> {
    pub(super) fn new(positions: PositionValues<'a>, position_in_query: u32) -> Self {
        Self {
            positions,
            position_in_query,
            index: 0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.positions.len()
    }

    pub(super) fn relative_position(&self) -> Option<i64> {
        self.positions
            .as_slice()
            .get(self.index)
            .map(|position| i64::from(*position) - i64::from(self.position_in_query))
    }

    /// Advance to the first position at or above `target` and return it, or
    /// `None` once the cursor is exhausted.
    ///
    /// `target` must be non-decreasing across calls: the search is confined to
    /// the not-yet-consumed suffix, so the cursor never rewinds and a returned
    /// position is never below `target`. When the cursor already sits past
    /// `target` the search is skipped entirely.
    pub(super) fn advance_to_at_least(&mut self, target: u32) -> Option<u32> {
        if self.index >= self.len() {
            return None;
        }
        let values = self.positions.as_slice();
        // The cursor has reached `target`, or is already past it. Every earlier
        // position is below the previous target and hence below this one, so the
        // insertion point has not moved: no search is needed, and the current
        // position is either the match or the bound the caller wants.
        if values[self.index] >= target {
            return Some(values[self.index]);
        }
        // Targets only grow, so the next position is a frequent answer. Check it
        // before paying for a search: a suffix binary search costs a dependent
        // load per level and its landmarks move as `index` advances, which is
        // what makes interleaved lists slow. On a mismatch here the cursor ends
        // up one position short of the target on every step.
        if let Some(next) = values
            .get(self.index + 1)
            .copied()
            .filter(|&next| next >= target)
        {
            self.index += 1;
            return Some(next);
        }
        self.index += values[self.index..].partition_point(|&pos| pos < target);
        values.get(self.index).copied()
    }

    pub(super) fn advance_to_relative(&mut self, least_relative_pos: i64) {
        if self.index >= self.len() {
            return;
        }
        let least_pos = least_relative_pos + i64::from(self.position_in_query);
        let values = self.positions.as_slice();
        self.index += values[self.index..].partition_point(|&pos| i64::from(pos) < least_pos);
    }
}
