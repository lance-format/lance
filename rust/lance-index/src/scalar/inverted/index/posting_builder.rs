// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use smallvec::SmallVec;

use super::super::encoding::{
    decode_full_posting_block, decode_position_stream_deltas_into, decode_varint_u32,
};
use super::*;

/// Inline capacity, in encoded bytes, of a posting list's unflushed tail.
///
/// Most distinct tokens of a real corpus occur in only a few documents, and
/// 16 bytes hold their first three or four varint-encoded postings, so those
/// tokens never allocate a tail buffer.
const INLINE_TAIL_BYTES: usize = 16;

/// Builds the posting list of one token during indexing.
///
/// A partition holds one builder per distinct token and real corpora reach
/// tens of millions of distinct tokens, so the size of this struct and the
/// allocations every token pays dominate index-build memory. Postings that
/// have not filled a block yet are kept as a varint byte stream that starts
/// inline, and the state that only lists with full blocks or positions need
/// lives behind one lazily allocated box.
#[derive(Debug)]
pub struct PostingListBuilder {
    // Varint pairs of (doc id delta, frequency) for the postings that have not
    // filled a block yet. Deltas wrap, so any doc id order round-trips.
    pub(super) tail: SmallVec<[u8; INLINE_TAIL_BYTES]>,
    pub(super) overflow: Option<Box<PostingListOverflow>>,
    // Base of the next doc id delta: the last doc id in `tail`, or 0 while
    // `tail` is empty.
    pub(super) last_tail_doc_id: u32,
    // A tail that reaches `block_size` postings is flushed right away, so the
    // count stays below 256.
    pub(super) tail_len: u8,
    pub(super) with_positions: bool,
    pub(super) posting_tail_codec: PostingTailCodec,
    pub(super) block_size_log2: u8,
}

// There is one builder per distinct token of a partition; keep it small.
const _: () = assert!(std::mem::size_of::<PostingListBuilder>() <= 40);

/// Builder state that only posting lists with full blocks or positions need.
#[derive(Debug, Default)]
pub(super) struct PostingListOverflow {
    // Positions of the postings in `tail` and of the open document; only
    // lists with positions use them.
    pub(super) tail_positions: PositionBlockBuilder,
    pub(super) open_doc: Option<OpenDoc>,
    // Every token of a positional build allocates this box on its first
    // posting, but most tokens never fill a block, so block storage is boxed
    // separately.
    pub(super) full_blocks: Option<Box<FullBlocks>>,
}

// Every distinct token of a positional build allocates one; keep it small.
const _: () = assert!(std::mem::size_of::<PostingListOverflow>() <= 80);

/// The encoded full blocks of a posting list that reached `block_size`
/// postings.
#[derive(Debug, Default)]
pub(super) struct FullBlocks {
    pub(super) encoded_blocks: EncodedBlocks,
    pub(super) encoded_position_blocks: EncodedPositionBlocks,
    pub(super) max_block_scratch_bytes: u64,
}

/// Reusable scratch buffers shared across tokens during [`InnerBuilder::merge_from`].
#[derive(Default)]
pub(in super::super) struct PostingMergeScratch {
    doc_ids: Vec<u32>,
    frequencies: Vec<u32>,
    flush_doc_ids: Vec<u32>,
    flush_frequencies: Vec<u32>,
    deltas: Vec<u32>,
}

fn block_position_scratch_bytes(frequencies: &[u32]) -> Result<u64> {
    let positions: u64 = frequencies.iter().map(|&value| u64::from(value)).sum();
    let largest = u64::from(frequencies.iter().copied().max().unwrap_or(0));
    positions
        .checked_mul(3)
        .and_then(|positions| positions.checked_add(largest))
        .and_then(|positions| positions.checked_mul(4))
        .ok_or_else(|| Error::invalid_input("FTS merge position scratch size overflow"))
}

/// A document whose positions are still streaming in through
/// [`PostingListBuilder::add_occurrence`].
#[derive(Debug, Clone, Copy)]
pub(super) struct OpenDoc {
    doc_id: u32,
    frequency: u32,
    last_position: u32,
}

/// Decodes `remaining` (doc id, frequency) pairs from a builder tail.
struct TailEntries<'a> {
    bytes: &'a [u8],
    offset: usize,
    doc_id: u32,
    remaining: usize,
}

impl<'a> TailEntries<'a> {
    fn new(bytes: &'a [u8], len: usize) -> Self {
        Self {
            bytes,
            offset: 0,
            doc_id: 0,
            remaining: len,
        }
    }
}

impl Iterator for TailEntries<'_> {
    type Item = (u32, u32);

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let delta = decode_varint_u32(self.bytes, &mut self.offset)
            .expect("posting list tail is encoded by the builder");
        let frequency = decode_varint_u32(self.bytes, &mut self.offset)
            .expect("posting list tail is encoded by the builder");
        self.doc_id = self.doc_id.wrapping_add(delta);
        Some((self.doc_id, frequency))
    }
}

fn push_varint(dst: &mut SmallVec<[u8; INLINE_TAIL_BYTES]>, mut value: u32) {
    while value >= 0x80 {
        dst.push((value as u8) | 0x80);
        value >>= 7;
    }
    dst.push(value as u8);
}

#[inline]
fn varint_len(mut value: u32) -> usize {
    let mut len = 1usize;
    while value >= 0x80 {
        value >>= 7;
        len += 1;
    }
    len
}

/// Exact worst-case heap byte growth when appending `added` bytes to a
/// `SmallVec<[u8; INLINE_TAIL_BYTES]>`.
fn smallvec_tail_growth_bound(tail: &SmallVec<[u8; INLINE_TAIL_BYTES]>, added: usize) -> usize {
    if added == 0 {
        return 0;
    }
    let Some(needed) = tail.len().checked_add(added) else {
        return usize::MAX;
    };
    if !tail.spilled() {
        if needed <= INLINE_TAIL_BYTES {
            return 0;
        }
        let mut next_cap = INLINE_TAIL_BYTES * 2;
        while next_cap < needed {
            next_cap = match next_cap.checked_mul(2) {
                Some(doubled) => doubled,
                None => return usize::MAX,
            };
        }
        next_cap
    } else {
        let cap = tail.capacity();
        if needed <= cap {
            return 0;
        }
        let mut next_cap = cap.max(INLINE_TAIL_BYTES * 2);
        while next_cap < needed {
            next_cap = match next_cap.checked_mul(2) {
                Some(doubled) => doubled,
                None => return usize::MAX,
            };
        }
        next_cap.saturating_sub(cap)
    }
}

/// Exact heap allocation of a brand-new `SmallVec<[u8; INLINE_TAIL_BYTES]>`
/// that receives `total_bytes` bytes.
fn fresh_smallvec_tail_heap_bytes(total_bytes: usize) -> usize {
    if total_bytes <= INLINE_TAIL_BYTES {
        return 0;
    }
    let mut next_cap = INLINE_TAIL_BYTES * 2;
    while next_cap < total_bytes {
        next_cap = match next_cap.checked_mul(2) {
            Some(doubled) => doubled,
            None => return usize::MAX,
        };
    }
    next_cap
}

impl PostingListBuilder {
    /// Heap bytes owned by this builder, excluding the builder struct itself.
    pub fn size(&self) -> u64 {
        let tail_size = if self.tail.spilled() {
            self.tail.capacity()
        } else {
            0
        };
        let overflow_size = self.overflow.as_deref().map_or(0, |overflow| {
            let full_blocks_size = overflow.full_blocks.as_deref().map_or(0, |full_blocks| {
                std::mem::size_of::<FullBlocks>()
                    + full_blocks.encoded_blocks.size()
                    + full_blocks.encoded_position_blocks.size()
            });
            std::mem::size_of::<PostingListOverflow>()
                + overflow.tail_positions.size()
                + full_blocks_size
        });
        (tail_size + overflow_size) as u64
    }

    pub fn has_positions(&self) -> bool {
        self.with_positions
    }

    pub fn new(with_position: bool) -> Self {
        Self::new_with_posting_tail_codec_and_block_size(
            with_position,
            current_fts_format_version().posting_tail_codec(),
            LEGACY_BLOCK_SIZE,
        )
    }

    pub fn new_with_posting_tail_codec(
        with_position: bool,
        posting_tail_codec: PostingTailCodec,
    ) -> Self {
        Self::new_with_posting_tail_codec_and_block_size(
            with_position,
            posting_tail_codec,
            LEGACY_BLOCK_SIZE,
        )
    }

    pub fn new_with_block_size(with_position: bool, block_size: usize) -> Self {
        Self::new_with_posting_tail_codec_and_block_size(
            with_position,
            current_fts_format_version().posting_tail_codec(),
            block_size,
        )
    }

    pub fn new_with_posting_tail_codec_and_block_size(
        with_position: bool,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
    ) -> Self {
        validate_block_size(block_size).expect("invalid posting list block size");
        Self {
            tail: SmallVec::new(),
            overflow: None,
            last_tail_doc_id: 0,
            tail_len: 0,
            with_positions: with_position,
            posting_tail_codec,
            block_size_log2: block_size.trailing_zeros() as u8,
        }
    }

    fn block_size(&self) -> usize {
        1 << self.block_size_log2
    }

    pub fn len(&self) -> usize {
        let tail_len = usize::from(self.tail_len);
        match self.overflow.as_deref() {
            Some(overflow) => {
                let num_full_blocks = overflow
                    .full_blocks
                    .as_deref()
                    .map_or(0, |full_blocks| full_blocks.encoded_blocks.len());
                num_full_blocks * self.block_size()
                    + tail_len
                    + usize::from(overflow.open_doc.is_some())
            }
            None => tail_len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn iter(&self) -> std::vec::IntoIter<(u32, u32, Option<Vec<u32>>)> {
        self.collect_entries().into_iter()
    }

    fn tail_entries(&self) -> TailEntries<'_> {
        TailEntries::new(&self.tail, usize::from(self.tail_len))
    }

    fn open_doc(&self) -> Option<OpenDoc> {
        self.overflow
            .as_deref()
            .and_then(|overflow| overflow.open_doc)
    }

    fn overflow_mut(&mut self) -> &mut PostingListOverflow {
        self.overflow.get_or_insert_with(Box::default)
    }

    /// Estimate scratch retained when merging or decoding a block, before
    /// decompressing positions. Full blocks track their maximum scratch bound
    /// incrementally so admission does not re-decode compressed blocks.
    pub(in super::super) fn merge_scratch_bytes(&self) -> Result<u64> {
        let block_size = self.block_size();
        let mut maximum = 0u64;
        if self.with_positions {
            if let Some(blocks) = self
                .overflow
                .as_deref()
                .and_then(|overflow| overflow.full_blocks.as_deref())
            {
                maximum = maximum.max(blocks.max_block_scratch_bytes);
            }
            if self.tail_len > 0 {
                let mut positions = 0u64;
                let mut largest = 0u64;
                for (_, frequency) in self.tail_entries() {
                    let frequency = u64::from(frequency);
                    positions += frequency;
                    largest = largest.max(frequency);
                }
                let bytes = positions
                    .checked_mul(3)
                    .and_then(|positions| positions.checked_add(largest))
                    .and_then(|positions| positions.checked_mul(4))
                    .ok_or_else(|| {
                        Error::invalid_input("FTS merge position scratch size overflow")
                    })?;
                maximum = maximum.max(bytes);
            }
        }
        maximum
            .checked_add(
                (block_size as u64)
                    .checked_mul(8)
                    .ok_or_else(|| Error::invalid_input("FTS merge block scratch size overflow"))?,
            )
            .ok_or_else(|| Error::invalid_input("FTS merge scratch size overflow"))
    }

    /// Exact shifted byte length of `self.tail` when all doc ids in `self.tail`
    /// are shifted upward by `doc_id_offset`. Only the first delta changes.
    fn shifted_tail_byte_len(&self, doc_id_offset: u32) -> usize {
        if self.tail_len == 0 {
            return 0;
        }
        let mut offset = 0usize;
        let first_doc_id = decode_varint_u32(&self.tail, &mut offset).unwrap_or(0);
        let shifted_first = first_doc_id.saturating_add(doc_id_offset);
        let extra = varint_len(shifted_first).saturating_sub(varint_len(first_doc_id));
        self.tail.len().saturating_add(extra)
    }

    /// Worst-case heap growth for one positional `add_occurrence_with_size_delta`
    /// call on this posting list.
    pub(in super::super) fn next_occurrence_growth_bound(&self) -> usize {
        match self.overflow.as_deref() {
            Some(overflow) => overflow.tail_positions.next_append_growth_bound(),
            None => {
                std::mem::size_of::<PostingListOverflow>()
                    + PositionBlockBuilder::first_append_growth_bound()
            }
        }
    }

    /// Worst-case heap growth for closing one document (`finish_open_doc` for
    /// positional builds or `add(..., Count)` for non-positional builds).
    pub(in super::super) fn next_doc_finish_growth_bound(&self) -> usize {
        let tail_growth = smallvec_tail_growth_bound(&self.tail, 10);
        let block_size = self.block_size();
        if usize::from(self.tail_len) + 1 < block_size {
            return tail_growth;
        }
        let overflow_box = if self.overflow.is_none() {
            std::mem::size_of::<PostingListOverflow>()
        } else {
            0
        };
        let full_blocks_ref = self
            .overflow
            .as_deref()
            .and_then(|o| o.full_blocks.as_deref());
        let full_blocks_box = if full_blocks_ref.is_none() {
            std::mem::size_of::<FullBlocks>()
        } else {
            0
        };
        let max_full_block_bytes = block_size * 8 + 32;
        let encoded_blocks_growth = match full_blocks_ref {
            Some(fb) => fb.encoded_blocks.push_growth_bound(1, max_full_block_bytes),
            None => EncodedBlocks::default().push_growth_bound(1, max_full_block_bytes),
        };
        let pos_growth = if self.with_positions {
            let (finish_growth, final_pos_bytes) = self.overflow.as_deref().map_or((0, 0), |o| {
                let fg = o.tail_positions.finish_growth_bound();
                let approx_len = o.tail_positions.encoded_bytes_len().saturating_add(fg);
                (fg, approx_len)
            });
            let epb_growth = match full_blocks_ref {
                Some(fb) => fb
                    .encoded_position_blocks
                    .push_growth_bound(1, final_pos_bytes),
                None => EncodedPositionBlocks::default().push_growth_bound(1, final_pos_bytes),
            };
            finish_growth.saturating_add(epb_growth)
        } else {
            0
        };
        // Also cover temporary `doc_ids` + `frequencies` scratch allocated inside
        // `flush_tail_block`.
        let flush_scratch = block_size * 2 * std::mem::size_of::<u32>();
        tail_growth
            .saturating_add(overflow_box)
            .saturating_add(full_blocks_box)
            .saturating_add(encoded_blocks_growth)
            .saturating_add(pos_growth)
            .saturating_add(flush_scratch)
    }

    /// Conservative O(1) capacity-based per-token nested growth bound used by
    /// `InnerBuilder` to track `max_posting_nested_growth_bytes` for the fast
    /// path. Because every component depends on buffer capacities rather than
    /// current lengths, fast-path callers only need to refresh it when buffer
    /// capacity grows (`delta > 0`) or `tail_len + 1 == block_size`.
    pub(in super::super) fn max_single_doc_nested_growth_bound(&self) -> usize {
        let block_size = self.block_size();
        let tail_growth = if self.tail.spilled() {
            self.tail.capacity()
        } else {
            64
        };
        let occ_growth = match self.overflow.as_deref() {
            Some(o) => o.tail_positions.capacity_based_flush_bound(),
            None if self.with_positions => {
                std::mem::size_of::<PostingListOverflow>()
                    + PositionBlockBuilder::first_append_growth_bound()
            }
            None => 0,
        };
        let finish_growth = if usize::from(self.tail_len) + 1 >= block_size {
            let base_flush = self.next_doc_finish_growth_bound().max(tail_growth);
            // `next_doc_finish_growth_bound()` uses current `encoded_bytes.len()`,
            // which may grow up to `encoded_bytes.capacity()` during the next
            // doc before flushing without triggering a capacity doubling.
            let pos_cap_headroom = if self.with_positions {
                self.overflow.as_deref().map_or(0, |o| {
                    o.tail_positions
                        .encoded_bytes_capacity()
                        .saturating_sub(o.tail_positions.encoded_bytes_len())
                        .saturating_add(super::super::builder::BLOCK_SIZE * 5)
                })
            } else {
                0
            };
            base_flush.saturating_add(pos_cap_headroom)
        } else {
            tail_growth
        };
        occ_growth.saturating_add(finish_growth)
    }

    /// Sound O(1) upper bound on total peak + retained heap growth across ALL
    /// posting lists during `InnerBuilder::merge_from(other)`, given exact
    /// `self_posting_bytes = sum(self.pl.size())`,
    /// `other_posting_bytes = sum(other.pl.size())`,
    /// `other_vocab_len = other.posting_lists.len()`,
    /// `total_entries = sum(self.pl.len()) + sum(other.pl.len())`, and
    /// `total_occurrences = self_occurrences + other_occurrences`.
    pub(in super::super) fn conservative_merge_growth_bound(
        with_position: bool,
        block_size: usize,
        self_posting_bytes: usize,
        other_posting_bytes: usize,
        other_vocab_len: usize,
        total_entries: usize,
        total_occurrences: usize,
    ) -> usize {
        let max_block_bytes = block_size.saturating_mul(8).saturating_add(32);
        let max_tail_block_cap = block_size
            .saturating_mul(10)
            .checked_next_power_of_two()
            .unwrap_or(usize::MAX);
        let per_block_overhead = std::mem::size_of::<PostingListOverflow>()
            .saturating_add(std::mem::size_of::<FullBlocks>())
            .saturating_add(max_tail_block_cap)
            .saturating_add(max_block_bytes.saturating_add(4).saturating_mul(2))
            .saturating_add(32);
        let total_blocks_upper = total_entries / block_size.max(1);
        let base_growth = self_posting_bytes
            .saturating_add(other_posting_bytes.saturating_mul(2))
            .saturating_add(other_vocab_len.saturating_mul(72))
            .saturating_add(total_blocks_upper.saturating_mul(per_block_overhead));
        if !with_position {
            return base_growth;
        }
        // Positional merge additions (all disjoint from `self_posting_bytes`
        // existing capacities already covered by `1 * self_posting_bytes` and
        // `Box<PostingListOverflow>` already covered by `2 * other_posting_bytes`):
        // - Every position encodes to at most 5 bytes in `PackedDelta` (<=4.01 B
        //   per 128-position packed block, <=5 B per trailing varint).
        // - Retained `EncodedPositionBlocks` data across all flushed/copied blocks:
        //   <= 5 * total_occurrences + total_blocks_upper * (4096 + 160) for fixed
        //   4 KiB chunk tails and `offsets`/`chunks` Vec growth.
        // - Peak + retained `tail_positions` (`encoded_bytes` Vec doubling <=10x +
        //   `pending_deltas` <=8x) across all tokens: <= 18 * total_occurrences.
        // - Combined positional excess: 23 * total_occurrences + 4256 * total_blocks_upper.
        let per_block_pos = 4096usize.saturating_add(160);
        base_growth
            .saturating_add(total_occurrences.saturating_mul(23))
            .saturating_add(total_blocks_upper.saturating_mul(per_block_pos))
    }

    /// Worst-case heap growth on an empty destination posting list when
    /// `append_from(other, doc_id_offset, ...)` inserts a newly introduced
    /// token from `other` while `other` remains live until `append_from`
    /// returns.
    pub(in super::super) fn merge_growth_bound_for_new_token(
        other: &Self,
        doc_id_offset: u32,
    ) -> usize {
        if other.is_empty() || doc_id_offset == 0 {
            return 0;
        }
        let mut growth = 0usize;
        let mut needs_overflow = false;
        if let Some(other_full) = other
            .overflow
            .as_deref()
            .and_then(|o| o.full_blocks.as_deref())
        {
            needs_overflow = true;
            growth = growth.saturating_add(std::mem::size_of::<FullBlocks>());
            let num_blocks = other_full.encoded_blocks.len();
            let block_bytes = other_full.encoded_blocks.bytes_len();
            growth = growth.saturating_add(
                EncodedBlocks::default().push_growth_bound(num_blocks, block_bytes),
            );
            if other.with_positions {
                let pos_bytes = other_full.encoded_position_blocks.byte_len();
                growth = growth.saturating_add(
                    EncodedPositionBlocks::default().push_growth_bound(num_blocks, pos_bytes),
                );
            }
        }
        if other.tail_len > 0 {
            let shifted_len = other.shifted_tail_byte_len(doc_id_offset);
            growth = growth.saturating_add(fresh_smallvec_tail_heap_bytes(shifted_len));
            if other.with_positions && other.overflow.is_some() {
                needs_overflow = true;
            }
        }
        if needs_overflow {
            growth = growth.saturating_add(std::mem::size_of::<PostingListOverflow>());
        }
        growth
    }

    /// Worst-case retained + peak heap growth on `self` when executing
    /// `self.append_from(other, doc_id_offset, scratch)`.
    pub(in super::super) fn merge_growth_bound(&self, other: &Self, doc_id_offset: u32) -> usize {
        if other.is_empty() {
            return 0;
        }
        if self.is_empty() {
            return Self::merge_growth_bound_for_new_token(other, doc_id_offset);
        }

        let block_size = self.block_size();
        let other_full = other
            .overflow
            .as_deref()
            .and_then(|o| o.full_blocks.as_deref());
        let other_tail_pos = other.overflow.as_deref().map(|o| &o.tail_positions);
        let self_full = self
            .overflow
            .as_deref()
            .and_then(|o| o.full_blocks.as_deref());

        // Fast path 1: `self.tail_len == 0` (block boundary).
        if self.tail_len == 0 {
            let mut growth = 0usize;
            let mut alloc_overflow = false;
            if let Some(of) = other_full {
                if self.overflow.is_none() {
                    alloc_overflow = true;
                }
                if self_full.is_none() {
                    growth = growth.saturating_add(std::mem::size_of::<FullBlocks>());
                }
                let num_blocks = of.encoded_blocks.len();
                let block_bytes = of.encoded_blocks.bytes_len();
                let eb_growth = match self_full {
                    Some(sf) => sf.encoded_blocks.push_growth_bound(num_blocks, block_bytes),
                    None => EncodedBlocks::default().push_growth_bound(num_blocks, block_bytes),
                };
                growth = growth.saturating_add(eb_growth);
                if self.with_positions {
                    let pos_bytes = of.encoded_position_blocks.byte_len();
                    let epb_growth = match self_full {
                        Some(sf) => sf
                            .encoded_position_blocks
                            .push_growth_bound(num_blocks, pos_bytes),
                        None => EncodedPositionBlocks::default()
                            .push_growth_bound(num_blocks, pos_bytes),
                    };
                    growth = growth.saturating_add(epb_growth);
                }
            }
            if other.tail_len > 0 {
                let shifted_len = other.shifted_tail_byte_len(doc_id_offset);
                growth = growth.saturating_add(smallvec_tail_growth_bound(&self.tail, shifted_len));
                if self.with_positions && other_tail_pos.is_some() && self.overflow.is_none() {
                    alloc_overflow = true;
                }
            }
            if alloc_overflow {
                growth = growth.saturating_add(std::mem::size_of::<PostingListOverflow>());
            }
            return growth;
        }

        // Fast path 2: neither side completes a full block.
        if other_full.is_none()
            && usize::from(self.tail_len) + usize::from(other.tail_len) < block_size
        {
            let tail_growth = smallvec_tail_growth_bound(&self.tail, other.tail.len() + 4);
            let pos_growth = if self.with_positions {
                match (self.overflow.as_deref(), other_tail_pos) {
                    (Some(so), Some(otp)) => so.tail_positions.merge_growth_bound(otp),
                    (None, Some(_)) => std::mem::size_of::<PostingListOverflow>(),
                    _ => 0,
                }
            } else {
                0
            };
            return tail_growth.saturating_add(pos_growth);
        }

        // General path: streams full blocks and/or crosses a block boundary.
        let other_num_blocks = other_full.map_or(0, |of| of.encoded_blocks.len());
        let total_entries = other_num_blocks
            .saturating_mul(block_size)
            .saturating_add(usize::from(other.tail_len));
        let flushed_blocks = usize::from(self.tail_len).saturating_add(total_entries) / block_size;
        let mut growth = smallvec_tail_growth_bound(&self.tail, block_size * 10);
        if self.overflow.is_none() {
            growth = growth.saturating_add(std::mem::size_of::<PostingListOverflow>());
        }
        if self_full.is_none() && flushed_blocks > 0 {
            growth = growth.saturating_add(std::mem::size_of::<FullBlocks>());
        }
        if flushed_blocks > 0 {
            let max_eb_bytes = flushed_blocks.saturating_mul(block_size * 8 + 32);
            let eb_growth = match self_full {
                Some(sf) => sf
                    .encoded_blocks
                    .push_growth_bound(flushed_blocks, max_eb_bytes),
                None => EncodedBlocks::default().push_growth_bound(flushed_blocks, max_eb_bytes),
            };
            growth = growth.saturating_add(eb_growth);
        }
        if self.with_positions {
            let self_tp_bytes = self
                .overflow
                .as_deref()
                .map_or(0, |o| o.tail_positions.size());
            let other_full_pos_bytes =
                other_full.map_or(0, |of| of.encoded_position_blocks.byte_len());
            let other_tp_bytes = other_tail_pos.map_or(0, |tp| tp.size());
            let total_pos_bytes = self_tp_bytes
                .saturating_add(other_full_pos_bytes.saturating_mul(2))
                .saturating_add(other_tp_bytes.saturating_mul(2))
                .saturating_add(flushed_blocks.saturating_add(2).saturating_mul(1026));
            // `tail_positions` peak growth before flushing a block.
            let tp_peak_growth = match self.overflow.as_deref() {
                Some(so) => super::super::builder::memory_pool::vec_growth_bound_bytes::<u8>(
                    so.tail_positions.encoded_bytes_len(),
                    so.tail_positions.size(),
                    total_pos_bytes,
                )
                .saturating_add(super::super::builder::BLOCK_SIZE * std::mem::size_of::<u32>()),
                None => total_pos_bytes
                    .saturating_add(super::super::builder::BLOCK_SIZE * std::mem::size_of::<u32>()),
            };
            let epb_growth = if flushed_blocks > 0 {
                match self_full {
                    Some(sf) => sf
                        .encoded_position_blocks
                        .push_growth_bound(flushed_blocks, total_pos_bytes),
                    None => EncodedPositionBlocks::default()
                        .push_growth_bound(flushed_blocks, total_pos_bytes),
                }
            } else {
                0
            };
            growth = growth
                .saturating_add(tp_peak_growth)
                .saturating_add(epb_growth);
        }
        growth
    }

    fn for_each_entry_slice<E>(
        &self,
        mut visit: impl FnMut(u32, u32, Option<&[u32]>) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let block_size = self.block_size();
        let mut decoded_positions = Vec::new();
        let mut frequencies = Vec::new();

        if let Some(full_blocks) = self
            .overflow
            .as_deref()
            .and_then(|overflow| overflow.full_blocks.as_deref())
        {
            let mut doc_ids = Vec::with_capacity(block_size);
            frequencies.reserve(block_size);
            for (block_index, block) in full_blocks.encoded_blocks.iter().enumerate() {
                doc_ids.clear();
                frequencies.clear();
                decode_full_posting_block(block, &mut doc_ids, &mut frequencies, block_size);
                decoded_positions.clear();
                if self.with_positions {
                    super::super::encoding::decode_position_stream_block(
                        full_blocks.encoded_position_blocks.block(block_index),
                        &frequencies,
                        PositionStreamCodec::PackedDelta,
                        &mut decoded_positions,
                    )
                    .expect("position stream decoding should succeed");
                }
                let mut offset = 0usize;
                for (doc_id, frequency) in doc_ids.iter().copied().zip(frequencies.iter().copied())
                {
                    let positions = self.with_positions.then(|| {
                        let end = offset + frequency as usize;
                        let doc_positions = &decoded_positions[offset..end];
                        offset = end;
                        doc_positions
                    });
                    visit(doc_id, frequency, positions)?;
                }
            }
        }

        decoded_positions.clear();
        if self.with_positions && self.tail_len > 0 {
            frequencies.clear();
            frequencies.extend(self.tail_entries().map(|(_, frequency)| frequency));
            self.overflow
                .as_deref()
                .expect("positions must exist for posting list")
                .tail_positions
                .decode_into(frequencies.as_slice(), &mut decoded_positions)
                .expect("tail position stream decoding should succeed");
        }
        let mut tail_offset = 0usize;
        for (doc_id, frequency) in self.tail_entries() {
            let positions = self.with_positions.then(|| {
                let end = tail_offset + frequency as usize;
                let doc_positions = &decoded_positions[tail_offset..end];
                tail_offset = end;
                doc_positions
            });
            visit(doc_id, frequency, positions)?;
        }

        Ok(())
    }

    pub fn for_each_entry<E>(
        &self,
        mut visit: impl FnMut(u32, u32, Option<Vec<u32>>) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        self.for_each_entry_slice(|doc_id, frequency, positions| {
            visit(doc_id, frequency, positions.map(<[u32]>::to_vec))
        })
    }

    pub fn add(&mut self, doc_id: u32, term_positions: PositionRecorder) {
        let frequency = term_positions.len();
        match term_positions {
            PositionRecorder::Position(positions_in_doc) => {
                self.add_slice(doc_id, frequency, Some(positions_in_doc.as_slice()));
            }
            PositionRecorder::Count(_) => {
                self.add_slice(doc_id, frequency, None);
            }
        }
    }

    /// Non-positional fast-path insertion returning the exact signed heap-size
    /// delta while updating `max_nested_bound` without calling `size()` or
    /// `max_single_doc_nested_growth_bound()` on non-boundary tail appends.
    #[inline]
    pub(in super::super) fn add_count_with_size_delta(
        &mut self,
        doc_id: u32,
        frequency: u32,
        max_nested_bound: &mut usize,
    ) -> i64 {
        debug_assert!(!self.with_positions);
        debug_assert!(self.open_doc().is_none());
        let block_size = self.block_size();
        let next_tail_len = usize::from(self.tail_len) + 1;
        if next_tail_len < block_size {
            let old_cap = if self.tail.spilled() {
                self.tail.capacity()
            } else {
                0
            };
            push_varint(&mut self.tail, doc_id.wrapping_sub(self.last_tail_doc_id));
            push_varint(&mut self.tail, frequency);
            self.last_tail_doc_id = doc_id;
            self.tail_len = next_tail_len as u8;
            let new_cap = if self.tail.spilled() {
                self.tail.capacity()
            } else {
                0
            };
            let tail_bound = if new_cap > 0 { new_cap } else { 64 };
            if tail_bound > *max_nested_bound {
                *max_nested_bound = tail_bound;
            }
            if next_tail_len + 1 == block_size {
                let bound = self.max_single_doc_nested_growth_bound();
                if bound > *max_nested_bound {
                    *max_nested_bound = bound;
                }
            }
            new_cap as i64 - old_cap as i64
        } else {
            let old_size = self.size();
            push_varint(&mut self.tail, doc_id.wrapping_sub(self.last_tail_doc_id));
            push_varint(&mut self.tail, frequency);
            self.last_tail_doc_id = doc_id;
            self.flush_tail_block()
                .expect("posting list block compression should succeed");
            let new_size = self.size();
            let bound = self.max_single_doc_nested_growth_bound();
            if bound > *max_nested_bound {
                *max_nested_bound = bound;
            }
            new_size as i64 - old_size as i64
        }
    }

    pub(in super::super) fn add_slice(
        &mut self,
        doc_id: u32,
        frequency: u32,
        positions: Option<&[u32]>,
    ) {
        debug_assert!(
            self.open_doc().is_none(),
            "cannot add closed doc while a positions doc is still open"
        );
        if let Some(positions_in_doc) = positions {
            debug_assert!(self.with_positions);
            self.overflow_mut()
                .tail_positions
                .append_doc_positions(positions_in_doc)
                .expect("position stream encoding should succeed");
        }
        self.push_tail_entry(doc_id, frequency)
            .expect("posting list block compression should succeed");
    }

    /// Append all postings from `other`, shifting its doc ids by `doc_id_offset`.
    ///
    /// At a block boundary, copies compressed full blocks and shifts the doc-id
    /// headers. Concatenates tail position deltas directly when no boundary is
    /// crossed. Otherwise streams delta slices through reusable scratch buffers
    /// without per-document heap allocations.
    pub(in super::super) fn append_from(
        &mut self,
        other: Self,
        doc_id_offset: u32,
        scratch: &mut PostingMergeScratch,
    ) -> Result<()> {
        debug_assert_eq!(self.with_positions, other.with_positions);
        debug_assert_eq!(self.posting_tail_codec, other.posting_tail_codec);
        debug_assert_eq!(self.block_size_log2, other.block_size_log2);
        debug_assert!(self.open_doc().is_none());
        debug_assert!(other.open_doc().is_none());

        if other.is_empty() {
            return Ok(());
        }
        if self.is_empty() && doc_id_offset == 0 {
            *self = other;
            return Ok(());
        }

        let block_size = self.block_size();
        let with_positions = self.with_positions;
        let Self {
            tail: other_tail,
            overflow: other_overflow,
            tail_len: other_tail_len,
            ..
        } = other;
        let (other_full_blocks, other_tail_positions) = match other_overflow {
            Some(overflow) => {
                let overflow = *overflow;
                (overflow.full_blocks, Some(overflow.tail_positions))
            }
            None => (None, None),
        };

        // Fast path 1: `self` sits on a block boundary (`tail_len == 0`).
        // Full position blocks depend only on intra-document positions and can
        // be copied verbatim without decompressing or recompressing positions.
        if self.tail_len == 0 {
            debug_assert_eq!(self.last_tail_doc_id, 0);
            if let Some(other_full) = other_full_blocks {
                let self_full = self
                    .overflow_mut()
                    .full_blocks
                    .get_or_insert_with(Box::default);
                self_full.max_block_scratch_bytes = self_full
                    .max_block_scratch_bytes
                    .max(other_full.max_block_scratch_bytes);
                for (block_idx, block) in other_full.encoded_blocks.iter().enumerate() {
                    self_full.encoded_blocks.push_shifted_full_block(
                        block,
                        doc_id_offset,
                        block_size,
                    )?;
                    if with_positions {
                        self_full.encoded_position_blocks.push_encoded_block_slice(
                            other_full.encoded_position_blocks.block(block_idx),
                        )?;
                    }
                }
            }
            if other_tail_len > 0 {
                for (doc_id, frequency) in
                    TailEntries::new(&other_tail, usize::from(other_tail_len))
                {
                    let shifted = doc_id + doc_id_offset;
                    push_varint(&mut self.tail, shifted.wrapping_sub(self.last_tail_doc_id));
                    push_varint(&mut self.tail, frequency);
                    self.last_tail_doc_id = shifted;
                }
                self.tail_len = other_tail_len;
                if with_positions && let Some(other_tp) = other_tail_positions {
                    let tail_positions = &mut self.overflow_mut().tail_positions;
                    debug_assert!(tail_positions.is_empty());
                    *tail_positions = other_tp;
                }
            }
            return Ok(());
        }

        // Fast path 2: neither side completes a block; append tail entries and
        // position deltas directly without decoding or flushing.
        if other_full_blocks.is_none()
            && usize::from(self.tail_len) + usize::from(other_tail_len) < block_size
        {
            for (doc_id, frequency) in TailEntries::new(&other_tail, usize::from(other_tail_len)) {
                let shifted = doc_id + doc_id_offset;
                push_varint(&mut self.tail, shifted.wrapping_sub(self.last_tail_doc_id));
                push_varint(&mut self.tail, frequency);
                self.last_tail_doc_id = shifted;
            }
            self.tail_len += other_tail_len;
            if with_positions && let Some(other_tp) = other_tail_positions {
                self.overflow_mut()
                    .tail_positions
                    .append_from_builder(other_tp)?;
            }
            return Ok(());
        }

        // General path: stream `other`'s full blocks and tail across block
        // boundaries using reusable scratch buffers and raw delta slices.
        if let Some(other_full) = other_full_blocks {
            for (block_idx, block) in other_full.encoded_blocks.iter().enumerate() {
                scratch.doc_ids.clear();
                scratch.frequencies.clear();
                decode_full_posting_block(
                    block,
                    &mut scratch.doc_ids,
                    &mut scratch.frequencies,
                    block_size,
                );
                if with_positions {
                    let total_positions =
                        scratch.frequencies.iter().try_fold(0usize, |sum, &freq| {
                            sum.checked_add(freq as usize).ok_or_else(|| {
                                Error::index("position stream length overflow while merging")
                            })
                        })?;
                    scratch.deltas.clear();
                    decode_position_stream_deltas_into(
                        other_full.encoded_position_blocks.block(block_idx),
                        total_positions,
                        PositionStreamCodec::PackedDelta,
                        &mut scratch.deltas,
                    )?;
                }
                self.append_chunk_entries(
                    &scratch.doc_ids,
                    &scratch.frequencies,
                    with_positions.then_some(scratch.deltas.as_slice()),
                    doc_id_offset,
                    &mut scratch.flush_doc_ids,
                    &mut scratch.flush_frequencies,
                )?;
            }
        }

        if other_tail_len > 0 {
            if usize::from(self.tail_len) + usize::from(other_tail_len) < block_size {
                for (doc_id, frequency) in
                    TailEntries::new(&other_tail, usize::from(other_tail_len))
                {
                    let shifted = doc_id + doc_id_offset;
                    push_varint(&mut self.tail, shifted.wrapping_sub(self.last_tail_doc_id));
                    push_varint(&mut self.tail, frequency);
                    self.last_tail_doc_id = shifted;
                }
                self.tail_len += other_tail_len;
                if with_positions && let Some(other_tp) = other_tail_positions {
                    self.overflow_mut()
                        .tail_positions
                        .append_from_builder(other_tp)?;
                }
            } else {
                scratch.doc_ids.clear();
                scratch.frequencies.clear();
                for (doc_id, frequency) in
                    TailEntries::new(&other_tail, usize::from(other_tail_len))
                {
                    scratch.doc_ids.push(doc_id);
                    scratch.frequencies.push(frequency);
                }
                if with_positions {
                    scratch.deltas.clear();
                    if let Some(other_tp) = other_tail_positions {
                        other_tp.decode_deltas_into(&mut scratch.deltas)?;
                    }
                }
                self.append_chunk_entries(
                    &scratch.doc_ids,
                    &scratch.frequencies,
                    with_positions.then_some(scratch.deltas.as_slice()),
                    doc_id_offset,
                    &mut scratch.flush_doc_ids,
                    &mut scratch.flush_frequencies,
                )?;
            }
        }
        Ok(())
    }

    fn append_chunk_entries(
        &mut self,
        doc_ids: &[u32],
        frequencies: &[u32],
        deltas: Option<&[u32]>,
        doc_id_offset: u32,
        flush_doc_ids: &mut Vec<u32>,
        flush_frequencies: &mut Vec<u32>,
    ) -> Result<()> {
        debug_assert_eq!(doc_ids.len(), frequencies.len());
        let block_size = self.block_size();
        let mut entry_offset = 0usize;
        let mut delta_offset = 0usize;
        while entry_offset < doc_ids.len() {
            let need = block_size - usize::from(self.tail_len);
            let take = need.min(doc_ids.len() - entry_offset);
            let end = entry_offset + take;
            let mut delta_count = 0usize;
            for (&doc_id, &frequency) in doc_ids[entry_offset..end]
                .iter()
                .zip(frequencies[entry_offset..end].iter())
            {
                let shifted = doc_id + doc_id_offset;
                push_varint(&mut self.tail, shifted.wrapping_sub(self.last_tail_doc_id));
                push_varint(&mut self.tail, frequency);
                self.last_tail_doc_id = shifted;
                delta_count += frequency as usize;
            }
            if let Some(deltas) = deltas {
                let delta_end = delta_offset + delta_count;
                self.overflow_mut()
                    .tail_positions
                    .append_deltas(&deltas[delta_offset..delta_end])?;
                delta_offset = delta_end;
            }
            let new_tail_len = usize::from(self.tail_len) + take;
            if new_tail_len == block_size {
                self.flush_tail_block_with_scratch(flush_doc_ids, flush_frequencies)?;
            } else {
                self.tail_len = new_tail_len as u8;
            }
            entry_offset = end;
        }
        if let Some(deltas) = deltas {
            debug_assert_eq!(delta_offset, deltas.len());
        }
        Ok(())
    }

    pub fn add_occurrence(&mut self, doc_id: u32, position: u32) -> Result<bool> {
        self.add_occurrence_with_size_delta(doc_id, position)
            .map(|(is_new_doc, _)| is_new_doc)
    }

    pub(in super::super) fn add_occurrence_with_size_delta(
        &mut self,
        doc_id: u32,
        position: u32,
    ) -> Result<(bool, i64)> {
        if !self.with_positions {
            return Err(Error::index(
                "cannot append streamed positions to a posting list without positions".to_owned(),
            ));
        }

        let allocated_overflow = self.overflow.is_none();
        let overflow = self.overflow_mut();
        let old_tail_pos = overflow.tail_positions.size();
        let is_new_doc = match overflow.open_doc.as_mut() {
            Some(open_doc) if open_doc.doc_id == doc_id => {
                overflow
                    .tail_positions
                    .append_position(position, Some(open_doc.last_position))?;
                open_doc.frequency += 1;
                open_doc.last_position = position;
                false
            }
            Some(open_doc) => {
                return Err(Error::index(format!(
                    "posting list received doc {} before finishing open doc {}",
                    doc_id, open_doc.doc_id
                )));
            }
            None => {
                overflow.tail_positions.append_position(position, None)?;
                overflow.open_doc = Some(OpenDoc {
                    doc_id,
                    frequency: 1,
                    last_position: position,
                });
                true
            }
        };
        let delta = overflow.tail_positions.size() as i64 - old_tail_pos as i64
            + if allocated_overflow {
                std::mem::size_of::<PostingListOverflow>() as i64
            } else {
                0
            };
        Ok((is_new_doc, delta))
    }

    /// Positional fast-path occurrence append that updates `max_nested_bound`
    /// only when buffer capacity grows (`delta > 0`), eliminating >99% of
    /// per-occurrence bound recomputations.
    #[inline]
    pub(in super::super) fn add_occurrence_fast_path(
        &mut self,
        doc_id: u32,
        position: u32,
        max_nested_bound: &mut usize,
    ) -> Result<(bool, i64)> {
        let (is_new_doc, delta) = self.add_occurrence_with_size_delta(doc_id, position)?;
        if delta > 0 {
            let bound = self.max_single_doc_nested_growth_bound();
            if bound > *max_nested_bound {
                *max_nested_bound = bound;
            }
        }
        Ok((is_new_doc, delta))
    }

    /// Positional fast-path document close returning the exact signed heap-size
    /// delta while updating `max_nested_bound` without calling `size()` or
    /// `max_single_doc_nested_growth_bound()` on non-boundary tail appends.
    #[inline]
    pub(in super::super) fn finish_open_doc_with_size_delta(
        &mut self,
        doc_id: u32,
        max_nested_bound: &mut usize,
    ) -> Result<i64> {
        if !self.with_positions {
            return Ok(0);
        }
        let Some(overflow) = self.overflow.as_deref_mut() else {
            return Ok(0);
        };
        let frequency = match overflow.open_doc {
            Some(open_doc) if open_doc.doc_id == doc_id => {
                overflow.open_doc = None;
                open_doc.frequency
            }
            Some(open_doc) => {
                return Err(Error::index(format!(
                    "attempted to finish doc {} while doc {} is still open",
                    doc_id, open_doc.doc_id
                )));
            }
            None => return Ok(0),
        };
        let block_size = self.block_size();
        let next_tail_len = usize::from(self.tail_len) + 1;
        if next_tail_len < block_size {
            let old_cap = if self.tail.spilled() {
                self.tail.capacity()
            } else {
                0
            };
            push_varint(&mut self.tail, doc_id.wrapping_sub(self.last_tail_doc_id));
            push_varint(&mut self.tail, frequency);
            self.last_tail_doc_id = doc_id;
            self.tail_len = next_tail_len as u8;
            let new_cap = if self.tail.spilled() {
                self.tail.capacity()
            } else {
                0
            };
            if new_cap != old_cap || next_tail_len + 1 == block_size {
                let bound = self.max_single_doc_nested_growth_bound();
                if bound > *max_nested_bound {
                    *max_nested_bound = bound;
                }
            }
            Ok(new_cap as i64 - old_cap as i64)
        } else {
            let old_size = self.size();
            push_varint(&mut self.tail, doc_id.wrapping_sub(self.last_tail_doc_id));
            push_varint(&mut self.tail, frequency);
            self.last_tail_doc_id = doc_id;
            self.flush_tail_block()?;
            let new_size = self.size();
            let bound = self.max_single_doc_nested_growth_bound();
            if bound > *max_nested_bound {
                *max_nested_bound = bound;
            }
            Ok(new_size as i64 - old_size as i64)
        }
    }

    pub fn finish_open_doc(&mut self, doc_id: u32) -> Result<()> {
        if !self.with_positions {
            return Ok(());
        }
        let Some(overflow) = self.overflow.as_deref_mut() else {
            return Ok(());
        };
        match overflow.open_doc {
            Some(open_doc) if open_doc.doc_id == doc_id => {
                overflow.open_doc = None;
                self.push_tail_entry(doc_id, open_doc.frequency)
            }
            Some(open_doc) => Err(Error::index(format!(
                "attempted to finish doc {} while doc {} is still open",
                doc_id, open_doc.doc_id
            ))),
            None => Ok(()),
        }
    }

    fn push_tail_entry(&mut self, doc_id: u32, frequency: u32) -> Result<()> {
        push_varint(&mut self.tail, doc_id.wrapping_sub(self.last_tail_doc_id));
        push_varint(&mut self.tail, frequency);
        self.last_tail_doc_id = doc_id;
        let tail_len = usize::from(self.tail_len) + 1;
        if tail_len == self.block_size() {
            self.flush_tail_block()
        } else {
            self.tail_len = tail_len as u8;
            Ok(())
        }
    }

    /// Encodes the full tail, which holds exactly `block_size` postings, as a
    /// block.
    fn flush_tail_block(&mut self) -> Result<()> {
        let block_size = self.block_size();
        let mut doc_ids = Vec::with_capacity(block_size);
        let mut frequencies = Vec::with_capacity(block_size);
        self.flush_tail_block_with_scratch(&mut doc_ids, &mut frequencies)
    }

    fn flush_tail_block_with_scratch(
        &mut self,
        doc_ids: &mut Vec<u32>,
        frequencies: &mut Vec<u32>,
    ) -> Result<()> {
        let block_size = self.block_size();
        doc_ids.clear();
        frequencies.clear();
        for (doc_id, frequency) in TailEntries::new(&self.tail, block_size) {
            doc_ids.push(doc_id);
            frequencies.push(frequency);
        }
        let with_positions = self.with_positions;
        let block_scratch = if with_positions {
            block_position_scratch_bytes(frequencies)?
        } else {
            0
        };
        let overflow = self.overflow_mut();
        debug_assert!(
            overflow.open_doc.is_none(),
            "cannot flush a posting block while a document is still open"
        );
        let full_blocks = overflow.full_blocks.get_or_insert_with(Box::default);
        full_blocks
            .encoded_blocks
            .push_full_block(doc_ids, frequencies)?;
        if with_positions {
            full_blocks.max_block_scratch_bytes =
                full_blocks.max_block_scratch_bytes.max(block_scratch);
            let tail_position_block = std::mem::take(&mut overflow.tail_positions).finish();
            full_blocks
                .encoded_position_blocks
                .push_encoded_block(tail_position_block)?;
        }
        self.tail.clear();
        self.tail_len = 0;
        self.last_tail_doc_id = 0;
        Ok(())
    }

    fn collect_entries(&self) -> Vec<(u32, u32, Option<Vec<u32>>)> {
        let mut entries = Vec::with_capacity(self.len());
        self.for_each_entry(|doc_id, frequency, positions| {
            entries.push((doc_id, frequency, positions));
            Ok::<(), ()>(())
        })
        .expect("collecting posting list entries should not fail");
        entries
    }

    fn into_parts(self) -> PostingListParts {
        debug_assert!(self.open_doc().is_none());
        let length = self.len();
        let block_size = self.block_size();
        let (tail_doc_ids, tail_frequencies) = self.tail_entries().unzip();
        let overflow = self.overflow.map(|overflow| *overflow).unwrap_or_default();
        let full_blocks = overflow
            .full_blocks
            .map(|full_blocks| *full_blocks)
            .unwrap_or_default();
        PostingListParts {
            with_positions: self.with_positions,
            posting_tail_codec: self.posting_tail_codec,
            block_size,
            length,
            encoded_blocks: full_blocks.encoded_blocks,
            encoded_position_blocks: full_blocks.encoded_position_blocks,
            tail_doc_ids,
            tail_frequencies,
            tail_position_block: self
                .with_positions
                .then(|| overflow.tail_positions.finish()),
        }
    }

    fn build_position_columns(positions: Option<PostingListPositions>) -> Result<Vec<ArrayRef>> {
        let Some(positions) = positions else {
            return Ok(Vec::new());
        };
        match positions {
            PostingListPositions::Legacy(positions) => Ok(vec![Arc::new(ListArray::try_new(
                Arc::new(Field::new("item", positions.data_type().clone(), true)),
                OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, positions.len() as i32])),
                Arc::new(positions) as ArrayRef,
                None,
            )?) as ArrayRef]),
            PostingListPositions::Shared(positions) => positions.into_columns(),
        }
    }

    fn build_batch(
        length: usize,
        compressed: LargeBinaryArray,
        impacts: Option<ImpactSkipData>,
        max_score: f32,
        schema: SchemaRef,
        positions: Option<PostingListPositions>,
    ) -> Result<RecordBatch> {
        let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0, compressed.len() as i32]));
        let mut columns = vec![
            Arc::new(ListArray::try_new(
                Arc::new(Field::new("item", datatypes::DataType::LargeBinary, true)),
                offsets,
                Arc::new(compressed),
                None,
            )?) as ArrayRef,
            Arc::new(Float32Array::from_iter_values(std::iter::once(max_score))) as ArrayRef,
            Arc::new(UInt32Array::from_iter_values(std::iter::once(
                length as u32,
            ))) as ArrayRef,
        ];
        if schema.field_with_name(IMPACT_COL).is_ok() {
            let impacts = impacts.ok_or_else(|| {
                Error::index(format!(
                    "impact column requested without impact data for posting length {}",
                    length
                ))
            })?;
            let impact_offsets =
                OffsetBuffer::new(ScalarBuffer::from(vec![0, impacts.entries().len() as i32]));
            columns.push(Arc::new(ListArray::try_new(
                Arc::new(Field::new("item", datatypes::DataType::LargeBinary, true)),
                impact_offsets,
                Arc::new(impacts.entries().clone()),
                None,
            )?) as ArrayRef);
        }
        columns.extend(Self::build_position_columns(positions)?);

        let batch = RecordBatch::try_new(schema, columns)?;
        Ok(batch)
    }

    fn build_legacy_positions(&self) -> Result<ListArray> {
        let mut positions_builder = ListBuilder::new(LargeBinaryBuilder::new());
        self.for_each_entry_slice(|_doc_id, frequency, positions| {
            let positions = positions.ok_or_else(|| {
                Error::index(format!(
                    "legacy position writer missing positions for frequency {}",
                    frequency
                ))
            })?;
            let compressed = super::super::encoding::compress_positions(positions)?;
            for block_idx in 0..compressed.len() {
                positions_builder
                    .values()
                    .append_value(compressed.value(block_idx));
            }
            positions_builder.append(true);
            Ok::<(), Error>(())
        })?;
        Ok(positions_builder.finish())
    }

    pub(in super::super) fn append_to_batch_with_docs(
        self,
        docs: &DocSet,
        batch_builder: &mut PostingListBatchBuilder,
        format_version: InvertedListFormatVersion,
    ) -> Result<()> {
        let legacy_positions =
            if self.with_positions && !format_version.uses_shared_position_stream() {
                Some(self.build_legacy_positions()?)
            } else {
                None
            };
        let parts = self.into_parts();
        let length = parts.length as u32;
        let (compressed, shared_positions, max_score, impacts) =
            Self::build_compressed_with_scores_from_parts(parts, docs)?;
        let positions = match legacy_positions {
            Some(positions) => Some(PostingListPositions::Legacy(positions)),
            None => shared_positions.map(PostingListPositions::Shared),
        };
        batch_builder.append(compressed, Some(&impacts), max_score, length, positions)
    }

    fn build_compressed_with_scores_from_parts(
        parts: PostingListParts,
        docs: &DocSet,
    ) -> Result<(
        LargeBinaryArray,
        Option<EncodedPositionBlocks>,
        f32,
        ImpactSkipData,
    )> {
        let PostingListParts {
            with_positions,
            posting_tail_codec,
            length,
            block_size,
            mut encoded_blocks,
            mut encoded_position_blocks,
            tail_doc_ids,
            tail_frequencies,
            tail_position_block,
        } = parts;
        let avgdl = docs.average_length();
        let idf_scale = posting_idf(length, docs.len()) * (K1 + 1.0);
        let mut max_score = f32::MIN;
        let mut doc_ids = Vec::with_capacity(block_size);
        let mut frequencies = Vec::with_capacity(block_size);
        let mut impact_block = Vec::with_capacity(block_size);
        let mut impact_builder =
            ImpactSkipDataBuilder::with_capacity(length.div_ceil(block_size), block_size);

        for index in 0..encoded_blocks.len() {
            let block = encoded_blocks.block(index);
            doc_ids.clear();
            frequencies.clear();
            decode_full_posting_block(block, &mut doc_ids, &mut frequencies, block_size);
            let block_score = compute_block_score_and_impact_block(
                docs,
                avgdl,
                idf_scale,
                doc_ids.iter().copied(),
                frequencies.iter().copied(),
                &mut impact_block,
            );
            impact_builder.append_block(impact_block.as_slice())?;
            max_score = max_score.max(block_score);
            if super::super::encoding::posting_block_score_prefix_len(block_size) > 0 {
                encoded_blocks.set_block_score(index, block_score);
            }
        }

        if !tail_doc_ids.is_empty() {
            let block_score = compute_block_score_and_impact_block(
                docs,
                avgdl,
                idf_scale,
                tail_doc_ids.iter().copied(),
                tail_frequencies.iter().copied(),
                &mut impact_block,
            );
            impact_builder.append_block(impact_block.as_slice())?;
            max_score = max_score.max(block_score);
            encoded_blocks.append_remainder_block_with_codec(
                tail_doc_ids.as_slice(),
                tail_frequencies.as_slice(),
                posting_tail_codec,
                block_size,
            )?;
            if super::super::encoding::posting_block_score_prefix_len(block_size) > 0 {
                encoded_blocks.set_block_score(encoded_blocks.len() - 1, block_score);
            }
            if with_positions {
                encoded_position_blocks.push_encoded_block(
                    tail_position_block
                        .expect("tail position block must exist for postings with positions"),
                )?;
            }
        }

        let impacts = impact_builder.finish()?;
        Ok((
            encoded_blocks.into_array(),
            with_positions.then_some(encoded_position_blocks),
            max_score,
            impacts,
        ))
    }

    fn build_compressed_with_block_scores_from_parts(
        parts: PostingListParts,
        mut block_max_scores: impl Iterator<Item = f32>,
    ) -> Result<(LargeBinaryArray, Option<EncodedPositionBlocks>, f32)> {
        let PostingListParts {
            with_positions,
            posting_tail_codec,
            block_size,
            mut encoded_blocks,
            mut encoded_position_blocks,
            tail_doc_ids,
            tail_frequencies,
            tail_position_block,
            ..
        } = parts;
        let has_score_prefix =
            super::super::encoding::posting_block_score_prefix_len(block_size) > 0;
        let mut max_score = f32::MIN;

        for index in 0..encoded_blocks.len() {
            let block_score = block_max_scores
                .next()
                .ok_or_else(|| Error::index("missing block max score".to_owned()))?;
            max_score = max_score.max(block_score);
            if has_score_prefix {
                encoded_blocks.set_block_score(index, block_score);
            }
        }

        if !tail_doc_ids.is_empty() {
            let block_score = block_max_scores
                .next()
                .ok_or_else(|| Error::index("missing tail block max score".to_owned()))?;
            max_score = max_score.max(block_score);
            encoded_blocks.append_remainder_block_with_codec(
                tail_doc_ids.as_slice(),
                tail_frequencies.as_slice(),
                posting_tail_codec,
                block_size,
            )?;
            if has_score_prefix {
                encoded_blocks.set_block_score(encoded_blocks.len() - 1, block_score);
            }
            if with_positions {
                encoded_position_blocks.push_encoded_block(
                    tail_position_block
                        .expect("tail position block must exist for postings with positions"),
                )?;
            }
        }

        Ok((
            encoded_blocks.into_array(),
            with_positions.then_some(encoded_position_blocks),
            max_score,
        ))
    }

    pub fn to_batch(self, block_max_scores: Vec<f32>) -> Result<RecordBatch> {
        let format_version = InvertedListFormatVersion::from_posting_tail_codec_and_block_size(
            self.posting_tail_codec,
            self.block_size(),
        )?;
        let schema = inverted_list_schema_for_version_with_block_size_and_impacts(
            self.has_positions(),
            format_version,
            self.block_size(),
            false,
        );
        let legacy_positions =
            if self.with_positions && !format_version.uses_shared_position_stream() {
                Some(self.build_legacy_positions()?)
            } else {
                None
            };
        let parts = self.into_parts();
        let length = parts.length;
        let (compressed, shared_positions, max_score) =
            Self::build_compressed_with_block_scores_from_parts(
                parts,
                block_max_scores.into_iter(),
            )?;
        let positions = match legacy_positions {
            Some(positions) => Some(PostingListPositions::Legacy(positions)),
            None => shared_positions.map(PostingListPositions::Shared),
        };
        Self::build_batch(length, compressed, None, max_score, schema, positions)
    }

    pub fn to_batch_with_docs(self, docs: &DocSet, schema: SchemaRef) -> Result<RecordBatch> {
        let format_version = parse_format_version_from_metadata(schema.metadata())?;
        let legacy_positions =
            if self.with_positions && !format_version.uses_shared_position_stream() {
                Some(self.build_legacy_positions()?)
            } else {
                None
            };
        let parts = self.into_parts();
        let length = parts.length;
        let (compressed, shared_positions, max_score, impacts) =
            Self::build_compressed_with_scores_from_parts(parts, docs)?;
        let positions = match legacy_positions {
            Some(positions) => Some(PostingListPositions::Legacy(positions)),
            None => shared_positions.map(PostingListPositions::Shared),
        };
        Self::build_batch(
            length,
            compressed,
            Some(impacts),
            max_score,
            schema,
            positions,
        )
    }

    pub fn remap(&mut self, removed: &[u32]) {
        if removed.is_empty() {
            return;
        }
        let mut cursor = 0;
        let mut new_builder = Self::new_with_posting_tail_codec_and_block_size(
            self.has_positions(),
            self.posting_tail_codec,
            self.block_size(),
        );
        let _ = self.for_each_entry_slice(|doc_id, freq, positions| {
            cursor += removed_before(&removed[cursor..], doc_id);
            if cursor < removed.len() && removed[cursor] == doc_id {
                return Ok::<(), ()>(());
            }
            new_builder.add_slice(doc_id - cursor as u32, freq, positions);
            Ok(())
        });

        *self = new_builder;
    }
}

// Every token starts at the beginning of the removal list. A linear walk costs
// O(tokens * removed documents) for rare tokens near the end of a partition.
// Gallop over large gaps, then bisect only that window; dense postings retain
// constant work for small gaps. Both input lists are in ascending doc-id order.
fn removed_before(removed: &[u32], doc_id: u32) -> usize {
    if removed.first().is_none_or(|&removed| removed >= doc_id) {
        return 0;
    }
    let mut start = 1;
    let mut end = 1;
    while end < removed.len() && removed[end] < doc_id {
        start = end + 1;
        end = end.saturating_mul(2);
    }
    start + removed[start..end.min(removed.len())].partition_point(|&removed| removed < doc_id)
}

pub(super) fn compute_block_score_and_impact_block(
    docs: &DocSet,
    avgdl: f32,
    idf_scale: f32,
    doc_ids: impl Iterator<Item = u32>,
    frequencies: impl Iterator<Item = u32>,
    impact_block: &mut Vec<(u32, u32, u32)>,
) -> f32 {
    impact_block.clear();
    let mut block_max_score = f32::MIN;
    for (doc_id, freq) in doc_ids.zip(frequencies) {
        let doc_len = docs.num_tokens(doc_id);
        let doc_norm = bm25_length_norm(doc_len as f32, avgdl);
        let freq_f32 = freq as f32;
        let score = freq_f32 / (freq_f32 + doc_norm);
        block_max_score = block_max_score.max(score);
        impact_block.push((doc_id, freq, doc_len));
    }
    block_max_score * idf_scale
}

#[cfg(test)]
mod tests {
    use super::*;

    type ExpectedEntry = (u32, u32, Option<Vec<u32>>);

    fn build_posting_list(
        with_positions: bool,
        num_docs: usize,
    ) -> (PostingListBuilder, Vec<ExpectedEntry>) {
        let mut builder = PostingListBuilder::new(with_positions);
        let mut expected = Vec::with_capacity(num_docs);
        for i in 0..num_docs {
            let doc_id = i as u32 * 3 + 1;
            let freq = (i % 4 + 1) as u32;
            if with_positions {
                let positions: Vec<u32> = (0..freq).map(|p| (i as u32) * 10 + p * 2).collect();
                builder.add_slice(doc_id, freq, Some(&positions));
                expected.push((doc_id, freq, Some(positions)));
            } else {
                builder.add_slice(doc_id, freq, None);
                expected.push((doc_id, freq, None));
            }
        }
        (builder, expected)
    }

    #[test]
    fn test_for_each_entry_slice_matches_expected() {
        let block_size = LEGACY_BLOCK_SIZE;
        let doc_counts = [0, 5, block_size, 2 * block_size + 7];

        for with_positions in [false, true] {
            for &num_docs in &doc_counts {
                let (builder, expected) = build_posting_list(with_positions, num_docs);

                let mut sliced = Vec::new();
                builder
                    .for_each_entry_slice(|doc_id, freq, positions| {
                        sliced.push((doc_id, freq, positions.map(<[u32]>::to_vec)));
                        Ok::<(), ()>(())
                    })
                    .unwrap();

                let mut owned = Vec::new();
                builder
                    .for_each_entry(|doc_id, freq, positions| {
                        owned.push((doc_id, freq, positions));
                        Ok::<(), ()>(())
                    })
                    .unwrap();

                assert_eq!(
                    sliced, expected,
                    "slice mismatch for with_positions={with_positions}, num_docs={num_docs}"
                );
                assert_eq!(
                    owned, expected,
                    "owned mismatch for with_positions={with_positions}, num_docs={num_docs}"
                );
                assert_eq!(sliced.len(), num_docs);
            }
        }
    }

    #[test]
    fn test_for_each_entry_slice_short_circuits_on_err() {
        let block_size = LEGACY_BLOCK_SIZE;
        let (builder, _) = build_posting_list(true, 2 * block_size + 7);

        // Stop inside full blocks.
        let mut visited = 0usize;
        let err = builder
            .for_each_entry_slice(|_, _, _| {
                visited += 1;
                if visited == 3 {
                    return Err("stop-in-block");
                }
                Ok(())
            })
            .unwrap_err();
        assert_eq!(err, "stop-in-block");
        assert_eq!(visited, 3);

        // Stop inside tail.
        let stop_at = 2 * block_size + 2;
        let mut visited = 0usize;
        let err = builder
            .for_each_entry_slice(|_, _, _| {
                visited += 1;
                if visited == stop_at {
                    return Err("stop-in-tail");
                }
                Ok(())
            })
            .unwrap_err();
        assert_eq!(err, "stop-in-tail");
        assert_eq!(visited, stop_at);
    }
}
