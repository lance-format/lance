// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::search_memory::{CacheBacking, PostingAllocations};
use datafusion_execution::memory_pool::MemoryReservation;
use lance_io::read_budget::Reservation;

#[derive(Debug, Clone, DeepSizeOf)]
#[allow(clippy::large_enum_variant)]
pub enum PostingList {
    Plain(PlainPostingList),
    Compressed(CompressedPostingList),
}

impl PostingList {
    pub fn from_batch(
        batch: &RecordBatch,
        max_score: Option<f32>,
        length: Option<u32>,
    ) -> Result<Self> {
        let posting_tail_codec = parse_posting_tail_codec(batch.schema_ref().metadata())?;
        let block_size = parse_posting_block_size(batch.schema_ref().metadata())?;
        Self::from_batch_with_tail_codec(batch, max_score, length, posting_tail_codec, block_size)
    }

    pub fn from_batch_with_tail_codec(
        batch: &RecordBatch,
        max_score: Option<f32>,
        length: Option<u32>,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
    ) -> Result<Self> {
        let positions_layout = if batch.column_by_name(COMPRESSED_POSITION_COL).is_some() {
            PositionsLayout::SharedStream(parse_shared_position_codec(
                batch.schema_ref().metadata(),
            )?)
        } else if batch.column_by_name(POSITION_COL).is_some() {
            PositionsLayout::LegacyPerDoc
        } else {
            PositionsLayout::None
        };
        Self::from_batch_with_tail_codec_and_positions_layout(
            batch,
            max_score,
            length,
            posting_tail_codec,
            block_size,
            positions_layout,
        )
    }

    pub(super) fn from_batch_with_tail_codec_and_positions_layout(
        batch: &RecordBatch,
        max_score: Option<f32>,
        length: Option<u32>,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
        positions_layout: PositionsLayout,
    ) -> Result<Self> {
        match batch.column_by_name(POSTING_COL) {
            Some(_) => {
                debug_assert!(max_score.is_some() && length.is_some());
                let shared_position_codec = match positions_layout {
                    PositionsLayout::SharedStream(codec) => Some(codec),
                    _ => None,
                };
                let posting = CompressedPostingList::from_batch(
                    batch,
                    max_score.unwrap(),
                    length.unwrap(),
                    posting_tail_codec,
                    block_size,
                    shared_position_codec,
                )?;
                Ok(Self::Compressed(posting))
            }
            None => {
                let posting = PlainPostingList::from_batch(batch, max_score);
                Ok(Self::Plain(posting))
            }
        }
    }

    pub fn iter(&self) -> PostingListIterator<'_> {
        PostingListIterator::new(self)
    }

    pub fn has_position(&self) -> bool {
        match self {
            Self::Plain(posting) => posting.positions.is_some(),
            Self::Compressed(posting) => posting.positions.is_some(),
        }
    }

    pub fn has_impacts(&self) -> bool {
        match self {
            Self::Plain(_) => false,
            Self::Compressed(posting) => posting.impacts.is_some(),
        }
    }

    pub fn set_positions(&mut self, positions: CompressedPositionStorage) {
        match self {
            Self::Plain(posting) => match positions {
                CompressedPositionStorage::LegacyPerDoc(positions) => {
                    posting.positions = Some(positions)
                }
                CompressedPositionStorage::SharedStream(_) => {
                    unreachable!("shared position stream is not supported for plain postings")
                }
            },
            Self::Compressed(posting) => {
                posting.positions = Some(positions);
                posting.position_backing = None;
            }
        }
    }

    pub fn take_positions(&mut self) -> Option<CompressedPositionStorage> {
        match self {
            Self::Plain(posting) => posting
                .positions
                .take()
                .map(CompressedPositionStorage::LegacyPerDoc),
            Self::Compressed(posting) => posting.positions.take(),
        }
    }

    pub fn max_score(&self) -> Option<f32> {
        match self {
            Self::Plain(posting) => posting.max_score,
            Self::Compressed(posting) => Some(posting.max_score),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Plain(posting) => posting.len(),
            Self::Compressed(posting) => posting.length as usize,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Estimate peak decoded heap bytes required by [`Self::into_builder`]
    /// without decoding position streams.
    pub(crate) fn estimated_builder_bytes(&self) -> usize {
        let positional_overflow = if self.has_position() {
            std::mem::size_of::<super::posting_builder::PostingListOverflow>().saturating_add(64)
        } else {
            0
        };
        match self {
            Self::Plain(posting) => {
                let base = posting.len().saturating_mul(16);
                let pos_bytes = posting
                    .positions
                    .as_ref()
                    .map_or(0, |p| p.values().len().saturating_mul(8));
                base.saturating_add(pos_bytes)
                    .saturating_add(positional_overflow)
            }
            Self::Compressed(posting) => {
                let base = (posting.length as usize).saturating_mul(16);
                if posting.positions.is_none() {
                    return base;
                }
                let mut total_positions = 0usize;
                let mut max_doc_positions = 0usize;
                let mut max_block_positions = 0usize;
                let mut cur_block_positions = 0usize;
                let mut docs_in_block = 0usize;
                let block_size = posting.block_size.max(1);
                for (_, freq, _) in CompressedPostingListIterator::new(
                    posting.length as usize,
                    posting.blocks.clone(),
                    posting.posting_tail_codec,
                    None,
                    posting.block_size,
                ) {
                    let f = freq as usize;
                    total_positions = total_positions.saturating_add(f);
                    max_doc_positions = max_doc_positions.max(f);
                    cur_block_positions = cur_block_positions.saturating_add(f);
                    docs_in_block += 1;
                    if docs_in_block == block_size {
                        max_block_positions = max_block_positions.max(cur_block_positions);
                        cur_block_positions = 0;
                        docs_in_block = 0;
                    }
                }
                max_block_positions = max_block_positions.max(cur_block_positions);
                // `CompressedPostingListIterator` holds one decoded block
                // (`decoded_positions`, up to `2 * max_block_positions` u32s
                // under `VarintDocDelta` geometric `Vec` growth) plus a per-doc
                // buffer (`OwnedPositionsIter` / `decompress_positions`, up to
                // `2 * max_doc_positions` u32s); `into_builder` copies into
                // `positions_buf` (`max_doc_positions` u32s via `reserve_exact`)
                // while building `PostingListBuilder` (up to
                // `2 * total_positions` u32s including `Vec` growth slack) +
                // `Box<PostingListOverflow>`.
                base.saturating_add(positional_overflow).saturating_add(
                    total_positions
                        .saturating_mul(2)
                        .saturating_add(max_block_positions.saturating_mul(2))
                        .saturating_add(max_doc_positions.saturating_mul(3))
                        .saturating_mul(std::mem::size_of::<u32>()),
                )
            }
        }
    }

    pub fn into_builder(self, docs: &DocSet) -> PostingListBuilder {
        let posting_tail_codec = match &self {
            Self::Plain(_) => PostingTailCodec::Fixed32,
            Self::Compressed(posting) => posting.posting_tail_codec,
        };
        let block_size = match &self {
            Self::Plain(_) => LEGACY_BLOCK_SIZE,
            Self::Compressed(posting) => posting.block_size,
        };
        let mut builder = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            self.has_position(),
            posting_tail_codec,
            block_size,
        );
        let mut positions_buf = Vec::new();
        match self {
            // legacy format
            Self::Plain(posting) => {
                // convert the posting list to the new format:
                // 1. map row ids to doc ids
                // 2. sort the posting list by doc ids
                let doc_ids = docs
                    .row_ids
                    .iter()
                    .enumerate()
                    .map(|(doc_id, row_id)| (*row_id, doc_id as u32))
                    .collect::<HashMap<_, _>>();
                let mut items = Vec::with_capacity(posting.len());
                for (idx, row_id) in posting.row_ids.iter().enumerate() {
                    items.push((doc_ids[row_id], idx));
                }
                items.sort_unstable_by_key(|&(doc_id, _)| doc_id);
                let position_offsets = posting.positions.as_ref().map(|p| p.value_offsets());
                let position_values = posting
                    .positions
                    .as_ref()
                    .map(|p| p.values().as_primitive::<Int32Type>().values());
                for (doc_id, idx) in items {
                    if let (Some(offsets), Some(values)) = (position_offsets, position_values) {
                        let start = offsets[idx] as usize;
                        let end = offsets[idx + 1] as usize;
                        positions_buf.clear();
                        positions_buf.extend(values[start..end].iter().map(|&pos| pos as u32));
                        builder.add_slice(doc_id, positions_buf.len() as u32, Some(&positions_buf));
                    } else {
                        builder.add_slice(doc_id, posting.frequencies[idx] as u32, None);
                    }
                }
            }
            Self::Compressed(posting) => {
                for (doc_id, freq, positions) in posting.iter() {
                    if let Some(positions) = positions {
                        positions_buf.clear();
                        if positions_buf.capacity() < freq as usize {
                            positions_buf.reserve_exact(freq as usize);
                        }
                        positions_buf.extend(positions);
                        builder.add_slice(doc_id, positions_buf.len() as u32, Some(&positions_buf));
                    } else {
                        builder.add_slice(doc_id, freq, None);
                    }
                }
            }
        }
        builder
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct PlainPostingList {
    pub row_ids: ScalarBuffer<u64>,
    pub frequencies: ScalarBuffer<f32>,
    pub max_score: Option<f32>,
    pub positions: Option<ListArray>, // List of Int32
}

impl DeepSizeOf for PlainPostingList {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.row_ids.len() * std::mem::size_of::<u64>()
            + self.frequencies.len() * std::mem::size_of::<f32>()
            + self
                .positions
                .as_ref()
                .map(|positions| sliced_cache_bytes(positions))
                .unwrap_or(0)
    }
}

impl PlainPostingList {
    pub fn new(
        row_ids: ScalarBuffer<u64>,
        frequencies: ScalarBuffer<f32>,
        max_score: Option<f32>,
        positions: Option<ListArray>,
    ) -> Self {
        Self {
            row_ids,
            frequencies,
            max_score,
            positions,
        }
    }

    pub fn from_batch(batch: &RecordBatch, max_score: Option<f32>) -> Self {
        let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().values().clone();
        let frequencies = batch[FREQUENCY_COL]
            .as_primitive::<Float32Type>()
            .values()
            .clone();
        let positions = batch
            .column_by_name(POSITION_COL)
            .map(|col| col.as_list::<i32>().clone());

        Self::new(row_ids, frequencies, max_score, positions)
    }

    pub fn len(&self) -> usize {
        self.row_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn iter(&self) -> PlainPostingListIterator<'_> {
        Box::new(
            self.row_ids
                .iter()
                .zip(self.frequencies.iter())
                .enumerate()
                .map(|(idx, (doc_id, freq))| {
                    (
                        *doc_id,
                        *freq,
                        self.positions.as_ref().map(|p| {
                            let start = p.value_offsets()[idx] as usize;
                            let end = p.value_offsets()[idx + 1] as usize;
                            Box::new(
                                p.values().as_primitive::<Int32Type>().values()[start..end]
                                    .iter()
                                    .map(|pos| *pos as u32),
                            ) as _
                        }),
                    )
                }),
        )
    }

    #[inline]
    pub fn doc(&self, i: usize) -> LocatedDocInfo {
        LocatedDocInfo::new(self.row_ids[i], self.frequencies[i])
    }

    pub fn positions(&self, index: usize) -> Option<Arc<dyn Array>> {
        self.positions
            .as_ref()
            .map(|positions| positions.value(index))
    }

    pub fn max_score(&self) -> Option<f32> {
        self.max_score
    }

    pub fn row_id(&self, i: usize) -> u64 {
        self.row_ids[i]
    }
}

#[derive(Debug)]
pub(super) enum FirstDocsState {
    Standalone(Arc<OnceLock<Box<[u32]>>>),
    /// Zero-allocation inline state for empty (0-block) posting lists.
    InlineEmpty,
    /// Zero-allocation inline state for single-block posting lists so packed
    /// groups do not allocate per-token heap `OnceLock<Box<[u32]>>` slots.
    InlineSingle(OnceLock<[u32; 1]>),
    Packed {
        states: Arc<[OnceLock<Box<[u32]>>]>,
        slot: usize,
        bytes: usize,
    },
}

impl Clone for FirstDocsState {
    fn clone(&self) -> Self {
        match self {
            Self::Standalone(state) => Self::Standalone(state.clone()),
            Self::InlineEmpty => Self::InlineEmpty,
            Self::InlineSingle(state) => {
                let cloned = OnceLock::new();
                if let Some(&first_doc) = state.get() {
                    let _ = cloned.set(first_doc);
                }
                Self::InlineSingle(cloned)
            }
            Self::Packed {
                states,
                slot,
                bytes,
            } => Self::Packed {
                states: states.clone(),
                slot: *slot,
                bytes: *bytes,
            },
        }
    }
}

impl FirstDocsState {
    fn standalone() -> Self {
        Self::Standalone(Arc::new(OnceLock::new()))
    }

    pub(super) fn inline_for_blocks(block_count: usize) -> Self {
        debug_assert!(block_count <= 1);
        if block_count == 0 {
            Self::InlineEmpty
        } else {
            Self::InlineSingle(OnceLock::new())
        }
    }

    pub(super) fn inline_single_initialized(doc_id: u32) -> Self {
        let state = OnceLock::new();
        let _ = state.set([doc_id]);
        Self::InlineSingle(state)
    }

    pub(super) fn packed(states: Arc<[OnceLock<Box<[u32]>>]>, slot: usize, bytes: usize) -> Self {
        debug_assert!(slot < states.len());
        Self::Packed {
            states,
            slot,
            bytes,
        }
    }

    fn add_allocation(&self, block_count: usize, allocations: &mut PostingAllocations) {
        match self {
            Self::Standalone(state) => allocations.add(
                Arc::as_ptr(state) as usize,
                2 * size_of::<usize>()
                    + size_of_val(state.as_ref())
                    + block_count * size_of::<u32>(),
            ),
            Self::Packed { states, bytes, .. } => {
                allocations.add(states.as_ptr() as usize, *bytes);
            }
            Self::InlineEmpty | Self::InlineSingle(_) => {}
        }
    }

    fn capacity_bytes(
        &self,
        block_count: usize,
        context: &mut lance_core::deepsize::Context,
    ) -> usize {
        let state = match self {
            Self::Standalone(state) => state.as_ref(),
            Self::Packed { states, slot, .. } => &states[*slot],
            Self::InlineEmpty | Self::InlineSingle(_) => return 0,
        };
        if context.mark_seen(state as *const _ as usize) {
            std::mem::size_of::<OnceLock<Box<[u32]>>>()
                .saturating_add(block_count.saturating_mul(std::mem::size_of::<u32>()))
        } else {
            0
        }
    }

    #[cfg(test)]
    fn shares_state_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Standalone(lhs), Self::Standalone(rhs)) => Arc::ptr_eq(lhs, rhs),
            (
                Self::Packed {
                    states: lhs_states,
                    slot: lhs_slot,
                    ..
                },
                Self::Packed {
                    states: rhs_states,
                    slot: rhs_slot,
                    ..
                },
            ) => std::ptr::eq(&lhs_states[*lhs_slot], &rhs_states[*rhs_slot]),
            _ => false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompressedPostingList {
    // Only a query view carries pins. Drop them before the allocation identities
    // can be reused by a later read.
    query_pins: Option<Arc<[Arc<MemoryReservation>]>>,
    // A query view's read charges, kept while no cache keeps its bytes in RAM
    // and no pin accounts for them.
    read_charges: Vec<Arc<Reservation>>,
    pub max_score: f32,
    pub length: u32,
    // each binary is a block of compressed data
    // that contains `block_size` doc ids and then `block_size` frequencies,
    // packed by the physical bitpacker matching that block size.
    pub blocks: LargeBinaryArray,
    pub posting_tail_codec: PostingTailCodec,
    pub block_size: usize,
    pub positions: Option<CompressedPositionStorage>,
    pub(crate) impacts: Option<ImpactSkipData>,
    // First doc id per block, baked lazily and shared across per-query clones
    // of the cached list. See `block_first_docs`.
    first_docs: FirstDocsState,
    cache_backing: Option<CacheBacking>,
    position_backing: Option<CacheBacking>,
}

impl PartialEq for CompressedPostingList {
    fn eq(&self, other: &Self) -> bool {
        self.max_score == other.max_score
            && self.length == other.length
            && self.blocks == other.blocks
            && self.posting_tail_codec == other.posting_tail_codec
            && self.block_size == other.block_size
            && self.positions == other.positions
            && self.impacts == other.impacts
    }
}

impl DeepSizeOf for CompressedPostingList {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        sliced_cache_bytes(&self.blocks)
            + self
                .positions
                .as_ref()
                .map(|positions| positions.deep_size_of_children(context))
                .unwrap_or(0)
            + self
                .impacts
                .as_ref()
                .map(|impacts| {
                    sliced_cache_bytes(impacts.entries())
                        .saturating_add(impacts.derived_cache_bytes())
                })
                .unwrap_or(0)
            + self.first_docs.capacity_bytes(self.blocks.len(), context)
    }
}

impl CompressedPostingList {
    pub(crate) fn new(
        blocks: LargeBinaryArray,
        max_score: f32,
        length: u32,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
        positions: Option<CompressedPositionStorage>,
        impacts: Option<ImpactSkipData>,
    ) -> Self {
        debug_assert!(block_size.is_power_of_two());
        Self {
            max_score,
            length,
            blocks,
            posting_tail_codec,
            block_size,
            positions,
            impacts,
            first_docs: FirstDocsState::standalone(),
            cache_backing: None,
            position_backing: None,
            query_pins: None,
            read_charges: Vec::new(),
        }
    }

    /// A view of one slot of a packed posting group, sharing the group's
    /// lazily decoded block heads for multi-block slots and using inline
    /// zero-allocation storage for single-block slots.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_packed_slot(
        blocks: LargeBinaryArray,
        max_score: f32,
        length: u32,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
        impacts: Option<ImpactSkipData>,
        first_docs: FirstDocsState,
    ) -> Self {
        debug_assert!(block_size.is_power_of_two());
        Self {
            max_score,
            length,
            blocks,
            posting_tail_codec,
            block_size,
            positions: None,
            impacts,
            first_docs,
            cache_backing: None,
            position_backing: None,
            query_pins: None,
            read_charges: Vec::new(),
        }
    }

    pub(in super::super) fn with_cache_backing(mut self, backing: Option<CacheBacking>) -> Self {
        self.cache_backing = backing;
        self.position_backing = backing;
        self
    }

    pub(in super::super) fn allocations(&self) -> PostingAllocations {
        let mut allocations = PostingAllocations::default();
        allocations.add_array(&self.blocks, self.cache_backing);
        self.first_docs
            .add_allocation(self.blocks.len(), &mut allocations);
        if let Some(impacts) = &self.impacts {
            allocations.add_array(impacts.entries(), self.cache_backing);
            let (address, bytes) = impacts.retained_allocation();
            allocations.add(address, bytes);
        }
        match &self.positions {
            Some(CompressedPositionStorage::SharedStream(stream)) => {
                stream.add_allocations(&mut allocations, self.position_backing);
            }
            Some(CompressedPositionStorage::LegacyPerDoc(positions)) => {
                allocations.add_array(positions, self.position_backing);
            }
            None => {}
        }
        allocations
    }

    pub(in super::super) fn pin_for_query(&mut self, pins: Vec<Arc<MemoryReservation>>) {
        self.query_pins = Some(pins.into());
        // The pins now account for the bytes.
        self.read_charges.clear();
    }

    /// Block sizes are validated powers of two, so per-doc hot loops derive
    /// block indices with shift/mask instead of runtime division, which is
    /// measurably slower in the iterator advance path.
    #[inline]
    pub(crate) fn block_shift(&self) -> u32 {
        self.block_size.trailing_zeros()
    }

    #[inline]
    pub(crate) fn block_mask(&self) -> usize {
        self.block_size - 1
    }

    pub fn from_batch(
        batch: &RecordBatch,
        max_score: f32,
        length: u32,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
        shared_position_codec: Option<PositionStreamCodec>,
    ) -> Result<Self> {
        debug_assert_eq!(batch.num_rows(), 1);
        let blocks = batch[POSTING_COL]
            .as_list::<i32>()
            .value(0)
            .as_binary::<i64>()
            .clone();
        let positions = if let Some(col) = batch.column_by_name(COMPRESSED_POSITION_COL) {
            let block_offsets = batch[POSITION_BLOCK_OFFSET_COL]
                .as_list::<i32>()
                .value(0)
                .as_primitive::<UInt32Type>()
                .values()
                .to_vec();
            let codec = shared_position_codec.unwrap_or_else(|| {
                parse_shared_position_codec(batch.schema_ref().metadata())
                    .expect("shared position stream codec metadata should be valid")
            });
            Some(CompressedPositionStorage::SharedStream(
                SharedPositionStream::from_arrow(
                    codec,
                    block_offsets,
                    col.as_binary::<i64>().clone(),
                ),
            ))
        } else {
            batch.column_by_name(POSITION_COL).map(|col| {
                CompressedPositionStorage::LegacyPerDoc(
                    col.as_list::<i32>().value(0).as_list::<i32>().clone(),
                )
            })
        };
        let impacts = batch
            .column_by_name(IMPACT_COL)
            .map(|col| {
                let entries = col.as_list::<i32>().value(0).as_binary::<i64>().clone();
                ImpactSkipData::new(entries, blocks.len())
            })
            .transpose()?;

        Ok(Self {
            max_score,
            length,
            blocks,
            posting_tail_codec,
            block_size,
            positions,
            impacts,
            first_docs: FirstDocsState::standalone(),
            cache_backing: None,
            position_backing: None,
            query_pins: None,
            read_charges: Vec::new(),
        })
    }

    pub fn iter(&self) -> CompressedPostingListIterator {
        CompressedPostingListIterator::new(
            self.length as usize,
            self.blocks.clone(),
            self.posting_tail_codec,
            self.positions.clone(),
            self.block_size,
        )
    }

    pub fn block_max_score(&self, block_idx: usize) -> f32 {
        // 256-document blocks store no per-block max score: their impact
        // skip data supplies the tight per-block bound, so callers on that
        // path never reach here. Fall back to the list-level max, which is
        // still a valid (looser) bound for any block.
        if super::super::encoding::posting_block_score_prefix_len(self.block_size) == 0 {
            return self.max_score;
        }
        let block = self.blocks.value(block_idx);
        block[0..4].try_into().map(f32::from_le_bytes).unwrap()
    }

    #[inline]
    pub fn block_least_doc_id(&self, block_idx: usize) -> u32 {
        self.block_first_docs()[block_idx]
    }

    /// Whether each of `doc_ids`, which must be ascending, is in this list.
    ///
    /// Only the blocks that could hold one of them are decoded, and only their doc
    /// id stream, so probing a few documents costs a few blocks rather than the
    /// whole list.
    pub(crate) fn contains_each(&self, doc_ids: &[u32]) -> Vec<bool> {
        debug_assert!(doc_ids.is_sorted());
        let first_docs = self.block_first_docs();
        let num_blocks = self.blocks.len();
        let remainder = self.length as usize % self.block_size;
        let mut buffer = vec![0u32; self.block_size];
        let mut block_doc_ids = Vec::with_capacity(self.block_size);
        let mut decoded_block = None;
        doc_ids
            .iter()
            .map(|&doc_id| {
                // The last block starting at or before `doc_id` is the only one that
                // can hold it.
                let Some(block_idx) = first_docs
                    .partition_point(|&first| first <= doc_id)
                    .checked_sub(1)
                else {
                    return false;
                };
                if decoded_block != Some(block_idx) {
                    block_doc_ids.clear();
                    let block = self.blocks.value(block_idx);
                    if block_idx + 1 == num_blocks && remainder != 0 {
                        super::super::encoding::decompress_posting_remainder_doc_ids(
                            block,
                            remainder,
                            self.posting_tail_codec,
                            self.block_size,
                            &mut block_doc_ids,
                        );
                    } else {
                        super::super::encoding::decompress_posting_block_doc_ids(
                            block,
                            &mut buffer,
                            &mut block_doc_ids,
                            self.block_size,
                        );
                    }
                    decoded_block = Some(block_idx);
                }
                block_doc_ids.binary_search(&doc_id).is_ok()
            })
            .collect()
    }

    fn decode_block_first_doc(&self, block_idx: usize) -> u32 {
        let block = self.blocks.value(block_idx);
        let remainder = self.length as usize % self.block_size;
        if block_idx + 1 == self.blocks.len() && remainder > 0 {
            return super::super::encoding::read_posting_tail_first_doc(
                block,
                self.posting_tail_codec,
                self.block_size,
            );
        }
        let prefix = super::super::encoding::posting_block_score_prefix_len(self.block_size);
        block[prefix..prefix + 4]
            .try_into()
            .map(u32::from_le_bytes)
            .unwrap()
    }

    /// First doc id of every block, decoded once per cached list and shared by
    /// the per-query clones. Block boundary lookups (window bounds, block
    /// binary searches) are hot enough that re-reading the block headers —
    /// and re-decoding the tail block — shows up in profiles.
    pub(crate) fn block_first_docs(&self) -> &[u32] {
        match &self.first_docs {
            FirstDocsState::InlineEmpty => &[],
            FirstDocsState::InlineSingle(state) => state
                .get_or_init(|| [self.decode_block_first_doc(0)])
                .as_slice(),
            FirstDocsState::Standalone(state) => state.get_or_init(|| {
                (0..self.blocks.len())
                    .map(|block_idx| self.decode_block_first_doc(block_idx))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            }),
            FirstDocsState::Packed { states, slot, .. } => states[*slot].get_or_init(|| {
                (0..self.blocks.len())
                    .map(|block_idx| self.decode_block_first_doc(block_idx))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            }),
        }
    }

    #[cfg(test)]
    pub(super) fn shares_first_docs_with(&self, other: &Self) -> bool {
        self.first_docs.shares_state_with(&other.first_docs)
    }

    /// Constant-time proof that two query views share one immutable posting
    /// payload. Cache clones keep the same Arrow buffers; packed-group views
    /// of one slot slice that buffer at the same offset and length. This does
    /// not read posting bytes, unlike [`PartialEq`].
    pub(in crate::scalar::inverted) fn shares_immutable_payload_with(&self, other: &Self) -> bool {
        self.length == other.length
            && self.block_size == other.block_size
            && self.posting_tail_codec == other.posting_tail_codec
            && self.max_score.to_bits() == other.max_score.to_bits()
            && large_binary_same_view(&self.blocks, &other.blocks)
            && impacts_same_view(self.impacts.as_ref(), other.impacts.as_ref())
            && positions_same_view(self.positions.as_ref(), other.positions.as_ref())
    }
}

/// Crate-private zero-Arrow representation of a canonical single-document
/// (`df = 1`) compressed posting list used on internal query hot paths.
///
/// Public boundaries materialize byte-identical [`PostingList::Compressed`]
/// via [`Self::into_compressed_posting_list`].
#[derive(Debug, Clone)]
pub(in crate::scalar::inverted) struct SingletonPostingList {
    // Only a query view carries pins. Declare pins and read charges BEFORE
    // `positions` and `position_backing` (matching `CompressedPostingList` and
    // `search_memory.rs`) so pins drop before allocation identities can be
    // reused by a later read.
    query_pins: Option<Arc<[Arc<MemoryReservation>]>>,
    read_charges: Vec<Arc<Reservation>>,
    pub(in crate::scalar::inverted) doc_id: u32,
    pub(in crate::scalar::inverted) frequency: u32,
    pub(in crate::scalar::inverted) max_score: f32,
    pub(in crate::scalar::inverted) block_size: usize,
    pub(in crate::scalar::inverted) posting_tail_codec: PostingTailCodec,
    pub(in crate::scalar::inverted) impact_norm: Option<u8>,
    pub(in crate::scalar::inverted) positions: Option<CompressedPositionStorage>,
    position_backing: Option<CacheBacking>,
}

impl SingletonPostingList {
    pub(in crate::scalar::inverted) fn new(
        doc_id: u32,
        frequency: u32,
        max_score: f32,
        block_size: usize,
        posting_tail_codec: PostingTailCodec,
        impact_norm: Option<u8>,
    ) -> Self {
        debug_assert!(doc_id != u32::MAX);
        debug_assert!(frequency >= 1);
        debug_assert!(block_size.is_power_of_two());
        Self {
            query_pins: None,
            read_charges: Vec::new(),
            doc_id,
            frequency,
            max_score,
            block_size,
            posting_tail_codec,
            impact_norm,
            positions: None,
            position_backing: None,
        }
    }

    #[inline]
    pub(in crate::scalar::inverted) fn block_shift(&self) -> u32 {
        self.block_size.trailing_zeros()
    }

    /// Scorer-specific upper bound on document weight, matching
    /// `ImpactSkipData::compute_bounds` bit-for-bit (`0.0_f32.max(...)`).
    #[inline]
    pub(in crate::scalar::inverted) fn impact_doc_weight_upper_bound<S: Scorer + ?Sized>(
        &self,
        scorer: &S,
    ) -> Option<f32> {
        self.impact_norm.map(|norm| {
            0.0_f32.max(
                scorer.impact_doc_weight_upper_bound(self.frequency, dequantize_doc_length(norm)),
            )
        })
    }

    /// Scorer-specific impact score bound, matching `ImpactScoreCache::entry_score`
    /// bit-for-bit (including `query_weight <= 0.0 -> 0.0`).
    #[inline]
    pub(in crate::scalar::inverted) fn impact_score<S: Scorer + ?Sized>(
        &self,
        query_weight: f32,
        scorer: &S,
    ) -> Option<f32> {
        self.impact_doc_weight_upper_bound(scorer).map(|weight| {
            if query_weight <= 0.0 {
                0.0
            } else {
                query_weight * weight
            }
        })
    }

    pub(in crate::scalar::inverted) fn has_position(&self) -> bool {
        self.positions.is_some()
    }

    pub(in crate::scalar::inverted) fn hold_read(&mut self, charge: Option<Reservation>) {
        if let Some(charge) = charge {
            self.read_charges.push(Arc::new(charge));
        }
    }

    pub(in crate::scalar::inverted) fn set_cached_positions(&mut self, positions: &Positions) {
        self.positions = Some(positions.0.clone());
        self.position_backing = positions.1;
    }

    pub(in crate::scalar::inverted) fn allocations(&self) -> PostingAllocations {
        let mut allocations = PostingAllocations::default();
        match &self.positions {
            Some(CompressedPositionStorage::SharedStream(stream)) => {
                stream.add_allocations(&mut allocations, self.position_backing);
            }
            Some(CompressedPositionStorage::LegacyPerDoc(positions)) => {
                allocations.add_array(positions, self.position_backing);
            }
            None => {}
        }
        allocations
    }

    pub(in crate::scalar::inverted) fn pin_for_query(&mut self, pins: Vec<Arc<MemoryReservation>>) {
        self.query_pins = Some(pins.into());
        // The pins now account for the bytes.
        self.read_charges.clear();
    }

    pub(in crate::scalar::inverted) fn shares_immutable_payload_with(&self, other: &Self) -> bool {
        self.doc_id == other.doc_id
            && self.frequency == other.frequency
            && self.max_score.to_bits() == other.max_score.to_bits()
            && self.block_size == other.block_size
            && self.posting_tail_codec == other.posting_tail_codec
            && self.impact_norm == other.impact_norm
            && positions_same_view(self.positions.as_ref(), other.positions.as_ref())
    }

    /// Reconstruct a byte-identical [`CompressedPostingList`] for public
    /// [`PostingList`] API boundaries, preserving V2 block score prefixes,
    /// canonical 2-entry `[entry, entry]` impacts, positions, and query pins.
    pub(in crate::scalar::inverted) fn into_compressed_posting_list(self) -> CompressedPostingList {
        let mut block_buf = [0u8; super::super::encoding::MAX_SINGLETON_POSTING_BLOCK_BYTES];
        let block_len = super::super::encoding::encode_singleton_posting_block_into(
            self.doc_id,
            self.frequency,
            self.max_score,
            self.posting_tail_codec,
            self.block_size,
            &mut block_buf,
        );
        let mut block_builder = LargeBinaryBuilder::with_capacity(1, block_len);
        block_builder.append_value(&block_buf[..block_len]);
        let blocks = block_builder.finish();

        let impacts = self.impact_norm.map(|norm| {
            let mut impact_buf = [0u8; super::super::impact::MAX_SINGLETON_IMPACT_ENTRY_BYTES];
            let impact_len = super::super::impact::encode_singleton_impact_entry_into(
                self.doc_id,
                self.frequency,
                norm,
                &mut impact_buf,
            );
            let mut impact_builder = LargeBinaryBuilder::with_capacity(2, impact_len * 2);
            impact_builder.append_value(&impact_buf[..impact_len]);
            impact_builder.append_value(&impact_buf[..impact_len]);
            ImpactSkipData::new(impact_builder.finish(), 1)
                .expect("canonical singleton impact entries are always valid")
        });

        CompressedPostingList {
            query_pins: self.query_pins,
            read_charges: self.read_charges,
            max_score: self.max_score,
            length: 1,
            blocks,
            posting_tail_codec: self.posting_tail_codec,
            block_size: self.block_size,
            positions: self.positions,
            impacts,
            first_docs: FirstDocsState::inline_single_initialized(self.doc_id),
            cache_backing: None,
            position_backing: self.position_backing,
        }
    }
}

/// Crate-private query posting representation avoiding Arrow `LargeBinaryArray`
/// and `ImpactSkipData` materialization for canonical singleton postings while
/// keeping public [`PostingList`] untouched.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub(in crate::scalar::inverted) enum QueryPosting {
    Plain(PlainPostingList),
    Compressed(CompressedPostingList),
    Singleton(SingletonPostingList),
}

impl From<PostingList> for QueryPosting {
    fn from(posting: PostingList) -> Self {
        match posting {
            PostingList::Plain(plain) => Self::Plain(plain),
            PostingList::Compressed(compressed) => Self::Compressed(compressed),
        }
    }
}

impl QueryPosting {
    pub(in crate::scalar::inverted) fn into_posting_list(self) -> PostingList {
        match self {
            Self::Plain(plain) => PostingList::Plain(plain),
            Self::Compressed(compressed) => PostingList::Compressed(compressed),
            Self::Singleton(singleton) => {
                PostingList::Compressed(singleton.into_compressed_posting_list())
            }
        }
    }

    pub(in crate::scalar::inverted) fn hold_read(&mut self, charge: Option<Reservation>) {
        match self {
            Self::Plain(_) => {}
            Self::Compressed(posting) => {
                if let Some(charge) = charge {
                    posting.read_charges.push(Arc::new(charge));
                }
            }
            Self::Singleton(posting) => posting.hold_read(charge),
        }
    }

    pub(in crate::scalar::inverted) fn has_position(&self) -> bool {
        match self {
            Self::Plain(posting) => posting.positions.is_some(),
            Self::Compressed(posting) => posting.positions.is_some(),
            Self::Singleton(posting) => posting.has_position(),
        }
    }

    pub(in crate::scalar::inverted) fn has_impacts(&self) -> bool {
        match self {
            Self::Plain(_) => false,
            Self::Compressed(posting) => posting.impacts.is_some(),
            Self::Singleton(posting) => posting.impact_norm.is_some(),
        }
    }

    pub(in crate::scalar::inverted) fn set_cached_positions(&mut self, positions: &Positions) {
        match self {
            Self::Plain(posting) => match &positions.0 {
                CompressedPositionStorage::LegacyPerDoc(pos) => {
                    posting.positions = Some(pos.clone())
                }
                CompressedPositionStorage::SharedStream(_) => {
                    unreachable!("shared position stream is not supported for plain postings")
                }
            },
            Self::Compressed(posting) => {
                posting.positions = Some(positions.0.clone());
                posting.position_backing = positions.1;
            }
            Self::Singleton(posting) => posting.set_cached_positions(positions),
        }
    }

    pub(in crate::scalar::inverted) fn max_score(&self) -> Option<f32> {
        match self {
            Self::Plain(posting) => posting.max_score,
            Self::Compressed(posting) => Some(posting.max_score),
            Self::Singleton(posting) => Some(posting.max_score),
        }
    }

    pub(in crate::scalar::inverted) fn len(&self) -> usize {
        match self {
            Self::Plain(posting) => posting.len(),
            Self::Compressed(posting) => posting.length as usize,
            Self::Singleton(_) => 1,
        }
    }

    pub(in crate::scalar::inverted) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(in crate::scalar::inverted) fn allocations(&self) -> PostingAllocations {
        match self {
            Self::Plain(_) => PostingAllocations::default(),
            Self::Compressed(posting) => posting.allocations(),
            Self::Singleton(posting) => posting.allocations(),
        }
    }

    pub(in crate::scalar::inverted) fn pin_for_query(&mut self, pins: Vec<Arc<MemoryReservation>>) {
        match self {
            Self::Plain(_) => {}
            Self::Compressed(posting) => posting.pin_for_query(pins),
            Self::Singleton(posting) => posting.pin_for_query(pins),
        }
    }

    pub(in crate::scalar::inverted) fn shares_immutable_payload_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Compressed(lhs), Self::Compressed(rhs)) => {
                lhs.shares_immutable_payload_with(rhs)
            }
            (Self::Singleton(lhs), Self::Singleton(rhs)) => lhs.shares_immutable_payload_with(rhs),
            _ => false,
        }
    }
}

fn large_binary_same_view(left: &LargeBinaryArray, right: &LargeBinaryArray) -> bool {
    left.len() == right.len()
        && left.offset() == right.offset()
        && std::ptr::eq(left.values().as_ptr(), right.values().as_ptr())
        && std::ptr::eq(
            left.value_offsets().as_ptr(),
            right.value_offsets().as_ptr(),
        )
}

fn impacts_same_view(left: Option<&ImpactSkipData>, right: Option<&ImpactSkipData>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => large_binary_same_view(left.entries(), right.entries()),
        _ => false,
    }
}

fn positions_same_view(
    left: Option<&CompressedPositionStorage>,
    right: Option<&CompressedPositionStorage>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (
            Some(CompressedPositionStorage::LegacyPerDoc(left)),
            Some(CompressedPositionStorage::LegacyPerDoc(right)),
        ) => list_same_view(left, right),
        (
            Some(CompressedPositionStorage::SharedStream(left)),
            Some(CompressedPositionStorage::SharedStream(right)),
        ) => {
            left.codec() == right.codec()
                && left.bytes().len() == right.bytes().len()
                && std::ptr::eq(left.bytes().as_ptr(), right.bytes().as_ptr())
                && std::ptr::eq(
                    left.block_offsets().as_ptr(),
                    right.block_offsets().as_ptr(),
                )
        }
        _ => false,
    }
}

fn list_same_view(left: &ListArray, right: &ListArray) -> bool {
    left.len() == right.len()
        && left.offset() == right.offset()
        && std::ptr::eq(
            left.value_offsets().as_ptr(),
            right.value_offsets().as_ptr(),
        )
        && left.values().len() == right.values().len()
        && left.values().offset() == right.values().offset()
        && left
            .values()
            .to_data()
            .buffers()
            .iter()
            .map(|buffer| buffer.as_ptr())
            .eq(right
                .values()
                .to_data()
                .buffers()
                .iter()
                .map(|buffer| buffer.as_ptr()))
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct EncodedBlocks {
    offsets: Vec<u32>,
    bytes: Vec<u8>,
}

impl EncodedBlocks {
    pub(super) fn len(&self) -> usize {
        self.offsets.len()
    }

    pub(super) fn size(&self) -> usize {
        self.offsets.capacity() * std::mem::size_of::<u32>() + self.bytes.capacity()
    }

    pub(super) fn bytes_len(&self) -> usize {
        self.bytes.len()
    }

    pub(super) fn push_growth_bound(&self, added_blocks: usize, added_bytes: usize) -> usize {
        if added_blocks == 0 && added_bytes == 0 {
            return 0;
        }
        let offsets_growth = super::super::builder::memory_pool::vec_growth_bound_bytes::<u32>(
            self.offsets.len(),
            self.offsets.capacity(),
            added_blocks,
        );
        let bytes_growth = super::super::builder::memory_pool::vec_growth_bound_bytes::<u8>(
            self.bytes.len(),
            self.bytes.capacity(),
            added_bytes,
        );
        offsets_growth.saturating_add(bytes_growth)
    }

    pub(super) fn push_full_block(
        &mut self,
        doc_ids: &[u32],
        frequencies: &[u32],
    ) -> Result<usize> {
        let start = self.bytes.len();
        self.offsets.push(start as u32);
        super::super::encoding::encode_full_posting_block_into(
            doc_ids,
            frequencies,
            &mut self.bytes,
        )?;
        Ok(self.bytes.len() - start)
    }

    pub(super) fn block(&self, index: usize) -> &[u8] {
        let (start, end) = self.block_range(index);
        &self.bytes[start..end]
    }

    fn block_range(&self, index: usize) -> (usize, usize) {
        let start = self.offsets[index] as usize;
        let end = self
            .offsets
            .get(index + 1)
            .map(|offset| *offset as usize)
            .unwrap_or(self.bytes.len());
        (start, end)
    }

    /// A constant shift changes only the first doc id of a full block. The
    /// sorted doc-id deltas and frequency payload can be copied as encoded.
    pub(super) fn push_shifted_full_block(
        &mut self,
        block: &[u8],
        doc_id_offset: u32,
        block_size: usize,
    ) -> Result<()> {
        let prefix_len = super::super::encoding::posting_block_score_prefix_len(block_size);
        let first = block
            .get(prefix_len..)
            .and_then(|payload| payload.first_chunk::<4>())
            .copied()
            .map(u32::from_le_bytes)
            .ok_or_else(|| {
                Error::index(format!(
                    "compressed posting block too short ({} bytes) for header shift",
                    block.len()
                ))
            })?;
        let shifted = first.checked_add(doc_id_offset).ok_or_else(|| {
            Error::index(format!(
                "posting block first doc id {first} + offset {doc_id_offset} overflows u32"
            ))
        })?;
        let start = self.bytes.len();
        self.offsets.push(start as u32);
        self.bytes.extend_from_slice(block);
        let first_offset = start + prefix_len;
        self.bytes[first_offset..first_offset + 4].copy_from_slice(&shifted.to_le_bytes());
        Ok(())
    }

    pub(super) fn push_raw_block(&mut self, block: &[u8]) {
        self.offsets.push(self.bytes.len() as u32);
        self.bytes.extend_from_slice(block);
    }

    /// A constant downward shift during remap changes only the first doc id of
    /// a full block. The sorted doc-id deltas and frequency payload are copied
    /// verbatim without decoding or re-encoding.
    pub(super) fn push_shifted_full_block_sub(
        &mut self,
        block: &[u8],
        doc_id_shift: u32,
        block_size: usize,
    ) -> Result<()> {
        let prefix_len = super::super::encoding::posting_block_score_prefix_len(block_size);
        let first = block
            .get(prefix_len..)
            .and_then(|payload| payload.first_chunk::<4>())
            .copied()
            .map(u32::from_le_bytes)
            .ok_or_else(|| {
                Error::index(format!(
                    "compressed posting block too short ({} bytes) for header shift",
                    block.len()
                ))
            })?;
        let shifted = first.checked_sub(doc_id_shift).ok_or_else(|| {
            Error::index(format!(
                "posting block first doc id {first} - shift {doc_id_shift} underflows u32"
            ))
        })?;
        let start = self.bytes.len();
        self.offsets.push(start as u32);
        self.bytes.extend_from_slice(block);
        if doc_id_shift > 0 {
            let first_offset = start + prefix_len;
            self.bytes[first_offset..first_offset + 4].copy_from_slice(&shifted.to_le_bytes());
        }
        Ok(())
    }

    pub(super) fn clear(&mut self) {
        self.offsets.clear();
        self.bytes.clear();
    }

    pub(super) fn set_block_score(&mut self, index: usize, score: f32) {
        let (start, _) = self.block_range(index);
        self.bytes[start..start + 4].copy_from_slice(&score.to_le_bytes());
    }

    pub(super) fn append_remainder_block_with_codec(
        &mut self,
        doc_ids: &[u32],
        frequencies: &[u32],
        codec: PostingTailCodec,
        block_size: usize,
    ) -> Result<()> {
        self.offsets.push(self.bytes.len() as u32);
        super::super::encoding::encode_remainder_posting_block_into(
            doc_ids,
            frequencies,
            codec,
            block_size,
            &mut self.bytes,
        )
    }

    pub(super) fn into_array(mut self) -> LargeBinaryArray {
        let mut offsets = Vec::with_capacity(self.offsets.len() + 1);
        offsets.extend(self.offsets.into_iter().map(i64::from));
        offsets.push(self.bytes.len() as i64);
        LargeBinaryArray::new(
            OffsetBuffer::new(ScalarBuffer::from(offsets)),
            Buffer::from_vec(std::mem::take(&mut self.bytes)),
            None,
        )
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &[u8]> {
        (0..self.len()).map(|index| self.block(index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_into_builder(posting: PostingList, docs: &DocSet) -> PostingListBuilder {
        let posting_tail_codec = match &posting {
            PostingList::Plain(_) => PostingTailCodec::Fixed32,
            PostingList::Compressed(p) => p.posting_tail_codec,
        };
        let block_size = match &posting {
            PostingList::Plain(_) => LEGACY_BLOCK_SIZE,
            PostingList::Compressed(p) => p.block_size,
        };
        let mut builder = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            posting.has_position(),
            posting_tail_codec,
            block_size,
        );
        match posting {
            PostingList::Plain(posting) => {
                struct Item {
                    doc_id: u32,
                    positions: PositionRecorder,
                }
                let doc_ids = docs
                    .row_ids
                    .iter()
                    .enumerate()
                    .map(|(doc_id, row_id)| (*row_id, doc_id as u32))
                    .collect::<HashMap<_, _>>();
                let mut items = Vec::with_capacity(posting.len());
                for (row_id, freq, positions) in posting.iter() {
                    let freq = freq as u32;
                    let positions = match positions {
                        Some(positions) => {
                            PositionRecorder::Position(positions.collect::<Vec<_>>().into())
                        }
                        None => PositionRecorder::Count(freq),
                    };
                    items.push(Item {
                        doc_id: doc_ids[&row_id],
                        positions,
                    });
                }
                items.sort_unstable_by_key(|item| item.doc_id);
                for item in items {
                    builder.add(item.doc_id, item.positions);
                }
            }
            PostingList::Compressed(posting) => {
                for (doc_id, freq, positions) in posting.iter() {
                    let positions = match positions {
                        Some(positions) => {
                            PositionRecorder::Position(positions.collect::<Vec<_>>().into())
                        }
                        None => PositionRecorder::Count(freq),
                    };
                    builder.add(doc_id, positions);
                }
            }
        }
        builder
    }

    fn make_docs(num_docs: usize) -> DocSet {
        let mut docs = DocSet::default();
        for i in 0..num_docs {
            docs.append(i as u64 * 7 + 3, 100);
        }
        docs
    }

    fn make_plain(
        row_ids: Vec<u64>,
        freqs: Vec<f32>,
        doc_positions: Option<Vec<Vec<i32>>>,
    ) -> PostingList {
        let positions = doc_positions.map(|lists| {
            let mut offsets = Vec::with_capacity(lists.len() + 1);
            let mut values = Vec::new();
            offsets.push(0i32);
            for list in lists {
                values.extend(list);
                offsets.push(values.len() as i32);
            }
            let values_arr = Arc::new(arrow_array::Int32Array::from(values));
            let field = Arc::new(arrow_schema::Field::new(
                "item",
                arrow_schema::DataType::Int32,
                true,
            ));
            ListArray::new(field, OffsetBuffer::new(offsets.into()), values_arr, None)
        });
        PostingList::Plain(PlainPostingList::new(
            row_ids.into(),
            freqs.into(),
            Some(1.0),
            positions,
        ))
    }

    fn make_compressed(
        entries: &[(u32, u32, Option<&[u32]>)],
        with_positions: bool,
        shared_stream: bool,
    ) -> PostingList {
        let (tail_codec, block_size) = if shared_stream {
            (PostingTailCodec::VarintDelta, 256)
        } else {
            (PostingTailCodec::Fixed32, LEGACY_BLOCK_SIZE)
        };
        let mut builder = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            with_positions,
            tail_codec,
            block_size,
        );
        for &(doc_id, freq, positions) in entries {
            builder.add_slice(doc_id, freq, positions);
        }
        let num_blocks = entries.len().div_ceil(block_size);
        let batch = builder.to_batch(vec![1.0; num_blocks]).unwrap();
        let max_score = batch[MAX_SCORE_COL].as_primitive::<Float32Type>().value(0);
        let length = batch[LENGTH_COL].as_primitive::<UInt32Type>().value(0);
        PostingList::from_batch(&batch, Some(max_score), Some(length)).unwrap()
    }

    fn assert_builder_eq(
        actual: PostingListBuilder,
        expected: PostingListBuilder,
        block_size: usize,
    ) {
        let actual_len = actual.len();
        let expected_len = expected.len();
        assert_eq!(actual_len, expected_len);
        let num_blocks = actual_len.div_ceil(block_size);
        let actual_batch = actual.to_batch(vec![1.0; num_blocks]).unwrap();
        let expected_batch = expected.to_batch(vec![1.0; num_blocks]).unwrap();
        assert_eq!(actual_batch, expected_batch);
    }

    #[test]
    fn test_into_builder_plain_matches_reference() {
        let docs = make_docs(10);

        // Empty plain posting without positions.
        let empty = make_plain(vec![], vec![], None);
        assert_builder_eq(
            empty.clone().into_builder(&docs),
            reference_into_builder(empty, &docs),
            LEGACY_BLOCK_SIZE,
        );

        // Empty plain posting with positions.
        let empty_pos = make_plain(vec![], vec![], Some(vec![]));
        assert_builder_eq(
            empty_pos.clone().into_builder(&docs),
            reference_into_builder(empty_pos, &docs),
            LEGACY_BLOCK_SIZE,
        );

        // Unsorted row_ids without positions.
        let no_pos = make_plain(vec![52, 3, 24, 10], vec![3.0, 1.0, 5.0, 2.0], None);
        assert_builder_eq(
            no_pos.clone().into_builder(&docs),
            reference_into_builder(no_pos, &docs),
            LEGACY_BLOCK_SIZE,
        );

        // Unsorted row_ids with empty, single, and multiple positions (including freq mismatch).
        let with_pos = make_plain(
            vec![52, 3, 24, 10],
            vec![2.0, 1.0, 9.0, 4.0],
            Some(vec![vec![1, 5, 9, 12], vec![7], vec![], vec![0, 2]]),
        );
        assert_builder_eq(
            with_pos.clone().into_builder(&docs),
            reference_into_builder(with_pos, &docs),
            LEGACY_BLOCK_SIZE,
        );
    }

    #[test]
    fn test_into_builder_compressed_matches_reference() {
        let docs = make_docs(300);

        for (shared_stream, block_size) in [(false, LEGACY_BLOCK_SIZE), (true, 256)] {
            // Without positions across multiple blocks.
            let no_pos_entries: Vec<(u32, u32, Option<&[u32]>)> =
                (0..270u32).map(|i| (i * 2, (i % 5) + 1, None)).collect();
            let posting = make_compressed(&no_pos_entries, false, shared_stream);
            assert_builder_eq(
                posting.clone().into_builder(&docs),
                reference_into_builder(posting, &docs),
                block_size,
            );

            // With positions including empty, single, and multi-position docs across blocks.
            let pos_vecs: Vec<Vec<u32>> = (0..270u32)
                .map(|i| match i % 4 {
                    0 => vec![],
                    1 => vec![i * 3],
                    2 => vec![i, i + 2, i + 5],
                    _ => (0..10).map(|j| i * 2 + j * 3).collect(),
                })
                .collect();
            let pos_entries: Vec<(u32, u32, Option<&[u32]>)> = pos_vecs
                .iter()
                .enumerate()
                .map(|(i, v)| (i as u32 * 2, v.len() as u32, Some(v.as_slice())))
                .collect();
            let posting = make_compressed(&pos_entries, true, shared_stream);
            assert_builder_eq(
                posting.clone().into_builder(&docs),
                reference_into_builder(posting, &docs),
                block_size,
            );
        }
    }
}
