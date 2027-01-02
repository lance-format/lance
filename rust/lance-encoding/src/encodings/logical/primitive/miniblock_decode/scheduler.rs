// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use arrow_buffer::ScalarBuffer;
use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_core::Result;
use lance_core::cache::{Context, DeepSizeOf, LanceCache, WeakLanceCache};
use lance_core::error::Error;
use lance_core::utils::tokio::spawn_cpu;

use super::super::chunk_index::{ItemCounts, MiniBlockChunkIndex, PrefixSums, RowMapping};
use super::super::repetition_index::RepetitionIndex;
use super::super::structure::{StructuralMetadataIo, StructuralProjection};
use super::super::{
    CachedPageData, LoadedChunk, MINIBLOCK_ALIGNMENT, PageInitialization,
    PageInitializationBuffers, PageLoadTask, StructuralPageScheduler,
};
use super::{DecodeMiniBlockTask, MiniBlockDecoder, load, structure};
use crate::EncodingsIo;
use crate::buffer::LanceBuffer;
use crate::compression::{BlockDecompressor, DecompressionStrategy, MiniBlockDecompressor};
use crate::data::DataBlock;
use crate::decoder::StructuralPageDecoder;
use crate::format::metadata::compressive_encoding::Compression;
use crate::format::{EncodingUtils, metadata};
use crate::repdef::DefinitionInterpretation;

/// Where a mini-block page's buffers are, by role. The scheduler finds its
/// buffers through this, and so does the estimate of what reading a page
/// loads, so a change to the layout reaches both.
#[derive(Debug, Clone, Copy)]
pub struct MiniBlockBuffers {
    /// Offset and size of the chunk metadata: one word per chunk, giving its
    /// size and rows.
    pub chunk_metadata: (u64, u64),
    /// Offset and size of the chunks' encoded values.
    pub chunk_data: (u64, u64),
    /// Offset and size of the dictionary, for dictionary-encoded pages.
    pub dictionary: Option<(u64, u64)>,
    /// Offset and size of the repetition index, for pages that have one.
    pub repetition_index: Option<(u64, u64)>,
    /// Bytes per chunk metadata word.
    pub metadata_word_bytes: u64,
}

/// Touched-chunk summary for a selected sub-range of a flat mini-block page,
/// used internally by `bounded_count` so decoder sizing stays crate-private.
pub(in super::super) struct SelectedPlainMiniBlockStats {
    pub(in super::super) touched_chunks: u64,
    pub(in super::super) max_touched_chunk_items: u64,
    pub(in super::super) max_selected_in_any_chunk: u64,
    pub(in super::super) touched_data_bytes: u64,
}

impl MiniBlockBuffers {
    /// Assigns a page's buffers to their roles from its layout. Fails if the
    /// page has fewer buffers than the layout needs.
    pub fn try_new(
        buffer_offsets_and_sizes: &[(u64, u64)],
        layout: &metadata::MiniBlockLayout,
    ) -> Result<Self> {
        let buffer = |index: usize| {
            buffer_offsets_and_sizes.get(index).copied().ok_or_else(|| {
                Error::invalid_input_source(
                    format!("Mini-block page is missing buffer {index}").into(),
                )
            })
        };
        let repetition_index = if layout.repetition_index_depth > 0 {
            Some(*buffer_offsets_and_sizes.last().ok_or_else(|| {
                Error::invalid_input_source(
                    "Mini-block page has a repetition index but no buffers".into(),
                )
            })?)
        } else {
            None
        };
        Ok(Self {
            chunk_metadata: buffer(0)?,
            chunk_data: buffer(1)?,
            dictionary: layout.dictionary.as_ref().map(|_| buffer(2)).transpose()?,
            repetition_index,
            metadata_word_bytes: if layout.has_large_chunk { 4 } else { 2 },
        })
    }

    /// The number of chunks in the page: one metadata word each.
    pub fn num_chunks(&self) -> u64 {
        (self.chunk_metadata.1 / self.metadata_word_bytes).max(1)
    }

    /// Conservative scratch bound for [`Self::touched_data_ranges`], covering
    /// per-chunk log analysis, byte and row prefix sums, chunk selection flags,
    /// and coalesced output byte ranges before any vector is allocated.
    #[doc(hidden)]
    pub fn touched_data_ranges_workspace(&self) -> Option<u64> {
        let chunks = self.num_chunks();
        usize::try_from(chunks).ok()?;
        chunks.checked_add(1)?.checked_mul(64)?.checked_add(512)
    }

    /// Conservative scratch bound for [`Self::selected_chunk_stats`], covering
    /// per-chunk log analysis, byte and row prefix sums, and per-chunk
    /// selected-row counts without materializing output byte ranges.
    pub(in super::super) fn selected_chunk_stats_workspace(&self) -> Option<u64> {
        let chunks = self.num_chunks();
        usize::try_from(chunks).ok()?;
        chunks.checked_add(1)?.checked_mul(40)?.checked_add(512)
    }

    /// Return touched-chunk statistics for `ranges` in a flat mini-block page.
    pub(in super::super) fn selected_chunk_stats(
        &self,
        layout: &metadata::MiniBlockLayout,
        chunk_metadata: Bytes,
        ranges: &[Range<u64>],
    ) -> Result<SelectedPlainMiniBlockStats> {
        let words = Words::from_bytes(chunk_metadata, layout.has_large_chunk)?;
        let (data_start, data_size) = self.chunk_data;
        let index = build_chunk_index(&words, layout.num_items, data_start, data_size, None)?;
        let num_chunks = words.len();
        let mut selected_in_chunk = vec![0u64; num_chunks];
        for rows in ranges {
            if rows.start < rows.end {
                let first = index.find_chunk(rows.start);
                let last = index.find_chunk(rows.end - 1);
                for (chunk, count) in selected_in_chunk
                    .iter_mut()
                    .enumerate()
                    .take(last + 1)
                    .skip(first)
                {
                    let chunk_start = index.first_row(chunk);
                    let chunk_end = chunk_start.saturating_add(index.items_in_chunk(chunk));
                    let overlap = rows
                        .end
                        .min(chunk_end)
                        .saturating_sub(rows.start.max(chunk_start));
                    *count = count.saturating_add(overlap);
                }
            }
        }
        let mut touched_chunks = 0u64;
        let mut max_touched_chunk_items = 0u64;
        let mut max_selected_in_any_chunk = 0u64;
        let mut touched_data_bytes = 0u64;
        for (chunk, &selected) in selected_in_chunk.iter().enumerate() {
            if selected == 0 {
                continue;
            }
            touched_chunks += 1;
            max_touched_chunk_items = max_touched_chunk_items.max(index.items_in_chunk(chunk));
            max_selected_in_any_chunk = max_selected_in_any_chunk.max(selected);
            let range = index.byte_range(chunk);
            touched_data_bytes = touched_data_bytes
                .checked_add(range.end - range.start)
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "miniblock_metadata",
                        "touched mini-block byte range length overflowed u64",
                    )
                })?;
        }
        Ok(SelectedPlainMiniBlockStats {
            touched_chunks,
            max_touched_chunk_items,
            max_selected_in_any_chunk,
            touched_data_bytes,
        })
    }

    /// Return coalesced file byte ranges in `chunk_data` touched by `ranges`.
    #[doc(hidden)]
    pub fn touched_data_ranges(
        &self,
        layout: &metadata::MiniBlockLayout,
        chunk_metadata: Bytes,
        ranges: &[Range<u64>],
    ) -> Result<Vec<Range<u64>>> {
        let words = Words::from_bytes(chunk_metadata, layout.has_large_chunk)?;
        let (data_start, data_size) = self.chunk_data;
        let index = build_chunk_index(&words, layout.num_items, data_start, data_size, None)?;
        let num_chunks = words.len();
        let mut selected = vec![false; num_chunks];
        let mut selected_count = 0usize;
        for rows in ranges {
            if rows.start < rows.end {
                let first = index.find_chunk(rows.start);
                let last = index.find_chunk(rows.end - 1);
                for flag in &mut selected[first..=last] {
                    if !*flag {
                        *flag = true;
                        selected_count += 1;
                    }
                }
            }
        }
        let mut byte_ranges: Vec<Range<u64>> = Vec::with_capacity(selected_count);
        for (chunk, &is_selected) in selected.iter().enumerate() {
            if !is_selected {
                continue;
            }
            let next = index.byte_range(chunk);
            if let Some(prev) = byte_ranges.last_mut()
                && prev.end >= next.start
            {
                prev.end = prev.end.max(next.end);
            } else {
                byte_ranges.push(next);
            }
        }
        Ok(byte_ranges)
    }
}

#[derive(Debug, Clone)]
pub(super) struct MiniBlockSchedulerDictionary {
    // These come from the protobuf
    pub(super) dictionary_decompressor: Arc<dyn BlockDecompressor>,
    pub(super) dictionary_buf_position_and_size: (u64, u64),
    pub(super) dictionary_data_alignment: u64,
    pub(super) num_dictionary_items: u64,
}

/// State that is loaded once and cached for future lookups
#[derive(Debug)]
pub(super) struct MiniBlockCacheableState {
    /// Compact per-chunk index (byte ranges + row/item mapping) for the page
    pub(super) chunk_index: MiniBlockChunkIndex,
    /// The dictionary for the page, if any
    pub(super) dictionary: Option<Arc<DataBlock>>,
}

impl DeepSizeOf for MiniBlockCacheableState {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.chunk_index.deep_size_of_children(context)
            + self
                .dictionary
                .as_ref()
                .map(|dict| dict.data_size() as usize + dict.dictionary_validation_size())
                .unwrap_or(0)
    }
}

impl CachedPageData for MiniBlockCacheableState {
    fn as_arc_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync + 'static> {
        self
    }
}

/// A scheduler for a page that has been encoded with the mini-block layout
///
/// Scheduling mini-block encoded data is simple in concept and somewhat complex
/// in practice.
///
/// First, during initialization, we load the chunk metadata, the repetition index,
/// and the dictionary (these last two may not be present)
///
/// Then, during scheduling, we use the user's requested row ranges and the repetition
/// index to determine which chunks we need and which rows we need from those chunks.
///
/// For example, if the repetition index is: [50, 3], [50, 0], [10, 0] and the range
/// from the user is 40..60 then we need to:
///
///  - Read the first chunk and skip the first 40 rows, then read 10 full rows, and
///    then read 3 items for the 11th row of our range.
///  - Read the second chunk and read the remaining items in our 11th row and then read
///    the remaining 9 full rows.
///
/// Then, if we are going to decode that in batches of 5, we need to make decode tasks.
/// The first two decode tasks will just need the first chunk.  The third decode task will
/// need the first chunk (for the trailer which has the 11th row in our range) and the second
/// chunk.  The final decode task will just need the second chunk.
///
/// The above prose descriptions are what are represented by `ChunkInstructions` and
/// `ChunkDrainInstructions`.
#[derive(Debug)]
pub struct MiniBlockScheduler {
    // Blob descriptors and sparse item streams are consumed as a unit by their wrapper.
    pub(in super::super) allow_sharding: bool,
    pub(in super::super) structural_projection: Option<StructuralProjection>,
    pub(super) structural_cache: Option<WeakLanceCache>,
    // These come from the protobuf
    pub(in super::super) buffers: MiniBlockBuffers,
    pub(super) priority: u64,
    pub(super) items_in_page: u64,
    pub(super) repetition_index: Option<RepetitionIndex>,
    pub(super) num_buffers: u64,
    pub(super) rep_decompressor: Option<Arc<dyn BlockDecompressor>>,
    pub(super) def_decompressor: Option<Arc<dyn BlockDecompressor>>,
    pub(super) value_decompressor: Arc<dyn MiniBlockDecompressor>,
    pub(super) def_meaning: Arc<[DefinitionInterpretation]>,
    pub(super) dictionary: Option<MiniBlockSchedulerDictionary>,
    // This is set after initialization
    pub(super) page_meta: Option<Arc<MiniBlockCacheableState>>,
    pub(super) has_large_chunk: bool,
}

impl MiniBlockScheduler {
    /// `planar_page_rows` carries the top-level row count only for a 2.3 dense
    /// Planar page. Stable 2.1/2.2 pages pass `None` and keep their historical
    /// row mapping.
    pub(in super::super) fn try_new(
        buffer_offsets_and_sizes: &[(u64, u64)],
        priority: u64,
        planar_page_rows: Option<u64>,
        layout: &metadata::MiniBlockLayout,
        decompressors: &dyn DecompressionStrategy,
    ) -> Result<Self> {
        let buffers = MiniBlockBuffers::try_new(buffer_offsets_and_sizes, layout)?;
        let rep_decompressor = layout
            .rep_compression
            .as_ref()
            .map(|rep_compression| {
                decompressors
                    .create_block_decompressor(rep_compression)
                    .map(Arc::from)
            })
            .transpose()?;
        let def_decompressor = layout
            .def_compression
            .as_ref()
            .map(|def_compression| {
                decompressors
                    .create_block_decompressor(def_compression)
                    .map(Arc::from)
            })
            .transpose()?;
        let def_meaning = layout
            .layers
            .iter()
            .map(|l| EncodingUtils::try_repdef_layer_to_def_interp(*l))
            .collect::<Result<Vec<_>>>()?;
        let value_compression = layout.value_compression.as_ref().ok_or_else(|| {
            Error::corrupt_file_named("miniblock", "value compression descriptor is missing")
        })?;
        let value_decompressor =
            decompressors.create_miniblock_decompressor(value_compression, decompressors)?;

        let dictionary = if let Some(dictionary_encoding) = layout.dictionary.as_ref() {
            let num_dictionary_items = layout.num_dictionary_items;
            let dictionary_compression =
                dictionary_encoding.compression.as_ref().ok_or_else(|| {
                    Error::corrupt_file_named(
                        "miniblock",
                        "dictionary compression descriptor is missing",
                    )
                })?;
            let dictionary_decompressor = decompressors
                .create_block_decompressor(dictionary_encoding)?
                .into();
            let dictionary_data_alignment = match dictionary_compression {
                // The header is two offsets wide, so this aligns the offsets too
                Compression::Variable(variable) => match variable
                    .offsets
                    .as_ref()
                    .and_then(|offsets| offsets.compression.as_ref())
                {
                    Some(Compression::Flat(offsets)) if offsets.bits_per_value == 64 => 8,
                    _ => 4,
                },
                // FSST uses a Variable block with either 32- or 64-bit offsets.
                Compression::Fsst(_) => 8,
                Compression::Flat(_) => 16,
                Compression::General(_) => 1,
                Compression::FixedSizeList(_) => 1,
                // The RLE frame starts with an 8-byte length prefix and slices its
                // values/run-length sub-buffers at byte offsets, so no stricter
                // alignment can be assumed (same reasoning as `General`).  Typed
                // views taken later re-align (copying) as needed.
                Compression::Rle(_) => 1,
                Compression::InlineBitpacking(_) | Compression::OutOfLineBitpacking(_) => {
                    crate::encoder::MIN_PAGE_BUFFER_ALIGNMENT
                }
                _ => {
                    return Err(Error::invalid_input_source(
                        format!(
                            "Unsupported mini-block dictionary encoding: {:?}",
                            dictionary_compression
                        )
                        .into(),
                    ));
                }
            };
            Some(MiniBlockSchedulerDictionary {
                dictionary_decompressor,
                dictionary_buf_position_and_size: buffers
                    .dictionary
                    .ok_or_else(|| Error::internal("Mini-block dictionary buffer is missing"))?,
                dictionary_data_alignment,
                num_dictionary_items,
            })
        } else {
            None
        };

        let repetition_index = if layout.repetition_index_depth > 0
            || layout.repetition_index.is_some()
        {
            let buffer = buffer_offsets_and_sizes.last().copied().ok_or_else(|| {
                Error::corrupt_file_named("miniblock", "repetition index buffer is missing")
            })?;
            let index = match planar_page_rows {
                // A 2.3 dense Planar page declares the rows its index must cover, and
                // its format validator bounds the depth to the u16 chunk level count.
                Some(page_rows) => {
                    let depth = u16::try_from(layout.repetition_index_depth).map_err(|_| {
                        Error::corrupt_file_named(
                            "miniblock repetition index",
                            format!(
                                "index depth {} exceeds the u16 chunk level count",
                                layout.repetition_index_depth
                            ),
                        )
                    })?;
                    RepetitionIndex::flat(buffer, depth, Some(page_rows))?
                }
                // Stable pages keep the narrow stride they were written with and are
                // decoded exactly as before.
                None => RepetitionIndex::flat(buffer, layout.repetition_index_depth as u16, None)?,
            };
            Some(match layout.repetition_index.as_deref() {
                Some(encoding) => index.with_encoding(encoding, buffer_offsets_and_sizes[0].1)?,
                None => index,
            })
        } else {
            None
        };

        Ok(Self {
            buffers,
            allow_sharding: false,
            structural_projection: None,
            structural_cache: None,
            rep_decompressor,
            def_decompressor,
            value_decompressor: value_decompressor.into(),
            repetition_index,
            num_buffers: layout.num_buffers,
            priority,
            items_in_page: layout.num_items,
            dictionary,
            def_meaning: def_meaning.into(),
            page_meta: None,
            has_large_chunk: layout.has_large_chunk,
        })
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum PreambleAction {
    Take,
    Skip,
    Absent,
}

// When we schedule a chunk we use the repetition index (or, if none exists, just the # of items
// in each chunk) to map a user requested range into a set of ChunkInstruction objects which tell
// us how exactly to read from the chunk.
//
// Examples:
//
// | Chunk 0     | Chunk 1   | Chunk 2   | Chunk 3 |
// | xxxxyyyyzzz | zzzzzzzzz | zzzzzzzzz | aaabbcc |
//
// Full read (0..6)
//
// Chunk 0: (several rows, ends with trailer)
//   preamble: absent
//   rows_to_skip: 0
//   rows_to_take: 3 (x, y, z)
//   take_trailer: true
//
// Chunk 1: (all preamble, ends with trailer)
//   preamble: take
//   rows_to_skip: 0
//   rows_to_take: 0
//   take_trailer: true
//
// Chunk 2: (all preamble, no trailer)
//   preamble: take
//   rows_to_skip: 0
//   rows_to_take: 0
//   take_trailer: false
//
// Chunk 3: (several rows, no trailer or preamble)
//   preamble: absent
//   rows_to_skip: 0
//   rows_to_take: 3 (a, b, c)
//   take_trailer: false
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct SparseInstructionSpan {
    pub(in super::super) start_idx: usize,
    pub(in super::super) start_skip: u64,
    pub(in super::super) end_idx: usize,
    pub(in super::super) end_skip: u64,
}

impl SparseInstructionSpan {
    pub(in super::super) fn slice_end(self) -> usize {
        self.end_idx + usize::from(self.end_skip > 0)
    }

    pub(in super::super) fn first_chunk(self, all: &[ChunkInstructions]) -> Result<usize> {
        all.get(self.start_idx)
            .map(|ci| ci.chunk_idx)
            .ok_or_else(|| Error::internal("Non-empty sparse shard has no chunk instructions"))
    }

    pub(in super::super) fn last_chunk(self, all: &[ChunkInstructions]) -> usize {
        let last_idx = if self.end_skip > 0 {
            self.end_idx
        } else {
            self.end_idx - 1
        };
        all[last_idx].chunk_idx
    }

    pub(super) fn materialize(self, all: &[ChunkInstructions]) -> VecDeque<ChunkInstructions> {
        let slice_end = self.slice_end();
        let mut out = VecDeque::with_capacity(slice_end.saturating_sub(self.start_idx));
        for (idx, ci) in all[self.start_idx..slice_end]
            .iter()
            .enumerate()
            .map(|(offset, ci)| (self.start_idx + offset, ci))
        {
            let skip = if idx == self.start_idx {
                self.start_skip
            } else {
                0
            };
            let take_end = if idx == self.end_idx && self.end_skip > 0 {
                self.end_skip
            } else {
                ci.rows_to_take
            };
            let rows_to_take = take_end.saturating_sub(skip);
            let preamble = if skip > 0 && ci.preamble == PreambleAction::Take {
                PreambleAction::Skip
            } else {
                ci.preamble
            };
            out.push_back(ChunkInstructions {
                chunk_idx: ci.chunk_idx,
                preamble,
                rows_to_skip: ci.rows_to_skip + skip,
                rows_to_take,
                take_trailer: ci.take_trailer && take_end == ci.rows_to_take,
            });
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in super::super) struct ChunkInstructions {
    // The index of the chunk to read
    pub(in super::super) chunk_idx: usize,
    // A "preamble" is when a chunk begins with a continuation of the previous chunk's list.  If there
    // is no repetition index there is never a preamble.
    //
    // It's possible for a chunk to be entirely premable.  For example, if there is a really large list
    // that spans several chunks.
    pub(super) preamble: PreambleAction,
    // How many complete rows (not including the preamble or trailer) to skip
    //
    // If this is non-zero then premable must not be Take
    pub(super) rows_to_skip: u64,
    // How many rows to take.  If a row splits across chunks then we will count the row in the first
    // chunk that contains the row.
    pub(super) rows_to_take: u64,
    // A "trailer" is when a chunk ends with a partial list.  If there is no repetition index there is
    // never a trailer.
    //
    // A chunk that is all preamble may or may not have a trailer.
    //
    // If this is true then we want to include the trailer
    pub(super) take_trailer: bool,
}

// First, we schedule a bunch of [`ChunkInstructions`] based on the users ranges.  Then we
// start decoding them, based on a batch size, which might not align with what we scheduled.
//
// This results in `ChunkDrainInstructions` which targets a contiguous slice of a `ChunkInstructions`
//
// So if `ChunkInstructions` is "skip preamble, skip 10, take 50, take trailer" and we are decoding in
// batches of size 10 we might have a `ChunkDrainInstructions` that targets that chunk and has its own
// skip of 17 and take of 10.  This would mean we decode the chunk, skip the preamble and 27 rows, and
// then take 10 rows.
//
// One very confusing bit is that `rows_to_take` includes the trailer.  So if we have two chunks:
//  -no preamble, skip 5, take 10, take trailer
//  -take preamble, skip 0, take 50, no trailer
//
// and we are draining 20 rows then the drain instructions for the first batch will be:
//  - no preamble, skip 0 (from chunk 0), take 11 (from chunk 0)
//  - take preamble (from chunk 1), skip 0 (from chunk 1), take 9 (from chunk 1)
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ChunkDrainInstructions {
    pub(super) chunk_instructions: ChunkInstructions,
    pub(super) rows_to_skip: u64,
    pub(super) rows_to_take: u64,
    pub(super) preamble_action: PreambleAction,
}

impl ChunkInstructions {
    // Given a repetition index and a set of user ranges we need to figure out how to read from the chunks
    //
    // We assume that `user_ranges` are in sorted order and non-overlapping
    //
    // The output will be a set of `ChunkInstructions` which tell us how to read from the chunks
    pub(super) fn schedule_instructions(
        chunk_index: &MiniBlockChunkIndex,
        user_ranges: &[Range<u64>],
    ) -> Vec<Self> {
        // Bind the per-page chunk count once; re-deriving it each iteration
        // costs a width match plus a length read.
        let num_chunks = chunk_index.num_chunks();
        // This is an in-exact capacity guess but pretty good.  The actual capacity can be
        // smaller if instructions are merged.  It can be larger if there are multiple instructions
        // per row which can happen with lists.
        let mut chunk_instructions = Vec::with_capacity(user_ranges.len());

        for user_range in user_ranges {
            let mut rows_needed = user_range.end - user_range.start;
            let mut need_preamble = false;

            // Need to find the first chunk with a first row >= user_range.start.  If there are
            // multiple chunks with the same first row we need to take the first one.
            let mut block_index = chunk_index.find_chunk(user_range.start);

            let mut to_skip = user_range.start - chunk_index.first_row(block_index);

            while rows_needed > 0 || need_preamble {
                // Check if we've gone past the last block (should not happen)
                if block_index >= num_chunks {
                    log::warn!(
                        "schedule_instructions inconsistency: block_index >= num_chunks, exiting early"
                    );
                    break;
                }

                let starts_including_trailer = chunk_index.rows_in_chunk(block_index);
                let has_preamble = chunk_index.has_preamble(block_index);
                let has_trailer = chunk_index.has_trailer(block_index);
                let rows_avail = starts_including_trailer.saturating_sub(to_skip);

                // Handle blocks that are entirely preamble (rows_avail = 0)
                // These blocks have no rows to take but may have a preamble we need
                // We only look for preamble if to_skip == 0 (we're not skipping rows)
                if rows_avail == 0 && to_skip == 0 {
                    if need_preamble {
                        if has_preamble {
                            chunk_instructions.push(Self {
                                chunk_idx: block_index,
                                preamble: PreambleAction::Take,
                                rows_to_skip: 0,
                                rows_to_take: 0,
                                // We still need to look at has_trailer to distinguish between "all preamble
                                // and row ends at end of chunk" and "all preamble and row bleeds into next
                                // chunk".  Both cases will have 0 rows available.
                                take_trailer: has_trailer,
                            });
                            // Continue looking for a preamble only while the row actually
                            // bleeds into the next chunk.  Once the row ends (no trailer),
                            // the next chunk starts a new row and carries no preamble.
                            need_preamble = has_trailer && block_index + 1 < num_chunks;
                        } else {
                            // The previous row ended at the previous chunk boundary, so
                            // there is nothing left to continue.
                            need_preamble = false;
                        }
                    }
                    // Move to next block
                    block_index += 1;
                    continue;
                }

                // Edge case: if rows_avail == 0 but to_skip > 0
                // This theoretically shouldn't happen (binary search should avoid it)
                // but handle it for safety
                if rows_avail == 0 && to_skip > 0 {
                    // This block doesn't have enough rows to skip, move to next block
                    // Adjust to_skip by the number of rows in this block
                    to_skip -= starts_including_trailer;
                    block_index += 1;
                    continue;
                }

                let rows_to_take = rows_avail.min(rows_needed);
                rows_needed -= rows_to_take;

                let mut take_trailer = false;
                let preamble = if has_preamble {
                    if need_preamble {
                        PreambleAction::Take
                    } else {
                        PreambleAction::Skip
                    }
                } else {
                    PreambleAction::Absent
                };

                // Are we taking the trailer?  If so, make sure we mark that we need the preamble
                if rows_to_take == rows_avail && has_trailer {
                    take_trailer = true;
                    need_preamble = true;
                } else {
                    need_preamble = false;
                };

                chunk_instructions.push(Self {
                    preamble,
                    chunk_idx: block_index,
                    rows_to_skip: to_skip,
                    rows_to_take,
                    take_trailer,
                });

                to_skip = 0;
                block_index += 1;
            }
        }

        // If there were multiple ranges we may have multiple instructions for a single chunk.  Merge them now if they
        // are _adjacent_ (i.e. don't merge "take first row of chunk 0" and "take third row of chunk 0" into "take 2
        // rows of chunk 0 starting at 0")
        if user_ranges.len() > 1 {
            // Merge adjacent instructions in place.  `write` indexes the last
            // retained instruction; each following instruction is either folded
            // into it (contiguous within the same chunk) or compacted forward.
            let mut write = 0;
            for read in 1..chunk_instructions.len() {
                let merges = {
                    let last = &chunk_instructions[write];
                    let candidate = &chunk_instructions[read];
                    last.chunk_idx == candidate.chunk_idx
                        && last.rows_to_take + last.rows_to_skip == candidate.rows_to_skip
                };
                if merges {
                    let rows_to_take = chunk_instructions[read].rows_to_take;
                    let take_trailer = chunk_instructions[read].take_trailer;
                    let last = &mut chunk_instructions[write];
                    last.rows_to_take += rows_to_take;
                    last.take_trailer |= take_trailer;
                } else {
                    write += 1;
                    if write != read {
                        chunk_instructions.swap(write, read);
                    }
                }
            }
            chunk_instructions.truncate(write + 1);
        }
        chunk_instructions
    }

    pub(super) fn drain_from_instruction(
        &self,
        rows_desired: &mut u64,
        need_preamble: &mut bool,
        skip_in_chunk: &mut u64,
    ) -> (ChunkDrainInstructions, bool) {
        // If we need the premable then we shouldn't be skipping anything
        debug_assert!(!*need_preamble || *skip_in_chunk == 0);
        let rows_avail = self.rows_to_take - *skip_in_chunk;
        let has_preamble = self.preamble != PreambleAction::Absent;
        let preamble_action = match (*need_preamble, has_preamble) {
            (true, true) => PreambleAction::Take,
            (true, false) => panic!("Need preamble but there isn't one"),
            (false, true) => PreambleAction::Skip,
            (false, false) => PreambleAction::Absent,
        };

        // How many rows are we actually taking in this take step (including the preamble
        // and trailer both as individual rows)
        let rows_taking = if *rows_desired >= rows_avail {
            // We want all the rows.  If there is a trailer we are grabbing it and will need
            // the preamble of the next chunk
            // If there is a trailer and we are taking all the rows then we need the preamble
            // of the next chunk.
            //
            // Also, if this chunk is entirely preamble (rows_avail == 0 && !take_trailer) then we
            // need the preamble of the next chunk.
            *need_preamble = self.take_trailer;
            rows_avail
        } else {
            // We aren't taking all the rows.  Even if there is a trailer we aren't taking
            // it so we will not need the preamble
            *need_preamble = false;
            *rows_desired
        };
        let rows_skipped = *skip_in_chunk;

        // Update the state for the next iteration
        let consumed_chunk = if *rows_desired >= rows_avail {
            *rows_desired -= rows_avail;
            *skip_in_chunk = 0;
            true
        } else {
            *skip_in_chunk += *rows_desired;
            *rows_desired = 0;
            false
        };

        (
            ChunkDrainInstructions {
                chunk_instructions: self.clone(),
                rows_to_skip: rows_skipped,
                rows_to_take: rows_taking,
                preamble_action,
            },
            consumed_chunk,
        )
    }
}

/// Checks that the chunk index maps exactly the requested rows.
///
/// The chunk index comes from the file.  A mismatch means the page's row mapping does not
/// cover the requested rows, so decoding it would produce the wrong number of rows.
pub(super) fn ensure_scheduled_rows(
    num_rows: u64,
    instructions: &[ChunkInstructions],
) -> Result<()> {
    let scheduled_rows = instructions
        .iter()
        .map(|instructions| instructions.rows_to_take)
        .sum::<u64>();
    if num_rows != scheduled_rows {
        return Err(Error::corrupt_file_named(
            "miniblock_metadata",
            format!(
                "Mini-block chunk index maps {num_rows} requested rows to {scheduled_rows} rows"
            ),
        ));
    }
    Ok(())
}

pub(super) enum Words {
    U16(ScalarBuffer<u16>),
    U32(ScalarBuffer<u32>),
}

struct WordsIter<'a> {
    iter: Box<dyn Iterator<Item = u32> + 'a>,
}

impl Words {
    fn len(&self) -> usize {
        match self {
            Self::U16(b) => b.len(),
            Self::U32(b) => b.len(),
        }
    }

    fn iter(&self) -> WordsIter<'_> {
        match self {
            Self::U16(buf) => WordsIter {
                iter: Box::new(buf.iter().map(|&x| x as u32)),
            },
            Self::U32(buf) => WordsIter {
                iter: Box::new(buf.iter().copied()),
            },
        }
    }

    pub(super) fn from_bytes(bytes: Bytes, has_large_chunk: bool) -> Result<Self> {
        let bytes_per_value = if has_large_chunk { 4 } else { 2 };
        if !bytes.len().is_multiple_of(bytes_per_value) {
            return Err(Error::corrupt_file_named(
                "miniblock_metadata",
                "invalid metadata word length",
            ));
        }
        let buffer = LanceBuffer::from_bytes(bytes, bytes_per_value as u64);
        if has_large_chunk {
            Ok(Self::U32(buffer.borrow_to_typed_slice::<u32>()))
        } else {
            Ok(Self::U16(buffer.borrow_to_typed_slice::<u16>()))
        }
    }
}

impl<'a> Iterator for WordsIter<'a> {
    type Item = u32;

    fn next(&mut self) -> Option<Self::Item> {
        self.iter.next()
    }
}

/// Per-chunk leaf value-count analysis derived from the metadata words.
///
/// `values_per_chunk` is the count shared by every non-last chunk (meaningful
/// when `uniform`), and `last_chunk_values` is the final chunk's count.
struct FlatValueCounts {
    logs: Vec<u8>,
    uniform: bool,
    values_per_chunk: u64,
    last_chunk_values: u64,
}

fn analyze_value_counts(words: &Words, items_in_page: u64) -> Result<FlatValueCounts> {
    let num_chunks = words.len();
    let logs = words.iter().map(|w| (w & 0x0F) as u8).collect::<Vec<_>>();
    let mut counted = 0u64;
    for (chunk_index, &log) in logs.iter().take(num_chunks.saturating_sub(1)).enumerate() {
        if log == 0 {
            return Err(Error::corrupt_file_named(
                "miniblock_metadata",
                format!(
                    "non-final chunk {chunk_index} of {num_chunks} has invalid log_num_values=0"
                ),
            ));
        }
        counted = counted.checked_add(1u64 << log).ok_or_else(|| {
            Error::corrupt_file_named(
                "miniblock_metadata",
                format!(
                    "value count overflow at chunk {chunk_index}: counted_values={counted}, \
                     log_num_values={log}, items_in_page={items_in_page}"
                ),
            )
        })?;
    }
    let last_chunk_values = items_in_page.checked_sub(counted).ok_or_else(|| {
        Error::corrupt_file_named(
            "miniblock_metadata",
            format!(
                "non-final chunks account for counted_values={counted}, exceeding \
                 items_in_page={items_in_page}"
            ),
        )
    })?;
    if let Some(&last_log) = logs.last()
        && last_log != 0
        && (1u64 << last_log) != last_chunk_values
    {
        return Err(Error::corrupt_file_named(
            "miniblock_metadata",
            format!(
                "final chunk log_num_values={last_log} does not match \
                 last_chunk_values={last_chunk_values}: counted_values={counted}, \
                 items_in_page={items_in_page}"
            ),
        ));
    }
    let uniform = num_chunks <= 1 || logs[..num_chunks - 1].iter().all(|&log| log == logs[0]);
    // A single-chunk page has no "non-last" chunk to derive a stride from; use the
    // page item count (min 1 so it stays a valid divisor in `find_chunk`).
    let values_per_chunk = if num_chunks <= 1 {
        items_in_page.max(1)
    } else {
        1u64 << logs[0]
    };
    Ok(FlatValueCounts {
        logs,
        uniform,
        values_per_chunk,
        last_chunk_values,
    })
}

/// Iterator over per-chunk value counts for a non-uniform flat page.  Non-last
/// chunks yield `1 << log`; the last yields the validated remaining item count.
fn flat_value_counts_iter(logs: &[u8], last_chunk_values: u64) -> impl Iterator<Item = u64> + '_ {
    let num_chunks = logs.len();
    (0..num_chunks).map(move |i| {
        if i + 1 < num_chunks {
            1u64 << logs[i]
        } else {
            last_chunk_values
        }
    })
}

/// Builds the compact per-chunk index from the metadata words and, for nested
/// pages, a repetition index. The row axis is picked by page shape:
/// `UniformFlat` when all non-last chunks share a value count (fixed-width /
/// bitpacking), `Flat` for non-uniform flat pages (RLE / FSST), else `Nested`.
pub(super) fn build_chunk_index(
    words: &Words,
    items_in_page: u64,
    base: u64,
    data_buf_size: u64,
    repetition_index: Option<(&RepetitionIndex, Option<Bytes>)>,
) -> Result<MiniBlockChunkIndex> {
    let num_chunks = words.len();
    if num_chunks == 0 {
        return Err(Error::corrupt_file_named(
            "miniblock_metadata",
            "mini-block page has no chunk metadata",
        ));
    }
    // Validate item counts before byte sizes because both share a metadata word,
    // and an invalid count must not reach the final-chunk subtraction.
    let value_counts = analyze_value_counts(words, items_in_page)?;

    // Each chunk stores `(divided_bytes + 1) * MINIBLOCK_ALIGNMENT` bytes.  Validate
    // that the metadata covers exactly the recorded data buffer before using its
    // total to select the prefix-sum width.
    let chunk_sizes = || {
        words
            .iter()
            .map(|word| ((word >> 4) as u64 + 1) * MINIBLOCK_ALIGNMENT as u64)
    };
    let chunk_data_size = chunk_sizes().enumerate().try_fold(
        0u64,
        |accumulated_size, (chunk_index, chunk_size)| {
            accumulated_size.checked_add(chunk_size).ok_or_else(|| {
                Error::corrupt_file_named(
                    "miniblock_metadata",
                    format!(
                        "chunk byte sizes overflow at chunk_index={chunk_index}: \
                         accumulated_size={accumulated_size}, chunk_size={chunk_size}, \
                         num_chunks={num_chunks}"
                    ),
                )
            })
        },
    )?;
    if chunk_data_size != data_buf_size {
        return Err(Error::corrupt_file_named(
            "miniblock_metadata",
            format!(
                "chunk byte sizes do not match the data buffer: \
                 chunk_data_size={chunk_data_size}, data_buf_size={data_buf_size}, \
                 num_chunks={num_chunks}"
            ),
        ));
    }
    let byte_starts = PrefixSums::from_deltas(chunk_sizes(), num_chunks, chunk_data_size);

    // Nested pages track rows via the repetition index and keep leaf item counts
    // separately; flat pages have row == value index, so value counts are rows.
    let rows = if let Some((repetition_index, bytes)) = repetition_index {
        let (row_starts, has_trailer) = repetition_index.decode(bytes, num_chunks)?;
        let item_counts = if value_counts.uniform {
            ItemCounts::Uniform {
                values_per_chunk: value_counts.values_per_chunk,
                last_chunk_values: value_counts.last_chunk_values,
            }
        } else {
            ItemCounts::PerChunkLog {
                logs: value_counts.logs,
                last_chunk_values: value_counts.last_chunk_values,
            }
        };
        RowMapping::nested(row_starts, has_trailer, item_counts)
    } else {
        if value_counts.uniform {
            RowMapping::UniformFlat {
                values_per_chunk: value_counts.values_per_chunk,
                last_chunk_values: value_counts.last_chunk_values,
            }
        } else {
            let value_starts = PrefixSums::from_deltas(
                flat_value_counts_iter(&value_counts.logs, value_counts.last_chunk_values),
                num_chunks,
                items_in_page,
            );
            RowMapping::Flat { value_starts }
        }
    };

    Ok(MiniBlockChunkIndex::new(base, byte_starts, rows))
}

/// Visit the full first buffer of each mini-block touched by flat row ranges.
pub(in super::super) fn inspect_miniblock_frames(
    layout: &metadata::MiniBlockLayout,
    buffers: MiniBlockBuffers,
    ranges: &[Range<u64>],
    read: &impl Fn(Range<u64>) -> Result<Bytes>,
    mut visit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    inspect_miniblock_values(layout, buffers, ranges, read, |_, values| {
        let frame = values.first().ok_or_else(|| {
            Error::corrupt_file_named("miniblock_metadata", "compressed chunk has no values")
        })?;
        visit(frame.as_ref())
    })
}

/// Visit the encoded value buffers and row span of each touched flat mini-block.
pub(in super::super) fn inspect_miniblock_values(
    layout: &metadata::MiniBlockLayout,
    buffers: MiniBlockBuffers,
    ranges: &[Range<u64>],
    read: &impl Fn(Range<u64>) -> Result<Bytes>,
    mut visit: impl FnMut(Range<u64>, Vec<LanceBuffer>) -> Result<()>,
) -> Result<()> {
    let (meta_start, meta_size) = buffers.chunk_metadata;
    let words = Words::from_bytes(
        read(meta_start..meta_start + meta_size)?,
        layout.has_large_chunk,
    )?;
    let (data_start, data_size) = buffers.chunk_data;
    let index = build_chunk_index(&words, layout.num_items, data_start, data_size, None)?;

    let mut selected = vec![false; index.num_chunks()];
    for rows in ranges {
        if rows.start < rows.end {
            selected[index.find_chunk(rows.start)..=index.find_chunk(rows.end - 1)].fill(true);
        }
    }
    for (chunk, selected) in selected.into_iter().enumerate() {
        if !selected {
            continue;
        }
        let range = index.byte_range(chunk);
        let buffer = LanceBuffer::from_bytes(read(range)?, 1);
        let sections = DecodeMiniBlockTask::split_miniblock_chunk(
            &buffer,
            layout.rep_compression.is_some(),
            layout.def_compression.is_some(),
            layout.num_buffers,
            layout.has_large_chunk,
        )?;
        let start = index.first_row(chunk);
        visit(
            start..start + index.rows_in_chunk(chunk),
            sections.value_buffers,
        )?;
    }
    Ok(())
}

impl StructuralPageScheduler for MiniBlockScheduler {
    fn set_cache(&mut self, cache: &Arc<LanceCache>) {
        self.structural_cache = (self.structural_projection.is_some()
            && cache.capacity_bytes() != Some(0))
        .then(|| WeakLanceCache::from(cache.as_ref()));
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.def_meaning.len() * std::mem::size_of::<DefinitionInterpretation>()
            + self.value_decompressor.estimated_size_bytes()
            + self.dictionary.as_ref().map_or(0, |dictionary| {
                std::mem::size_of_val(dictionary.dictionary_decompressor.as_ref())
            })
            + self
                .rep_decompressor
                .as_deref()
                .map_or(0, std::mem::size_of_val)
            + self
                .def_decompressor
                .as_deref()
                .map_or(0, std::mem::size_of_val)
    }
    fn init_layout(&self) -> Result<PageInitialization> {
        // We always need to fetch chunk metadata.  We may also need to fetch a dictionary and
        // we may also need to fetch the repetition index.  Here, we gather what buffers we
        // need.
        let (meta_buf_position, meta_buf_size) = self.buffers.chunk_metadata;
        let dictionary_range = self
            .dictionary
            .as_ref()
            .filter(|_| self.structural_projection.is_none())
            .map(|dictionary| {
                dictionary.dictionary_buf_position_and_size.0
                    ..dictionary.dictionary_buf_position_and_size.0
                        + dictionary.dictionary_buf_position_and_size.1
            });
        let repetition_index_range = self
            .repetition_index
            .as_ref()
            .and_then(RepetitionIndex::payload_range);
        Ok(PageInitialization::new([
            Some(meta_buf_position..meta_buf_position + meta_buf_size),
            dictionary_range,
            repetition_index_range,
        ]))
    }

    fn init_from_buffers<'a>(
        &'a mut self,
        buffers: PageInitializationBuffers,
        io: &Arc<dyn EncodingsIo>,
    ) -> BoxFuture<'a, Result<Arc<dyn CachedPageData>>> {
        let (base, data_buf_size) = self.buffers.chunk_data;
        let decode_reservation = io.decode_reservation();

        async move {
            let [meta_bytes, dictionary_bytes, rep_index_bytes] =
                buffers.try_into_array("mini-block")?;
            let meta_bytes = meta_bytes.ok_or_else(|| {
                Error::internal("Mini-block page initialization is missing chunk metadata")
            })?;

            let words = Words::from_bytes(meta_bytes, self.has_large_chunk)?;
            let chunk_index = build_chunk_index(
                &words,
                self.items_in_page,
                base,
                data_buf_size,
                self.repetition_index
                    .as_ref()
                    .map(|index| (index, rep_index_bytes)),
            )?;

            // decode dictionary
            let dictionary = match (self.dictionary.as_ref(), dictionary_bytes) {
                (Some(dictionary), Some(dictionary_data)) => {
                    // Dispatch large dictionary decompression (>= 16 KiB compressed,
                    // ~100us+ CPU) onto the CPU pool so multi-column projections
                    // decompress dictionaries concurrently instead of serially on one
                    // async task; keep small dictionaries inline to avoid pool overhead.
                    const ASYNC_DICTIONARY_DECODE_MIN_BYTES: usize = 16 * 1024;
                    let decompressor = dictionary.dictionary_decompressor.clone();
                    let alignment = dictionary.dictionary_data_alignment;
                    let num_items = dictionary.num_dictionary_items;
                    let decoded = if dictionary_data.len() >= ASYNC_DICTIONARY_DECODE_MIN_BYTES {
                        spawn_cpu(move || {
                            let _decode_reservation = decode_reservation;
                            decompressor.decompress(
                                Some(LanceBuffer::from_bytes(dictionary_data, alignment)),
                                num_items,
                            )
                        })
                        .await?
                    } else {
                        let _decode_reservation = decode_reservation;
                        decompressor.decompress(
                            Some(LanceBuffer::from_bytes(dictionary_data, alignment)),
                            num_items,
                        )?
                    };
                    Some(decoded.into_shared_dictionary())
                }
                (_, None) if self.structural_projection.is_some() => None,
                (None, None) => None,
                _ => {
                    return Err(Error::internal(
                        "Mini-block page initialization dictionary slot does not match its layout",
                    ));
                }
            };

            let page_meta = Arc::new(MiniBlockCacheableState {
                chunk_index,
                dictionary,
            });
            Ok(page_meta as Arc<dyn CachedPageData>)
        }
        .boxed()
    }

    fn try_load(&mut self, data: &Arc<dyn CachedPageData>) -> Result<()> {
        self.page_meta = Some(data.clone().as_arc_any().downcast().map_err(|_| {
            Error::invalid_input_source("Cached mini-block page data has an unexpected type".into())
        })?);
        Ok(())
    }

    fn schedule_ranges(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
    ) -> Result<Vec<PageLoadTask>> {
        self.schedule_ranges_with_context(ranges, io, Default::default())
    }

    fn schedule_ranges_with_context(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        context: super::super::PageSchedulingContext<'_>,
    ) -> Result<Vec<PageLoadTask>> {
        let (load_bytes, split_threshold_bytes) = super::super::simple_page_load_policy(
            lance_core::memory::cached_cgroup_memory_limit_bytes(),
        );
        self.schedule_ranges_with_policy(
            ranges,
            io,
            context.struct_depth,
            load_bytes,
            split_threshold_bytes,
        )
    }
}

impl MiniBlockScheduler {
    pub(in super::super) fn can_shard_for(mut leaf: &arrow_schema::DataType) -> bool {
        let mut inside_fixed_size_list = false;
        // A physical fixed-size list is one item in the chunk index, so its
        // dimension does not affect where a page can be split.
        while let arrow_schema::DataType::FixedSizeList(item, 1..) = leaf {
            inside_fixed_size_list = true;
            leaf = item.data_type();
        }
        let is_fixed_width = |dt: &arrow_schema::DataType| {
            dt.primitive_width().is_some()
                || matches!(
                    dt,
                    arrow_schema::DataType::Boolean | arrow_schema::DataType::FixedSizeBinary(1..)
                )
        };
        let is_variable_width = |dt: &arrow_schema::DataType| {
            matches!(
                dt,
                arrow_schema::DataType::Utf8
                    | arrow_schema::DataType::LargeUtf8
                    | arrow_schema::DataType::Binary
                    | arrow_schema::DataType::LargeBinary
            )
        };
        let is_shardable_dictionary = matches!(
            leaf,
            arrow_schema::DataType::Dictionary(key, value)
                if key.is_integer() && (is_fixed_width(value) || is_variable_width(value))
        );
        // Variable-width and Dictionary leaves shard only when not wrapped in a
        // FixedSizeList. View, Struct, composite Dictionary values, and
        // zero-width FixedSizeList/FixedSizeBinary stay in a single decoder.
        is_fixed_width(leaf)
            || (!inside_fixed_size_list && (is_variable_width(leaf) || is_shardable_dictionary))
    }

    pub(in super::super) fn enable_sharding_for(&mut self, leaf: &arrow_schema::DataType) {
        self.allow_sharding = Self::can_shard_for(leaf);
    }

    /// Returns the follow-up load byte target for a sparse planar `Chunked`
    /// value plane, matching dense MiniBlock policy.
    pub(in super::super) fn sparse_follow_up_bytes(
        &self,
        io: &Arc<dyn EncodingsIo>,
        load_bytes: u64,
    ) -> u64 {
        load::follow_up_bytes(self.buffers.chunk_data.1, io.io_buffer_size(), load_bytes)
    }

    /// Builds and validates `ChunkInstructions` once for all selected sparse
    /// value ordinals.
    pub(in super::super) fn prepare_sparse_instructions(
        &self,
        ordinal_ranges: &[Range<u64>],
    ) -> Result<(u64, Vec<ChunkInstructions>)> {
        let page_meta = self.page_meta.as_ref().ok_or_else(|| {
            Error::internal("Mini-block page was scheduled before its metadata was loaded")
        })?;
        let num_items = ordinal_ranges.iter().try_fold(0u64, |total, range| {
            range
                .end
                .checked_sub(range.start)
                .and_then(|len| total.checked_add(len))
                .ok_or_else(|| {
                    Error::invalid_input(format!("Invalid requested ordinal range {range:?}"))
                })
        })?;
        let instructions =
            ChunkInstructions::schedule_instructions(&page_meta.chunk_index, ordinal_ranges);
        ensure_scheduled_rows(num_items, &instructions)?;
        Ok((num_items, instructions))
    }

    /// Scans forward from `(ci_idx, ci_skip)` over prebuilt `instructions` and
    /// returns the cumulative ordinal cut once unique newly-fetched chunk bytes
    /// exceed `target_bytes`. Returns `None` when all remaining instructions
    /// fit within a single shard.
    ///
    /// When the first newly-fetched chunk already exceeds `target_bytes`, all
    /// consecutive instructions sharing that chunk are consumed before cutting
    /// so callers advance past oversized chunks in a single pass.
    pub(in super::super) fn next_sparse_cut_ordinal(
        &self,
        instructions: &[ChunkInstructions],
        ci_idx: usize,
        ci_skip: u64,
        boundary_chunk: Option<usize>,
        target_bytes: u64,
    ) -> Result<Option<u64>> {
        let page_meta = self.page_meta.as_ref().ok_or_else(|| {
            Error::internal("Mini-block page was scheduled before its metadata was loaded")
        })?;
        let mut bytes = 0u64;
        let mut prev_chunk: Option<usize> = None;
        let mut cum_ords = 0u64;
        let mut last_cut: Option<u64> = None;
        let mut saw_new_chunk = false;
        let mut scan_idx = ci_idx;
        let mut scan_skip = ci_skip;
        while scan_idx < instructions.len() {
            let ci = &instructions[scan_idx];
            let avail = ci.rows_to_take.saturating_sub(scan_skip);
            if prev_chunk != Some(ci.chunk_idx) {
                if prev_chunk.is_some() {
                    if bytes > target_bytes {
                        return Ok(Some(cum_ords));
                    }
                    if saw_new_chunk {
                        last_cut = Some(cum_ords);
                    }
                }
                if boundary_chunk != Some(ci.chunk_idx) {
                    let range = page_meta.chunk_index.byte_range(ci.chunk_idx);
                    bytes = bytes.saturating_add(range.end - range.start);
                    saw_new_chunk = true;
                }
                prev_chunk = Some(ci.chunk_idx);
                if bytes > target_bytes
                    && let Some(cut) = last_cut
                {
                    return Ok(Some(cut));
                }
            }
            cum_ords += avail;
            scan_idx += 1;
            scan_skip = 0;
        }
        Ok(None)
    }

    /// Advances `(*ci_idx, *ci_skip)` forward by exactly `need` ordinals over
    /// `all` without allocating or copying instructions.
    pub(in super::super) fn advance_sparse_cursor(
        all: &[ChunkInstructions],
        ci_idx: &mut usize,
        ci_skip: &mut u64,
        mut need: u64,
    ) -> Result<()> {
        while need > 0 {
            let ci = all.get(*ci_idx).ok_or_else(|| {
                Error::internal("Sparse shard cursor exceeded chunk instructions")
            })?;
            let avail = ci.rows_to_take.saturating_sub(*ci_skip);
            if avail == 0 {
                *ci_idx += 1;
                *ci_skip = 0;
                continue;
            }
            let take = avail.min(need);
            need -= take;
            if take == avail {
                *ci_idx += 1;
                *ci_skip = 0;
            } else {
                *ci_skip += take;
            }
        }
        Ok(())
    }

    /// Schedules a single shard load over a span of a shared
    /// `Arc<Vec<ChunkInstructions>>`, reusing the same backpressure-bypass and
    /// boundary-sharing logic as dense pages without copying instructions.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn schedule_sparse_shard_span(
        &self,
        rows: u64,
        all_instructions: Arc<Vec<ChunkInstructions>>,
        span: SparseInstructionSpan,
        shares_last: bool,
        io: &Arc<dyn EncodingsIo>,
        first: bool,
        boundary: &mut Option<load::Boundary>,
    ) -> Result<PageLoadTask> {
        let page_meta = self.page_meta.as_ref().ok_or_else(|| {
            Error::internal("Mini-block page was scheduled before its metadata was loaded")
        })?;
        Ok(self.schedule_load_inner(
            page_meta,
            rows,
            load::LoadInstructions::Shared {
                all: all_instructions,
                span,
            },
            shares_last,
            io,
            first,
            boundary,
        ))
    }

    #[cfg(test)]
    pub(in super::super) fn num_chunks_for_test(&self) -> usize {
        self.page_meta
            .as_ref()
            .expect("page initialized")
            .chunk_index
            .num_chunks()
    }

    pub(in super::super) fn schedule_ranges_with_policy(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        struct_depth: usize,
        load_bytes: u64,
        split_threshold_bytes: u64,
    ) -> Result<Vec<PageLoadTask>> {
        let num_rows = ranges.iter().try_fold(0u64, |total, range| {
            range
                .end
                .checked_sub(range.start)
                .and_then(|len| total.checked_add(len))
                .ok_or_else(|| {
                    Error::invalid_input(format!("Invalid requested row range {range:?}"))
                })
        })?;

        let page_meta = self.page_meta.as_ref().ok_or_else(|| {
            Error::internal("Mini-block page was scheduled before its metadata was loaded")
        })?;

        let chunk_instructions =
            ChunkInstructions::schedule_instructions(&page_meta.chunk_index, ranges);

        ensure_scheduled_rows(num_rows, &chunk_instructions)?;

        let mut boundary = None;
        if self.allow_sharding
            && num_rows > 1
            && self.buffers.chunk_data.1 > split_threshold_bytes
            // After the leaf, both structs and fixed-size lists are item layers.
            // Only structs preserve row boundaries. Any extra item layer could
            // split a fixed-size list parent across decoders.
            && self.def_meaning.iter().skip(1).filter(|layer| !layer.is_list()).count() == struct_depth
        {
            let loads = load::plan(
                &page_meta.chunk_index,
                chunk_instructions,
                load_bytes,
                load::follow_up_bytes(self.buffers.chunk_data.1, io.io_buffer_size(), load_bytes),
            );
            return Ok(loads
                .into_iter()
                .enumerate()
                .map(|(i, load)| self.schedule_load(page_meta, load, io, i == 0, &mut boundary))
                .collect());
        }

        let load = load::Load {
            rows: num_rows,
            instructions: chunk_instructions,
            shares_last: false,
        };
        Ok(vec![self.schedule_load(
            page_meta,
            load,
            io,
            true,
            &mut boundary,
        )])
    }

    fn schedule_load(
        &self,
        page_meta: &Arc<MiniBlockCacheableState>,
        load: load::Load,
        io: &Arc<dyn EncodingsIo>,
        first: bool,
        boundary: &mut Option<load::Boundary>,
    ) -> PageLoadTask {
        self.schedule_load_inner(
            page_meta,
            load.rows,
            load::LoadInstructions::Owned(load.instructions),
            load.shares_last,
            io,
            first,
            boundary,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_load_inner(
        &self,
        page_meta: &Arc<MiniBlockCacheableState>,
        num_rows: u64,
        load_instructions: load::LoadInstructions,
        shares_last: bool,
        io: &Arc<dyn EncodingsIo>,
        first: bool,
        boundary: &mut Option<load::Boundary>,
    ) -> PageLoadTask {
        let chunk_slice = load_instructions.as_slice();
        let mut chunks_needed =
            Vec::with_capacity(chunk_slice.len().min(page_meta.chunk_index.num_chunks()));
        for ci in chunk_slice {
            if chunks_needed.last().copied() != Some(ci.chunk_idx) {
                chunks_needed.push(ci.chunk_idx);
            }
        }

        let prefix = boundary.take();
        let skip = usize::from(prefix.is_some());
        let chunk_ranges = chunks_needed
            .iter()
            .skip(skip)
            .map(|&i| page_meta.chunk_index.byte_range(i))
            .collect::<Vec<_>>();
        let loaded_chunk_data = if self.structural_projection.is_some() {
            structure::read_chunks(
                StructuralMetadataIo::wrap(io.clone(), self.structural_cache.clone()),
                chunk_ranges,
                self.num_buffers,
                self.rep_decompressor.is_some(),
                self.def_decompressor.is_some(),
                self.has_large_chunk,
                self.priority,
            )
        } else if chunk_ranges.is_empty() {
            futures::future::ready(Ok(Vec::new())).boxed()
        } else if first {
            io.submit_request(chunk_ranges, self.priority)
        } else {
            // As in FullZip, only a consumer waiting for this batch polls
            // a follow-up load. It must make progress even when a sibling
            // holds all the I/O buffer space until the batch is complete.
            let io = io.with_bypass_backpressure().unwrap_or_else(|| io.clone());
            let priority = self.priority;
            async move { io.submit_request(chunk_ranges, priority).await }.boxed()
        };
        let loaded_chunk_data = if shares_last {
            let (read, last) = load::share_last(loaded_chunk_data);
            *boundary = Some(last);
            read
        } else {
            loaded_chunk_data
        };
        let structural_projection = self.structural_projection.clone();

        let rep_decompressor = self.rep_decompressor.clone();
        let def_decompressor = self.def_decompressor.clone();
        let value_decompressor = self.value_decompressor.clone();
        let num_buffers = self.num_buffers;
        let has_large_chunk = self.has_large_chunk;
        let page_meta = page_meta.clone();
        let def_meaning = self.def_meaning.clone();

        let res = async move {
            let prefix = match prefix {
                Some(prefix) => Some(prefix.await?),
                None => None,
            };
            let loaded_chunk_data = loaded_chunk_data.await?;
            if loaded_chunk_data.len() != chunks_needed.len() - skip {
                return Err(Error::internal(
                    "Wrong number of mini-block chunks returned by I/O",
                ));
            }
            let loaded_chunks = chunks_needed
                .into_iter()
                .zip(prefix.into_iter().chain(loaded_chunk_data))
                .map(|(chunk_idx, data)| LoadedChunk {
                    chunk_idx,
                    items_in_chunk: page_meta.chunk_index.items_in_chunk(chunk_idx),
                    data: LanceBuffer::from_bytes(data, 1),
                })
                .collect();

            Ok(Box::new(MiniBlockDecoder {
                structural_projection,
                rep_decompressor,
                def_decompressor,
                value_decompressor,
                def_meaning,
                loaded_chunks,
                instructions: load_instructions.into_deque(),
                offset_in_current_chunk: 0,
                dictionary: page_meta.dictionary.clone(),
                num_rows,
                num_buffers,
                dictionary_max_value_size: Default::default(),
                has_large_chunk,
            }) as Box<dyn StructuralPageDecoder>)
        }
        .boxed();
        PageLoadTask {
            decoder_fut: res,
            num_rows,
        }
    }
}
