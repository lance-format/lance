// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt::Debug;
use std::ops::Range;
use std::sync::{Arc, OnceLock};
use std::{iter, vec};

use arrow_buffer::{ArrowNativeType, ScalarBuffer};
#[cfg(feature = "bitpacking")]
use bytemuck::Pod;
#[cfg(feature = "bitpacking")]
use lance_bitpacking::BitPackingUninit;
use lance_core::Result;
use lance_core::error::Error;
use lance_core::utils::bit::pad_bytes;

use super::structure::StructuralProjection;
use crate::buffer::LanceBuffer;
use crate::compression::{
    BlockDecompressor, MiniBlockDecompressor, SelectedVariableRanges, VariableWidthOffsets,
};
#[cfg(feature = "bitpacking")]
use crate::data::{BlockInfo, FixedWidthDataBlock};
use crate::data::{DataBlock, DataBlockBuilder, DictionaryDataBlock, VariableWidthBlock};
use crate::decoder::{DecodePageTask, DecodedPage, VariablePageDecodePlan};
use crate::encodings::physical::binary::{append_selected_variable_ranges, checked_legacy_offsets};
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::bitpacking::InlineBitpacking;
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::integer_bitpacking::IntegerMiniBlockDecompressor;
use crate::encodings::physical::try_vec_with_capacity;
use crate::repdef::{DefinitionInterpretation, LevelBuffer, RepDefUnraveler};

mod binary_slices;
mod decoder;
mod load;
mod repdef_cursor;
mod scheduler;
mod single_fixed;
mod structure;

use decoder::MiniBlockDecoder;
pub(super) use load::Boundary;
use repdef_cursor::ChunkRepDefCursor;
use scheduler::{ChunkDrainInstructions, PreambleAction, Words, build_chunk_index};
pub(super) use scheduler::{ChunkInstructions, SparseInstructionSpan};
pub use scheduler::{MiniBlockBuffers, MiniBlockScheduler};
#[cfg(test)]
use scheduler::{MiniBlockCacheableState, MiniBlockSchedulerDictionary, ensure_scheduled_rows};
pub(super) use scheduler::{inspect_miniblock_frames, inspect_miniblock_values};

/// Decoder-owned workspace for scheduling and draining `touched_chunks` and
/// `num_ranges` in `MiniBlockDecoder` + `DecodeMiniBlockTask`, derived directly
/// from `std::mem::size_of` of the owning decoder's own state types.
pub(super) fn miniblock_selected_decoder_workspace(
    num_chunks: u64,
    touched_chunks: u64,
    num_ranges: u64,
) -> Option<u64> {
    // `MiniBlockCacheableState::chunk_index`: byte + optional row prefix sums
    // (`Vec<u64>` each) plus transient `logs: Vec<u8>` during initialization.
    let chunk_index_bytes = num_chunks
        .checked_add(1)?
        .checked_mul((2 * std::mem::size_of::<u64>() + std::mem::size_of::<u8>()) as u64)?;
    let inst_slots = touched_chunks
        .checked_add(num_ranges)?
        .checked_next_power_of_two()?
        .max(4);
    let chunk_slots = touched_chunks.max(1).checked_next_power_of_two()?.max(4);
    // `MiniBlockDecoder::instructions` + `DecodeMiniBlockTask::instructions`,
    // `MiniBlockDecoder::loaded_chunks` + `DecodeMiniBlockTask::chunks`, and
    // transient `io_ranges: Vec<Range<u64>>` during scheduling.
    let inst_bytes = inst_slots.checked_mul(
        (std::mem::size_of::<ChunkInstructions>() + std::mem::size_of::<ChunkDrainInstructions>())
            as u64,
    )?;
    let chunk_bytes = chunk_slots.checked_mul(
        (2 * std::mem::size_of::<LoadedChunk>() + std::mem::size_of::<Range<u64>>()) as u64,
    )?;
    chunk_index_bytes
        .checked_add(inst_bytes)?
        .checked_add(chunk_bytes)
}

use super::chunk_index::MiniBlockChunkIndex;
#[cfg(test)]
use super::repetition_index::RepetitionIndex;
use super::{LoadedChunk, MAX_LEGACY_RLE_LEVELS, MINIBLOCK_ALIGNMENT, StructuralPageScheduler};

/// A mini-block chunk that has been decoded and decompressed
#[cfg(test)]
#[derive(Debug, Clone)]
struct DecodedMiniBlockChunk {
    rep: Option<ScalarBuffer<u16>>,
    def: Option<ScalarBuffer<u16>>,
    values: DataBlock,
}

/// The raw sections of a serialized mini-block chunk.
struct MiniBlockChunkSections {
    num_levels: u16,
    rep: Option<LanceBuffer>,
    def: Option<LanceBuffer>,
    value_buffers: Vec<LanceBuffer>,
}

#[derive(Debug)]
enum CachedVariableChunk {
    Selected(SelectedVariableRanges),
    ItemRanges(Vec<Range<u64>>),
}

#[derive(Debug)]
struct CachedVariablePlan {
    plan: VariablePageDecodePlan,
    repbuf: Option<LevelBuffer>,
    defbuf: Option<LevelBuffer>,
    chunks: Vec<CachedVariableChunk>,
}

/// A task to decode a one or more mini-blocks of data into an output batch
///
/// Note: Two batches might share the same mini-block of data.  When this happens
/// then each batch gets a copy of the block and each batch decodes the block independently.
///
/// This means we have duplicated work but it is necessary to avoid having to synchronize
/// the decoding of the block. (TODO: test this theory)
#[derive(Debug)]
struct DecodeMiniBlockTask {
    structural_projection: Option<StructuralProjection>,
    rep_decompressor: Option<Arc<dyn BlockDecompressor>>,
    def_decompressor: Option<Arc<dyn BlockDecompressor>>,
    value_decompressor: Arc<dyn MiniBlockDecompressor>,
    dictionary_data: Option<Arc<DataBlock>>,
    def_meaning: Arc<[DefinitionInterpretation]>,
    num_buffers: u64,
    max_visible_level: u16,
    // One input reference per touched chunk, even for thousands of disjoint ranges.
    chunks: Vec<LoadedChunk>,
    instructions: Vec<ChunkDrainInstructions>,
    has_large_chunk: bool,
    // Lazily populated only when variable_decode_plan is queried.
    variable_plan: OnceLock<Option<CachedVariablePlan>>,
}

impl DecodeMiniBlockTask {
    fn groups(&self) -> impl Iterator<Item = (&LoadedChunk, &[ChunkDrainInstructions])> {
        let groups = self
            .instructions
            .chunk_by(|a, b| a.chunk_instructions.chunk_idx == b.chunk_instructions.chunk_idx);
        self.chunks.iter().zip(groups)
    }

    // Rebase each validated table directly into the final offsets. Keep payload
    // views until their exact combined size is known, then copy each just once.
    fn join_binary_chunks<T: ArrowNativeType + Ord + Into<u64>>(
        &self,
        max_offset: u64,
    ) -> Result<DataBlock> {
        let count = self.chunks.iter().try_fold(1u64, |count, chunk| {
            count
                .checked_add(chunk.items_in_chunk)
                .filter(|_| chunk.items_in_chunk < (chunk.data.len() / size_of::<T>()) as u64)
                .ok_or_else(|| {
                    Error::corrupt_file_named("binary mini-block", "invalid offset count")
                })
        })?;
        let mut offsets = try_vec_with_capacity::<T>(count, "binary offsets")?;
        offsets.push(T::default());
        let mut payloads = Vec::with_capacity(self.chunks.len());
        let mut base = 0usize;
        for chunk in &self.chunks {
            let (_, _, buffers) = self.decode_chunk_sections(&chunk.data)?;
            let [buffer] = buffers.as_slice() else {
                return Err(Error::corrupt_file_named(
                    "binary mini-block",
                    "expected one value buffer",
                ));
            };
            let table = checked_legacy_offsets::<T>(buffer, chunk.items_in_chunk)?;
            let start = table[0].as_usize();
            let len = table[table.len() - 1].as_usize() - start;
            let end = base
                .checked_add(len)
                .filter(|&n| n <= isize::MAX as usize && n as u64 <= max_offset)
                .ok_or_else(|| {
                    Error::not_supported(format!(
                        "joined binary payload exceeds offset limit {max_offset}"
                    ))
                })?;
            // Every intermediate offset is bounded by the checked last offset.
            offsets.extend(
                table[1..]
                    .iter()
                    .map(|&offset| T::usize_as((offset.as_usize() - start) + base)),
            );
            payloads.push(buffer.slice_with_length(start, len));
            base = end;
        }
        Ok(DataBlock::VariableWidth(VariableWidthBlock {
            data: LanceBuffer::concat(&payloads),
            offsets: LanceBuffer::reinterpret_vec(offsets),
            num_values: count - 1,
            bits_per_offset: (size_of::<T>() * 8) as u8,
            block_info: Default::default(),
        }))
    }

    fn compact_binary_values(
        mut values: VariableWidthBlock,
        input: LanceBuffer,
    ) -> VariableWidthBlock {
        let payload_len = values.data.len();
        let payload_range = (values.data.as_ptr() as usize)
            .checked_sub(input.as_ptr() as usize)
            .and_then(|start| start.checked_add(payload_len).map(|end| start..end))
            .filter(|range| range.end <= input.len());
        let Some(payload_range) = payload_range else {
            values.data = values.data.deep_copy();
            values.offsets = values.offsets.deep_copy();
            return values;
        };

        // Release codec views before asking Arrow to prove unique, standard,
        // unsliced ownership. Capacity alone cannot prove ownership: custom
        // owners may hide a larger allocation behind a short visible slice.
        if values.num_values == 1 {
            values.offsets = values.offsets.deep_copy();
        }
        values.data = LanceBuffer::empty();
        let payload = match input.into_buffer().into_vec::<u8>() {
            // Complete interleaved chunks have independent rebased offsets.
            // Bound retained overhead to the stored offsets and chunk framing.
            Ok(input)
                if values.num_values > 1
                    && input.capacity() == input.len()
                    && input.len() - payload_len <= values.offsets.len().saturating_add(64) =>
            {
                values.data =
                    LanceBuffer::from(input).slice_with_length(payload_range.start, payload_len);
                return values;
            }
            Ok(mut input) if input.capacity() <= payload_len.saturating_add(64) => {
                input.copy_within(payload_range, 0);
                input.truncate(payload_len);
                input
            }
            Ok(input) => input[payload_range].to_vec(),
            Err(input) => input.as_slice()[payload_range].to_vec(),
        };
        values.data = LanceBuffer::from(payload);
        values
    }

    #[cfg(feature = "bitpacking")]
    fn decode_inline_bitpacking<T: ArrowNativeType + BitPackingUninit + Pod + Default>(
        &self,
    ) -> Result<DecodedPage> {
        let num_values = self
            .instructions
            .iter()
            .try_fold(0_u64, |total, instruction| {
                total.checked_add(instruction.rows_to_take)
            })
            .ok_or_else(|| {
                Error::corrupt_file_named("mini-block", "selected value count overflow")
            })?;
        let capacity = usize::try_from(num_values).map_err(|_| {
            Error::corrupt_file_named("mini-block", "selected value count exceeds usize")
        })?;
        let output_bytes = capacity
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| {
                Error::corrupt_file_named("mini-block", "decoded output size overflow")
            })?;
        if output_bytes > isize::MAX as usize {
            return Err(Error::corrupt_file_named(
                "mini-block",
                format!("decoded output size {output_bytes} exceeds isize::MAX"),
            ));
        }
        let mut output = Vec::<T>::with_capacity(capacity);
        let mut scratch = Vec::<T>::new();
        let mut defbuf: Option<LevelBuffer> = None;

        if let Some(def_decompressor) = &self.def_decompressor {
            self.decode_inline_bitpacking_nullable::<T>(
                def_decompressor.as_ref(),
                &mut output,
                &mut scratch,
                &mut defbuf,
            )?;
        } else {
            let header_size: usize = if self.has_large_chunk { 6 } else { 4 };
            let payload_start = header_size
                .checked_add(pad_bytes::<MINIBLOCK_ALIGNMENT>(header_size))
                .ok_or_else(|| {
                    Error::corrupt_file_named("mini-block", "payload offset overflow")
                })?;
            for (chunk, group) in self.groups() {
                let header = chunk.data.get(..header_size).ok_or_else(|| {
                    Error::corrupt_file_named(
                        "mini-block",
                        format!(
                            "one-buffer header needs {header_size} bytes, got {}",
                            chunk.data.len()
                        ),
                    )
                })?;
                let payload_size = if self.has_large_chunk {
                    u32::from_le_bytes(header[2..6].try_into().map_err(|_| {
                        Error::corrupt_file_named("mini-block", "truncated large buffer size")
                    })?) as usize
                } else {
                    u16::from_le_bytes(header[2..4].try_into().map_err(|_| {
                        Error::corrupt_file_named("mini-block", "truncated buffer size")
                    })?) as usize
                };
                let payload_end = payload_start.checked_add(payload_size).ok_or_else(|| {
                    Error::corrupt_file_named("mini-block", "payload end overflow")
                })?;
                let payload = chunk.data.get(payload_start..payload_end).ok_or_else(|| {
                    Error::corrupt_file_named(
                        "mini-block",
                        format!(
                            "payload ends at {payload_end}, beyond chunk size {}",
                            chunk.data.len()
                        ),
                    )
                })?;

                let group_rows = group
                    .iter()
                    .fold(0_u64, |acc, inst| acc.saturating_add(inst.rows_to_take));
                InlineBitpacking::append_selected_ranges(
                    payload,
                    chunk.items_in_chunk,
                    group.iter().map(Self::bitpacked_selection),
                    group_rows,
                    &mut output,
                    &mut scratch,
                )?;
            }
        }

        let fixed = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(output),
            bits_per_value: (std::mem::size_of::<T>() * 8) as u64,
            num_values,
            block_info: BlockInfo::new(),
        };
        let repdef = RepDefUnraveler::new(None, defbuf, self.def_meaning.clone(), num_values);
        let data = if let Some(dictionary) = &self.dictionary_data {
            DataBlock::Dictionary(DictionaryDataBlock::from_parts(
                fixed,
                dictionary.as_ref().clone(),
            ))
        } else {
            DataBlock::FixedWidth(fixed)
        };
        Ok(DecodedPage { data, repdef })
    }

    #[cfg(feature = "bitpacking")]
    fn bitpacked_selection(instruction: &ChunkDrainInstructions) -> Result<Range<u64>> {
        let start = instruction
            .rows_to_skip
            .checked_add(instruction.chunk_instructions.rows_to_skip)
            .ok_or_else(|| Error::corrupt_file_named("mini-block", "selection start overflow"))?;
        let end = start
            .checked_add(instruction.rows_to_take)
            .ok_or_else(|| Error::corrupt_file_named("mini-block", "selection end overflow"))?;
        Ok(start..end)
    }

    #[cfg(feature = "bitpacking")]
    fn decode_single_level_value(
        def_decompressor: &dyn BlockDecompressor,
        def_bytes: &LanceBuffer,
        num_levels: u64,
        index: usize,
        defbuf: &mut Option<LevelBuffer>,
    ) -> Result<bool> {
        let Some(level_res) =
            def_decompressor.decompress_single_u16(def_bytes.as_ref(), num_levels, index)
        else {
            return Ok(false);
        };
        let level = level_res?;
        if level != 0 {
            let mut levels = vec![0u16; 1];
            levels[0] = level;
            *defbuf = Some(LevelBuffer::from(levels));
        }
        Ok(true)
    }

    #[cfg(feature = "bitpacking")]
    fn decode_inline_bitpacking_nullable<T: ArrowNativeType + BitPackingUninit + Pod + Default>(
        &self,
        def_decompressor: &dyn BlockDecompressor,
        output: &mut Vec<T>,
        scratch: &mut Vec<T>,
        defbuf: &mut Option<LevelBuffer>,
    ) -> Result<()> {
        let has_large_chunk = self.has_large_chunk;
        let mut level_offset = 0usize;
        for (chunk, group) in self.groups() {
            let sections =
                Self::split_miniblock_chunk(&chunk.data, false, true, 1, has_large_chunk)?;
            let num_levels = Self::resolve_num_levels(
                None,
                None,
                Some(def_decompressor),
                sections.def.as_ref(),
                sections.num_levels,
            )?;

            // Fast path for a single-row selection in this chunk: decode only
            // the single definition level instead of materializing all levels.
            if self.instructions.len() == 1
                && group[0].rows_to_take == 1
                && let Some(def_bytes) = sections.def.as_ref()
            {
                let instruction = &group[0];
                let start = instruction
                    .rows_to_skip
                    .checked_add(instruction.chunk_instructions.rows_to_skip)
                    .ok_or_else(|| {
                        Error::corrupt_file_named("mini-block", "selection start overflow")
                    })?;
                if start >= num_levels {
                    return Err(Error::corrupt_file_named(
                        "miniblock_levels",
                        format!(
                            "level selection {}..{} exceeds {} decoded definition levels",
                            start,
                            start + 1,
                            num_levels
                        ),
                    ));
                }
                if Self::decode_single_level_value(
                    def_decompressor,
                    def_bytes,
                    num_levels,
                    start as usize,
                    defbuf,
                )? {
                    let payload = sections.value_buffers.into_iter().next().ok_or_else(|| {
                        Error::corrupt_file_named("mini-block", "missing inline bitpacking buffer")
                    })?;
                    InlineBitpacking::append_selected_ranges(
                        &payload,
                        chunk.items_in_chunk,
                        std::iter::once(Ok(start..start + 1)),
                        1,
                        output,
                        scratch,
                    )?;
                    continue;
                }
            }

            let def = sections
                .def
                .map(|def_bytes| Self::decode_levels(def_decompressor, def_bytes, num_levels))
                .transpose()?;
            let payload = sections.value_buffers.into_iter().next().ok_or_else(|| {
                Error::corrupt_file_named("mini-block", "missing inline bitpacking buffer")
            })?;

            let group_rows = group
                .iter()
                .fold(0_u64, |acc, inst| acc.saturating_add(inst.rows_to_take));
            let selections = group.iter().map(|instruction| {
                let Range { start, end } = Self::bitpacked_selection(instruction)?;
                if let Some(def_buf) = &def
                    && (end as usize) > def_buf.len()
                {
                    return Err(Error::corrupt_file_named(
                        "miniblock_levels",
                        format!(
                            "level selection {}..{} exceeds {} decoded definition levels",
                            start,
                            end,
                            def_buf.len()
                        ),
                    ));
                }
                Self::extend_levels(start..end, defbuf, &def, level_offset);
                level_offset += (end - start) as usize;
                Ok(start..end)
            });
            InlineBitpacking::append_selected_ranges(
                &payload,
                chunk.items_in_chunk,
                selections,
                group_rows,
                output,
                scratch,
            )?;
        }
        Ok(())
    }

    #[cfg(feature = "bitpacking")]
    fn decode_integer_bitpacking<T: crate::encodings::physical::integer_bitpacking::Word>(
        &self,
    ) -> Result<DecodedPage> {
        let num_values = self
            .instructions
            .iter()
            .try_fold(0_u64, |total, instruction| {
                total.checked_add(instruction.rows_to_take)
            })
            .ok_or_else(|| {
                Error::corrupt_file_named("mini-block", "selected value count overflow")
            })?;
        let capacity = usize::try_from(num_values).map_err(|_| {
            Error::corrupt_file_named("mini-block", "selected value count exceeds usize")
        })?;
        if capacity
            .checked_mul(std::mem::size_of::<T>())
            .is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return Err(Error::corrupt_file_named(
                "mini-block",
                "selected value buffer size exceeds allocation limit",
            ));
        }
        // Defer full allocation until each chunk validates its range bounds so
        // corrupt instruction row counts fail with an error rather than OOM/panic.
        let mut output = Vec::<T>::new();
        let mut defbuf: Option<LevelBuffer> = None;
        let has_large_chunk = self.has_large_chunk;
        let mut chunk_ranges = Vec::new();

        if let Some(def_decompressor) = &self.def_decompressor {
            let mut level_offset = 0usize;
            for (chunk, group) in self.groups() {
                let sections =
                    Self::split_miniblock_chunk(&chunk.data, false, true, 1, has_large_chunk)?;
                let num_levels = Self::resolve_num_levels(
                    None,
                    None,
                    Some(def_decompressor.as_ref()),
                    sections.def.as_ref(),
                    sections.num_levels,
                )?;

                if self.instructions.len() == 1
                    && group[0].rows_to_take == 1
                    && let Some(def_bytes) = sections.def.as_ref()
                {
                    let instruction = &group[0];
                    let start = instruction
                        .rows_to_skip
                        .checked_add(instruction.chunk_instructions.rows_to_skip)
                        .ok_or_else(|| {
                            Error::corrupt_file_named("mini-block", "selection start overflow")
                        })?;
                    if start >= num_levels {
                        return Err(Error::corrupt_file_named(
                            "miniblock_levels",
                            format!(
                                "level selection {}..{} exceeds {} decoded definition levels",
                                start,
                                start + 1,
                                num_levels
                            ),
                        ));
                    }
                    if Self::decode_single_level_value(
                        def_decompressor.as_ref(),
                        def_bytes,
                        num_levels,
                        start as usize,
                        &mut defbuf,
                    )? {
                        let payload =
                            sections.value_buffers.into_iter().next().ok_or_else(|| {
                                Error::corrupt_file_named(
                                    "mini-block",
                                    "missing integer bitpacking buffer",
                                )
                            })?;
                        IntegerMiniBlockDecompressor::append_selected::<T>(
                            &payload,
                            chunk.items_in_chunk,
                            start..start + 1,
                            &mut output,
                        )?;
                        continue;
                    }
                }

                let def = sections
                    .def
                    .map(|def_bytes| {
                        Self::decode_levels(def_decompressor.as_ref(), def_bytes, num_levels)
                    })
                    .transpose()?;
                let payload = sections.value_buffers.into_iter().next().ok_or_else(|| {
                    Error::corrupt_file_named("mini-block", "missing integer bitpacking buffer")
                })?;

                chunk_ranges.clear();
                for instruction in group {
                    let start = instruction
                        .rows_to_skip
                        .checked_add(instruction.chunk_instructions.rows_to_skip)
                        .ok_or_else(|| {
                            Error::corrupt_file_named("mini-block", "selection start overflow")
                        })?;
                    let end = start.checked_add(instruction.rows_to_take).ok_or_else(|| {
                        Error::corrupt_file_named("mini-block", "selection end overflow")
                    })?;
                    if let Some(def_buf) = &def
                        && (end as usize) > def_buf.len()
                    {
                        return Err(Error::corrupt_file_named(
                            "miniblock_levels",
                            format!(
                                "level selection {}..{} exceeds {} decoded definition levels",
                                start,
                                end,
                                def_buf.len()
                            ),
                        ));
                    }
                    Self::extend_levels(start..end, &mut defbuf, &def, level_offset);
                    level_offset += (end - start) as usize;
                    chunk_ranges.push(start..end);
                }
                IntegerMiniBlockDecompressor::append_selected_ranges::<T>(
                    &payload,
                    chunk.items_in_chunk,
                    &chunk_ranges,
                    &mut output,
                )?;
            }
        } else {
            let header_size: usize = if has_large_chunk { 6 } else { 4 };
            let payload_start = header_size
                .checked_add(pad_bytes::<MINIBLOCK_ALIGNMENT>(header_size))
                .ok_or_else(|| {
                    Error::corrupt_file_named("mini-block", "payload offset overflow")
                })?;
            for (chunk, group) in self.groups() {
                let header = chunk.data.get(..header_size).ok_or_else(|| {
                    Error::corrupt_file_named(
                        "mini-block",
                        format!(
                            "one-buffer header needs {header_size} bytes, got {}",
                            chunk.data.len()
                        ),
                    )
                })?;
                let payload_size = if has_large_chunk {
                    u32::from_le_bytes(header[2..6].try_into().map_err(|_| {
                        Error::corrupt_file_named("mini-block", "truncated large buffer size")
                    })?) as usize
                } else {
                    u16::from_le_bytes(header[2..4].try_into().map_err(|_| {
                        Error::corrupt_file_named("mini-block", "truncated buffer size")
                    })?) as usize
                };
                let payload_end = payload_start.checked_add(payload_size).ok_or_else(|| {
                    Error::corrupt_file_named("mini-block", "payload end overflow")
                })?;
                let payload = chunk.data.get(payload_start..payload_end).ok_or_else(|| {
                    Error::corrupt_file_named(
                        "mini-block",
                        format!(
                            "payload ends at {payload_end}, beyond chunk size {}",
                            chunk.data.len()
                        ),
                    )
                })?;

                if group.len() == 1 {
                    let instruction = &group[0];
                    let start = instruction
                        .rows_to_skip
                        .checked_add(instruction.chunk_instructions.rows_to_skip)
                        .ok_or_else(|| {
                            Error::corrupt_file_named("mini-block", "selection start overflow")
                        })?;
                    let end = start.checked_add(instruction.rows_to_take).ok_or_else(|| {
                        Error::corrupt_file_named("mini-block", "selection end overflow")
                    })?;
                    IntegerMiniBlockDecompressor::append_selected::<T>(
                        payload,
                        chunk.items_in_chunk,
                        start..end,
                        &mut output,
                    )?;
                } else {
                    chunk_ranges.clear();
                    for instruction in group {
                        let start = instruction
                            .rows_to_skip
                            .checked_add(instruction.chunk_instructions.rows_to_skip)
                            .ok_or_else(|| {
                                Error::corrupt_file_named("mini-block", "selection start overflow")
                            })?;
                        let end = start.checked_add(instruction.rows_to_take).ok_or_else(|| {
                            Error::corrupt_file_named("mini-block", "selection end overflow")
                        })?;
                        chunk_ranges.push(start..end);
                    }
                    IntegerMiniBlockDecompressor::append_selected_ranges::<T>(
                        payload,
                        chunk.items_in_chunk,
                        &chunk_ranges,
                        &mut output,
                    )?;
                }
            }
        }

        let fixed = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(output),
            bits_per_value: (std::mem::size_of::<T>() * 8) as u64,
            num_values,
            block_info: BlockInfo::new(),
        };
        let repdef = RepDefUnraveler::new(None, defbuf, self.def_meaning.clone(), num_values);
        Ok(DecodedPage {
            data: DataBlock::FixedWidth(fixed),
            repdef,
        })
    }

    fn chunk_payload_bound(&self, chunk: &LoadedChunk, bytes_per_offset: u64) -> Option<u64> {
        let sections = Self::split_miniblock_chunk(
            &chunk.data,
            self.rep_decompressor.is_some(),
            self.def_decompressor.is_some(),
            self.num_buffers,
            self.has_large_chunk,
        )
        .ok()?;
        let decoded = self.value_decompressor.decoded_bytes_from_chunk(
            &sections.value_buffers,
            0,
            chunk.items_in_chunk,
        )?;
        // The builder allocates offsets separately. A codec bound can include
        // padding, but the offset table itself never belongs in the payload.
        let offsets = chunk
            .items_in_chunk
            .checked_add(1)?
            .checked_mul(bytes_per_offset)?;
        let payload = decoded.checked_sub(offsets)?;
        // Length prefixes are untrusted and some codecs return loose bounds.
        // Never reserve more speculatively than one doubling of the stored size.
        (payload <= (chunk.data.len() as u64).checked_mul(2)?).then_some(payload)
    }

    fn builder_capacity(
        &self,
        first_block: &DataBlock,
        mut selections: impl ExactSizeIterator<Item = Range<u64>>,
    ) -> Option<u64> {
        if selections.len() == self.instructions.len() {
            // All ranges have been mapped to items. Count overlaps once per
            // output occurrence, excluding gaps in the decoded span.
            if let DataBlock::VariableWidth(values) = first_block {
                return values.selected_ranges_data_len(selections.map(|range| {
                    Some(usize::try_from(range.start).ok()?..usize::try_from(range.end).ok()?)
                }));
            }
            let count = selections.try_fold(0_u64, |total, range| {
                total.checked_add(range.end - range.start)
            })?;
            return self.value_decompressor.decoded_size_bytes(count);
        }

        // Without repetition, even nullable rows map one-to-one to items.
        // Otherwise let the builder grow rather than decoding future levels.
        if self.rep_decompressor.is_some() {
            return None;
        }
        let count = self
            .instructions
            .iter()
            .try_fold(0_u64, |total, inst| total.checked_add(inst.rows_to_take))?;
        if let Some(bytes) = self.value_decompressor.decoded_size_bytes(count) {
            return Some(bytes);
        }

        // Plain interleaved binary already fits in its stored size. For
        // compressed binary, a small underestimate can double the final buffer.
        let bytes_per_offset = first_block
            .as_variable_width_ref()
            .filter(|_| {
                self.value_decompressor
                    .interleaved_binary_offset_bits()
                    .is_none()
            })
            .map(|values| u64::from(values.bits_per_offset / 8));

        // A partial range can omit nearly all payload bytes. Reserve only
        // complete chunks, once each, without pre-decoding compressed offsets.
        let mut bytes = 0_u64;
        for (chunk, group) in self.groups() {
            if group
                .iter()
                .any(|inst| inst.rows_to_take == chunk.items_in_chunk)
            {
                let capacity = bytes_per_offset
                    .and_then(|width| self.chunk_payload_bound(chunk, width))
                    .unwrap_or(chunk.data.len() as u64);
                bytes = bytes.checked_add(capacity)?;
            }
        }
        // Stored headers and offsets can push a hint beyond the payload limit
        // even when every append will fit. Let append validate the actual bytes.
        if let DataBlock::VariableWidth(values) = first_block
            && values.bits_per_offset == 32
            && bytes > i32::MAX as u64
        {
            return None;
        }
        Some(bytes)
    }

    /// The level count one structural stream's payload proves, if its codec can prove one.
    ///
    /// Codecs whose payload alone fixes the count answer through `infer_num_values`; codecs
    /// whose payload size admits one count per u16 residue (out-of-line bitpacking) need the
    /// declared header to pick it.
    fn infer_stream_num_levels(
        decompressor: &dyn BlockDecompressor,
        levels: &LanceBuffer,
        declared_num_levels: u16,
    ) -> Result<Option<u64>> {
        match decompressor.infer_num_values(levels)? {
            Some(num_levels) => Ok(Some(num_levels)),
            None => decompressor.infer_u16_wrapped_count(levels, declared_num_levels),
        }
    }

    fn resolve_num_levels(
        rep_decompressor: Option<&dyn BlockDecompressor>,
        rep_levels: Option<&LanceBuffer>,
        def_decompressor: Option<&dyn BlockDecompressor>,
        def_levels: Option<&LanceBuffer>,
        declared_num_levels: u16,
    ) -> Result<u64> {
        let rep_num_levels = match (rep_decompressor, rep_levels) {
            (Some(decompressor), Some(levels)) => {
                Self::infer_stream_num_levels(decompressor, levels, declared_num_levels)?
            }
            (None, None) => None,
            _ => {
                return Err(Error::corrupt_file_named(
                    "miniblock_levels",
                    "the page layout and the chunk disagree on whether repetition levels are present",
                ));
            }
        };
        let def_num_levels = match (def_decompressor, def_levels) {
            (Some(decompressor), Some(levels)) => {
                Self::infer_stream_num_levels(decompressor, levels, declared_num_levels)?
            }
            (None, None) => None,
            _ => {
                return Err(Error::corrupt_file_named(
                    "miniblock_levels",
                    "the page layout and the chunk disagree on whether definition levels are present",
                ));
            }
        };

        let inferred_num_levels = match (rep_num_levels, def_num_levels) {
            (Some(rep_num_levels), Some(def_num_levels)) if rep_num_levels != def_num_levels => {
                return Err(Error::corrupt_file_named(
                    "miniblock_levels",
                    format!(
                        "structural streams disagree on the level count: repetition proves {rep_num_levels} levels, definition proves {def_num_levels}"
                    ),
                ));
            }
            (Some(num_levels), _) | (_, Some(num_levels)) => num_levels,
            (None, None) => return Ok(u64::from(declared_num_levels)),
        };

        let declared_num_levels = u64::from(declared_num_levels);
        if inferred_num_levels == declared_num_levels {
            return Ok(inferred_num_levels);
        }
        let u16_modulus = u64::from(u16::MAX) + 1;
        if inferred_num_levels <= declared_num_levels
            || inferred_num_levels % u16_modulus != declared_num_levels
        {
            return Err(Error::corrupt_file_named(
                "miniblock_levels",
                format!(
                    "the chunk proves {inferred_num_levels} levels but the page declares {declared_num_levels}; the counts are not congruent modulo {u16_modulus}"
                ),
            ));
        }
        if inferred_num_levels > MAX_LEGACY_RLE_LEVELS {
            return Err(Error::corrupt_file_named(
                "miniblock_levels",
                format!(
                    "the chunk proves {inferred_num_levels} levels, exceeding the legacy RLE payload bound of {MAX_LEGACY_RLE_LEVELS}"
                ),
            ));
        }
        Ok(inferred_num_levels)
    }

    fn decode_levels(
        decompressor: &dyn BlockDecompressor,
        levels: LanceBuffer,
        expected_num_levels: u64,
    ) -> Result<ScalarBuffer<u16>> {
        let levels = decompressor.decompress(Some(levels), expected_num_levels)?;
        let levels = levels.as_fixed_width().ok_or_else(|| {
            Error::corrupt_file_named(
                "miniblock_levels",
                "the levels did not decode to fixed-width data",
            )
        })?;
        if levels.num_values != expected_num_levels {
            return Err(Error::corrupt_file_named(
                "miniblock_levels",
                format!(
                    "the levels decoded {} values, expected {expected_num_levels}",
                    levels.num_values
                ),
            ));
        }
        if levels.bits_per_value != 16 {
            return Err(Error::corrupt_file_named(
                "miniblock_levels",
                format!(
                    "the levels decoded {} bits per value, expected 16",
                    levels.bits_per_value
                ),
            ));
        }
        let expected_bytes = expected_num_levels.checked_mul(2).ok_or_else(|| {
            Error::corrupt_file_named(
                "miniblock_levels",
                format!("the level byte count overflowed for {expected_num_levels} levels"),
            )
        })?;
        if levels.data.len() as u64 != expected_bytes {
            return Err(Error::corrupt_file_named(
                "miniblock_levels",
                format!(
                    "the levels decoded {} bytes, expected {expected_bytes}",
                    levels.data.len()
                ),
            ));
        }
        Ok(levels.data.borrow_to_typed_slice::<u16>())
    }

    // We are building a LevelBuffer (levels) and want to copy into it `total_len`
    // values from `level_buf` starting at `offset`.
    //
    // We need to handle both the case where `levels` is None (no nulls encountered
    // yet) and the case where `level_buf` is None (the input we are copying from has
    // no nulls)
    fn extend_levels(
        range: Range<u64>,
        levels: &mut Option<LevelBuffer>,
        level_buf: &Option<impl AsRef<[u16]>>,
        dest_offset: usize,
    ) {
        if let Some(level_buf) = level_buf {
            if levels.is_none() {
                // This is the first non-empty def buf we've hit, fill in the past
                // with 0 (valid)
                let mut new_levels_vec =
                    LevelBuffer::with_capacity(dest_offset + (range.end - range.start) as usize);
                new_levels_vec.extend(iter::repeat_n(0, dest_offset));
                *levels = Some(new_levels_vec);
            }
            levels.as_mut().unwrap().extend(
                level_buf.as_ref()[range.start as usize..range.end as usize]
                    .iter()
                    .copied(),
            );
        } else if let Some(levels) = levels {
            let num_values = (range.end - range.start) as usize;
            // This is an all-valid level_buf but we had nulls earlier and so we
            // need to materialize it
            levels.extend(iter::repeat_n(0, num_values));
        }
    }

    /// Maps a range of rows to a range of items and a range of levels
    ///
    /// If there is no repetition information this just returns the range as-is.
    ///
    /// If there is repetition information then we need to do some work to figure out what
    /// range of items corresponds to the requested range of rows.
    ///
    /// For example, if the data is [[1, 2, 3], [4, 5], [6, 7]] and the range is 1..2 (i.e. just row
    /// 1) then the user actually wants items 3..5.  In the above case the rep levels would be:
    ///
    /// Idx: 0 1 2 3 4 5 6
    /// Rep: 1 0 0 1 0 1 0
    ///
    /// So the start (1) maps to the second 1 (idx=3) and the end (2) maps to the third 1 (idx=5)
    ///
    /// If there are invisible items then we don't count them when calculating the range of items we
    /// are interested in but we do count them when calculating the range of levels we are interested
    /// in.  As a result we have to return both the item range (first return value) and the level range
    /// (second return value).
    ///
    /// For example, if the data is [[1, 2, 3], [4, 5], NULL, [6, 7, 8]] and the range is 2..4 then the
    /// user wants items 5..8 but they want levels 5..9.  In the above case the rep/def levels would be:
    ///
    /// Idx: 0 1 2 3 4 5 6 7 8
    /// Rep: 1 0 0 1 0 1 1 0 0
    /// Def: 0 0 0 0 0 1 0 0 0
    /// Itm: 1 2 3 4 5 6 7 8
    ///
    /// Finally, we have to contend with the fact that chunks may or may not start with a "preamble" of
    /// trailing values that finish up a list from the previous chunk.  In this case the first item does
    /// not start at max_rep because it is a continuation of the previous chunk.  For our purposes we do
    /// not consider this a "row" and so the range 0..1 will refer to the first row AFTER the preamble.
    ///
    /// We have a separate parameter (`preamble_action`) to control whether we want the preamble or not.
    ///
    /// Note that the "trailer" is considered a "row" and if we want it we should include it in the range.
    ///
    /// Returns a `CorruptFile` error if the levels cannot hold the requested rows.  The caller must
    /// check the item range against the number of items in the chunk.
    fn map_range(
        range: Range<u64>,
        rep: Option<&impl AsRef<[u16]>>,
        def: Option<&impl AsRef<[u16]>>,
        max_rep: u16,
        max_visible_def: u16,
        // The total number of items (not rows) in the chunk.  This is not quite the same as
        // rep.len() / def.len() because it doesn't count invisible items
        total_items: u64,
        preamble_action: PreambleAction,
    ) -> Result<(Range<u64>, Range<u64>)> {
        if let Some(rep) = rep {
            let mut rep = rep.as_ref();
            let num_levels = rep.len();
            let inconsistent_levels = || {
                Error::corrupt_file_named(
                    "miniblock_levels",
                    format!(
                        "a chunk with {num_levels} levels cannot hold rows {range:?} ({preamble_action:?} preamble)"
                    ),
                )
            };
            // If there is a preamble and we need to skip it then do that first.  The work is the same
            // whether there is def information or not
            let mut items_in_preamble = 0_u64;
            let first_row_start = match preamble_action {
                PreambleAction::Skip | PreambleAction::Take => {
                    let first_row_start = if let Some(def) = def.as_ref() {
                        let mut first_row_start = None;
                        for (idx, (rep, def)) in rep.iter().zip(def.as_ref()).enumerate() {
                            if *rep == max_rep {
                                first_row_start = Some(idx as u64);
                                break;
                            }
                            if *def <= max_visible_def {
                                items_in_preamble += 1;
                            }
                        }
                        first_row_start
                    } else {
                        let first_row_start =
                            rep.iter().position(|&r| r == max_rep).map(|r| r as u64);
                        items_in_preamble = first_row_start.unwrap_or(rep.len() as u64);
                        first_row_start
                    };
                    // A chunk can be entirely partial values, but then it has no rows to take and
                    // should never show up as a preamble to skip
                    let Some(first_row_start) = first_row_start else {
                        if preamble_action == PreambleAction::Skip || range.start != range.end {
                            return Err(inconsistent_levels());
                        }
                        return Ok((0..total_items, 0..rep.len() as u64));
                    };
                    rep = &rep[first_row_start as usize..];
                    first_row_start
                }
                PreambleAction::Absent => {
                    if rep.first().is_some_and(|r| *r != max_rep) {
                        return Err(inconsistent_levels());
                    }
                    0
                }
            };

            // Empty row ranges can occur when nested scheduling aligns child decode tasks.  Such a
            // range either requests only the preamble or no values at all.
            if range.start == range.end {
                let (item_start, level_start) = if preamble_action == PreambleAction::Take {
                    (0, 0)
                } else {
                    (items_in_preamble, first_row_start)
                };
                return Ok((item_start..items_in_preamble, level_start..first_row_start));
            }
            if range.start > range.end || rep.is_empty() {
                return Err(inconsistent_levels());
            }

            let mut rows_seen = 0;
            let mut new_start = 0;
            let mut new_levels_start = 0;

            if let Some(def) = def {
                let def = &def.as_ref()[first_row_start as usize..];

                // range.start == 0 always maps to 0 (even with invis items), otherwise we need to walk
                let mut lead_invis_seen = 0;

                if range.start > 0 {
                    if def[0] > max_visible_def {
                        lead_invis_seen += 1;
                    }
                    for (idx, (rep, def)) in rep.iter().zip(def).skip(1).enumerate() {
                        if *rep == max_rep {
                            rows_seen += 1;
                            if rows_seen == range.start {
                                new_start = idx as u64 + 1 - lead_invis_seen;
                                new_levels_start = idx as u64 + 1;
                                break;
                            }
                        }
                        if *def > max_visible_def {
                            lead_invis_seen += 1;
                        }
                    }
                    if rows_seen < range.start {
                        return Err(inconsistent_levels());
                    }
                }

                rows_seen += 1;

                let mut new_end = u64::MAX;
                let mut new_levels_end = rep.len() as u64;
                let new_start_is_visible = def[new_levels_start as usize] <= max_visible_def;
                let mut tail_invis_seen = if new_start_is_visible { 0 } else { 1 };
                for (idx, (rep, def)) in rep[(new_levels_start + 1) as usize..]
                    .iter()
                    .zip(&def[(new_levels_start + 1) as usize..])
                    .enumerate()
                {
                    if *rep == max_rep {
                        rows_seen += 1;
                        if rows_seen == range.end + 1 {
                            new_end = idx as u64 + new_start + 1 - tail_invis_seen;
                            new_levels_end = idx as u64 + new_levels_start + 1;
                            break;
                        }
                    }
                    if *def > max_visible_def {
                        tail_invis_seen += 1;
                    }
                }

                if new_end == u64::MAX {
                    if rows_seen < range.end {
                        return Err(inconsistent_levels());
                    }
                    new_levels_end = rep.len() as u64;
                    let total_invis_seen = lead_invis_seen + tail_invis_seen;
                    new_end = rep.len() as u64 - total_invis_seen;
                }

                assert_ne!(new_end, u64::MAX);

                // Adjust for any skipped preamble
                if preamble_action == PreambleAction::Skip {
                    new_start += items_in_preamble;
                    new_end += items_in_preamble;
                    new_levels_start += first_row_start;
                    new_levels_end += first_row_start;
                } else if preamble_action == PreambleAction::Take {
                    debug_assert_eq!(new_start, 0);
                    debug_assert_eq!(new_levels_start, 0);
                    new_end += items_in_preamble;
                    new_levels_end += first_row_start;
                }

                Ok((new_start..new_end, new_levels_start..new_levels_end))
            } else {
                // Easy case, there are no invisible items, so we don't need to check for them
                // The items range and levels range will be the same.  We do still need to walk
                // the rep levels to find the row boundaries

                // range.start == 0 always maps to 0, otherwise we need to walk
                if range.start > 0 {
                    for (idx, rep) in rep.iter().skip(1).enumerate() {
                        if *rep == max_rep {
                            rows_seen += 1;
                            if rows_seen == range.start {
                                new_start = idx as u64 + 1;
                                break;
                            }
                        }
                    }
                    if rows_seen < range.start {
                        return Err(inconsistent_levels());
                    }
                }
                let mut new_end = rep.len() as u64;
                for (idx, rep) in rep[(new_start + 1) as usize..].iter().enumerate() {
                    if *rep == max_rep {
                        rows_seen += 1;
                        if rows_seen == range.end {
                            new_end = idx as u64 + new_start + 1;
                            break;
                        }
                    }
                }
                // The first row's start is not counted in `rows_seen`
                if rows_seen + 1 < range.end {
                    return Err(inconsistent_levels());
                }

                // Adjust for any skipped preamble
                if preamble_action == PreambleAction::Skip {
                    new_start += first_row_start;
                    new_end += first_row_start;
                } else if preamble_action == PreambleAction::Take {
                    debug_assert_eq!(new_start, 0);
                    new_end += first_row_start;
                }

                Ok((new_start..new_end, new_start..new_end))
            }
        } else {
            // No repetition info, easy case, just use the range as-is and the item
            // and level ranges are the same
            Ok((range.clone(), range))
        }
    }

    // read `num_buffers` buffer sizes from `buf` starting at `offset`
    fn read_buffer_sizes<const LARGE: bool>(
        buf: &[u8],
        offset: &mut usize,
        num_buffers: u64,
    ) -> Vec<u32> {
        let read_size = if LARGE { 4 } else { 2 };
        (0..num_buffers)
            .map(|_| {
                let bytes = &buf[*offset..*offset + read_size];
                let size = if LARGE {
                    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
                } else {
                    // the buffer size is read from u16 but is stored as u32 after decoding for consistency
                    u16::from_le_bytes([bytes[0], bytes[1]]) as u32
                };
                *offset += read_size;
                size
            })
            .collect()
    }

    fn split_miniblock_chunk(
        buf: &LanceBuffer,
        has_rep: bool,
        has_def: bool,
        num_buffers: u64,
        has_large_chunk: bool,
    ) -> Result<MiniBlockChunkSections> {
        let header_size = num_buffers
            .checked_mul(if has_large_chunk { 4 } else { 2 })
            .and_then(|size| size.checked_add(2 + 2 * u64::from(has_rep) + 2 * u64::from(has_def)));
        if header_size.is_none_or(|size| size > buf.len() as u64) {
            return Err(Error::corrupt_file_named(
                "miniblock_levels",
                "truncated mini-block header",
            ));
        }
        let mut offset = 0;
        let num_levels = u16::from_le_bytes([buf[offset], buf[offset + 1]]);
        offset += 2;

        let rep_size = if has_rep {
            let rep_size = u16::from_le_bytes([buf[offset], buf[offset + 1]]);
            offset += 2;
            Some(rep_size)
        } else {
            None
        };
        let def_size = if has_def {
            let def_size = u16::from_le_bytes([buf[offset], buf[offset + 1]]);
            offset += 2;
            Some(def_size)
        } else {
            None
        };

        let buffer_sizes = if has_large_chunk {
            Self::read_buffer_sizes::<true>(buf, &mut offset, num_buffers)
        } else {
            Self::read_buffer_sizes::<false>(buf, &mut offset, num_buffers)
        };

        offset += pad_bytes::<MINIBLOCK_ALIGNMENT>(offset);

        let take_buffer = |offset: &mut usize, size: usize| -> Result<LanceBuffer> {
            let end = offset
                .checked_add(size)
                .filter(|end| *end <= buf.len())
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "miniblock_levels",
                        format!(
                            "mini-block buffer at {offset} with {size} bytes exceeds chunk size {}",
                            buf.len()
                        ),
                    )
                })?;
            let data = buf.slice_with_length(*offset, size);
            *offset = end
                .checked_add(pad_bytes::<MINIBLOCK_ALIGNMENT>(end))
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "miniblock_levels",
                        "mini-block buffer alignment overflow",
                    )
                })?;
            Ok(data)
        };
        let rep = rep_size
            .map(|size| take_buffer(&mut offset, size as usize))
            .transpose()?;
        let def = def_size
            .map(|size| take_buffer(&mut offset, size as usize))
            .transpose()?;

        let value_buffers = buffer_sizes
            .into_iter()
            .map(|size| take_buffer(&mut offset, size as usize))
            .collect::<Result<Vec<_>>>()?;

        Ok(MiniBlockChunkSections {
            num_levels,
            rep,
            def,
            value_buffers,
        })
    }

    #[allow(clippy::type_complexity)]
    fn decode_chunk_sections(
        &self,
        buf: &LanceBuffer,
    ) -> Result<(
        Option<ScalarBuffer<u16>>,
        Option<ScalarBuffer<u16>>,
        Vec<LanceBuffer>,
    )> {
        let MiniBlockChunkSections {
            num_levels,
            rep,
            def,
            value_buffers,
        } = Self::split_miniblock_chunk(
            buf,
            self.rep_decompressor.is_some(),
            self.def_decompressor.is_some(),
            self.num_buffers,
            self.has_large_chunk,
        )?;

        let num_levels = Self::resolve_num_levels(
            self.rep_decompressor.as_deref(),
            rep.as_ref(),
            self.def_decompressor.as_deref(),
            def.as_ref(),
            num_levels,
        )?;

        let rep = rep
            .map(|rep| {
                Self::decode_levels(
                    self.rep_decompressor.as_ref().unwrap().as_ref(),
                    rep,
                    num_levels,
                )
            })
            .transpose()?;
        let def = def
            .map(|def| {
                Self::decode_levels(
                    self.def_decompressor.as_ref().unwrap().as_ref(),
                    def,
                    num_levels,
                )
            })
            .transpose()?;

        if let (Some(rep), Some(def)) = (&rep, &def)
            && rep.len() != def.len()
        {
            return Err(Error::corrupt_file_named(
                "miniblock_levels",
                format!(
                    "the repetition stream decoded {} levels but the definition stream decoded {}",
                    rep.len(),
                    def.len()
                ),
            ));
        }

        Ok((rep, def, value_buffers))
    }

    fn map_instruction(
        instructions: &ChunkDrainInstructions,
        chunk: &LoadedChunk,
        rep: Option<&ScalarBuffer<u16>>,
        def: Option<&ScalarBuffer<u16>>,
        cursor: &mut ChunkRepDefCursor,
    ) -> Result<(Range<u64>, Range<u64>)> {
        let row_range_start = instructions
            .rows_to_skip
            .checked_add(instructions.chunk_instructions.rows_to_skip)
            .ok_or_else(|| Error::corrupt_file_named("mini-block", "selection start overflow"))?;
        let row_range_end = row_range_start
            .checked_add(instructions.rows_to_take)
            .ok_or_else(|| Error::corrupt_file_named("mini-block", "selection end overflow"))?;

        let (item_range, level_range) = cursor.map_range(
            row_range_start..row_range_end,
            rep.map(AsRef::as_ref),
            def.map(AsRef::as_ref),
            instructions.preamble_action,
        )?;
        if item_range.end > chunk.items_in_chunk || item_range.start > item_range.end {
            return Err(Error::corrupt_file_named(
                "miniblock_levels",
                format!(
                    "Item range {:?} is greater than chunk items in chunk {:?}",
                    item_range, chunk.items_in_chunk
                ),
            ));
        }
        if let Some(rep_buf) = rep
            && (level_range.end as usize) > rep_buf.len()
        {
            return Err(Error::corrupt_file_named(
                "miniblock_levels",
                format!(
                    "level selection {:?} exceeds {} decoded repetition levels",
                    level_range,
                    rep_buf.len()
                ),
            ));
        }
        if let Some(def_buf) = def
            && (level_range.end as usize) > def_buf.len()
        {
            return Err(Error::corrupt_file_named(
                "miniblock_levels",
                format!(
                    "level selection {:?} exceeds {} decoded definition levels",
                    level_range,
                    def_buf.len()
                ),
            ));
        }
        Ok((item_range, level_range))
    }

    fn can_bridge_variable(&self) -> bool {
        self.structural_projection.is_none()
            && self.dictionary_data.is_none()
            && !self.chunks.is_empty()
            && !self.instructions.is_empty()
            && self.value_decompressor.supports_variable_range_plan()
    }

    fn build_variable_plan(&self) -> Result<Option<CachedVariablePlan>> {
        if !self.can_bridge_variable() {
            return Ok(None);
        }
        let max_rep = self.def_meaning.iter().filter(|l| l.is_list()).count() as u16;
        let max_visible_level = self.max_visible_level;
        let mut repbuf: Option<LevelBuffer> = None;
        let mut defbuf: Option<LevelBuffer> = None;
        let mut level_offset = 0usize;
        let mut bits_per_offset: Option<u8> = None;
        let mut total_values = 0_u64;
        let mut total_bytes = 0_u64;
        let mut chunk_item_ranges = Vec::with_capacity(self.chunks.len());
        let mut visited_instructions = 0usize;

        for (chunk, group) in self.groups() {
            let (rep, def, value_buffers) = self.decode_chunk_sections(&chunk.data)?;
            let mut cursor =
                ChunkRepDefCursor::new(max_rep, max_visible_level, chunk.items_in_chunk);
            let mut item_ranges = Vec::with_capacity(group.len());
            let mut chunk_values = 0_u64;
            for instructions in group {
                let (item_range, level_range) = Self::map_instruction(
                    instructions,
                    chunk,
                    rep.as_ref(),
                    def.as_ref(),
                    &mut cursor,
                )?;
                Self::extend_levels(level_range.clone(), &mut repbuf, &rep, level_offset);
                Self::extend_levels(level_range.clone(), &mut defbuf, &def, level_offset);
                level_offset += (level_range.end - level_range.start) as usize;
                chunk_values = match chunk_values.checked_add(item_range.end - item_range.start) {
                    Some(v) => v,
                    None => return Ok(None),
                };
                item_ranges.push(item_range);
            }
            visited_instructions += group.len();
            let Some((chunk_bits, chunk_bytes, selected)) = self
                .value_decompressor
                .plan_variable_ranges(&value_buffers, chunk.items_in_chunk, &item_ranges)
            else {
                return Ok(None);
            };
            if !matches!(chunk_bits, 32 | 64) {
                return Ok(None);
            }
            if let Some(ref sel) = selected
                && (sel.num_values != chunk_values || sel.bits_per_offset != chunk_bits)
            {
                return Ok(None);
            }
            if let Some(expected_bits) = bits_per_offset {
                if chunk_bits != expected_bits {
                    return Ok(None);
                }
            } else {
                bits_per_offset = Some(chunk_bits);
            }
            total_values = match total_values.checked_add(chunk_values) {
                Some(v) => v,
                None => return Ok(None),
            };
            total_bytes = match total_bytes.checked_add(chunk_bytes) {
                Some(b) => b,
                None => return Ok(None),
            };
            chunk_item_ranges.push(match selected {
                Some(sel) => CachedVariableChunk::Selected(sel),
                None => CachedVariableChunk::ItemRanges(item_ranges),
            });
        }

        if chunk_item_ranges.len() != self.chunks.len()
            || visited_instructions != self.instructions.len()
        {
            return Ok(None);
        }
        let Some(bits_per_offset) = bits_per_offset else {
            return Ok(None);
        };
        if (bits_per_offset == 32 && total_bytes > i32::MAX as u64)
            || (bits_per_offset == 64 && total_bytes > i64::MAX as u64)
        {
            return Ok(None);
        }

        Ok(Some(CachedVariablePlan {
            plan: VariablePageDecodePlan {
                num_values: total_values,
                decompressed_bytes: total_bytes,
                bits_per_offset,
            },
            repbuf,
            defbuf,
            chunks: chunk_item_ranges,
        }))
    }

    // Unserialize a miniblock into a collection of vectors
    #[cfg(test)]
    fn decode_miniblock_chunk(
        &self,
        buf: &LanceBuffer,
        items_in_chunk: u64,
    ) -> Result<DecodedMiniBlockChunk> {
        let (rep, def, value_buffers) = self.decode_chunk_sections(buf)?;
        let values = if self.structural_projection.is_some() {
            DataBlock::AllNull(crate::data::AllNullDataBlock {
                num_values: items_in_chunk,
            })
        } else {
            self.value_decompressor
                .decompress(value_buffers, items_in_chunk)?
        };
        Ok(DecodedMiniBlockChunk { rep, def, values })
    }
}

impl DecodePageTask for DecodeMiniBlockTask {
    fn variable_decode_plan(&self) -> Option<VariablePageDecodePlan> {
        if !self.can_bridge_variable() {
            return None;
        }
        self.variable_plan
            .get_or_init(|| self.build_variable_plan().ok().flatten())
            .as_ref()
            .map(|cached| cached.plan)
    }

    fn decode_variable_into(
        self: Box<Self>,
        out_data: &mut Vec<u8>,
        out_offsets: &mut VariableWidthOffsets,
    ) -> Result<RepDefUnraveler> {
        let computed = if self.variable_plan.get().is_none() {
            Some(self.build_variable_plan()?)
        } else {
            None
        };
        let task = *self;
        let Some(Some(cached)) = computed.or_else(|| task.variable_plan.into_inner()) else {
            return Err(Error::not_supported(
                "Direct variable-width decoding is not supported for this mini-block task"
                    .to_string(),
            ));
        };
        let has_rep = task.rep_decompressor.is_some();
        let has_def = task.def_decompressor.is_some();
        for (chunk, planned) in task.chunks.into_iter().zip(cached.chunks) {
            match planned {
                CachedVariableChunk::Selected(selected) => {
                    append_selected_variable_ranges(&selected, out_data, out_offsets)?;
                }
                CachedVariableChunk::ItemRanges(item_ranges) => {
                    let sections = Self::split_miniblock_chunk(
                        &chunk.data,
                        has_rep,
                        has_def,
                        task.num_buffers,
                        task.has_large_chunk,
                    )?;
                    task.value_decompressor.decompress_ranges_into(
                        sections.value_buffers,
                        chunk.items_in_chunk,
                        &item_ranges,
                        out_data,
                        out_offsets,
                    )?;
                }
            }
        }
        Ok(RepDefUnraveler::new(
            cached.repbuf,
            cached.defbuf,
            task.def_meaning,
            cached.plan.num_values,
        ))
    }

    fn decode(mut self: Box<Self>) -> Result<DecodedPage> {
        let _ = self.variable_plan.take();
        #[cfg(feature = "bitpacking")]
        if self.rep_decompressor.is_none()
            && self.structural_projection.is_none()
            && self.num_buffers == 1
        {
            if let Some(width) = self.value_decompressor.inline_bitpacking_width() {
                return match width {
                    8 => self.decode_inline_bitpacking::<u8>(),
                    16 => self.decode_inline_bitpacking::<u16>(),
                    32 => self.decode_inline_bitpacking::<u32>(),
                    64 => self.decode_inline_bitpacking::<u64>(),
                    _ => Err(Error::corrupt_file_named(
                        "inline_bitpacking",
                        format!("unsupported output width {width}"),
                    )),
                };
            }
            if self.dictionary_data.is_none()
                && let Some(width) = self.value_decompressor.integer_bitpacking_width()
            {
                return match width {
                    8 => self.decode_integer_bitpacking::<u8>(),
                    16 => self.decode_integer_bitpacking::<u16>(),
                    32 => self.decode_integer_bitpacking::<u32>(),
                    64 => self.decode_integer_bitpacking::<u64>(),
                    _ => Err(Error::corrupt_file_named(
                        "integer_bitpacking",
                        format!("unsupported output width {width}"),
                    )),
                };
            }
        }

        if self.rep_decompressor.is_none()
            && self.structural_projection.is_none()
            && self.num_buffers > 0
            && self.num_buffers <= single_fixed::MAX_SINGLE_FIXED_BUFFERS as u64
            && let Some(value_bytes) = self.value_decompressor.single_fixed_value_bytes()
            && self.has_single_fixed_work()
        {
            return self.decode_single_fixed_values(value_bytes);
        }

        let mut repbuf: Option<LevelBuffer> = None;
        let mut defbuf: Option<LevelBuffer> = None;
        let max_rep = self.def_meaning.iter().filter(|l| l.is_list()).count() as u16;
        let max_visible_level = self.max_visible_level;
        let mut level_offset = 0usize;

        let binary_bits = if self.has_large_chunk
            && self.num_buffers == 1
            && self.rep_decompressor.is_none()
            && self.def_decompressor.is_none()
            && self.dictionary_data.is_none()
            && self.structural_projection.is_none()
        {
            self.value_decompressor.interleaved_binary_offset_bits()
        } else {
            None
        };
        let mut data = if let [instructions] = self.instructions.as_slice()
            && self.structural_projection.is_none()
        {
            let chunk = self.chunks.pop().ok_or_else(|| {
                Error::internal("Missing mini-block input for a single selection")
            })?;
            let (rep, def, value_buffers) = self.decode_chunk_sections(&chunk.data)?;
            let mut cursor =
                ChunkRepDefCursor::new(max_rep, max_visible_level, chunk.items_in_chunk);
            let (item_range, level_range) = Self::map_instruction(
                instructions,
                &chunk,
                rep.as_ref(),
                def.as_ref(),
                &mut cursor,
            )?;
            Self::extend_levels(level_range.clone(), &mut repbuf, &rep, 0);
            Self::extend_levels(level_range, &mut defbuf, &def, 0);
            let num_values = item_range.end - item_range.start;
            let decoded = self.value_decompressor.decompress_range(
                value_buffers,
                chunk.items_in_chunk,
                item_range,
            )?;
            if self.value_decompressor.allocates_output() {
                decoded
            } else if (num_values == 1
                || (binary_bits.is_some() && num_values == chunk.items_in_chunk))
                && rep.is_none()
                && def.is_none()
                && self.dictionary_data.is_none()
                && let DataBlock::VariableWidth(values) = decoded
            {
                // A selected value may dominate a multi-value chunk. Reuse is
                // safe only when the helper proves unique ownership and its
                // retained-byte bound, regardless of the other values.
                DataBlock::VariableWidth(Self::compact_binary_values(values, chunk.data))
            } else {
                // A codec view must not pin its input chunk. Size its compact
                // copy after decoding the selection: estimating from the whole
                // chunk over-reserves unrelated values and forces consumers
                // that enforce retained-byte bounds to copy again.
                let mut builder = DataBlockBuilder::with_capacity_estimate(decoded.data_size());
                builder.append(&decoded, 0..num_values)?;
                builder.finish()
            }
        } else if let Some(bits) = binary_bits
            && self.chunks.len() > 1
            && self.instructions.len() == self.chunks.len()
            && self
                .instructions
                .iter()
                .zip(&self.chunks)
                .all(|(inst, chunk)| {
                    inst.chunk_instructions.chunk_idx == chunk.chunk_idx
                        && inst.rows_to_skip == 0
                        && inst.chunk_instructions.rows_to_skip == 0
                        && inst.rows_to_take == chunk.items_in_chunk
                })
        {
            match bits {
                32 => self.join_binary_chunks::<u32>(i32::MAX as u64)?,
                64 => self.join_binary_chunks::<u64>(i64::MAX as u64)?,
                _ => {
                    return Err(Error::invalid_input(format!(
                        "invalid binary offset width {bits}"
                    )));
                }
            }
        } else if let Some(projection) = &self.structural_projection {
            let mut total_items = 0_u64;
            for (chunk, group) in self.groups() {
                let (rep, def, _value_buffers) = self.decode_chunk_sections(&chunk.data)?;
                let mut cursor =
                    ChunkRepDefCursor::new(max_rep, max_visible_level, chunk.items_in_chunk);
                for instructions in group {
                    let (item_range, level_range) = Self::map_instruction(
                        instructions,
                        chunk,
                        rep.as_ref(),
                        def.as_ref(),
                        &mut cursor,
                    )?;
                    Self::extend_levels(level_range.clone(), &mut repbuf, &rep, level_offset);
                    Self::extend_levels(level_range.clone(), &mut defbuf, &def, level_offset);
                    level_offset += (level_range.end - level_range.start) as usize;
                    total_items = total_items
                        .checked_add(item_range.end - item_range.start)
                        .ok_or_else(|| {
                            Error::corrupt_file_named(
                                "mini-block",
                                "structural projection item count overflow",
                            )
                        })?;
                }
            }
            projection.placeholder_values(total_items)?
        } else {
            let mut data_builder = None;
            let mut ranges = Vec::new();
            for (chunk, group) in self.groups() {
                let (rep, def, value_buffers) = self.decode_chunk_sections(&chunk.data)?;
                let mut cursor =
                    ChunkRepDefCursor::new(max_rep, max_visible_level, chunk.items_in_chunk);
                // Keep the common single-range case on the stack.
                let mut single = 0..0;
                let item_ranges = if group.len() == 1 {
                    std::slice::from_mut(&mut single)
                } else {
                    ranges.resize(group.len(), 0..0);
                    ranges.as_mut_slice()
                };
                let mut min_item = u64::MAX;
                let mut max_item = 0_u64;
                for (instructions, selection) in group.iter().zip(item_ranges.iter_mut()) {
                    let (item_range, level_range) = Self::map_instruction(
                        instructions,
                        chunk,
                        rep.as_ref(),
                        def.as_ref(),
                        &mut cursor,
                    )?;
                    Self::extend_levels(level_range.clone(), &mut repbuf, &rep, level_offset);
                    Self::extend_levels(level_range.clone(), &mut defbuf, &def, level_offset);
                    level_offset += (level_range.end - level_range.start) as usize;
                    min_item = min_item.min(item_range.start);
                    max_item = max_item.max(item_range.end);
                    *selection = item_range;
                }
                let sub_values = self.value_decompressor.decompress_range(
                    value_buffers,
                    chunk.items_in_chunk,
                    min_item..max_item,
                )?;
                let selections = item_ranges
                    .iter()
                    .map(|range| (range.start - min_item)..(range.end - min_item));
                let builder = data_builder.get_or_insert_with(|| {
                    let bytes = self
                        .builder_capacity(&sub_values, selections.clone())
                        .filter(|&bytes| bytes <= isize::MAX as u64)
                        .unwrap_or(0);
                    DataBlockBuilder::with_capacity_estimate(bytes)
                });
                for selection in selections {
                    builder.append(&sub_values, selection)?;
                }
            }
            data_builder
                .ok_or_else(|| Error::internal("empty mini-block decode task"))?
                .finish()
        };

        let unraveler =
            RepDefUnraveler::new(repbuf, defbuf, self.def_meaning.clone(), data.num_values());

        if let Some(dictionary) = &self.dictionary_data {
            // Don't decode here, that happens later (if needed)
            let DataBlock::FixedWidth(indices) = data else {
                return Err(lance_core::Error::internal(format!(
                    "Expected FixedWidth DataBlock for dictionary indices, got {:?}",
                    data
                )));
            };
            data = DataBlock::Dictionary(DictionaryDataBlock::from_parts(
                indices,
                dictionary.as_ref().clone(),
            ));
        }

        Ok(DecodedPage {
            data,
            repdef: unraveler,
        })
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests;
