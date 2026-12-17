// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::collections::VecDeque;
use std::fmt::Debug;
use std::ops::Range;
use std::sync::{Arc, OnceLock};
use std::{iter, vec};

use arrow_buffer::{ArrowNativeType, ScalarBuffer};
#[cfg(feature = "bitpacking")]
use bytemuck::Pod;
use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;
#[cfg(feature = "bitpacking")]
use lance_bitpacking::BitPackingUninit;
use lance_core::Result;
use lance_core::cache::{Context, DeepSizeOf, LanceCache, WeakLanceCache};
use lance_core::error::Error;
use lance_core::utils::bit::pad_bytes;
use lance_core::utils::tokio::spawn_cpu;

use super::structure::{StructuralMetadataIo, StructuralProjection};
use crate::EncodingsIo;
use crate::buffer::LanceBuffer;
use crate::compression::{BlockDecompressor, DecompressionStrategy, MiniBlockDecompressor};
#[cfg(feature = "bitpacking")]
use crate::data::{BlockInfo, FixedWidthDataBlock};
use crate::data::{DataBlock, DataBlockBuilder, DictionaryDataBlock, VariableWidthBlock};
use crate::decoder::{DecodePageTask, DecodedPage, StructuralPageDecoder};
use crate::encodings::physical::binary::checked_legacy_offsets;
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::bitpacking::InlineBitpacking;
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::integer_bitpacking::IntegerMiniBlockDecompressor;
use crate::encodings::physical::try_vec_with_capacity;
use crate::format::metadata::compressive_encoding::Compression;
use crate::format::{EncodingUtils, metadata};
use crate::repdef::{DefinitionInterpretation, LevelBuffer, RepDefUnraveler, max_visible_level};

mod binary_slices;
mod load;
mod repdef_cursor;
mod structure;

use repdef_cursor::ChunkRepDefCursor;

use super::chunk_index::{ItemCounts, MiniBlockChunkIndex, PrefixSums, RowMapping};
use super::repetition_index::RepetitionIndex;
use super::{
    CachedPageData, LoadedChunk, MAX_LEGACY_RLE_LEVELS, MINIBLOCK_ALIGNMENT, PageInitialization,
    PageInitializationBuffers, PageLoadTask, StructuralPageScheduler,
};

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
                return Err(Error::invalid_input_source(
                    "miniblock repetition codec and payload presence disagree".into(),
                ));
            }
        };
        let def_num_levels = match (def_decompressor, def_levels) {
            (Some(decompressor), Some(levels)) => {
                Self::infer_stream_num_levels(decompressor, levels, declared_num_levels)?
            }
            (None, None) => None,
            _ => {
                return Err(Error::invalid_input_source(
                    "miniblock definition codec and payload presence disagree".into(),
                ));
            }
        };

        let inferred_num_levels = match (rep_num_levels, def_num_levels) {
            (Some(rep_num_levels), Some(def_num_levels)) if rep_num_levels != def_num_levels => {
                return Err(Error::invalid_input_source(
                    format!(
                        "miniblock structural streams disagree on the level count: repetition inferred {rep_num_levels}, definition inferred {def_num_levels}"
                    )
                    .into(),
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
            return Err(Error::invalid_input_source(
                format!(
                    "miniblock payload proves {inferred_num_levels} levels but the header declared {declared_num_levels}; the counts are not congruent modulo 65536"
                )
                .into(),
            ));
        }
        if inferred_num_levels > MAX_LEGACY_RLE_LEVELS {
            return Err(Error::invalid_input_source(
                format!(
                    "miniblock payload proves {inferred_num_levels} levels, exceeding the legacy RLE payload bound of {MAX_LEGACY_RLE_LEVELS}"
                )
                .into(),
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
            Error::invalid_input_source(
                "miniblock levels did not decode to fixed-width data".into(),
            )
        })?;
        if levels.num_values != expected_num_levels {
            return Err(Error::invalid_input_source(
                format!(
                    "miniblock levels decoded {} values, expected {expected_num_levels}",
                    levels.num_values
                )
                .into(),
            ));
        }
        if levels.bits_per_value != 16 {
            return Err(Error::invalid_input_source(
                format!(
                    "miniblock levels decoded {} bits per value, expected 16",
                    levels.bits_per_value
                )
                .into(),
            ));
        }
        let expected_bytes = expected_num_levels.checked_mul(2).ok_or_else(|| {
            Error::invalid_input_source(
                format!("miniblock level byte count overflowed for {expected_num_levels} levels")
                    .into(),
            )
        })?;
        if levels.data.len() as u64 != expected_bytes {
            return Err(Error::invalid_input_source(
                format!(
                    "miniblock levels decoded {} bytes, expected {expected_bytes}",
                    levels.data.len()
                )
                .into(),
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
    ) -> (Range<u64>, Range<u64>) {
        if let Some(rep) = rep {
            let mut rep = rep.as_ref();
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
                    // It is possible for a chunk to be entirely partial values but if it is then it
                    // should never show up as a preamble to skip
                    if first_row_start.is_none() {
                        assert!(preamble_action == PreambleAction::Take);
                        return (0..total_items, 0..rep.len() as u64);
                    }
                    let first_row_start = first_row_start.unwrap();
                    rep = &rep[first_row_start as usize..];
                    first_row_start
                }
                PreambleAction::Absent => {
                    debug_assert!(rep[0] == max_rep);
                    0
                }
            };

            // Empty row ranges can occur when nested scheduling aligns child decode tasks.  Such a
            // range either requests only the preamble or no values at all.
            if range.start == range.end {
                debug_assert!(items_in_preamble <= total_items);
                let (item_start, level_start) = if preamble_action == PreambleAction::Take {
                    (0, 0)
                } else {
                    (items_in_preamble, first_row_start)
                };
                return (item_start..items_in_preamble, level_start..first_row_start);
            }
            assert!(range.start < range.end);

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

                debug_assert!(new_end <= total_items);
                (new_start..new_end, new_levels_start..new_levels_end)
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
                }
                let mut new_end = rep.len() as u64;
                // range.end == max_items always maps to rep.len(), otherwise we need to walk
                if range.end < total_items {
                    for (idx, rep) in rep[(new_start + 1) as usize..].iter().enumerate() {
                        if *rep == max_rep {
                            rows_seen += 1;
                            if rows_seen == range.end {
                                new_end = idx as u64 + new_start + 1;
                                break;
                            }
                        }
                    }
                }

                // Adjust for any skipped preamble
                if preamble_action == PreambleAction::Skip {
                    new_start += first_row_start;
                    new_end += first_row_start;
                } else if preamble_action == PreambleAction::Take {
                    debug_assert_eq!(new_start, 0);
                    new_end += first_row_start;
                }

                debug_assert!(new_end <= total_items);
                (new_start..new_end, new_start..new_end)
            }
        } else {
            // No repetition info, easy case, just use the range as-is and the item
            // and level ranges are the same
            (range.clone(), range)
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
            return Err(Error::invalid_input_source(
                format!(
                    "miniblock structural streams decoded different level counts: repetition {}, definition {}",
                    rep.len(),
                    def.len()
                )
                .into(),
            ));
        }

        Ok((rep, def, value_buffers))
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
    fn decode(mut self: Box<Self>) -> Result<DecodedPage> {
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

        let mut repbuf: Option<LevelBuffer> = None;
        let mut defbuf: Option<LevelBuffer> = None;
        let max_rep = self.def_meaning.iter().filter(|l| l.is_list()).count() as u16;
        let max_visible_level = self.max_visible_level;
        let mut level_offset = 0usize;

        let map_instruction = |instructions: &ChunkDrainInstructions,
                               chunk: &LoadedChunk,
                               rep: Option<&ScalarBuffer<u16>>,
                               def: Option<&ScalarBuffer<u16>>,
                               cursor: &mut ChunkRepDefCursor|
         -> Result<(Range<u64>, Range<u64>)> {
            let row_range_start = instructions
                .rows_to_skip
                .checked_add(instructions.chunk_instructions.rows_to_skip)
                .ok_or_else(|| {
                    Error::corrupt_file_named("mini-block", "selection start overflow")
                })?;
            let row_range_end = row_range_start
                .checked_add(instructions.rows_to_take)
                .ok_or_else(|| Error::corrupt_file_named("mini-block", "selection end overflow"))?;

            let (item_range, level_range) = cursor.map_range(
                row_range_start..row_range_end,
                rep.map(AsRef::as_ref),
                def.map(AsRef::as_ref),
                instructions.preamble_action,
            );
            if item_range.end > chunk.items_in_chunk || item_range.start > item_range.end {
                return Err(lance_core::Error::internal(format!(
                    "Item range {:?} is greater than chunk items in chunk {:?}",
                    item_range, chunk.items_in_chunk
                )));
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
        };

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
            let (item_range, level_range) = map_instruction(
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
                    let (item_range, level_range) = map_instruction(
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
                    let (item_range, level_range) = map_instruction(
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

/// Decodes mini-block formatted data.  See [`PrimitiveStructuralEncoder`] for more
/// details on the different layouts.
///
/// [`PrimitiveStructuralEncoder`]: crate::encodings::logical::primitive::PrimitiveStructuralEncoder
#[derive(Debug)]
struct MiniBlockDecoder {
    structural_projection: Option<StructuralProjection>,
    rep_decompressor: Option<Arc<dyn BlockDecompressor>>,
    def_decompressor: Option<Arc<dyn BlockDecompressor>>,
    value_decompressor: Arc<dyn MiniBlockDecompressor>,
    def_meaning: Arc<[DefinitionInterpretation]>,
    loaded_chunks: VecDeque<LoadedChunk>,
    instructions: VecDeque<ChunkInstructions>,
    offset_in_current_chunk: u64,
    num_rows: u64,
    num_buffers: u64,
    dictionary: Option<Arc<DataBlock>>,
    // A loaded dictionary is immutable; scan its offsets at most once per decoder.
    dictionary_max_value_size: OnceLock<Option<u64>>,
    has_large_chunk: bool,
}

#[derive(Clone, Copy)]
enum RepeatedValueLayout {
    Plain(Option<u64>),
    RetainedDictionary,
}

impl MiniBlockDecoder {
    fn repeated_bytes(
        &self,
        num_rows: u64,
        value_layout: RepeatedValueLayout,
    ) -> Result<crate::decoder::RepeatedSizeEstimate> {
        let mut estimate = crate::decoder::RepeatedSizeEstimate::default();
        if num_rows == 0 {
            return Ok(estimate);
        }
        // Sparse structure maps parent rows before delegating fixed-width
        // allocation bounds to a value plane with one stored item per row.
        let is_flat_fixed_width = matches!(value_layout, RepeatedValueLayout::Plain(_))
            && self.rep_decompressor.is_none()
            && self.def_decompressor.is_none()
            && self.def_meaning.as_ref() == [DefinitionInterpretation::AllValidItem];
        if self.structural_projection.is_some()
            || !is_flat_fixed_width
                && !self
                    .def_meaning
                    .iter()
                    .any(DefinitionInterpretation::is_list)
        {
            return Err(Error::not_supported(
                "Repeated MiniBlock planning requires ordinary list values or a row-preserving fixed-width value plane without structural projection",
            ));
        }
        if matches!(value_layout, RepeatedValueLayout::RetainedDictionary)
            && !self
                .dictionary
                .as_ref()
                .is_some_and(|dictionary| Self::has_materialized_dictionary_buffers(dictionary))
        {
            return Err(Error::not_supported(format!(
                "Cannot bound materialized retained dictionary buffers for {num_rows} parent rows"
            )));
        }
        // Both output forms retain the loaded dictionary while decoding.
        // Count it once per page, independently of the number of selections.
        estimate.bytes = self
            .dictionary
            .as_ref()
            .map_or(0, |values| values.data_size());
        if matches!(value_layout, RepeatedValueLayout::Plain(Some(0)))
            && let Some(dictionary) = &self.dictionary
        {
            // Byte-aligned FSL leaves gather into exactly sized buffers. Packed
            // bits use a fallback builder whose reservations can exceed the
            // materialized sizes supplied by the field decoder.
            let mut values = dictionary.as_ref();
            loop {
                values = match values {
                    DataBlock::FixedSizeList(list) if list.dimension > 0 => &list.child,
                    DataBlock::Nullable(nullable) => &nullable.data,
                    DataBlock::FixedWidth(values)
                        if values.bits_per_value > 0 && values.bits_per_value.is_multiple_of(8) =>
                    {
                        break;
                    }
                    DataBlock::AllNull(_) => break,
                    _ => {
                        return Err(Error::not_supported(
                            "Repeated FSL dictionary planning requires byte-aligned or all-null scalar values",
                        ));
                    }
                };
            }
            // Cross-page FSL concatenation can round the scalar values buffer
            // even when all fields are non-nullable. The field covers bitmaps.
            estimate.bytes = estimate.bytes.checked_add(64).ok_or_else(|| {
                Error::not_supported("Repeated FSL dictionary allocation padding overflowed u64")
            })?;
        }
        // Field composition counts logical validity bits. Each nullable layer
        // can also retain Arrow's 64-byte bitmap allocation rounding, including
        // FSL and ancestors outside a field decoder's own schema subtree.
        // Retained dictionaries already account for key validity in the field.
        let skip_leaf = usize::from(matches!(
            value_layout,
            RepeatedValueLayout::RetainedDictionary
        ));
        for _ in self
            .def_meaning
            .iter()
            .skip(skip_leaf)
            .filter(|layer| !layer.is_all_valid())
        {
            estimate.bytes = estimate.bytes.checked_add(64).ok_or_else(|| {
                Error::not_supported("Repeated validity bitmap padding overflowed u64")
            })?;
        }
        if matches!(value_layout, RepeatedValueLayout::Plain(Some(1))) {
            estimate.bytes = estimate.bytes.checked_add(64).ok_or_else(|| {
                Error::not_supported("Repeated Boolean bitmap padding overflowed u64")
            })?;
        }
        // Scheduling already used the repetition index to locate these chunks.
        // A whole chunk bounds all of its disjoint selections, including
        // continuations with no row starts.
        let mut previous_chunk = None;
        self.visit_planned_chunks(num_rows, |_, chunk| {
            if previous_chunk.replace(chunk.chunk_idx) == Some(chunk.chunk_idx) {
                return Ok(());
            }
            let sections = DecodeMiniBlockTask::split_miniblock_chunk(
                &chunk.data,
                self.rep_decompressor.is_some(),
                self.def_decompressor.is_some(),
                self.num_buffers,
                self.has_large_chunk,
            )?;
            let num_levels = if is_flat_fixed_width {
                chunk.items_in_chunk
            } else {
                DecodeMiniBlockTask::resolve_num_levels(
                    self.rep_decompressor.as_deref(),
                    sections.rep.as_ref(),
                    self.def_decompressor.as_deref(),
                    sections.def.as_ref(),
                    sections.num_levels,
                )?
            };
            let bytes = match value_layout {
                RepeatedValueLayout::RetainedDictionary => {
                    // Null placeholders can outnumber stored keys. Structural
                    // levels bound every key slot restored during decode.
                    num_levels.checked_mul(8)
                }
                RepeatedValueLayout::Plain(bits_per_value) => {
                    if let Some(dictionary) = &self.dictionary {
                        // A zero width lets the FSL field count materialized
                        // children and validity from its schema and max_items.
                        // The page still retains the dictionary and indices.
                        let expanded = if bits_per_value == Some(0) {
                            0
                        } else {
                            // Levels cover output offsets for empty selections.
                            self.expanded_dictionary_bytes(dictionary, num_levels)?
                        };
                        chunk
                            .items_in_chunk
                            .checked_mul(8)
                            .and_then(|indices| expanded.checked_add(indices))
                    } else {
                        match bits_per_value {
                            Some(bits) => u64::try_from(
                                (u128::from(chunk.items_in_chunk) * u128::from(bits)).div_ceil(8),
                            )
                            .ok(),
                            None => self.value_decompressor.decoded_bytes_from_range(
                                &sections.value_buffers,
                                chunk.items_in_chunk,
                                0..chunk.items_in_chunk,
                            ),
                        }
                    }
                }
            }
            .ok_or_else(|| {
                Error::not_supported("Repeated value bytes are unavailable or overflowed u64")
            })?;
            // Allow for geometric growth of decoded values and offsets.
            estimate.bytes = self
                .value_decompressor
                .stored_chunk_allocation_overhead(chunk.items_in_chunk)
                .and_then(|extra| bytes.checked_add(extra))
                .and_then(|bytes| bytes.checked_mul(2))
                .and_then(|bytes| {
                    (chunk.data.len() as u64)
                        .checked_mul(2)
                        .and_then(|stored| bytes.checked_add(stored))
                })
                .and_then(|bytes| estimate.bytes.checked_add(bytes))
                .ok_or_else(|| Error::not_supported("Repeated MiniBlock bytes overflowed u64"))?;
            // Empty/null lists contribute levels even when there are no leaf items.
            estimate.max_items = estimate.max_items.checked_add(num_levels).ok_or_else(|| {
                Error::not_supported("Repeated MiniBlock level count overflowed u64")
            })?;
            Ok(())
        })?;
        Ok(estimate)
    }

    fn has_materialized_dictionary_buffers(dictionary: &DataBlock) -> bool {
        match dictionary {
            DataBlock::FixedWidth(_) | DataBlock::VariableWidth(_) => true,
            DataBlock::Nullable(nullable) => {
                Self::has_materialized_dictionary_buffers(&nullable.data)
            }
            DataBlock::FixedSizeList(list) => {
                Self::has_materialized_dictionary_buffers(&list.child)
            }
            _ => false,
        }
    }

    fn expanded_dictionary_bytes(&self, dictionary: &DataBlock, num_values: u64) -> Result<u64> {
        let bytes = match dictionary {
            DataBlock::FixedWidth(values) => {
                // Two u64 factors fit in u128, including when only the rounded
                // byte count fits in u64.
                let bits = u128::from(num_values) * u128::from(values.bits_per_value);
                u64::try_from(bits.div_ceil(8)).ok()
            }
            DataBlock::VariableWidth(values) => {
                let max_value_size = self
                    .dictionary_max_value_size
                    .get_or_init(|| values.max_value_length())
                    .ok_or_else(|| {
                        Error::not_supported(
                            "Cannot bound expanded dictionary bytes from its offsets",
                        )
                    })?;
                let offset_bytes = num_values
                    .checked_add(1)
                    .and_then(|count| count.checked_mul(u64::from(values.bits_per_offset / 8)));
                num_values
                    .checked_mul(max_value_size)
                    .and_then(|values| values.checked_add(offset_bytes?))
            }
            _ => {
                return Err(Error::not_supported(
                    "Expanded dictionary byte planning requires fixed-width or variable-width values",
                ));
            }
        };
        bytes.ok_or_else(|| {
            Error::not_supported(format!(
                "Expanded dictionary byte count overflowed u64 for {num_values} values",
            ))
        })
    }

    fn visit_planned_chunks(
        &self,
        num_rows: u64,
        mut visit: impl FnMut(ChunkDrainInstructions, &LoadedChunk) -> Result<()>,
    ) -> Result<()> {
        let mut rows_desired = num_rows;
        let mut need_preamble = false;
        let mut skip_in_chunk = self.offset_in_current_chunk;
        let mut instruction_idx = 0;
        let mut chunks = self.loaded_chunks.iter().peekable();
        while rows_desired > 0 || need_preamble {
            let instruction = self.instructions.get(instruction_idx).ok_or_else(|| {
                Error::not_supported(
                    "decoded_bytes: drain instructions do not cover the requested rows",
                )
            })?;
            let (drain_inst, consumed) = instruction.drain_from_instruction(
                &mut rows_desired,
                &mut need_preamble,
                &mut skip_in_chunk,
            );
            if consumed {
                instruction_idx += 1;
            }
            let chunk_idx = drain_inst.chunk_instructions.chunk_idx;
            // Instructions and loaded chunks are ordered. Keep the current
            // chunk for repeated selections instead of searching from the front.
            while chunks
                .peek()
                .is_some_and(|chunk| chunk.chunk_idx < chunk_idx)
            {
                chunks.next();
            }
            let chunk = chunks
                .peek()
                .filter(|chunk| chunk.chunk_idx == chunk_idx)
                .ok_or_else(|| {
                    Error::not_supported("decoded_bytes: chunk not loaded for miniblock decoder")
                })?;
            visit(drain_inst, chunk)?;
        }
        Ok(())
    }
}

/// See [`MiniBlockScheduler`] for more details on the scheduling and decoding
/// process for miniblock encoded data.
impl StructuralPageDecoder for MiniBlockDecoder {
    fn decoded_projection_size(
        &self,
        num_rows: u64,
    ) -> Result<Option<crate::decoder::RepeatedSizeEstimate>> {
        let Some(projection) = &self.structural_projection else {
            return Ok(None);
        };
        let mut estimate = crate::decoder::RepeatedSizeEstimate::default();
        if num_rows == 0 {
            return Ok(Some(estimate));
        }
        self.visit_planned_chunks(num_rows, |_, chunk| {
            let sections = DecodeMiniBlockTask::split_miniblock_chunk(
                &chunk.data,
                self.rep_decompressor.is_some(),
                self.def_decompressor.is_some(),
                self.num_buffers,
                self.has_large_chunk,
            )?;
            let levels = DecodeMiniBlockTask::resolve_num_levels(
                self.rep_decompressor.as_deref(),
                sections.rep.as_ref(),
                self.def_decompressor.as_deref(),
                sections.def.as_ref(),
                sections.num_levels,
            )?;
            estimate.max_items = estimate
                .max_items
                .checked_add(levels.max(chunk.items_in_chunk))
                .ok_or_else(|| {
                    Error::not_supported("Projected MiniBlock item count overflowed u64")
                })?;
            Ok(())
        })?;
        Ok(Some(
            projection.estimate(estimate.max_items, self.def_meaning.len())?,
        ))
    }

    fn dictionary_len(&self) -> Option<u64> {
        self.dictionary
            .as_ref()
            .map(|dictionary| dictionary.num_values())
    }

    fn decoded_expanded_bytes(&self, num_rows: u64) -> Result<u64> {
        let Some(dictionary) = &self.dictionary else {
            return self.decoded_bytes(num_rows);
        };
        if num_rows == 0 {
            return Ok(0);
        }
        if self.structural_projection.is_some()
            || self
                .def_meaning
                .iter()
                .any(DefinitionInterpretation::is_list)
        {
            return Err(Error::not_supported(
                "Expanded dictionary byte planning is unavailable for list reads",
            ));
        }
        self.expanded_dictionary_bytes(dictionary, num_rows)
    }

    fn decoded_repeated_bytes(
        &self,
        num_rows: u64,
        bits_per_value: Option<u64>,
    ) -> Result<crate::decoder::RepeatedSizeEstimate> {
        self.repeated_bytes(num_rows, RepeatedValueLayout::Plain(bits_per_value))
    }

    fn decoded_repeated_dictionary_bytes(
        &self,
        num_rows: u64,
    ) -> Result<crate::decoder::RepeatedSizeEstimate> {
        self.repeated_bytes(num_rows, RepeatedValueLayout::RetainedDictionary)
    }

    fn decoded_bytes(&self, num_rows: u64) -> Result<u64> {
        if self.structural_projection.is_some() {
            return Err(Error::not_supported(
                "Byte planning is unavailable for structural list reads",
            ));
        }
        if num_rows == 0 {
            return Ok(0);
        }
        if let Some(dictionary) = &self.dictionary {
            // data_size() only bounds layouts whose Arrow buffers already exist.
            // All-null values, including nested list children, allocate on decode.
            if !Self::has_materialized_dictionary_buffers(dictionary) {
                return Err(Error::not_supported(format!(
                    "Cannot bound materialized dictionary buffers for {num_rows} rows"
                )));
            }
            // Decoded dictionary indices are at most 64 bits wide and the shared
            // dictionary block is counted once per drained batch.
            let index_bytes = num_rows.checked_mul(8).ok_or_else(|| {
                Error::not_supported(
                    "decoded_bytes: dictionary index byte count overflowed u64".to_string(),
                )
            })?;
            return dictionary
                .data_size()
                .checked_add(index_bytes)
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes: dictionary byte count overflowed u64".to_string(),
                    )
                });
        }

        struct DecodedChunkPlanState {
            chunk_idx: usize,
            value_buffers: Vec<LanceBuffer>,
            rep: Option<ScalarBuffer<u16>>,
            def: Option<ScalarBuffer<u16>>,
            cursor: ChunkRepDefCursor,
        }

        let max_rep = self
            .def_meaning
            .iter()
            .filter(|level| level.is_list())
            .count() as u16;
        let max_visible_level = max_visible_level(&self.def_meaning);
        let mut current_chunk: Option<DecodedChunkPlanState> = None;
        let mut total_bytes = 0u64;

        self.visit_planned_chunks(num_rows, |drain_inst, chunk| {
            let first_selection = current_chunk
                .as_ref()
                .is_none_or(|state| state.chunk_idx != chunk.chunk_idx);
            let state = if first_selection {
                let sections = DecodeMiniBlockTask::split_miniblock_chunk(
                    &chunk.data,
                    self.rep_decompressor.is_some(),
                    self.def_decompressor.is_some(),
                    self.num_buffers,
                    self.has_large_chunk,
                )?;
                let num_levels = DecodeMiniBlockTask::resolve_num_levels(
                    self.rep_decompressor.as_deref(),
                    sections.rep.as_ref(),
                    self.def_decompressor.as_deref(),
                    sections.def.as_ref(),
                    sections.num_levels,
                )?;
                let rep = sections
                    .rep
                    .map(|rep| {
                        let decompressor = self.rep_decompressor.as_ref().ok_or_else(|| {
                            Error::internal("miniblock repetition decompressor is missing")
                        })?;
                        DecodeMiniBlockTask::decode_levels(decompressor.as_ref(), rep, num_levels)
                    })
                    .transpose()?;
                let def = sections
                    .def
                    .map(|def| {
                        let decompressor = self.def_decompressor.as_ref().ok_or_else(|| {
                            Error::internal("miniblock definition decompressor is missing")
                        })?;
                        DecodeMiniBlockTask::decode_levels(decompressor.as_ref(), def, num_levels)
                    })
                    .transpose()?;
                current_chunk.insert(DecodedChunkPlanState {
                    chunk_idx: chunk.chunk_idx,
                    value_buffers: sections.value_buffers,
                    rep,
                    def,
                    cursor: ChunkRepDefCursor::new(
                        max_rep,
                        max_visible_level,
                        chunk.items_in_chunk,
                    ),
                })
            } else {
                current_chunk.as_mut().ok_or_else(|| {
                    Error::internal("miniblock decoded chunk state missing for repeated selection")
                })?
            };

            let row_range_start = drain_inst
                .rows_to_skip
                .checked_add(drain_inst.chunk_instructions.rows_to_skip)
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes: miniblock row range start overflowed u64".to_string(),
                    )
                })?;
            let row_range_end = row_range_start
                .checked_add(drain_inst.rows_to_take)
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes: miniblock row range end overflowed u64".to_string(),
                    )
                })?;
            let (item_range, _) = state.cursor.map_range(
                row_range_start..row_range_end,
                state.rep.as_deref(),
                state.def.as_deref(),
                drain_inst.preamble_action,
            );
            if item_range.end > chunk.items_in_chunk {
                return Err(Error::corrupt_file_named(
                    "miniblock",
                    format!(
                        "decoded byte planning selected items {:?} from a chunk with {} items",
                        item_range, chunk.items_in_chunk
                    ),
                ));
            }
            let item_count = item_range
                .end
                .checked_sub(item_range.start)
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "miniblock",
                        format!(
                            "decoded byte planning selected a reversed item range {item_range:?}"
                        ),
                    )
                })?;
            let chunk_bytes = self
                .value_decompressor
                .decoded_bytes_from_range(&state.value_buffers, chunk.items_in_chunk, item_range)
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes is not implemented for this value decompressor".to_string(),
                    )
                })?;
            // Charge the stored input once, but count selected values and
            // offset allocations for every range.
            let stored_bytes = if first_selection {
                chunk.data.len() as u64
            } else {
                0
            };
            let allocation_bytes = self
                .value_decompressor
                .stored_chunk_allocation_overhead(item_count)
                .and_then(|extra| stored_bytes.checked_add(extra))
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes: miniblock allocation bound overflowed u64".to_string(),
                    )
                })?;
            total_bytes = total_bytes
                .checked_add(chunk_bytes.max(allocation_bytes))
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes: miniblock decoded byte count overflowed u64".to_string(),
                    )
                })?;
            Ok(())
        })?;

        Ok(total_bytes)
    }

    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn DecodePageTask>> {
        let mut items_desired = num_rows;
        let mut need_preamble = false;
        let mut skip_in_chunk = self.offset_in_current_chunk;
        let mut drain_instructions =
            Vec::with_capacity(self.instructions.len().min(num_rows as usize));
        let mut chunks = Vec::new();
        while items_desired > 0 || need_preamble {
            let (instructions, consumed) = self
                .instructions
                .front()
                .unwrap()
                .drain_from_instruction(&mut items_desired, &mut need_preamble, &mut skip_in_chunk);

            while self.loaded_chunks.front().unwrap().chunk_idx
                != instructions.chunk_instructions.chunk_idx
            {
                self.loaded_chunks.pop_front();
            }
            if consumed {
                self.instructions.pop_front();
            }
            // Ordered ranges share the queued chunk until its last use.
            // Move it into the final task so cancellation releases the input.
            let chunk_needed_again = !consumed
                || self.instructions.front().is_some_and(|next| {
                    next.chunk_idx == instructions.chunk_instructions.chunk_idx
                });
            if !chunk_needed_again {
                chunks.push(self.loaded_chunks.pop_front().unwrap());
            } else if items_desired == 0 && !need_preamble {
                // Only a chunk split across batches needs another reference.
                chunks.push(self.loaded_chunks.front().unwrap().clone());
            }
            drain_instructions.push(instructions);
        }
        // We can throw away need_preamble here because it must be false.  If it were true it would mean
        // we were still in the middle of loading rows.  We do need to latch skip_in_chunk though.
        self.offset_in_current_chunk = skip_in_chunk;

        let max_visible_level = max_visible_level(&self.def_meaning);

        Ok(Box::new(DecodeMiniBlockTask {
            structural_projection: self.structural_projection.clone(),
            chunks,
            instructions: drain_instructions,
            def_decompressor: self.def_decompressor.clone(),
            rep_decompressor: self.rep_decompressor.clone(),
            value_decompressor: self.value_decompressor.clone(),
            dictionary_data: self.dictionary.clone(),
            def_meaning: self.def_meaning.clone(),
            num_buffers: self.num_buffers,
            max_visible_level,
            has_large_chunk: self.has_large_chunk,
        }))
    }

    fn num_rows(&self) -> u64 {
        self.num_rows
    }
}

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
}

#[derive(Debug, Clone)]
struct MiniBlockSchedulerDictionary {
    // These come from the protobuf
    dictionary_decompressor: Arc<dyn BlockDecompressor>,
    dictionary_buf_position_and_size: (u64, u64),
    dictionary_data_alignment: u64,
    num_dictionary_items: u64,
}

/// State that is loaded once and cached for future lookups
#[derive(Debug)]
struct MiniBlockCacheableState {
    /// Compact per-chunk index (byte ranges + row/item mapping) for the page
    chunk_index: MiniBlockChunkIndex,
    /// The dictionary for the page, if any
    dictionary: Option<Arc<DataBlock>>,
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
    allow_sharding: bool,
    pub(super) structural_projection: Option<StructuralProjection>,
    structural_cache: Option<WeakLanceCache>,
    // These come from the protobuf
    pub(super) buffers: MiniBlockBuffers,
    priority: u64,
    items_in_page: u64,
    repetition_index: Option<RepetitionIndex>,
    num_buffers: u64,
    rep_decompressor: Option<Arc<dyn BlockDecompressor>>,
    def_decompressor: Option<Arc<dyn BlockDecompressor>>,
    value_decompressor: Arc<dyn MiniBlockDecompressor>,
    def_meaning: Arc<[DefinitionInterpretation]>,
    dictionary: Option<MiniBlockSchedulerDictionary>,
    // This is set after initialization
    page_meta: Option<Arc<MiniBlockCacheableState>>,
    has_large_chunk: bool,
}

impl MiniBlockScheduler {
    /// `planar_page_rows` carries the top-level row count only for a 2.3 dense
    /// Planar page. Stable 2.1/2.2 pages pass `None` and keep their historical
    /// row mapping.
    pub(super) fn try_new(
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
        let value_decompressor = decompressors.create_miniblock_decompressor(
            layout.value_compression.as_ref().unwrap(),
            decompressors,
        )?;

        let dictionary = if let Some(dictionary_encoding) = layout.dictionary.as_ref() {
            let num_dictionary_items = layout.num_dictionary_items;
            let dictionary_decompressor = decompressors
                .create_block_decompressor(dictionary_encoding)?
                .into();
            let dictionary_data_alignment = match dictionary_encoding.compression.as_ref().unwrap()
            {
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
                            dictionary_encoding.compression.as_ref().unwrap()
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
enum PreambleAction {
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
#[derive(Clone, Debug, PartialEq, Eq)]
struct ChunkInstructions {
    // The index of the chunk to read
    chunk_idx: usize,
    // A "preamble" is when a chunk begins with a continuation of the previous chunk's list.  If there
    // is no repetition index there is never a preamble.
    //
    // It's possible for a chunk to be entirely premable.  For example, if there is a really large list
    // that spans several chunks.
    preamble: PreambleAction,
    // How many complete rows (not including the preamble or trailer) to skip
    //
    // If this is non-zero then premable must not be Take
    rows_to_skip: u64,
    // How many rows to take.  If a row splits across chunks then we will count the row in the first
    // chunk that contains the row.
    rows_to_take: u64,
    // A "trailer" is when a chunk ends with a partial list.  If there is no repetition index there is
    // never a trailer.
    //
    // A chunk that is all preamble may or may not have a trailer.
    //
    // If this is true then we want to include the trailer
    take_trailer: bool,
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
struct ChunkDrainInstructions {
    chunk_instructions: ChunkInstructions,
    rows_to_skip: u64,
    rows_to_take: u64,
    preamble_action: PreambleAction,
}

impl ChunkInstructions {
    // Given a repetition index and a set of user ranges we need to figure out how to read from the chunks
    //
    // We assume that `user_ranges` are in sorted order and non-overlapping
    //
    // The output will be a set of `ChunkInstructions` which tell us how to read from the chunks
    fn schedule_instructions(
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

    fn drain_from_instruction(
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
fn ensure_scheduled_rows(num_rows: u64, instructions: &[ChunkInstructions]) -> Result<()> {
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

enum Words {
    U16(ScalarBuffer<u16>),
    U32(ScalarBuffer<u32>),
}

struct WordsIter<'a> {
    iter: Box<dyn Iterator<Item = u32> + 'a>,
}

impl Words {
    pub fn len(&self) -> usize {
        match self {
            Self::U16(b) => b.len(),
            Self::U32(b) => b.len(),
        }
    }

    pub fn iter(&self) -> WordsIter<'_> {
        match self {
            Self::U16(buf) => WordsIter {
                iter: Box::new(buf.iter().map(|&x| x as u32)),
            },
            Self::U32(buf) => WordsIter {
                iter: Box::new(buf.iter().copied()),
            },
        }
    }

    pub fn from_bytes(bytes: Bytes, has_large_chunk: bool) -> Result<Self> {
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
fn build_chunk_index(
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

/// Visit the full first buffer of each mini-block touched by a flat range.
pub(super) fn inspect_miniblock_frames(
    layout: &metadata::MiniBlockLayout,
    buffers: MiniBlockBuffers,
    rows: Range<u64>,
    read: &impl Fn(Range<u64>) -> Result<Bytes>,
    mut visit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let (start, size) = buffers.chunk_metadata;
    let words = Words::from_bytes(read(start..start + size)?, layout.has_large_chunk)?;
    let (start, size) = buffers.chunk_data;
    let data = LanceBuffer::from_bytes(read(start..start + size)?, 1);
    let index = build_chunk_index(&words, layout.num_items, 0, size, None)?;

    for chunk in index.find_chunk(rows.start)..=index.find_chunk(rows.end - 1) {
        let range = index.byte_range(chunk);
        let buffer =
            data.slice_with_length(range.start as usize, (range.end - range.start) as usize);
        let sections = DecodeMiniBlockTask::split_miniblock_chunk(
            &buffer,
            layout.rep_compression.is_some(),
            layout.def_compression.is_some(),
            layout.num_buffers,
            layout.has_large_chunk,
        )?;
        let first = sections.value_buffers.first().ok_or_else(|| {
            Error::corrupt_file_named("miniblock_metadata", "compressed chunk has no values")
        })?;
        visit(first.as_ref())?;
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
        _io: &Arc<dyn EncodingsIo>,
    ) -> BoxFuture<'a, Result<Arc<dyn CachedPageData>>> {
        let (base, data_buf_size) = self.buffers.chunk_data;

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
                            decompressor.decompress(
                                Some(LanceBuffer::from_bytes(dictionary_data, alignment)),
                                num_items,
                            )
                        })
                        .await?
                    } else {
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
        context: super::PageSchedulingContext<'_>,
    ) -> Result<Vec<PageLoadTask>> {
        let (load_bytes, split_threshold_bytes) =
            super::simple_page_load_policy(super::cached_cgroup_memory_limit_bytes());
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
    pub(super) fn enable_sharding_for(&mut self, leaf: &arrow_schema::DataType) {
        // List schedulers pass the item type here. Keep variable-width leaves
        // in one decoder: concatenating their partial buffers can exceed the
        // byte estimate, especially when reading disjoint string ranges.
        self.allow_sharding = leaf.primitive_width().is_some();
    }

    fn schedule_ranges_with_policy(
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
        let num_rows = load.rows;
        let chunk_instructions = load.instructions;
        let mut chunks_needed = Vec::with_capacity(
            chunk_instructions
                .len()
                .min(page_meta.chunk_index.num_chunks()),
        );
        for ci in &chunk_instructions {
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
        let loaded_chunk_data = if load.shares_last {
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
                instructions: VecDeque::from(chunk_instructions),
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

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::{
        Array, ArrayRef, BinaryArray, BooleanArray, FixedSizeListArray, Int32Array,
        LargeBinaryArray, LargeStringArray, ListArray, StringArray,
    };
    use arrow_schema::{DataType, Field};
    use bytes::Bytes;
    #[cfg(feature = "bitpacking")]
    use lance_bitpacking::BitPacking;
    use lance_core::cache::DeepSizeOf;
    use rand::{RngCore, SeedableRng, rngs::StdRng};
    use rstest::rstest;

    use crate::buffer::LanceBuffer;
    use crate::compression::{
        BlockCompressor, BlockDecompressor, DecompressionStrategy, DefaultDecompressionStrategy,
        MiniBlockDecompressor, PlanarDecompressionStrategy,
    };
    use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock, VariableWidthBlock};
    use crate::decoder::{
        CANDIDATE_BATCH_SIZES, ListReadMode, LoadedPageShard, StructuralFieldDecoder,
    };
    use crate::decoder::{DecodePageTask, StructuralPageDecoder};
    use crate::encodings::logical::primitive::chunk_index::{
        MiniBlockChunkIndex, PrefixSums, RowMapping,
    };
    use crate::encodings::logical::primitive::miniblock::{
        MiniBlockCompressionContext, MiniBlockCompressor,
    };
    use crate::encodings::logical::primitive::tests::encoded_u16_frame;
    use crate::encodings::logical::primitive::{
        LoadedChunk, MINIBLOCK_ALIGNMENT, SimpleAllNullScheduler, StructuralPageScheduler,
        StructuralPrimitiveFieldDecoder,
    };
    #[cfg(feature = "zstd")]
    use crate::encodings::logical::r#struct::StructuralStructDecoder;
    use crate::encodings::physical::binary::{
        BinaryMiniBlockDecompressor, BinaryMiniBlockEncoder, VariableEncoder,
    };
    #[cfg(feature = "bitpacking")]
    use crate::encodings::physical::bitpacking::{CHUNK_PARSES, InlineBitpacking};
    use crate::encodings::physical::block::{
        CompressionConfig, CompressionScheme, GeneralBufferCompressor,
    };
    use crate::encodings::physical::delta::DeltaEncoder;
    use crate::encodings::physical::fsst::{
        FsstBlockDecompressor, FsstBlockEncoder, FsstMiniBlockEncoder,
    };
    use crate::encodings::physical::general::{
        GeneralMiniBlockCompressor, GeneralMiniBlockDecompressor,
    };
    use crate::encodings::physical::rle::{RleDecompressor, RunLengthWidth};
    use crate::encodings::physical::value::{ValueDecompressor, ValueEncoder};
    use crate::format::{EncodingUtils, metadata};
    use crate::repdef::{CompositeRepDefUnraveler, DefinitionInterpretation};
    use crate::testing::SimulatedScheduler;

    use super::{
        ChunkDrainInstructions, ChunkInstructions, ChunkRepDefCursor, DecodeMiniBlockTask,
        MiniBlockDecoder, PreambleAction, RepetitionIndex, StructuralProjection, Words,
        build_chunk_index,
    };

    #[rstest]
    fn test_fsl_value_plane_stored_allocations(
        #[values(false, true)] has_dictionary: bool,
        #[values(false, true)] is_nullable: bool,
    ) {
        #[derive(Debug)]
        struct MetadataOnly;
        impl MiniBlockDecompressor for MetadataOnly {
            fn decompress(&self, _: Vec<LanceBuffer>, _: u64) -> crate::Result<DataBlock> {
                panic!("allocation planning must not decompress values");
            }
        }
        let chunk = miniblock_chunk(&[0; 16], false);
        let stored_bytes = chunk.len() as u64;
        let decoder = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(MetadataOnly),
            def_meaning: Arc::from([if is_nullable {
                DefinitionInterpretation::NullableItem
            } else {
                DefinitionInterpretation::AllValidItem
            }]),
            loaded_chunks: VecDeque::from([LoadedChunk {
                data: chunk,
                items_in_chunk: 4,
                chunk_idx: 0,
            }]),
            instructions: [0, 3]
                .into_iter()
                .map(|rows_to_skip| ChunkInstructions {
                    chunk_idx: 0,
                    preamble: PreambleAction::Absent,
                    rows_to_skip,
                    rows_to_take: 1,
                    take_trailer: false,
                })
                .collect(),
            offset_in_current_chunk: 0,
            num_rows: 2,
            num_buffers: 1,
            dictionary: has_dictionary.then(|| {
                Arc::new(DataBlock::AllNull(crate::data::AllNullDataBlock {
                    num_values: 1,
                }))
            }),
            dictionary_max_value_size: Default::default(),
            has_large_chunk: false,
        };
        assert_eq!(
            decoder.decoded_repeated_bytes(0, Some(0)).unwrap(),
            Default::default()
        );
        for rows in [1, 2, 1] {
            let result = decoder.decoded_repeated_bytes(rows, Some(0));
            if is_nullable {
                let error = result.unwrap_err();
                assert!(matches!(error, lance_core::Error::NotSupported { .. }));
                assert!(error.to_string().contains("requires ordinary list values"));
            } else {
                let estimate = result.unwrap();
                let dictionary_bytes = if has_dictionary { 64 } else { 0 };
                let indices = if has_dictionary { 4 * 8 } else { 0 };
                assert_eq!(
                    estimate.bytes,
                    dictionary_bytes + 2 * (stored_bytes + indices)
                );
                assert_eq!(estimate.max_items, 4);
            }
        }
        let fixed = decoder.decoded_repeated_bytes(1, Some(32));
        if !is_nullable && !has_dictionary {
            let estimate = fixed.unwrap();
            assert_eq!(estimate.bytes, 2 * (stored_bytes + 4 * 4));
            assert_eq!(estimate.max_items, 4);
        } else {
            assert!(matches!(fixed, Err(lance_core::Error::NotSupported { .. })));
        }
        assert_eq!(decoder.offset_in_current_chunk, 0);
        assert_eq!(decoder.instructions.len(), 2);
        assert_eq!(decoder.loaded_chunks.len(), 1);
    }

    #[rstest]
    #[case::fixed(Some(32), false)]
    #[case::boolean(Some(1), false)]
    #[case::fsl(Some(0), false)]
    #[case::overflow(Some(u64::MAX), true)]
    #[case::unknown_variable(None, true)]
    fn test_plan_decoded_bytes_list_metadata_only(
        #[case] bits_per_value: Option<u64>,
        #[case] is_unsupported: bool,
        #[values(false, true)] has_dictionary: bool,
        #[values(false, true)] has_continuations: bool,
        #[values(false, true)] is_nullable: bool,
    ) {
        #[derive(Debug)]
        struct MetadataOnly;
        impl BlockDecompressor for MetadataOnly {
            fn decompress(&self, _: Option<LanceBuffer>, _: u64) -> crate::Result<DataBlock> {
                panic!("planning must not decompress repetition levels");
            }
        }
        impl MiniBlockDecompressor for MetadataOnly {
            fn decompress(&self, _: Vec<LanceBuffer>, _: u64) -> crate::Result<DataBlock> {
                panic!("planning must not decompress values");
            }
        }
        // A metadata-only codec needs no payload. Empty inner lists make the
        // structural count larger than the leaf count.
        let mut chunk = 64_u16.to_le_bytes().to_vec();
        chunk.extend_from_slice(&[0; 4]);
        chunk.resize(MINIBLOCK_ALIGNMENT, 0);
        let dictionary = has_dictionary.then(|| {
            Arc::new(match bits_per_value {
                Some(0) => DataBlock::from_decoded_array(Arc::new(FixedSizeListArray::new(
                    Arc::new(Field::new("item", DataType::Int32, false)),
                    2,
                    Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
                    None,
                ))),
                Some(bits_per_value) => DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::empty(),
                    bits_per_value,
                    num_values: 1,
                    block_info: BlockInfo::new(),
                }),
                None => DataBlock::from_decoded_array(Arc::new(StringArray::from(vec![
                    "", "a", "longest",
                ]))),
            })
        });
        let num_chunks = if has_continuations { 3 } else { 1 };
        let dictionary_bytes = dictionary
            .as_ref()
            .map_or(0, |dictionary| dictionary.data_size());
        let decoder = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: Some(Arc::new(MetadataOnly)),
            def_decompressor: None,
            value_decompressor: Arc::new(MetadataOnly),
            def_meaning: if is_nullable {
                Arc::from([
                    DefinitionInterpretation::NullableItem,
                    DefinitionInterpretation::NullableAndEmptyableList,
                    DefinitionInterpretation::NullableList,
                ])
            } else {
                Arc::from([
                    DefinitionInterpretation::AllValidItem,
                    DefinitionInterpretation::EmptyableList,
                    DefinitionInterpretation::AllValidList,
                ])
            },
            loaded_chunks: (0..num_chunks)
                .map(|chunk_idx| LoadedChunk {
                    data: LanceBuffer::from(chunk.clone()),
                    items_in_chunk: 32,
                    chunk_idx,
                })
                .collect(),
            instructions: (0..num_chunks)
                .map(|chunk_idx| ChunkInstructions {
                    chunk_idx,
                    preamble: if chunk_idx == 0 {
                        PreambleAction::Absent
                    } else {
                        PreambleAction::Take
                    },
                    rows_to_skip: 0,
                    rows_to_take: u64::from(chunk_idx == 0),
                    take_trailer: chunk_idx + 1 < num_chunks,
                })
                .collect(),
            offset_in_current_chunk: 0,
            num_rows: 1,
            num_buffers: 1,
            dictionary,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: false,
        };
        let result = decoder.decoded_repeated_bytes(1, bits_per_value);
        if is_unsupported && !(has_dictionary && bits_per_value.is_none()) {
            let err = result.unwrap_err();
            assert!(matches!(err, lance_core::Error::NotSupported { .. }));
            assert!(
                err.to_string().contains("unavailable")
                    || err.to_string().contains("overflowed u64"),
                "{err}"
            );
        } else {
            let estimate = result.unwrap();
            assert_eq!(estimate.max_items, 64 * num_chunks as u64);
            assert_eq!(
                decoder.decoded_repeated_bytes(1, bits_per_value).unwrap(),
                estimate
            );
            let per_chunk = if has_dictionary {
                let expanded = match bits_per_value {
                    Some(bits) => (64 * bits).div_ceil(8),
                    None => 64 * 7 + 65 * 4,
                };
                expanded + 32 * 8 + chunk.len() as u64
            } else {
                (32 * bits_per_value.unwrap()).div_ceil(8) + chunk.len() as u64
            };
            assert_eq!(
                estimate.bytes,
                dictionary_bytes
                    + 2 * per_chunk * num_chunks as u64
                    + u64::from(is_nullable) * 3 * 64
                    + u64::from(bits_per_value == Some(1)) * 64
                    + u64::from(has_dictionary && bits_per_value == Some(0)) * 64
            );
        }
        assert_eq!(
            decoder.decoded_repeated_dictionary_bytes(0).unwrap(),
            Default::default()
        );
        let retained = decoder.decoded_repeated_dictionary_bytes(1);
        if has_dictionary {
            let retained = retained.unwrap();
            assert_eq!(retained.max_items, 64 * num_chunks as u64);
            // Count null/empty structural slots, not just the 32 stored keys,
            // and retain the dictionary once even across continuation chunks.
            assert_eq!(
                retained.bytes,
                dictionary_bytes
                    + 2 * (64 * 8 + chunk.len() as u64) * num_chunks as u64
                    + u64::from(is_nullable) * 2 * 64
            );
            assert_eq!(
                decoder.decoded_repeated_dictionary_bytes(1).unwrap(),
                retained
            );
        } else {
            let error = retained.unwrap_err();
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            assert!(
                error
                    .to_string()
                    .contains("materialized retained dictionary buffers")
            );
        }
        assert_eq!(decoder.offset_in_current_chunk, 0);
        assert_eq!(decoder.instructions.len(), num_chunks);
        assert_eq!(decoder.loaded_chunks.len(), num_chunks);
    }

    #[rstest]
    fn test_miniblock_cancelled_tasks_release_exhausted_input(
        #[values(false, true)] disjoint_selections: bool,
        #[values(1, 2)] batch_size: u64,
    ) {
        // Cancellation drops tasks before decoding. Track the input allocation,
        // including when a partial drain or a later selection still needs it.
        let owner: Arc<[u8]> = Arc::from([0_u8; 16]);
        let weak = Arc::downgrade(&owner);
        let instructions = if disjoint_selections {
            [(0, 1), (2, 1)].as_slice()
        } else {
            [(0, 2)].as_slice()
        }
        .iter()
        .map(|&(rows_to_skip, rows_to_take)| ChunkInstructions {
            chunk_idx: 0,
            preamble: PreambleAction::Absent,
            rows_to_skip,
            rows_to_take,
            take_trailer: false,
        })
        .collect();
        let mut decoder = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
            def_meaning: Arc::from([]),
            loaded_chunks: VecDeque::from([LoadedChunk {
                data: LanceBuffer::reinterpret_slice(owner),
                items_in_chunk: if disjoint_selections { 3 } else { 2 },
                chunk_idx: 0,
            }]),
            instructions,
            offset_in_current_chunk: 0,
            num_rows: 2,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: false,
        };

        let input = decoder.loaded_chunks[0].data.clone().into_buffer();
        let first = decoder.drain(batch_size).unwrap();
        // The observer and task each hold one reference. Only a split batch
        // leaves another on the decoder, even for disjoint selections.
        assert_eq!(input.strong_count(), 2 + usize::from(batch_size == 1));
        drop(input);
        assert!(weak.upgrade().is_some());
        if batch_size == 1 {
            drop(first);
            assert!(weak.upgrade().is_some(), "remaining selection needs input");
            let last = decoder.drain(1).unwrap();
            assert!(weak.upgrade().is_some(), "pending task needs input");
            drop(last);
        } else {
            drop(first);
        }
        assert!(weak.upgrade().is_none(), "exhausted decoder retains input");
        std::hint::black_box(&decoder);
    }

    #[test]
    fn test_miniblock_decode_uses_exact_fixed_width_output_size() {
        #[derive(Debug)]
        struct FixedWidthMiniBlockDecompressor;

        impl MiniBlockDecompressor for FixedWidthMiniBlockDecompressor {
            fn decompress(
                &self,
                data: Vec<LanceBuffer>,
                num_values: u64,
            ) -> crate::Result<DataBlock> {
                assert_eq!(data.len(), 1);
                Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: data.into_iter().next().unwrap(),
                    bits_per_value: 32,
                    num_values,
                    block_info: BlockInfo::new(),
                }))
            }

            fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
                num_values.checked_mul(4)
            }
        }

        let num_rows = 512;
        let expected_size = num_rows * 4;
        let mut chunk_data = Vec::new();
        chunk_data.extend_from_slice(&0_u16.to_le_bytes());
        chunk_data.extend_from_slice(&(expected_size as u16).to_le_bytes());
        let header_padding =
            lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(chunk_data.len());
        chunk_data.resize(chunk_data.len() + header_padding, 0);
        chunk_data.resize(chunk_data.len() + expected_size as usize, 7);

        let task = DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(FixedWidthMiniBlockDecompressor),
            dictionary_data: None,
            def_meaning: Arc::from([]),
            num_buffers: 1,
            max_visible_level: 0,
            instructions: vec![ChunkDrainInstructions {
                chunk_instructions: ChunkInstructions {
                    chunk_idx: 0,
                    preamble: PreambleAction::Absent,
                    rows_to_skip: 0,
                    rows_to_take: num_rows,
                    take_trailer: false,
                },
                rows_to_skip: 0,
                rows_to_take: num_rows,
                preamble_action: PreambleAction::Absent,
            }],
            chunks: vec![LoadedChunk {
                data: LanceBuffer::from(chunk_data),
                items_in_chunk: num_rows,
                chunk_idx: 0,
            }],
            has_large_chunk: false,
        };

        let decoded = Box::new(task).decode().unwrap();
        let values = decoded.data.as_fixed_width_ref().unwrap();
        assert_eq!(values.data.len(), expected_size as usize);
        assert_eq!(
            values.data.clone().into_buffer().capacity(),
            expected_size as usize
        );
    }

    // Exercise the builder directly with overlapping and out-of-order ranges,
    // independent of how the scheduler normalizes user requests.
    fn sparse_task(
        data: LanceBuffer,
        items_in_chunk: u64,
        codec: Arc<dyn MiniBlockDecompressor>,
    ) -> DecodeMiniBlockTask {
        DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: codec,
            dictionary_data: None,
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            num_buffers: 1,
            max_visible_level: 0,
            chunks: vec![LoadedChunk {
                data,
                items_in_chunk,
                chunk_idx: 0,
            }],
            instructions: [(2, 2), (0, 1), (2, 1), (2, 2)]
                .into_iter()
                .map(|(rows_to_skip, rows_to_take)| ChunkDrainInstructions {
                    chunk_instructions: ChunkInstructions {
                        chunk_idx: 0,
                        preamble: PreambleAction::Absent,
                        rows_to_skip,
                        rows_to_take,
                        take_trailer: false,
                    },
                    rows_to_skip: 0,
                    rows_to_take,
                    preamble_action: PreambleAction::Absent,
                })
                .collect(),
            has_large_chunk: false,
        }
    }

    #[rstest]
    fn test_sparse_nullable_builder_capacity(#[values(false, true)] repeated: bool) {
        let flat = |bits_per_value| {
            Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value,
            }))
        };
        let mut chunk = Vec::new();
        let header: &[u16] = if repeated {
            &[6, 12, 12, 6]
        } else {
            &[6, 12, 6]
        };
        chunk.extend_from_slice(bytemuck::cast_slice(header));
        chunk.resize(8, 0);
        if repeated {
            // [a, b], [c], [null], [e, f]
            chunk.extend_from_slice(bytemuck::cast_slice(&[1_u16, 0, 1, 1, 1, 0, 0, 0]));
        }
        chunk.extend_from_slice(bytemuck::cast_slice(&[0_u16, 0, 0, 1, 0, 0, 0, 0]));
        chunk.extend_from_slice(b"abcdef");
        let mut task = sparse_task(LanceBuffer::from(chunk), 6, flat(8));
        task.def_decompressor = Some(flat(16));
        task.max_visible_level = 1;
        task.def_meaning = if repeated {
            task.rep_decompressor = Some(flat(16));
            Arc::from([
                DefinitionInterpretation::NullableItem,
                DefinitionInterpretation::AllValidList,
            ])
        } else {
            Arc::from([DefinitionInterpretation::NullableItem])
        };
        let mut decoded = Box::new(task).decode().unwrap();
        let values = decoded.data.as_fixed_width_ref().unwrap();
        let expected: &[u8] = if repeated { b"defabddef" } else { b"cdaccd" };
        assert_eq!(values.data.as_ref(), expected);
        assert_eq!(values.data.clone().into_buffer().capacity(), expected.len());
        let mut validity = arrow_buffer::BooleanBufferBuilder::new(expected.len());
        decoded.repdef.unravel_validity(&mut validity).unwrap();
        assert!(
            validity
                .finish()
                .iter()
                .eq(expected.iter().map(|&v| v != b'd'))
        );
        if repeated {
            let mut offsets = Vec::<i32>::new();
            decoded.repdef.unravel_offsets(&mut offsets, None).unwrap();
            assert_eq!(offsets, [0, 1, 3, 5, 6, 7, 9]);
        }
    }

    #[rstest]
    #[case::single_chunk(false, false)]
    #[case::partial_only(true, false)]
    #[case::partial_then_complete_twice(true, true)]
    fn test_sparse_binary_builder_capacity(
        #[case] cross_chunk: bool,
        #[case] repeat_complete: bool,
        #[values(32, 64)] bits: u8,
    ) {
        let payload = binary_value_buffer(&[b"a", &[0; 8192], b"xyz", b""], bits);
        let mut task = sparse_task(
            miniblock_chunk(&payload, false),
            4,
            Arc::new(BinaryMiniBlockDecompressor::new(bits).unwrap()),
        );
        if cross_chunk {
            let second =
                miniblock_chunk(&binary_value_buffer(&[b"a", b"", b"xyz", b""], bits), false);
            task.chunks.push(LoadedChunk {
                data: second.clone(),
                items_in_chunk: 4,
                chunk_idx: 1,
            });
            for inst in &mut task.instructions[1..] {
                inst.chunk_instructions.chunk_idx = 1;
            }
            if repeat_complete {
                // The first read of chunk 1 is partial. Both later reads are complete.
                for inst in &mut task.instructions[2..] {
                    inst.chunk_instructions.rows_to_skip = 0;
                    inst.chunk_instructions.rows_to_take = 4;
                    inst.rows_to_take = 4;
                }
            }
            let first = task
                .value_decompressor
                .decompress_range(vec![LanceBuffer::from(payload)], 4, 2..4)
                .unwrap();
            let expected = if repeat_complete {
                second.len() as u64
            } else {
                0
            };
            assert_eq!(
                task.builder_capacity(&first, std::iter::once(0..2)),
                Some(expected)
            );
        }
        let decoded = Box::new(task).decode().unwrap();
        let values = decoded.data.as_variable_width_ref().unwrap();
        let (expected, offsets): (&[u8], &[i64]) = if repeat_complete {
            (b"xyzaaxyzaxyz", &[0, 3, 3, 4, 5, 5, 8, 8, 9, 9, 12, 12])
        } else {
            (b"xyzaxyzxyz", &[0, 3, 3, 4, 7, 10, 10])
        };
        assert_eq!(values.data.as_ref(), expected);
        if !cross_chunk {
            assert_eq!(
                values.data.clone().into_buffer().capacity(),
                values.data.len()
            );
        }
        assert_eq!(values.bits_per_offset, bits);
        if bits == 32 {
            let actual = values
                .offsets
                .borrow_to_typed_view::<i32>()
                .iter()
                .copied()
                .map(i64::from)
                .collect::<Vec<_>>();
            assert_eq!(actual, offsets);
        } else {
            assert_eq!(
                values.offsets.borrow_to_typed_view::<i64>().as_ref(),
                offsets
            );
        }
    }

    fn binary_value_buffer(values: &[&[u8]], bits_per_offset: u8) -> Vec<u8> {
        let header_bytes = (values.len() as u64 + 1) * u64::from(bits_per_offset / 8);
        let mut offsets = vec![header_bytes];
        let mut current = header_bytes;
        for value in values {
            current += value.len() as u64;
            offsets.push(current);
        }
        let mut buffer = if bits_per_offset == 32 {
            offsets
                .into_iter()
                .flat_map(|o| (o as u32).to_le_bytes())
                .collect::<Vec<_>>()
        } else {
            offsets
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>()
        };
        for value in values {
            buffer.extend_from_slice(value);
        }
        buffer.resize(
            buffer
                .len()
                .next_multiple_of(usize::from(bits_per_offset / 8)),
            0,
        );
        buffer
    }

    fn miniblock_chunk(value_buffer: &[u8], large_header: bool) -> LanceBuffer {
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&0_u16.to_le_bytes());
        if large_header {
            chunk.extend_from_slice(&(value_buffer.len() as u32).to_le_bytes());
        } else {
            chunk.extend_from_slice(&(value_buffer.len() as u16).to_le_bytes());
        }
        let padding =
            lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(chunk.len());
        chunk.resize(chunk.len() + padding, 0);
        chunk.extend_from_slice(value_buffer);
        let padding =
            lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(chunk.len());
        chunk.resize(chunk.len() + padding, 0);
        LanceBuffer::from(chunk.into_boxed_slice().into_vec())
    }

    #[rstest]
    #[tokio::test]
    async fn scattered_take_decodes_each_chunk_once(#[values(false, true)] dictionary: bool) {
        #[derive(Debug)]
        struct Counted<T> {
            inner: T,
            calls: AtomicUsize,
        }
        impl MiniBlockDecompressor for Counted<Box<dyn MiniBlockDecompressor>> {
            fn decompress(&self, data: Vec<LanceBuffer>, count: u64) -> crate::Result<DataBlock> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.decompress(data, count)
            }
            fn decompress_range(
                &self,
                data: Vec<LanceBuffer>,
                count: u64,
                range: std::ops::Range<u64>,
            ) -> crate::Result<DataBlock> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.decompress_range(data, count, range)
            }
            fn decoded_size_bytes(&self, count: u64) -> Option<u64> {
                self.inner.decoded_size_bytes(count)
            }
        }
        impl BlockDecompressor for Counted<ValueDecompressor> {
            fn decompress(
                &self,
                data: Option<LanceBuffer>,
                count: u64,
            ) -> crate::Result<DataBlock> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                BlockDecompressor::decompress(&self.inner, data, count)
            }
        }

        let flat = || ValueDecompressor::from_flat(&metadata::Flat { bits_per_value: 32 });
        let values = Arc::new(Counted {
            inner: if dictionary {
                Box::new(flat()) as Box<dyn MiniBlockDecompressor>
            } else {
                Box::new(BinaryMiniBlockDecompressor::new(32).unwrap())
            },
            calls: AtomicUsize::new(0),
        });
        let dict = Arc::new(Counted {
            inner: flat(),
            calls: AtomicUsize::new(0),
        });
        let mut data = Vec::new();
        let mut meta = Vec::new();
        for base in [0u32, 1024] {
            let rows = (base..base + 1024)
                .map(|i| (i % 31).to_le_bytes())
                .collect::<Vec<_>>();
            let payload = if dictionary {
                rows.concat()
            } else {
                binary_value_buffer(&rows.iter().map(|r| r.as_slice()).collect::<Vec<_>>(), 32)
            };
            let chunk = miniblock_chunk(&payload, false);
            let word = (((chunk.len() / MINIBLOCK_ALIGNMENT - 1) << 4) | 10) as u16;
            meta.extend_from_slice(&word.to_le_bytes());
            data.extend_from_slice(&chunk);
        }
        let dict_bytes = (0..31u32)
            .flat_map(|i| (i * 7).to_le_bytes())
            .collect::<Vec<_>>();
        let dict_location = (data.len() as u64, dict_bytes.len() as u64);
        let mut scheduler = super::MiniBlockScheduler {
            allow_sharding: false,
            structural_projection: None,
            structural_cache: None,
            buffers: super::MiniBlockBuffers {
                chunk_data: (0, data.len() as u64),
                chunk_metadata: (dict_location.0 + dict_location.1, meta.len() as u64),
                dictionary: dictionary.then_some(dict_location),
                repetition_index: None,
                metadata_word_bytes: 2,
            },
            priority: 0,
            items_in_page: 2048,
            repetition_index: None,
            num_buffers: 1,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: values.clone(),
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            dictionary: dictionary.then(|| super::MiniBlockSchedulerDictionary {
                dictionary_decompressor: dict.clone(),
                dictionary_buf_position_and_size: dict_location,
                dictionary_data_alignment: 4,
                num_dictionary_items: 31,
            }),
            page_meta: None,
            has_large_chunk: false,
        };
        let io: Arc<dyn crate::EncodingsIo> = Arc::new(SimulatedScheduler::new(data.into()));
        let mut buffers = vec![Bytes::from(meta)];
        if dictionary {
            buffers.push(Bytes::from(dict_bytes));
        }
        let init = scheduler
            .init_layout()
            .unwrap()
            .with_buffers(buffers)
            .unwrap();
        let state = scheduler.init_from_buffers(init, &io).await.unwrap();
        scheduler.try_load(&state).unwrap();

        let read = async |ranges: &[std::ops::Range<u64>]| {
            let task = scheduler
                .schedule_ranges(ranges, &io)
                .unwrap()
                .pop()
                .unwrap();
            let mut decoder = task.decoder_fut.await.unwrap();
            let page = decoder.drain(task.num_rows).unwrap().decode().unwrap();
            let capacity = match &page.data {
                DataBlock::Dictionary(d) => d.indices.data.clone().into_buffer().capacity(),
                DataBlock::VariableWidth(v) => v.data.clone().into_buffer().capacity(),
                other => panic!("unexpected block {other:?}"),
            };
            let ty = if dictionary {
                DataType::UInt32
            } else {
                DataType::Binary
            };
            (
                arrow_array::make_array(page.data.into_arrow(ty, true).unwrap()),
                capacity,
            )
        };
        let (scan, _) = read(&[0..2048]).await;
        assert_eq!(values.calls.swap(0, Ordering::Relaxed), 2);
        let indices = (0..2048u32).step_by(10).collect::<Vec<_>>();
        let ranges = indices
            .iter()
            .map(|&i| u64::from(i)..u64::from(i) + 1)
            .collect::<Vec<_>>();
        let (actual, capacity) = read(&ranges).await;
        let expected =
            arrow_select::take::take(&scan, &arrow_array::UInt32Array::from(indices), None)
                .unwrap();
        assert_eq!(&actual, &expected);
        assert_eq!(dict.calls.load(Ordering::Relaxed), usize::from(dictionary));
        assert_eq!(values.calls.load(Ordering::Relaxed), 2);
        // Both the binary values and the dictionary keys are four bytes each.
        // Allow geometric growth but no reservation for unselected rows.
        assert!(
            capacity <= 2 * actual.len() * 4,
            "retained {capacity} bytes"
        );
    }

    #[rstest]
    fn test_miniblock_single_binary_value_retains_only_compact_owned_input(
        #[values(32, 64)] bits_per_offset: u8,
        #[values(false, true)] large_header: bool,
        #[values(0, 1024, 2049)] payload_len: usize,
        #[values("owned", "shared", "custom", "oversized", "sliced")] ownership: &str,
    ) {
        let expected = vec![b'x'; payload_len];
        let chunk = miniblock_chunk(
            &binary_value_buffer(&[expected.as_slice()], bits_per_offset),
            large_header,
        );
        let mut alias = None;
        let mut owner = None;
        let chunk = match ownership {
            "owned" => chunk,
            "shared" => {
                alias = Some(chunk.clone());
                chunk
            }
            "custom" => {
                let mut backing = chunk.to_vec();
                backing.resize(backing.len() + 4096, 0);
                let backing: Arc<[u8]> = backing.into();
                owner = Some(Arc::downgrade(&backing));
                LanceBuffer::reinterpret_slice(backing).slice_with_length(0, chunk.len())
            }
            "oversized" => {
                let mut backing = Vec::with_capacity(chunk.len() + 4096);
                backing.extend_from_slice(&chunk);
                LanceBuffer::from(backing)
            }
            "sliced" => {
                let mut backing = vec![0; 16];
                backing.extend_from_slice(&chunk);
                LanceBuffer::from(backing).slice_with_length(16, chunk.len())
            }
            _ => unreachable!(),
        };
        let input_ptr = chunk.as_ptr();
        let task = DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(
                BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap(),
            ),
            dictionary_data: None,
            def_meaning: Arc::from([]),
            num_buffers: 1,
            max_visible_level: 0,
            instructions: vec![ChunkDrainInstructions {
                chunk_instructions: ChunkInstructions {
                    chunk_idx: 0,
                    preamble: PreambleAction::Absent,
                    rows_to_skip: 0,
                    rows_to_take: 1,
                    take_trailer: false,
                },
                rows_to_skip: 0,
                rows_to_take: 1,
                preamble_action: PreambleAction::Absent,
            }],
            chunks: vec![LoadedChunk {
                data: chunk,
                items_in_chunk: 1,
                chunk_idx: 0,
            }],
            has_large_chunk: large_header,
        };
        let decoded = Box::new(task).decode().unwrap();
        let values = decoded.data.as_variable_width_ref().unwrap();
        assert_eq!(values.num_values, 1);
        assert_eq!(values.data.as_ref(), expected.as_slice());
        if bits_per_offset == 32 {
            assert_eq!(
                values.offsets.borrow_to_typed_view::<u32>().as_ref(),
                &[0, payload_len as u32]
            );
        } else {
            assert_eq!(
                values.offsets.borrow_to_typed_view::<u64>().as_ref(),
                &[0, payload_len as u64]
            );
        }
        assert!(values.data.clone().into_buffer().capacity() <= payload_len + 64);
        if ownership == "owned" {
            assert_eq!(
                values.data.as_ptr(),
                input_ptr,
                "reuse the proven owned allocation"
            );
        }
        if let Some(alias) = alias {
            assert_eq!(alias.as_ptr(), input_ptr);
            assert_ne!(values.data.as_ptr(), input_ptr);
        }
        if let Some(owner) = owner {
            assert!(
                owner.upgrade().is_none(),
                "result must release hidden backing"
            );
        }
    }

    #[rstest]
    fn test_miniblock_selected_binary_value_reuses_only_compact_exhausted_input(
        #[values(32, 64)] bits_per_offset: u8,
        #[values(false, true)] large_header: bool,
        #[values(0, 128)] other_len: usize,
        #[values("first", "last", "partial")] selection: &str,
    ) {
        let expected = vec![b'x'; 1024];
        let other = vec![b'y'; other_len];
        let values = if selection == "last" {
            [other.as_slice(), expected.as_slice()]
        } else {
            [expected.as_slice(), other.as_slice()]
        };
        let chunk = miniblock_chunk(&binary_value_buffer(&values, bits_per_offset), large_header);
        let input_ptr = chunk.as_ptr();
        let selected_rows = if selection == "partial" { 2 } else { 1 };
        let mut decoder = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(
                BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap(),
            ),
            def_meaning: Arc::from([]),
            loaded_chunks: VecDeque::from([LoadedChunk {
                data: chunk,
                items_in_chunk: 2,
                chunk_idx: 0,
            }]),
            instructions: VecDeque::from([ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip: u64::from(selection == "last"),
                rows_to_take: selected_rows,
                take_trailer: false,
            }]),
            offset_in_current_chunk: 0,
            num_rows: selected_rows,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: large_header,
        };

        let decoded = decoder.drain(1).unwrap().decode().unwrap();
        let data = decoded.data.as_variable_width_ref().unwrap();
        assert_eq!(data.num_values, 1);
        assert_eq!(data.data.as_ref(), expected.as_slice());
        let offsets = if bits_per_offset == 32 {
            data.offsets
                .borrow_to_typed_view::<u32>()
                .iter()
                .map(|&value| u64::from(value))
                .collect::<Vec<_>>()
        } else {
            data.offsets.borrow_to_typed_view::<u64>().to_vec()
        };
        assert_eq!(offsets, [0, expected.len() as u64]);
        assert!(data.data.clone().into_buffer().capacity() <= expected.len() + 64);
        if selection != "partial" && other_len == 0 {
            // The other value and headers fit inside the retained-byte bound.
            // Selecting one row must not force a second payload allocation.
            assert_eq!(
                data.data.as_ptr(),
                input_ptr,
                "reuse exhausted compact input"
            );
        } else {
            assert_ne!(data.data.as_ptr(), input_ptr);
        }
        if selection == "partial" {
            // A live parent still owns the same input. Reusing it above would
            // corrupt the later row, even when its payload is empty.
            let remaining = decoder.drain(1).unwrap().decode().unwrap();
            let remaining = remaining.data.as_variable_width_ref().unwrap();
            assert_eq!(remaining.num_values, 1);
            assert_eq!(remaining.data.as_ref(), other.as_slice());
            assert!(remaining.data.clone().into_buffer().capacity() <= other_len + 64);
        }
    }

    fn binary_decoder(
        bits: u8,
        large_header: bool,
        chunks: Vec<(LanceBuffer, u64)>,
    ) -> MiniBlockDecoder {
        let num_rows = chunks.iter().map(|(_, rows)| *rows).sum();
        let mut loaded_chunks = VecDeque::with_capacity(chunks.len());
        let mut instructions = VecDeque::with_capacity(chunks.len());
        for (chunk_idx, (data, rows)) in chunks.into_iter().enumerate() {
            loaded_chunks.push_back(LoadedChunk {
                data,
                items_in_chunk: rows,
                chunk_idx,
            });
            instructions.push_back(ChunkInstructions {
                chunk_idx,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: rows,
                take_trailer: false,
            });
        }
        MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(bits).unwrap()),
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            loaded_chunks,
            instructions,
            offset_in_current_chunk: 0,
            num_rows,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: large_header,
        }
    }

    #[rstest]
    fn test_miniblock_binary_scan(
        #[values(32, 64)] bits: u8,
        #[values("owned", "custom", "prefix", "suffix", "joined")] mode: &str,
    ) {
        let first = binary_value_buffer(&[b"ab", b"", b"c"], bits);
        let mut chunk = miniblock_chunk(&first, true);
        let mut owner = None;
        if mode == "custom" {
            let mut bytes = chunk.to_vec();
            bytes.resize(bytes.len() + 4096, 0);
            let backing: Arc<[u8]> = bytes.into();
            owner = Some(Arc::downgrade(&backing));
            chunk = LanceBuffer::reinterpret_slice(backing).slice_with_length(0, chunk.len());
        } else if matches!(mode, "prefix" | "suffix") {
            let start = if mode == "prefix" { 0 } else { 4096 };
            let mut bytes = vec![0xff; chunk.len() + 4096];
            bytes[start..start + chunk.len()].copy_from_slice(&chunk);
            chunk = LanceBuffer::from(bytes).slice_with_length(start, chunk.len());
        }
        let payload = chunk
            .as_ptr()
            .wrapping_add(MINIBLOCK_ALIGNMENT + 4 * usize::from(bits / 8));
        let mut chunks = vec![(chunk, 3)];
        let mut expected = vec![0u64, 2, 2, 3];
        if mode == "joined" {
            chunks.push((
                miniblock_chunk(&binary_value_buffer(&[b"de", b"fgh"], bits), true),
                2,
            ));
            expected.extend([5, 8]);
        }
        let mut decoder = binary_decoder(bits, true, chunks);
        let rows = decoder.num_rows;
        let planned = decoder.decoded_bytes(rows).unwrap();
        let decoded = decoder.drain(rows).unwrap().decode().unwrap();
        let values = decoded.data.as_variable_width_ref().unwrap();
        assert_eq!(values.data.as_ptr() == payload, mode == "owned");
        assert!(owner.is_none_or(|weak| weak.upgrade().is_none()));
        assert_eq!(values.num_values, rows);
        assert_eq!(values.bits_per_offset, bits);
        assert_eq!(
            values.data.as_ref(),
            &b"abcdefgh"[..*expected.last().unwrap() as usize]
        );
        let offsets = if bits == 32 {
            values
                .offsets
                .borrow_to_typed_view::<u32>()
                .iter()
                .copied()
                .map(u64::from)
                .collect::<Vec<_>>()
        } else {
            values.offsets.borrow_to_typed_view::<u64>().to_vec()
        };
        assert_eq!(offsets, expected);
        let capacity = values.data.clone().into_buffer().capacity();
        assert!(capacity as u64 <= planned);
        assert!(decoded.data.data_size() <= planned);
        let retained = capacity + values.offsets.clone().into_buffer().capacity();
        assert!(retained as u64 <= 2 * planned);
        if mode != "owned" {
            assert_eq!(capacity, values.data.len());
        }
    }

    #[rstest]
    fn test_miniblock_binary_scan_repeated_last_chunk(#[values(32, 64)] bits: u8) {
        let mut decoder = binary_decoder(
            bits,
            true,
            vec![
                (
                    miniblock_chunk(&binary_value_buffer(&[b"a"], bits), true),
                    1,
                ),
                (
                    miniblock_chunk(&binary_value_buffer(&[b"bc"], bits), true),
                    1,
                ),
            ],
        );
        // Every selection covers a whole chunk, but joining the two inputs
        // directly would drop the final repeated index.
        decoder
            .instructions
            .push_back(decoder.instructions[1].clone());
        decoder.num_rows = 3;
        let prefix = decoder.decoded_bytes(2).unwrap();
        let planned = decoder.decoded_bytes(3).unwrap();
        // The repeated selection adds its payload and two offsets, but no new input chunk.
        assert_eq!(planned, prefix + 2 + 2 * u64::from(bits / 8));
        let decoded = decoder.drain(3).unwrap().decode().unwrap();
        let values = decoded.data.as_variable_width_ref().unwrap();
        assert_eq!(values.num_values, 3);
        assert_eq!(values.bits_per_offset, bits);
        if bits == 32 {
            assert_eq!(
                values.offsets.borrow_to_typed_view::<u32>().as_ref(),
                &[0, 1, 3, 5]
            );
        } else {
            assert_eq!(
                values.offsets.borrow_to_typed_view::<u64>().as_ref(),
                &[0, 1, 3, 5]
            );
        }
        assert_eq!(values.data.as_ref(), b"abcbc");
        assert!(decoded.data.data_size() <= planned);
    }

    #[test]
    fn test_miniblock_binary_scan_checks_interior_offsets() {
        let good = binary_value_buffer(&[b"ab", b"cd"], 32);
        let mut bad = good.clone();
        bad[4..8].copy_from_slice(&17u32.to_le_bytes());
        let mut decoder = binary_decoder(
            32,
            true,
            vec![
                (miniblock_chunk(&good, true), 2),
                (miniblock_chunk(&bad, true), 2),
            ],
        );
        let error = decoder.drain(4).unwrap().decode().unwrap_err();
        assert!(error.to_string().contains("offset at position 2 decreases"));
    }

    #[rstest::rstest]
    fn test_miniblock_planned_binary_bytes_bound_partial_drain(
        #[values(32, 64)] bits_per_offset: u8,
        #[values(false, true)] large_header: bool,
    ) {
        let values = [
            vec![b'a'; 1024],
            vec![b'b'; 8192],
            vec![b'c'; 1024],
            vec![b'd'; 8192],
            vec![b'e'; 1024],
        ];
        let slices = values.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let chunk_data =
            miniblock_chunk(&binary_value_buffer(&slices, bits_per_offset), large_header);
        let chunk_size = chunk_data.len() as u64;
        let mut decoder = binary_decoder(
            bits_per_offset,
            large_header,
            vec![(chunk_data, values.len() as u64)],
        );

        let first = decoder.drain(2).unwrap().decode().unwrap();
        let planned = decoder.decoded_bytes(3).unwrap();
        let actual = decoder.drain(3).unwrap().decode().unwrap();
        assert_eq!(planned, chunk_size.max(actual.data.data_size()));
        for (decoded, selected) in [(first, &values[..2]), (actual, &values[2..])] {
            let data = decoded.data.as_variable_width_ref().unwrap();
            let offsets = if bits_per_offset == 32 {
                data.offsets
                    .borrow_to_typed_view::<u32>()
                    .iter()
                    .map(|&v| v as usize)
                    .collect::<Vec<_>>()
            } else {
                data.offsets
                    .borrow_to_typed_view::<u64>()
                    .iter()
                    .map(|&v| v as usize)
                    .collect::<Vec<_>>()
            };
            assert_eq!(data.num_values as usize, selected.len());
            for (row, expected) in selected.iter().enumerate() {
                assert_eq!(
                    &data.data[offsets[row]..offsets[row + 1]],
                    expected.as_slice()
                );
            }
            // A partial decode must not reserve output for unrelated chunk
            // values: that prevents compact consumers from reusing its buffer.
            let buffer = data.data.clone().into_buffer();
            assert!(
                buffer.capacity() <= buffer.len() + 64,
                "selected {} bytes retained {} bytes",
                buffer.len(),
                buffer.capacity()
            );
        }
    }

    #[rstest]
    #[case::utf8(DataType::Utf8)]
    #[case::large_utf8(DataType::LargeUtf8)]
    #[case::binary(DataType::Binary)]
    #[case::large_binary(DataType::LargeBinary)]
    fn test_miniblock_planned_variable_field_bytes(
        #[case] data_type: DataType,
        #[values(false, true)] nullable: bool,
        #[values("flat", "range", "delta")] offset_codec: &str,
        #[values(false, true)] disjoint: bool,
        #[values(1, 4, 16)] batch_size: u64,
    ) {
        let bits_per_offset = if matches!(data_type, DataType::Utf8 | DataType::Binary) {
            32
        } else {
            64
        };
        let mut field = StructuralPrimitiveFieldDecoder::new(
            &Arc::new(Field::new("value", data_type.clone(), nullable)),
            true,
        );
        let mut expected = Vec::new();
        for page_idx in 0..2 {
            let mut chunks = VecDeque::new();
            let mut value_encoding = None;
            for chunk_idx in 0..2 {
                let mut offsets = vec![0_u64];
                let mut values = Vec::new();
                let mut defs = Vec::new();
                for i in 0..4 {
                    let row = page_idx * 8 + chunk_idx * 4 + i;
                    let length = if offset_codec == "range" {
                        3
                    } else {
                        [0, 3, 257, 1][i]
                    };
                    let value = char::from(b'a' + row as u8).to_string().repeat(length);
                    let is_null = nullable && row % 3 == 0;
                    if !disjoint || i != 1 {
                        expected.push((!is_null).then_some(value.clone()));
                    }
                    values.extend_from_slice(value.as_bytes());
                    offsets.push(values.len() as u64);
                    defs.extend_from_slice(&u16::from(is_null).to_le_bytes());
                }
                let (payload, encoding) = if offset_codec == "delta" {
                    let data = if bits_per_offset == 32 {
                        LanceBuffer::reinterpret_vec(
                            offsets.iter().map(|&v| v as u32).collect::<Vec<_>>(),
                        )
                    } else {
                        LanceBuffer::reinterpret_vec(offsets)
                    };
                    DeltaEncoder::new(bits_per_offset, 0, Box::new(ValueEncoder::default()))
                        .compress(DataBlock::FixedWidth(FixedWidthDataBlock {
                            data,
                            bits_per_value: bits_per_offset,
                            num_values: 5,
                            block_info: BlockInfo::default(),
                        }))
                        .unwrap()
                } else if offset_codec == "flat" {
                    let slices = offsets
                        .windows(2)
                        .map(|pair| &values[pair[0] as usize..pair[1] as usize])
                        .collect::<Vec<_>>();
                    values = binary_value_buffer(&slices, bits_per_offset as u8);
                    (None, EncodingUtils::flat(bits_per_offset))
                } else {
                    (None, EncodingUtils::range(bits_per_offset, 0, 3))
                };
                value_encoding = Some(metadata::Variable {
                    offsets: Some(Box::new(encoding)),
                });
                let mut sections = Vec::new();
                if nullable {
                    sections.push(LanceBuffer::from(defs));
                }
                sections.extend(payload);
                sections.push(LanceBuffer::from(values));
                let mut chunk = 4_u16.to_le_bytes().to_vec();
                for section in &sections {
                    chunk.extend_from_slice(&(section.len() as u16).to_le_bytes());
                }
                for section in sections {
                    chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
                    chunk.extend_from_slice(&section);
                }
                chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
                chunks.push_back(LoadedChunk {
                    data: LanceBuffer::from(chunk),
                    items_in_chunk: 4,
                    chunk_idx,
                });
            }
            let page = MiniBlockDecoder {
                structural_projection: None,
                rep_decompressor: None,
                def_decompressor: nullable.then(|| {
                    Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                        bits_per_value: 16,
                    })) as Arc<dyn BlockDecompressor>
                }),
                value_decompressor: Arc::new(
                    BinaryMiniBlockDecompressor::from_variable(&value_encoding.unwrap()).unwrap(),
                ),
                def_meaning: Arc::from([if nullable {
                    DefinitionInterpretation::NullableItem
                } else {
                    DefinitionInterpretation::AllValidItem
                }]),
                instructions: chunks
                    .iter()
                    .flat_map(|chunk| {
                        let ranges = if disjoint {
                            &[(0, 1), (2, 2)][..]
                        } else {
                            &[(0, 4)][..]
                        };
                        ranges
                            .iter()
                            .map(move |&(rows_to_skip, rows_to_take)| ChunkInstructions {
                                chunk_idx: chunk.chunk_idx,
                                preamble: PreambleAction::Absent,
                                rows_to_skip,
                                rows_to_take,
                                take_trailer: false,
                            })
                    })
                    .collect(),
                loaded_chunks: chunks,
                offset_in_current_chunk: 0,
                num_rows: if disjoint { 6 } else { 8 },
                num_buffers: 1 + u64::from(offset_codec == "delta"),
                dictionary: None,
                dictionary_max_value_size: Default::default(),
                has_large_chunk: false,
            };
            field
                .accept_page(LoadedPageShard {
                    decoder: Box::new(page),
                    path: VecDeque::new(),
                })
                .unwrap();
        }

        let num_rows = expected.len() as u64;
        let mut start = 0;
        while start < num_rows {
            let count = batch_size.min(num_rows - start);
            assert_eq!(field.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let planned = field.plan_decoded_bytes(num_rows - start).unwrap();
            assert_eq!(field.plan_decoded_bytes(num_rows - start).unwrap(), planned);
            let decoded = field.drain(count).unwrap().decode().unwrap();
            let end = start + count;
            let expected_array = arrow_cast::cast(
                &StringArray::from(expected[start as usize..end as usize].to_vec()),
                &data_type,
            )
            .unwrap();
            assert_eq!(decoded.array.as_ref(), expected_array.as_ref());
            let data = decoded.array.to_data();
            let actual_bytes = data
                .buffers()
                .iter()
                .map(|buffer| buffer.len() as u64)
                .sum::<u64>()
                + data
                    .nulls()
                    .map_or(0, |nulls| nulls.len().div_ceil(8) as u64);
            let candidate = CANDIDATE_BATCH_SIZES
                .iter()
                .position(|&n| u64::from(n) >= count)
                .unwrap();
            assert!(planned[candidate] >= actual_bytes);
            start = end;
        }
        assert_eq!(start, num_rows);
        assert_eq!(field.plan_decoded_bytes(0).unwrap(), [0; 8]);
    }

    #[rstest]
    #[case::generic_contiguous(true, false)]
    #[case::generic_disjoint(true, true)]
    #[case::flat_disjoint(false, true)]
    fn test_miniblock_planned_variable_retained_capacity(
        #[case] generic: bool,
        #[case] disjoint: bool,
        #[values(4, 64, 256)] rows_per_chunk: u64,
        #[values(32, 64)] bits_per_offset: u64,
        #[values(false, true)] cross_chunk: bool,
        #[values(0, 256)] value_length: usize,
    ) {
        let data_type = if bits_per_offset == 32 {
            DataType::Utf8
        } else {
            DataType::LargeUtf8
        };
        let chunk_items = rows_per_chunk + u64::from(disjoint);
        let has_large_chunk = chunk_items * value_length as u64
            + (chunk_items + 1) * (bits_per_offset / 8)
            > u64::from(u16::MAX);
        let chunks: VecDeque<_> = (0..2)
            .map(|chunk_idx| {
                let value = vec![b'a' + chunk_idx as u8; value_length];
                let buffer = if generic {
                    value.repeat(chunk_items as usize)
                } else {
                    binary_value_buffer(
                        &vec![value.as_slice(); chunk_items as usize],
                        bits_per_offset as u8,
                    )
                };
                let data = miniblock_chunk(&buffer, has_large_chunk);
                LoadedChunk {
                    data,
                    items_in_chunk: chunk_items,
                    chunk_idx,
                }
            })
            .collect();
        let page = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(
                BinaryMiniBlockDecompressor::from_variable(&metadata::Variable {
                    offsets: Some(Box::new(if generic && value_length == 0 {
                        EncodingUtils::constant(Some(Bytes::from(vec![
                            0;
                            (bits_per_offset / 8)
                                as usize
                        ])))
                    } else if generic {
                        EncodingUtils::range(bits_per_offset, 0, value_length as u64)
                    } else {
                        EncodingUtils::flat(bits_per_offset)
                    })),
                })
                .unwrap(),
            ),
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            instructions: chunks
                .iter()
                .flat_map(|chunk| {
                    let ranges = if disjoint {
                        vec![(0, rows_per_chunk - 1), (rows_per_chunk, 1)]
                    } else {
                        vec![(0, rows_per_chunk)]
                    };
                    ranges
                        .into_iter()
                        .map(move |(rows_to_skip, rows_to_take)| ChunkInstructions {
                            chunk_idx: chunk.chunk_idx,
                            preamble: PreambleAction::Absent,
                            rows_to_skip,
                            rows_to_take,
                            take_trailer: false,
                        })
                })
                .collect(),
            loaded_chunks: chunks,
            offset_in_current_chunk: 0,
            num_rows: rows_per_chunk * 2,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk,
        };
        let mut field = StructuralPrimitiveFieldDecoder::new(
            &Arc::new(Field::new("value", data_type, false)),
            true,
        );
        field
            .accept_page(LoadedPageShard {
                decoder: Box::new(page),
                path: VecDeque::new(),
            })
            .unwrap();
        field.drain(1).unwrap().decode().unwrap();
        let count = rows_per_chunk - u64::from(!cross_chunk);
        let estimates = field.plan_decoded_bytes(count).unwrap();
        assert_eq!(field.plan_decoded_bytes(count).unwrap(), estimates);
        let decoded = field.drain(count).unwrap().decode().unwrap();
        let candidate = CANDIDATE_BATCH_SIZES
            .iter()
            .position(|&n| u64::from(n) >= count)
            .unwrap();
        // Bound both buffer capacities before the batch planner adds its offsets
        // and validity margin.
        let budget = 2 * estimates[candidate];
        let retained = decoded.array.get_buffer_memory_size() as u64;
        assert_eq!(decoded.array.len() as u64, count);
        assert!(
            retained <= budget,
            "retained {retained} bytes, budget {budget}"
        );
    }

    #[rstest]
    #[case::contiguous_large(false, u64::MAX - 8, Some(u64::MAX - 8))]
    #[case::disjoint_small(true, 4, Some(20))]
    #[case::disjoint_large(true, u64::MAX / 2 - 8, Some(u64::MAX - 17))]
    #[case::disjoint_overflow(true, u64::MAX / 2 + 1, None)]
    fn test_miniblock_disjoint_allocation_overflow(
        #[case] disjoint: bool,
        #[case] decoded_bytes: u64,
        #[case] expected: Option<u64>,
    ) {
        #[derive(Debug)]
        struct EstimateOnly(u64);

        impl MiniBlockDecompressor for EstimateOnly {
            fn decompress(&self, _: Vec<LanceBuffer>, _: u64) -> crate::Result<DataBlock> {
                panic!("planning must not decompress values");
            }

            fn decoded_bytes_from_chunk(&self, _: &[LanceBuffer], _: u64, _: u64) -> Option<u64> {
                Some(self.0)
            }
        }

        let data = miniblock_chunk(&[0; 8], false);
        assert_eq!(data.len(), 16);
        let ranges = if disjoint {
            &[(0, 1), (2, 1)][..]
        } else {
            &[(0, 2)][..]
        };
        let decoder = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(EstimateOnly(decoded_bytes)),
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            instructions: ranges
                .iter()
                .map(|&(rows_to_skip, rows_to_take)| ChunkInstructions {
                    chunk_idx: 0,
                    preamble: PreambleAction::Absent,
                    rows_to_skip,
                    rows_to_take,
                    take_trailer: false,
                })
                .collect(),
            loaded_chunks: VecDeque::from([LoadedChunk {
                data,
                items_in_chunk: 3,
                chunk_idx: 0,
            }]),
            offset_in_current_chunk: 0,
            num_rows: 2,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: false,
        };
        for _ in 0..2 {
            let estimate = decoder.decoded_bytes(2);
            if let Some(expected) = expected {
                assert_eq!(estimate.unwrap(), expected);
            } else {
                let error = estimate.unwrap_err();
                assert!(matches!(error, lance_core::Error::NotSupported { .. }));
                assert!(
                    error
                        .to_string()
                        .contains("miniblock decoded byte count overflowed"),
                    "{error}"
                );
            }
        }
    }

    #[cfg(feature = "zstd")]
    #[rstest]
    #[case::non_nullable(false, false, false)]
    #[case::nullable_field(true, false, false)]
    #[case::nullable_struct(false, true, false)]
    #[case::nullable_struct_and_field(true, true, false)]
    #[case::multiple_children(false, false, true)]
    fn test_miniblock_planned_general_large_bound(
        #[case] is_field_nullable: bool,
        #[case] is_struct_nullable: bool,
        #[case] has_other_child: bool,
        #[values(false, true)] is_large: bool,
        #[values(32, 64)] bits_per_offset: u8,
    ) {
        let bound = if is_large { u64::MAX - 7 } else { 1024 };
        let data = miniblock_chunk(&bound.to_le_bytes(), false);
        let encoding = EncodingUtils::wrapped(
            CompressionConfig::new(CompressionScheme::Zstd, None),
            EncodingUtils::variable(EncodingUtils::flat(u64::from(bits_per_offset))),
        )
        .unwrap();
        let strategy = DefaultDecompressionStrategy::default();
        let page = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: strategy
                .create_miniblock_decompressor(&encoding, &strategy)
                .unwrap()
                .into(),
            def_meaning: Arc::from([]),
            loaded_chunks: VecDeque::from([LoadedChunk {
                data,
                items_in_chunk: 64,
                chunk_idx: 0,
            }]),
            instructions: VecDeque::from([ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 64,
                take_trailer: false,
            }]),
            offset_in_current_chunk: 0,
            num_rows: 64,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: false,
        };
        let data_type = if bits_per_offset == 32 {
            DataType::Utf8
        } else {
            DataType::LargeUtf8
        };
        let mut fields = vec![Field::new("value", data_type, is_field_nullable)];
        if has_other_child {
            fields.push(Field::new("id", DataType::Int64, false));
        }
        let mut decoder =
            StructuralStructDecoder::new(fields.into(), false, false, is_struct_nullable).unwrap();
        decoder
            .accept_page(LoadedPageShard {
                decoder: Box::new(page),
                path: VecDeque::from([0]),
            })
            .unwrap();
        let result = decoder.plan_decoded_bytes(64);
        if is_large && (is_field_nullable || is_struct_nullable || has_other_child) {
            let error = result.unwrap_err();
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            assert!(error.to_string().contains("overflowed u64"), "{error}");
        } else {
            let expected = CANDIDATE_BATCH_SIZES.map(|candidate| {
                let rows = u64::from(candidate).min(64);
                bound
                    + u64::from(is_field_nullable || is_struct_nullable) * rows.div_ceil(8)
                    + u64::from(is_struct_nullable) * rows.div_ceil(8)
                    + u64::from(has_other_child) * rows * 8
            });
            assert_eq!(result.unwrap(), expected);
        }
    }

    #[rstest]
    #[case::full(false)]
    #[case::sparse(true)]
    fn test_general_binary_builder_capacity(
        #[case] sparse: bool,
        #[values(CompressionScheme::Zstd, CompressionScheme::Lz4)] scheme: CompressionScheme,
    ) {
        let compression = CompressionConfig::new(scheme, None);
        let compressor = GeneralBufferCompressor::get_compressor(compression).unwrap();
        let mut rng = StdRng::seed_from_u64(42);
        let mut expected = Vec::new();
        let chunks = (0..4)
            .map(|index| {
                // Leave just enough repetition to make the stored size fall
                // slightly short of the payload when appending the last chunk.
                let mut large = vec![0; 16384];
                rng.fill_bytes(&mut large[512..]);
                let rows: [&[u8]; 4] = [&[index], &large, b"last", b""];
                let mut compressed = Vec::new();
                compressor
                    .compress(&binary_value_buffer(&rows, 32), &mut compressed)
                    .unwrap();
                let chunk = miniblock_chunk(&compressed, true);
                assert!((large.len() * 9 / 10..large.len()).contains(&chunk.len()));
                if sparse {
                    expected.extend([rows[0].to_vec(), rows[2].to_vec()]);
                } else {
                    expected.extend(rows.map(<[u8]>::to_vec));
                }
                (chunk, 4)
            })
            .collect();
        let mut decoder = binary_decoder(32, true, chunks);
        decoder.value_decompressor = Arc::new(GeneralMiniBlockDecompressor::new(
            Box::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
            compression,
        ));
        if sparse {
            decoder.instructions = decoder
                .instructions
                .iter()
                .flat_map(|inst| {
                    [0, 2].map(|rows_to_skip| ChunkInstructions {
                        rows_to_skip,
                        rows_to_take: 1,
                        ..inst.clone()
                    })
                })
                .collect();
        }
        let expected = BinaryArray::from_iter_values(expected);
        let decoded = decoder
            .drain(expected.len() as u64)
            .unwrap()
            .decode()
            .unwrap()
            .data;
        let actual = BinaryArray::from(decoded.into_arrow(DataType::Binary, true).unwrap());
        assert_eq!(actual, expected);
        let capacity = actual.values().capacity();
        let payload = expected.value_data().len();
        assert!(
            capacity <= payload + 64,
            "retained {capacity} bytes for {payload} bytes of payload"
        );
    }

    #[cfg(feature = "zstd")]
    #[rstest]
    fn test_general_binary_builder_capacity_rejects_oversized_prefix(
        #[values(1_u64 << 40, u64::MAX - 7)] declared: u64,
    ) {
        let compression = CompressionConfig::new(CompressionScheme::Zstd, None);
        let mut task = sparse_task(
            miniblock_chunk(&[], false),
            4,
            Arc::new(GeneralMiniBlockDecompressor::new(
                Box::new(BinaryMiniBlockDecompressor::new(64).unwrap()),
                compression,
            )),
        );
        // The first chunk is partially selected. Only the second, corrupt
        // chunk contributes to the hint, which we inspect before allocation.
        task.instructions.truncate(2);
        task.instructions[1].chunk_instructions.chunk_idx = 1;
        task.chunks.push(LoadedChunk {
            data: miniblock_chunk(&declared.to_le_bytes(), false),
            items_in_chunk: 1,
            chunk_idx: 1,
        });
        let first = DataBlock::from_arrays(
            &[Arc::new(LargeBinaryArray::from_iter_values([b"a", b"b"]))],
            2,
        );
        assert_eq!(
            task.builder_capacity(&first, std::iter::once(0..2)),
            Some(task.chunks[1].data.len() as u64)
        );
    }

    #[rstest]
    #[case::full(&[64])]
    #[case::partial(&[1, 32, 31])]
    fn test_miniblock_planned_general_bytes(
        #[case] batch_sizes: &[u64],
        #[values(CompressionScheme::Lz4, CompressionScheme::Zstd)] scheme: CompressionScheme,
        #[values(32, 64)] bits_per_offset: u8,
        #[values(false, true)] large_header: bool,
        #[values(false, true)] is_fsst_encoded: bool,
    ) {
        let compression = CompressionConfig::new(scheme, None);
        let values = (0..64)
            .map(|row| {
                if row == 0 {
                    String::new()
                } else {
                    format!("{row}: {}", "abcdefgh".repeat(128))
                }
            })
            .collect::<Vec<_>>();
        let expected: ArrayRef = if bits_per_offset == 32 {
            Arc::new(StringArray::from(values.clone()))
        } else {
            Arc::new(LargeStringArray::from(values.clone()))
        };
        let inner: Box<dyn MiniBlockCompressor> = if is_fsst_encoded {
            Box::new(FsstMiniBlockEncoder::new(Some(4096)))
        } else {
            Box::new(BinaryMiniBlockEncoder::new(Some(4096)))
        };
        let (encoded, encoding) = GeneralMiniBlockCompressor::new(inner, compression)
            .compress(
                MiniBlockCompressionContext::new(0, true, true),
                DataBlock::from_arrays(std::slice::from_ref(&expected), expected.len() as u64),
            )
            .unwrap();
        assert!(matches!(
            encoding.compression,
            Some(metadata::compressive_encoding::Compression::General(_))
        ));
        assert!(encoded.chunks.len() > 1);
        let frame = GeneralBufferCompressor::get_compressor(compression).unwrap();
        let mut chunk_bounds = Vec::new();
        let mut byte_offset = 0;
        let mut row_offset = 0;
        let mut general_bytes = 0;
        let chunks = encoded
            .chunks
            .iter()
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let num_rows = if chunk.log_num_values == 0 {
                    encoded.num_values - row_offset
                } else {
                    1_u64 << chunk.log_num_values
                };
                let size = chunk.buffer_sizes[0] as usize;
                let compressed = encoded.data[0].slice_with_length(byte_offset, size);
                let raw_size = frame.exact_decompressed_size_of_value(&compressed).unwrap();
                general_bytes += raw_size;
                let data = miniblock_chunk(&compressed, large_header);
                let bound = raw_size * if is_fsst_encoded { 8 } else { 1 };
                chunk_bounds.push((
                    row_offset..row_offset + num_rows,
                    bound.max(data.len() as u64),
                ));
                row_offset += num_rows;
                byte_offset += size;
                LoadedChunk {
                    data,
                    items_in_chunk: num_rows,
                    chunk_idx,
                }
            })
            .collect();
        assert_eq!(row_offset, values.len() as u64);
        if is_fsst_encoded {
            // Ensure the fixture needs an FSST expansion bound, not just General's prefix.
            assert!(general_bytes < values.iter().map(|value| value.len() as u64).sum::<u64>());
        }
        let strategy = DefaultDecompressionStrategy::default();
        let mut decoder = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: strategy
                .create_miniblock_decompressor(&encoding, &strategy)
                .unwrap()
                .into(),
            def_meaning: Arc::from([]),
            loaded_chunks: chunks,
            instructions: chunk_bounds
                .iter()
                .enumerate()
                .map(|(chunk_idx, (rows, _))| ChunkInstructions {
                    chunk_idx,
                    preamble: PreambleAction::Absent,
                    rows_to_skip: 0,
                    rows_to_take: rows.end - rows.start,
                    take_trailer: false,
                })
                .collect(),
            offset_in_current_chunk: 0,
            num_rows: values.len() as u64,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: large_header,
        };

        let mut start = 0;
        for &num_rows in batch_sizes {
            let end = start + num_rows;
            assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
            let planned = decoder.decoded_bytes(num_rows).unwrap();
            assert_eq!(decoder.decoded_bytes(num_rows).unwrap(), planned);
            assert_eq!(
                planned,
                chunk_bounds
                    .iter()
                    .filter(|(rows, _)| rows.start < end && rows.end > start)
                    .map(|(_, bound)| bound)
                    .sum::<u64>()
            );
            let decoded = decoder.drain(num_rows).unwrap().decode().unwrap().data;
            assert!(planned >= decoded.data_size());
            let data = decoded.as_variable_width_ref().unwrap();
            assert_eq!(data.num_values, num_rows);
            let offsets = if bits_per_offset == 32 {
                data.offsets
                    .borrow_to_typed_view::<u32>()
                    .iter()
                    .map(|&offset| u64::from(offset))
                    .collect::<Vec<_>>()
            } else {
                data.offsets.borrow_to_typed_view::<u64>().to_vec()
            };
            for (row, expected) in values[start as usize..end as usize].iter().enumerate() {
                assert_eq!(
                    &data.data[offsets[row] as usize..offsets[row + 1] as usize],
                    expected.as_bytes()
                );
            }
            start = end;
        }
        assert_eq!(start, values.len() as u64);
        assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
    }

    #[rstest]
    #[case::full(&[8])]
    #[case::partial(&[1, 4, 3])]
    fn test_miniblock_planned_packed_struct_bytes(
        #[case] batch_sizes: &[u64],
        #[values(false, true)] large_header: bool,
    ) {
        let chunks = (0..2)
            .map(|chunk_idx| {
                let mut values = Vec::new();
                for id in (chunk_idx * 4)..(chunk_idx * 4 + 4) {
                    values.extend_from_slice(&(id as i32).to_le_bytes());
                    values.extend_from_slice(&(100 + id as i64).to_le_bytes());
                }
                let data = miniblock_chunk(&values, large_header);
                LoadedChunk {
                    data,
                    items_in_chunk: 4,
                    chunk_idx,
                }
            })
            .collect::<VecDeque<_>>();
        let chunk_sizes = chunks
            .iter()
            .map(|chunk| chunk.data.len() as u64)
            .collect::<Vec<_>>();
        let encoding = EncodingUtils::packed_struct(EncodingUtils::flat(96), vec![32, 64]);
        let strategy = DefaultDecompressionStrategy::default();
        let mut decoder = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: strategy
                .create_miniblock_decompressor(&encoding, &strategy)
                .unwrap()
                .into(),
            def_meaning: Arc::from([]),
            loaded_chunks: chunks,
            instructions: (0..2)
                .map(|chunk_idx| ChunkInstructions {
                    chunk_idx,
                    preamble: PreambleAction::Absent,
                    rows_to_skip: 0,
                    rows_to_take: 4,
                    take_trailer: false,
                })
                .collect(),
            offset_in_current_chunk: 0,
            num_rows: 8,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: large_header,
        };

        let mut start = 0;
        for &num_rows in batch_sizes {
            let end = start + num_rows;
            assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
            let planned = decoder.decoded_bytes(num_rows).unwrap();
            assert_eq!(decoder.decoded_bytes(num_rows).unwrap(), planned);
            // Page planning retains the full chunk bound for a partial selection.
            let expected = chunk_sizes[(start / 4) as usize..=((end - 1) / 4) as usize]
                .iter()
                .sum::<u64>();
            assert_eq!(planned, expected);
            let decoded = decoder.drain(num_rows).unwrap().decode().unwrap().data;
            assert!(planned >= decoded.data_size());
            let fields = &decoded.as_struct_ref().unwrap().children;
            let ids = fields[0]
                .as_fixed_width_ref()
                .unwrap()
                .data
                .borrow_to_typed_slice::<i32>();
            let values = fields[1]
                .as_fixed_width_ref()
                .unwrap()
                .data
                .borrow_to_typed_slice::<i64>();
            assert_eq!(
                ids.as_ref(),
                &(start as i32..end as i32).collect::<Vec<_>>()
            );
            assert_eq!(
                values.as_ref(),
                &(100 + start as i64..100 + end as i64).collect::<Vec<_>>()
            );
            start = end;
        }
        assert_eq!(start, 8);
        assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
    }

    fn dictionary_test_page(
        dictionary: DataBlock,
        indices: &[u32],
        is_nullable: bool,
    ) -> MiniBlockDecoder {
        let loaded_chunks: VecDeque<_> = indices
            .chunks(4)
            .enumerate()
            .map(|(chunk_idx, indices)| {
                let mut chunk = Vec::new();
                chunk.extend_from_slice(&(indices.len() as u16).to_le_bytes());
                if is_nullable {
                    chunk.extend_from_slice(&(indices.len() as u16 * 2).to_le_bytes());
                }
                chunk.extend_from_slice(&(indices.len() as u16 * 4).to_le_bytes());
                chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
                if is_nullable {
                    for i in 0..indices.len() {
                        let level = u16::from((chunk_idx * 4 + i).is_multiple_of(3));
                        chunk.extend_from_slice(&level.to_le_bytes());
                    }
                    chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
                }
                for index in indices {
                    chunk.extend_from_slice(&index.to_le_bytes());
                }
                chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
                LoadedChunk {
                    data: LanceBuffer::from(chunk),
                    items_in_chunk: indices.len() as u64,
                    chunk_idx,
                }
            })
            .collect();
        MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: is_nullable.then(|| {
                Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                    bits_per_value: 16,
                })) as Arc<dyn BlockDecompressor>
            }),
            value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 32,
            })),
            def_meaning: Arc::from([if is_nullable {
                DefinitionInterpretation::NullableItem
            } else {
                DefinitionInterpretation::AllValidItem
            }]),
            instructions: loaded_chunks
                .iter()
                .map(|chunk| ChunkInstructions {
                    chunk_idx: chunk.chunk_idx,
                    preamble: PreambleAction::Absent,
                    rows_to_skip: 0,
                    rows_to_take: chunk.items_in_chunk,
                    take_trailer: false,
                })
                .collect(),
            loaded_chunks,
            offset_in_current_chunk: 0,
            num_rows: indices.len() as u64,
            num_buffers: 1,
            dictionary: Some(Arc::new(dictionary)),
            dictionary_max_value_size: Default::default(),
            has_large_chunk: false,
        }
    }

    #[rstest]
    #[case::utf8(DataType::Utf8)]
    #[case::large_utf8(DataType::LargeUtf8)]
    #[case::binary(DataType::Binary)]
    #[case::large_binary(DataType::LargeBinary)]
    fn test_miniblock_planned_dictionary_field_bytes(
        #[case] data_type: DataType,
        #[values(false, true)] is_nullable: bool,
        #[values(&[16][..], &[1, 10, 5][..])] batch_sizes: &[u64],
    ) {
        let to_array = |values: Vec<Option<&str>>| -> ArrayRef {
            match data_type {
                DataType::Utf8 => Arc::new(StringArray::from(values)),
                DataType::LargeUtf8 => Arc::new(LargeStringArray::from(values)),
                DataType::Binary => Arc::new(BinaryArray::from(
                    values
                        .iter()
                        .map(|v| v.map(str::as_bytes))
                        .collect::<Vec<_>>(),
                )),
                DataType::LargeBinary => Arc::new(LargeBinaryArray::from(
                    values
                        .iter()
                        .map(|v| v.map(str::as_bytes))
                        .collect::<Vec<_>>(),
                )),
                _ => unreachable!(),
            }
        };
        let offset_width = if matches!(data_type, DataType::Utf8 | DataType::Binary) {
            4
        } else {
            8
        };
        let mut field = StructuralPrimitiveFieldDecoder::new(
            &Arc::new(Field::new("value", data_type.clone(), is_nullable)),
            true,
        );
        let mut expected_values = Vec::new();
        for max_length in [128, 257] {
            let longest = "x".repeat(max_length);
            let values = ["", "abc", longest.as_str()];
            let indices = [2, 0, 1, 2, 2, 2, 0, 2];
            let dictionary =
                DataBlock::from_decoded_array(to_array(values.iter().copied().map(Some).collect()));
            let page = dictionary_test_page(dictionary, &indices, is_nullable);
            field
                .accept_page(LoadedPageShard {
                    decoder: Box::new(page),
                    path: VecDeque::new(),
                })
                .unwrap();
            expected_values.extend(indices.iter().enumerate().map(|(i, &index)| {
                (!is_nullable || !i.is_multiple_of(3)).then(|| values[index as usize].to_string())
            }));
        }

        let mut start = 0;
        for &num_rows in batch_sizes {
            assert_eq!(field.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let planned = field.plan_decoded_bytes(16 - start).unwrap();
            assert_eq!(field.plan_decoded_bytes(16 - start).unwrap(), planned);
            let expected = CANDIDATE_BATCH_SIZES.map(|candidate| {
                let rows = u64::from(candidate).min(16 - start);
                let first_rows = rows.min(8_u64.saturating_sub(start));
                let second_rows = rows - first_rows;
                let mut bytes = first_rows * 128 + second_rows * 257;
                for page_rows in [first_rows, second_rows] {
                    if page_rows > 0 {
                        bytes += (page_rows + 1) * offset_width;
                    }
                }
                bytes + u64::from(is_nullable) * rows.div_ceil(8)
            });
            assert_eq!(planned, expected);
            let decoded = field.drain(num_rows).unwrap().decode().unwrap();
            let end = start + num_rows;
            let expected_array = to_array(
                expected_values[start as usize..end as usize]
                    .iter()
                    .map(Option::as_deref)
                    .collect(),
            );
            assert_eq!(decoded.array.as_ref(), expected_array.as_ref());
            let payload_bytes = decoded
                .array
                .to_data()
                .buffers()
                .iter()
                .map(|buffer| buffer.len() as u64)
                .sum::<u64>();
            let bound = planned[CANDIDATE_BATCH_SIZES
                .iter()
                .position(|&candidate| u64::from(candidate) >= num_rows)
                .unwrap()];
            assert!(bound >= payload_bytes);
            start = end;
        }
        assert_eq!(start, 16);
        assert_eq!(field.plan_decoded_bytes(0).unwrap(), [0; 8]);
    }

    #[test]
    fn test_miniblock_planned_dictionary_bytes_include_shared_values() {
        let dictionary = Arc::new(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::from(vec![0_u8; 64]),
            bits_per_value: 64,
            num_values: 8,
            block_info: BlockInfo::new(),
        }));
        let decoder = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
            def_meaning: Arc::from([]),
            loaded_chunks: VecDeque::new(),
            instructions: VecDeque::new(),
            offset_in_current_chunk: 0,
            num_rows: 3,
            num_buffers: 1,
            dictionary: Some(dictionary),
            dictionary_max_value_size: Default::default(),
            has_large_chunk: false,
        };

        assert_eq!(decoder.dictionary_len(), Some(8));
        assert_eq!(decoder.decoded_bytes(3).unwrap(), 64 + 3 * 8);
        assert_eq!(decoder.decoded_expanded_bytes(3).unwrap(), 3 * 8);
    }

    #[rstest]
    #[case::zero(64, 0, Some(0))]
    #[case::bitmap(1, 9, Some(2))]
    #[case::wide_value(256, 3, Some(96))]
    #[case::large_bitmap(1, u64::MAX, Some(u64::MAX / 8 + 1))]
    #[case::large_byte_count(8, u64::MAX, Some(u64::MAX))]
    #[case::large_value_width(u64::MAX, 8, Some(u64::MAX))]
    #[case::overflow(64, u64::MAX, None)]
    fn test_miniblock_planned_dictionary_fixed_width_limits(
        #[case] bits_per_value: u64,
        #[case] num_rows: u64,
        #[case] expected: Option<u64>,
    ) {
        // Metadata-only cases exercise large counts without large allocations.
        let dictionary = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::empty(),
            bits_per_value,
            num_values: 1,
            block_info: BlockInfo::new(),
        });
        let page = dictionary_test_page(dictionary, &[], false);
        let result = page.decoded_expanded_bytes(num_rows);
        if let Some(expected) = expected {
            assert_eq!(result.unwrap(), expected);
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            assert!(error.to_string().contains("overflowed u64"), "{error}");
        }
    }

    #[rstest]
    #[case::empty_value(&[0, 0], 1, Some(0))]
    #[case::unequal_values(&[0, 3, 15, 16], 3, Some(12))]
    #[case::trailing_offsets(&[0, 3, 15], 1, Some(3))]
    #[case::nonzero_start(&[1, 3], 1, None)]
    #[case::descending(&[0, 8, 3], 2, None)]
    #[case::outside_values(&[0, 17], 1, None)]
    #[case::truncated(&[0, 3], 2, None)]
    #[case::missing_offsets(&[], 1, None)]
    #[case::count_overflow(&[0], u64::MAX, None)]
    fn test_miniblock_planned_dictionary_offsets(
        #[case] offsets: &[u64],
        #[case] num_values: u64,
        #[case] max_value_size: Option<u64>,
        #[values(32, 64)] bits_per_offset: u8,
        #[values(false, true)] unaligned: bool,
        #[values(false, true)] repeated: bool,
    ) {
        let offsets = if bits_per_offset == 32 {
            LanceBuffer::reinterpret_vec(offsets.iter().map(|&v| v as u32).collect::<Vec<_>>())
        } else {
            LanceBuffer::reinterpret_vec(offsets.to_vec())
        };
        let offsets = if unaligned {
            let mut bytes = vec![0];
            bytes.extend_from_slice(&offsets);
            LanceBuffer::from(bytes).slice_with_length(1, offsets.len())
        } else {
            offsets
        };
        let dictionary = DataBlock::VariableWidth(VariableWidthBlock {
            data: LanceBuffer::from(vec![0_u8; 16]),
            offsets,
            bits_per_offset,
            num_values,
            block_info: BlockInfo::new(),
        });
        let mut page = dictionary_test_page(dictionary, &[0, 0, 0], false);
        let overhead = page.dictionary.as_ref().unwrap().data_size()
            + 2 * (3 * 8 + page.loaded_chunks[0].data.len() as u64);
        let result = if repeated {
            page.def_meaning = Arc::from([
                DefinitionInterpretation::AllValidItem,
                DefinitionInterpretation::AllValidList,
            ]);
            assert_eq!(
                page.decoded_repeated_bytes(0, None).unwrap(),
                Default::default()
            );
            page.decoded_repeated_bytes(3, None)
                .map(|estimate| estimate.bytes - overhead)
        } else {
            assert_eq!(page.decoded_expanded_bytes(0).unwrap(), 0);
            page.decoded_expanded_bytes(3)
        };
        if let Some(max_value_size) = max_value_size {
            assert_eq!(
                result.unwrap(),
                (3 * max_value_size + 4 * u64::from(bits_per_offset / 8))
                    * if repeated { 2 } else { 1 }
            );
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            assert!(error.to_string().contains("from its offsets"), "{error}");
        }
    }

    #[rstest]
    #[case::invalid_offset_width(16, vec![0; 4])]
    #[case::truncated_scalar(32, vec![0; 7])]
    fn test_miniblock_planned_dictionary_invalid_offset_layout(
        #[case] bits_per_offset: u8,
        #[case] offsets: Vec<u8>,
    ) {
        let dictionary = DataBlock::VariableWidth(VariableWidthBlock {
            data: LanceBuffer::empty(),
            offsets: LanceBuffer::from(offsets),
            bits_per_offset,
            num_values: 1,
            block_info: BlockInfo::new(),
        });
        let page = dictionary_test_page(dictionary, &[], false);
        let error = page.decoded_expanded_bytes(1).unwrap_err();
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(error.to_string().contains("from its offsets"), "{error}");
    }

    #[rstest]
    fn test_miniblock_planned_dictionary_variable_width_limits(#[values(32, 64)] bits: u8) {
        let values: ArrayRef = if bits == 32 {
            Arc::new(StringArray::from(vec![""]))
        } else {
            Arc::new(LargeStringArray::from(vec![""]))
        };
        let page = dictionary_test_page(DataBlock::from_decoded_array(values), &[], false);
        let width = u64::from(bits / 8);
        let rows = u64::MAX / width - 1;
        assert_eq!(
            page.decoded_expanded_bytes(rows).unwrap(),
            (rows + 1) * width
        );
        for rows in [rows + 1, u64::MAX] {
            let error = page.decoded_expanded_bytes(rows).unwrap_err();
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            assert!(error.to_string().contains("overflowed u64"), "{error}");
        }
        let values: ArrayRef = if bits == 32 {
            Arc::new(StringArray::from(vec!["abcdefghijklmnop"]))
        } else {
            Arc::new(LargeStringArray::from(vec!["abcdefghijklmnop"]))
        };
        let page = dictionary_test_page(DataBlock::from_decoded_array(values), &[], false);
        for rows in [u64::MAX / 16, u64::MAX / 16 + 1] {
            let error = page.decoded_expanded_bytes(rows).unwrap_err();
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            assert!(error.to_string().contains("overflowed u64"), "{error}");
        }
    }

    #[rstest]
    #[case::indices(8, u64::MAX)]
    #[case::expanded_and_indices(u64::MAX, 1)]
    #[case::page_total(u64::MAX / 2, 1)]
    fn test_miniblock_planned_list_dictionary_overflow(
        #[case] bits_per_value: u64,
        #[case] items_in_chunk: u64,
    ) {
        let dictionary = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::empty(),
            bits_per_value,
            num_values: 1,
            block_info: BlockInfo::new(),
        });
        let mut page = dictionary_test_page(dictionary, &[0; 8], false);
        page.def_meaning = Arc::from([
            DefinitionInterpretation::AllValidItem,
            DefinitionInterpretation::AllValidList,
        ]);
        // Metadata-only counts cover overflow without allocating the payload.
        for chunk in &mut page.loaded_chunks {
            let mut data = chunk.data.to_vec();
            data[..2].copy_from_slice(&8_u16.to_le_bytes());
            chunk.data = LanceBuffer::from(data);
            chunk.items_in_chunk = items_in_chunk;
        }
        let error = page
            .decoded_repeated_bytes(8, Some(bits_per_value))
            .unwrap_err();
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(error.to_string().contains("overflowed u64"), "{error}");
    }

    #[test]
    fn test_miniblock_planned_dictionary_retained_output() {
        let dictionary = DataBlock::from_decoded_array(Arc::new(StringArray::from(vec![
            "",
            "abc",
            "longest value",
        ])));
        let dictionary_bytes = dictionary.data_size();
        let page = dictionary_test_page(dictionary, &[2, 1, 0, 2], false);
        let data_type = DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8));
        let mut field = StructuralPrimitiveFieldDecoder::new(
            &Arc::new(Field::new("value", data_type.clone(), false)),
            true,
        );
        field
            .accept_page(LoadedPageShard {
                decoder: Box::new(page),
                path: VecDeque::new(),
            })
            .unwrap();
        assert_eq!(
            field.plan_decoded_bytes(4).unwrap(),
            CANDIDATE_BATCH_SIZES.map(|n| dictionary_bytes + u64::from(n).min(4) * 8)
        );
        let decoded = field.drain(4).unwrap().decode().unwrap();
        assert_eq!(decoded.array.data_type(), &data_type);
        assert_eq!(decoded.array.len(), 4);
        assert_eq!(decoded.array.to_data().child_data()[0].len(), 3);
    }

    #[rstest]
    #[tokio::test]
    async fn test_miniblock_planned_dictionary_mixed_pages(
        #[values(false, true)] is_nullable: bool,
        #[values(false, true)] has_null_page: bool,
        #[values(false, true)] drain_together: bool,
    ) {
        let data_type = DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8));
        let mut field = StructuralPrimitiveFieldDecoder::new(
            &Arc::new(Field::new(
                "value",
                data_type.clone(),
                is_nullable || has_null_page,
            )),
            true,
        );
        let mut expected_values = Vec::new();
        for (page_num, values) in [
            ["", "abc", "longest value"],
            ["", "def", "another longest value"],
        ]
        .into_iter()
        .enumerate()
        {
            let indices = [2, 1, 0, 2];
            let dictionary =
                DataBlock::from_decoded_array(Arc::new(StringArray::from(values.to_vec())));
            let page = dictionary_test_page(dictionary, &indices, is_nullable);
            field
                .accept_page(LoadedPageShard {
                    decoder: Box::new(page),
                    path: VecDeque::new(),
                })
                .unwrap();
            expected_values.extend(indices.iter().enumerate().map(|(i, &index)| {
                (!is_nullable || !i.is_multiple_of(3)).then_some(values[index as usize])
            }));
            if page_num == 0 && has_null_page {
                let io: Arc<dyn crate::EncodingsIo> =
                    Arc::new(SimulatedScheduler::new(Bytes::new()));
                let page = SimpleAllNullScheduler::default()
                    .schedule_ranges(&[0..2], &io)
                    .unwrap()
                    .pop()
                    .unwrap()
                    .decoder_fut
                    .await
                    .unwrap();
                field
                    .accept_page(LoadedPageShard {
                        decoder: page,
                        path: VecDeque::new(),
                    })
                    .unwrap();
                expected_values.extend([None, None]);
            }
        }

        let prefix = field.decoded_bytes(4).unwrap();
        if has_null_page {
            let mixed = field.decoded_bytes(5).unwrap();
            assert_eq!(field.decoded_bytes(5).unwrap(), mixed);
            assert_eq!(field.decoded_bytes(4).unwrap(), prefix);
        }
        let batches: &[u64] = if drain_together {
            if has_null_page { &[10] } else { &[8] }
        } else if has_null_page {
            &[1, 3, 2, 1, 3]
        } else {
            &[1, 4, 3]
        };
        let mut start = 0;
        for &num_rows in batches {
            assert_eq!(field.plan_decoded_bytes(0).unwrap(), [0; 8]);
            let planned = field.decoded_bytes(num_rows).unwrap();
            assert_eq!(field.decoded_bytes(num_rows).unwrap(), planned);
            let decoded = field.drain(num_rows).unwrap().decode().unwrap();
            assert_eq!(decoded.array.data_type(), &data_type);
            let actual = decoded.array.to_data().get_slice_memory_size().unwrap() as u64;
            assert!(planned >= actual, "planned {planned}, actual {actual}");
            let end = start + num_rows as usize;
            let expected = StringArray::from(expected_values[start..end].to_vec());
            let values = arrow_cast::cast(decoded.array.as_ref(), &DataType::Utf8).unwrap();
            assert_eq!(values.as_ref(), &expected as &dyn Array);
            start = end;
        }
        assert_eq!(start, expected_values.len());
        assert_eq!(field.plan_decoded_bytes(0).unwrap(), [0; 8]);
    }

    #[rstest]
    #[case::int32(false, false)]
    #[case::boolean(true, false)]
    #[case::nested_int32(false, true)]
    #[case::nested_boolean(true, true)]
    fn test_miniblock_planned_dictionary_cross_page_validity(
        #[case] is_boolean: bool,
        #[case] is_nested: bool,
    ) {
        let mut expected_values = Vec::new();
        for is_nullable in [false, true] {
            let values: ArrayRef = if is_boolean {
                Arc::new(BooleanArray::from_iter(
                    (0..128).map(|i| (!is_nullable || i % 2 != 0).then_some(i % 3 == 0)),
                ))
            } else {
                Arc::new(Int32Array::from_iter(
                    (0..128).map(|i| (!is_nullable || i % 2 != 0).then_some(i)),
                ))
            };
            let mut values: ArrayRef = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", values.data_type().clone(), true)),
                128,
                values,
                None,
            ));
            if is_nested {
                values = Arc::new(FixedSizeListArray::new(
                    Arc::new(Field::new("item", values.data_type().clone(), true)),
                    1,
                    values,
                    None,
                ));
            }
            expected_values.push(values);
        }
        let value_type = expected_values[0].data_type().clone();
        let data_type = DataType::Dictionary(Box::new(DataType::UInt32), Box::new(value_type));
        let mut field = StructuralPrimitiveFieldDecoder::new(
            &Arc::new(Field::new("value", data_type.clone(), false)),
            true,
        );
        for values in &expected_values {
            let dictionary = DataBlock::from_decoded_array(values.clone());
            let page = dictionary_test_page(dictionary, &[0], false);
            field
                .accept_page(LoadedPageShard {
                    decoder: Box::new(page),
                    path: VecDeque::new(),
                })
                .unwrap();
        }
        let planned = field.decoded_bytes(2).unwrap();
        let decoded = field.drain(2).unwrap().decode().unwrap();
        assert_eq!(decoded.array.data_type(), &data_type);
        let actual = decoded.array.to_data().get_slice_memory_size().unwrap() as u64;
        let expected = arrow_select::concat::concat(
            &expected_values
                .iter()
                .map(|array| array.as_ref())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(decoded.array.to_data().child_data()[0], expected.to_data());
        assert!(planned >= actual, "planned {planned}, actual {actual}");
    }

    enum DictionaryValueValidity {
        AllValid,
        Nullable,
        AllNull,
    }

    #[rstest]
    #[case::all_valid(DictionaryValueValidity::AllValid)]
    #[case::nullable(DictionaryValueValidity::Nullable)]
    #[case::all_null(DictionaryValueValidity::AllNull)]
    fn test_miniblock_planned_expanded_fsl_dictionary_allocations(
        #[case] validity: DictionaryValueValidity,
        #[values(DataType::Int8, DataType::Int32, DataType::Boolean)] leaf_type: DataType,
        #[values(1, 2, 128, 1024)] dimension: i32,
        #[values(false, true)] is_nested: bool,
        #[values(1, 2)] num_pages: u64,
        #[values(1, 17)] rows_per_page: u64,
        #[values(false, true)] is_value_plane: bool,
    ) {
        let is_child_nullable = !matches!(validity, DictionaryValueValidity::AllValid);
        let has_all_null_values = matches!(validity, DictionaryValueValidity::AllNull);
        let mut expected = Vec::new();
        for page_index in 0..num_pages {
            let values = Int32Array::from_iter((0..dimension).map(|i| {
                (!has_all_null_values && (!is_child_nullable || i % 2 == 0))
                    .then_some((i + page_index as i32) % 128)
            }));
            let values = arrow_cast::cast(&values, &leaf_type).unwrap();
            let mut values: ArrayRef = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", leaf_type.clone(), is_child_nullable)),
                dimension,
                values,
                None,
            ));
            if is_nested {
                values = Arc::new(FixedSizeListArray::new(
                    Arc::new(Field::new(
                        "item",
                        values.data_type().clone(),
                        is_child_nullable,
                    )),
                    1,
                    values,
                    None,
                ));
            }
            expected.push(values);
        }
        let field = Arc::new(Field::new("items", expected[0].data_type().clone(), false));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
        for values in &expected {
            let mut page = dictionary_test_page(
                DataBlock::from_decoded_array(values.clone()),
                &vec![0; rows_per_page as usize],
                false,
            );
            page.def_meaning = if is_value_plane {
                Arc::from([DefinitionInterpretation::AllValidItem])
            } else {
                Arc::from([
                    DefinitionInterpretation::AllValidItem,
                    DefinitionInterpretation::AllValidList,
                ])
            };
            decoder
                .accept_page(LoadedPageShard {
                    decoder: Box::new(page),
                    path: VecDeque::new(),
                })
                .unwrap();
        }
        assert_eq!(
            decoder.decoded_repeated_bytes(0).unwrap(),
            Default::default()
        );
        let num_rows = num_pages * rows_per_page;
        let planned = decoder.decoded_repeated_bytes(num_rows);
        if let Ok(planned) = planned {
            assert_eq!(decoder.decoded_repeated_bytes(num_rows).unwrap(), planned);
            assert_eq!(planned.max_items, num_rows);
        }
        let decoded = decoder.drain(num_rows).unwrap().decode().unwrap();
        let expected = arrow_select::concat::concat(
            &expected
                .iter()
                .flat_map(|array| std::iter::repeat_n(array.as_ref(), rows_per_page as usize))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(decoded.array.as_ref(), expected.as_ref());
        if leaf_type == DataType::Boolean && !has_all_null_values {
            // The current writer excludes packed-bit FSL dictionary values.
            // Their fallback decoder can retain oversized bitmap reservations.
            let error = planned.unwrap_err();
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            assert!(
                error
                    .to_string()
                    .contains("byte-aligned or all-null scalar values")
            );
            return;
        }
        let planned = planned.unwrap();
        let retained = decoded.array.get_buffer_memory_size() as u64;
        assert!(
            planned.bytes >= retained,
            "planned {}, retained {retained}",
            planned.bytes
        );
    }

    #[rstest]
    fn test_miniblock_planned_dictionary_materialized_values(
        #[values(false, true)] is_fsl: bool,
        #[values(false, true)] has_all_null_values: bool,
        #[values(false, true)] repeated: bool,
        #[values(DataType::Boolean, DataType::Int32)] value_type: DataType,
        #[values(2, 128)] value_count: i32,
    ) {
        let mut values: ArrayRef = Arc::new(Int32Array::from_iter(
            (0..value_count).map(|i| (!has_all_null_values && i % 2 != 0).then_some(i)),
        ));
        values = arrow_cast::cast(values.as_ref(), &value_type).unwrap();
        if is_fsl {
            values = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", value_type, true)),
                value_count,
                values,
                None,
            ));
        }
        let data_type = DataType::Dictionary(
            Box::new(DataType::UInt32),
            Box::new(values.data_type().clone()),
        );
        let mut field = StructuralPrimitiveFieldDecoder::new(
            &Arc::new(Field::new("value", data_type.clone(), false)),
            true,
        );
        let dictionary = DataBlock::from_decoded_array(values.clone());
        let mut page = dictionary_test_page(dictionary, &[if is_fsl { 0 } else { 1 }], false);
        if repeated {
            page.def_meaning = Arc::from([
                DefinitionInterpretation::AllValidItem,
                DefinitionInterpretation::AllValidList,
            ]);
        }
        field
            .accept_page(LoadedPageShard {
                decoder: Box::new(page),
                path: VecDeque::new(),
            })
            .unwrap();
        assert_eq!(field.decoded_bytes(0).unwrap(), 0);
        let planned = if repeated {
            assert_eq!(field.decoded_repeated_bytes(0).unwrap(), Default::default());
            field
                .decoded_repeated_bytes(1)
                .map(|estimate| estimate.bytes)
        } else {
            field.decoded_bytes(1)
        };
        let decoded = field.drain(1).unwrap().decode().unwrap();
        assert_eq!(decoded.array.data_type(), &data_type);
        assert_eq!(decoded.array.to_data().child_data()[0], values.to_data());
        let actual = decoded.array.to_data().get_slice_memory_size().unwrap() as u64;
        if has_all_null_values || (repeated && is_fsl) {
            assert!(
                matches!(&planned, Err(lance_core::Error::NotSupported { .. })),
                "planned {planned:?}, materialized {actual} bytes"
            );
            let error = planned.unwrap_err();
            let expected = if repeated && is_fsl {
                "Repeated byte planning is unavailable"
            } else {
                "materialized"
            };
            assert!(error.to_string().contains(expected), "{error}");
        } else {
            let planned = planned.unwrap();
            assert!(planned >= actual, "planned {planned}, actual {actual}");
            if repeated {
                let retained = decoded.array.get_buffer_memory_size() as u64;
                assert!(
                    retained <= 2 * planned + 64,
                    "retained {retained}, planned {planned}"
                );
            }
        }
    }

    #[test]
    fn test_miniblock_planned_dictionary_unsupported_layouts() {
        let mut page = dictionary_test_page(DataBlock::Empty(), &[0], false);
        let error = page.decoded_expanded_bytes(1).unwrap_err();
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains("requires fixed-width or variable-width")
        );

        page.def_meaning = Arc::from([
            DefinitionInterpretation::AllValidItem,
            DefinitionInterpretation::AllValidList,
        ]);
        let error = page.decoded_repeated_bytes(1, None).unwrap_err();
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains("requires fixed-width or variable-width")
        );

        let dictionary = DataBlock::from_decoded_array(Arc::new(StringArray::from(vec!["abc"])));
        let mut page = dictionary_test_page(dictionary, &[0], false);
        page.def_meaning = Arc::from([
            DefinitionInterpretation::AllValidItem,
            DefinitionInterpretation::AllValidList,
        ]);
        let error = page.decoded_expanded_bytes(1).unwrap_err();
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(error.to_string().contains("list reads"));
    }

    #[cfg(feature = "bitpacking")]
    #[rstest::rstest]
    #[case::small_header(false)]
    #[case::large_header(true)]
    fn direct_bitpacking_matches_generic_across_chunks(#[case] has_large_chunk: bool) {
        #[derive(Debug)]
        struct GenericBitpacking(InlineBitpacking);
        impl MiniBlockDecompressor for GenericBitpacking {
            fn decompress(
                &self,
                data: Vec<LanceBuffer>,
                num_values: u64,
            ) -> crate::Result<DataBlock> {
                MiniBlockDecompressor::decompress(&self.0, data, num_values)
            }
        }

        let make_chunk = |values: &[u32]| {
            let mut padded = vec![0_u32; 1024];
            padded[..values.len()].copy_from_slice(values);
            let mut packed = vec![12_u32; 1 + 384];
            // SAFETY: `padded` holds 1024 values and `packed[1..]` exactly the 384 words that
            // 1024 12-bit values take.
            unsafe { <u32 as BitPacking>::unchecked_pack(12, &padded, &mut packed[1..]) };
            let payload = bytemuck::cast_slice::<u32, u8>(&packed);
            let mut chunk = vec![0_u8; 2];
            if has_large_chunk {
                chunk.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            } else {
                chunk.extend_from_slice(&(payload.len() as u16).to_le_bytes());
            }
            let padding =
                lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(chunk.len());
            chunk.resize(chunk.len() + padding, 0);
            chunk.extend_from_slice(payload);
            LanceBuffer::from(chunk)
        };
        let first = make_chunk(&(0..1024).collect::<Vec<u32>>());
        let second = make_chunk(&[7]);
        let instruction = |chunk_idx, items_in_chunk, start, count| ChunkDrainInstructions {
            chunk_instructions: ChunkInstructions {
                chunk_idx,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: items_in_chunk,
                take_trailer: false,
            },
            rows_to_skip: start,
            rows_to_take: count,
            preamble_action: PreambleAction::Absent,
        };
        let loaded = |chunk_idx, data: LanceBuffer, items_in_chunk| LoadedChunk {
            data,
            items_in_chunk,
            chunk_idx,
        };
        let make_task = |decompressor: Arc<dyn MiniBlockDecompressor>| DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: decompressor,
            dictionary_data: None,
            def_meaning: Arc::from([]),
            num_buffers: 1,
            max_visible_level: 0,
            chunks: vec![loaded(0, first.clone(), 1024), loaded(1, second.clone(), 1)],
            instructions: vec![
                instruction(0, 1024, 0, 1024),
                instruction(0, 1024, 10, 10),
                instruction(0, 1024, 15, 10),
                instruction(1, 1, 0, 1),
            ],
            has_large_chunk,
        };
        CHUNK_PARSES.set(0);
        let direct = Box::new(make_task(Arc::new(InlineBitpacking::new(32))))
            .decode()
            .unwrap();
        assert_eq!(CHUNK_PARSES.get(), 2, "one header per touched chunk");
        let generic = Box::new(make_task(Arc::new(GenericBitpacking(
            InlineBitpacking::new(32),
        ))))
        .decode()
        .unwrap();
        let direct = direct.data.as_fixed_width_ref().unwrap();
        let generic = generic.data.as_fixed_width_ref().unwrap();
        assert_eq!(direct.data, generic.data);
        let expected = (0..1024)
            .chain(10..20)
            .chain(15..25)
            .chain(std::iter::once(7))
            .collect::<Vec<u32>>();
        assert_eq!(direct.data.borrow_to_typed_view::<u32>().as_ref(), expected);

        let mut malformed = make_task(Arc::new(InlineBitpacking::new(32)));
        malformed.chunks[0].data = LanceBuffer::from(vec![0, 0, 1]);
        let error = Box::new(malformed).decode().err().unwrap();
        assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
        assert!(error.to_string().contains("header needs"));

        let mut oversized = make_task(Arc::new(InlineBitpacking::new(32)));
        oversized.instructions[0].rows_to_take = u64::MAX;
        let error = Box::new(oversized).decode().err().unwrap();
        assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
        assert!(error.to_string().contains("selected value count overflow"));
    }

    #[cfg(feature = "bitpacking")]
    #[test]
    fn direct_bitpacking_supports_sparse_nullable_and_dictionary() {
        use crate::encodings::physical::value::ValueDecompressor;
        use arrow_buffer::BooleanBufferBuilder;

        #[derive(Debug)]
        struct GenericBitpacking(InlineBitpacking);
        impl MiniBlockDecompressor for GenericBitpacking {
            fn decompress(
                &self,
                data: Vec<LanceBuffer>,
                num_values: u64,
            ) -> crate::Result<DataBlock> {
                MiniBlockDecompressor::decompress(&self.0, data, num_values)
            }
        }

        let make_nullable_chunk = |values: &[u32], defs: &[u16]| {
            let mut padded = vec![0_u32; 1024];
            padded[..values.len()].copy_from_slice(values);
            let mut packed = vec![10_u32; 1 + 320];
            // SAFETY: `padded` has 1024 elements, width `10 <= 32`, and `packed[1..]` has exact length `1024 * 10 / 32 == 320`.
            unsafe { <u32 as BitPacking>::unchecked_pack(10, &padded, &mut packed[1..]) };
            let val_payload = bytemuck::cast_slice::<u32, u8>(&packed);
            let def_payload = bytemuck::cast_slice::<u16, u8>(defs);

            let mut chunk = Vec::new();
            chunk.extend_from_slice(&(defs.len() as u16).to_le_bytes());
            chunk.extend_from_slice(&(def_payload.len() as u16).to_le_bytes());
            chunk.extend_from_slice(&(val_payload.len() as u16).to_le_bytes());
            let pad0 =
                lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(chunk.len());
            chunk.resize(chunk.len() + pad0, 0);
            chunk.extend_from_slice(def_payload);
            let pad1 =
                lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(chunk.len());
            chunk.resize(chunk.len() + pad1, 0);
            chunk.extend_from_slice(val_payload);
            LanceBuffer::from(chunk)
        };

        let vals0: Vec<u32> = (0..1024).map(|i| (i * 3) % 512).collect();
        let defs0: Vec<u16> = (0..1024).map(|i| u16::from(i % 7 == 0)).collect();
        let vals1: Vec<u32> = (0..300).map(|i| (i * 5 + 1) % 512).collect();
        let defs1: Vec<u16> = (0..300).map(|i| u16::from(i % 5 == 2)).collect();

        let c0 = make_nullable_chunk(&vals0, &defs0);
        let c1 = make_nullable_chunk(&vals1, &defs1);

        let inst = |chunk_idx, items_in_chunk, start, count| ChunkDrainInstructions {
            chunk_instructions: ChunkInstructions {
                chunk_idx,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: items_in_chunk,
                take_trailer: false,
            },
            rows_to_skip: start,
            rows_to_take: count,
            preamble_action: PreambleAction::Absent,
        };
        let loaded = |chunk_idx, data: LanceBuffer, items_in_chunk| LoadedChunk {
            data,
            items_in_chunk,
            chunk_idx,
        };

        let dict_block = Arc::new(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec((0..512_u64).map(|v| v * 100).collect::<Vec<u64>>()),
            bits_per_value: 64,
            num_values: 512,
            block_info: BlockInfo::new(),
        }));
        let def_decomp: Arc<dyn crate::compression::BlockDecompressor> = Arc::new(
            ValueDecompressor::from_flat(&crate::format::metadata::Flat { bits_per_value: 16 }),
        );

        let make_task = |decompressor: Arc<dyn MiniBlockDecompressor>| DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: Some(def_decomp.clone()),
            value_decompressor: decompressor,
            dictionary_data: Some(dict_block.clone()),
            def_meaning: Arc::from([crate::repdef::DefinitionInterpretation::NullableItem]),
            num_buffers: 1,
            max_visible_level: 0,
            chunks: vec![loaded(0, c0.clone(), 1024), loaded(1, c1.clone(), 300)],
            instructions: vec![
                // Two sparse single-element takes in chunk 0 (exercises O(1) single-element path)
                inst(0, 1024, 7, 1),
                inst(0, 1024, 513, 2),
                // One sparse take in tail chunk 1
                inst(1, 300, 299, 1),
            ],
            has_large_chunk: false,
        };

        CHUNK_PARSES.set(0);
        let direct = Box::new(make_task(Arc::new(InlineBitpacking::new(32))))
            .decode()
            .unwrap();
        assert_eq!(CHUNK_PARSES.get(), 2, "one header per touched chunk");
        let generic = Box::new(make_task(Arc::new(GenericBitpacking(
            InlineBitpacking::new(32),
        ))))
        .decode()
        .unwrap();

        let DataBlock::Dictionary(direct_dict) = direct.data else {
            panic!("expected dictionary block");
        };
        let DataBlock::Dictionary(generic_dict) = generic.data else {
            panic!("expected dictionary block");
        };
        assert_eq!(direct_dict.indices.data, generic_dict.indices.data);

        let mut direct_validity = BooleanBufferBuilder::new(4);
        let mut generic_validity = BooleanBufferBuilder::new(4);
        let mut direct_repdef = direct.repdef;
        let mut generic_repdef = generic.repdef;
        direct_repdef
            .unravel_validity(&mut direct_validity)
            .unwrap();
        generic_repdef
            .unravel_validity(&mut generic_validity)
            .unwrap();
        let direct_bits = direct_validity.finish();
        let generic_bits = generic_validity.finish();
        assert_eq!(direct_bits, generic_bits);
        // Indices: c0[7] (7 % 7 == 0 -> null), c0[513] (valid), c0[514] (valid), c1[299] (valid)
        assert!(!direct_bits.value(0));
        assert!(direct_bits.value(1));
        assert!(direct_bits.value(2));
        assert!(direct_bits.value(3));
    }

    #[test]
    fn decompress_range_matches_full_slice_for_rle_binary_and_value() {
        use crate::encodings::logical::primitive::miniblock::{
            MiniBlockCompressionContext, MiniBlockCompressor,
        };
        use crate::encodings::physical::binary::{
            BinaryMiniBlockDecompressor, BinaryMiniBlockEncoder,
        };
        use crate::encodings::physical::rle::{RleDecompressor, RleEncoder, RunLengthWidth};
        use crate::encodings::physical::value::{ValueDecompressor, ValueEncoder};

        // 1. RleDecompressor
        let mut rle_vals = Vec::with_capacity(512);
        for run in 0..32_u64 {
            rle_vals.extend(std::iter::repeat_n(run * 17 + 3, 16));
        }
        let rle_block = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(rle_vals.clone()),
            bits_per_value: 64,
            num_values: 512,
            block_info: BlockInfo::new(),
        });
        let ctx = MiniBlockCompressionContext::new(0, false, false);
        let rle_enc = RleEncoder::with_run_length_width(RunLengthWidth::U8);
        let (rle_comp, _) = MiniBlockCompressor::compress(&rle_enc, ctx, rle_block).unwrap();
        let rle_dec = RleDecompressor::with_run_length_width(64, RunLengthWidth::U8);
        for range in [0..0, 0..1, 15..18, 255..256, 0..512] {
            let sub = rle_dec
                .decompress_range(rle_comp.data.clone(), 512, range.clone())
                .unwrap();
            let got = sub
                .as_fixed_width_ref()
                .unwrap()
                .data
                .borrow_to_typed_view::<u64>();
            assert_eq!(
                got.as_ref(),
                &rle_vals[range.start as usize..range.end as usize]
            );
        }

        // 2. BinaryMiniBlockDecompressor (Legacy 32-bit)
        let strings: Vec<Vec<u8>> = (0..64)
            .map(|i| format!("entry-{i:04}-payload").into_bytes())
            .collect();
        let mut offsets = Vec::with_capacity(65);
        let mut raw_bytes = Vec::new();
        offsets.push(0_u32);
        for s in &strings {
            raw_bytes.extend_from_slice(s);
            offsets.push(raw_bytes.len() as u32);
        }
        let bin_block = DataBlock::VariableWidth(crate::data::VariableWidthBlock {
            data: LanceBuffer::from(raw_bytes),
            offsets: LanceBuffer::reinterpret_vec(offsets),
            bits_per_offset: 32,
            num_values: 64,
            block_info: BlockInfo::new(),
        });
        let bin_enc = BinaryMiniBlockEncoder::default();
        let (bin_comp, _) = MiniBlockCompressor::compress(&bin_enc, ctx, bin_block).unwrap();
        let bin_dec = BinaryMiniBlockDecompressor::new(32).unwrap();
        for range in [0..0, 0..1, 17..20, 63..64, 0..64] {
            let sub = bin_dec
                .decompress_range(bin_comp.data.clone(), 64, range.clone())
                .unwrap();
            let vw = sub.as_variable_width_ref().unwrap();
            assert_eq!(vw.num_values, range.end - range.start);
            let sub_offs = vw.offsets.borrow_to_typed_view::<u32>();
            assert_eq!(sub_offs[0], 0);
            for (local_idx, orig_idx) in (range.start as usize..range.end as usize).enumerate() {
                let s = sub_offs[local_idx] as usize;
                let e = sub_offs[local_idx + 1] as usize;
                assert_eq!(&vw.data[s..e], strings[orig_idx].as_slice());
            }
        }

        // 3. ValueDecompressor (Flat 64-bit)
        let val_block = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec((0..128_u64).collect::<Vec<u64>>()),
            bits_per_value: 64,
            num_values: 128,
            block_info: BlockInfo::new(),
        });
        let val_enc = ValueEncoder::default();
        let (val_comp, _) = MiniBlockCompressor::compress(&val_enc, ctx, val_block).unwrap();
        let val_dec =
            ValueDecompressor::from_flat(&crate::format::metadata::Flat { bits_per_value: 64 });
        for range in [0..0, 5..6, 60..75, 0..128] {
            let sub = val_dec
                .decompress_range(val_comp.data.clone(), 128, range.clone())
                .unwrap();
            let got = sub
                .as_fixed_width_ref()
                .unwrap()
                .data
                .borrow_to_typed_view::<u64>();
            let expected: Vec<u64> = (range.start..range.end).collect();
            assert_eq!(got.as_ref(), expected.as_slice());
        }
    }

    #[test]
    fn test_map_range() {
        // Null in the middle
        // [[A, B, C], [D, E], NULL, [F, G, H]]
        let rep = Some(vec![1, 0, 0, 1, 0, 1, 1, 0, 0]);
        let def = Some(vec![0, 0, 0, 0, 0, 1, 0, 0, 0]);
        let max_visible_def = 0;
        let total_items = 8;
        let max_rep = 1;

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Absent,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        check(0..0, 0..0, 0..0);
        check(0..1, 0..3, 0..3);
        check(1..2, 3..5, 3..5);
        check(2..3, 5..5, 5..6);
        check(3..4, 5..8, 6..9);
        check(0..2, 0..5, 0..5);
        check(1..3, 3..5, 3..6);
        check(2..4, 5..8, 5..9);
        check(0..3, 0..5, 0..6);
        check(1..4, 3..8, 3..9);
        check(0..4, 0..8, 0..9);

        // Null at start
        // [NULL, [A, B], [C]]
        let rep = Some(vec![1, 1, 0, 1]);
        let def = Some(vec![1, 0, 0, 0]);
        let max_visible_def = 0;
        let total_items = 3;

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Absent,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        check(0..1, 0..0, 0..1);
        check(1..2, 0..2, 1..3);
        check(2..3, 2..3, 3..4);
        check(0..2, 0..2, 0..3);
        check(1..3, 0..3, 1..4);
        check(0..3, 0..3, 0..4);

        // Null at end
        // [[A], [B, C], NULL]
        let rep = Some(vec![1, 1, 0, 1]);
        let def = Some(vec![0, 0, 0, 1]);
        let max_visible_def = 0;
        let total_items = 3;

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Absent,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        check(0..1, 0..1, 0..1);
        check(1..2, 1..3, 1..3);
        check(2..3, 3..3, 3..4);
        check(0..2, 0..3, 0..3);
        check(1..3, 1..3, 1..4);
        check(0..3, 0..3, 0..4);

        // No nulls, with repetition
        // [[A, B], [C, D], [E, F]]
        let rep = Some(vec![1, 0, 1, 0, 1, 0]);
        let def: Option<&[u16]> = None;
        let max_visible_def = 0;
        let total_items = 6;

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Absent,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        check(0..1, 0..2, 0..2);
        check(1..2, 2..4, 2..4);
        check(2..3, 4..6, 4..6);
        check(0..2, 0..4, 0..4);
        check(1..3, 2..6, 2..6);
        check(0..3, 0..6, 0..6);

        // No repetition, with nulls (this case is trivial)
        // [A, B, NULL, C]
        let rep: Option<&[u16]> = None;
        let def = Some(vec![0, 0, 1, 0]);
        let max_visible_def = 1;
        let total_items = 4;

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Absent,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        check(0..1, 0..1, 0..1);
        check(1..2, 1..2, 1..2);
        check(2..3, 2..3, 2..3);
        check(0..2, 0..2, 0..2);
        check(1..3, 1..3, 1..3);
        check(0..3, 0..3, 0..3);

        // Tricky case, this chunk is a continuation and starts with a rep-index = 0
        // [[..., A] [B, C], NULL]
        //
        // What we do will depend on the preamble action
        let rep = Some(vec![0, 1, 0, 1]);
        let def = Some(vec![0, 0, 0, 1]);
        let max_visible_def = 0;
        let total_items = 3;

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Take,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        // If we are taking the preamble then the range must start at 0
        check(0..1, 0..3, 0..3);
        check(0..2, 0..3, 0..4);

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Skip,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        check(0..0, 1..1, 1..1);
        check(0..1, 1..3, 1..3);
        check(1..2, 3..3, 3..4);
        check(0..2, 1..3, 1..4);

        // Another preamble case but now it doesn't end with a new list
        // [[..., A], NULL, [D, E]]
        //
        // What we do will depend on the preamble action
        let rep = Some(vec![0, 1, 1, 0]);
        let def = Some(vec![0, 1, 0, 0]);
        let max_visible_def = 0;
        let total_items = 4;

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Take,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        // If we are taking the preamble then the range must start at 0
        check(0..1, 0..1, 0..2);
        check(0..2, 0..3, 0..4);

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Skip,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        // If we are taking the preamble then the range must start at 0
        check(0..1, 1..1, 1..2);
        check(1..2, 1..3, 2..4);
        check(0..2, 1..3, 1..4);

        // Now a preamble case without any definition levels
        // [[..., A] [B, C], [D]]
        let rep = Some(vec![0, 1, 0, 1]);
        let def: Option<Vec<u16>> = None;
        let max_visible_def = 0;
        let total_items = 4;

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Take,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        // If we are taking the preamble then the range must start at 0
        check(0..1, 0..3, 0..3);
        check(0..2, 0..4, 0..4);

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Skip,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        check(0..1, 1..3, 1..3);
        check(1..2, 3..4, 3..4);
        check(0..2, 1..4, 1..4);

        // If we have nested lists then non-top level lists may be empty/null
        // and we need to make sure we still handle them as invisible items (we
        // failed to do this previously)
        let rep = Some(vec![2, 1, 2, 0, 1, 2]);
        let def = Some(vec![0, 1, 2, 0, 0, 0]);
        let max_rep = 2;
        let max_visible_def = 0;
        let total_items = 4;

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Absent,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        check(0..3, 0..4, 0..6);
        check(0..1, 0..1, 0..2);
        check(1..2, 1..3, 2..5);
        check(2..3, 3..4, 5..6);

        // Invisible items in a preamble that we are taking (regressing a previous failure)
        let rep = Some(vec![0, 0, 1, 0, 1, 1]);
        let def = Some(vec![0, 1, 0, 0, 0, 0]);
        let max_rep = 1;
        let max_visible_def = 0;
        let total_items = 5;

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Take,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        check(0..0, 0..1, 0..2);
        check(0..1, 0..3, 0..4);
        check(0..2, 0..4, 0..5);

        // Skip preamble (with invis items) and skip a few rows (with invis items)
        // and then take a few rows but not all the rows
        let rep = Some(vec![0, 1, 0, 1, 0, 1, 0, 1]);
        let def = Some(vec![1, 0, 1, 1, 0, 0, 0, 0]);
        let max_rep = 1;
        let max_visible_def = 0;
        let total_items = 5;

        let check = |range, expected_item_range, expected_level_range| {
            let (item_range, level_range) = DecodeMiniBlockTask::map_range(
                range,
                rep.as_ref(),
                def.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Skip,
            );
            assert_eq!(item_range, expected_item_range);
            assert_eq!(level_range, expected_level_range);
        };

        check(2..3, 2..4, 5..7);
    }

    #[test]
    fn test_schedule_instructions() {
        // Convert repetition index to bytes for testing
        let rep_data: Vec<u64> = vec![5, 2, 3, 0, 4, 7, 2, 0];
        let rep_bytes: Vec<u8> = rep_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let chunk_index = MiniBlockChunkIndex::new_nested_for_test(&rep_bytes, 2);

        let check = |user_ranges, expected_instructions| {
            let instructions = ChunkInstructions::schedule_instructions(&chunk_index, user_ranges);
            assert_eq!(instructions, expected_instructions);
        };

        // The instructions we expect if we're grabbing the whole range
        let expected_take_all = vec![
            ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 6,
                take_trailer: true,
            },
            ChunkInstructions {
                chunk_idx: 1,
                preamble: PreambleAction::Take,
                rows_to_skip: 0,
                rows_to_take: 2,
                take_trailer: false,
            },
            ChunkInstructions {
                chunk_idx: 2,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 5,
                take_trailer: true,
            },
            ChunkInstructions {
                chunk_idx: 3,
                preamble: PreambleAction::Take,
                rows_to_skip: 0,
                rows_to_take: 1,
                take_trailer: false,
            },
        ];

        // Take all as 1 range
        check(&[0..14], expected_take_all.clone());

        // Take all a individual rows
        check(
            &[
                0..1,
                1..2,
                2..3,
                3..4,
                4..5,
                5..6,
                6..7,
                7..8,
                8..9,
                9..10,
                10..11,
                11..12,
                12..13,
                13..14,
            ],
            expected_take_all,
        );

        // Test some partial takes

        // 2 rows in the same chunk but not contiguous
        check(
            &[0..1, 3..4],
            vec![
                ChunkInstructions {
                    chunk_idx: 0,
                    preamble: PreambleAction::Absent,
                    rows_to_skip: 0,
                    rows_to_take: 1,
                    take_trailer: false,
                },
                ChunkInstructions {
                    chunk_idx: 0,
                    preamble: PreambleAction::Absent,
                    rows_to_skip: 3,
                    rows_to_take: 1,
                    take_trailer: false,
                },
            ],
        );

        // Taking just a trailer/preamble
        check(
            &[5..6],
            vec![
                ChunkInstructions {
                    chunk_idx: 0,
                    preamble: PreambleAction::Absent,
                    rows_to_skip: 5,
                    rows_to_take: 1,
                    take_trailer: true,
                },
                ChunkInstructions {
                    chunk_idx: 1,
                    preamble: PreambleAction::Take,
                    rows_to_skip: 0,
                    rows_to_take: 0,
                    take_trailer: false,
                },
            ],
        );

        // Skipping an entire chunk
        check(
            &[7..10],
            vec![
                ChunkInstructions {
                    chunk_idx: 1,
                    preamble: PreambleAction::Skip,
                    rows_to_skip: 1,
                    rows_to_take: 1,
                    take_trailer: false,
                },
                ChunkInstructions {
                    chunk_idx: 2,
                    preamble: PreambleAction::Absent,
                    rows_to_skip: 0,
                    rows_to_take: 2,
                    take_trailer: false,
                },
            ],
        );
    }

    #[test]
    fn test_schedule_stops_after_preamble_that_ends_the_row() {
        // Chunk 0 starts one row that bleeds into chunk 1 (ends=0, partial=1).
        // Chunk 1 is entirely a preamble and the row ends there (ends=1, partial=0).
        // Chunk 2 starts the next row (no preamble).
        //
        // If the requested range covers only that first row, the scheduler must stop
        // after chunk 1.  It used to keep `need_preamble` set for an all-preamble
        // chunk that has no trailer, then emitted a zero-row `Absent` instruction for
        // chunk 2.  `map_range` rejects an empty row range unless it is taking a
        // preamble, so that instruction panicked during decoding.
        let rep_data: Vec<u64> = vec![
            0, 1, // chunk 0: no rows end, trailer -> the row bleeds into chunk 1
            1, 0, // chunk 1: one row ends, no trailer -> all preamble, row ends here
            1, 0, // chunk 2: the next row starts
        ];
        let rep_bytes: Vec<u8> = rep_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let chunk_index = MiniBlockChunkIndex::new_nested_for_test(&rep_bytes, 2);

        let instructions = ChunkInstructions::schedule_instructions(&chunk_index, &[0..1]);

        assert_eq!(
            instructions,
            vec![
                ChunkInstructions {
                    chunk_idx: 0,
                    preamble: PreambleAction::Absent,
                    rows_to_skip: 0,
                    rows_to_take: 1,
                    take_trailer: true,
                },
                ChunkInstructions {
                    chunk_idx: 1,
                    preamble: PreambleAction::Take,
                    rows_to_skip: 0,
                    rows_to_take: 0,
                    take_trailer: false,
                },
            ]
        );
    }

    #[test]
    fn test_drain_instructions() {
        fn drain_from_instructions(
            instructions: &mut VecDeque<ChunkInstructions>,
            mut rows_desired: u64,
            need_preamble: &mut bool,
            skip_in_chunk: &mut u64,
        ) -> Vec<ChunkDrainInstructions> {
            // Note: instructions.len() is an upper bound, we typically take much fewer
            let mut drain_instructions = Vec::with_capacity(instructions.len());
            while rows_desired > 0 || *need_preamble {
                let (next_instructions, consumed_chunk) = instructions
                    .front()
                    .unwrap()
                    .drain_from_instruction(&mut rows_desired, need_preamble, skip_in_chunk);
                if consumed_chunk {
                    instructions.pop_front();
                }
                drain_instructions.push(next_instructions);
            }
            drain_instructions
        }

        // Convert repetition index to bytes for testing
        let rep_data: Vec<u64> = vec![5, 2, 3, 0, 4, 7, 2, 0];
        let rep_bytes: Vec<u8> = rep_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let chunk_index = MiniBlockChunkIndex::new_nested_for_test(&rep_bytes, 2);
        let user_ranges = vec![1..7, 10..14];

        // First, schedule the ranges
        let scheduled = ChunkInstructions::schedule_instructions(&chunk_index, &user_ranges);

        let mut to_drain = VecDeque::from(scheduled.clone());

        // Now we drain in batches of 4

        let mut need_preamble = false;
        let mut skip_in_chunk = 0;

        let next_batch =
            drain_from_instructions(&mut to_drain, 4, &mut need_preamble, &mut skip_in_chunk);

        assert!(!need_preamble);
        assert_eq!(skip_in_chunk, 4);
        assert_eq!(
            next_batch,
            vec![ChunkDrainInstructions {
                chunk_instructions: scheduled[0].clone(),
                rows_to_take: 4,
                rows_to_skip: 0,
                preamble_action: PreambleAction::Absent,
            }]
        );

        let next_batch =
            drain_from_instructions(&mut to_drain, 4, &mut need_preamble, &mut skip_in_chunk);

        assert!(!need_preamble);
        assert_eq!(skip_in_chunk, 2);

        assert_eq!(
            next_batch,
            vec![
                ChunkDrainInstructions {
                    chunk_instructions: scheduled[0].clone(),
                    rows_to_take: 1,
                    rows_to_skip: 4,
                    preamble_action: PreambleAction::Absent,
                },
                ChunkDrainInstructions {
                    chunk_instructions: scheduled[1].clone(),
                    rows_to_take: 1,
                    rows_to_skip: 0,
                    preamble_action: PreambleAction::Take,
                },
                ChunkDrainInstructions {
                    chunk_instructions: scheduled[2].clone(),
                    rows_to_take: 2,
                    rows_to_skip: 0,
                    preamble_action: PreambleAction::Absent,
                }
            ]
        );

        let next_batch =
            drain_from_instructions(&mut to_drain, 2, &mut need_preamble, &mut skip_in_chunk);

        assert!(!need_preamble);
        assert_eq!(skip_in_chunk, 0);

        assert_eq!(
            next_batch,
            vec![
                ChunkDrainInstructions {
                    chunk_instructions: scheduled[2].clone(),
                    rows_to_take: 1,
                    rows_to_skip: 2,
                    preamble_action: PreambleAction::Absent,
                },
                ChunkDrainInstructions {
                    chunk_instructions: scheduled[3].clone(),
                    rows_to_take: 1,
                    rows_to_skip: 0,
                    preamble_action: PreambleAction::Take,
                },
            ]
        );

        // Regression case.  Need a chunk with preamble, rows, and trailer (the middle chunk here)
        let rep_data: Vec<u64> = vec![5, 2, 3, 3, 20, 0];
        let rep_bytes: Vec<u8> = rep_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let chunk_index = MiniBlockChunkIndex::new_nested_for_test(&rep_bytes, 2);
        let user_ranges = vec![0..28];

        // First, schedule the ranges
        let scheduled = ChunkInstructions::schedule_instructions(&chunk_index, &user_ranges);

        let mut to_drain = VecDeque::from(scheduled.clone());

        // Drain first chunk and some of second chunk

        let mut need_preamble = false;
        let mut skip_in_chunk = 0;

        let next_batch =
            drain_from_instructions(&mut to_drain, 7, &mut need_preamble, &mut skip_in_chunk);

        assert_eq!(
            next_batch,
            vec![
                ChunkDrainInstructions {
                    chunk_instructions: scheduled[0].clone(),
                    rows_to_take: 6,
                    rows_to_skip: 0,
                    preamble_action: PreambleAction::Absent,
                },
                ChunkDrainInstructions {
                    chunk_instructions: scheduled[1].clone(),
                    rows_to_take: 1,
                    rows_to_skip: 0,
                    preamble_action: PreambleAction::Take,
                },
            ]
        );

        assert!(!need_preamble);
        assert_eq!(skip_in_chunk, 1);

        // Now, the tricky part.  We drain the second chunk, including the trailer, and need to make sure
        // we get a drain task to take the preamble of the third chunk (and nothing else)
        let next_batch =
            drain_from_instructions(&mut to_drain, 2, &mut need_preamble, &mut skip_in_chunk);

        assert_eq!(
            next_batch,
            vec![
                ChunkDrainInstructions {
                    chunk_instructions: scheduled[1].clone(),
                    rows_to_take: 2,
                    rows_to_skip: 1,
                    preamble_action: PreambleAction::Skip,
                },
                ChunkDrainInstructions {
                    chunk_instructions: scheduled[2].clone(),
                    rows_to_take: 0,
                    rows_to_skip: 0,
                    preamble_action: PreambleAction::Take,
                },
            ]
        );

        assert!(!need_preamble);
        assert_eq!(skip_in_chunk, 0);
    }

    /// Builds a `Words` metadata buffer (u16 words) from `(log_num_values, num_bytes)`
    /// pairs, returning the words and the total data-buffer size.
    fn words_from(entries: &[(u32, u32)]) -> (Words, u64) {
        let mut raw = Vec::with_capacity(entries.len() * 2);
        let mut total = 0u64;
        for &(log, num_bytes) in entries {
            assert!(num_bytes > 0 && num_bytes % MINIBLOCK_ALIGNMENT as u32 == 0);
            let divided = num_bytes / MINIBLOCK_ALIGNMENT as u32 - 1;
            let word = (divided << 4) | log;
            assert!(word <= u16::MAX as u32, "test word {word} exceeds u16");
            raw.extend_from_slice(&(word as u16).to_le_bytes());
            total += num_bytes as u64;
        }
        (Words::from_bytes(Bytes::from(raw), false).unwrap(), total)
    }

    fn flat_repetition_index(values: &[u64], page_rows: u64) -> (RepetitionIndex, Option<Bytes>) {
        let bytes = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let index = RepetitionIndex::flat((0, bytes.len() as u64), 1, Some(page_rows)).unwrap();
        (index, Some(Bytes::from(bytes)))
    }

    #[rstest]
    // Two full chunks of 8 values (log 3) plus a partial last chunk; byte sizes vary
    // independently of value counts.
    #[case::uniform_partial_last(&[(3, 16), (3, 24), (0, 8)], 19, "uniform_flat", 8, 3)]
    // Single chunk covers the whole page.
    #[case::single_chunk(&[(0, 24)], 5, "uniform_flat", 5, 5)]
    // Last chunk is also full (exact multiple).
    #[case::exact_multiple(&[(3, 16), (3, 16)], 16, "uniform_flat", 8, 8)]
    // Non-last chunks differ in size, so this is a non-uniform flat page.
    #[case::non_uniform(&[(4, 16), (2, 16), (0, 8)], 21, "flat", 16, 1)]
    fn test_flat_detection(
        #[case] entries: &[(u32, u32)],
        #[case] items_in_page: u64,
        #[case] expected_kind: &str,
        #[case] expected_first_items: u64,
        #[case] expected_last_items: u64,
    ) {
        let base = 100u64;
        let (words, data_buf_size) = words_from(entries);
        let index = build_chunk_index(&words, items_in_page, base, data_buf_size, None).unwrap();

        assert_eq!(index.row_mapping_debug(), expected_kind);
        assert_eq!(index.num_chunks(), entries.len());
        assert_eq!(index.items_in_chunk(0), expected_first_items);
        assert_eq!(index.items_in_chunk(entries.len() - 1), expected_last_items);

        // Byte ranges are absolute, contiguous, and exactly cover the data buffer.
        let mut expected_start = base;
        for (i, &(_, num_bytes)) in entries.iter().enumerate() {
            let range = index.byte_range(i);
            assert_eq!(range.start, expected_start);
            assert_eq!(range.end - range.start, num_bytes as u64);
            expected_start = range.end;
        }
        assert_eq!(expected_start, base + data_buf_size);

        // For flat pages rows == items, so the per-chunk items sum to the page total.
        let total_items: u64 = (0..index.num_chunks())
            .map(|i| index.items_in_chunk(i))
            .sum();
        assert_eq!(total_items, items_in_page);
    }

    #[rstest]
    #[case::metadata_longer_than_data(8)]
    #[case::metadata_shorter_than_data(24)]
    fn test_rejects_mismatched_miniblock_data_size(#[case] data_buf_size: u64) {
        let (words, _) = words_from(&[(1, 8), (0, 8)]);

        let error = build_chunk_index(&words, 3, 0, data_buf_size, None).unwrap_err();

        assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
        let message = error.to_string();
        assert!(message.contains("chunk_data_size=16"), "{message}");
        assert!(
            message.contains(&format!("data_buf_size={data_buf_size}")),
            "{message}"
        );
        assert!(message.contains("num_chunks=2"), "{message}");
    }

    #[test]
    fn test_nested_detection_and_axes() {
        // Repetition index (stride 2): three chunks holding 5, 4, 3 rows, no trailers.
        let (index_encoding, rep) = flat_repetition_index(&[5, 0, 4, 0, 3, 0], 12);

        // Uniform leaf chunking: value counts 4, 4, 2.
        let (words, data_buf_size) = words_from(&[(2, 8), (2, 8), (0, 8)]);
        let index = build_chunk_index(
            &words,
            10,
            0,
            data_buf_size,
            Some((&index_encoding, rep.clone())),
        )
        .unwrap();
        assert_eq!(index.row_mapping_debug(), "nested");
        assert_eq!(index.num_chunks(), 3);
        // Rows come from the repetition index, not the value counts.
        assert_eq!(index.first_row(0), 0);
        assert_eq!(index.rows_in_chunk(0), 5);
        assert_eq!(index.first_row(1), 5);
        assert_eq!(index.rows_in_chunk(1), 4);
        assert_eq!(index.first_row(2), 9);
        assert_eq!(index.rows_in_chunk(2), 3);
        // Items come from the value words.
        assert_eq!(index.items_in_chunk(0), 4);
        assert_eq!(index.items_in_chunk(1), 4);
        assert_eq!(index.items_in_chunk(2), 2);

        // Non-uniform leaf chunking: value counts 8, 2, 5.
        let (words_nu, dbs_nu) = words_from(&[(3, 8), (1, 8), (0, 8)]);
        let index_nu =
            build_chunk_index(&words_nu, 15, 0, dbs_nu, Some((&index_encoding, rep))).unwrap();
        assert_eq!(index_nu.row_mapping_debug(), "nested");
        assert_eq!(index_nu.items_in_chunk(0), 8);
        assert_eq!(index_nu.items_in_chunk(1), 2);
        assert_eq!(index_nu.items_in_chunk(2), 5);
        // The row axis is unchanged by the leaf chunking.
        assert_eq!(index_nu.rows_in_chunk(0), 5);
    }

    #[test]
    fn test_uniform_flat_matches_prefix_sum_flat() {
        // Distribution: 4 chunks of 4 values, last chunk 3 (15 items total).
        let (words, data_buf_size) = words_from(&[(2, 8), (2, 8), (2, 8), (0, 8)]);
        let uniform = build_chunk_index(&words, 15, 0, data_buf_size, None).unwrap();
        assert_eq!(uniform.row_mapping_debug(), "uniform_flat");

        // The same distribution expressed as a non-uniform Flat prefix-sum index.
        let byte_starts = PrefixSums::from_deltas([8u64, 8, 8, 8].into_iter(), 4, 32);
        let value_starts = PrefixSums::from_deltas([4u64, 4, 4, 3].into_iter(), 4, 15);
        let flat = MiniBlockChunkIndex::new(0, byte_starts, RowMapping::Flat { value_starts });
        assert_eq!(flat.row_mapping_debug(), "flat");

        // Lookup parity: identical byte ranges and item counts.
        for i in 0..4 {
            assert_eq!(uniform.byte_range(i), flat.byte_range(i));
            assert_eq!(uniform.items_in_chunk(i), flat.items_in_chunk(i));
        }

        // Scheduler parity across scan / single-row / partial / scattered multi-range.
        let range_sets: Vec<Vec<std::ops::Range<u64>>> = vec![
            vec![0..15],
            vec![0..1],
            vec![7..8],
            vec![14..15],
            vec![3..10],
            vec![0..2, 5..6, 12..15],
        ];
        for ranges in &range_sets {
            let from_uniform = ChunkInstructions::schedule_instructions(&uniform, ranges);
            let from_flat = ChunkInstructions::schedule_instructions(&flat, ranges);
            assert_eq!(from_uniform, from_flat, "mismatch for ranges {ranges:?}");
        }

        // A full scan yields one Absent, no-trailer instruction per chunk.
        let full = ChunkInstructions::schedule_instructions(&uniform, &[0..15]);
        assert_eq!(full.len(), 4);
        for (i, inst) in full.iter().enumerate() {
            assert_eq!(inst.chunk_idx, i);
            assert_eq!(inst.preamble, PreambleAction::Absent);
            assert_eq!(inst.rows_to_skip, 0);
            assert!(!inst.take_trailer);
        }
        assert_eq!(full.iter().map(|i| i.rows_to_take).sum::<u64>(), 15);
    }

    #[test]
    fn test_deep_size_per_variant_below_legacy() {
        // The previous representation cached 48 bytes per chunk (24 for ChunkMeta plus
        // 24 for a rep-index block), plus two inline Vec headers.
        const LEGACY_PER_CHUNK: usize = 48;
        const LEGACY_FIXED_SIZE: usize = 2 * std::mem::size_of::<Vec<[u64; 3]>>();
        let num_chunks = 3;
        let legacy_size = LEGACY_FIXED_SIZE + LEGACY_PER_CHUNK * num_chunks;
        let size = |index: &MiniBlockChunkIndex| index.deep_size_of();

        let (uniform_words, uniform_dbs) = words_from(&[(2, 8), (2, 8), (0, 8)]);
        let uniform = build_chunk_index(&uniform_words, 10, 0, uniform_dbs, None).unwrap();
        assert_eq!(uniform.row_mapping_debug(), "uniform_flat");
        assert!(size(&uniform) < legacy_size);

        let (flat_words, flat_dbs) = words_from(&[(3, 8), (1, 8), (0, 8)]);
        let flat = build_chunk_index(&flat_words, 11, 0, flat_dbs, None).unwrap();
        assert_eq!(flat.row_mapping_debug(), "flat");
        assert!(size(&flat) < legacy_size);
        // Flat carries a value-starts array that UniformFlat derives arithmetically.
        assert!(size(&flat) > size(&uniform));

        let (index_encoding, rep) = flat_repetition_index(&[4, 0, 3, 0, 3, 0], 10);
        let (nested_words, nested_dbs) = words_from(&[(2, 8), (2, 8), (0, 8)]);
        let nested = build_chunk_index(
            &nested_words,
            10,
            0,
            nested_dbs,
            Some((&index_encoding, rep)),
        )
        .unwrap();
        assert_eq!(nested.row_mapping_debug(), "nested");
        let nested_size = size(&nested);
        assert!(
            nested_size < legacy_size,
            "nested index uses {nested_size} bytes, legacy uses {legacy_size}"
        );
    }

    #[test]
    fn miniblock_cache_charges_small_fsst_dictionary_decoder_once() {
        // Even a verbatim dictionary retains the parsed FSST table.
        let values = StringArray::from(vec!["a", "bb"]);
        let (payload, encoding) = FsstBlockEncoder
            .compress(DataBlock::from_array(values))
            .unwrap();
        let layout = metadata::MiniBlockLayout {
            value_compression: Some(EncodingUtils::flat(32)),
            dictionary: Some(encoding),
            num_dictionary_items: 2,
            layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
            num_buffers: 1,
            num_items: 3,
            has_large_chunk: true,
            ..Default::default()
        };
        let base = DefaultDecompressionStrategy::default();
        let mut scheduler = super::MiniBlockScheduler::try_new(
            &[(0, 0), (0, 0), (0, payload.unwrap().len() as u64)],
            0,
            Some(3),
            &layout,
            &PlanarDecompressionStrategy::new(&base),
        )
        .unwrap();
        let with_dictionary = scheduler.estimated_size_bytes();
        scheduler.dictionary = None;
        let charged = with_dictionary - scheduler.estimated_size_bytes();
        assert!(charged >= std::mem::size_of::<fsst::fsst::FsstDecompressor>());
        assert_eq!(charged, std::mem::size_of::<FsstBlockDecompressor>());
    }

    #[test]
    fn test_miniblock_dictionary_out_of_line_bitpacking_decode() {
        let rows = 10_000;
        let unique_values = 2_000;

        let dictionary_encoding = EncodingUtils::out_of_line_bitpacking(64, 11);
        let layout = metadata::MiniBlockLayout {
            rep_compression: None,
            def_compression: None,
            value_compression: Some(EncodingUtils::flat(64)),
            dictionary: Some(dictionary_encoding),
            num_dictionary_items: unique_values,
            layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
            num_buffers: 1,
            repetition_index_depth: 0,
            repetition_index: None,
            num_items: rows,
            has_large_chunk: false,
        };

        let buffer_offsets_and_sizes = vec![(0, 0), (0, 0), (0, 0)];
        let scheduler = super::MiniBlockScheduler::try_new(
            &buffer_offsets_and_sizes,
            /*priority=*/ 0,
            /*planar_page_rows=*/ Some(rows),
            &layout,
            &DefaultDecompressionStrategy::default(),
        )
        .unwrap();

        let dictionary = scheduler.dictionary.unwrap();
        assert_eq!(dictionary.num_dictionary_items, unique_values);
        assert_eq!(
            dictionary.dictionary_data_alignment,
            crate::encoder::MIN_PAGE_BUFFER_ALIGNMENT
        );
    }

    #[test]
    fn test_miniblock_dictionary_rle_decode() {
        let rows = 10_000;

        // `create_block_compressor` picks RLE for dictionary values when the
        // merged values buffer is dominated by runs (e.g. several batches each
        // contributing the same single dictionary value into one page).  The
        // reader must accept the same encoding the writer emits.
        let dictionary_encoding =
            EncodingUtils::rle(EncodingUtils::flat(64), EncodingUtils::flat(8));
        let layout = metadata::MiniBlockLayout {
            rep_compression: None,
            def_compression: None,
            value_compression: Some(EncodingUtils::flat(64)),
            dictionary: Some(dictionary_encoding),
            num_dictionary_items: 1,
            layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
            num_buffers: 1,
            repetition_index_depth: 0,
            repetition_index: None,
            num_items: rows,
            has_large_chunk: false,
        };

        let buffer_offsets_and_sizes = vec![(0, 0), (0, 0), (0, 0)];
        let scheduler = super::MiniBlockScheduler::try_new(
            &buffer_offsets_and_sizes,
            /*priority=*/ 0,
            /*planar_page_rows=*/ Some(rows),
            &layout,
            &DefaultDecompressionStrategy::default(),
        )
        .unwrap();

        let dictionary = scheduler.dictionary.unwrap();
        assert_eq!(dictionary.num_dictionary_items, 1);
        assert_eq!(dictionary.dictionary_data_alignment, 1);
    }

    #[rstest]
    #[case::utf8(Arc::new(StringArray::from(vec!["a", "bb", "ccc"])) as ArrayRef, 4, false)]
    #[case::large_utf8(Arc::new(LargeStringArray::from(vec!["a", "bb", "ccc"])) as ArrayRef, 8, true)]
    fn test_miniblock_variable_dictionary_offsets_aligned(
        #[case] values: ArrayRef,
        #[case] offset_alignment: usize,
        #[case] copied: bool,
    ) {
        let (payload, dictionary_encoding) = VariableEncoder::default()
            .compress(DataBlock::from_array(values))
            .unwrap();
        let payload = payload.unwrap();
        let layout = metadata::MiniBlockLayout {
            rep_compression: None,
            def_compression: None,
            value_compression: Some(EncodingUtils::flat(64)),
            dictionary: Some(dictionary_encoding),
            num_dictionary_items: 3,
            layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
            num_buffers: 1,
            repetition_index_depth: 0,
            repetition_index: None,
            num_items: 3,
            has_large_chunk: false,
        };
        let scheduler = super::MiniBlockScheduler::try_new(
            &[(0, 0), (0, 0), (0, 0)],
            /*priority=*/ 0,
            /*planar_page_rows=*/ Some(3),
            &layout,
            &DefaultDecompressionStrategy::default(),
        )
        .unwrap();
        let dictionary = scheduler.dictionary.unwrap();

        // A read can return the dictionary 4 bytes past an 8-byte boundary
        let mut padded = vec![0_u8; payload.len() + 8];
        let start = (12 - padded.as_ptr() as usize % 8) % 8;
        padded[start..start + payload.len()].copy_from_slice(&payload);
        let bytes = Bytes::from(padded).slice(start..start + payload.len());
        assert_eq!(bytes.as_ptr() as usize % 8, 4);
        let header_len = 2 * offset_alignment;
        let offsets_in_place = bytes.as_ptr().wrapping_add(header_len);

        let decoded = dictionary
            .dictionary_decompressor
            .decompress(
                Some(LanceBuffer::from_bytes(
                    bytes,
                    dictionary.dictionary_data_alignment,
                )),
                3,
            )
            .unwrap();

        let offsets = &decoded.as_variable_width_ref().unwrap().offsets;
        assert_eq!(offsets.as_ptr().align_offset(offset_alignment), 0);
        assert_eq!(offsets.as_ptr() != offsets_in_place, copied);
    }

    #[test]
    fn miniblock_levels_use_one_count_for_mixed_codecs() {
        let actual_num_levels = usize::from(u16::MAX) + 8;
        let levels = vec![1_u16; actual_num_levels];
        let rep_frame = encoded_u16_frame(&levels, RunLengthWidth::U8);
        let rep_decompressor = RleDecompressor::new(16);
        let def_frame = LanceBuffer::reinterpret_slice(Arc::from(levels.clone()));
        let def_decompressor = ValueDecompressor::from_flat(&metadata::Flat { bits_per_value: 16 });

        let num_levels = DecodeMiniBlockTask::resolve_num_levels(
            Some(&rep_decompressor),
            Some(&rep_frame),
            Some(&def_decompressor),
            Some(&def_frame),
            7,
        )
        .unwrap();
        assert_eq!(num_levels, actual_num_levels as u64);

        let rep =
            DecodeMiniBlockTask::decode_levels(&rep_decompressor, rep_frame, num_levels).unwrap();
        let def =
            DecodeMiniBlockTask::decode_levels(&def_decompressor, def_frame, num_levels).unwrap();
        assert_eq!(rep.as_ref(), levels);
        assert_eq!(def, rep);
    }

    #[test]
    fn miniblock_levels_reject_non_wrapped_count_mismatch() {
        let frame = encoded_u16_frame(&[1_u16; 8], RunLengthWidth::U8);
        let decompressor = RleDecompressor::new(16);

        let error = DecodeMiniBlockTask::resolve_num_levels(
            Some(&decompressor),
            Some(&frame),
            None,
            None,
            7,
        )
        .unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("not congruent modulo 65536"));
    }

    #[test]
    fn miniblock_levels_reject_cross_stream_count_disagreement() {
        let rep_levels = vec![1_u16; usize::from(u16::MAX) + 8];
        let def_levels = vec![1_u16; rep_levels.len() + usize::from(u16::MAX) + 1];
        let rep_frame = encoded_u16_frame(&rep_levels, RunLengthWidth::U8);
        let def_frame = encoded_u16_frame(&def_levels, RunLengthWidth::U8);
        let decompressor = RleDecompressor::new(16);

        let error = DecodeMiniBlockTask::resolve_num_levels(
            Some(&decompressor),
            Some(&rep_frame),
            Some(&decompressor),
            Some(&def_frame),
            7,
        )
        .unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("structural streams disagree on the level count")
        );
    }

    /// Mini-block chunks whose u16 level header wrapped while out-of-line bitpacked
    /// rep/def buffers retained every level.
    mod wrapped_bitpacked_levels {
        use std::sync::Arc;

        use arrow_array::{Array, LargeListArray, UInt16Array};
        use arrow_schema::{DataType, Field as ArrowField};
        use lance_core::Error;
        use rstest::rstest;

        use super::super::DecodeMiniBlockTask;
        use crate::buffer::LanceBuffer;
        use crate::compression::BlockCompressor;
        use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
        use crate::encodings::physical::bitpacking::OutOfLineBitpacking;
        use crate::encodings::physical::value::ValueDecompressor;
        use crate::format::metadata;
        use crate::repdef::{CompositeRepDefUnraveler, DefinitionInterpretation, RepDefUnraveler};

        /// Construct a legacy chunk whose marker count was cast to u16 after packing.
        fn wrapped_bitpacked_chunk(num_levels: usize) -> (DecodeMiniBlockTask, LanceBuffer) {
            let num_values = 2048;
            let null_lists = num_levels - num_values;
            let mut rep = vec![1_u16; null_lists + 1];
            rep.resize(num_levels, 0);
            let mut def = vec![1_u16; null_lists];
            def.resize(num_levels, 0);
            let codec = Arc::new(OutOfLineBitpacking::new(1, 16));
            let pack = |levels: Vec<u16>| {
                codec
                    .compress(DataBlock::FixedWidth(FixedWidthDataBlock {
                        num_values: levels.len() as u64,
                        data: LanceBuffer::reinterpret_vec(levels),
                        bits_per_value: 16,
                        block_info: BlockInfo::new(),
                    }))
                    .unwrap()
                    .0
                    .unwrap()
            };
            let rep = pack(rep);
            let def = pack(def);
            let mut bytes = Vec::new();
            for size in [
                num_levels as u16,
                rep.len() as u16,
                def.len() as u16,
                (num_values * 2) as u16,
            ] {
                bytes.extend_from_slice(&size.to_le_bytes());
            }
            for buffer in [
                rep,
                def,
                LanceBuffer::reinterpret_vec((0..num_values as u16).collect()),
            ] {
                bytes.extend_from_slice(buffer.as_ref());
                bytes.resize(bytes.len().div_ceil(8) * 8, 0);
            }
            let task = DecodeMiniBlockTask {
                structural_projection: None,
                rep_decompressor: Some(codec.clone()),
                def_decompressor: Some(codec),
                value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                    bits_per_value: 16,
                })),
                dictionary_data: None,
                def_meaning: Arc::from([
                    DefinitionInterpretation::AllValidItem,
                    DefinitionInterpretation::NullableList,
                ]),
                num_buffers: 1,
                max_visible_level: 0,
                chunks: Vec::new(),
                instructions: Vec::new(),
                has_large_chunk: false,
            };
            (task, LanceBuffer::from(bytes))
        }

        #[rstest]
        #[case::ordinary(6520)]
        #[case::wrapped(72056)]
        #[case::zero_header(65536)]
        #[case::multiple_wraps(131089)]
        fn test_wrapped_bitpacked_miniblock_lists(#[case] num_levels: usize) {
            let (task, bytes) = wrapped_bitpacked_chunk(num_levels);
            let decoded = task.decode_miniblock_chunk(&bytes, 2048).unwrap();
            let null_lists = num_levels - 2048;
            let rep = decoded.rep.unwrap();
            let def = decoded.def.unwrap();
            assert_eq!(rep.len(), num_levels);
            assert_eq!(def.len(), num_levels);
            assert!(rep[..null_lists + 1].iter().all(|&level| level == 1));
            assert!(rep[null_lists + 1..].iter().all(|&level| level == 0));
            assert!(def[..null_lists].iter().all(|&level| level == 1));
            assert!(def[null_lists..].iter().all(|&level| level == 0));
            let values = decoded
                .values
                .as_fixed_width()
                .unwrap()
                .data
                .borrow_to_typed_slice::<u16>();
            assert_eq!(
                values.as_ref(),
                (0..2048_u16).collect::<Vec<_>>().as_slice()
            );
            let mut repdef = CompositeRepDefUnraveler::new(vec![RepDefUnraveler::new(
                Some(rep.to_vec()),
                Some(def.to_vec()),
                task.def_meaning,
                2048,
            )]);
            assert!(repdef.unravel_validity(2048).unwrap().is_none());
            let (offsets, validity) = repdef.unravel_offsets::<i64>().unwrap();
            let lists = LargeListArray::try_new(
                Arc::new(ArrowField::new("item", DataType::UInt16, false)),
                offsets,
                Arc::new(UInt16Array::from(values.to_vec())),
                validity,
            )
            .unwrap();
            assert_eq!(lists.len(), null_lists + 1);
            assert_eq!(lists.null_count(), null_lists);
            assert!(
                lists.value_offsets()[..null_lists + 1]
                    .iter()
                    .all(|&offset| offset == 0)
            );
            assert_eq!(lists.value_offsets()[null_lists + 1], 2048);
            assert!(!lists.is_null(null_lists));
        }

        #[test]
        fn test_wrapped_bitpacked_stream_disagreement() {
            let (task, bytes) = wrapped_bitpacked_chunk(72056);
            let rep = bytes.slice_with_length(8, 9088);
            let def = rep.slice_with_length(0, 896);
            let error = DecodeMiniBlockTask::resolve_num_levels(
                task.rep_decompressor.as_deref(),
                Some(&rep),
                task.def_decompressor.as_deref(),
                Some(&def),
                6520,
            )
            .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("structural streams disagree"));
        }

        #[rstest]
        #[case::header(3)]
        #[case::rep_payload(100)]
        #[case::values(20000)]
        fn test_wrapped_bitpacked_truncated_chunk(#[case] length: usize) {
            let (task, bytes) = wrapped_bitpacked_chunk(72056);
            let error = task
                .decode_miniblock_chunk(&bytes.slice_with_length(0, length), 2048)
                .unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }));
            assert!(error.to_string().contains("mini-block"));
        }
    }

    #[test]
    fn test_ensure_scheduled_rows_rejects_mismatch() {
        let instructions = vec![ChunkInstructions {
            chunk_idx: 0,
            preamble: PreambleAction::Absent,
            rows_to_skip: 0,
            rows_to_take: 1,
            take_trailer: false,
        }];

        super::ensure_scheduled_rows(1, &instructions).expect("matching row counts must pass");

        let error = super::ensure_scheduled_rows(2, &instructions)
            .expect_err("a chunk index that maps too few rows must fail");
        assert!(
            matches!(error, lance_core::Error::CorruptFile { .. }),
            "expected CorruptFile, got: {error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("maps 2 requested rows to 1 rows"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_build_chunk_index_rejects_mismatched_rep_index() {
        // Two chunks in the metadata, but a repetition index that only covers one.
        let words = Words::from_bytes(bytes::Bytes::from(vec![1u8, 0, 0, 0]), false).unwrap();
        let (index_encoding, rep) = flat_repetition_index(&[1, 0], 1);
        let error = build_chunk_index(&words, 2, 0, 16, Some((&index_encoding, rep)))
            .expect_err("a repetition index that misses a chunk must fail");
        assert!(
            matches!(error, lance_core::Error::CorruptFile { .. }),
            "expected CorruptFile, got: {error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("repetition index covers 1 chunks but the page has 2 chunks"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_chunk_repdef_cursor_edge_cases() {
        let assert_sequence =
            |rep: Option<&[u16]>,
             def: Option<&[u16]>,
             max_rep: u16,
             max_visible_def: u16,
             total_items: u64,
             queries: &[(std::ops::Range<u64>, PreambleAction)]| {
                let mut cursor = ChunkRepDefCursor::new(max_rep, max_visible_def, total_items);
                for (idx, (range, action)) in queries.iter().enumerate() {
                    let actual = cursor.map_range(range.clone(), rep, def, *action);
                    let expected = DecodeMiniBlockTask::map_range(
                        range.clone(),
                        rep.as_ref(),
                        def.as_ref(),
                        max_rep,
                        max_visible_def,
                        total_items,
                        *action,
                    );
                    assert_eq!(
                        actual, expected,
                        "mismatch at query {idx} ({range:?}, {action:?})"
                    );
                }
            };

        // No repetition levels: identity mapping across monotonic, empty, and non-monotonic queries.
        assert_sequence(
            None,
            Some(&[0, 1, 0, 0]),
            0,
            0,
            4,
            &[
                (0..0, PreambleAction::Absent),
                (0..2, PreambleAction::Absent),
                (2..4, PreambleAction::Absent),
                (1..3, PreambleAction::Absent),
            ],
        );

        // Absent preamble with nullable lists: adjacent, empty, sparse, duplicate, backwards, EOF.
        // [[A, B, C], [D, E], NULL, [F, G, H]]
        assert_sequence(
            Some(&[1, 0, 0, 1, 0, 1, 1, 0, 0]),
            Some(&[0, 0, 0, 0, 0, 1, 0, 0, 0]),
            1,
            0,
            8,
            &[
                (0..0, PreambleAction::Absent),
                (0..1, PreambleAction::Absent),
                (1..1, PreambleAction::Absent),
                (1..2, PreambleAction::Absent),
                (2..3, PreambleAction::Absent),
                (3..3, PreambleAction::Absent),
                (3..4, PreambleAction::Absent),
                (4..4, PreambleAction::Absent),
                // Duplicate and backwards fallback after reaching EOF.
                (3..4, PreambleAction::Absent),
                (1..3, PreambleAction::Absent),
                (0..4, PreambleAction::Absent),
            ],
        );

        // Non-monotonic fallback mid-chunk followed by continued monotonic streaming.
        assert_sequence(
            Some(&[1, 1, 0, 1, 1, 0, 1]),
            Some(&[1, 0, 0, 1, 0, 0, 1]),
            1,
            0,
            4,
            &[
                (0..1, PreambleAction::Absent),
                (2..3, PreambleAction::Absent),
                (1..2, PreambleAction::Absent), // backwards fallback
                (2..3, PreambleAction::Absent), // duplicate fallback
                (3..4, PreambleAction::Absent), // monotonic resume
                (4..5, PreambleAction::Absent), // reaches EOF
            ],
        );

        // Preamble Take followed by Skip selections on the same cursor, including empty ranges
        // and invisible items inside both preamble and body.
        assert_sequence(
            Some(&[0, 0, 1, 0, 1, 0, 1, 0, 1]),
            Some(&[0, 1, 1, 0, 0, 1, 0, 0, 1]),
            1,
            0,
            5,
            &[
                (0..0, PreambleAction::Take),
                (0..1, PreambleAction::Take),
                (0..0, PreambleAction::Skip),
                (1..2, PreambleAction::Skip),
                (2..2, PreambleAction::Skip),
                (2..3, PreambleAction::Skip),
                (3..4, PreambleAction::Skip),
                (1..3, PreambleAction::Skip),
                (0..2, PreambleAction::Take),
            ],
        );

        // All-preamble chunk (no element equals max_rep).
        assert_sequence(
            Some(&[0, 0, 0]),
            Some(&[0, 1, 0]),
            1,
            0,
            2,
            &[(0..0, PreambleAction::Take), (0..1, PreambleAction::Take)],
        );

        // No definition levels (`def == None`), including preamble Skip/Take and `end == total_items`.
        assert_sequence(
            Some(&[0, 1, 0, 1, 1]),
            None,
            1,
            0,
            5,
            &[
                (0..1, PreambleAction::Take),
                (0..0, PreambleAction::Skip),
                (0..1, PreambleAction::Skip),
                (1..2, PreambleAction::Skip),
                (2..5, PreambleAction::Skip),
                (0..3, PreambleAction::Skip),
            ],
        );

        // Nested lists (`max_rep = 2`, `max_visible_def = 1` so nullable items remain visible
        // while empty/null inner and outer lists are invisible).
        assert_sequence(
            Some(&[2, 1, 0, 2, 2, 1, 2]),
            Some(&[0, 1, 2, 3, 0, 2, 1]),
            2,
            1,
            4,
            &[
                (0..1, PreambleAction::Absent),
                (1..2, PreambleAction::Absent),
                (2..3, PreambleAction::Absent),
                (3..4, PreambleAction::Absent),
                (1..4, PreambleAction::Absent),
            ],
        );

        // Single-level chunks (1 visible item vs 1 invisible item).
        assert_sequence(
            Some(&[1]),
            Some(&[0]),
            1,
            0,
            1,
            &[
                (0..0, PreambleAction::Absent),
                (0..1, PreambleAction::Absent),
                (0..1, PreambleAction::Absent),
            ],
        );
        assert_sequence(
            Some(&[1]),
            Some(&[1]),
            1,
            0,
            0,
            &[
                (0..0, PreambleAction::Absent),
                (0..1, PreambleAction::Absent),
                (0..1, PreambleAction::Absent),
            ],
        );
    }

    #[test]
    fn test_chunk_repdef_cursor_randomized_equivalence_sweep() {
        let mut rng = StdRng::seed_from_u64(0x7860_C0DE_5EED);
        let next_usize = |rng: &mut StdRng, bound: usize| (rng.next_u64() as usize) % bound;

        for case in 0..200 {
            let max_rep = (next_usize(&mut rng, 3) + 1) as u16;
            let has_def = case % 4 != 0;
            let max_visible_def = if has_def {
                next_usize(&mut rng, 3) as u16
            } else {
                0
            };
            let has_preamble = case % 3 == 0;
            let preamble_len = if has_preamble {
                next_usize(&mut rng, 6) + 1
            } else {
                0
            };
            let num_rows = next_usize(&mut rng, 48) + 1;
            let invis_pct = [0, 10, 50, 90, 100][case % 5];

            let mut rep = Vec::new();
            let mut def = Vec::new();
            for _ in 0..preamble_len {
                rep.push(next_usize(&mut rng, usize::from(max_rep)) as u16);
                if has_def {
                    let is_invis = next_usize(&mut rng, 100) < invis_pct;
                    let d = if is_invis {
                        max_visible_def + 1 + next_usize(&mut rng, 2) as u16
                    } else {
                        next_usize(&mut rng, usize::from(max_visible_def) + 1) as u16
                    };
                    def.push(d);
                }
            }
            for _ in 0..num_rows {
                let row_len = if has_def && next_usize(&mut rng, 100) < invis_pct {
                    1
                } else {
                    next_usize(&mut rng, 4) + 1
                };
                for j in 0..row_len {
                    rep.push(if j == 0 {
                        max_rep
                    } else {
                        next_usize(&mut rng, usize::from(max_rep)) as u16
                    });
                    if has_def {
                        let is_invis = next_usize(&mut rng, 100) < invis_pct;
                        let d = if is_invis {
                            max_visible_def + 1 + next_usize(&mut rng, 2) as u16
                        } else {
                            next_usize(&mut rng, usize::from(max_visible_def) + 1) as u16
                        };
                        def.push(d);
                    }
                }
            }

            let def_slice = has_def.then_some(def.as_slice());
            let total_items = if let Some(d) = def_slice {
                d.iter().filter(|&&v| v <= max_visible_def).count() as u64
            } else {
                rep.len() as u64
            };
            let base_action = if has_preamble {
                PreambleAction::Skip
            } else {
                PreambleAction::Absent
            };

            // 1. Monotonic sweep with gaps, adjacent ranges, empty ranges, and optional leading Take.
            let mut cursor = ChunkRepDefCursor::new(max_rep, max_visible_def, total_items);
            if has_preamble && case % 2 == 0 {
                let take_end = (next_usize(&mut rng, num_rows.min(3) + 1)) as u64;
                let range = 0..take_end;
                let actual =
                    cursor.map_range(range.clone(), Some(&rep), def_slice, PreambleAction::Take);
                let expected = DecodeMiniBlockTask::map_range(
                    range,
                    Some(&rep.as_slice()),
                    def_slice.as_ref(),
                    max_rep,
                    max_visible_def,
                    total_items,
                    PreambleAction::Take,
                );
                assert_eq!(actual, expected, "case {case} leading Take mismatch");
            }

            let mut row = 0usize;
            while row < num_rows {
                if next_usize(&mut rng, 5) == 0 {
                    let empty = (row as u64)..(row as u64);
                    let actual =
                        cursor.map_range(empty.clone(), Some(&rep), def_slice, base_action);
                    let expected = DecodeMiniBlockTask::map_range(
                        empty,
                        Some(&rep.as_slice()),
                        def_slice.as_ref(),
                        max_rep,
                        max_visible_def,
                        total_items,
                        base_action,
                    );
                    assert_eq!(actual, expected, "case {case} empty range mismatch");
                }
                let gap = next_usize(&mut rng, 4);
                row = row.saturating_add(gap);
                if row >= num_rows {
                    break;
                }
                let len = next_usize(&mut rng, 4) + 1;
                let end = (row + len).min(num_rows);
                let range = (row as u64)..(end as u64);
                let actual = cursor.map_range(range.clone(), Some(&rep), def_slice, base_action);
                let expected = DecodeMiniBlockTask::map_range(
                    range,
                    Some(&rep.as_slice()),
                    def_slice.as_ref(),
                    max_rep,
                    max_visible_def,
                    total_items,
                    base_action,
                );
                assert_eq!(actual, expected, "case {case} monotonic range mismatch");
                row = end;
            }

            // 2. Mixed monotonic + duplicate + overlapping + backwards + overshoot-end queries.
            let mut cursor = ChunkRepDefCursor::new(max_rep, max_visible_def, total_items);
            for step in 0..30 {
                let start = next_usize(&mut rng, num_rows) as u64;
                let extra = next_usize(&mut rng, 5) as u64;
                let range = start..(start + extra);
                let action = if has_preamble && start == 0 && step % 7 == 0 {
                    PreambleAction::Take
                } else {
                    base_action
                };
                let actual = cursor.map_range(range.clone(), Some(&rep), def_slice, action);
                let expected = DecodeMiniBlockTask::map_range(
                    range.clone(),
                    Some(&rep.as_slice()),
                    def_slice.as_ref(),
                    max_rep,
                    max_visible_def,
                    total_items,
                    action,
                );
                assert_eq!(
                    actual, expected,
                    "case {case} step {step} mixed range {range:?} ({action:?}) mismatch"
                );
            }
        }
    }

    fn build_rle_list_utf8_chunk(
        chunk_idx: usize,
        rep: &[u16],
        def: &[u16],
        values: &[&str],
    ) -> LoadedChunk {
        let value_slices = values.iter().map(|s| s.as_bytes()).collect::<Vec<_>>();
        let value_buf = binary_value_buffer(&value_slices, 32);
        let rep_buf = encoded_u16_frame(rep, RunLengthWidth::U8);
        let def_buf = encoded_u16_frame(def, RunLengthWidth::U8);
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&(rep.len() as u16).to_le_bytes());
        chunk.extend_from_slice(&(rep_buf.len() as u16).to_le_bytes());
        chunk.extend_from_slice(&(def_buf.len() as u16).to_le_bytes());
        chunk.extend_from_slice(&(value_buf.len() as u32).to_le_bytes());
        chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
        for buf in [rep_buf.as_ref(), def_buf.as_ref(), value_buf.as_slice()] {
            chunk.extend_from_slice(buf);
            chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
        }
        LoadedChunk {
            data: LanceBuffer::from(chunk),
            items_in_chunk: values.len() as u64,
            chunk_idx,
        }
    }

    #[test]
    fn test_miniblock_decode_and_structural_projection_multi_selection_cursor() {
        // Chunk 0 (no preamble, ends with trailer for row 19):
        // 20 rows, mostly NULL lists, non-null rows have 1-2 strings; row 19 trails into chunk 1.
        let mut rep0 = Vec::new();
        let mut def0 = Vec::new();
        let mut vals0 = Vec::new();
        for row in 0..20 {
            if row == 19 {
                rep0.push(1);
                def0.push(0);
                vals0.push("tail_a".to_string());
            } else if row % 5 == 0 {
                rep0.push(1);
                def0.push(0);
                vals0.push(format!("c0_r{row}_0"));
                rep0.push(0);
                def0.push(0);
                vals0.push(format!("c0_r{row}_1"));
            } else {
                rep0.push(1);
                def0.push(1);
            }
        }
        let vals0_refs = vals0.iter().map(String::as_str).collect::<Vec<_>>();
        let chunk0 = build_rle_list_utf8_chunk(0, &rep0, &def0, &vals0_refs);

        // Chunk 1 (starts with 2-item preamble continuing chunk 0 row 19, followed by 12 rows).
        let mut rep1 = vec![0, 0];
        let mut def1 = vec![0, 0];
        let mut vals1 = vec!["tail_b".to_string(), "tail_c".to_string()];
        for row in 0..12 {
            if row % 3 == 0 {
                rep1.push(1);
                def1.push(0);
                vals1.push(format!("c1_r{row}"));
            } else {
                rep1.push(1);
                def1.push(1);
            }
        }
        let vals1_refs = vals1.iter().map(String::as_str).collect::<Vec<_>>();
        let chunk1 = build_rle_list_utf8_chunk(1, &rep1, &def1, &vals1_refs);

        let def_meaning: Arc<[DefinitionInterpretation]> = Arc::from([
            DefinitionInterpretation::AllValidItem,
            DefinitionInterpretation::NullableList,
        ]);

        // Disjoint monotonic selections across chunk 0 (including duplicate/non-monotonic
        // fallback check and trailer) and chunk 1 (Take preamble + empty + Skip selections).
        let make_inst = |chunk_idx: usize,
                         rows_to_skip: u64,
                         rows_to_take: u64,
                         preamble: PreambleAction| ChunkDrainInstructions {
            chunk_instructions: ChunkInstructions {
                chunk_idx,
                preamble,
                rows_to_skip,
                rows_to_take,
                take_trailer: false,
            },
            rows_to_skip: 0,
            rows_to_take,
            preamble_action: preamble,
        };
        let instructions = vec![
            make_inst(0, 0, 1, PreambleAction::Absent),
            make_inst(0, 5, 1, PreambleAction::Absent),
            make_inst(0, 6, 1, PreambleAction::Absent),
            make_inst(0, 5, 1, PreambleAction::Absent), // non-monotonic fallback
            make_inst(0, 10, 1, PreambleAction::Absent),
            make_inst(0, 19, 1, PreambleAction::Absent), // trailer of chunk 0
            make_inst(1, 0, 1, PreambleAction::Take),    // preamble + row 0 of chunk 1
            make_inst(1, 3, 1, PreambleAction::Skip),
            make_inst(1, 4, 1, PreambleAction::Skip),
            make_inst(1, 9, 1, PreambleAction::Skip),
        ];

        let run_decode = |projection: Option<StructuralProjection>| {
            let task = DecodeMiniBlockTask {
                structural_projection: projection,
                rep_decompressor: Some(Arc::new(RleDecompressor::new(16))),
                def_decompressor: Some(Arc::new(RleDecompressor::new(16))),
                value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
                dictionary_data: None,
                def_meaning: def_meaning.clone(),
                num_buffers: 1,
                max_visible_level: 0,
                chunks: vec![chunk0.clone(), chunk1.clone()],
                instructions: instructions
                    .iter()
                    .map(|i| ChunkDrainInstructions {
                        chunk_instructions: i.chunk_instructions.clone(),
                        rows_to_skip: i.rows_to_skip,
                        rows_to_take: i.rows_to_take,
                        preamble_action: i.preamble_action,
                    })
                    .collect(),
                has_large_chunk: true,
            };
            Box::new(task).decode().unwrap()
        };

        let standard = run_decode(None);
        let projected = run_decode(Some(StructuralProjection {
            mode: ListReadMode::Length,
            data_type: DataType::Utf8,
        }));

        // Verify leaf strings in standard decode match exact expected sequence.
        let expected_items = vec![
            "c0_r0_0", "c0_r0_1", "c0_r5_0", "c0_r5_1", "c0_r5_0", "c0_r5_1", "c0_r10_0",
            "c0_r10_1", "tail_a", "tail_b", "tail_c", "c1_r0", "c1_r3", "c1_r9",
        ];
        let values = standard.data.as_variable_width_ref().unwrap();
        assert_eq!(values.num_values, expected_items.len() as u64);
        assert_eq!(projected.data.num_values(), expected_items.len() as u64);
        let offsets = values.offsets.borrow_to_typed_slice::<i32>();
        let actual_items: Vec<&str> = offsets
            .windows(2)
            .map(|w| std::str::from_utf8(&values.data[w[0] as usize..w[1] as usize]).unwrap())
            .collect();
        assert_eq!(actual_items, expected_items);

        // Verify reconstructed outer list offsets and validity are bit-identical between
        // standard decode and structural projection.
        let unravel_list = |repdef| {
            let mut unr = CompositeRepDefUnraveler::new(vec![repdef]);
            let _ = unr.unravel_validity(expected_items.len()).unwrap();
            let (offsets, validity) = unr.unravel_offsets::<i32>().unwrap();
            ListArray::try_new(
                Arc::new(Field::new("item", DataType::Utf8, false)),
                offsets,
                Arc::new(StringArray::from(vec![""; expected_items.len()])),
                validity,
            )
            .unwrap()
        };
        let std_list = unravel_list(standard.repdef);
        let proj_list = unravel_list(projected.repdef);
        assert_eq!(std_list.value_offsets(), proj_list.value_offsets());
        assert_eq!(std_list.nulls(), proj_list.nulls());
        // Selected rows:
        // 0: [c0_r0_0, c0_r0_1] (len 2)
        // 1: [c0_r5_0, c0_r5_1] (len 2)
        // 2: NULL (len 0)
        // 3: [c0_r5_0, c0_r5_1] (len 2, duplicate fallback)
        // 4: [c0_r10_0, c0_r10_1] (len 2)
        // 5: [tail_a, tail_b, tail_c] (len 3, stitched across chunk 0 trailer + chunk 1 preamble)
        // 6: [c1_r0] (len 1)
        // 7: [c1_r3] (len 1)
        // 8: NULL (len 0)
        // 9: [c1_r9] (len 1)
        assert_eq!(
            std_list.value_offsets(),
            &[0, 2, 4, 4, 6, 8, 11, 12, 13, 13, 14]
        );
        let null_flags: Vec<bool> = (0..std_list.len()).map(|i| std_list.is_null(i)).collect();
        assert_eq!(
            null_flags,
            vec![
                false, false, true, false, false, false, false, false, true, false
            ]
        );
    }

    #[test]
    fn test_miniblock_decoded_bytes_reuses_chunk_levels_across_selections() {
        #[derive(Debug)]
        struct CountedBlockDecompressor {
            inner: RleDecompressor,
            calls: AtomicUsize,
        }

        impl BlockDecompressor for CountedBlockDecompressor {
            fn decompress(
                &self,
                data: Option<LanceBuffer>,
                num_values: u64,
            ) -> crate::Result<DataBlock> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                BlockDecompressor::decompress(&self.inner, data, num_values)
            }

            fn infer_num_values(&self, data: &LanceBuffer) -> crate::Result<Option<u64>> {
                self.inner.infer_num_values(data)
            }

            fn infer_u16_wrapped_count(
                &self,
                data: &LanceBuffer,
                declared_num_values: u16,
            ) -> crate::Result<Option<u64>> {
                self.inner
                    .infer_u16_wrapped_count(data, declared_num_values)
            }
        }

        // Build 2 chunks: chunk 0 has 64 rows (90% null) ending with a trailer, chunk 1 starts
        // with a preamble continuing chunk 0's trailer followed by 64 rows.
        let mut rep0 = Vec::new();
        let mut def0 = Vec::new();
        let mut vals0 = Vec::new();
        for row in 0..64 {
            if row == 63 {
                rep0.push(1);
                def0.push(0);
                vals0.push("trailer_0".to_string());
            } else if row % 8 == 0 {
                rep0.push(1);
                def0.push(0);
                vals0.push(format!("c0_{row:04}_a"));
                rep0.push(0);
                def0.push(0);
                vals0.push(format!("c0_{row:04}_b"));
            } else {
                rep0.push(1);
                def0.push(1);
            }
        }
        let vals0_refs = vals0.iter().map(String::as_str).collect::<Vec<_>>();
        let chunk0 = build_rle_list_utf8_chunk(0, &rep0, &def0, &vals0_refs);

        let mut rep1 = vec![0, 0];
        let mut def1 = vec![0, 0];
        let mut vals1 = vec!["preamble_1a".to_string(), "preamble_1b".to_string()];
        for row in 0..64 {
            if row % 6 == 0 {
                rep1.push(1);
                def1.push(0);
                vals1.push(format!("c1_{row:04}"));
            } else {
                rep1.push(1);
                def1.push(1);
            }
        }
        let vals1_refs = vals1.iter().map(String::as_str).collect::<Vec<_>>();
        let chunk1 = build_rle_list_utf8_chunk(1, &rep1, &def1, &vals1_refs);

        // 17 discrete single-row instructions across 2 chunks (9 in chunk 0 including a
        // duplicate non-monotonic instruction + trailer, 8 in chunk 1 starting with Take).
        let mut instructions = VecDeque::new();
        for row in [0_u64, 4, 8, 16, 8, 24, 32, 48] {
            instructions.push_back(ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip: row,
                rows_to_take: 1,
                take_trailer: false,
            });
        }
        instructions.push_back(ChunkInstructions {
            chunk_idx: 0,
            preamble: PreambleAction::Absent,
            rows_to_skip: 63,
            rows_to_take: 1,
            take_trailer: true,
        });
        instructions.push_back(ChunkInstructions {
            chunk_idx: 1,
            preamble: PreambleAction::Take,
            rows_to_skip: 0,
            rows_to_take: 1,
            take_trailer: false,
        });
        for row in [6_u64, 12, 18, 24, 36, 48, 60] {
            instructions.push_back(ChunkInstructions {
                chunk_idx: 1,
                preamble: PreambleAction::Skip,
                rows_to_skip: row,
                rows_to_take: 1,
                take_trailer: false,
            });
        }
        let total_rows = instructions.len() as u64;

        let rep_codec = Arc::new(CountedBlockDecompressor {
            inner: RleDecompressor::new(16),
            calls: AtomicUsize::new(0),
        });
        let def_codec = Arc::new(CountedBlockDecompressor {
            inner: RleDecompressor::new(16),
            calls: AtomicUsize::new(0),
        });
        let value_decompressor: Arc<dyn MiniBlockDecompressor> =
            Arc::new(BinaryMiniBlockDecompressor::new(32).unwrap());
        let def_meaning: Arc<[DefinitionInterpretation]> = Arc::from([
            DefinitionInterpretation::AllValidItem,
            DefinitionInterpretation::NullableList,
        ]);

        let decoder = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: Some(rep_codec.clone()),
            def_decompressor: Some(def_codec.clone()),
            value_decompressor: value_decompressor.clone(),
            def_meaning,
            loaded_chunks: VecDeque::from([chunk0, chunk1]),
            instructions,
            offset_in_current_chunk: 0,
            num_rows: total_rows,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: true,
        };

        // Compute the exact legacy byte count via direct `DecodeMiniBlockTask::map_range`.
        let legacy_decoded_bytes = |num_rows: u64| -> u64 {
            let mut prev_chunk_idx = None;
            let mut expected = 0u64;
            decoder
                .visit_planned_chunks(num_rows, |drain_inst, chunk| {
                    let first = prev_chunk_idx.replace(chunk.chunk_idx) != Some(chunk.chunk_idx);
                    let sections = DecodeMiniBlockTask::split_miniblock_chunk(
                        &chunk.data,
                        true,
                        true,
                        1,
                        true,
                    )?;
                    let (rep, def) = if chunk.chunk_idx == 0 {
                        (rep0.as_slice(), def0.as_slice())
                    } else {
                        (rep1.as_slice(), def1.as_slice())
                    };
                    let start =
                        drain_inst.rows_to_skip + drain_inst.chunk_instructions.rows_to_skip;
                    let end = start + drain_inst.rows_to_take;
                    let (item_range, _) = DecodeMiniBlockTask::map_range(
                        start..end,
                        Some(&rep),
                        Some(&def),
                        1,
                        0,
                        chunk.items_in_chunk,
                        drain_inst.preamble_action,
                    );
                    let item_count = item_range.end - item_range.start;
                    let chunk_bytes = value_decompressor
                        .decoded_bytes_from_range(
                            &sections.value_buffers,
                            chunk.items_in_chunk,
                            item_range,
                        )
                        .unwrap();
                    let stored_bytes = if first { chunk.data.len() as u64 } else { 0 };
                    let alloc_bytes = stored_bytes
                        + value_decompressor
                            .stored_chunk_allocation_overhead(item_count)
                            .unwrap();
                    expected += chunk_bytes.max(alloc_bytes);
                    Ok(())
                })
                .unwrap();
            expected
        };

        // 1. Selections within chunk 0 only -> 1 rep decode and 1 def decode total.
        rep_codec.calls.store(0, Ordering::Relaxed);
        def_codec.calls.store(0, Ordering::Relaxed);
        let planned_chunk0 = decoder.decoded_bytes(8).unwrap();
        assert_eq!(planned_chunk0, legacy_decoded_bytes(8));
        assert_eq!(rep_codec.calls.load(Ordering::Relaxed), 1);
        assert_eq!(def_codec.calls.load(Ordering::Relaxed), 1);

        // 2. All 17 selections across both chunks -> exactly 2 rep decodes and 2 def decodes.
        rep_codec.calls.store(0, Ordering::Relaxed);
        def_codec.calls.store(0, Ordering::Relaxed);
        let planned_all = decoder.decoded_bytes(total_rows).unwrap();
        assert_eq!(planned_all, legacy_decoded_bytes(total_rows));
        assert_eq!(rep_codec.calls.load(Ordering::Relaxed), 2);
        assert_eq!(def_codec.calls.load(Ordering::Relaxed), 2);
    }
}
