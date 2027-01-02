// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Basic encodings for variable width data
//!
//! These are not compression but represent the "leaf" encodings for variable length data
//! where we simply match the data with the rules of the structural encoding.
//!
//! These encodings are transparent since we aren't actually doing any compression.  No information
//! is needed in the encoding description.

use arrow_array::OffsetSizeTrait;
use arrow_buffer::{ArrowNativeType, ScalarBuffer, ToByteSlice};
use arrow_schema::DataType;
use byteorder::{ByteOrder, LittleEndian};
use prost::Message;

use crate::compression::{
    BlockCompressor, BlockDecompressor, FixedPerValueDecompressor, MiniBlockDecompressor,
    SelectedVariableRanges, VariablePerValueDecompressor, VariableWidthOffsets,
    create_fixed_width_block_decompressor, infer_fixed_width_block_bits, require_block_payload,
};

use crate::buffer::LanceBuffer;
use crate::compression_config::CompressionFieldParams;
use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock, VariableWidthBlock};
use crate::encodings::logical::primitive::fullzip::{PerValueCompressor, PerValueDataBlock};
use crate::encodings::logical::primitive::miniblock::{
    MAX_MINIBLOCK_VALUES, MiniBlockChunk, MiniBlockCompressed, MiniBlockCompressionContext,
    MiniBlockCompressor,
};
use crate::encodings::physical::{checked_fixed_values, try_vec_with_capacity};
use crate::format::metadata::CompressiveEncoding;
use crate::format::metadata::compressive_encoding::Compression;
use crate::format::{EncodingUtils, metadata};

use lance_core::utils::bit::pad_bytes_to;
use lance_core::{Error, Result};

use super::sequence::{BlockCost, SequenceBlockCodec, select_block_codec};

#[derive(Debug)]
pub struct BinaryMiniBlockEncoder {
    minichunk_size: i64,
    generic_offsets: Option<CompressionFieldParams>,
}

impl Default for BinaryMiniBlockEncoder {
    fn default() -> Self {
        Self {
            minichunk_size: *AIM_MINICHUNK_SIZE,
            generic_offsets: None,
        }
    }
}

const DEFAULT_AIM_MINICHUNK_SIZE: i64 = 4 * 1024;
const ENV_LANCE_BINARY_MINIBLOCK_CHUNK_SIZE: &str = "LANCE_BINARY_MINIBLOCK_CHUNK_SIZE";

fn parse_aim_minichunk_size(raw: &str) -> i64 {
    lance_core::utils::parse::parse_env_int(ENV_LANCE_BINARY_MINIBLOCK_CHUNK_SIZE, raw, 1)
        .unwrap_or_else(|err| {
            log::warn!("{err}; falling back to default {DEFAULT_AIM_MINICHUNK_SIZE}");
            DEFAULT_AIM_MINICHUNK_SIZE
        })
}

pub static AIM_MINICHUNK_SIZE: std::sync::LazyLock<i64> = std::sync::LazyLock::new(|| {
    std::env::var(ENV_LANCE_BINARY_MINIBLOCK_CHUNK_SIZE)
        .ok()
        .map(|raw| parse_aim_minichunk_size(&raw))
        .unwrap_or(DEFAULT_AIM_MINICHUNK_SIZE)
});

#[derive(Debug, Clone, Copy)]
struct BinaryChunkRange {
    start_offset_index: usize,
    end_offset_index: usize,
}

fn binary_chunk_ranges<N: OffsetSizeTrait>(
    offsets: &[N],
    minichunk_size: i64,
) -> Vec<BinaryChunkRange> {
    let mut ranges = Vec::new();
    let mut start = 0;
    loop {
        let end = search_next_offset_idx(offsets, start, minichunk_size);
        ranges.push(BinaryChunkRange {
            start_offset_index: start,
            end_offset_index: end,
        });
        if end == offsets.len() - 1 {
            return ranges;
        }
        start = end;
    }
}

// Make it to support both u32 and u64
fn chunk_offsets<N: OffsetSizeTrait>(
    offsets: &[N],
    data: &[u8],
    alignment: usize,
    minichunk_size: i64,
) -> (Vec<LanceBuffer>, Vec<MiniBlockChunk>) {
    #[derive(Debug)]
    struct ChunkInfo {
        chunk_start_offset_in_orig_idx: usize,
        chunk_last_offset_in_orig_idx: usize,
        // the bytes in every chunk starts at `chunk.bytes_start_offset`
        bytes_start_offset: usize,
        // every chunk is padded to 8 bytes.
        // we need to interpret every chunk as &[u32] so we need it to padded at least to 4 bytes,
        // this field can actually be eliminated and I can use `num_bytes` in `MiniBlockChunk` to compute
        // the `output_total_bytes`.
        padded_chunk_size: usize,
    }

    let byte_width: usize = N::get_byte_width();
    let mut chunks_info = vec![];
    let mut chunks = vec![];
    let mut last_offset_in_orig_idx = 0;
    loop {
        let this_last_offset_in_orig_idx =
            search_next_offset_idx(offsets, last_offset_in_orig_idx, minichunk_size);

        let num_values_in_this_chunk = this_last_offset_in_orig_idx - last_offset_in_orig_idx;
        let chunk_bytes = offsets[this_last_offset_in_orig_idx] - offsets[last_offset_in_orig_idx];
        let this_chunk_size =
            (num_values_in_this_chunk + 1) * byte_width + chunk_bytes.to_usize().unwrap();

        let padded_chunk_size = this_chunk_size.next_multiple_of(alignment);
        debug_assert!(padded_chunk_size > 0);

        let this_chunk_bytes_start_offset = (num_values_in_this_chunk + 1) * byte_width;
        chunks_info.push(ChunkInfo {
            chunk_start_offset_in_orig_idx: last_offset_in_orig_idx,
            chunk_last_offset_in_orig_idx: this_last_offset_in_orig_idx,
            bytes_start_offset: this_chunk_bytes_start_offset,
            padded_chunk_size,
        });
        chunks.push(MiniBlockChunk {
            log_num_values: if this_last_offset_in_orig_idx == offsets.len() - 1 {
                0
            } else {
                num_values_in_this_chunk.trailing_zeros() as u8
            },
            buffer_sizes: vec![padded_chunk_size as u32],
        });
        if this_last_offset_in_orig_idx == offsets.len() - 1 {
            break;
        }
        last_offset_in_orig_idx = this_last_offset_in_orig_idx;
    }

    let output_total_bytes = chunks_info
        .iter()
        .map(|chunk_info| chunk_info.padded_chunk_size)
        .sum::<usize>();

    let mut output: Vec<u8> = Vec::with_capacity(output_total_bytes);
    let mut rebased_scratch = [N::default(); 1025];

    for chunk in chunks_info {
        let base_offset = offsets[chunk.chunk_start_offset_in_orig_idx];
        let start_offset = N::from_usize(chunk.bytes_start_offset).unwrap();
        let src =
            &offsets[chunk.chunk_start_offset_in_orig_idx..=chunk.chunk_last_offset_in_orig_idx];
        if src.len() <= rebased_scratch.len() {
            let dst = &mut rebased_scratch[..src.len()];
            for (&offset, out_offset) in src.iter().zip(dst.iter_mut()) {
                *out_offset = offset - base_offset + start_offset;
            }
            output.extend_from_slice(dst.to_byte_slice());
        } else {
            for &offset in src {
                let rebased = offset - base_offset + start_offset;
                output.extend_from_slice(rebased.to_byte_slice());
            }
        }

        let start_in_orig = offsets[chunk.chunk_start_offset_in_orig_idx]
            .to_usize()
            .unwrap();
        let end_in_orig = offsets[chunk.chunk_last_offset_in_orig_idx]
            .to_usize()
            .unwrap();
        output.extend_from_slice(&data[start_in_orig..end_in_orig]);

        // pad this chunk to make it align to desired bytes.
        const PAD_BYTE: u8 = 72;
        let pad_len = pad_bytes_to(output.len(), alignment);

        // Compare with usize literal to avoid type mismatch with N
        if pad_len > 0_usize {
            output.extend(std::iter::repeat_n(PAD_BYTE, pad_len));
        }
    }
    (vec![LanceBuffer::reinterpret_vec(output)], chunks)
}

// search for the next offset index to cut the values into a chunk.
// this function incrementally peek the number of values in a chunk,
// each time multiplies the number of values by 2.
// It returns the offset_idx in `offsets` that belongs to this chunk.
fn search_next_offset_idx<N: OffsetSizeTrait>(
    offsets: &[N],
    last_offset_idx: usize,
    minichunk_size: i64,
) -> usize {
    // MiniBlockChunk uses `log_num_values == 0` as a sentinel for the final chunk. This means we
    // must avoid creating 1-value chunks except for the final chunk, even if the configured
    // `minichunk_size` is too small to fit more than one value.
    let remaining_values = offsets.len().saturating_sub(last_offset_idx + 1);
    if remaining_values <= 1 {
        return offsets.len() - 1;
    }

    let mut num_values = 2;
    let mut new_num_values = num_values * 2;
    loop {
        if last_offset_idx + new_num_values >= offsets.len() {
            let existing_bytes = offsets[offsets.len() - 1] - offsets[last_offset_idx];
            // existing bytes plus the new offset size
            let new_size = existing_bytes
                + N::from_usize((offsets.len() - last_offset_idx) * N::get_byte_width()).unwrap();
            if new_size.to_i64().unwrap() <= minichunk_size {
                // case 1: can fit the rest of all data into a miniblock
                return offsets.len() - 1;
            } else {
                // case 2: can only fit the last tried `num_values` into a miniblock
                return last_offset_idx + num_values;
            }
        }
        let existing_bytes = offsets[last_offset_idx + new_num_values] - offsets[last_offset_idx];
        let new_size =
            existing_bytes + N::from_usize((new_num_values + 1) * N::get_byte_width()).unwrap();
        if new_size.to_i64().unwrap() <= minichunk_size {
            if new_num_values * 2 > *MAX_MINIBLOCK_VALUES as usize {
                // hit the max number of values limit
                break;
            }
            num_values = new_num_values;
            new_num_values *= 2;
        } else {
            break;
        }
    }
    last_offset_idx + num_values
}

fn validate_variable_offsets<N: OffsetSizeTrait>(
    offsets: &[N],
    num_values: u64,
    data_len: usize,
) -> Result<()> {
    let expected_offsets = usize::try_from(num_values)
        .ok()
        .and_then(|num_values| num_values.checked_add(1))
        .ok_or_else(|| Error::invalid_input("Variable-width offset count overflows usize"))?;
    if offsets.len() != expected_offsets {
        return Err(Error::invalid_input(format!(
            "Variable-width block has {} offsets, expected {expected_offsets}",
            offsets.len()
        )));
    }
    let mut previous = None;
    for (index, offset) in offsets.iter().enumerate() {
        let offset = offset.to_usize().ok_or_else(|| {
            Error::invalid_input(format!(
                "Variable-width offset at index {index} is negative or does not fit usize"
            ))
        })?;
        if previous.is_some_and(|previous| offset < previous) {
            return Err(Error::invalid_input(format!(
                "Variable-width offsets decrease at index {index}"
            )));
        }
        previous = Some(offset);
    }
    if offsets[0].to_usize() != Some(0) {
        return Err(Error::invalid_input(
            "Variable-width offsets must start at zero",
        ));
    }
    if previous != Some(data_len) {
        return Err(Error::invalid_input(format!(
            "Final variable-width offset {:?} does not equal {data_len} data bytes",
            previous
        )));
    }
    Ok(())
}

fn chunk_value_range<N: OffsetSizeTrait>(
    offsets: &[N],
    range: BinaryChunkRange,
) -> Result<std::ops::Range<usize>> {
    let start = offsets[range.start_offset_index]
        .to_usize()
        .ok_or_else(|| Error::invalid_input("Variable chunk start offset does not fit usize"))?;
    let end = offsets[range.end_offset_index]
        .to_usize()
        .ok_or_else(|| Error::invalid_input("Variable chunk end offset does not fit usize"))?;
    if start > end {
        return Err(Error::invalid_input(
            "Variable chunk offsets are decreasing",
        ));
    }
    Ok(start..end)
}

fn serialized_variable_cost(
    compressed: &MiniBlockCompressed,
    encoding: &CompressiveEncoding,
    context: MiniBlockCompressionContext,
) -> u64 {
    compressed
        .chunks
        .iter()
        .fold(encoding.encoded_len() as u64, |total, chunk| {
            chunk.buffer_sizes.iter().fold(
                total.saturating_add(context.chunk_header_bytes(chunk.buffer_sizes.len() as u64)),
                |total, size| total.saturating_add(u64::from(*size).next_multiple_of(8)),
            )
        })
}

// Compare complete layouts, including value-buffer alignment. Pricing offsets
// alone can select MonotonicDelta(Flat) just for omitting its first offset, then lose all
// those bytes again to the second buffer's header and padding.
fn offset_layout_costs<N: OffsetSizeTrait>(
    offsets: &[N],
    ranges: &[BinaryChunkRange],
    codec: &SequenceBlockCodec,
    legacy_encoding: &CompressiveEncoding,
    context: MiniBlockCompressionContext,
) -> Result<(u64, u64)> {
    let encoding = EncodingUtils::variable(codec.expected_encoding().clone());
    let mut generic = codec.estimated_wire_bytes()
        + (encoding.encoded_len() - codec.expected_encoding().encoded_len()) as u64;
    let mut legacy = legacy_encoding.encoded_len() as u64;
    for range in ranges {
        let values = chunk_value_range(offsets, *range)?.len();
        let count = range.end_offset_index - range.start_offset_index + 1;
        let bytes = values
            .checked_add(
                count
                    .checked_mul(N::get_byte_width())
                    .ok_or_else(|| Error::invalid_input("Offset bytes overflow"))?,
            )
            .ok_or_else(|| Error::invalid_input("Variable chunk bytes overflow"))?;
        legacy += context.chunk_header_bytes(1) + bytes.next_multiple_of(8) as u64;
        generic += context.chunk_header_bytes(1) + values.next_multiple_of(8) as u64;
    }
    Ok((generic, legacy))
}

fn build_generic_chunks<N: OffsetSizeTrait>(
    data: &VariableWidthBlock,
    offsets: &[N],
    ranges: &[BinaryChunkRange],
    codec: &SequenceBlockCodec,
) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
    let bytes_per_offset = (data.bits_per_offset / 8) as usize;
    let mut offset_data = if codec.has_payload() {
        Vec::with_capacity(
            (data.num_values as usize)
                .saturating_add(ranges.len())
                .saturating_mul(bytes_per_offset),
        )
    } else {
        Vec::new()
    };
    let mut contiguous_range: Option<std::ops::Range<usize>> = None;
    let mut value_data = Vec::new();
    let mut is_contiguous = true;
    let mut chunks = Vec::with_capacity(ranges.len());
    let mut actual_encoding = None;

    for (index, range) in ranges.iter().enumerate() {
        let num_offsets = range.end_offset_index - range.start_offset_index + 1;
        let offset_start = range
            .start_offset_index
            .checked_mul(bytes_per_offset)
            .ok_or_else(|| Error::invalid_input("Offset chunk start overflows usize"))?;
        let offset_bytes = num_offsets
            .checked_mul(bytes_per_offset)
            .ok_or_else(|| Error::invalid_input("Offset chunk size overflows usize"))?;
        let offset_block = FixedWidthDataBlock {
            bits_per_value: data.bits_per_offset as u64,
            data: data.offsets.slice_with_length(offset_start, offset_bytes),
            num_values: num_offsets as u64,
            block_info: BlockInfo::default(),
        };
        let (payload, encoding) = codec.compress(offset_block)?;
        if actual_encoding
            .as_ref()
            .is_some_and(|actual| actual != &encoding)
        {
            return Err(Error::internal(format!(
                "Offset codec produced inconsistent descriptors for chunk {index}"
            )));
        }
        actual_encoding.get_or_insert(encoding);

        let value_range = chunk_value_range(offsets, *range)?;
        let value_bytes = data.data.get(value_range.clone()).ok_or_else(|| {
            Error::invalid_input(format!(
                "Variable chunk range {}..{} exceeds {} bytes",
                value_range.start,
                value_range.end,
                data.data.len()
            ))
        })?;
        let mut buffer_sizes = Vec::with_capacity(1 + usize::from(codec.has_payload()));
        if let Some(payload) = payload {
            buffer_sizes.push(
                u32::try_from(payload.len())
                    .map_err(|_| Error::invalid_input("Offset payload exceeds u32::MAX bytes"))?,
            );
            offset_data.extend_from_slice(&payload);
        }
        buffer_sizes.push(
            u32::try_from(value_bytes.len()).map_err(|_| {
                Error::invalid_input("Variable value payload exceeds u32::MAX bytes")
            })?,
        );
        if is_contiguous {
            match &mut contiguous_range {
                None => contiguous_range = Some(value_range),
                Some(prev) if prev.end == value_range.start => prev.end = value_range.end,
                Some(prev) => {
                    is_contiguous = false;
                    let prev_slice = &data.data[prev.clone()];
                    value_data.reserve(prev_slice.len() + value_bytes.len());
                    value_data.extend_from_slice(prev_slice);
                    value_data.extend_from_slice(value_bytes);
                    contiguous_range = None;
                }
            }
        } else {
            value_data.extend_from_slice(value_bytes);
        }
        let num_values = range.end_offset_index - range.start_offset_index;
        chunks.push(MiniBlockChunk {
            log_num_values: if index + 1 == ranges.len() {
                0
            } else {
                num_values.trailing_zeros() as u8
            },
            buffer_sizes,
        });
    }

    let mut buffers = Vec::with_capacity(1 + usize::from(codec.has_payload()));
    if codec.has_payload() {
        buffers.push(LanceBuffer::from(offset_data));
    }
    let values_buffer = if let Some(range) = contiguous_range {
        data.data.slice_with_length(range.start, range.len())
    } else {
        LanceBuffer::from(value_data)
    };
    buffers.push(values_buffer);
    let offsets_encoding = actual_encoding.ok_or_else(|| {
        Error::internal("Variable-width page did not contain an offset chunk".to_string())
    })?;
    Ok((
        MiniBlockCompressed {
            data: buffers,
            chunks,
            num_values: data.num_values,
        },
        EncodingUtils::variable(offsets_encoding),
    ))
}

impl BinaryMiniBlockEncoder {
    pub fn new(minichunk_size: Option<i64>) -> Self {
        Self {
            minichunk_size: minichunk_size.unwrap_or(*AIM_MINICHUNK_SIZE),
            generic_offsets: None,
        }
    }

    pub fn with_generic_offsets(
        minichunk_size: Option<i64>,
        field_params: CompressionFieldParams,
    ) -> Self {
        Self {
            minichunk_size: minichunk_size.unwrap_or(*AIM_MINICHUNK_SIZE),
            generic_offsets: Some(field_params),
        }
    }

    // put binary data into chunks, every chunk is less than or equal to `minichunk_size`.
    // In each chunk, offsets are put first then followed by binary bytes data, each chunk is padded to 8 bytes.
    // the offsets in the chunk points to the bytes offset in this chunk.
    fn chunk_data(
        &self,
        data: VariableWidthBlock,
        context: MiniBlockCompressionContext,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        match data.bits_per_offset {
            32 => {
                let offsets_buffer = data.offsets.clone();
                let offsets = offsets_buffer.borrow_to_typed_slice::<i32>();
                self.chunk_typed_data(offsets.as_ref(), data, 4, context)
            }
            64 => {
                let offsets_buffer = data.offsets.clone();
                let offsets = offsets_buffer.borrow_to_typed_slice::<i64>();
                self.chunk_typed_data(offsets.as_ref(), data, 8, context)
            }
            _ => Err(Error::invalid_input(format!(
                "Unsupported bits_per_offset={}",
                data.bits_per_offset
            ))),
        }
    }

    fn chunk_typed_data<N: OffsetSizeTrait>(
        &self,
        offsets: &[N],
        data: VariableWidthBlock,
        legacy_alignment: usize,
        context: MiniBlockCompressionContext,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        validate_variable_offsets(offsets, data.num_values, data.data.len())?;
        let bits_per_offset = data.bits_per_offset as u64;
        let legacy_encoding = EncodingUtils::variable(EncodingUtils::flat(bits_per_offset));
        let legacy = || {
            let (buffers, chunks) =
                chunk_offsets(offsets, &data.data, legacy_alignment, self.minichunk_size);
            (
                MiniBlockCompressed {
                    data: buffers,
                    chunks,
                    num_values: data.num_values,
                },
                legacy_encoding.clone(),
            )
        };
        let Some(field_params) = self
            .generic_offsets
            .as_ref()
            .filter(|_| context.allows_generic_offsets())
        else {
            return Ok(legacy());
        };

        let ranges = binary_chunk_ranges(offsets, self.minichunk_size);
        let member_ranges = ranges
            .iter()
            .map(|range| range.start_offset_index..range.end_offset_index + 1)
            .collect::<Vec<_>>();
        let offsets_block = FixedWidthDataBlock {
            bits_per_value: bits_per_offset,
            data: data.offsets.clone(),
            num_values: offsets.len() as u64,
            block_info: BlockInfo::default(),
        };
        let extra_payload_header = context
            .chunk_header_bytes(2)
            .saturating_sub(context.chunk_header_bytes(1));
        // Bound default-policy exploration when many small chunks are likely
        // to remain flat. Sample whole chunks across the page, not tiny prefixes
        // of every chunk; the final selection still checks every member.
        if field_params.compression.is_none() && member_ranges.len() > 8 {
            let sample_ranges = (0..8)
                .map(|i| member_ranges[i * (member_ranges.len() - 1) / 7].clone())
                .collect::<Vec<_>>();
            let sample = select_block_codec(
                &offsets_block,
                &sample_ranges,
                field_params,
                BlockCost::new(extra_payload_header, 8),
                true,
            )?;
            let sample_chunks = (0..8)
                .map(|i| ranges[i * (ranges.len() - 1) / 7])
                .collect::<Vec<_>>();
            let (generic_cost, legacy_cost) =
                offset_layout_costs(offsets, &sample_chunks, &sample, &legacy_encoding, context)?;
            if generic_cost >= legacy_cost {
                return Ok(legacy());
            }
        }
        let codec = select_block_codec(
            &offsets_block,
            &member_ranges,
            field_params,
            BlockCost::new(extra_payload_header, 8),
            true,
        )?;
        if matches!(
            codec.expected_encoding().compression.as_ref(),
            Some(Compression::Flat(_))
        ) {
            return Ok(legacy());
        }

        let (generic_cost, legacy_cost) =
            offset_layout_costs(offsets, &ranges, &codec, &legacy_encoding, context)?;
        if generic_cost >= legacy_cost {
            return Ok(legacy());
        }
        let (generic, generic_encoding) = build_generic_chunks(&data, offsets, &ranges, &codec)?;
        if serialized_variable_cost(&generic, &generic_encoding, context) < legacy_cost {
            Ok((generic, generic_encoding))
        } else {
            Ok(legacy())
        }
    }
}

impl MiniBlockCompressor for BinaryMiniBlockEncoder {
    fn compress(
        &self,
        context: MiniBlockCompressionContext,
        data: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        match data {
            DataBlock::VariableWidth(variable_width) => self.chunk_data(variable_width, context),
            _ => Err(Error::invalid_input_source(
                format!(
                    "Cannot compress a data block of type {} with BinaryMiniBlockEncoder",
                    data.name()
                )
                .into(),
            )),
        }
    }
}

#[derive(Debug)]
pub struct BinaryMiniBlockDecompressor {
    layout: BinaryMiniBlockLayout,
}

#[derive(Debug)]
enum BinaryMiniBlockLayout {
    Legacy {
        bits_per_offset: u8,
    },
    Generic {
        bits_per_offset: u8,
        offsets: Box<dyn BlockDecompressor>,
        offsets_have_payload: bool,
    },
}

mod range_read;
pub use range_read::{BinaryValueLocation, PreparedBinaryValue};

impl BinaryMiniBlockDecompressor {
    pub fn new(bits_per_offset: u8) -> Result<Self> {
        if !matches!(bits_per_offset, 32 | 64) {
            return Err(Error::invalid_input(format!(
                "Binary mini-block offsets require 32 or 64 bits, got {bits_per_offset}"
            )));
        }
        Ok(Self {
            layout: BinaryMiniBlockLayout::Legacy { bits_per_offset },
        })
    }

    pub fn from_variable(variable: &metadata::Variable) -> Result<Self> {
        let offsets = variable.offsets.as_deref().ok_or_else(|| {
            Error::invalid_input("Binary mini-block Variable encoding is missing offsets")
        })?;
        let compression = offsets.compression.as_ref().ok_or_else(|| {
            Error::invalid_input("Binary mini-block offsets are missing a compression variant")
        })?;
        if let Compression::Flat(flat) = compression {
            if !matches!(flat.bits_per_value, 32 | 64) {
                return Err(Error::invalid_input(format!(
                    "Legacy binary mini-block offsets require plain 32 or 64-bit Flat encoding, got {} bits",
                    flat.bits_per_value
                )));
            }
            return Self::new(flat.bits_per_value as u8);
        }

        let bits_per_offset = infer_fixed_width_block_bits(offsets)?;
        let offsets = create_fixed_width_block_decompressor(offsets, bits_per_offset)?;
        let offsets_have_payload = offsets.requires_payload();
        Ok(Self {
            layout: BinaryMiniBlockLayout::Generic {
                bits_per_offset: bits_per_offset as u8,
                offsets,
                offsets_have_payload,
            },
        })
    }
}

fn decode_generic_binary_miniblock_range(
    bits_per_offset: u8,
    offsets: &dyn BlockDecompressor,
    offsets_have_payload: bool,
    data: Vec<LanceBuffer>,
    num_values: u64,
    range: std::ops::Range<u64>,
) -> Result<DataBlock> {
    if range.start > range.end || range.end > num_values {
        return Err(Error::corrupt_file_named(
            "binary mini-block",
            format!(
                "selection {:?} exceeds {} values in binary mini-block chunk",
                range, num_values
            ),
        ));
    }
    let expected_buffers = 1 + usize::from(offsets_have_payload);
    if data.len() != expected_buffers {
        return Err(Error::corrupt_file_named(
            "binary mini-block",
            format!(
                "generic chunk has {} buffers, expected {expected_buffers}",
                data.len()
            ),
        ));
    }
    let mut buffers = data.into_iter();
    let offset_payload =
        offsets_have_payload.then(|| buffers.next().expect("buffer count was checked"));
    let values = buffers.next().expect("buffer count was checked");
    let num_offsets = num_values.checked_add(1).ok_or_else(|| {
        Error::corrupt_file_named(
            "binary mini-block",
            format!("cannot decode offsets for {num_values} values"),
        )
    })?;
    let decoded = offsets.decompress(offset_payload, num_offsets)?;
    let DataBlock::FixedWidth(offsets) = decoded else {
        return Err(Error::corrupt_file_named(
            "binary mini-block",
            "generic offset codec did not produce fixed-width offsets",
        ));
    };
    if offsets.bits_per_value != u64::from(bits_per_offset) || offsets.num_values != num_offsets {
        return Err(Error::corrupt_file_named(
            "binary mini-block",
            format!(
                "generic offset codec produced {} {}-bit offsets, expected {num_offsets} {bits_per_offset}-bit offsets",
                offsets.num_values, offsets.bits_per_value
            ),
        ));
    }

    match bits_per_offset {
        32 => {
            let typed = checked_fixed_values::<u32>(&offsets, "Binary mini-block offsets")?;
            let mut previous = 0_u32;
            for (position, &offset) in typed.iter().enumerate() {
                if (position == 0 && offset != 0) || offset < previous || offset > i32::MAX as u32 {
                    return Err(Error::corrupt_file_named(
                        "binary mini-block",
                        format!("invalid 32-bit generic offset {offset} at position {position}"),
                    ));
                }
                previous = offset;
            }
            if previous as usize != values.len() {
                return Err(Error::corrupt_file_named(
                    "binary mini-block",
                    format!(
                        "final generic offset {previous} does not equal the {}-byte value buffer",
                        values.len()
                    ),
                ));
            }
            if range != (0..num_values) {
                let start = range.start as usize;
                let end = range.end as usize;
                let sub_first = typed[start];
                let sub_last = typed[end];
                let rebased: Vec<u32> = typed[start..=end]
                    .iter()
                    .map(|&off| off - sub_first)
                    .collect();
                drop(typed);
                return Ok(DataBlock::VariableWidth(VariableWidthBlock {
                    data: values
                        .slice_with_length(sub_first as usize, (sub_last - sub_first) as usize),
                    offsets: LanceBuffer::reinterpret_vec(rebased),
                    bits_per_offset,
                    num_values: range.end - range.start,
                    block_info: BlockInfo::new(),
                }));
            }
        }
        64 => {
            let typed = checked_fixed_values::<u64>(&offsets, "Binary mini-block offsets")?;
            let mut previous = 0_u64;
            for (position, &offset) in typed.iter().enumerate() {
                if (position == 0 && offset != 0) || offset < previous || offset > i64::MAX as u64 {
                    return Err(Error::corrupt_file_named(
                        "binary mini-block",
                        format!("invalid 64-bit generic offset {offset} at position {position}"),
                    ));
                }
                previous = offset;
            }
            let value_len = u64::try_from(values.len()).map_err(|_| {
                Error::corrupt_file_named(
                    "binary mini-block",
                    "value buffer length does not fit u64",
                )
            })?;
            if previous != value_len {
                return Err(Error::corrupt_file_named(
                    "binary mini-block",
                    format!(
                        "final generic offset {previous} does not equal the {}-byte value buffer",
                        values.len()
                    ),
                ));
            }
            if range != (0..num_values) {
                let start = range.start as usize;
                let end = range.end as usize;
                let sub_first = typed[start];
                let sub_last = typed[end];
                let rebased: Vec<u64> = typed[start..=end]
                    .iter()
                    .map(|&off| off - sub_first)
                    .collect();
                drop(typed);
                return Ok(DataBlock::VariableWidth(VariableWidthBlock {
                    data: values
                        .slice_with_length(sub_first as usize, (sub_last - sub_first) as usize),
                    offsets: LanceBuffer::reinterpret_vec(rebased),
                    bits_per_offset,
                    num_values: range.end - range.start,
                    block_info: BlockInfo::new(),
                }));
            }
        }
        _ => unreachable!("generic offset width was validated during decoder construction"),
    }

    Ok(DataBlock::VariableWidth(VariableWidthBlock {
        data: values,
        offsets: offsets.data,
        bits_per_offset,
        num_values,
        block_info: BlockInfo::new(),
    }))
}

/// Cold path: pinpoint why the chunk-relative offsets of a binary mini-block
/// chunk failed validation.
fn chunk_offset_violation_error<T: Copy + Into<u64>>(offsets: &[T], chunk_len: usize) -> Error {
    let mut previous: u64 = offsets[0].into();
    for (position, &offset) in offsets.iter().enumerate().skip(1) {
        let offset: u64 = offset.into();
        if offset < previous {
            return Error::corrupt_file_named(
                "binary mini-block",
                format!(
                    "value offset at position {position} decreases: {offset} < {previous} \
                     (chunk is {chunk_len} bytes)"
                ),
            );
        }
        previous = offset;
    }
    Error::corrupt_file_named(
        "binary mini-block",
        format!("value offset {previous} is out of bounds for a chunk of {chunk_len} bytes"),
    )
}

/// Read and validate chunk-relative offsets for a whole chunk or a decoded prefix.
pub(crate) fn checked_legacy_offsets<T: ArrowNativeType + Into<u64> + Ord>(
    data: &LanceBuffer,
    num_values: u64,
) -> Result<ScalarBuffer<T>> {
    let width = size_of::<T>();
    if !data.len().is_multiple_of(width) {
        return Err(Error::corrupt_file_named(
            "binary mini-block",
            format!(
                "chunk size {} is not a multiple of the {width}-byte offset width",
                data.len()
            ),
        ));
    }
    let count = usize::try_from(num_values)
        .ok()
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            Error::corrupt_file_named(
                "binary mini-block",
                format!("cannot decode {num_values} values from a single chunk"),
            )
        })?;
    if data.len() / width < count {
        return Err(Error::corrupt_file_named(
            "binary mini-block",
            format!(
                "chunk of {} bytes holds {} offsets but decoding {num_values} values requires {count}",
                data.len(),
                data.len() / width
            ),
        ));
    }
    let table_bytes = count * width;
    let offsets = data
        .slice_with_length(0, table_bytes)
        .borrow_to_typed_slice::<T>();
    let first: u64 = offsets[0].into();
    // A prefix read can leave other offsets between the prefix and the values.
    if first < table_bytes as u64 {
        return Err(Error::corrupt_file_named(
            "binary mini-block",
            format!(
                "value region starts at offset {first} which overlaps the {count} requested offsets ({table_bytes} bytes)"
            ),
        ));
    }
    let mut previous = offsets[0];
    let mut is_monotonic = true;
    for &offset in &offsets[1..] {
        is_monotonic &= previous <= offset;
        previous = offset;
    }
    let last: u64 = previous.into();
    if !is_monotonic || last > data.len() as u64 {
        return Err(chunk_offset_violation_error(&offsets, data.len()));
    }
    Ok(offsets)
}

impl BinaryMiniBlockDecompressor {
    /// Width evidence for a complete raw Flat32 chunk, including its alignment padding.
    pub(crate) fn observed_widths_fit(
        &self,
        data: &LanceBuffer,
        num_values: u64,
        limit: usize,
    ) -> Option<bool> {
        if !matches!(
            self.layout,
            BinaryMiniBlockLayout::Legacy {
                bits_per_offset: 32
            }
        ) || num_values == 0
        {
            return None;
        }
        let offsets = checked_legacy_offsets::<u32>(data, num_values).ok()?;
        if offsets[0] as usize != std::mem::size_of_val(offsets.as_ref())
            || data.len() - *offsets.last()? as usize
                >= crate::encodings::logical::primitive::MINIBLOCK_ALIGNMENT
        {
            return None;
        }
        Some(
            offsets
                .windows(2)
                .all(|pair| (pair[1] - pair[0]) as usize <= limit),
        )
    }
}

fn validate_binary_miniblock_ranges(
    ranges: &[std::ops::Range<u64>],
    num_values: u64,
) -> Result<()> {
    for range in ranges {
        if range.start > range.end || range.end > num_values {
            return Err(Error::corrupt_file_named(
                "binary mini-block",
                format!(
                    "selection {:?} exceeds {} values in binary mini-block chunk",
                    range, num_values
                ),
            ));
        }
    }
    Ok(())
}

fn checked_binary_range_totals<T: ArrowNativeType + Into<u64>>(
    offsets: &[T],
    ranges: &[std::ops::Range<u64>],
    max_offset: u64,
) -> Result<(u64, u64)> {
    let mut total_values = 0_u64;
    let mut total_bytes = 0_u64;
    for range in ranges {
        let start = usize::try_from(range.start).map_err(|_| {
            Error::corrupt_file_named("binary mini-block", "range start overflows usize")
        })?;
        let end = usize::try_from(range.end).map_err(|_| {
            Error::corrupt_file_named("binary mini-block", "range end overflows usize")
        })?;
        let len = range.end - range.start;
        let sub_first: u64 = offsets[start].into();
        let sub_last: u64 = offsets[end].into();
        let range_bytes = sub_last.checked_sub(sub_first).ok_or_else(|| {
            Error::corrupt_file_named("binary mini-block", "non-monotonic binary offset range")
        })?;
        if range_bytes > max_offset {
            return Err(Error::corrupt_file_named(
                "binary mini-block",
                format!(
                    "selected value range {sub_first}..{sub_last} exceeds max offset {max_offset}"
                ),
            ));
        }
        total_values = total_values.checked_add(len).ok_or_else(|| {
            Error::corrupt_file_named("binary mini-block", "selected value count overflow")
        })?;
        total_bytes = total_bytes
            .checked_add(range_bytes)
            .filter(|&bytes| bytes <= max_offset)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "selected binary payload exceeds max offset {max_offset}"
                ))
            })?;
    }
    usize::try_from(total_bytes)
        .map_err(|_| Error::invalid_input("selected binary payload exceeds usize"))?;
    usize::try_from(total_values)
        .map_err(|_| Error::invalid_input("selected binary value count exceeds usize"))?;
    Ok((total_values, total_bytes))
}

fn append_binary_ranges<T: ArrowNativeType + Into<u64>>(
    data: &[u8],
    offsets: &[T],
    ranges: &[std::ops::Range<u64>],
    max_offset: u64,
    out_data: &mut Vec<u8>,
    out_offsets: &mut Vec<T>,
) -> Result<()> {
    let base_u64 = out_offsets
        .last()
        .copied()
        .ok_or_else(|| {
            Error::invalid_input(
                "Destination offsets must contain an initial base offset".to_string(),
            )
        })?
        .into();
    if base_u64 != out_data.len() as u64 {
        return Err(Error::invalid_input(format!(
            "Destination base offset {base_u64} does not match output data length {}",
            out_data.len()
        )));
    }
    let (total_values, total_bytes) = checked_binary_range_totals(offsets, ranges, max_offset)?;
    let final_offset = base_u64
        .checked_add(total_bytes)
        .filter(|&end| end <= max_offset)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "variable-width output exceeds max offset {max_offset}"
            ))
        })?;
    usize::try_from(final_offset)
        .map_err(|_| Error::invalid_input("variable-width output exceeds usize"))?;
    out_data.try_reserve(total_bytes as usize).map_err(|err| {
        Error::invalid_input(format!(
            "Cannot reserve {total_bytes} variable-width payload bytes: {err}"
        ))
    })?;
    out_offsets
        .try_reserve(total_values as usize)
        .map_err(|err| {
            Error::invalid_input(format!(
                "Cannot reserve {total_values} variable-width offsets: {err}"
            ))
        })?;
    let mut running_base = base_u64;
    for range in ranges {
        let start = range.start as usize;
        let end = range.end as usize;
        if start == end {
            continue;
        }
        let sub_first: u64 = offsets[start].into();
        let sub_last: u64 = offsets[end].into();
        let len = sub_last - sub_first;
        out_data.extend_from_slice(&data[sub_first as usize..sub_last as usize]);
        out_offsets.extend(offsets[start + 1..=end].iter().map(|&offset| {
            let delta = offset.into() - sub_first;
            T::usize_as((running_base + delta) as usize)
        }));
        running_base += len;
    }
    Ok(())
}

fn append_selected_spans_and_offsets<T: ArrowNativeType + Into<u64>>(
    data: &[u8],
    spans: &[std::ops::Range<usize>],
    src_offsets: &[T],
    total_bytes: u64,
    max_offset: u64,
    out_data: &mut Vec<u8>,
    out_offsets: &mut Vec<T>,
) -> Result<()> {
    let base_u64 = out_offsets
        .last()
        .copied()
        .ok_or_else(|| {
            Error::invalid_input(
                "Destination offsets must contain an initial base offset".to_string(),
            )
        })?
        .into();
    if base_u64 != out_data.len() as u64 {
        return Err(Error::invalid_input(format!(
            "Destination base offset {base_u64} does not match output data length {}",
            out_data.len()
        )));
    }
    let mut prev = 0_u64;
    for (idx, &off) in src_offsets.iter().enumerate() {
        let off_u64 = off.into();
        if (idx == 0 && off_u64 != 0) || off_u64 < prev || off_u64 > total_bytes {
            return Err(Error::corrupt_file_named(
                "binary mini-block",
                format!("invalid selected offset {off_u64} at position {idx}"),
            ));
        }
        prev = off_u64;
    }
    if prev != total_bytes {
        return Err(Error::corrupt_file_named(
            "binary mini-block",
            format!("final selected offset {prev} does not match span total {total_bytes}"),
        ));
    }
    let final_offset = base_u64
        .checked_add(total_bytes)
        .filter(|&end| end <= max_offset)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "variable-width output exceeds max offset {max_offset}"
            ))
        })?;
    usize::try_from(final_offset)
        .map_err(|_| Error::invalid_input("variable-width output exceeds usize"))?;
    let total_values = src_offsets.len().saturating_sub(1);
    out_data.try_reserve(total_bytes as usize).map_err(|err| {
        Error::invalid_input(format!(
            "Cannot reserve {total_bytes} variable-width payload bytes: {err}"
        ))
    })?;
    out_offsets.try_reserve(total_values).map_err(|err| {
        Error::invalid_input(format!(
            "Cannot reserve {total_values} variable-width offsets: {err}"
        ))
    })?;
    for span in spans {
        out_data.extend_from_slice(&data[span.start..span.end]);
    }
    out_offsets.extend(
        src_offsets[1..]
            .iter()
            .map(|&off| T::usize_as((base_u64 + off.into()) as usize)),
    );
    Ok(())
}

pub(crate) fn append_selected_variable_ranges(
    selected: &SelectedVariableRanges,
    out_data: &mut Vec<u8>,
    out_offsets: &mut VariableWidthOffsets,
) -> Result<()> {
    let total_bytes: u64 = selected.spans.iter().try_fold(0_u64, |acc, span| {
        let span_len = span.end.checked_sub(span.start).ok_or_else(|| {
            Error::corrupt_file_named("binary mini-block", "reversed selected payload span")
        })?;
        if span.end > selected.data.len() {
            return Err(Error::corrupt_file_named(
                "binary mini-block",
                format!(
                    "selected span {:?} exceeds {}-byte source buffer",
                    span,
                    selected.data.len()
                ),
            ));
        }
        acc.checked_add(span_len as u64)
            .ok_or_else(|| Error::invalid_input("selected binary payload exceeds u64".to_string()))
    })?;
    let offset_bytes = usize::from(selected.bits_per_offset / 8);
    if !matches!(selected.bits_per_offset, 32 | 64) {
        return Err(Error::invalid_input(format!(
            "Unsupported selected variable-width offset width {}",
            selected.bits_per_offset
        )));
    }
    let expected_offset_bytes = usize::try_from(selected.num_values)
        .ok()
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_mul(offset_bytes))
        .ok_or_else(|| Error::corrupt_file_named("binary mini-block", "offset size overflow"))?;
    if selected.offsets.len() != expected_offset_bytes {
        return Err(Error::corrupt_file_named(
            "binary mini-block",
            format!(
                "selected offsets length {} does not match expected {expected_offset_bytes}",
                selected.offsets.len()
            ),
        ));
    }
    match (selected.bits_per_offset, out_offsets) {
        (32, VariableWidthOffsets::U32(dst_offsets)) => {
            let src_offsets = selected.offsets.borrow_to_typed_slice::<u32>();
            append_selected_spans_and_offsets(
                selected.data.as_ref(),
                &selected.spans,
                src_offsets.as_ref(),
                total_bytes,
                i32::MAX as u64,
                out_data,
                dst_offsets,
            )
        }
        (64, VariableWidthOffsets::U64(dst_offsets)) => {
            let src_offsets = selected.offsets.borrow_to_typed_slice::<u64>();
            append_selected_spans_and_offsets(
                selected.data.as_ref(),
                &selected.spans,
                src_offsets.as_ref(),
                total_bytes,
                i64::MAX as u64,
                out_data,
                dst_offsets,
            )
        }
        (bits, _) => Err(Error::invalid_input(format!(
            "Destination offsets do not match selected variable-width {bits}-bit offsets"
        ))),
    }
}

fn select_binary_ranges<T: ArrowNativeType + Into<u64>>(
    data: &LanceBuffer,
    offsets: &[T],
    ranges: &[std::ops::Range<u64>],
    bits_per_offset: u8,
    max_offset: u64,
) -> Result<(u64, SelectedVariableRanges)> {
    let (total_values, total_bytes) = checked_binary_range_totals(offsets, ranges, max_offset)?;
    let offset_count = (total_values as usize)
        .checked_add(1)
        .ok_or_else(|| Error::invalid_input("selected binary offset count overflow"))?;
    let mut out_offsets = Vec::new();
    out_offsets.try_reserve_exact(offset_count).map_err(|err| {
        Error::invalid_input(format!(
            "Cannot reserve {offset_count} selected binary offsets: {err}"
        ))
    })?;
    out_offsets.push(T::default());

    let mut spans: Vec<std::ops::Range<usize>> = Vec::with_capacity(ranges.len());
    let mut running_base = 0_u64;
    for range in ranges {
        let start = range.start as usize;
        let end = range.end as usize;
        if start == end {
            continue;
        }
        let sub_first: u64 = offsets[start].into();
        let sub_last: u64 = offsets[end].into();
        let len = sub_last - sub_first;
        let span_start = sub_first as usize;
        let span_end = sub_last as usize;
        if span_start < span_end {
            if let Some(prev) = spans.last_mut()
                && prev.end == span_start
            {
                prev.end = span_end;
            } else {
                spans.push(span_start..span_end);
            }
        }
        out_offsets.extend(offsets[start + 1..=end].iter().map(|&offset| {
            let delta = offset.into() - sub_first;
            T::usize_as((running_base + delta) as usize)
        }));
        running_base += len;
    }
    debug_assert_eq!(running_base, total_bytes);

    let sliced_data = if spans.is_empty() {
        LanceBuffer::empty()
    } else {
        let min_start = spans.iter().map(|s| s.start).min().unwrap();
        let max_end = spans.iter().map(|s| s.end).max().unwrap();
        if min_start > 0 {
            for span in &mut spans {
                span.start -= min_start;
                span.end -= min_start;
            }
        }
        data.slice_with_length(min_start, max_end - min_start)
    };

    Ok((
        total_bytes,
        SelectedVariableRanges {
            data: sliced_data,
            offsets: LanceBuffer::reinterpret_vec(out_offsets),
            spans,
            bits_per_offset,
            num_values: total_values,
        },
    ))
}

impl MiniBlockDecompressor for BinaryMiniBlockDecompressor {
    fn interleaved_binary_offset_bits(&self) -> Option<u8> {
        match self.layout {
            BinaryMiniBlockLayout::Legacy { bits_per_offset } => Some(bits_per_offset),
            BinaryMiniBlockLayout::Generic { .. } => None,
        }
    }

    fn supports_variable_range_plan(&self) -> bool {
        true
    }

    fn plan_variable_ranges(
        &self,
        chunk_buffers: &[LanceBuffer],
        num_values: u64,
        ranges: &[std::ops::Range<u64>],
    ) -> Option<(u8, u64, Option<SelectedVariableRanges>)> {
        validate_binary_miniblock_ranges(ranges, num_values).ok()?;
        match &self.layout {
            BinaryMiniBlockLayout::Legacy { bits_per_offset } => {
                if chunk_buffers.len() != 1 {
                    return None;
                }
                let data = &chunk_buffers[0];
                let total_bytes = match bits_per_offset {
                    32 => {
                        let offsets = checked_legacy_offsets::<u32>(data, num_values).ok()?;
                        checked_binary_range_totals(offsets.as_ref(), ranges, i32::MAX as u64)
                            .ok()?
                            .1
                    }
                    64 => {
                        let offsets = checked_legacy_offsets::<u64>(data, num_values).ok()?;
                        checked_binary_range_totals(offsets.as_ref(), ranges, i64::MAX as u64)
                            .ok()?
                            .1
                    }
                    _ => return None,
                };
                Some((*bits_per_offset, total_bytes, None))
            }
            BinaryMiniBlockLayout::Generic {
                bits_per_offset,
                offsets,
                offsets_have_payload,
            } => {
                let DataBlock::VariableWidth(block) = decode_generic_binary_miniblock_range(
                    *bits_per_offset,
                    offsets.as_ref(),
                    *offsets_have_payload,
                    chunk_buffers.to_vec(),
                    num_values,
                    0..num_values,
                )
                .ok()?
                else {
                    return None;
                };
                // Keep only the selected rebased offsets and zero-copy payload spans so
                // the full decoded offset table is dropped immediately with zero payload copy.
                let (total_bytes, selected) = match bits_per_offset {
                    32 => {
                        let offsets = block.offsets.borrow_to_typed_slice::<u32>();
                        select_binary_ranges(
                            &block.data,
                            offsets.as_ref(),
                            ranges,
                            32,
                            i32::MAX as u64,
                        )
                        .ok()?
                    }
                    64 => {
                        let offsets = block.offsets.borrow_to_typed_slice::<u64>();
                        select_binary_ranges(
                            &block.data,
                            offsets.as_ref(),
                            ranges,
                            64,
                            i64::MAX as u64,
                        )
                        .ok()?
                    }
                    _ => return None,
                };
                Some((*bits_per_offset, total_bytes, Some(selected)))
            }
        }
    }

    fn decompress_ranges_into(
        &self,
        chunk_buffers: Vec<LanceBuffer>,
        num_values: u64,
        ranges: &[std::ops::Range<u64>],
        out_data: &mut Vec<u8>,
        out_offsets: &mut VariableWidthOffsets,
    ) -> Result<()> {
        let bits_per_offset = match &self.layout {
            BinaryMiniBlockLayout::Legacy { bits_per_offset }
            | BinaryMiniBlockLayout::Generic {
                bits_per_offset, ..
            } => *bits_per_offset,
        };
        match (bits_per_offset, &*out_offsets) {
            (32, VariableWidthOffsets::U32(_)) | (64, VariableWidthOffsets::U64(_)) => {}
            _ => {
                return Err(Error::invalid_input(format!(
                    "Destination offsets do not match binary mini-block's {bits_per_offset}-bit offsets"
                )));
            }
        }
        validate_binary_miniblock_ranges(ranges, num_values)?;
        match &self.layout {
            BinaryMiniBlockLayout::Legacy { bits_per_offset } => {
                if chunk_buffers.len() != 1 {
                    return Err(Error::corrupt_file_named(
                        "binary mini-block",
                        format!(
                            "legacy chunk has {} buffers, expected 1",
                            chunk_buffers.len()
                        ),
                    ));
                }
                let data = chunk_buffers
                    .into_iter()
                    .next()
                    .expect("buffer count was checked");
                match (bits_per_offset, out_offsets) {
                    (32, VariableWidthOffsets::U32(dst_offsets)) => {
                        let offsets = checked_legacy_offsets::<u32>(&data, num_values)?;
                        append_binary_ranges(
                            data.as_ref(),
                            offsets.as_ref(),
                            ranges,
                            i32::MAX as u64,
                            out_data,
                            dst_offsets,
                        )
                    }
                    (64, VariableWidthOffsets::U64(dst_offsets)) => {
                        let offsets = checked_legacy_offsets::<u64>(&data, num_values)?;
                        append_binary_ranges(
                            data.as_ref(),
                            offsets.as_ref(),
                            ranges,
                            i64::MAX as u64,
                            out_data,
                            dst_offsets,
                        )
                    }
                    _ => unreachable!("offset variant was checked"),
                }
            }
            BinaryMiniBlockLayout::Generic {
                bits_per_offset,
                offsets,
                offsets_have_payload,
            } => {
                let decoded = decode_generic_binary_miniblock_range(
                    *bits_per_offset,
                    offsets.as_ref(),
                    *offsets_have_payload,
                    chunk_buffers,
                    num_values,
                    0..num_values,
                )?;
                let DataBlock::VariableWidth(block) = decoded else {
                    return Err(Error::corrupt_file_named(
                        "binary mini-block",
                        "generic binary mini-block did not decode to variable-width block",
                    ));
                };
                match (block.bits_per_offset, out_offsets) {
                    (32, VariableWidthOffsets::U32(dst_offsets)) => {
                        let src_offsets = block.offsets.borrow_to_typed_slice::<u32>();
                        append_binary_ranges(
                            block.data.as_ref(),
                            src_offsets.as_ref(),
                            ranges,
                            i32::MAX as u64,
                            out_data,
                            dst_offsets,
                        )
                    }
                    (64, VariableWidthOffsets::U64(dst_offsets)) => {
                        let src_offsets = block.offsets.borrow_to_typed_slice::<u64>();
                        append_binary_ranges(
                            block.data.as_ref(),
                            src_offsets.as_ref(),
                            ranges,
                            i64::MAX as u64,
                            out_data,
                            dst_offsets,
                        )
                    }
                    _ => unreachable!("offset variant was checked"),
                }
            }
        }
    }

    fn num_buffers(&self) -> usize {
        match self.layout {
            BinaryMiniBlockLayout::Legacy { .. } => 1,
            BinaryMiniBlockLayout::Generic {
                offsets_have_payload,
                ..
            } => 1 + usize::from(offsets_have_payload),
        }
    }

    fn decoded_bytes_from_chunk(
        &self,
        chunk_buffers: &[LanceBuffer],
        offset_in_chunk: u64,
        num_rows: u64,
    ) -> Option<u64> {
        let BinaryMiniBlockLayout::Legacy { bits_per_offset } = &self.layout else {
            // Generic offsets are stored in a separate, possibly compressed buffer. Without
            // decoding that buffer there is no reliable value-range bound.
            return None;
        };
        let bits_per_offset = *bits_per_offset;
        if chunk_buffers.len() != 1 || !matches!(bits_per_offset, 32 | 64) {
            return None;
        }

        let data = &chunk_buffers[0];
        let bytes_per_offset = usize::from(bits_per_offset / 8);
        if !data.len().is_multiple_of(bytes_per_offset) {
            return None;
        }
        let start = usize::try_from(offset_in_chunk).ok()?;
        let end = start.checked_add(usize::try_from(num_rows).ok()?)?;
        let needed = end.checked_add(1)?.checked_mul(bytes_per_offset)?;
        if data.len() < needed {
            return None;
        }

        let data_bytes = match bits_per_offset {
            32 => {
                let offsets = data.borrow_to_typed_slice::<u32>();
                let offsets = offsets.as_ref();
                u64::from(offsets.get(end)?.checked_sub(*offsets.get(start)?)?)
            }
            64 => {
                let offsets = data.borrow_to_typed_slice::<u64>();
                let offsets = offsets.as_ref();
                offsets.get(end)?.checked_sub(*offsets.get(start)?)?
            }
            _ => return None,
        };
        let offset_bytes = u64::try_from(end.checked_sub(start)?.checked_add(1)?)
            .ok()?
            .checked_mul(bytes_per_offset as u64)?;
        data_bytes.checked_add(offset_bytes)
    }

    fn decoded_bytes_from_range(
        &self,
        chunk_buffers: &[LanceBuffer],
        num_values: u64,
        range: std::ops::Range<u64>,
    ) -> Option<u64> {
        let num_rows = range.end.checked_sub(range.start)?;
        if range.end > num_values {
            return None;
        }
        let BinaryMiniBlockLayout::Generic {
            bits_per_offset,
            offsets,
            offsets_have_payload,
        } = &self.layout
        else {
            return self.decoded_bytes_from_chunk(chunk_buffers, range.start, num_rows);
        };
        let offset_bytes = num_rows
            .checked_add(1)?
            .checked_mul(u64::from(bits_per_offset / 8))?;
        // The full range materializes and validates only offsets. Value bytes remain
        // shared with the input, and no selected offset array needs to be allocated.
        let decoded = decode_generic_binary_miniblock_range(
            *bits_per_offset,
            offsets.as_ref(),
            *offsets_have_payload,
            chunk_buffers.to_vec(),
            num_values,
            0..num_values,
        )
        .ok()?;
        let block = decoded.as_variable_width_ref()?;
        let start = usize::try_from(range.start).ok()?;
        let end = usize::try_from(range.end).ok()?;
        let value_bytes = match bits_per_offset {
            32 => {
                let offsets = block.offsets.borrow_to_typed_slice::<u32>();
                u64::from(offsets.get(end)?.checked_sub(*offsets.get(start)?)?)
            }
            64 => {
                let offsets = block.offsets.borrow_to_typed_slice::<u64>();
                offsets.get(end)?.checked_sub(*offsets.get(start)?)?
            }
            _ => return None,
        };
        value_bytes.checked_add(offset_bytes)
    }

    fn stored_chunk_allocation_overhead(&self, num_values: u64) -> Option<u64> {
        match &self.layout {
            BinaryMiniBlockLayout::Generic {
                bits_per_offset, ..
            } => num_values
                .checked_add(1)?
                .checked_mul(u64::from(bits_per_offset / 8)),
            BinaryMiniBlockLayout::Legacy { .. } => Some(0),
        }
    }

    fn decoded_bytes_from_buffer_sizes(
        &self,
        buffer_sizes: &[u64],
        offset_in_chunk: u64,
        num_rows: u64,
    ) -> Option<u64> {
        let BinaryMiniBlockLayout::Legacy { bits_per_offset } = &self.layout else {
            // Generic offset buffers may expand independently of the value buffer.
            return None;
        };
        let [size] = buffer_sizes else {
            return None;
        };
        let bytes_per_offset = u64::from(bits_per_offset / 8);
        let end = offset_in_chunk.checked_add(num_rows)?;
        let offset_bytes = end.checked_add(1)?.checked_mul(bytes_per_offset)?;
        if !size.is_multiple_of(bytes_per_offset) || *size < offset_bytes {
            return None;
        }
        // The single buffer contains both the full offset table and the values.
        // Its length bounds any selected range, including the output offsets.
        Some(*size)
    }

    // decompress a MiniBlock of binary data, the num_values must be less than or equal
    // to the number of values this MiniBlock has, BinaryMiniBlock doesn't store `the number of values`
    // it has so assertion can not be done here and the caller of `decompress` must ensure
    // `num_values` <= number of values in the chunk.
    //
    // The chunk-relative value offsets at the front of the chunk come straight
    // from the file and are used to slice the chunk buffer, so corrupt values
    // must surface as a typed error instead of a panic or an out-of-bounds
    // read.  The monotonicity check rides along the existing rebase loop (the
    // `&=` accumulation keeps it branchless) so validation adds no extra pass.
    fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        self.decompress_range(data, num_values, 0..num_values)
    }

    fn decompress_range(
        &self,
        data: Vec<LanceBuffer>,
        num_values: u64,
        range: std::ops::Range<u64>,
    ) -> Result<DataBlock> {
        if range.start > range.end || range.end > num_values {
            return Err(Error::corrupt_file_named(
                "binary mini-block",
                format!(
                    "selection {:?} exceeds {} values in binary mini-block chunk",
                    range, num_values
                ),
            ));
        }
        let bits_per_offset = match &self.layout {
            BinaryMiniBlockLayout::Legacy { bits_per_offset } => *bits_per_offset,
            BinaryMiniBlockLayout::Generic {
                bits_per_offset,
                offsets,
                offsets_have_payload,
            } => {
                return decode_generic_binary_miniblock_range(
                    *bits_per_offset,
                    offsets.as_ref(),
                    *offsets_have_payload,
                    data,
                    num_values,
                    range,
                );
            }
        };
        if data.len() != 1 {
            return Err(Error::corrupt_file_named(
                "binary mini-block",
                format!("legacy chunk has {} buffers, expected 1", data.len()),
            ));
        }
        let data = data.into_iter().next().expect("buffer count was checked");

        let sel_start = range.start as usize;
        let sel_end = range.end as usize;
        let selected_values = range.end - range.start;

        if bits_per_offset == 64 {
            let offsets_buffer = checked_legacy_offsets::<u64>(&data, num_values)?;
            let offsets = offsets_buffer.as_ref();
            let sub_first = offsets[sel_start];
            let sub_last = offsets[sel_end];
            if sub_last - sub_first > i64::MAX as u64 {
                return Err(Error::corrupt_file_named(
                    "binary mini-block",
                    format!(
                        "selected value range {}..{} exceeds i64::MAX bytes",
                        sub_first, sub_last
                    ),
                ));
            }
            let result_offsets: Vec<u64> = offsets[sel_start..=sel_end]
                .iter()
                .map(|&offset| offset - sub_first)
                .collect();
            drop(offsets_buffer);

            Ok(DataBlock::VariableWidth(VariableWidthBlock {
                data: data.slice_with_length(sub_first as usize, (sub_last - sub_first) as usize),
                offsets: LanceBuffer::reinterpret_vec(result_offsets),
                bits_per_offset: 64,
                num_values: selected_values,
                block_info: BlockInfo::new(),
            }))
        } else {
            let offsets_buffer = checked_legacy_offsets::<u32>(&data, num_values)?;
            let offsets = offsets_buffer.as_ref();
            let sub_first = offsets[sel_start];
            let sub_last = offsets[sel_end];
            if sub_last - sub_first > i32::MAX as u32 {
                return Err(Error::corrupt_file_named(
                    "binary mini-block",
                    format!(
                        "selected value range {}..{} exceeds i32::MAX bytes",
                        sub_first, sub_last
                    ),
                ));
            }
            let result_offsets: Vec<u32> = offsets[sel_start..=sel_end]
                .iter()
                .map(|&offset| offset - sub_first)
                .collect();
            drop(offsets_buffer);

            Ok(DataBlock::VariableWidth(VariableWidthBlock {
                data: data.slice_with_length(sub_first as usize, (sub_last - sub_first) as usize),
                offsets: LanceBuffer::reinterpret_vec(result_offsets),
                bits_per_offset: 32,
                num_values: selected_values,
                block_info: BlockInfo::new(),
            }))
        }
    }
}

/// Most basic encoding for variable-width data which does no compression at all
/// The DataBlock memory layout looks like below:
///
/// | bits_per_offset           | bytes_start_offset        | offsets data | bytes data |
/// | ------------------------- | ------------------------- | ------------ | ---------- |
/// | <bits_per_offset>/8 bytes | <bits_per_offset>/8 bytes | offsets_len  | data_len   |
///
/// It's used in VariableEncoder and BinaryBlockDecompressor
///
#[derive(Debug, Default)]
pub struct VariableEncoder {}

impl BlockCompressor for VariableEncoder {
    fn compress(&self, mut data: DataBlock) -> Result<(Option<LanceBuffer>, CompressiveEncoding)> {
        let bits_per_offset = match &data {
            DataBlock::VariableWidth(data) => data.bits_per_offset,
            _ => {
                return Err(Error::invalid_input(
                    "BinaryBlockEncoder requires a variable-width block",
                ));
            }
        };
        match data {
            DataBlock::VariableWidth(ref mut variable_width_data) => {
                match variable_width_data.bits_per_offset {
                    32 => {
                        let offsets = variable_width_data.offsets.borrow_to_typed_slice::<u32>();
                        let offsets = offsets.as_ref();
                        // The first 4 bytes store the bits per offset, the next 4 bytes store the start
                        // offset of the bytes data, then offsets data, then bytes data.
                        let bytes_start_offset = 4 + 4 + std::mem::size_of_val(offsets) as u32;

                        let output_total_bytes =
                            bytes_start_offset as usize + variable_width_data.data.len();
                        let mut output: Vec<u8> = Vec::with_capacity(output_total_bytes);

                        // Store bit_per_offset info
                        output.extend_from_slice(&(32_u32).to_le_bytes());

                        // store `bytes_start_offset` in the next 4 bytes of output buffer
                        output.extend_from_slice(&(bytes_start_offset).to_le_bytes());

                        // store offsets
                        output.extend_from_slice(&variable_width_data.offsets);

                        // store bytes
                        output.extend_from_slice(&variable_width_data.data);
                        Ok(LanceBuffer::from(output))
                    }
                    64 => {
                        let offsets = variable_width_data.offsets.borrow_to_typed_slice::<u64>();
                        let offsets = offsets.as_ref();
                        // The first 8 bytes store the bits per offset, the next 8 bytes store the start
                        // offset of the bytes data, then offsets data, then bytes data.
                        let bytes_start_offset = 8 + 8 + std::mem::size_of_val(offsets) as u64;

                        let output_total_bytes =
                            bytes_start_offset as usize + variable_width_data.data.len();
                        let mut output: Vec<u8> = Vec::with_capacity(output_total_bytes);

                        // Store bit_per_offset info
                        output.extend_from_slice(&(64_u64).to_le_bytes());

                        // store `bytes_start_offset` in the next 8 bytes of output buffer
                        output.extend_from_slice(&(bytes_start_offset).to_le_bytes());

                        // store offsets
                        output.extend_from_slice(&variable_width_data.offsets);

                        // store bytes
                        output.extend_from_slice(&variable_width_data.data);
                        Ok(LanceBuffer::from(output))
                    }
                    _ => Err(Error::invalid_input(format!(
                        "BinaryBlockEncoder does not support {}-bit offsets",
                        variable_width_data.bits_per_offset
                    ))),
                }
            }
            _ => unreachable!("variable-width input was validated above"),
        }
        .map(|payload| {
            (
                Some(payload),
                EncodingUtils::variable(EncodingUtils::flat(bits_per_offset as u64)),
            )
        })
    }
}

impl PerValueCompressor for VariableEncoder {
    fn compress(&self, data: DataBlock) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let DataBlock::VariableWidth(variable) = data else {
            panic!("BinaryPerValueCompressor can only work with Variable Width DataBlock.");
        };

        let encoding =
            EncodingUtils::variable(EncodingUtils::flat(variable.bits_per_offset as u64));
        Ok((PerValueDataBlock::Variable(variable), encoding))
    }
}

#[derive(Debug, Default)]
pub struct VariableDecoder {}

impl VariablePerValueDecompressor for VariableDecoder {
    fn decompress(&self, data: VariableWidthBlock) -> Result<DataBlock> {
        Ok(DataBlock::VariableWidth(data))
    }

    fn appended_size(&self, data: &[u8], offsets_bytes: &[u8], bits_per_offset: u8) -> Option<u64> {
        match bits_per_offset {
            32 => {
                if offsets_bytes.len() < 4 || !offsets_bytes.len().is_multiple_of(4) {
                    return None;
                }
                let first = i32::from_le_bytes(offsets_bytes[..4].try_into().ok()?);
                let last =
                    i32::from_le_bytes(offsets_bytes[offsets_bytes.len() - 4..].try_into().ok()?);
                if first != 0 || last < 0 || (last as usize) > data.len() {
                    return None;
                }
                Some(last as u64)
            }
            64 => {
                if offsets_bytes.len() < 8 || !offsets_bytes.len().is_multiple_of(8) {
                    return None;
                }
                let first = i64::from_le_bytes(offsets_bytes[..8].try_into().ok()?);
                let last =
                    i64::from_le_bytes(offsets_bytes[offsets_bytes.len() - 8..].try_into().ok()?);
                let end = usize::try_from(last).ok()?;
                if first != 0 || last < 0 || end > data.len() {
                    return None;
                }
                Some(last as u64)
            }
            _ => None,
        }
    }

    fn decompress_into(
        &self,
        data: VariableWidthBlock,
        out_data: &mut Vec<u8>,
        out_offsets: &mut VariableWidthOffsets,
    ) -> Result<()> {
        let num_values = usize::try_from(data.num_values).map_err(|_| {
            Error::corrupt_file_named(
                "variable_width",
                "variable-width value count overflows usize",
            )
        })?;
        match (data.bits_per_offset, out_offsets) {
            (32, VariableWidthOffsets::U32(offsets)) => {
                let required_bytes = (num_values + 1)
                    .checked_mul(std::mem::size_of::<i32>())
                    .ok_or_else(|| {
                        Error::corrupt_file_named(
                            "variable_width",
                            "32-bit offsets byte size overflows",
                        )
                    })?;
                if data.offsets.len() < required_bytes {
                    return Err(Error::corrupt_file_named(
                        "variable_width",
                        format!(
                            "32-bit offsets buffer holds {} bytes, expected at least {required_bytes}",
                            data.offsets.len()
                        ),
                    ));
                }
                let base = u32::try_from(out_data.len()).map_err(|_| {
                    Error::invalid_input("Variable-width output exceeds 32-bit offset capacity")
                })?;
                let src = data
                    .offsets
                    .slice_with_length(0, required_bytes)
                    .borrow_to_typed_slice::<i32>();
                if src[0] != 0 {
                    return Err(Error::corrupt_file_named(
                        "variable_width",
                        format!("expected initial offset 0, got {}", src[0]),
                    ));
                }
                let mut prev = 0_i32;
                for &off in &src[1..] {
                    if off < prev {
                        return Err(Error::corrupt_file_named(
                            "variable_width",
                            format!("non-monotonic 32-bit offset {off} after {prev}"),
                        ));
                    }
                    prev = off;
                    let rebased = base.checked_add(off as u32).ok_or_else(|| {
                        Error::invalid_input("Variable-width output exceeds 32-bit offset capacity")
                    })?;
                    offsets.push(rebased);
                }
                let payload_len = prev as usize;
                if payload_len > data.data.len() {
                    return Err(Error::corrupt_file_named(
                        "variable_width",
                        format!(
                            "final offset {payload_len} exceeds data buffer length {}",
                            data.data.len()
                        ),
                    ));
                }
                out_data.extend_from_slice(&data.data[..payload_len]);
                Ok(())
            }
            (64, VariableWidthOffsets::U64(offsets)) => {
                let required_bytes = (num_values + 1)
                    .checked_mul(std::mem::size_of::<i64>())
                    .ok_or_else(|| {
                        Error::corrupt_file_named(
                            "variable_width",
                            "64-bit offsets byte size overflows",
                        )
                    })?;
                if data.offsets.len() < required_bytes {
                    return Err(Error::corrupt_file_named(
                        "variable_width",
                        format!(
                            "64-bit offsets buffer holds {} bytes, expected at least {required_bytes}",
                            data.offsets.len()
                        ),
                    ));
                }
                let base = out_data.len() as u64;
                let src = data
                    .offsets
                    .slice_with_length(0, required_bytes)
                    .borrow_to_typed_slice::<i64>();
                if src[0] != 0 {
                    return Err(Error::corrupt_file_named(
                        "variable_width",
                        format!("expected initial offset 0, got {}", src[0]),
                    ));
                }
                let mut prev = 0_i64;
                for &off in &src[1..] {
                    if off < prev {
                        return Err(Error::corrupt_file_named(
                            "variable_width",
                            format!("non-monotonic 64-bit offset {off} after {prev}"),
                        ));
                    }
                    prev = off;
                    let rebased = base.checked_add(off as u64).ok_or_else(|| {
                        Error::invalid_input("Variable-width output exceeds 64-bit offset capacity")
                    })?;
                    offsets.push(rebased);
                }
                let payload_len = usize::try_from(prev).map_err(|_| {
                    Error::corrupt_file_named("variable_width", "64-bit offset overflows usize")
                })?;
                if payload_len > data.data.len() {
                    return Err(Error::corrupt_file_named(
                        "variable_width",
                        format!(
                            "final offset {payload_len} exceeds data buffer length {}",
                            data.data.len()
                        ),
                    ));
                }
                out_data.extend_from_slice(&data.data[..payload_len]);
                Ok(())
            }
            (bits, _) => Err(Error::invalid_input(format!(
                "Destination offsets do not match the variable-width block's {bits}-bit offsets"
            ))),
        }
    }

    fn decompressed_size(
        &self,
        data: &[u8],
        _offsets_bytes: &[u8],
        _bits_per_offset: u8,
    ) -> Option<u64> {
        u64::try_from(data.len()).ok()
    }
}

/// Lance 2.3 fixed-width per-value decompressor for `Variable { offsets: Range(0, L) }`.
///
/// Each value occupies exactly `L` raw payload bytes in the zipped buffer with no per-row length
/// prefix. Decoding verifies exact byte length, Arrow signed offset ceilings (`i32::MAX`/`i64::MAX`),
/// and per-slice UTF-8 boundaries when bound to `Utf8`/`LargeUtf8`.
#[derive(Debug, Clone)]
pub(crate) struct FixedLengthVariablePerValueDecompressor {
    bytes_per_value: u64,
    bits_per_value: u64,
    bits_per_offset: u8,
    validate_utf8: bool,
}

impl FixedLengthVariablePerValueDecompressor {
    pub(crate) fn try_new(
        variable: &metadata::Variable,
        data_type: Option<&DataType>,
    ) -> Result<Self> {
        let offsets = variable.offsets.as_ref().ok_or_else(|| {
            Error::invalid_input("Fixed-width per-value Variable encoding is missing offsets")
        })?;
        let Some(Compression::Range(range)) = offsets.compression.as_ref() else {
            return Err(Error::invalid_input(
                "Fixed-width per-value Variable encoding requires Range offsets",
            ));
        };
        if range.start != 0 || range.step == 0 {
            return Err(Error::invalid_input(format!(
                "Fixed-width per-value Variable Range offsets require start=0 and step>0, got start={} step={}",
                range.start, range.step
            )));
        }
        let bits_per_offset = match range.uncompressed_bits_per_value {
            32 => 32_u8,
            64 => 64_u8,
            other => {
                return Err(Error::invalid_input(format!(
                    "Fixed-width per-value Variable Range offsets must be 32 or 64-bit, got {other}"
                )));
            }
        };
        let bytes_per_value = range.step;
        let _ = usize::try_from(bytes_per_value).map_err(|_| {
            Error::invalid_input("Fixed-width per-value Variable step does not fit usize")
        })?;
        let bits_per_value = bytes_per_value.checked_mul(8).ok_or_else(|| {
            Error::invalid_input("Fixed-width per-value Variable bit width overflows u64")
        })?;

        let validate_utf8 = if let Some(dt) = data_type {
            match (dt, bits_per_offset) {
                (DataType::Utf8, 32) | (DataType::LargeUtf8, 64) => true,
                (DataType::Binary, 32) | (DataType::LargeBinary, 64) => false,
                _ => {
                    return Err(Error::invalid_input(format!(
                        "Fixed-width per-value Variable with {bits_per_offset}-bit offsets does not match field type {dt}"
                    )));
                }
            }
        } else {
            false
        };

        Ok(Self {
            bytes_per_value,
            bits_per_value,
            bits_per_offset,
            validate_utf8,
        })
    }
}

impl FixedPerValueDecompressor for FixedLengthVariablePerValueDecompressor {
    fn decompress(&self, data: FixedWidthDataBlock, num_values: u64) -> Result<DataBlock> {
        if data.bits_per_value != self.bits_per_value || data.num_values != num_values {
            return Err(Error::corrupt_file_named(
                "variable_range",
                format!(
                    "Fixed-length Variable block mismatch: got {} bits x {} values, expected {} bits x {} values",
                    data.bits_per_value, data.num_values, self.bits_per_value, num_values
                ),
            ));
        }

        let expected_bytes = num_values
            .checked_mul(self.bytes_per_value)
            .ok_or_else(|| {
                Error::corrupt_file_named(
                    "variable_range",
                    "Fixed-length Variable byte count overflows u64",
                )
            })?;
        let max_signed_offset = if self.bits_per_offset == 32 {
            i32::MAX as u64
        } else {
            i64::MAX as u64
        };
        if expected_bytes > max_signed_offset {
            return Err(Error::corrupt_file_named(
                "variable_range",
                format!(
                    "Fixed-length Variable payload ({expected_bytes} bytes) exceeds {}-bit signed Arrow offset limit",
                    self.bits_per_offset
                ),
            ));
        }
        let expected_usize = usize::try_from(expected_bytes).map_err(|_| {
            Error::corrupt_file_named(
                "variable_range",
                "Fixed-length Variable payload size does not fit usize",
            )
        })?;
        let offset_count = num_values.checked_add(1).ok_or_else(|| {
            Error::corrupt_file_named(
                "variable_range",
                "Fixed-length Variable offset count overflows u64",
            )
        })?;
        let _ = usize::try_from(offset_count).map_err(|_| {
            Error::corrupt_file_named(
                "variable_range",
                "Fixed-length Variable offset count does not fit usize",
            )
        })?;
        if data.data.len() != expected_usize {
            return Err(Error::corrupt_file_named(
                "variable_range",
                format!(
                    "Fixed-length Variable buffer holds {} bytes, expected {expected_usize}",
                    data.data.len()
                ),
            ));
        }

        let count = num_values as usize;
        if self.validate_utf8 && count > 0 {
            let step = self.bytes_per_value as usize;
            for (idx, slice) in data.data.as_ref().chunks_exact(step).enumerate() {
                std::str::from_utf8(slice).map_err(|err| {
                    Error::corrupt_file_named(
                        "variable_range",
                        format!("Invalid UTF-8 in fixed-length slice {idx}: {err}"),
                    )
                })?;
            }
        }

        let offsets = if self.bits_per_offset == 32 {
            let mut offs =
                try_vec_with_capacity::<u32>(offset_count, "Fixed-length Variable offsets")?;
            let step = self.bytes_per_value as u32;
            let mut acc = 0_u32;
            offs.push(0);
            for _ in 0..count {
                acc += step;
                offs.push(acc);
            }
            LanceBuffer::reinterpret_vec(offs)
        } else {
            let mut offs =
                try_vec_with_capacity::<u64>(offset_count, "Fixed-length Variable offsets")?;
            let step = self.bytes_per_value;
            let mut acc = 0_u64;
            offs.push(0);
            for _ in 0..count {
                acc += step;
                offs.push(acc);
            }
            LanceBuffer::reinterpret_vec(offs)
        };

        Ok(DataBlock::VariableWidth(VariableWidthBlock {
            data: data.data,
            bits_per_offset: self.bits_per_offset,
            offsets,
            num_values,
            block_info: BlockInfo::new(),
        }))
    }

    fn bits_per_value(&self) -> u64 {
        self.bits_per_value
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        let data_bytes = num_values.checked_mul(self.bytes_per_value)?;
        let offset_bytes = num_values
            .checked_add(1)?
            .checked_mul((self.bits_per_offset / 8) as u64)?;
        data_bytes.checked_add(offset_bytes)
    }
}

#[derive(Debug, Default)]
pub struct BinaryBlockDecompressor {}

impl BlockDecompressor for BinaryBlockDecompressor {
    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let data = require_block_payload(data, "Binary block")?;
        // In older (not quite stable) versions we stored the bits per offset as a single byte and then the num_values
        // as four bytes.  However, this led to alignment problems and was wasteful since we already store the num_values
        // in higher layers.
        //
        // In the standard scheme we use 4 bytes for the bits per offset and 4 bytes for the bytes_start_offset and we
        // rely on the passed in num_values to be correct.

        // This isn't perfect but it's probably good enough and the best I think we can do.  The bits per offset will
        // never be more than 255 and it's little endian so the last 3 bytes will always be 0.  These will be the least
        // significant 3 bytes of the number of values in the old scheme.  It's pretty unlikely these are all 0 (that would
        // mean there are at least 16M values in a single page) so we'll use this to determine if the old scheme is used.
        //
        // The header fields and the offsets themselves come straight from the file.
        // The structural checks below (all O(1)) reject blocks whose regions do not
        // line up; the offset *values* are validated later, by the mandatory layout
        // validation in `VariableWidthBlock::into_arrow`, so they are not rescanned
        // here.
        if data.len() < 4 {
            return Err(Error::corrupt_file_named(
                "variable-width block",
                format!(
                    "block of {} bytes is too small to hold a header",
                    data.len()
                ),
            ));
        }
        let is_old_scheme = data[1] != 0 || data[2] != 0 || data[3] != 0;

        let ensure_header = |header_len: usize| {
            if data.len() < header_len {
                return Err(Error::corrupt_file_named(
                    "variable-width block",
                    format!(
                        "block of {} bytes is too small for a {} byte header",
                        data.len(),
                        header_len
                    ),
                ));
            }
            Ok(())
        };
        let (bits_per_offset, bytes_start_offset, offset_start) = if is_old_scheme {
            // Old scheme
            let bits_per_offset = data[0];
            match bits_per_offset {
                32 => {
                    ensure_header(9)?;
                    debug_assert_eq!(LittleEndian::read_u32(&data[1..5]), num_values as u32);
                    let bytes_start_offset = LittleEndian::read_u32(&data[5..9]);
                    (bits_per_offset, bytes_start_offset as u64, 9_u64)
                }
                64 => {
                    ensure_header(17)?;
                    debug_assert_eq!(LittleEndian::read_u64(&data[1..9]), num_values);
                    let bytes_start_offset = LittleEndian::read_u64(&data[9..17]);
                    (bits_per_offset, bytes_start_offset, 17)
                }
                _ => {
                    return Err(Error::invalid_input_source(
                        format!("Unsupported bits_per_offset={}", bits_per_offset).into(),
                    ));
                }
            }
        } else {
            // Standard scheme
            let bits_per_offset = LittleEndian::read_u32(&data[0..4]) as u8;
            match bits_per_offset {
                32 => {
                    ensure_header(8)?;
                    let bytes_start_offset = LittleEndian::read_u32(&data[4..8]);
                    (bits_per_offset, bytes_start_offset as u64, 8)
                }
                64 => {
                    ensure_header(16)?;
                    let bytes_start_offset = LittleEndian::read_u64(&data[8..16]);
                    (bits_per_offset, bytes_start_offset, 16)
                }
                _ => {
                    return Err(Error::invalid_input_source(
                        format!("Unsupported bits_per_offset={}", bits_per_offset).into(),
                    ));
                }
            }
        };

        // The offsets region sits between the header and `bytes_start_offset`
        // and must hold exactly `num_values + 1` offsets starting at zero.
        let expected_offsets_bytes = num_values
            .checked_add(1)
            .and_then(|num_offsets| num_offsets.checked_mul(bits_per_offset as u64 / 8))
            .ok_or_else(|| {
                Error::corrupt_file_named(
                    "variable-width block",
                    format!("offsets region size overflows for {num_values} values"),
                )
            })?;
        if bytes_start_offset < offset_start || bytes_start_offset > data.len() as u64 {
            return Err(Error::corrupt_file_named(
                "variable-width block",
                format!(
                    "bytes start offset {} is outside the block (header: {} bytes, block: {} bytes)",
                    bytes_start_offset,
                    offset_start,
                    data.len()
                ),
            ));
        }
        if bytes_start_offset - offset_start != expected_offsets_bytes {
            return Err(Error::corrupt_file_named(
                "variable-width block",
                format!(
                    "expected {} offset bytes for {} values but found {}",
                    expected_offsets_bytes,
                    num_values,
                    bytes_start_offset - offset_start
                ),
            ));
        }

        // the next `bytes_start_offset - offset_start` stores the offsets.
        let offsets = data.slice_with_length(
            offset_start as usize,
            (bytes_start_offset - offset_start) as usize,
        );
        let first_offset = match bits_per_offset {
            32 => LittleEndian::read_u32(&offsets[0..4]) as u64,
            _ => LittleEndian::read_u64(&offsets[0..8]),
        };
        if first_offset != 0 {
            return Err(Error::corrupt_file_named(
                "variable-width block",
                format!("first offset must be 0 but found {first_offset}"),
            ));
        }

        // the rest are the binary bytes.
        let data = data.slice_with_length(
            bytes_start_offset as usize,
            data.len() - bytes_start_offset as usize,
        );

        Ok(DataBlock::VariableWidth(VariableWidthBlock {
            data,
            offsets,
            bits_per_offset,
            num_values,
            block_info: BlockInfo::new(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{BinaryMiniBlockDecompressor, BinaryMiniBlockEncoder};
    use arrow_array::{
        ArrayRef, StringArray,
        builder::{LargeStringBuilder, StringBuilder},
        new_null_array,
    };
    use arrow_schema::{DataType, Field};
    use lance_core::{Error, Result};

    use crate::{
        buffer::LanceBuffer,
        compression::{BlockCompressor, BlockDecompressor, MiniBlockDecompressor},
        compression_config::CompressionFieldParams,
        constants::{
            COMPRESSION_META_KEY, DICT_DIVISOR_META_KEY, STRUCTURAL_ENCODING_FULLZIP,
            STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK,
        },
        data::{BlockInfo, DataBlock, FixedWidthDataBlock, VariableWidthBlock},
        encodings::logical::primitive::miniblock::{
            MiniBlockCompressed, MiniBlockCompressionContext, MiniBlockCompressor,
        },
        format::metadata::compressive_encoding::Compression,
        format::{EncodingUtils, metadata, metadata::CompressiveEncoding},
        statistics::ComputeStat,
        testing::check_specific_random,
    };
    use rstest::rstest;
    use std::{collections::HashMap, sync::Arc, vec};

    #[cfg(feature = "bitpacking")]
    use crate::encodings::physical::bitpacking::{InlineBitpacking, OutOfLineBitpacking};
    #[cfg(any(feature = "lz4", feature = "zstd"))]
    use crate::encodings::physical::{
        block::{CompressionConfig, CompressionScheme},
        general::GeneralBlockCompressor,
    };
    use crate::encodings::physical::{
        constant::ConstantEncoder, delta::DeltaEncoder, dictionary::BlockDictionaryEncoder,
        range::RangeEncoder, rle::BlockRleEncoder, value::ValueEncoder,
    };

    use crate::testing::{
        FnArrayGeneratorProvider, TestCases, TestEncoding, check_basic_random_case,
        check_round_trip_encoding_generated, check_round_trip_encoding_of_data,
    };

    fn miniblock_context() -> MiniBlockCompressionContext {
        MiniBlockCompressionContext::new(0, true, true)
    }

    fn variable_block_u32(lengths: &[usize]) -> VariableWidthBlock {
        let mut offsets = Vec::with_capacity(lengths.len() + 1);
        let mut data = Vec::new();
        offsets.push(0_i32);
        for (index, length) in lengths.iter().copied().enumerate() {
            data.extend(std::iter::repeat_n((index % 251) as u8, length));
            offsets.push(i32::try_from(data.len()).unwrap());
        }
        VariableWidthBlock {
            data: LanceBuffer::from(data),
            offsets: LanceBuffer::reinterpret_vec(offsets),
            bits_per_offset: 32,
            num_values: lengths.len() as u64,
            block_info: BlockInfo::default(),
        }
    }

    fn decode_binary_miniblocks(
        compressed: MiniBlockCompressed,
        encoding: &CompressiveEncoding,
    ) -> Result<Vec<VariableWidthBlock>> {
        let Some(Compression::Variable(variable)) = encoding.compression.as_ref() else {
            return Err(Error::invalid_input("expected Variable encoding"));
        };
        let decoder = BinaryMiniBlockDecompressor::from_variable(variable)?;
        let mut buffer_offsets = vec![0_usize; compressed.data.len()];
        let mut values_seen = 0_u64;
        let mut decoded = Vec::with_capacity(compressed.chunks.len());
        for chunk in compressed.chunks {
            let num_values = chunk.num_values(values_seen, compressed.num_values);
            values_seen += num_values;
            let buffers = chunk
                .buffer_sizes
                .iter()
                .zip(compressed.data.iter().zip(&mut buffer_offsets))
                .map(|(size, (buffer, offset))| {
                    let size = *size as usize;
                    let chunk = buffer.slice_with_length(*offset, size);
                    *offset += size;
                    chunk
                })
                .collect::<Vec<_>>();
            let planned = decoder.decoded_bytes_from_range(&buffers, num_values, 0..num_values);
            let range = num_values / 2..num_values;
            let selected = decoder.decompress_range(buffers.clone(), num_values, range.clone())?;
            assert_eq!(
                decoder.decoded_bytes_from_range(&buffers, num_values, range),
                Some(selected.data_size()),
            );
            let DataBlock::VariableWidth(block) = decoder.decompress(buffers, num_values)? else {
                return Err(Error::internal(
                    "Binary mini-block decoded a non-variable block".to_string(),
                ));
            };
            assert_eq!(
                planned,
                Some((block.data.len() + block.offsets.len()) as u64)
            );
            decoded.push(block);
        }
        Ok(decoded)
    }

    fn assert_decoded_value_lengths(decoded: &[VariableWidthBlock], expected: &[usize]) {
        let actual = decoded
            .iter()
            .flat_map(|block| {
                let offsets = block.offsets.borrow_to_typed_slice::<i32>();
                offsets
                    .windows(2)
                    .map(|pair| (pair[1] - pair[0]) as usize)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }

    #[rstest]
    #[case::constant("constant", &[0, 0, 0, 0, 0])]
    #[case::range("range", &[0, 3, 6, 9, 12])]
    #[case::delta_flat("delta_flat", &[0, 1, 1, 8, 10])]
    #[case::delta_range("delta_range", &[0, 1, 3, 6, 10])]
    #[case::rle_flat("rle_flat", &[0, 0, 1, 1, 8, 8, 9, 9])]
    #[case::rle_metadata("rle_metadata", &[0, 0, 1, 1, 2, 2, 3, 3])]
    #[case::rle_range_lengths("rle_range_lengths", &[0, 1, 1, 2, 2, 2])]
    #[case::dictionary_flat("dictionary_flat", &[0, 0, 1, 1, 8, 8, 9, 9])]
    #[case::dictionary_metadata("dictionary_metadata", &[0, 1, 2, 3, 4])]
    #[cfg_attr(feature = "bitpacking", case::inline("inline", &[0, 1, 1, 8, 10]))]
    #[cfg_attr(feature = "bitpacking", case::out_of_line("out_of_line", &[0, 1, 1, 8, 10]))]
    #[cfg_attr(feature = "bitpacking", case::delta_bitpacked("delta_bitpacked", &[0, 1, 1, 8, 10]))]
    #[cfg_attr(feature = "lz4", case::lz4("lz4", &[0, 1, 1, 8, 10]))]
    #[cfg_attr(feature = "zstd", case::zstd("zstd", &[0, 1, 1, 8, 10]))]
    fn generic_offsets_estimate_selected_bytes(
        #[case] codec: &str,
        #[case] offsets: &[u64],
        #[values(32, 64)] bits_per_offset: u64,
    ) {
        let encoder: Box<dyn BlockCompressor> = match codec {
            "constant" => Box::new(ConstantEncoder::new(bits_per_offset, 0)),
            "range" => Box::new(RangeEncoder::new(bits_per_offset, 0, 3)),
            "delta_flat" => Box::new(DeltaEncoder::new(
                bits_per_offset,
                0,
                Box::new(ValueEncoder::default()),
            )),
            "delta_range" => Box::new(DeltaEncoder::new(
                bits_per_offset,
                0,
                Box::new(RangeEncoder::new(bits_per_offset, 1, 1)),
            )),
            "rle_flat" | "rle_metadata" | "rle_range_lengths" => {
                let (values, lengths): (Box<dyn BlockCompressor>, Box<dyn BlockCompressor>) =
                    match codec {
                        "rle_metadata" => (
                            Box::new(RangeEncoder::new(bits_per_offset, 0, 1)),
                            Box::new(ConstantEncoder::new(32, 2)),
                        ),
                        "rle_range_lengths" => (
                            Box::new(RangeEncoder::new(bits_per_offset, 0, 1)),
                            Box::new(RangeEncoder::new(32, 1, 1)),
                        ),
                        _ => (
                            Box::new(ValueEncoder::default()),
                            Box::new(ValueEncoder::default()),
                        ),
                    };
                Box::new(BlockRleEncoder::try_new(bits_per_offset, values, lengths).unwrap())
            }
            "dictionary_flat" | "dictionary_metadata" => {
                let mut items = offsets.to_vec();
                items.dedup();
                let (indices, values): (Box<dyn BlockCompressor>, Box<dyn BlockCompressor>) =
                    if codec == "dictionary_metadata" {
                        (
                            Box::new(RangeEncoder::new(32, 0, 1)),
                            Box::new(RangeEncoder::new(bits_per_offset, 0, 1)),
                        )
                    } else {
                        (
                            Box::new(ValueEncoder::default()),
                            Box::new(ValueEncoder::default()),
                        )
                    };
                Box::new(
                    BlockDictionaryEncoder::try_new(bits_per_offset, items.into(), indices, values)
                        .unwrap(),
                )
            }
            #[cfg(feature = "bitpacking")]
            "inline" => Box::new(InlineBitpacking::new(bits_per_offset)),
            #[cfg(feature = "bitpacking")]
            "out_of_line" => Box::new(OutOfLineBitpacking::new(4, bits_per_offset)),
            #[cfg(feature = "bitpacking")]
            "delta_bitpacked" => Box::new(DeltaEncoder::new(
                bits_per_offset,
                0,
                Box::new(OutOfLineBitpacking::new(3, bits_per_offset)),
            )),
            #[cfg(any(feature = "lz4", feature = "zstd"))]
            "lz4" | "zstd" => Box::new(GeneralBlockCompressor::new(
                Box::new(ValueEncoder::default()),
                CompressionConfig::new(
                    if codec == "lz4" {
                        CompressionScheme::Lz4
                    } else {
                        CompressionScheme::Zstd
                    },
                    None,
                ),
            )),
            _ => unreachable!(),
        };
        let data = if bits_per_offset == 32 {
            LanceBuffer::reinterpret_vec(offsets.iter().map(|&v| v as u32).collect::<Vec<_>>())
        } else {
            LanceBuffer::reinterpret_vec(offsets.to_vec())
        };
        let mut block = DataBlock::FixedWidth(FixedWidthDataBlock {
            data,
            bits_per_value: bits_per_offset,
            num_values: offsets.len() as u64,
            block_info: BlockInfo::default(),
        });
        block.compute_stat();
        let (payload, encoding) = encoder.compress(block).unwrap();
        let decoder = BinaryMiniBlockDecompressor::from_variable(&metadata::Variable {
            offsets: Some(Box::new(encoding)),
        })
        .unwrap();
        assert!(matches!(
            decoder.layout,
            super::BinaryMiniBlockLayout::Generic { .. }
        ));
        let mut buffers = payload.into_iter().collect::<Vec<_>>();
        buffers.push(LanceBuffer::from(
            (0..*offsets.last().unwrap() as u8).collect::<Vec<_>>(),
        ));
        let num_values = offsets.len() as u64 - 1;
        for range in [0..0, 0..1, 1..3, num_values - 1..num_values, 0..num_values] {
            let expected = offsets[range.end as usize] - offsets[range.start as usize]
                + (range.end - range.start + 1) * (bits_per_offset / 8);
            assert_eq!(
                decoder.decoded_bytes_from_range(&buffers, num_values, range.clone()),
                Some(expected)
            );
            assert_eq!(
                decoder.stored_chunk_allocation_overhead(range.end - range.start),
                Some((range.end - range.start + 1) * (bits_per_offset / 8))
            );
            assert_eq!(
                decoder.decoded_bytes_from_range(&buffers, num_values, range.clone()),
                Some(expected)
            );
            let selected = decoder
                .decompress_range(buffers.clone(), num_values, range)
                .unwrap();
            assert_eq!(selected.data_size(), expected);
        }
        for range in [
            num_values + 1..num_values + 1,
            0..num_values + 1,
            num_values..0,
            u64::MAX..u64::MAX,
        ] {
            assert_eq!(
                decoder.decoded_bytes_from_range(&buffers, num_values, range),
                None
            );
        }
        assert_eq!(
            decoder.decoded_bytes_from_range(&buffers, u64::MAX, 0..1),
            None
        );
        assert_eq!(
            decoder.decoded_bytes_from_range(&buffers, u64::MAX, 0..u64::MAX),
            None
        );
        assert_eq!(decoder.stored_chunk_allocation_overhead(u64::MAX), None);
        assert_eq!(
            decoder.stored_chunk_allocation_overhead(u64::MAX / (bits_per_offset / 8)),
            None
        );
        let mut malformed = buffers.clone();
        malformed.push(LanceBuffer::empty());
        assert_eq!(
            decoder.decoded_bytes_from_range(&malformed, num_values, 0..1),
            None
        );
        assert_eq!(
            decoder.decoded_bytes_from_range(&[], num_values, 0..1),
            None
        );
        if buffers.len() == 2 {
            for length in [0, buffers[0].len() - 1] {
                malformed = buffers.clone();
                malformed[0] = malformed[0].slice_with_length(0, length);
                assert_eq!(
                    decoder.decoded_bytes_from_range(&malformed, num_values, 0..1),
                    None
                );
            }
        }
        if codec != "constant" {
            assert_eq!(
                decoder.decoded_bytes_from_range(&buffers, num_values + 1, 0..1),
                None
            );
        }
    }

    #[rstest]
    #[case::initial_offset(&[1, 2, 3], 3)]
    #[case::decreasing(&[0, 3, 2], 2)]
    #[case::last_offset_short(&[0, 1, 2], 3)]
    #[case::last_offset_long(&[0, 1, 4], 3)]
    #[case::signed_overflow(&[0, 1, u64::MAX], 3)]
    fn generic_offsets_reject_invalid_estimates(
        #[case] offsets: &[u64],
        #[case] value_length: usize,
        #[values(32, 64)] bits_per_offset: u64,
    ) {
        // Dictionary indices can reconstruct non-monotonic offsets; decoding must reject them.
        let items = Arc::from(offsets.to_vec());
        let encoder = BlockDictionaryEncoder::try_new(
            bits_per_offset,
            if bits_per_offset == 32 {
                offsets
                    .iter()
                    .map(|&v| u64::from(v as u32))
                    .collect::<Vec<_>>()
                    .into()
            } else {
                items
            },
            Box::new(ValueEncoder::default()),
            Box::new(ValueEncoder::default()),
        )
        .unwrap();
        let data = if bits_per_offset == 32 {
            LanceBuffer::reinterpret_vec(offsets.iter().map(|&v| v as u32).collect::<Vec<_>>())
        } else {
            LanceBuffer::reinterpret_vec(offsets.to_vec())
        };
        let (payload, encoding) = encoder
            .compress(DataBlock::FixedWidth(FixedWidthDataBlock {
                data,
                bits_per_value: bits_per_offset,
                num_values: offsets.len() as u64,
                block_info: BlockInfo::default(),
            }))
            .unwrap();
        let decoder = BinaryMiniBlockDecompressor::from_variable(&metadata::Variable {
            offsets: Some(Box::new(encoding)),
        })
        .unwrap();
        let buffers = vec![
            payload.unwrap(),
            LanceBuffer::from(vec![0_u8; value_length]),
        ];
        assert_eq!(decoder.decoded_bytes_from_range(&buffers, 2, 0..1), None);
        let error = decoder.decompress(buffers, 2).unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(error.to_string().contains("generic offset"), "{error}");
    }

    #[rstest]
    #[case::width(64, 3)]
    #[case::count(32, 2)]
    fn generic_offsets_reject_wrong_decoder_output(#[case] width: u64, #[case] count: u64) {
        #[derive(Debug)]
        struct IncorrectOffsets {
            width: u64,
            count: u64,
        }
        impl BlockDecompressor for IncorrectOffsets {
            fn decompress(&self, _: Option<LanceBuffer>, _: u64) -> Result<DataBlock> {
                Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                    bits_per_value: self.width,
                    num_values: self.count,
                    data: LanceBuffer::reinterpret_vec(vec![0_u32, 1, 3]),
                    block_info: BlockInfo::default(),
                }))
            }
        }
        let decoder = BinaryMiniBlockDecompressor {
            layout: super::BinaryMiniBlockLayout::Generic {
                bits_per_offset: 32,
                offsets: Box::new(IncorrectOffsets { width, count }),
                offsets_have_payload: false,
            },
        };
        assert_eq!(
            decoder.decoded_bytes_from_range(&[LanceBuffer::from(vec![0_u8; 3])], 2, 0..1),
            None
        );
    }

    #[test]
    fn generic_offsets_use_range_across_chunks() {
        let lengths = vec![3_usize; 2_048];
        let encoder = BinaryMiniBlockEncoder::with_generic_offsets(
            Some(256),
            CompressionFieldParams::default(),
        );
        let (compressed, encoding) = encoder
            .compress(
                miniblock_context(),
                DataBlock::VariableWidth(variable_block_u32(&lengths)),
            )
            .unwrap();
        let Some(Compression::Variable(variable)) = encoding.compression.as_ref() else {
            panic!("expected Variable encoding");
        };
        assert!(matches!(
            variable
                .offsets
                .as_deref()
                .and_then(|offsets| offsets.compression.as_ref()),
            Some(Compression::Range(_))
        ));
        assert_eq!(compressed.data.len(), 1);
        assert!(compressed.chunks.len() > 1);
        assert!(
            compressed
                .chunks
                .iter()
                .all(|chunk| chunk.buffer_sizes.len() == 1)
        );
        let decoded = decode_binary_miniblocks(compressed, &encoding).unwrap();
        assert_decoded_value_lengths(&decoded, &lengths);
    }

    #[test]
    fn generic_offsets_use_monotonic_delta_payload() {
        let lengths = (0..4_096)
            .map(|index| [1_usize, 7, 2, 5][index % 4])
            .collect::<Vec<_>>();
        let encoder = BinaryMiniBlockEncoder::with_generic_offsets(
            Some(1_024),
            CompressionFieldParams::default(),
        );
        let (compressed, encoding) = encoder
            .compress(
                miniblock_context(),
                DataBlock::VariableWidth(variable_block_u32(&lengths)),
            )
            .unwrap();
        let Some(Compression::Variable(variable)) = encoding.compression.as_ref() else {
            panic!("expected Variable encoding");
        };
        assert!(matches!(
            variable
                .offsets
                .as_deref()
                .and_then(|offsets| offsets.compression.as_ref()),
            Some(Compression::MonotonicDelta(_))
        ));
        assert_eq!(compressed.data.len(), 2);
        assert!(
            compressed
                .chunks
                .iter()
                .all(|chunk| chunk.buffer_sizes.len() == 2)
        );
        let decoded = decode_binary_miniblocks(compressed, &encoding).unwrap();
        assert_decoded_value_lengths(&decoded, &lengths);
    }

    #[test]
    fn generic_offsets_support_constant_and_u64_range() {
        let encoder = BinaryMiniBlockEncoder::with_generic_offsets(
            Some(256),
            CompressionFieldParams::default(),
        );
        let empty_lengths = vec![0_usize; 1_024];
        let (compressed, encoding) = encoder
            .compress(
                miniblock_context(),
                DataBlock::VariableWidth(variable_block_u32(&empty_lengths)),
            )
            .unwrap();
        let Some(Compression::Variable(variable)) = encoding.compression.as_ref() else {
            panic!("expected Variable encoding");
        };
        assert!(matches!(
            variable
                .offsets
                .as_deref()
                .and_then(|offsets| offsets.compression.as_ref()),
            Some(Compression::Constant(_))
        ));
        let decoded = decode_binary_miniblocks(compressed, &encoding).unwrap();
        assert_decoded_value_lengths(&decoded, &empty_lengths);

        let num_values = 512_usize;
        let block = VariableWidthBlock {
            data: LanceBuffer::from(vec![1_u8; num_values * 2]),
            offsets: LanceBuffer::reinterpret_vec(
                (0..=num_values)
                    .map(|index| (index * 2) as i64)
                    .collect::<Vec<_>>(),
            ),
            bits_per_offset: 64,
            num_values: num_values as u64,
            block_info: BlockInfo::default(),
        };
        let (compressed, encoding) = encoder
            .compress(miniblock_context(), DataBlock::VariableWidth(block))
            .unwrap();
        let Some(Compression::Variable(variable)) = encoding.compression.as_ref() else {
            panic!("expected Variable encoding");
        };
        assert!(matches!(
            variable
                .offsets
                .as_deref()
                .and_then(|offsets| offsets.compression.as_ref()),
            Some(Compression::Range(_))
        ));
        let decoded = decode_binary_miniblocks(compressed, &encoding).unwrap();
        assert!(decoded.iter().all(|block| block.bits_per_offset == 64));
    }

    #[test]
    fn binary_miniblock_preserves_legacy_wire_and_fallible_generic_reader() {
        assert!(BinaryMiniBlockDecompressor::new(16).is_err());
        let encoder = BinaryMiniBlockEncoder::new(Some(4_096));
        let (compressed, encoding) = encoder
            .compress(
                miniblock_context(),
                DataBlock::VariableWidth(variable_block_u32(&[3, 3])),
            )
            .unwrap();
        let Some(Compression::Variable(variable)) = encoding.compression.as_ref() else {
            panic!("expected Variable encoding");
        };
        assert!(matches!(
            variable
                .offsets
                .as_deref()
                .and_then(|offsets| offsets.compression.as_ref()),
            Some(Compression::Flat(_))
        ));
        let mut expected = Vec::new();
        expected.extend_from_slice(&12_i32.to_le_bytes());
        expected.extend_from_slice(&15_i32.to_le_bytes());
        expected.extend_from_slice(&18_i32.to_le_bytes());
        expected.extend_from_slice(&[0, 0, 0, 1, 1, 1]);
        expected.extend_from_slice(&[72, 72]);
        assert_eq!(compressed.chunks[0].buffer_sizes, [20]);
        assert_eq!(compressed.data[0].as_ref(), expected);

        let generic_encoder = BinaryMiniBlockEncoder::with_generic_offsets(
            Some(4_096),
            CompressionFieldParams::default(),
        );
        let (_, encoding) = generic_encoder
            .compress(
                miniblock_context(),
                DataBlock::VariableWidth(variable_block_u32(&[1, 7, 2, 5])),
            )
            .unwrap();
        let Some(Compression::Variable(variable)) = encoding.compression.as_ref() else {
            panic!("expected Variable encoding");
        };
        assert!(matches!(
            variable
                .offsets
                .as_deref()
                .and_then(|offsets| offsets.compression.as_ref()),
            Some(Compression::Flat(_))
        ));

        let variable = metadata::Variable {
            offsets: Some(Box::new(EncodingUtils::range(32, 0, 3))),
        };
        let decoder = BinaryMiniBlockDecompressor::from_variable(&variable).unwrap();
        assert_eq!(decoder.decoded_bytes_from_buffer_sizes(&[6], 0, 2), None);
        let error = decoder
            .decompress(vec![LanceBuffer::empty(), LanceBuffer::empty()], 2)
            .unwrap_err();
        assert!(error.to_string().contains("2 buffers, expected 1"));
        let error = decoder
            .decompress(vec![LanceBuffer::from(vec![0_u8; 5])], 2)
            .unwrap_err();
        assert!(error.to_string().contains("final generic offset 6"));
    }

    #[rstest]
    #[case::range([16_usize; 4], "range")]
    #[case::monotonic_delta([4_usize, 10, 5, 8], "monotonic_delta")]
    #[test_log::test(tokio::test)]
    async fn generic_offsets_support_scan_range_take(
        #[case] lengths: [usize; 4],
        #[case] expected_encoding: &str,
    ) {
        let values = StringArray::from_iter_values((0..10_000).map(|index| {
            let len = lengths[index % lengths.len()];
            format!("{index:04x}{}", "x".repeat(len - 4))
        }));
        let metadata = HashMap::from([
            (
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
            ),
            (COMPRESSION_META_KEY.to_string(), "none".to_string()),
            (DICT_DIVISOR_META_KEY.to_string(), "100000".to_string()),
        ]);
        let test_cases = TestCases::basic()
            .with_encoding(TestEncoding::StructuralSparse)
            .with_expected_encoding(expected_encoding);
        check_round_trip_encoding_of_data(vec![Arc::new(values)], &test_cases, metadata).await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_binary(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
        #[values(DataType::Utf8, DataType::Binary)] data_type: DataType,
        #[values(
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
        #[values(4096, 1024 * 1024)] page_size: u64,
        #[values(false, true)] use_slicing: bool,
    ) {
        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );

        let field = Field::new("", data_type, false).with_metadata(field_metadata);
        check_basic_random_case(field, encoding, page_size, use_slicing).await;
    }

    /// The 2.0 array encoding ignores the structural encoding metadata, so it
    /// is not crossed with it.
    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_binary_array_encoding(
        #[values(DataType::Utf8, DataType::Binary)] data_type: DataType,
        #[values(4096, 1024 * 1024)] page_size: u64,
        #[values(false, true)] use_slicing: bool,
    ) {
        let field = Field::new("", data_type, false);
        check_basic_random_case(field, TestEncoding::Array, page_size, use_slicing).await;
    }

    /// Binary and Utf8 take the same FSST path (Utf8 only adds validation on
    /// decode), so only Utf8 is crossed with every structural encoding.
    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_binary_fsst(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
        #[values(
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
        #[values(4096, 1024 * 1024)] page_size: u64,
        #[values(false, true)] use_slicing: bool,
    ) {
        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );
        field_metadata.insert(COMPRESSION_META_KEY.to_string(), "fsst".into());
        let field = Field::new("", DataType::Utf8, true).with_metadata(field_metadata);
        let test_cases = TestCases::default()
            .with_encoding(encoding)
            .with_page_sizes(vec![page_size])
            .with_slicing_modes([use_slicing]);
        check_specific_random(field, test_cases).await;
    }

    /// The 2.0 array encoding ignores the structural encoding metadata, so it
    /// is not crossed with it. It uses Binary because 2.0 dictionary-encodes
    /// all-null Utf8 pages, which would skip FSST.
    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_binary_fsst_array_encoding(
        #[values(4096, 1024 * 1024)] page_size: u64,
        #[values(false, true)] use_slicing: bool,
    ) {
        let field_metadata = HashMap::from([(COMPRESSION_META_KEY.to_string(), "fsst".into())]);
        let field = Field::new("", DataType::Binary, true).with_metadata(field_metadata);
        let test_cases = TestCases::default()
            .with_encoding(TestEncoding::Array)
            .with_page_sizes(vec![page_size])
            .with_slicing_modes([use_slicing]);
        check_specific_random(field, test_cases).await;
    }

    /// An all-null page has nothing for FSST to compress.  The 2.0 array encoder used to
    /// panic on it instead of letting the inner binary encoder write the page.
    ///
    /// The row count stays below the dictionary-encoding threshold (100), otherwise the
    /// 2.0 strategy picks the dictionary encoder for Utf8 and FSST is never reached.
    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_binary_fsst_all_null(
        #[values(DataType::Binary, DataType::Utf8)] data_type: DataType,
    ) {
        let field_metadata = HashMap::from([(COMPRESSION_META_KEY.to_string(), "fsst".into())]);
        check_round_trip_encoding_of_data(
            vec![new_null_array(&data_type, 50)],
            &TestCases::default().with_encoding(TestEncoding::Array),
            field_metadata,
        )
        .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_fsst_large_binary(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
        #[values(
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
        #[values(4096, 1024 * 1024)] page_size: u64,
        #[values(false, true)] use_slicing: bool,
    ) {
        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );
        field_metadata.insert(COMPRESSION_META_KEY.to_string(), "fsst".into());
        // LargeUtf8 takes the same path, adding only UTF-8 validation on decode.
        let field = Field::new("", DataType::LargeBinary, true).with_metadata(field_metadata);
        check_specific_random(
            field,
            TestCases::basic()
                .with_encoding(encoding)
                .with_page_sizes(vec![page_size])
                .with_slicing_modes([use_slicing]),
        )
        .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_large_binary_types(
        #[values(DataType::LargeBinary, DataType::LargeUtf8)] data_type: DataType,
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
        #[values(4096, 1024 * 1024)] page_size: u64,
        #[values(false, true)] use_slicing: bool,
    ) {
        let field = Field::new("", data_type, true);
        check_basic_random_case(field, encoding, page_size, use_slicing).await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_small_strings(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
        #[values(
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
        #[values(4096, 1024 * 1024)] page_size: u64,
        #[values(false, true)] use_slicing: bool,
    ) {
        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );
        let field = Field::new("", DataType::Utf8, true).with_metadata(field_metadata);
        check_small_strings(field, encoding, page_size, use_slicing).await;
    }

    /// The 2.0 array encoding ignores the structural encoding metadata, so it
    /// is not crossed with it.
    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_small_strings_array_encoding(
        #[values(4096, 1024 * 1024)] page_size: u64,
        #[values(false, true)] use_slicing: bool,
    ) {
        let field = Field::new("", DataType::Utf8, true);
        check_small_strings(field, TestEncoding::Array, page_size, use_slicing).await;
    }

    async fn check_small_strings(
        field: Field,
        encoding: TestEncoding,
        page_size: u64,
        use_slicing: bool,
    ) {
        check_round_trip_encoding_generated(
            field,
            Box::new(FnArrayGeneratorProvider::new(move || {
                lance_datagen::array::utf8_prefix_plus_counter("user_", /*is_large=*/ false)
            })),
            TestCases::basic()
                .with_encoding(encoding)
                .with_page_sizes(vec![page_size])
                .with_slicing_modes([use_slicing]),
        )
        .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_simple_binary(
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
        #[values(DataType::Utf8, DataType::Binary)] data_type: DataType,
    ) {
        let string_array = StringArray::from(vec![Some("abc"), None, Some("pqr"), None, Some("m")]);
        let string_array = arrow_cast::cast(&string_array, &data_type).unwrap();

        let mut field_metadata = HashMap::new();
        field_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.into(),
        );

        let test_cases = TestCases::default()
            .with_range(0..2)
            .with_range(0..3)
            .with_range(1..3)
            .with_indices(vec![0, 1, 3, 4]);
        check_round_trip_encoding_of_data(
            vec![Arc::new(string_array)],
            &test_cases,
            field_metadata,
        )
        .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_sliced_utf8() {
        let string_array = StringArray::from(vec![Some("abc"), Some("de"), None, Some("fgh")]);
        let string_array = string_array.slice(1, 3);

        let test_cases = TestCases::default()
            .with_range(0..1)
            .with_range(0..2)
            .with_range(1..2);
        check_round_trip_encoding_of_data(
            vec![Arc::new(string_array)],
            &test_cases,
            HashMap::new(),
        )
        .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_value_bigger_than_max_page_size(
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        // Create one value larger than the configured 1MiB page budget.
        let big_string = String::from_iter((0..(2 * 1024 * 1024)).map(|_| '0'));
        let string_array = StringArray::from(vec![
            Some(big_string),
            Some("abc".to_string()),
            None,
            None,
            Some("xyz".to_string()),
        ]);

        // Drop the max page size to 1MiB
        let test_cases = TestCases::default()
            .with_max_page_size(1024 * 1024)
            .with_encoding(encoding);

        check_round_trip_encoding_of_data(
            vec![Arc::new(string_array)],
            &test_cases,
            HashMap::new(),
        )
        .await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_page_split_parts_do_not_evenly_divide_rows(
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        // Regression: split 90 rows into four parts, where the part count does
        // not evenly divide the row count.
        let big_string = String::from_iter((0..45_000).map(|_| '0'));
        let string_array = StringArray::from_iter_values((0..90).map(|_| big_string.clone()));

        check_round_trip_encoding_of_data(
            vec![Arc::new(string_array)],
            &TestCases::default()
                .with_max_page_size(1024 * 1024)
                .with_encoding(encoding),
            HashMap::new(),
        )
        .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_empty_strings() {
        // Scenario 1: Some strings are empty

        let values = [Some("abc"), Some(""), None];
        // Test empty list at beginning, middle, and end
        for order in [[0, 1, 2], [1, 0, 2], [2, 0, 1]] {
            let mut string_builder = StringBuilder::new();
            for idx in order {
                string_builder.append_option(values[idx]);
            }
            let string_array = Arc::new(string_builder.finish());
            let test_cases = TestCases::default()
                .with_indices(vec![1])
                .with_indices(vec![0])
                .with_indices(vec![2])
                .with_indices(vec![0, 1]);
            check_round_trip_encoding_of_data(
                vec![string_array.clone()],
                &test_cases,
                HashMap::new(),
            )
            .await;
            let test_cases = test_cases.with_batch_size(1);
            check_round_trip_encoding_of_data(vec![string_array], &test_cases, HashMap::new())
                .await;
        }

        // Scenario 2: All strings are empty

        // When encoding an array of empty strings there are no bytes to encode
        // which is strange and we want to ensure we handle it
        let string_array = Arc::new(StringArray::from(vec![Some(""), None, Some("")]));

        let test_cases = TestCases::default().with_range(0..2).with_indices(vec![1]);
        check_round_trip_encoding_of_data(vec![string_array.clone()], &test_cases, HashMap::new())
            .await;
        let test_cases = test_cases.with_batch_size(1);
        check_round_trip_encoding_of_data(vec![string_array], &test_cases, HashMap::new()).await;
    }

    #[test_log::test(tokio::test)]
    #[ignore] // This test is quite slow in debug mode
    async fn test_jumbo_string() {
        // This is an overflow test.  We have a list of lists where each list
        // has 1Mi items.  We encode 5000 of these lists and so we have over 4Gi in the
        // offsets range
        let mut string_builder = LargeStringBuilder::new();
        // a 1 MiB string
        let giant_string = String::from_iter((0..(1024 * 1024)).map(|_| '0'));
        for _ in 0..5000 {
            string_builder.append_option(Some(&giant_string));
        }
        let giant_array = Arc::new(string_builder.finish()) as ArrayRef;
        let arrs = vec![giant_array];

        // // We can't validate because our validation relies on concatenating all input arrays
        let test_cases = TestCases::default().without_validation();
        check_round_trip_encoding_of_data(arrs, &test_cases, HashMap::new()).await;
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_binary_dictionary_encoding(
        #[values(true, false)] with_nulls: bool,
        #[values(100, 500, 35000)] dict_size: u32,
    ) {
        let test_cases = TestCases::default().with_structural_encodings();
        let strings = (0..dict_size)
            .map(|i| i.to_string())
            .collect::<Vec<String>>();

        let repeated_strings: Vec<_> = strings
            .iter()
            .cycle()
            .take(70000)
            .enumerate()
            .map(|(i, s)| {
                if with_nulls && i % 7 == 0 {
                    None
                } else {
                    Some(s.clone())
                }
            })
            .collect();
        let string_array = Arc::new(StringArray::from(repeated_strings)) as ArrayRef;
        check_round_trip_encoding_of_data(vec![string_array], &test_cases, HashMap::new()).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_binary_encoding_verification() {
        use lance_datagen::{ByteCount, RowCount};

        let test_cases = TestCases::default()
            .with_expected_encoding("variable")
            .with_structural_encodings();

        // Test both automatic selection and explicit configuration
        // 1. Test automatic binary encoding selection (small strings that won't trigger FSST)
        let arr_small = lance_datagen::gen_batch()
            .anon_col(lance_datagen::array::rand_utf8(ByteCount::from(10), false))
            .into_batch_rows(RowCount::from(1000))
            .unwrap()
            .column(0)
            .clone();
        check_round_trip_encoding_of_data(vec![arr_small], &test_cases, HashMap::new()).await;

        // 2. Test explicit "none" compression to force binary encoding
        let metadata_explicit =
            HashMap::from([("lance-encoding:compression".to_string(), "none".to_string())]);
        let arr_large = lance_datagen::gen_batch()
            .anon_col(lance_datagen::array::rand_utf8(ByteCount::from(50), false))
            .into_batch_rows(RowCount::from(2000))
            .unwrap()
            .column(0)
            .clone();
        check_round_trip_encoding_of_data(vec![arr_large], &test_cases, metadata_explicit).await;
    }

    #[test]
    fn test_binary_miniblock_with_misaligned_buffer() {
        use super::BinaryMiniBlockDecompressor;
        use crate::buffer::LanceBuffer;
        use crate::compression::MiniBlockDecompressor;
        use crate::data::DataBlock;

        // Test case 1: u32 offsets
        {
            let decompressor = BinaryMiniBlockDecompressor::new(32).unwrap();

            // Create test data with u32 offsets
            // BinaryMiniBlock format: all offsets followed by all string data
            // Need to ensure total size is divisible by 4 for u32
            let mut test_data = Vec::new();

            // Offsets section (3 offsets for 2 values + 1 end offset)
            test_data.extend_from_slice(&12u32.to_le_bytes()); // offset to start of strings (after offsets)
            test_data.extend_from_slice(&15u32.to_le_bytes()); // offset to second string
            test_data.extend_from_slice(&20u32.to_le_bytes()); // offset to end

            // String data section
            test_data.extend_from_slice(b"ABCXYZ"); // 6 bytes of string data
            test_data.extend_from_slice(&[0, 0]); // 2 bytes padding to make total 20 bytes (divisible by 4)

            // Create a misaligned buffer by adding padding and slicing
            let mut padded = Vec::with_capacity(test_data.len() + 1);
            padded.push(0xFF); // Padding byte to misalign
            padded.extend_from_slice(&test_data);

            let bytes = bytes::Bytes::from(padded);
            let misaligned = bytes.slice(1..); // Skip first byte to create misalignment

            // Create LanceBuffer with bytes_per_value=1 to bypass alignment check
            let buffer = LanceBuffer::from_bytes(misaligned, 1);

            // Verify the buffer is actually misaligned
            let ptr = buffer.as_ref().as_ptr();
            assert_ne!(
                ptr.align_offset(4),
                0,
                "Test setup: buffer should be misaligned for u32"
            );

            // Decompress with misaligned buffer - should work with borrow_to_typed_slice
            let result = decompressor.decompress(vec![buffer], 2);
            assert!(
                result.is_ok(),
                "Decompression should succeed with misaligned buffer"
            );

            // Verify the data is correct
            if let Ok(DataBlock::VariableWidth(block)) = result {
                assert_eq!(block.num_values, 2);
                // Data should be the strings (including padding from the original buffer)
                assert_eq!(&block.data.as_ref()[..6], b"ABCXYZ");
            } else {
                panic!("Expected VariableWidth block");
            }
        }

        // Test case 2: u64 offsets
        {
            let decompressor = BinaryMiniBlockDecompressor::new(64).unwrap();

            // Create test data with u64 offsets
            let mut test_data = Vec::new();

            // Offsets section (3 offsets for 2 values + 1 end offset)
            test_data.extend_from_slice(&24u64.to_le_bytes()); // offset to start of strings (after offsets)
            test_data.extend_from_slice(&29u64.to_le_bytes()); // offset to second string
            test_data.extend_from_slice(&40u64.to_le_bytes()); // offset to end (divisible by 8)

            // String data section
            test_data.extend_from_slice(b"HelloWorld"); // 10 bytes of string data
            test_data.extend_from_slice(&[0, 0, 0, 0, 0, 0]); // 6 bytes padding to make total 40 bytes (divisible by 8)

            // Create misaligned buffer
            let mut padded = Vec::with_capacity(test_data.len() + 3);
            padded.extend_from_slice(&[0xFF, 0xFF, 0xFF]); // 3 bytes padding for misalignment
            padded.extend_from_slice(&test_data);

            let bytes = bytes::Bytes::from(padded);
            let misaligned = bytes.slice(3..); // Skip 3 bytes

            let buffer = LanceBuffer::from_bytes(misaligned, 1);

            // Verify misalignment for u64
            let ptr = buffer.as_ref().as_ptr();
            assert_ne!(
                ptr.align_offset(8),
                0,
                "Test setup: buffer should be misaligned for u64"
            );

            // Decompress should succeed
            let result = decompressor.decompress(vec![buffer], 2);
            assert!(
                result.is_ok(),
                "Decompression should succeed with misaligned u64 buffer"
            );

            if let Ok(DataBlock::VariableWidth(block)) = result {
                assert_eq!(block.num_values, 2);
                // Data should be the strings (including padding from the original buffer)
                assert_eq!(&block.data.as_ref()[..10], b"HelloWorld");
            } else {
                panic!("Expected VariableWidth block");
            }
        }
    }

    #[test]
    fn test_binary_miniblock_slices_values_zero_copy() {
        use super::BinaryMiniBlockDecompressor;
        use crate::buffer::LanceBuffer;
        use crate::compression::MiniBlockDecompressor;
        use crate::data::DataBlock;

        // The value region of a chunk is handed out as a shared slice of the chunk
        // buffer, not as a fresh allocation: a page is decoded chunk by chunk, so a
        // copy here copies every value byte read out of it.
        for (bits_per_offset, offsets, values) in [
            (32u8, vec![12u64, 15, 20], b"ABCXYZ".to_vec()),
            (64u8, vec![24u64, 29, 40], b"HelloWorld".to_vec()),
        ] {
            let mut chunk = Vec::new();
            for offset in &offsets {
                if bits_per_offset == 32 {
                    chunk.extend_from_slice(&(*offset as u32).to_le_bytes());
                } else {
                    chunk.extend_from_slice(&offset.to_le_bytes());
                }
            }
            chunk.extend_from_slice(&values);
            chunk.resize(*offsets.last().unwrap() as usize, 0);
            let buffer = LanceBuffer::from(chunk);
            let chunk_start = buffer.as_ref().as_ptr() as usize;

            let decompressor = BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap();
            let DataBlock::VariableWidth(block) = decompressor.decompress(vec![buffer], 2).unwrap()
            else {
                panic!("expected a variable-width block");
            };

            assert_eq!(
                block.data.as_ref().as_ptr() as usize,
                chunk_start + offsets[0] as usize,
                "value region must point into the chunk buffer, not a copy of it"
            );
            assert_eq!(&block.data.as_ref()[..values.len()], &values[..]);
        }
    }

    #[test]
    fn test_binary_miniblock_rejects_corrupt_offsets() {
        use super::BinaryMiniBlockDecompressor;
        use crate::compression::MiniBlockDecompressor;
        use lance_core::Error;

        // Chunk layout mirrors the on-disk format for ["alpha", "beta", "gamma"]:
        // LE u32 offsets [16, 21, 25, 30] followed by the value bytes, padded to
        // a multiple of 8 bytes.
        fn chunk_u32(offsets: &[u32], values: &[u8]) -> LanceBuffer {
            let mut chunk = offsets
                .iter()
                .flat_map(|offset| offset.to_le_bytes())
                .collect::<Vec<u8>>();
            chunk.extend_from_slice(values);
            chunk.resize(chunk.len().next_multiple_of(8), 0);
            LanceBuffer::from(chunk)
        }

        let decompressor = BinaryMiniBlockDecompressor::new(32).unwrap();

        // The tail offset points past the end of the 32-byte chunk.
        let err = decompressor
            .decompress(
                vec![chunk_u32(&[16, 21, 25, 100_000], b"alphabetagamma")],
                3,
            )
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("out of bounds"), "{err}");

        // Offsets go backwards, which would underflow the rebase subtraction.
        let err = decompressor
            .decompress(vec![chunk_u32(&[16, 25, 21, 30], b"alphabetagamma")], 3)
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("decreases"), "{err}");
        assert_eq!(
            decompressor.decoded_bytes_from_chunk(&[chunk_u32(&[16, 8], &[])], 0, 1),
            None
        );

        // The first offset points inside the offset table, which would alias
        // the serialized offsets into the value bytes.
        let err = decompressor
            .decompress(vec![chunk_u32(&[0, 21, 25, 30], b"alphabetagamma")], 3)
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("overlaps"), "{err}");

        // The chunk stores fewer offsets than the requested value count needs.
        let err = decompressor
            .decompress(vec![chunk_u32(&[8, 8], &[])], 3)
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("requires 4"), "{err}");

        // The chunk size is not a multiple of the offset width.
        let err = decompressor
            .decompress(vec![LanceBuffer::from(vec![0u8; 10])], 1)
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("multiple"), "{err}");
        assert_eq!(
            decompressor.decoded_bytes_from_chunk(&[LanceBuffer::from(vec![0u8; 10])], 0, 1),
            None
        );

        // 64-bit offsets take the same validation path.
        fn chunk_u64(offsets: &[u64], values: &[u8]) -> LanceBuffer {
            let mut chunk = offsets
                .iter()
                .flat_map(|offset| offset.to_le_bytes())
                .collect::<Vec<u8>>();
            chunk.extend_from_slice(values);
            chunk.resize(chunk.len().next_multiple_of(8), 0);
            LanceBuffer::from(chunk)
        }
        let decompressor = BinaryMiniBlockDecompressor::new(64).unwrap();
        let err = decompressor
            .decompress(
                vec![chunk_u64(&[32, 37, 41, 100_000], b"alphabetagamma")],
                3,
            )
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("out of bounds"), "{err}");
        let err = decompressor
            .decompress(vec![chunk_u64(&[0, 37, 41, 46], b"alphabetagamma")], 3)
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("overlaps"), "{err}");

        // A valid chunk still decodes: offsets rebase to [0, 5, 9, 14].
        let decompressor = BinaryMiniBlockDecompressor::new(32).unwrap();
        let block = decompressor
            .decompress(vec![chunk_u32(&[16, 21, 25, 30], b"alphabetagamma")], 3)
            .unwrap();
        let DataBlock::VariableWidth(block) = block else {
            panic!("expected a variable-width block");
        };
        assert_eq!(block.data.as_ref(), b"alphabetagamma");
        assert_eq!(
            block.offsets,
            LanceBuffer::reinterpret_vec(vec![0_u32, 5, 9, 14])
        );
    }

    fn encoded_binary_block(bits_per_offset: u8) -> Vec<u8> {
        use crate::compression::BlockCompressor;

        let offsets = match bits_per_offset {
            32 => LanceBuffer::reinterpret_vec(vec![0_i32, 5, 9, 14]),
            64 => LanceBuffer::reinterpret_vec(vec![0_i64, 5, 9, 14]),
            _ => unreachable!(),
        };
        let block = DataBlock::VariableWidth(VariableWidthBlock {
            data: LanceBuffer::copy_slice(b"alphabetagamma"),
            offsets,
            bits_per_offset,
            num_values: 3,
            block_info: BlockInfo::new(),
        });
        BlockCompressor::compress(&super::VariableEncoder::default(), block)
            .unwrap()
            .0
            .as_ref()
            .unwrap()
            .to_vec()
    }

    /// The block decompressor only checks the block structure (all O(1)); bad
    /// offset values inside a structurally-sound block are rejected by the
    /// mandatory layout validation when the block is converted to Arrow.
    #[rstest]
    #[case::i32_tail_out_of_bounds(32, 3, 100_000, "out of bounds")]
    #[case::i64_tail_out_of_bounds(64, 3, 15, "out of bounds")]
    #[case::i32_non_monotonic(32, 2, 4, "non-monotonic")]
    #[case::i64_non_monotonic(64, 2, 4, "non-monotonic")]
    fn test_binary_block_bad_offsets_rejected_at_arrow_conversion(
        #[case] bits_per_offset: u8,
        #[case] mutated_offset_index: usize,
        #[case] mutated_offset_value: u64,
        #[case] expected_message: &str,
    ) {
        use crate::compression::BlockDecompressor;
        use lance_core::Error;

        let mut encoded = encoded_binary_block(bits_per_offset);
        let bytes_per_offset = (bits_per_offset / 8) as usize;
        // The standard scheme header is two offset-width fields.
        let mutated_offset_start = bytes_per_offset * (2 + mutated_offset_index);
        encoded[mutated_offset_start..mutated_offset_start + bytes_per_offset]
            .copy_from_slice(&mutated_offset_value.to_le_bytes()[..bytes_per_offset]);

        let block = super::BinaryBlockDecompressor::default()
            .decompress(Some(LanceBuffer::from(encoded)), 3)
            .unwrap();
        let data_type = match bits_per_offset {
            32 => DataType::Binary,
            _ => DataType::LargeBinary,
        };
        let err = block.into_arrow(data_type, false).unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains(expected_message), "{err}");
    }

    #[test]
    fn test_binary_block_rejects_corrupt_structure() {
        use crate::compression::BlockDecompressor;
        use lance_core::Error;

        let decompressor = super::BinaryBlockDecompressor::default();

        // The first offset must be zero.
        let mut encoded = encoded_binary_block(32);
        encoded[8..12].copy_from_slice(&5_u32.to_le_bytes());
        let err = decompressor
            .decompress(Some(LanceBuffer::from(encoded)), 3)
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("first offset"), "{err}");

        // The offsets region must hold exactly num_values + 1 offsets.
        let encoded = encoded_binary_block(32);
        let err = decompressor
            .decompress(Some(LanceBuffer::from(encoded)), 4)
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("offset bytes"), "{err}");

        // A block too small to hold its header is rejected, not a panic.
        let err = decompressor
            .decompress(Some(LanceBuffer::from(vec![0_u8; 2])), 1)
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("too small"), "{err}");
    }

    #[test]
    fn test_binary_miniblock_shares_contiguous_value_buffer() {
        use crate::data::{BlockInfo, DataBlock, VariableWidthBlock};
        use crate::encodings::logical::primitive::miniblock::{
            MiniBlockCompressionContext, MiniBlockCompressor,
        };

        let num_values = 512usize;
        let payload: Vec<u8> = (0..(num_values * 32)).map(|i| (i % 251) as u8).collect();
        let offsets: Vec<i32> = (0..=num_values).map(|i| (i * 32) as i32).collect();
        let data_buf = LanceBuffer::from(payload);
        let orig_ptr = data_buf.as_ptr();
        let block = DataBlock::VariableWidth(VariableWidthBlock {
            data: data_buf,
            bits_per_offset: 32,
            offsets: LanceBuffer::reinterpret_vec(offsets),
            num_values: num_values as u64,
            block_info: BlockInfo::new(),
        });

        let encoder = super::BinaryMiniBlockEncoder::with_generic_offsets(
            Some(4096),
            crate::compression_config::CompressionFieldParams::default(),
        );
        let ctx = MiniBlockCompressionContext::new(0, true, true);
        let (compressed, _) = encoder.compress(ctx, block).unwrap();
        assert!(compressed.chunks.len() > 1);
        assert_eq!(compressed.data.last().unwrap().as_ptr(), orig_ptr);
    }

    #[rstest::rstest]
    #[case::nonzero_initial(vec![1_i32, 3], "expected initial offset 0")]
    #[case::non_monotonic(vec![0_i32, 3, 2], "non-monotonic")]
    #[case::exceeds_data(vec![0_i32, 5], "exceeds data buffer length")]
    fn test_variable_decoder_decompress_into_validates_offsets(
        #[case] bad_offsets: Vec<i32>,
        #[case] expected_msg: &str,
    ) {
        let decoder = super::VariableDecoder::default();
        let num_values = (bad_offsets.len() - 1) as u64;
        let block = super::VariableWidthBlock {
            data: LanceBuffer::from(b"abcd".to_vec()),
            offsets: LanceBuffer::reinterpret_vec(bad_offsets),
            bits_per_offset: 32,
            num_values,
            block_info: super::BlockInfo::new(),
        };
        let mut out_data = Vec::new();
        let mut out_offsets = super::VariableWidthOffsets::U32(vec![0]);
        let err = <super::VariableDecoder as super::VariablePerValueDecompressor>::decompress_into(
            &decoder,
            block,
            &mut out_data,
            &mut out_offsets,
        )
        .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains(expected_msg), "{err}");
    }

    fn encode_legacy_binary_chunk(values: &[&[u8]], bits_per_offset: u8) -> LanceBuffer {
        let num_values = values.len();
        let bytes_per_offset = usize::from(bits_per_offset / 8);
        let data_start = (num_values + 1) * bytes_per_offset;
        let payload_len: usize = values.iter().map(|v| v.len()).sum();
        let mut buf = Vec::with_capacity(data_start + payload_len);
        let mut offset = data_start as u64;
        for &v in values {
            if bits_per_offset == 32 {
                buf.extend_from_slice(&(offset as u32).to_le_bytes());
            } else {
                buf.extend_from_slice(&offset.to_le_bytes());
            }
            offset += v.len() as u64;
        }
        if bits_per_offset == 32 {
            buf.extend_from_slice(&(offset as u32).to_le_bytes());
        } else {
            buf.extend_from_slice(&offset.to_le_bytes());
        }
        for &v in values {
            buf.extend_from_slice(v);
        }
        let aligned = buf.len().next_multiple_of(bytes_per_offset);
        buf.resize(aligned, 0);
        LanceBuffer::from(buf)
    }

    #[cfg(feature = "lz4")]
    fn encode_generic_binary_chunk(
        values: &[&[u8]],
        bits_per_offset: u8,
    ) -> (super::BinaryMiniBlockDecompressor, Vec<LanceBuffer>) {
        let mut payload = Vec::new();
        let mut offsets_u32 = Vec::with_capacity(values.len() + 1);
        let mut offsets_u64 = Vec::with_capacity(values.len() + 1);
        offsets_u32.push(0_u32);
        offsets_u64.push(0_u64);
        for &v in values {
            payload.extend_from_slice(v);
            offsets_u32.push(payload.len() as u32);
            offsets_u64.push(payload.len() as u64);
        }
        let offsets_bytes = if bits_per_offset == 32 {
            offsets_u32
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        } else {
            offsets_u64
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let mut compressed = Vec::new();
        let cfg = crate::encodings::physical::block::CompressionConfig::new(
            crate::encodings::physical::block::CompressionScheme::Lz4,
            None,
        );
        let codec = crate::encodings::physical::block::GeneralBufferCompressor::get_compressor(cfg)
            .unwrap();
        codec.compress(&offsets_bytes, &mut compressed).unwrap();
        let offset_meta =
            EncodingUtils::wrapped(cfg, EncodingUtils::flat(u64::from(bits_per_offset))).unwrap();
        let dec = super::BinaryMiniBlockDecompressor::from_variable(&metadata::Variable {
            offsets: Some(Box::new(offset_meta)),
        })
        .unwrap();
        (
            dec,
            vec![LanceBuffer::from(compressed), LanceBuffer::from(payload)],
        )
    }

    #[rstest::rstest]
    #[case::legacy_32(false, 32)]
    #[case::legacy_64(false, 64)]
    #[cfg_attr(feature = "lz4", case::generic_32(true, 32))]
    #[cfg_attr(feature = "lz4", case::generic_64(true, 64))]
    fn test_binary_miniblock_plan_variable_ranges_and_decompress_into(
        #[case] generic: bool,
        #[case] bits_per_offset: u8,
    ) {
        use crate::compression::MiniBlockDecompressor;

        let values: Vec<&[u8]> = vec![b"alpha", b"", b"be", b"gamma!", b"z"];
        let (dec, buffers) = if generic {
            #[cfg(feature = "lz4")]
            {
                encode_generic_binary_chunk(&values, bits_per_offset)
            }
            #[cfg(not(feature = "lz4"))]
            {
                unreachable!("generic cases require lz4")
            }
        } else {
            (
                super::BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap(),
                vec![encode_legacy_binary_chunk(&values, bits_per_offset)],
            )
        };

        let ranges = [0..2, 3..5, 5..5, 1..1, 2..3];
        let expected: Vec<&[u8]> = ranges
            .iter()
            .flat_map(|r| &values[r.start as usize..r.end as usize])
            .copied()
            .collect();
        let expected_bytes: usize = expected.iter().map(|v| v.len()).sum();

        let (cached_bits, cached_bytes, cached_selected) = dec
            .plan_variable_ranges(&buffers, values.len() as u64, &ranges)
            .unwrap();
        assert_eq!(
            (cached_bits, cached_bytes),
            (bits_per_offset, expected_bytes as u64)
        );
        assert_eq!(cached_selected.is_some(), generic);
        if let Some(selected) = cached_selected {
            assert_eq!(selected.num_values, expected.len() as u64);
            assert_eq!(selected.bits_per_offset, bits_per_offset);
            assert_eq!(
                selected.offsets.len(),
                (expected.len() + 1) * usize::from(bits_per_offset / 8)
            );
            assert_eq!(
                selected.spans.iter().map(|s| s.len()).sum::<usize>(),
                expected_bytes
            );
            let mut d = b"pre".to_vec();
            let mut o = if bits_per_offset == 32 {
                super::VariableWidthOffsets::U32(vec![0, 3])
            } else {
                super::VariableWidthOffsets::U64(vec![0, 3])
            };
            super::append_selected_variable_ranges(&selected, &mut d, &mut o).unwrap();
            assert_eq!(d.len(), 3 + expected_bytes);
            match o {
                super::VariableWidthOffsets::U32(offs) => {
                    assert_eq!(offs.len(), 2 + expected.len())
                }
                super::VariableWidthOffsets::U64(offs) => {
                    assert_eq!(offs.len(), 2 + expected.len())
                }
            }
        }
        // Verify sparse generic planning does not retain unselected offsets.
        #[cfg(feature = "lz4")]
        if generic {
            let many: Vec<&[u8]> = vec![b"x"; 1024];
            let (sparse_dec, sparse_bufs) = encode_generic_binary_chunk(&many, bits_per_offset);
            let (_, sparse_bytes, sparse_selected) = sparse_dec
                .plan_variable_ranges(&sparse_bufs, 1024, &[512..513])
                .unwrap();
            assert_eq!(sparse_bytes, 1);
            let selected = sparse_selected.unwrap();
            assert_eq!(selected.num_values, 1);
            assert_eq!(selected.data.len(), 1);
            assert_eq!(selected.spans, vec![0..1]);
            assert_eq!(selected.offsets.len(), 2 * usize::from(bits_per_offset / 8));
        }

        // Append after a non-zero starting prefix to verify offset rebasing.
        let mut out_data = b"pre".to_vec();
        let mut out_offsets = if bits_per_offset == 32 {
            super::VariableWidthOffsets::U32(vec![0, 3])
        } else {
            super::VariableWidthOffsets::U64(vec![0, 3])
        };
        dec.decompress_ranges_into(
            buffers.clone(),
            values.len() as u64,
            &ranges,
            &mut out_data,
            &mut out_offsets,
        )
        .unwrap();
        let mut want_data = b"pre".to_vec();
        let mut want_offsets = vec![0_u64, 3];
        for &v in &expected {
            want_data.extend_from_slice(v);
            want_offsets.push(want_data.len() as u64);
        }
        assert_eq!(out_data, want_data);
        match out_offsets {
            super::VariableWidthOffsets::U32(offs) => {
                assert_eq!(
                    offs.into_iter().map(u64::from).collect::<Vec<_>>(),
                    want_offsets
                );
            }
            super::VariableWidthOffsets::U64(offs) => assert_eq!(offs, want_offsets),
        }

        // Empty ranges and zero-length ranges on empty (num_values == 0) chunk.
        let (empty_dec, empty_bufs) = if generic {
            #[cfg(feature = "lz4")]
            {
                encode_generic_binary_chunk(&[], bits_per_offset)
            }
            #[cfg(not(feature = "lz4"))]
            {
                unreachable!("generic cases require lz4")
            }
        } else {
            (
                super::BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap(),
                vec![encode_legacy_binary_chunk(&[], bits_per_offset)],
            )
        };
        for empty_ranges in [&[][..], &[0..0][..]] {
            let (empty_bits, empty_bytes, empty_selected) = empty_dec
                .plan_variable_ranges(&empty_bufs, 0, empty_ranges)
                .unwrap();
            assert_eq!((empty_bits, empty_bytes), (bits_per_offset, 0));
            if let Some(selected) = empty_selected {
                assert_eq!(selected.num_values, 0);
                assert!(selected.spans.is_empty());
            }
            let mut d = Vec::new();
            let mut o = if bits_per_offset == 32 {
                super::VariableWidthOffsets::U32(vec![0])
            } else {
                super::VariableWidthOffsets::U64(vec![0])
            };
            empty_dec
                .decompress_ranges_into(empty_bufs.clone(), 0, empty_ranges, &mut d, &mut o)
                .unwrap();
            assert!(d.is_empty());
        }

        // Reversed and out-of-bounds ranges fail cleanly.
        #[allow(clippy::reversed_empty_ranges)]
        for bad in [&[3..2][..], &[0..6][..]] {
            assert!(
                dec.plan_variable_ranges(&buffers, values.len() as u64, bad)
                    .is_none()
            );
            let mut d = Vec::new();
            let mut o = if bits_per_offset == 32 {
                super::VariableWidthOffsets::U32(vec![0])
            } else {
                super::VariableWidthOffsets::U64(vec![0])
            };
            assert!(
                dec.decompress_ranges_into(
                    buffers.clone(),
                    values.len() as u64,
                    bad,
                    &mut d,
                    &mut o
                )
                .is_err()
            );
        }

        // Mismatched VariableWidthOffsets variant fails cleanly with InvalidInput.
        let mut d = Vec::new();
        let mut wrong = if bits_per_offset == 32 {
            super::VariableWidthOffsets::U64(vec![0])
        } else {
            super::VariableWidthOffsets::U32(vec![0])
        };
        let err = dec
            .decompress_ranges_into(
                buffers.clone(),
                values.len() as u64,
                &[0..1],
                &mut d,
                &mut wrong,
            )
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");

        // Empty out_offsets (missing base offset) fails cleanly with InvalidInput.
        let mut empty_off = if bits_per_offset == 32 {
            super::VariableWidthOffsets::U32(vec![])
        } else {
            super::VariableWidthOffsets::U64(vec![])
        };
        let err = dec
            .decompress_ranges_into(
                buffers,
                values.len() as u64,
                &[0..1],
                &mut d,
                &mut empty_off,
            )
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    }

    #[test]
    fn test_binary_miniblock_ranges_reject_corrupt_legacy_and_overflow() {
        use crate::compression::MiniBlockDecompressor;

        let dec32 = super::BinaryMiniBlockDecompressor::new(32).unwrap();
        // Truncated offset table (needs 3 offsets = 12 bytes, only 8 bytes).
        let truncated = vec![LanceBuffer::from(vec![0_u8; 8])];
        assert!(dec32.plan_variable_ranges(&truncated, 2, &[0..1]).is_none());
        let mut d = Vec::new();
        let mut o = super::VariableWidthOffsets::U32(vec![0]);
        assert!(matches!(
            dec32.decompress_ranges_into(truncated, 2, &[0..1], &mut d, &mut o),
            Err(Error::CorruptFile { .. })
        ));

        // Non-monotonic offsets: [12, 16, 14] + 4 bytes payload.
        let mut non_mono = Vec::new();
        for off in [12_u32, 16, 14] {
            non_mono.extend_from_slice(&off.to_le_bytes());
        }
        non_mono.extend_from_slice(b"abcd");
        let non_mono = vec![LanceBuffer::from(non_mono)];
        assert!(dec32.plan_variable_ranges(&non_mono, 2, &[0..2]).is_none());
        let mut d = Vec::new();
        let mut o = super::VariableWidthOffsets::U32(vec![0]);
        assert!(matches!(
            dec32.decompress_ranges_into(non_mono, 2, &[0..2], &mut d, &mut o),
            Err(Error::CorruptFile { .. })
        ));

        // Out-of-bounds offset: [8, 20] in a 12-byte chunk.
        let mut oob = Vec::new();
        for off in [8_u32, 20] {
            oob.extend_from_slice(&off.to_le_bytes());
        }
        oob.extend_from_slice(b"abcd");
        let oob = vec![LanceBuffer::from(oob)];
        assert!(dec32.plan_variable_ranges(&oob, 1, &[0..1]).is_none());
        let mut d = Vec::new();
        let mut o = super::VariableWidthOffsets::U32(vec![0]);
        assert!(matches!(
            dec32.decompress_ranges_into(oob, 1, &[0..1], &mut d, &mut o),
            Err(Error::CorruptFile { .. })
        ));

        // Base-offset mismatch with out_data.len() rejects cleanly without mutating output.
        let valid = vec![encode_legacy_binary_chunk(&[b"abcd"], 32)];
        let mut d = b"xx".to_vec();
        let mut o = super::VariableWidthOffsets::U32(vec![0, 1]);
        let err = dec32
            .decompress_ranges_into(valid, 1, &[0..1], &mut d, &mut o)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert_eq!(d, b"xx");
    }

    #[cfg(feature = "lz4")]
    #[test]
    fn test_binary_miniblock_ranges_reject_corrupt_generic() {
        use crate::compression::MiniBlockDecompressor;

        let make_generic = |offsets: &[u32], payload: &[u8]| {
            let offsets_bytes: Vec<u8> = offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut compressed = Vec::new();
            let cfg = crate::encodings::physical::block::CompressionConfig::new(
                crate::encodings::physical::block::CompressionScheme::Lz4,
                None,
            );
            crate::encodings::physical::block::GeneralBufferCompressor::get_compressor(cfg)
                .unwrap()
                .compress(&offsets_bytes, &mut compressed)
                .unwrap();
            let meta = EncodingUtils::wrapped(cfg, EncodingUtils::flat(32)).unwrap();
            let dec = super::BinaryMiniBlockDecompressor::from_variable(&metadata::Variable {
                offsets: Some(Box::new(meta)),
            })
            .unwrap();
            (
                dec,
                vec![
                    LanceBuffer::from(compressed),
                    LanceBuffer::from(payload.to_vec()),
                ],
            )
        };

        for (offsets, payload, num_values) in [
            // Non-monotonic offsets
            (&[0_u32, 3, 2][..], b"abc".as_slice(), 2_u64),
            // Out-of-bounds final offset
            (&[0_u32, 5][..], b"abc".as_slice(), 1_u64),
            // Truncated offset table (only 2 offsets for num_values=2)
            (&[0_u32, 1][..], b"abc".as_slice(), 2_u64),
        ] {
            let (dec, bufs) = make_generic(offsets, payload);
            assert!(
                dec.plan_variable_ranges(&bufs, num_values, &[0..1])
                    .is_none()
            );
            let mut d = Vec::new();
            let mut o = super::VariableWidthOffsets::U32(vec![0]);
            let err = dec
                .decompress_ranges_into(bufs, num_values, &[0..1], &mut d, &mut o)
                .unwrap_err();
            assert!(
                matches!(err, Error::CorruptFile { .. } | Error::InvalidInput { .. }),
                "{err:?}"
            );
        }
    }

    #[cfg(feature = "lz4")]
    #[rstest]
    #[case::generic_32(32)]
    #[case::generic_64(64)]
    fn test_binary_miniblock_disjoint_generic_plan_zero_copy(#[case] bits_per_offset: u8) {
        use crate::compression::MiniBlockDecompressor;

        let values: Vec<&[u8]> = vec![b"alpha", b"beta", b"gamma", b"delta"];
        let (dec, buffers) = encode_generic_binary_chunk(&values, bits_per_offset);

        // Disjoint in-order selection: ["alpha", "gamma"], skipping "beta" and "delta".
        let (bits, exact_bytes, selected) = dec
            .plan_variable_ranges(&buffers, 4, &[0..1, 2..3])
            .unwrap();
        assert_eq!((bits, exact_bytes), (bits_per_offset, 10));
        let selected = selected.unwrap();
        assert_eq!(selected.num_values, 2);
        assert_eq!(selected.bits_per_offset, bits_per_offset);
        assert_eq!(selected.spans, vec![0..5, 9..14]);
        // Zero-copy view into the source payload buffer (no intermediate payload copy).
        assert_eq!(selected.data.as_ptr(), buffers[1].as_ptr());
        let expected_offsets = vec![0_u64, 5, 10];
        if bits_per_offset == 32 {
            let offs = selected.offsets.borrow_to_typed_slice::<u32>();
            assert_eq!(
                offs.as_ref()
                    .iter()
                    .map(|&v| u64::from(v))
                    .collect::<Vec<_>>(),
                expected_offsets
            );
        } else {
            let offs = selected.offsets.borrow_to_typed_slice::<u64>();
            assert_eq!(offs.as_ref(), expected_offsets.as_slice());
        }
        let mut out_data = b"pre".to_vec();
        let mut out_offsets = if bits_per_offset == 32 {
            super::VariableWidthOffsets::U32(vec![0, 3])
        } else {
            super::VariableWidthOffsets::U64(vec![0, 3])
        };
        super::append_selected_variable_ranges(&selected, &mut out_data, &mut out_offsets).unwrap();
        assert_eq!(out_data, b"prealphagamma");
        match out_offsets {
            super::VariableWidthOffsets::U32(offs) => {
                assert_eq!(offs, vec![0, 3, 8, 13]);
            }
            super::VariableWidthOffsets::U64(offs) => {
                assert_eq!(offs, vec![0, 3, 8, 13]);
            }
        }

        // Disjoint out-of-order selection: ["gamma", "alpha"].
        let (bits, exact_bytes, selected_rev) = dec
            .plan_variable_ranges(&buffers, 4, &[2..3, 0..1])
            .unwrap();
        assert_eq!((bits, exact_bytes), (bits_per_offset, 10));
        let selected_rev = selected_rev.unwrap();
        assert_eq!(selected_rev.spans, vec![9..14, 0..5]);
        assert_eq!(selected_rev.data.as_ptr(), buffers[1].as_ptr());
        let mut out_data_rev = b"pre".to_vec();
        let mut out_offsets_rev = if bits_per_offset == 32 {
            super::VariableWidthOffsets::U32(vec![0, 3])
        } else {
            super::VariableWidthOffsets::U64(vec![0, 3])
        };
        super::append_selected_variable_ranges(
            &selected_rev,
            &mut out_data_rev,
            &mut out_offsets_rev,
        )
        .unwrap();
        assert_eq!(out_data_rev, b"pregammaalpha");
        match out_offsets_rev {
            super::VariableWidthOffsets::U32(offs) => {
                assert_eq!(offs, vec![0, 3, 8, 13]);
            }
            super::VariableWidthOffsets::U64(offs) => {
                assert_eq!(offs, vec![0, 3, 8, 13]);
            }
        }
    }

    #[test]
    fn test_parse_aim_minichunk_size() {
        assert_eq!(super::parse_aim_minichunk_size("8192"), 8192);
        assert_eq!(super::parse_aim_minichunk_size(" 2048 \n"), 2048);
        assert_eq!(
            super::parse_aim_minichunk_size("0"),
            super::DEFAULT_AIM_MINICHUNK_SIZE
        );
        assert_eq!(
            super::parse_aim_minichunk_size("-1024"),
            super::DEFAULT_AIM_MINICHUNK_SIZE
        );
        assert_eq!(
            super::parse_aim_minichunk_size("invalid"),
            super::DEFAULT_AIM_MINICHUNK_SIZE
        );
    }
}
