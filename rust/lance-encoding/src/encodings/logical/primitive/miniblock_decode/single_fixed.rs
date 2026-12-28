// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::iter;
use std::ops::Range;

use arrow_buffer::{Buffer, MutableBuffer};
use lance_core::Result;
use lance_core::error::Error;
use lance_core::utils::bit::pad_bytes;

use super::{DecodeMiniBlockTask, MINIBLOCK_ALIGNMENT};
use crate::buffer::LanceBuffer;
use crate::data::{BlockInfo, DataBlock, DictionaryDataBlock, FixedWidthDataBlock};
use crate::decoder::DecodedPage;
use crate::repdef::{LevelBuffer, RepDefUnraveler};

/// Maximum number of value buffers supported by the stack-allocated single-fixed
/// mini-block chunk splitter (covers Value/BSS/IntegerBitpacking=1, ALP=4).
pub(super) const MAX_SINGLE_FIXED_BUFFERS: usize = 4;

/// Maximum number of scattered rows within one chunk decoded via
/// [`crate::compression::MiniBlockDecompressor::decompress_single_fixed`]. Larger
/// contiguous ranges continue to use
/// [`crate::compression::MiniBlockDecompressor::decompress_range`].
const MAX_SINGLE_FIXED_ROWS_PER_CHUNK: u64 = 8;

/// Upper bound on upfront output buffer pre-allocation before chunk payloads are decoded.
const MAX_INITIAL_SINGLE_FIXED_BYTES: usize = 64 * 1024;

/// Zero-allocation slice view over a single mini-block chunk's sections (no `rep`).
struct MiniBlockChunkSlices<'a> {
    num_levels: u16,
    def_range: Option<Range<usize>>,
    value_ranges: [Range<usize>; MAX_SINGLE_FIXED_BUFFERS],
    value_buffers: [&'a [u8]; MAX_SINGLE_FIXED_BUFFERS],
    num_value_buffers: usize,
}

impl DecodeMiniBlockTask {
    fn split_miniblock_chunk_slices<'a>(
        buf: &'a [u8],
        has_def: bool,
        num_buffers: usize,
        has_large_chunk: bool,
    ) -> Result<MiniBlockChunkSlices<'a>> {
        debug_assert!(num_buffers <= MAX_SINGLE_FIXED_BUFFERS);
        let read_size = if has_large_chunk { 4usize } else { 2usize };
        let header_size = num_buffers
            .checked_mul(read_size)
            .and_then(|size| size.checked_add(2 + 2 * usize::from(has_def)));
        if header_size.is_none_or(|size| size > buf.len()) {
            return Err(Error::corrupt_file_named(
                "miniblock_levels",
                "truncated mini-block header",
            ));
        }
        let mut offset = 0usize;
        let num_levels = u16::from_le_bytes([buf[offset], buf[offset + 1]]);
        offset += 2;

        let def_size = if has_def {
            let size = u16::from_le_bytes([buf[offset], buf[offset + 1]]) as usize;
            offset += 2;
            Some(size)
        } else {
            None
        };

        let mut buffer_sizes = [0usize; MAX_SINGLE_FIXED_BUFFERS];
        for slot in buffer_sizes.iter_mut().take(num_buffers) {
            *slot = if has_large_chunk {
                u32::from_le_bytes([
                    buf[offset],
                    buf[offset + 1],
                    buf[offset + 2],
                    buf[offset + 3],
                ]) as usize
            } else {
                u16::from_le_bytes([buf[offset], buf[offset + 1]]) as usize
            };
            offset += read_size;
        }

        offset += pad_bytes::<MINIBLOCK_ALIGNMENT>(offset);

        let take_range = |offset: &mut usize, size: usize| -> Result<Range<usize>> {
            let start = *offset;
            let end = start
                .checked_add(size)
                .filter(|end| *end <= buf.len())
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "miniblock_levels",
                        format!(
                            "mini-block buffer at {start} with {size} bytes exceeds chunk size {}",
                            buf.len()
                        ),
                    )
                })?;
            *offset = end
                .checked_add(pad_bytes::<MINIBLOCK_ALIGNMENT>(end))
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "miniblock_levels",
                        "mini-block buffer alignment overflow",
                    )
                })?;
            Ok(start..end)
        };

        let def_range = def_size
            .map(|size| take_range(&mut offset, size))
            .transpose()?;

        let mut value_ranges = std::array::from_fn(|_| 0..0);
        let mut value_buffers = [&[][..]; MAX_SINGLE_FIXED_BUFFERS];
        for i in 0..num_buffers {
            let range = take_range(&mut offset, buffer_sizes[i])?;
            value_buffers[i] = &buf[range.clone()];
            value_ranges[i] = range;
        }

        Ok(MiniBlockChunkSlices {
            num_levels,
            def_range,
            value_ranges,
            value_buffers,
            num_value_buffers: num_buffers,
        })
    }

    pub(super) fn has_single_fixed_work(&self) -> bool {
        self.groups().any(|(_, group)| {
            let rows = group
                .iter()
                .fold(0_u64, |acc, inst| acc.saturating_add(inst.rows_to_take));
            rows == 1 || (group.len() > 1 && rows <= MAX_SINGLE_FIXED_ROWS_PER_CHUNK)
        })
    }

    pub(super) fn decode_single_fixed_values(&self, value_bytes: usize) -> Result<DecodedPage> {
        if value_bytes == 0 {
            return Err(Error::internal("single-fixed value width must be non-zero"));
        }
        let bits_per_value = (value_bytes as u64).checked_mul(8).ok_or_else(|| {
            Error::corrupt_file_named("mini-block", "single-fixed value bit width overflow")
        })?;

        // Validate every instruction's range against its chunk cardinality and sum
        // `num_values` over the exact groups that will be decoded before allocating
        // the output buffer so corrupt selections fail cleanly without OOM.
        let mut num_values = 0_u64;
        for (chunk, group) in self.groups() {
            for inst in group {
                let start = inst
                    .rows_to_skip
                    .checked_add(inst.chunk_instructions.rows_to_skip)
                    .ok_or_else(|| {
                        Error::corrupt_file_named("mini-block", "selection start overflow")
                    })?;
                let end = start.checked_add(inst.rows_to_take).ok_or_else(|| {
                    Error::corrupt_file_named("mini-block", "selection end overflow")
                })?;
                if end > chunk.items_in_chunk {
                    return Err(Error::internal(format!(
                        "Item range {:?} is greater than chunk items in chunk {:?}",
                        start..end,
                        chunk.items_in_chunk
                    )));
                }
                num_values = num_values.checked_add(inst.rows_to_take).ok_or_else(|| {
                    Error::corrupt_file_named("mini-block", "selected value count overflow")
                })?;
            }
        }
        let total_rows = usize::try_from(num_values).map_err(|_| {
            Error::corrupt_file_named("mini-block", "selected value count exceeds usize")
        })?;
        let output_bytes = total_rows.checked_mul(value_bytes).ok_or_else(|| {
            Error::corrupt_file_named("mini-block", "decoded output size overflow")
        })?;
        if std::alloc::Layout::from_size_align(output_bytes, arrow_buffer::alloc::ALIGNMENT)
            .is_err()
        {
            return Err(Error::corrupt_file_named(
                "mini-block",
                format!("decoded output size {output_bytes} exceeds allocator layout limit"),
            ));
        }

        // Use an exact-sized Arrow-aligned buffer for typical point-take outputs (<= 64 KiB)
        // to avoid rounding tiny outputs up to 64 bytes while still capping upfront allocation
        // before chunk payloads are validated.
        let mut output = if output_bytes <= MAX_INITIAL_SINGLE_FIXED_BYTES {
            let mut buf = MutableBuffer::from_len_zeroed(output_bytes);
            buf.truncate(0);
            buf
        } else {
            MutableBuffer::with_capacity(MAX_INITIAL_SINGLE_FIXED_BYTES)
        };
        let mut defbuf: Option<LevelBuffer> = None;
        let mut level_offset = 0usize;
        let num_buffers = self.num_buffers as usize;
        let has_def = self.def_decompressor.is_some();

        for (chunk, group) in self.groups() {
            let slices = Self::split_miniblock_chunk_slices(
                chunk.data.as_ref(),
                has_def,
                num_buffers,
                self.has_large_chunk,
            )?;

            let mut group_rows = 0_u64;
            let mut min_item = u64::MAX;
            let mut max_item = 0_u64;
            for inst in group {
                let start = inst.rows_to_skip + inst.chunk_instructions.rows_to_skip;
                let end = start + inst.rows_to_take;
                group_rows += inst.rows_to_take;
                if start < end {
                    min_item = min_item.min(start);
                    max_item = max_item.max(end);
                }
            }
            let use_single = group_rows == 1
                || (group.len() > 1 && group_rows <= MAX_SINGLE_FIXED_ROWS_PER_CHUNK);

            if let Some(def_decompressor) = &self.def_decompressor {
                let def_lance = slices
                    .def_range
                    .as_ref()
                    .map(|r| chunk.data.slice_with_length(r.start, r.len()));
                let num_levels = Self::resolve_num_levels(
                    None,
                    None,
                    Some(def_decompressor.as_ref()),
                    def_lance.as_ref(),
                    slices.num_levels,
                )?;
                for inst in group {
                    let start = inst.rows_to_skip + inst.chunk_instructions.rows_to_skip;
                    let end = start + inst.rows_to_take;
                    if end > num_levels {
                        return Err(Error::corrupt_file_named(
                            "miniblock_levels",
                            format!(
                                "level selection {}..{} exceeds {} decoded definition levels",
                                start, end, num_levels
                            ),
                        ));
                    }
                }
                if group_rows > 0 {
                    let mut single_levels_ok = false;
                    if use_single && let Some(def_bytes) = def_lance.as_ref() {
                        let mut level_scratch = [0u16; MAX_SINGLE_FIXED_ROWS_PER_CHUNK as usize];
                        let mut count = 0usize;
                        let mut all_supported = true;
                        'single_def: for inst in group {
                            let start = inst.rows_to_skip + inst.chunk_instructions.rows_to_skip;
                            let end = start + inst.rows_to_take;
                            for row_idx in start..end {
                                let Some(res) = def_decompressor.decompress_single_u16(
                                    def_bytes.as_ref(),
                                    num_levels,
                                    row_idx as usize,
                                ) else {
                                    all_supported = false;
                                    break 'single_def;
                                };
                                level_scratch[count] = res?;
                                count += 1;
                            }
                        }
                        if all_supported {
                            let levels_slice = &level_scratch[..count];
                            if let Some(levels) = &mut defbuf {
                                levels.extend_from_slice(levels_slice);
                            } else if levels_slice.iter().any(|&lvl| lvl != 0) {
                                let mut levels = LevelBuffer::with_capacity(level_offset + count);
                                levels.extend(iter::repeat_n(0, level_offset));
                                levels.extend_from_slice(levels_slice);
                                defbuf = Some(levels);
                            }
                            level_offset += count;
                            single_levels_ok = true;
                        }
                    }
                    if !single_levels_ok {
                        let def = def_lance
                            .map(|def_bytes| {
                                Self::decode_levels(
                                    def_decompressor.as_ref(),
                                    def_bytes,
                                    num_levels,
                                )
                            })
                            .transpose()?;
                        for inst in group {
                            let start = inst.rows_to_skip + inst.chunk_instructions.rows_to_skip;
                            let end = start + inst.rows_to_take;
                            Self::extend_levels(start..end, &mut defbuf, &def, level_offset);
                            level_offset += (end - start) as usize;
                        }
                    }
                }
            }

            if group_rows == 0 {
                continue;
            }

            let value_slices = &slices.value_buffers[..slices.num_value_buffers];
            let use_single_values = use_single
                && (group_rows == 1
                    || self
                        .value_decompressor
                        .single_fixed_is_random_access(value_slices));

            if use_single_values {
                let chunk_out_start = output.len();
                let group_bytes = (group_rows as usize) * value_bytes;
                output.resize(chunk_out_start + group_bytes, 0);
                let mut write_pos = chunk_out_start;
                let mut single_ok = true;
                {
                    let out_slice = output.as_slice_mut();
                    'single_val: for inst in group {
                        let start = inst.rows_to_skip + inst.chunk_instructions.rows_to_skip;
                        let end = start + inst.rows_to_take;
                        for row_idx in start..end {
                            match self.value_decompressor.decompress_single_fixed(
                                value_slices,
                                chunk.items_in_chunk,
                                row_idx,
                                &mut out_slice[write_pos..write_pos + value_bytes],
                            ) {
                                Some(Ok(())) => write_pos += value_bytes,
                                Some(Err(err)) => return Err(err),
                                None => {
                                    single_ok = false;
                                    break 'single_val;
                                }
                            }
                        }
                    }
                }
                if single_ok {
                    continue;
                }
                output.truncate(chunk_out_start);
            }

            let value_buffers: Vec<LanceBuffer> = slices.value_ranges[..slices.num_value_buffers]
                .iter()
                .map(|r| chunk.data.slice_with_length(r.start, r.len()))
                .collect();
            let sub_values = self.value_decompressor.decompress_range(
                value_buffers,
                chunk.items_in_chunk,
                min_item..max_item,
            )?;
            let DataBlock::FixedWidth(fixed) = sub_values else {
                return Err(Error::internal(format!(
                    "Expected FixedWidth DataBlock from single-fixed codec fallback, got {:?}",
                    sub_values
                )));
            };
            if fixed.bits_per_value != bits_per_value {
                return Err(Error::internal(format!(
                    "Expected {bits_per_value}-bit FixedWidth block, got {}-bit",
                    fixed.bits_per_value
                )));
            }
            let expected_range_bytes = usize::try_from(max_item - min_item)
                .ok()
                .and_then(|rows| rows.checked_mul(value_bytes))
                .ok_or_else(|| {
                    Error::corrupt_file_named("mini-block", "decoded range size overflow")
                })?;
            let src = fixed.data.as_ref();
            if src.len() != expected_range_bytes {
                return Err(Error::corrupt_file_named(
                    "mini-block",
                    format!(
                        "decoded range buffer has {} bytes, expected {expected_range_bytes}",
                        src.len()
                    ),
                ));
            }
            for inst in group {
                if inst.rows_to_take == 0 {
                    continue;
                }
                let start = inst.rows_to_skip + inst.chunk_instructions.rows_to_skip;
                let rel_start = (start - min_item) as usize * value_bytes;
                let byte_len = inst.rows_to_take as usize * value_bytes;
                output.extend_from_slice(&src[rel_start..rel_start + byte_len]);
            }
        }

        debug_assert_eq!(output.len(), output_bytes);
        let fixed = FixedWidthDataBlock {
            data: LanceBuffer::from(Buffer::from(output)),
            bits_per_value,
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
}
