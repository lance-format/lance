// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bitpacking encodings
//!
//! These encodings look for unused higher order bits and discard them.  For example, if we
//! have a u32 array and all values are between 0 and 5000 then we only need 12 bits to store
//! each value.  The encoding will discard the upper 20 bits and only store 12 bits.
//!
//! This is a simple encoding that works well for data that has a small range.
//!
//! In order to decode the values we need to know the bit width of the values.  This can be stored
//! inline with the data (miniblock) or in the encoding description, out of line (full zip).
//!
//! The encoding is transparent because the output has a fixed width (just like the input) and
//! we can easily jump to the correct value.

use arrow_array::types::UInt64Type;
use arrow_array::{Array, PrimitiveArray};
use arrow_buffer::ArrowNativeType;
use lance_bitpacking::BitPackingUninit;
use std::{borrow::Cow, ops::Range};

use lance_core::{Error, Result};

use crate::buffer::LanceBuffer;
use crate::compression::{
    BlockCompressor, BlockDecompressor, MiniBlockDecompressor, require_block_payload,
};
use crate::data::BlockInfo;
use crate::data::{DataBlock, FixedWidthDataBlock};
use crate::encodings::logical::primitive::miniblock::{
    MiniBlockChunk, MiniBlockCompressed, MiniBlockCompressionContext, MiniBlockCompressor,
};
use crate::encodings::physical::try_vec_with_capacity;
use crate::format::metadata::CompressiveEncoding;
use crate::format::{EncodingUtils, metadata};
use crate::statistics::{GetStat, Stat};
use bytemuck::Pod;

pub(crate) const LOG_ELEMS_PER_CHUNK: u8 = 10;
/// Number of values encoded in each inline bitpacking chunk.
pub const ELEMS_PER_CHUNK: u64 = 1 << LOG_ELEMS_PER_CHUNK;

pub(crate) fn out_of_line_payload_byte_lengths(
    num_values: u64,
    uncompressed_bit_width: u64,
    compressed_bit_width: u64,
) -> Result<[u64; 2]> {
    if !matches!(uncompressed_bit_width, 8 | 16 | 32 | 64) {
        return Err(Error::invalid_input(format!(
            "Out-of-line bitpacking requires an 8, 16, 32, or 64-bit word, got {uncompressed_bit_width}"
        )));
    }
    if compressed_bit_width > uncompressed_bit_width {
        return Err(Error::invalid_input(format!(
            "Out-of-line bitpacking width {compressed_bit_width} is invalid for {uncompressed_bit_width}-bit values"
        )));
    }
    let word_bytes = uncompressed_bit_width / 8;
    let bytes_per_chunk =
        (ELEMS_PER_CHUNK * compressed_bit_width).div_ceil(uncompressed_bit_width) * word_bytes;
    let full_chunk_bytes = (num_values / ELEMS_PER_CHUNK)
        .checked_mul(bytes_per_chunk)
        .ok_or_else(|| Error::invalid_input("Bitpacking payload byte length overflows u64"))?;
    let tail_values = num_values % ELEMS_PER_CHUNK;
    let raw_tail_bytes = full_chunk_bytes
        .checked_add(tail_values * word_bytes)
        .ok_or_else(|| Error::invalid_input("Bitpacking payload byte length overflows u64"))?;
    let padded_tail_bytes = full_chunk_bytes
        .checked_add(if tail_values > 0 { bytes_per_chunk } else { 0 })
        .ok_or_else(|| Error::invalid_input("Bitpacking payload byte length overflows u64"))?;
    Ok([raw_tail_bytes, padded_tail_bytes])
}

#[derive(Debug, Default)]
pub struct InlineBitpacking {
    uncompressed_bit_width: u64,
}

impl InlineBitpacking {
    pub fn new(uncompressed_bit_width: u64) -> Self {
        Self {
            uncompressed_bit_width,
        }
    }

    pub fn from_description(description: &metadata::InlineBitpacking) -> Self {
        Self {
            uncompressed_bit_width: description.uncompressed_bits_per_value,
        }
    }

    /// The minimum number of bytes required to actually get compression
    ///
    /// We have to compress in blocks of 1024 values.  For example, we can compress 500 2-byte (1000 bytes)
    /// values into 1024 2-bit values (256 bytes) for a win but we don't want to compress 10 2-byte values
    /// into 1024 2-bit values because that's not a win.
    pub fn min_size_bytes(compressed_bit_width: u64) -> u64 {
        (ELEMS_PER_CHUNK * compressed_bit_width).div_ceil(8)
    }

    /// Bitpacks a FixedWidthDataBlock into compressed chunks of 1024 values
    ///
    /// Each chunk can have a different bit width
    ///
    /// Each chunk has the compressed bit width stored inline in the chunk itself.
    fn bitpack_chunked<T: ArrowNativeType + BitPackingUninit>(
        data: FixedWidthDataBlock,
    ) -> MiniBlockCompressed {
        debug_assert!(data.num_values > 0);
        let data_buffer = data.data.borrow_to_typed_slice::<T>();
        let data_buffer = data_buffer.as_ref();

        let bit_widths = data.expect_stat(Stat::BitWidth);
        let bit_widths_array = bit_widths
            .as_any()
            .downcast_ref::<PrimitiveArray<UInt64Type>>()
            .unwrap();
        let bit_widths_slice = bit_widths_array.values().as_ref();
        let num_chunks = bit_widths_slice.len();
        debug_assert!(num_chunks > 0);
        let word_shift = data.bits_per_value.trailing_zeros();

        let total_size: usize = bit_widths_slice
            .iter()
            .map(|&bit_width| (((bit_width as usize) << LOG_ELEMS_PER_CHUNK) >> word_shift) + 1)
            .sum();

        let mut output: Vec<T> = Vec::with_capacity(total_size);
        let mut chunks = Vec::with_capacity(num_chunks);
        let has_tail = !data.num_values.is_multiple_of(ELEMS_PER_CHUNK);
        let num_full_chunks = if has_tail { num_chunks - 1 } else { num_chunks };

        for (i, &bw) in bit_widths_slice[..num_full_chunks].iter().enumerate() {
            let start_elem = i * ELEMS_PER_CHUNK as usize;
            let bit_width = bw as usize;
            let packed_chunk_size = (bit_width << LOG_ELEMS_PER_CHUNK) >> word_shift;
            output.push(T::from_usize(bit_width).unwrap());
            let output_len = output.len();
            // SAFETY: `chunk_data` picks `T` from `data.bits_per_value`, so `packed_chunk_size` is
            // exactly `1024 * bit_width / T` words for any width the kernel accepts (it panics on a
            // width above `T` before touching memory). The input is exactly 1024 values, and the
            // kernel initializes every output word before `set_len` exposes them.
            unsafe {
                BitPackingUninit::unchecked_pack_uninit(
                    bit_width,
                    &data_buffer[start_elem..][..ELEMS_PER_CHUNK as usize],
                    &mut output.spare_capacity_mut()[..packed_chunk_size],
                );
                output.set_len(output_len + packed_chunk_size);
            }
            chunks.push(MiniBlockChunk {
                buffer_sizes: vec![((1 + packed_chunk_size) * std::mem::size_of::<T>()) as u32],
                log_num_values: if i + 1 == num_chunks {
                    0
                } else {
                    LOG_ELEMS_PER_CHUNK
                },
            });
        }

        if has_tail {
            let last_chunk_elem_num = (data.num_values % ELEMS_PER_CHUNK) as usize;
            let mut last_chunk = [T::from_usize(0).unwrap(); ELEMS_PER_CHUNK as usize];
            last_chunk[..last_chunk_elem_num]
                .copy_from_slice(&data_buffer[data.num_values as usize - last_chunk_elem_num..]);
            let bit_width = bit_widths_slice[num_chunks - 1] as usize;
            let packed_chunk_size = (bit_width << LOG_ELEMS_PER_CHUNK) >> word_shift;
            output.push(T::from_usize(bit_width).unwrap());
            let output_len = output.len();
            // SAFETY: as for the full chunks above; `last_chunk` is padded to 1024 values.
            unsafe {
                BitPackingUninit::unchecked_pack_uninit(
                    bit_width,
                    &last_chunk,
                    &mut output.spare_capacity_mut()[..packed_chunk_size],
                );
                output.set_len(output_len + packed_chunk_size);
            }
            chunks.push(MiniBlockChunk {
                buffer_sizes: vec![((1 + packed_chunk_size) * std::mem::size_of::<T>()) as u32],
                log_num_values: 0,
            });
        }

        MiniBlockCompressed {
            data: vec![LanceBuffer::reinterpret_vec(output)],
            chunks,
            num_values: data.num_values,
        }
    }

    fn chunk_data(&self, data: FixedWidthDataBlock) -> (MiniBlockCompressed, CompressiveEncoding) {
        assert!(data.bits_per_value.is_multiple_of(8));
        assert_eq!(data.bits_per_value, self.uncompressed_bit_width);
        let bits_per_value = data.bits_per_value;
        let compressed = match bits_per_value {
            8 => Self::bitpack_chunked::<u8>(data),
            16 => Self::bitpack_chunked::<u16>(data),
            32 => Self::bitpack_chunked::<u32>(data),
            64 => Self::bitpack_chunked::<u64>(data),
            _ => unreachable!(),
        };
        (
            compressed,
            EncodingUtils::inline_bitpacking(
                bits_per_value,
                // TODO: Could potentially compress the data here
                None,
            ),
        )
    }

    #[inline]
    fn parse_chunk<T: ArrowNativeType + BitPackingUninit + Pod>(
        data: &[u8],
        num_values: u64,
    ) -> Result<(usize, Cow<'_, [T]>)> {
        let uncompressed_bit_width = std::mem::size_of::<T>() * 8;
        let word_size = std::mem::size_of::<T>();

        if data.len() < word_size {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!(
                    "Inline bitpacking chunk is too small for {}-byte header: {} bytes",
                    word_size,
                    data.len()
                ),
            ));
        }
        if !data.len().is_multiple_of(word_size) {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!(
                    "Inline bitpacking chunk size must be a multiple of {} bytes, got {} bytes",
                    word_size,
                    data.len()
                ),
            ));
        }
        if num_values > ELEMS_PER_CHUNK {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!(
                    "Inline bitpacking chunk has {} values, expected at most {}",
                    num_values, ELEMS_PER_CHUNK
                ),
            ));
        }

        let chunk_words = if data.as_ptr().align_offset(std::mem::align_of::<T>()) == 0 {
            Cow::Borrowed(bytemuck::cast_slice::<u8, T>(data))
        } else {
            Cow::Owned(bytemuck::pod_collect_to_vec::<u8, T>(data))
        };
        let bit_width_value = chunk_words[0].as_usize();
        if bit_width_value > uncompressed_bit_width {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!(
                    "Inline bitpacking width {} exceeds {}-bit values",
                    bit_width_value, uncompressed_bit_width
                ),
            ));
        }
        let chunk = &chunk_words[1..];
        // bit_width_value has already been verified to be <= uncompressed_bit_width
        // (8/16/32/64), so bit_width_value * ELEMS_PER_CHUNK (1024) can never
        // overflow usize on supported targets. Keep checked_mul as defense in depth.
        let expected_num_bits = bit_width_value
            .checked_mul(ELEMS_PER_CHUNK as usize)
            .ok_or_else(|| {
                Error::corrupt_file_named(
                    "inline_bitpacking",
                    format!(
                        "Inline bitpacking width {} overflows chunk bit count",
                        bit_width_value
                    ),
                )
            })?;
        let expected_num_bytes = expected_num_bits / 8;
        let actual_num_bytes = std::mem::size_of_val(chunk);
        if actual_num_bytes != expected_num_bytes {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!(
                    "Inline bitpacking payload has {} bytes, expected {} bytes for bit width {}",
                    actual_num_bytes, expected_num_bytes, bit_width_value
                ),
            ));
        }

        Ok((bit_width_value, chunk_words))
    }

    fn unchunk<T: ArrowNativeType + BitPackingUninit + Pod>(
        data: LanceBuffer,
        num_values: u64,
    ) -> Result<DataBlock> {
        let (bit_width_value, chunk_words) = Self::parse_chunk::<T>(&data, num_values)?;
        let mut decompressed = Vec::with_capacity(ELEMS_PER_CHUNK as usize);
        Self::unpack_chunk_into(bit_width_value, &chunk_words[1..], &mut decompressed);
        decompressed.truncate(num_values as usize);
        Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(decompressed),
            bits_per_value: (std::mem::size_of::<T>() * 8) as u64,
            num_values,
            block_info: BlockInfo::new(),
        }))
    }

    fn unpack_chunk_into<T: BitPackingUninit>(width: usize, packed: &[T], output: &mut Vec<T>) {
        let start = output.len();
        // SAFETY: the caller validates the width and packed length before calling this
        // method and reserves space for the full 1024 values initialized by the kernel.
        unsafe {
            BitPackingUninit::unchecked_unpack_uninit(
                width,
                packed,
                &mut output.spare_capacity_mut()[..ELEMS_PER_CHUNK as usize],
            );
            output.set_len(start + ELEMS_PER_CHUNK as usize);
        }
    }

    /// Decode the consecutive segments of an unstable 2.3 fixed-size-list leaf.
    #[cfg(feature = "bitpacking")]
    pub(crate) fn decompress_fsl_leaf(
        &self,
        data: LanceBuffer,
        num_values: u64,
    ) -> Result<DataBlock> {
        match self.uncompressed_bit_width {
            8 => Self::unchunk_segments::<u8>(&data, num_values),
            16 => Self::unchunk_segments::<u16>(&data, num_values),
            32 => Self::unchunk_segments::<u32>(&data, num_values),
            64 => Self::unchunk_segments::<u64>(&data, num_values),
            bits => Err(Error::invalid_input(format!(
                "Invalid FSL inline bitpacking width {bits}"
            ))),
        }
    }

    #[cfg(feature = "bitpacking")]
    fn unchunk_segments<T: ArrowNativeType + BitPackingUninit + Pod>(
        mut data: &[u8],
        num_values: u64,
    ) -> Result<DataBlock> {
        const BYTES_PER_PACKED_BIT: usize = ELEMS_PER_CHUNK as usize / 8;
        let word_bytes = std::mem::size_of::<T>();
        let num_segments = num_values.div_ceil(ELEMS_PER_CHUNK);
        if num_segments > (data.len() / word_bytes) as u64 {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!(
                    "FSL buffer has {} bytes for {num_segments} segment headers",
                    data.len()
                ),
            ));
        }
        let capacity = num_segments.checked_mul(ELEMS_PER_CHUNK).ok_or_else(|| {
            Error::invalid_input("FSL inline bitpacking decoded value count overflows")
        })?;
        let mut decoded = try_vec_with_capacity::<T>(capacity, "FSL inline bitpacking output")?;
        for segment in 0..num_segments {
            let header = data.get(..word_bytes).ok_or_else(|| {
                Error::corrupt_file_named(
                    "inline_bitpacking",
                    format!("Missing FSL segment {segment} header"),
                )
            })?;
            let mut width_bytes = [0; 8];
            width_bytes[..word_bytes].copy_from_slice(header);
            let width = u64::from_le_bytes(width_bytes);
            let width = usize::try_from(width)
                .ok()
                .filter(|&width| width <= word_bytes * 8)
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "inline_bitpacking",
                        format!("Invalid width {width:?} in FSL bitpacking segment {segment}"),
                    )
                })?;
            let end = word_bytes + width * BYTES_PER_PACKED_BIT;
            let (frame, remaining) = data.split_at_checked(end).ok_or_else(|| {
                Error::corrupt_file_named(
                    "inline_bitpacking",
                    format!(
                        "FSL bitpacking segment {segment} needs {end} bytes, has {}",
                        data.len()
                    ),
                )
            })?;
            let packed = &frame[word_bytes..];
            if let Ok(words) = bytemuck::try_cast_slice::<u8, T>(packed) {
                Self::unpack_chunk_into(width, words, &mut decoded);
            } else {
                let words = bytemuck::pod_collect_to_vec::<u8, T>(packed);
                Self::unpack_chunk_into(width, &words, &mut decoded);
            }
            data = remaining;
        }
        if !data.is_empty() {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!("FSL bitpacking buffer has {} trailing bytes", data.len()),
            ));
        }
        decoded.truncate(num_values as usize);
        Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(decoded),
            bits_per_value: (word_bytes * 8) as u64,
            num_values,
            block_info: BlockInfo::new(),
        }))
    }

    /// Maximum number of values to extract via `O(1)` FastLanes single-element unpacking
    /// before falling back to a full 1024-element SIMD unpack.
    pub(crate) const SPARSE_UNPACK_THRESHOLD: u64 = 32;

    /// Returns true when multiple instructions target the same chunk and their
    /// combined row count exceeds [`Self::SPARSE_UNPACK_THRESHOLD`], making it
    /// cheaper to unpack the chunk once into `scratch` and slice across the group.
    /// Singleton groups always return `false` so full-chunk scans unpack directly
    /// into `output` without allocating `scratch`.
    #[inline]
    pub(crate) const fn should_cache_chunk(group_len: usize, group_rows: u64) -> bool {
        group_len > 1 && group_rows > Self::SPARSE_UNPACK_THRESHOLD
    }

    fn unchunk_range<T: ArrowNativeType + BitPackingUninit + Pod>(
        data: LanceBuffer,
        num_values: u64,
        range: Range<u64>,
    ) -> Result<DataBlock> {
        if range.start > range.end || range.end > num_values {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!(
                    "selection {:?} exceeds {} decoded values",
                    range, num_values
                ),
            ));
        }
        let (width, chunk_words) = Self::parse_chunk::<T>(&data, num_values)?;
        let selected_len = (range.end - range.start) as usize;
        if selected_len == 0 {
            return Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::reinterpret_vec(Vec::<T>::new()),
                bits_per_value: (std::mem::size_of::<T>() * 8) as u64,
                num_values: 0,
                block_info: BlockInfo::new(),
            }));
        }
        if (range.end - range.start) <= Self::SPARSE_UNPACK_THRESHOLD {
            let mut decompressed = Vec::with_capacity(selected_len);
            let packed = &chunk_words[1..];
            for idx in range.start as usize..range.end as usize {
                // SAFETY: parse_chunk checked width and exact packed word count,
                // and range.end <= num_values <= ELEMS_PER_CHUNK (1024).
                decompressed.push(unsafe { T::unchecked_unpack_single(width, packed, idx) });
            }
            return Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::reinterpret_vec(decompressed),
                bits_per_value: (std::mem::size_of::<T>() * 8) as u64,
                num_values: selected_len as u64,
                block_info: BlockInfo::new(),
            }));
        }

        let mut decompressed = Vec::with_capacity(ELEMS_PER_CHUNK as usize);
        // SAFETY: parse_chunk validated width and packed slice length; the kernel
        // initializes all 1024 slots before set_len exposes them.
        unsafe {
            BitPackingUninit::unchecked_unpack_uninit(
                width,
                &chunk_words[1..],
                &mut decompressed.spare_capacity_mut()[..ELEMS_PER_CHUNK as usize],
            );
            decompressed.set_len(ELEMS_PER_CHUNK as usize);
        }
        if range == (0..ELEMS_PER_CHUNK) {
            Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::reinterpret_vec(decompressed),
                bits_per_value: (std::mem::size_of::<T>() * 8) as u64,
                num_values: selected_len as u64,
                block_info: BlockInfo::new(),
            }))
        } else {
            let sliced = decompressed[range.start as usize..range.end as usize].to_vec();
            Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::reinterpret_vec(sliced),
                bits_per_value: (std::mem::size_of::<T>() * 8) as u64,
                num_values: selected_len as u64,
                block_info: BlockInfo::new(),
            }))
        }
    }

    /// Append a selected range from one inline bitpacked mini-block. The caller
    /// owns `output` and keeps `scratch` across chunks in the same decode task.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_selected<T: ArrowNativeType + BitPackingUninit + Pod + Default>(
        data: &[u8],
        num_values: u64,
        selection: Range<u64>,
        chunk_idx: usize,
        cache_chunk: bool,
        output: &mut Vec<T>,
        scratch: &mut Vec<T>,
        cached_chunk_idx: &mut Option<usize>,
    ) -> Result<()> {
        if selection.start > selection.end || selection.end > num_values {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!(
                    "selection {:?} exceeds {} decoded values",
                    selection, num_values
                ),
            ));
        }
        if num_values == 0 {
            return Ok(());
        }
        let (width, words) = Self::parse_chunk::<T>(data, num_values)?;
        if selection.is_empty() {
            return Ok(());
        }

        if num_values == ELEMS_PER_CHUNK && selection == (0..ELEMS_PER_CHUNK) && !cache_chunk {
            let previous_len = output.len();
            let next_len = previous_len
                .checked_add(ELEMS_PER_CHUNK as usize)
                .ok_or_else(|| {
                    Error::corrupt_file_named("inline_bitpacking", "output size overflow")
                })?;
            let destination = output
                .spare_capacity_mut()
                .get_mut(..ELEMS_PER_CHUNK as usize)
                .ok_or_else(|| {
                    Error::internal(
                        "inline bitpacking output capacity was underestimated".to_string(),
                    )
                })?;
            // SAFETY: parse_chunk checked width and the exact packed input length.
            // The kernel writes all 1024 typed slots before set_len exposes them.
            unsafe {
                T::unchecked_unpack_uninit(width, &words[1..], destination);
                output.set_len(next_len);
            }
            *cached_chunk_idx = None;
            return Ok(());
        }

        if *cached_chunk_idx != Some(chunk_idx)
            && !cache_chunk
            && (selection.end - selection.start) <= Self::SPARSE_UNPACK_THRESHOLD
        {
            let packed = &words[1..];
            for idx in selection.start as usize..selection.end as usize {
                // SAFETY: parse_chunk validated width and packed word length, and
                // selection.end <= num_values <= ELEMS_PER_CHUNK (1024).
                output.push(unsafe { T::unchecked_unpack_single(width, packed, idx) });
            }
            return Ok(());
        }

        if *cached_chunk_idx != Some(chunk_idx) {
            scratch.clear();
            if scratch.capacity() < ELEMS_PER_CHUNK as usize {
                scratch.reserve(ELEMS_PER_CHUNK as usize);
            }
            unsafe {
                // SAFETY: parse_chunk checked width and packed length; scratch has
                // capacity >= 1024 and unchecked_unpack_uninit writes all 1024 slots.
                T::unchecked_unpack_uninit(
                    width,
                    &words[1..],
                    &mut scratch.spare_capacity_mut()[..ELEMS_PER_CHUNK as usize],
                );
                scratch.set_len(ELEMS_PER_CHUNK as usize);
            }
            *cached_chunk_idx = Some(chunk_idx);
        }
        output.extend_from_slice(&scratch[selection.start as usize..selection.end as usize]);
        Ok(())
    }

    /// An empty fixed-width block, used for the `num_values == 0` short-circuit in
    /// both decompressor entry points so empty blocks skip chunk validation entirely.
    fn empty_block(&self) -> DataBlock {
        let data = match self.uncompressed_bit_width {
            8 => LanceBuffer::reinterpret_vec(Vec::<u8>::new()),
            16 => LanceBuffer::reinterpret_vec(Vec::<u16>::new()),
            32 => LanceBuffer::reinterpret_vec(Vec::<u32>::new()),
            64 => LanceBuffer::reinterpret_vec(Vec::<u64>::new()),
            _ => LanceBuffer::empty(),
        };
        DataBlock::FixedWidth(FixedWidthDataBlock {
            data,
            bits_per_value: self.uncompressed_bit_width,
            num_values: 0,
            block_info: BlockInfo::new(),
        })
    }
}

impl MiniBlockCompressor for InlineBitpacking {
    fn compress(
        &self,
        _context: MiniBlockCompressionContext,
        chunk: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        match chunk {
            DataBlock::FixedWidth(fixed_width) => Ok(self.chunk_data(fixed_width)),
            _ => Err(Error::invalid_input_source(
                format!(
                    "Cannot compress a data block of type {} with BitpackMiniBlockEncoder",
                    chunk.name()
                )
                .into(),
            )),
        }
    }
}

impl BlockCompressor for InlineBitpacking {
    fn compress(&self, data: DataBlock) -> Result<(Option<LanceBuffer>, CompressiveEncoding)> {
        let DataBlock::FixedWidth(fixed_width) = data else {
            return Err(Error::invalid_input(
                "Inline bitpacking requires fixed-width data",
            ));
        };
        if fixed_width.bits_per_value != self.uncompressed_bit_width {
            return Err(Error::invalid_input(format!(
                "Inline bitpacking expects {}-bit values, got {}",
                self.uncompressed_bit_width, fixed_width.bits_per_value
            )));
        }
        let (chunked, _) = self.chunk_data(fixed_width);
        let payload =
            chunked.data.into_iter().next().ok_or_else(|| {
                Error::internal("Inline bitpacking produced no payload".to_string())
            })?;
        Ok((
            Some(payload),
            EncodingUtils::inline_bitpacking(self.uncompressed_bit_width, None),
        ))
    }
}

impl MiniBlockDecompressor for InlineBitpacking {
    fn allocates_output(&self) -> bool {
        true
    }

    fn inline_bitpacking_width(&self) -> Option<u64> {
        Some(self.uncompressed_bit_width)
    }

    fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let [data] = <[LanceBuffer; 1]>::try_from(data).map_err(|data| {
            Error::invalid_input(format!(
                "Inline bitpacking expects one buffer, got {}",
                data.len()
            ))
        })?;
        if num_values == 0 {
            // Empty mini-blocks have no inline bit-width header to decode.
            return Ok(self.empty_block());
        }
        match self.uncompressed_bit_width {
            8 => Self::unchunk::<u8>(data, num_values),
            16 => Self::unchunk::<u16>(data, num_values),
            32 => Self::unchunk::<u32>(data, num_values),
            64 => Self::unchunk::<u64>(data, num_values),
            _ => unimplemented!("Bitpacking word size must be 8, 16, 32, or 64"),
        }
    }

    fn decompress_range(
        &self,
        data: Vec<LanceBuffer>,
        num_values: u64,
        range: Range<u64>,
    ) -> Result<DataBlock> {
        let [data] = <[LanceBuffer; 1]>::try_from(data).map_err(|data| {
            Error::invalid_input(format!(
                "Inline bitpacking expects one buffer, got {}",
                data.len()
            ))
        })?;
        if range.start > range.end || range.end > num_values {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!(
                    "selection {:?} exceeds {} decoded values",
                    range, num_values
                ),
            ));
        }
        if num_values == 0 {
            return Ok(self.empty_block());
        }
        match self.uncompressed_bit_width {
            8 => Self::unchunk_range::<u8>(data, num_values, range),
            16 => Self::unchunk_range::<u16>(data, num_values, range),
            32 => Self::unchunk_range::<u32>(data, num_values, range),
            64 => Self::unchunk_range::<u64>(data, num_values, range),
            _ => unimplemented!("Bitpacking word size must be 8, 16, 32, or 64"),
        }
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        num_values
            .checked_mul(self.uncompressed_bit_width)
            .map(|bits| bits.div_ceil(8))
    }
}

impl BlockDecompressor for InlineBitpacking {
    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let data = require_block_payload(data, "Inline bitpacking")?;
        if num_values == 0 {
            // Empty blocks carry no inline bit-width header to decode; avoid
            // spurious "too small for header" corrupt-file errors and mirror
            // the MiniBlockDecompressor path. See #7794.
            return Ok(self.empty_block());
        }
        match self.uncompressed_bit_width {
            8 => Self::unchunk::<u8>(data, num_values),
            16 => Self::unchunk::<u16>(data, num_values),
            32 => Self::unchunk::<u32>(data, num_values),
            64 => Self::unchunk::<u64>(data, num_values),
            _ => unimplemented!("Bitpacking word size must be 8, 16, 32, or 64"),
        }
    }
}

/// Bitpacks a FixedWidthDataBlock with a given bit width.
///
/// Each chunk of 1024 values is packed with a constant bit width. For the tail we compare the
/// cost of padding and packing against storing the raw values: if padding yields a smaller
/// representation we pack; otherwise we append the raw tail.
fn bitpack_out_of_line<T: ArrowNativeType + BitPackingUninit>(
    data: FixedWidthDataBlock,
    compressed_bits_per_value: usize,
) -> LanceBuffer {
    LanceBuffer::reinterpret_vec(bitpack_out_of_line_vec::<T>(
        data,
        compressed_bits_per_value,
    ))
}

/// Appends out-of-line bitpacked words for `data_buffer` directly into `output`
/// without allocating intermediate per-chunk `Vec`s or padded-runt heap buffers.
pub(crate) fn bitpack_out_of_line_slice_into<T: ArrowNativeType + BitPackingUninit>(
    data_buffer: &[T],
    compressed_bits_per_value: usize,
    output: &mut Vec<T>,
) {
    if data_buffer.is_empty() {
        return;
    }
    let word_bits = std::mem::size_of::<T>() * 8;
    let num_chunks = data_buffer.len().div_ceil(ELEMS_PER_CHUNK as usize);
    let last_chunk_is_runt = !data_buffer.len().is_multiple_of(ELEMS_PER_CHUNK as usize);
    let words_per_chunk =
        (ELEMS_PER_CHUNK as usize * compressed_bits_per_value).div_ceil(word_bits);
    output.reserve(num_chunks * words_per_chunk);

    let num_whole_chunks = if last_chunk_is_runt {
        num_chunks - 1
    } else {
        num_chunks
    };

    // Simple case for complete chunks
    for i in 0..num_whole_chunks {
        let input_start = i * ELEMS_PER_CHUNK as usize;
        let input_end = input_start + ELEMS_PER_CHUNK as usize;
        let output_start = output.len();
        // SAFETY: `words_per_chunk` is `1024 * width / T` for any width the kernel accepts
        // (it panics on a width above `T` before touching memory). The input is one chunk of
        // 1024 values, the output the next `words_per_chunk` slots of reserved capacity, and
        // the kernel initializes all of them before `set_len` exposes them.
        unsafe {
            BitPackingUninit::unchecked_pack_uninit(
                compressed_bits_per_value,
                &data_buffer[input_start..input_end],
                &mut output.spare_capacity_mut()[..words_per_chunk],
            );
            output.set_len(output_start + words_per_chunk);
        }
    }

    if !last_chunk_is_runt {
        return;
    }

    let last_chunk_start = num_whole_chunks * ELEMS_PER_CHUNK as usize;
    let remaining_items = data_buffer.len() - last_chunk_start;

    let tail_bit_savings = word_bits.saturating_sub(compressed_bits_per_value);
    let padding_cost = compressed_bits_per_value * (ELEMS_PER_CHUNK as usize - remaining_items);
    let tail_pack_savings = tail_bit_savings.saturating_mul(remaining_items);
    debug_assert!(remaining_items > 0, "remaining_items must be non-zero");
    debug_assert!(tail_bit_savings > 0, "tail_bit_savings must be non-zero");

    if padding_cost < tail_pack_savings {
        // Padding buys us more than it costs: pad to 1024 values on the stack and pack.
        let mut last_chunk = [T::from_usize(0).unwrap(); ELEMS_PER_CHUNK as usize];
        last_chunk[..remaining_items].copy_from_slice(&data_buffer[last_chunk_start..]);
        let start = output.len();
        // SAFETY: as for the complete chunks above; `last_chunk` is padded to 1024 values.
        unsafe {
            BitPackingUninit::unchecked_pack_uninit(
                compressed_bits_per_value,
                &last_chunk,
                &mut output.spare_capacity_mut()[..words_per_chunk],
            );
            output.set_len(start + words_per_chunk);
        }
    } else {
        // Padding would waste space; append tail values as-is.
        output.extend_from_slice(&data_buffer[last_chunk_start..]);
    }
}

/// Bitpacks a FixedWidthDataBlock with a given bit width and returns the raw
/// word vector. See [`bitpack_out_of_line`] for layout details.
pub(crate) fn bitpack_out_of_line_vec<T: ArrowNativeType + BitPackingUninit>(
    data: FixedWidthDataBlock,
    compressed_bits_per_value: usize,
) -> Vec<T> {
    let word_bits = std::mem::size_of::<T>() * 8;
    assert_eq!(
        data.bits_per_value as usize, word_bits,
        "out-of-line bitpacking block width must match its {word_bits}-bit words"
    );
    let data_buffer = data.data.borrow_to_typed_slice::<T>();
    let mut output = Vec::new();
    bitpack_out_of_line_slice_into(data_buffer.as_ref(), compressed_bits_per_value, &mut output);
    output
}

/// Unpacks a FixedWidthDataBlock that has been bitpacked with a constant bit width.
///
/// The compressed bit width is provided while the uncompressed width comes from `T`.
/// Depending on the encoding decision the final chunk may be fully packed (with padding)
/// or stored as raw tail values. We infer the layout from the buffer length.
///
/// A zero-width payload holds at most a raw tail of fewer than 1024 values, so only the
/// allocation bounds `num_values`; a count too large to allocate returns an error.
pub(crate) fn unpack_out_of_line<T: ArrowNativeType + BitPackingUninit>(
    data: FixedWidthDataBlock,
    num_values: usize,
    compressed_bits_per_value: usize,
) -> Result<FixedWidthDataBlock> {
    // The unchecked kernels below need the chunk sizes to be computed for `T`.
    let word_bits = std::mem::size_of::<T>() * 8;
    assert_eq!(
        data.bits_per_value as usize, word_bits,
        "out-of-line bitpacking block width must match its {word_bits}-bit words"
    );
    let words_per_chunk = (ELEMS_PER_CHUNK as usize * compressed_bits_per_value)
        .div_ceil(data.bits_per_value as usize);
    let compressed_words = data.data.borrow_to_typed_slice::<T>();

    let num_whole_chunks = num_values / ELEMS_PER_CHUNK as usize;
    let tail_values = num_values % ELEMS_PER_CHUNK as usize;
    let expected_full_words = num_whole_chunks * words_per_chunk;
    let expected_new_len = expected_full_words + tail_values;
    let tail_is_raw = tail_values > 0 && compressed_words.len() == expected_new_len;

    // Only a padded tail decodes a whole block before truncating; every other layout needs
    // exactly `num_values`. The chunk round-up is computed in `u64` so it cannot wrap, and the
    // reservation is fallible so a count the allocator refuses is an error, not an abort.
    let capacity = if tail_values > 0 && !tail_is_raw {
        (num_whole_chunks as u64 + 1)
            .checked_mul(ELEMS_PER_CHUNK)
            .ok_or_else(|| {
                Error::invalid_input("Out-of-line bitpacking output size overflows u64")
            })?
    } else {
        num_values as u64
    };
    let mut decompressed: Vec<T> =
        try_vec_with_capacity(capacity, "Out-of-line bitpacking output")?;
    unpack_out_of_line_into(
        &compressed_words,
        num_values,
        compressed_bits_per_value,
        &mut decompressed,
    );

    Ok(FixedWidthDataBlock {
        data: LanceBuffer::reinterpret_vec(decompressed),
        bits_per_value: data.bits_per_value,
        num_values: num_values as u64,
        block_info: BlockInfo::new(),
    })
}

fn unpack_out_of_line_into<T: BitPackingUninit>(
    compressed_words: &[T],
    num_values: usize,
    compressed_bits_per_value: usize,
    decompressed: &mut Vec<T>,
) {
    let words_per_chunk =
        (ELEMS_PER_CHUNK as usize * compressed_bits_per_value) / (std::mem::size_of::<T>() * 8);
    let num_whole_chunks = num_values / ELEMS_PER_CHUNK as usize;
    let tail_values = num_values % ELEMS_PER_CHUNK as usize;
    let expected_full_words = num_whole_chunks * words_per_chunk;
    let tail_is_raw =
        tail_values > 0 && compressed_words.len() == expected_full_words + tail_values;
    let initial_len = decompressed.len();

    for chunk_idx in 0..num_whole_chunks {
        let input_start = chunk_idx * words_per_chunk;
        let input_end = input_start + words_per_chunk;
        let output_start = decompressed.len();
        // SAFETY: the caller has checked the width and packed length for T and reserved space
        // for all values plus padding. The kernel initializes the next 1024 output slots before
        // set_len exposes them.
        unsafe {
            BitPackingUninit::unchecked_unpack_uninit(
                compressed_bits_per_value,
                &compressed_words[input_start..input_end],
                &mut decompressed.spare_capacity_mut()[..ELEMS_PER_CHUNK as usize],
            );
            decompressed.set_len(output_start + ELEMS_PER_CHUNK as usize);
        }
    }

    if tail_values > 0 {
        // The tail might be padded and bit packed or it might be appended raw.  We infer the
        // layout from the buffer length to decode appropriately.
        if tail_is_raw {
            let tail_start = expected_full_words;
            decompressed.extend_from_slice(&compressed_words[tail_start..tail_start + tail_values]);
        } else {
            let tail_start = expected_full_words;
            let output_start = decompressed.len();
            // SAFETY: as for the complete chunks above. The kernel initializes a full chunk, and
            // only the requested tail stays visible after the `truncate` below.
            unsafe {
                BitPackingUninit::unchecked_unpack_uninit(
                    compressed_bits_per_value,
                    &compressed_words[tail_start..tail_start + words_per_chunk],
                    &mut decompressed.spare_capacity_mut()[..ELEMS_PER_CHUNK as usize],
                );
                decompressed.set_len(output_start + ELEMS_PER_CHUNK as usize);
            }
            decompressed.truncate(output_start + tail_values);
        }
    }

    debug_assert_eq!(decompressed.len() - initial_len, num_values);
}

/// A transparent compressor that bit packs data
///
/// In order for the encoding to be transparent we must have a fixed bit width
/// across the entire array.  Chunking within the buffer is not supported.  This
/// means that we will be slightly less efficient than something like the mini-block
/// approach.
///
/// This was an interesting experiment but it can't be used as a per-value compressor
/// at the moment.  The resulting data IS transparent but it's not quite so simple.  We
/// compress in blocks of 1024 and each block has a fixed size but also has some padding.
///
/// We do use this as a block compressor currently.
///
/// In other words, if we try the simple math to access the item at index `i` we will be
/// out of luck because `bits_per_value * i` is not the location.  What we need is something
/// like:
///
/// ```ignore
/// let chunk_idx = i / 1024;
/// let chunk_offset = i % 1024;
/// bits_per_chunk * chunk_idx + bits_per_value * chunk_offset
/// ```
///
/// However, this logic isn't expressible with the per-value traits we have today.  We can
/// enhance these traits should we need to support it at some point in the future.
#[derive(Debug)]
pub struct OutOfLineBitpacking {
    compressed_bit_width: u64,
    uncompressed_bit_width: u64,
}

impl OutOfLineBitpacking {
    pub fn new(compressed_bit_width: u64, uncompressed_bit_width: u64) -> Self {
        Self {
            compressed_bit_width,
            uncompressed_bit_width,
        }
    }

    pub(crate) fn from_fsl(description: &metadata::OutOfLineBitpacking) -> Result<Self> {
        use metadata::compressive_encoding::Compression;
        let Some(Compression::Flat(flat)) = description
            .values
            .as_deref()
            .and_then(|v| v.compression.as_ref())
        else {
            return Err(Error::invalid_input(
                "FSL out-of-line bitpacking requires a Flat width descriptor",
            ));
        };
        if flat.data.is_some() {
            return Err(Error::invalid_input(
                "FSL out-of-line bitpacking width descriptor must have no data compression",
            ));
        }
        let width = description.uncompressed_bits_per_value;
        out_of_line_payload_byte_lengths(0, width, flat.bits_per_value)?;
        Ok(Self::new(flat.bits_per_value, width))
    }

    pub(crate) fn decoded_bits_per_item(&self) -> u64 {
        self.uncompressed_bit_width
    }

    pub(crate) fn packed_row_bytes(&self, num_items: u64) -> Result<u64> {
        let [raw, padded] = out_of_line_payload_byte_lengths(
            num_items,
            self.uncompressed_bit_width,
            self.compressed_bit_width,
        )?;
        Ok(raw.min(padded))
    }

    pub(crate) fn decompress_rows<'a>(
        &self,
        rows: impl ExactSizeIterator<Item = &'a [u8]>,
        items_per_row: u64,
    ) -> Result<FixedWidthDataBlock> {
        match self.uncompressed_bit_width {
            8 => self.decompress_typed_rows::<u8>(rows, items_per_row),
            16 => self.decompress_typed_rows::<u16>(rows, items_per_row),
            32 => self.decompress_typed_rows::<u32>(rows, items_per_row),
            64 => self.decompress_typed_rows::<u64>(rows, items_per_row),
            bits => Err(Error::invalid_input(format!(
                "Invalid FSL out-of-line bitpacking width {bits}"
            ))),
        }
    }

    fn decompress_typed_rows<'a, T: ArrowNativeType + BitPackingUninit + Pod>(
        &self,
        rows: impl ExactSizeIterator<Item = &'a [u8]>,
        items_per_row: u64,
    ) -> Result<FixedWidthDataBlock> {
        let num_items = (rows.len() as u64)
            .checked_mul(items_per_row)
            .ok_or_else(|| Error::invalid_input("FSL bitpacking decoded item count overflows"))?;
        let [raw, padded] = out_of_line_payload_byte_lengths(
            items_per_row,
            self.uncompressed_bit_width,
            self.compressed_bit_width,
        )?;
        let expected_row_bytes = raw.min(padded);
        let padding = if padded < raw && num_items > 0 {
            ELEMS_PER_CHUNK - items_per_row % ELEMS_PER_CHUNK
        } else {
            0
        };
        let capacity = num_items
            .checked_add(padding)
            .ok_or_else(|| Error::invalid_input("FSL bitpacking decoded capacity overflows"))?;
        let items_per_row = usize::try_from(items_per_row)
            .map_err(|_| Error::invalid_input("FSL row item count exceeds usize"))?;
        let mut decoded =
            try_vec_with_capacity::<T>(capacity, "FSL out-of-line bitpacking output")?;
        let mut aligned_words = Vec::new();
        for row in rows {
            if row.len() as u64 != expected_row_bytes {
                return Err(Error::corrupt_file_named(
                    "out_of_line_bitpacking",
                    format!(
                        "FSL row has {} leaf bytes, expected {expected_row_bytes}",
                        row.len()
                    ),
                ));
            }
            let words = if let Ok(words) = bytemuck::try_cast_slice::<u8, T>(row) {
                words
            } else {
                // Per-row validity may leave the leaf at an unaligned byte offset.
                // Reuse one aligned scratch buffer instead of allocating for each row.
                aligned_words.resize(row.len() / std::mem::size_of::<T>(), T::zeroed());
                bytemuck::cast_slice_mut(&mut aligned_words).copy_from_slice(row);
                &aligned_words
            };
            unpack_out_of_line_into(
                words,
                items_per_row,
                self.compressed_bit_width as usize,
                &mut decoded,
            );
        }
        Ok(FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(decoded),
            bits_per_value: self.uncompressed_bit_width,
            num_values: num_items,
            block_info: BlockInfo::new(),
        })
    }
}

impl BlockCompressor for OutOfLineBitpacking {
    fn compress(&self, data: DataBlock) -> Result<(Option<LanceBuffer>, CompressiveEncoding)> {
        let DataBlock::FixedWidth(fixed_width) = data else {
            return Err(Error::invalid_input(
                "Out-of-line bitpacking requires fixed-width data",
            ));
        };
        if fixed_width.bits_per_value != self.uncompressed_bit_width {
            return Err(Error::invalid_input(format!(
                "Out-of-line bitpacking expects {}-bit values, got {}",
                self.uncompressed_bit_width, fixed_width.bits_per_value
            )));
        }
        let compressed = match fixed_width.bits_per_value {
            8 => bitpack_out_of_line::<u8>(fixed_width, self.compressed_bit_width as usize),
            16 => bitpack_out_of_line::<u16>(fixed_width, self.compressed_bit_width as usize),
            32 => bitpack_out_of_line::<u32>(fixed_width, self.compressed_bit_width as usize),
            64 => bitpack_out_of_line::<u64>(fixed_width, self.compressed_bit_width as usize),
            _ => {
                return Err(Error::invalid_input(format!(
                    "Bitpacking word size must be 8, 16, 32, or 64, got {}",
                    fixed_width.bits_per_value
                )));
            }
        };
        Ok((
            Some(compressed),
            EncodingUtils::out_of_line_bitpacking(
                self.uncompressed_bit_width,
                EncodingUtils::flat(self.compressed_bit_width, None),
            ),
        ))
    }
}

impl BlockDecompressor for OutOfLineBitpacking {
    fn infer_u16_wrapped_count(
        &self,
        data: &LanceBuffer,
        declared_count: u16,
    ) -> Result<Option<u64>> {
        // Zero-width buffers carry no count information. Only u16 structural
        // levels use the legacy header, and genuine bitpacking narrows the word.
        if self.uncompressed_bit_width != 16 || !(1..16).contains(&self.compressed_bit_width) {
            return Ok(None);
        }
        let modulus = u64::from(u16::MAX) + 1;
        let residue = u64::from(declared_count);
        let tail_values = residue % ELEMS_PER_CHUNK;
        let [raw_bytes, padded_bytes] =
            out_of_line_payload_byte_lengths(residue, 16, self.compressed_bit_width)?;
        // 65536 is divisible by the 1024-value packing block, so every possible
        // wrap preserves the tail and adds exactly 64 complete packed blocks.
        let [bytes_per_wrap, _] =
            out_of_line_payload_byte_lengths(modulus, 16, self.compressed_bit_width)?;
        let payload_bytes = data.len() as u64;
        let mut inferred = None;
        for base_bytes in [padded_bytes, raw_bytes] {
            let Some(extra_bytes) = payload_bytes.checked_sub(base_bytes) else {
                continue;
            };
            if extra_bytes % bytes_per_wrap != 0 {
                continue;
            }
            let count = (extra_bytes / bytes_per_wrap)
                .checked_mul(modulus)
                .and_then(|extra| extra.checked_add(residue))
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "miniblock_levels",
                        "bitpacked structural count overflow",
                    )
                })?;
            // At equal lengths, one-/two-bit packing leaves the raw tail
            // unchanged. Wider packing can rearrange its bits, so the count
            // alone cannot identify a recovered tail's layout.
            if count > residue
                && tail_values > 0
                && padded_bytes == raw_bytes
                && self.compressed_bit_width > 2
            {
                return Err(Error::corrupt_file_named(
                    "miniblock_levels",
                    format!(
                        "ambiguous raw or padded bitpacked tail for recovered structural count {count}"
                    ),
                ));
            }
            if let Some(previous) = inferred
                && previous != count
            {
                return Err(Error::corrupt_file_named(
                    "miniblock_levels",
                    format!("ambiguous bitpacked structural counts {previous} and {count}"),
                ));
            }
            inferred = Some(count);
        }
        inferred.map(Some).ok_or_else(|| {
            Error::corrupt_file_named(
                "miniblock_levels",
                format!(
                    "bitpacked structural payload has {payload_bytes} bytes at {} bits per level, \
                     inconsistent with declared count {declared_count} modulo 65536",
                    self.compressed_bit_width,
                ),
            )
        })
    }

    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let data = require_block_payload(data, "Out-of-line bitpacking")?;
        let word_size = match self.uncompressed_bit_width {
            8 => std::mem::size_of::<u8>(),
            16 => std::mem::size_of::<u16>(),
            32 => std::mem::size_of::<u32>(),
            64 => std::mem::size_of::<u64>(),
            bits => {
                return Err(Error::invalid_input(format!(
                    "Bitpacking word size must be 8, 16, 32, or 64, got {bits}"
                )));
            }
        };
        // Stable writers have emitted both padded and raw tails. The writer's current
        // size preference must not restrict which historical payloads the reader accepts.
        let [raw_tail_bytes, padded_tail_bytes] = out_of_line_payload_byte_lengths(
            num_values,
            self.uncompressed_bit_width,
            self.compressed_bit_width,
        )?;
        if data.len() as u64 != raw_tail_bytes && data.len() as u64 != padded_tail_bytes {
            return Err(Error::corrupt_file_named(
                "out-of-line bitpacking",
                format!(
                    "payload has {} bytes, expected {raw_tail_bytes} bytes (raw tail) or \
                     {padded_tail_bytes} bytes (padded tail) for {num_values} values",
                    data.len()
                ),
            ));
        }
        let total_words = (data.len() / word_size) as u64;
        let block = FixedWidthDataBlock {
            data,
            bits_per_value: self.uncompressed_bit_width,
            num_values: total_words,
            block_info: BlockInfo::new(),
        };

        let num_values = usize::try_from(num_values).map_err(|_| {
            Error::invalid_input("Out-of-line bitpacking cardinality does not fit usize")
        })?;
        let unpacked = match self.uncompressed_bit_width {
            8 => unpack_out_of_line::<u8>(block, num_values, self.compressed_bit_width as usize)?,
            16 => unpack_out_of_line::<u16>(block, num_values, self.compressed_bit_width as usize)?,
            32 => unpack_out_of_line::<u32>(block, num_values, self.compressed_bit_width as usize)?,
            64 => unpack_out_of_line::<u64>(block, num_values, self.compressed_bit_width as usize)?,
            _ => unreachable!(),
        };
        Ok(DataBlock::FixedWidth(unpacked))
    }
}

#[cfg(test)]
mod test {
    use std::{collections::HashMap, sync::Arc};

    use arrow_array::{Array, Int8Array, Int64Array};
    use arrow_buffer::ArrowNativeType;
    use arrow_schema::DataType;
    use bytemuck::Pod;
    use lance_bitpacking::{BitPacking, BitPackingUninit};
    use rstest::rstest;

    use super::{
        ELEMS_PER_CHUNK, InlineBitpacking, OutOfLineBitpacking, bitpack_out_of_line,
        unpack_out_of_line,
    };
    use crate::{
        buffer::LanceBuffer,
        compression::{BlockCompressor, BlockDecompressor, MiniBlockDecompressor},
        data::{BlockInfo, DataBlock, FixedWidthDataBlock},
        testing::{TestCases, check_round_trip_encoding_of_data},
    };

    #[rstest]
    #[case::u8(8)]
    #[case::u16(16)]
    #[case::u32(32)]
    #[case::u64(64)]
    fn test_inline_bitpacking_decompress_empty_miniblock(#[case] bit_width: u64) {
        let decompressor = InlineBitpacking::new(bit_width);
        let decompressed =
            MiniBlockDecompressor::decompress(&decompressor, vec![LanceBuffer::empty()], 0)
                .unwrap();

        let DataBlock::FixedWidth(block) = decompressed else {
            panic!("Expected FixedWidth block");
        };
        assert_eq!(block.bits_per_value, bit_width);
        assert_eq!(block.num_values, 0);
        assert_eq!(block.data.len(), 0);
    }

    // Regression test for #7794: the block-level decompressor must short-circuit
    // on num_values == 0 the same way the mini-block decompressor does, instead
    // of reporting a spurious "too small for header" corrupt-file error.
    #[rstest]
    #[case::u8(8)]
    #[case::u16(16)]
    #[case::u32(32)]
    #[case::u64(64)]
    fn test_inline_bitpacking_decompress_empty_block(#[case] bit_width: u64) {
        let decompressor = InlineBitpacking::new(bit_width);
        let decompressed =
            BlockDecompressor::decompress(&decompressor, Some(LanceBuffer::empty()), 0).unwrap();

        let DataBlock::FixedWidth(block) = decompressed else {
            panic!("Expected FixedWidth block");
        };
        assert_eq!(block.bits_per_value, bit_width);
        assert_eq!(block.num_values, 0);
        assert_eq!(block.data.len(), 0);
    }

    fn roundtrip_unchunk<T>(values: &[T], bit_width: usize)
    where
        T: ArrowNativeType + BitPackingUninit + Pod,
    {
        assert!(values.len() <= ELEMS_PER_CHUNK as usize);
        let num_values = values.len() as u64;

        let mut padded = vec![T::from_usize(0).unwrap(); ELEMS_PER_CHUNK as usize];
        padded[..values.len()].copy_from_slice(values);

        let packed_words = ELEMS_PER_CHUNK as usize * bit_width / (std::mem::size_of::<T>() * 8);
        let mut chunk: Vec<T> = Vec::with_capacity(1 + packed_words);
        chunk.push(T::from_usize(bit_width).unwrap());
        let out_len = chunk.len();
        chunk.resize(out_len + packed_words, T::from_usize(0).unwrap());
        // SAFETY: `padded` holds 1024 values and the output exactly `1024 * bit_width / T`
        // words; every caller passes a width of at most the width of `T`.
        unsafe {
            BitPacking::unchecked_pack(bit_width, &padded, &mut chunk[out_len..]);
        }

        let data = LanceBuffer::reinterpret_vec(chunk);
        let decoded = InlineBitpacking::unchunk::<T>(data, num_values).unwrap();
        let DataBlock::FixedWidth(fixed) = decoded else {
            panic!("expected FixedWidth DataBlock");
        };
        let decoded_values = fixed.data.borrow_to_typed_view::<T>();
        assert_eq!(decoded_values.as_ref(), values);
    }

    fn assert_corrupt_unchunk<T>(data: LanceBuffer, num_values: u64, expected_message: &str)
    where
        T: ArrowNativeType + BitPackingUninit + Pod,
    {
        let err = InlineBitpacking::unchunk::<T>(data, num_values).unwrap_err();
        assert!(matches!(err, lance_core::Error::CorruptFile { .. }));
        let err = err.to_string();
        assert!(
            err.contains(expected_message),
            "expected error containing {expected_message:?}, got {err:?}"
        );
    }

    fn assert_direct_selection<T>(bit_width: usize, num_values: usize, unaligned: bool)
    where
        T: ArrowNativeType + BitPackingUninit + Pod + Default + std::fmt::Debug,
    {
        let mask = if bit_width == usize::BITS as usize {
            usize::MAX
        } else {
            (1_usize << bit_width) - 1
        };
        let values: Vec<T> = (0..ELEMS_PER_CHUNK as usize)
            .map(|i| T::from_usize((i * 31 + 7) & mask).unwrap())
            .collect();
        let packed_words = ELEMS_PER_CHUNK as usize * bit_width / (std::mem::size_of::<T>() * 8);
        let mut chunk = vec![T::from_usize(bit_width).unwrap(); packed_words + 1];
        // SAFETY: `values` holds 1024 values and the output exactly `1024 * bit_width / T`
        // words; every case passes a width of at most the width of `T`.
        unsafe {
            BitPacking::unchecked_pack(bit_width, &values, &mut chunk[1..]);
        }
        let data = if unaligned {
            let bytes = bytemuck::cast_slice(&chunk);
            let mut unaligned_data = vec![0_u8];
            unaligned_data.extend_from_slice(bytes);
            LanceBuffer::from(unaligned_data).slice_with_length(1, bytes.len())
        } else {
            LanceBuffer::reinterpret_vec(chunk)
        };
        let mut output = Vec::<T>::with_capacity(num_values + 50);
        let mut scratch = Vec::<T>::new();
        let mut cached_chunk_idx = None;
        let singleton_cache = InlineBitpacking::should_cache_chunk(1, num_values as u64);
        InlineBitpacking::append_selected(
            &data,
            num_values as u64,
            0..num_values as u64,
            7,
            singleton_cache,
            &mut output,
            &mut scratch,
            &mut cached_chunk_idx,
        )
        .unwrap();
        assert_eq!(output, values[..num_values]);
        if num_values == ELEMS_PER_CHUNK as usize {
            assert!(
                scratch.is_empty() && scratch.capacity() == 0,
                "singleton full-chunk decode must write directly to output without allocating scratch"
            );
            assert_eq!(cached_chunk_idx, None);
        } else {
            assert_eq!(scratch.len(), ELEMS_PER_CHUNK as usize);
        }

        // Sparse O(1) extraction avoids allocating or populating scratch, including
        // when multiple sparse instructions stay within SPARSE_UNPACK_THRESHOLD.
        let mut sparse_out = Vec::<T>::with_capacity(20);
        let mut sparse_scratch = Vec::<T>::new();
        let mut sparse_cached = None;
        let sparse_group_cache = InlineBitpacking::should_cache_chunk(2, 20);
        assert!(!sparse_group_cache);
        InlineBitpacking::append_selected(
            &data,
            num_values as u64,
            10..20,
            7,
            sparse_group_cache,
            &mut sparse_out,
            &mut sparse_scratch,
            &mut sparse_cached,
        )
        .unwrap();
        InlineBitpacking::append_selected(
            &data,
            num_values as u64,
            25..35,
            7,
            sparse_group_cache,
            &mut sparse_out,
            &mut sparse_scratch,
            &mut sparse_cached,
        )
        .unwrap();
        assert_eq!(sparse_out, [&values[10..20], &values[25..35]].concat());
        assert!(sparse_scratch.is_empty() && sparse_scratch.capacity() == 0);
        assert_eq!(sparse_cached, None);

        // Multi-instruction groups exceeding SPARSE_UNPACK_THRESHOLD unpack once into
        // scratch even when each individual range is <= SPARSE_UNPACK_THRESHOLD.
        let dense_group_cache = InlineBitpacking::should_cache_chunk(2, 40);
        assert!(dense_group_cache);
        let prev_len = output.len();
        output.reserve(40);
        InlineBitpacking::append_selected(
            &data,
            num_values as u64,
            10..30,
            7,
            dense_group_cache,
            &mut output,
            &mut scratch,
            &mut cached_chunk_idx,
        )
        .unwrap();
        InlineBitpacking::append_selected(
            &data,
            num_values as u64,
            15..35,
            7,
            dense_group_cache,
            &mut output,
            &mut scratch,
            &mut cached_chunk_idx,
        )
        .unwrap();
        assert_eq!(
            &output[prev_len..],
            [&values[10..30], &values[15..35]].concat()
        );
        assert_eq!(scratch.len(), ELEMS_PER_CHUNK as usize);
        assert_eq!(cached_chunk_idx, Some(7));
    }

    #[rstest]
    #[case::u8_zero(8, 0, 1024, false)]
    #[case::u8_full(8, 8, 1024, true)]
    #[case::u16_partial(16, 9, 1023, true)]
    #[case::u16_full(16, 16, 1024, false)]
    #[case::u32_zero_tail(32, 0, 1023, false)]
    #[case::u32_partial(32, 12, 1024, true)]
    #[case::u32_full(32, 32, 1024, false)]
    #[case::u64_partial(64, 23, 1023, true)]
    #[case::u64_full(64, 64, 1024, false)]
    fn direct_selection_matches_values(
        #[case] output_width: usize,
        #[case] packed_width: usize,
        #[case] num_values: usize,
        #[case] unaligned: bool,
    ) {
        match output_width {
            8 => assert_direct_selection::<u8>(packed_width, num_values, unaligned),
            16 => assert_direct_selection::<u16>(packed_width, num_values, unaligned),
            32 => assert_direct_selection::<u32>(packed_width, num_values, unaligned),
            64 => assert_direct_selection::<u64>(packed_width, num_values, unaligned),
            _ => unreachable!(),
        }
    }

    #[test]
    fn direct_selection_rejects_invalid_range_and_payload() {
        let mut output = Vec::<u32>::with_capacity(1024);
        let mut scratch = Vec::new();
        let mut cached = None;
        let data = LanceBuffer::reinterpret_vec(vec![33_u32]);
        let error = InlineBitpacking::append_selected(
            &data,
            1,
            0..2,
            0,
            false,
            &mut output,
            &mut scratch,
            &mut cached,
        )
        .unwrap_err();
        assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
        assert!(error.to_string().contains("selection"));
        let error = InlineBitpacking::append_selected(
            &data,
            1,
            0..1,
            0,
            false,
            &mut output,
            &mut scratch,
            &mut cached,
        )
        .unwrap_err();
        assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
        assert!(error.to_string().contains("exceeds"));
    }

    #[test]
    fn unchunk_u32_bw12_tail() {
        let values: Vec<u32> = (0..500).map(|i| ((i * 7) % (1 << 12)) as u32).collect();
        roundtrip_unchunk(&values, 12);
    }

    #[test]
    fn unchunk_u64_bw23_full() {
        let values: Vec<u64> = (0..1024).map(|i| ((i * 3) % (1 << 23)) as u64).collect();
        roundtrip_unchunk(&values, 23);
    }

    #[rstest]
    #[case::too_small_header(LanceBuffer::from(vec![1, 2, 3]), 1, "too small")]
    #[case::misaligned_chunk_size(LanceBuffer::from(vec![0, 0, 0, 0, 0]), 1, "multiple")]
    #[case::too_many_values(
        LanceBuffer::reinterpret_vec(vec![0_u32]),
        ELEMS_PER_CHUNK + 1,
        "expected at most"
    )]
    #[case::payload_size_mismatch(LanceBuffer::reinterpret_vec(vec![12_u32]), 1, "payload")]
    #[case::invalid_bit_width(LanceBuffer::reinterpret_vec(vec![33_u32]), 1, "exceeds")]
    fn unchunk_rejects(
        #[case] data: LanceBuffer,
        #[case] num_values: u64,
        #[case] expected_message: &str,
    ) {
        assert_corrupt_unchunk::<u32>(data, num_values, expected_message);
    }

    #[test_log::test(tokio::test)]
    async fn test_miniblock_bitpack() {
        let test_cases = TestCases::default().with_structural_encodings();

        let arrays = vec![
            Arc::new(Int8Array::from(vec![100; 1024])) as Arc<dyn Array>,
            Arc::new(Int8Array::from(vec![1; 1024])) as Arc<dyn Array>,
            Arc::new(Int8Array::from(vec![16; 1024])) as Arc<dyn Array>,
            Arc::new(Int8Array::from(vec![-1; 1024])) as Arc<dyn Array>,
            Arc::new(Int8Array::from(vec![5; 1])) as Arc<dyn Array>,
        ];
        check_round_trip_encoding_of_data(arrays, &test_cases, HashMap::new()).await;

        for data_type in [DataType::Int16, DataType::Int32, DataType::Int64] {
            let int64_arrays = vec![
                Int64Array::from(vec![3; 1024]),
                Int64Array::from(vec![8; 1024]),
                Int64Array::from(vec![16; 1024]),
                Int64Array::from(vec![100; 1024]),
                Int64Array::from(vec![512; 1024]),
                Int64Array::from(vec![1000; 1024]),
                Int64Array::from(vec![2000; 1024]),
                Int64Array::from(vec![-1; 10]),
            ];

            let mut arrays = vec![];
            for int64_array in int64_arrays {
                arrays.push(arrow_cast::cast(&int64_array, &data_type).unwrap());
            }

            check_round_trip_encoding_of_data(arrays, &test_cases, HashMap::new()).await;
        }
    }

    #[test_log::test(tokio::test)]
    async fn test_bitpack_encoding_verification() {
        use arrow_array::Int32Array;

        // Test bitpacking encoding verification with varied small values that should trigger bitpacking
        let test_cases = TestCases::default()
            .with_expected_encoding("inline_bitpacking")
            .with_structural_encodings();

        // Generate data with varied small values to avoid RLE
        // Mix different values but keep them small to trigger bitpacking
        let mut values = Vec::new();
        for i in 0..2048 {
            values.push(i % 16); // Values 0-15, varied enough to avoid RLE
        }

        let arrays = vec![Arc::new(Int32Array::from(values)) as Arc<dyn Array>];

        // Explicitly disable BSS to ensure bitpacking is tested
        let mut metadata = HashMap::new();
        metadata.insert("lance-encoding:bss".to_string(), "off".to_string());

        check_round_trip_encoding_of_data(arrays, &test_cases, metadata.clone()).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_miniblock_bitpack_zero_chunk_selection() {
        use arrow_array::Int32Array;

        let test_cases = TestCases::default()
            .with_expected_encoding("inline_bitpacking")
            .with_structural_encodings();

        // Build 2048 values: first 1024 all zeros (bit_width=0),
        // next 1024 small varied values to avoid RLE and trigger bitpacking.
        let mut vals = vec![0i32; 1024];
        for i in 0..1024 {
            vals.push(i % 16);
        }

        let arrays = vec![Arc::new(Int32Array::from(vals)) as Arc<dyn Array>];

        // Disable BSS and RLE to prefer bitpacking in selection
        let mut metadata = HashMap::new();
        metadata.insert("lance-encoding:bss".to_string(), "off".to_string());
        metadata.insert("lance-encoding:rle-threshold".to_string(), "0".to_string());

        check_round_trip_encoding_of_data(arrays, &test_cases, metadata).await;
    }

    #[rstest]
    #[case::empty(0)]
    #[case::normal_raw_tail(1025)]
    #[case::normal_padded_tail(6520)]
    #[case::maximum_header(65535)]
    #[case::zero_header(65536)]
    #[case::wrapped_raw_tail(65537)]
    #[case::wrapped_padded_tail(72056)]
    #[case::multiple_wraps(131089)]
    fn test_wrapped_bitpacked_counts(
        #[case] num_values: usize,
        #[values(1, 2, 15)] packed_width: usize,
    ) {
        let values: Vec<u16> = (0..num_values).map(|i| (i % 2) as u16).collect();
        let block = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(values.clone()),
            bits_per_value: 16,
            num_values: num_values as u64,
            block_info: BlockInfo::new(),
        };
        let packed = bitpack_out_of_line::<u16>(block, packed_width);
        let codec = OutOfLineBitpacking::new(packed_width as u64, 16);
        let inferred = codec
            .infer_u16_wrapped_count(&packed, num_values as u16)
            .unwrap()
            .unwrap();
        assert_eq!(inferred, num_values as u64);
        let decoded = codec.decompress(Some(packed), inferred).unwrap();
        assert_eq!(
            decoded
                .as_fixed_width()
                .unwrap()
                .data
                .borrow_to_typed_slice::<u16>()
                .as_ref(),
            values.as_slice()
        );
    }

    #[rstest]
    #[case::small_tail(1, 65553)]
    #[case::equal_one_bit_tail(1, 65600)]
    #[case::equal_two_bit_tail(2, 65664)]
    fn test_wrapped_bitpacked_legacy_padded_tail(
        #[case] packed_width: usize,
        #[case] num_values: usize,
    ) {
        // Older writers padded even tiny tails instead of storing them raw.
        let mut values: Vec<u16> = (0..num_values)
            .map(|i| (i % (1 << packed_width)) as u16)
            .collect();
        values.resize(num_values.div_ceil(1024) * 1024, 0);
        let block = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(values.clone()),
            bits_per_value: 16,
            num_values: values.len() as u64,
            block_info: BlockInfo::new(),
        };
        let packed = bitpack_out_of_line::<u16>(block, packed_width);
        let codec = OutOfLineBitpacking::new(packed_width as u64, 16);
        let inferred = codec
            .infer_u16_wrapped_count(&packed, num_values as u16)
            .unwrap()
            .unwrap();
        assert_eq!(inferred, num_values as u64);
        let decoded = codec.decompress(Some(packed), inferred).unwrap();
        assert_eq!(
            decoded
                .as_fixed_width()
                .unwrap()
                .data
                .borrow_to_typed_slice::<u16>()
                .as_ref(),
            &values[..num_values]
        );
    }

    #[rstest]
    #[case::three_bits(3, 192)]
    #[case::four_bits(4, 256)]
    #[case::eight_bits(8, 512)]
    #[case::fifteen_bits(15, 960)]
    fn test_wrapped_bitpacked_rejects_ambiguous_tail(#[case] width: u64, #[case] tail: u16) {
        let codec = OutOfLineBitpacking::new(width, 16);
        let recovered_bytes = (64 + 1) * 128 * width as usize;
        let error = codec
            .infer_u16_wrapped_count(&LanceBuffer::from(vec![0; recovered_bytes]), tail)
            .unwrap_err();
        assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
        assert!(
            error
                .to_string()
                .contains("ambiguous raw or padded bitpacked tail")
        );
        // Ordinary decoding keeps the existing raw-tail convention.
        assert_eq!(
            codec
                .infer_u16_wrapped_count(&LanceBuffer::from(vec![0; 128 * width as usize]), tail,)
                .unwrap(),
            Some(u64::from(tail))
        );
    }

    #[rstest]
    #[case::truncated(9086)]
    #[case::extra_bytes(9090)]
    #[case::missing_block(8960)]
    fn test_wrapped_bitpacked_rejects_inconsistent_sizes(#[case] size: usize) {
        let codec = OutOfLineBitpacking::new(1, 16);
        let error = codec
            .infer_u16_wrapped_count(&LanceBuffer::from(vec![0; size]), 6520)
            .unwrap_err();
        assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
        assert!(
            error
                .to_string()
                .contains("inconsistent with declared count 6520 modulo 65536")
        );
    }

    #[rstest]
    #[case::zero_width(0, 16)]
    #[case::not_narrower(16, 16)]
    #[case::invalid_width(17, 16)]
    #[case::not_levels(1, 32)]
    fn test_wrapped_bitpacked_unsupported(#[case] packed: u64, #[case] unpacked: u64) {
        assert_eq!(
            OutOfLineBitpacking::new(packed, unpacked)
                .infer_u16_wrapped_count(&LanceBuffer::from(vec![0; 9088]), 6520)
                .unwrap(),
            None
        );
    }

    #[test]
    fn test_out_of_line_bitpack_raw_tail_roundtrip() {
        let bit_width = 8usize;
        let word_bits = std::mem::size_of::<u32>() as u64 * 8;
        let values: Vec<u32> = (0..1025).map(|i| (i % 200) as u32).collect();
        let input = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(values.clone()),
            bits_per_value: word_bits,
            num_values: values.len() as u64,
            block_info: BlockInfo::new(),
        };

        let compressed = bitpack_out_of_line::<u32>(input, bit_width);
        let compressed_words = compressed.borrow_to_typed_slice::<u32>().to_vec();
        let words_per_chunk = (ELEMS_PER_CHUNK as usize * bit_width).div_ceil(word_bits as usize);
        assert_eq!(
            compressed_words.len(),
            words_per_chunk + (values.len() - ELEMS_PER_CHUNK as usize),
        );

        let compressed_block = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(compressed_words.clone()),
            bits_per_value: word_bits,
            num_values: compressed_words.len() as u64,
            block_info: BlockInfo::new(),
        };

        let decoded = unpack_out_of_line::<u32>(compressed_block, values.len(), bit_width).unwrap();
        let decoded_values = decoded.data.borrow_to_typed_slice::<u32>();
        assert_eq!(decoded_values.as_ref(), values.as_slice());
    }

    #[test]
    fn test_out_of_line_bitpack_zero_width_roundtrip() {
        let values = vec![0_u16; 1025];
        let compressor = OutOfLineBitpacking::new(0, 16);
        let (payload, _) = compressor
            .compress(DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::reinterpret_vec(values.clone()),
                bits_per_value: 16,
                num_values: values.len() as u64,
                block_info: BlockInfo::new(),
            }))
            .unwrap();
        assert_eq!(payload.as_ref().map(LanceBuffer::len), Some(0));

        let decoded = compressor.decompress(payload, values.len() as u64).unwrap();
        let DataBlock::FixedWidth(decoded) = decoded else {
            panic!("expected fixed-width data");
        };
        assert_eq!(decoded.data.borrow_to_typed_slice::<u16>().as_ref(), values);
    }

    /// A zero-width payload holds at most a raw tail, so it does not bound the declared count.
    /// A count too large to allocate is an error rather than a panic or an abort.
    #[rstest]
    #[case::u8(8)]
    #[case::u16(16)]
    #[case::u32(32)]
    #[case::u64(64)]
    fn test_out_of_line_bitpack_zero_width_rejects_unallocatable_count(
        #[case] uncompressed_bit_width: u64,
    ) {
        let decompressor = OutOfLineBitpacking::new(0, uncompressed_bit_width);
        let word_bytes = uncompressed_bit_width / 8;
        // Overflows usize bytes (for 16-bit and wider words; for u8 it exceeds isize::MAX),
        // exceeds isize::MAX bytes, and fits isize but not any address space (1 EiB), where
        // `Vec::with_capacity` would abort the process.
        for num_values in [
            u64::MAX - 2048,
            isize::MAX as u64 / word_bytes + 1,
            (1_u64 << 60) / word_bytes,
        ] {
            let error = decompressor
                .decompress(Some(LanceBuffer::empty()), num_values)
                .unwrap_err();
            assert!(
                matches!(error, lance_core::Error::InvalidInput { .. }),
                "{error:?}"
            );
            assert!(
                error.to_string().contains("Out-of-line bitpacking output"),
                "{error}"
            );
        }
    }

    #[rstest]
    #[case::short_padded(1025, false)]
    #[case::short_raw(1025, true)]
    #[case::long_padded(2024, false)]
    #[case::long_raw(2024, true)]
    fn test_out_of_line_bitpack_preserves_both_tail_layouts(
        #[case] num_values: usize,
        #[case] raw_tail: bool,
    ) {
        let values: Vec<u32> = (0..num_values).map(|i| (i % 200) as u32).collect();
        let mut padded = vec![0_u32; 2048];
        padded[..num_values].copy_from_slice(&values);
        let packed_chunks = if raw_tail { 1 } else { 2 };
        let mut payload = vec![0_u32; packed_chunks * 256];
        for chunk in 0..packed_chunks {
            // SAFETY: Each input contains 1024 values that fit in 8 bits and the
            // output contains the corresponding 256 packed u32 words.
            unsafe {
                <u32 as BitPacking>::unchecked_pack(
                    8,
                    &padded[chunk * 1024..(chunk + 1) * 1024],
                    &mut payload[chunk * 256..(chunk + 1) * 256],
                );
            }
        }
        if raw_tail {
            payload.extend_from_slice(&values[1024..]);
        }
        let decoded = OutOfLineBitpacking::new(8, 32)
            .decompress(
                Some(LanceBuffer::reinterpret_vec(payload)),
                num_values as u64,
            )
            .unwrap();
        let DataBlock::FixedWidth(decoded) = decoded else {
            panic!("expected fixed-width data");
        };
        assert_eq!(decoded.data.borrow_to_typed_slice::<u32>().as_ref(), values);
    }

    #[rstest]
    #[case::truncated_word(3)]
    #[case::oversized_raw_tail(65)]
    #[case::truncated_padded_tail(1023)]
    #[case::oversized_padded_tail(1025)]
    fn test_out_of_line_bitpack_rejects_wrong_payload_length(#[case] payload_bytes: usize) {
        let decompressor = OutOfLineBitpacking::new(8, 32);
        let error = decompressor
            .decompress(Some(LanceBuffer::from(vec![0_u8; payload_bytes])), 16)
            .unwrap_err();
        assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
        assert!(error.to_string().contains("expected 64 bytes"), "{error}");
    }
}
