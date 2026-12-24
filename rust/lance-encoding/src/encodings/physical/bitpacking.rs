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
//!
//! # 128-bit values
//!
//! Lance 2.3 also bitpacks 128-bit values (e.g. `Decimal128`). Each block of 1024 values is
//! packed by the kernel `u128_kernel_for` picks from the block's bit width:
//!
//! | bit_width | kernel                                           |
//! |-----------|--------------------------------------------------|
//! | 0         | none, the block is empty                         |
//! | 1..=32    | low 32 bits of each value, FastLanes u32 packing |
//! | 33..=64   | low 64 bits of each value, FastLanes u64 packing |
//! | 65..=127  | low 64 bits as u64 words, then the high bits     |
//! |           | with FastLanes u64 packing at `bit_width - 64`   |
//! | 128       | values copied as-is                              |
//!
//! Every kernel writes `bit_width * 128` bytes per block. Inline chunks carry the width in
//! their header and out-of-line payloads use the encoding's single width; both go through
//! `pack_u128_chunk` / `unpack_u128_chunk`. The table is part of the file format (see the
//! Bitpacking section of `docs/src/format/file/encoding.md`), so moving a width to another
//! kernel changes how existing files decode.
//!
//! The narrow kernels drop the high bits of each value. That is lossless because
//! `Stat::BitWidth` is computed from the OR of every value in the block, so a negative `i128`
//! (top bit set) forces width 128.

use arrow_array::types::UInt64Type;
use arrow_array::{Array, PrimitiveArray};
use arrow_buffer::ArrowNativeType;
use byteorder::{ByteOrder, LittleEndian};
use lance_bitpacking::{BitPacking, BitPackingUninit};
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

// `pack_u128_chunk` reinterprets `&mut [u128]` body buffers as `&mut [u32]` /
// `&mut [u64]` via `bytemuck::cast_slice_mut`, which requires the body length
// in bytes to be exact for `unchecked_pack`. The framing constant
// `bit_width * ELEMS_PER_CHUNK / (size_of::<T>() * 8)` is integer-exact for any
// `T ∈ {u32, u64, u128}` only because `ELEMS_PER_CHUNK` is a multiple of 128.
// Catch any future drift at compile time.
const _: () = assert!(ELEMS_PER_CHUNK.is_multiple_of(128));

/// Width-dispatched kernel for the u128 inline bitpacking path.
///
/// `pack_u128_chunk` and `unpack_u128_chunk` choose their kernel by computing
/// this enum from the chunk's `bit_width` (carried in the 16-byte chunk header).
/// Keeping the encoder and decoder both call `u128_kernel_for(bit_width)` makes
/// the dispatch table the single source of truth — adding a new kernel requires
/// updating one function instead of two parallel match arms that could drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum U128Kernel {
    /// `bit_width == 0`: zero-fill, no body bytes.
    Zero,
    /// `1..=32`: reinterpret body as `&[u32]`, FastLanes u32 SIMD pack/unpack.
    NarrowU32,
    /// `33..=64`: reinterpret body as `&[u64]`, FastLanes u64 SIMD pack/unpack.
    NarrowU64,
    /// `65..=127`: the low 64 bits of each value as plain u64 words, then the high
    /// `bit_width - 64` bits with FastLanes u64 pack/unpack.
    SplitU64,
    /// `bit_width == 128`: identity — one u128 word per value, copied verbatim.
    Memcpy,
}

#[inline]
fn u128_kernel_for(bit_width: usize) -> U128Kernel {
    debug_assert!(
        bit_width <= 128,
        "u128_kernel_for: bit_width={bit_width} > 128"
    );
    match bit_width {
        0 => U128Kernel::Zero,
        1..=32 => U128Kernel::NarrowU32,
        33..=64 => U128Kernel::NarrowU64,
        65..=127 => U128Kernel::SplitU64,
        128 => U128Kernel::Memcpy,
        // Pre-condition asserted above; this arm exists so that any future
        // drift (e.g. caller passing a corrupt header) becomes a defined
        // panic in release builds rather than silently routing to Memcpy.
        _ => unreachable!("u128_kernel_for: bit_width={bit_width} > 128 (precondition violated)"),
    }
}

pub(crate) fn out_of_line_payload_byte_lengths(
    num_values: u64,
    uncompressed_bit_width: u64,
    compressed_bit_width: u64,
) -> Result<[u64; 2]> {
    if !matches!(uncompressed_bit_width, 8 | 16 | 32 | 64 | 128) {
        return Err(Error::invalid_input(format!(
            "Out-of-line bitpacking requires an 8, 16, 32, 64, or 128-bit word, got {uncompressed_bit_width}"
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

#[cfg(test)]
thread_local! {
    pub(crate) static CHUNK_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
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
                buffer_sizes: smallvec::smallvec![
                    ((1 + packed_chunk_size) * std::mem::size_of::<T>()) as u32
                ],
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
                buffer_sizes: smallvec::smallvec![
                    ((1 + packed_chunk_size) * std::mem::size_of::<T>()) as u32
                ],
                log_num_values: 0,
            });
        }

        MiniBlockCompressed {
            data: vec![LanceBuffer::reinterpret_vec(output)],
            chunks,
            num_values: data.num_values,
        }
    }

    /// u128-specific bitpacker that picks a FastLanes kernel per chunk from the chunk's
    /// bit_width (see `u128_kernel_for`).
    ///
    /// The on-disk framing is identical to a generic `bitpack_chunked::<u128>` output:
    /// each chunk is a 16-byte u128 header carrying `bit_width` (low 8 bits used, high
    /// 120 bits zero) followed by `bit_width * 1024 / 8` body bytes. The body bytes for
    /// narrow chunks use the FastLanes lane×row layout of the chosen narrow type; the
    /// decoder reads the same header and dispatches by the same bit_width threshold.
    ///
    /// # Sign correctness
    /// `Stat::BitWidth` for u128 is `bits_per_value - leading_zeros(or_fold)`,
    /// where `or_fold` is the bitwise-OR of every value in the chunk
    /// reinterpreted as `u128`. Any high bit set in any value — including the
    /// sign bit of a negative i128 — propagates into `or_fold` and forces
    /// `bit_width = 128`, routing the chunk to the memcpy path. So a chunk
    /// reaching the narrow branches (`bit_width <= 64`) is guaranteed to have
    /// every value in `0..=2^bit_width - 1`, and narrowing the source
    /// `&[u128]` to `&[u32]`/`&[u64]` is lossless.
    fn bitpack_chunked_u128_dispatch(data: FixedWidthDataBlock) -> MiniBlockCompressed {
        debug_assert!(data.num_values > 0);
        debug_assert_eq!(data.bits_per_value, 128);
        let data_buffer = data.data.borrow_to_typed_slice::<u128>();
        let data_buffer = data_buffer.as_ref();

        // `lance-bitpacking` has no u128 kernel, so every 128-bit width is built from
        // the u32 and u64 FastLanes kernels.
        let bit_widths = data.expect_stat(Stat::BitWidth);
        let bit_widths_array = bit_widths
            .as_any()
            .downcast_ref::<PrimitiveArray<UInt64Type>>()
            .expect(
                "Stat::BitWidth must be UInt64Array (FixedWidthDataBlock::max_bit_widths contract)",
            );

        // Same chunk-size accounting as the generic path: body bytes = bit_width * ELEMS_PER_CHUNK / 8.
        // Expressed in u128 units that's `ELEMS_PER_CHUNK * bit_width / 128 = 8 * bit_width`. The
        // header is 1 u128 per chunk. We size the output buffer in u128 units regardless
        // of which narrow kernel actually writes the body — the body byte count is
        // identical across u32/u64/u128 packings of the same bit_width.
        let packed_chunk_size_u128 =
            |bit_width: u64| -> usize { ((ELEMS_PER_CHUNK * bit_width) / 128) as usize };
        let total_size: usize = bit_widths_array
            .values()
            .iter()
            .map(|&bit_width| packed_chunk_size_u128(bit_width) + 1)
            .sum();

        let mut output: Vec<u128> = Vec::with_capacity(total_size);
        let mut chunks = Vec::with_capacity(bit_widths_array.len());

        for i in 0..bit_widths_array.len() - 1 {
            let bit_width = bit_widths_array.value(i);
            let start_elem = i * ELEMS_PER_CHUNK as usize;
            append_u128_chunk(
                &mut output,
                &mut chunks,
                &data_buffer[start_elem..][..ELEMS_PER_CHUNK as usize],
                bit_width,
                packed_chunk_size_u128(bit_width),
                LOG_ELEMS_PER_CHUNK,
            );
        }

        // Last chunk (with zero-padding to ELEMS_PER_CHUNK if the input doesn't fill it).
        let last_chunk_elem_num = if data.num_values.is_multiple_of(ELEMS_PER_CHUNK) {
            ELEMS_PER_CHUNK
        } else {
            data.num_values % ELEMS_PER_CHUNK
        };
        let mut last_chunk: Vec<u128> = vec![0u128; ELEMS_PER_CHUNK as usize];
        last_chunk[..last_chunk_elem_num as usize].clone_from_slice(
            &data_buffer[data.num_values as usize - last_chunk_elem_num as usize..],
        );
        let last_bit_width = bit_widths_array.value(bit_widths_array.len() - 1);
        let last_chunk_size = packed_chunk_size_u128(last_bit_width);
        // `log_num_values: 0` here is the MiniBlockChunk runt-chunk convention: any
        // chunk that doesn't carry a full 2^LOG_ELEMS_PER_CHUNK = 1024 values uses 0
        // as a sentinel meaning "use `num_values - sum_of_full_chunks` instead". A full
        // trailing chunk (last_chunk_elem_num == ELEMS_PER_CHUNK) still uses this path
        // because the encoder has no special-case for "trailing-but-full" — the decoder
        // resolves the actual count from the parent MiniBlockCompressed.num_values.
        append_u128_chunk(
            &mut output,
            &mut chunks,
            &last_chunk,
            last_bit_width,
            last_chunk_size,
            0,
        );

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
        // 128-bit chunks pick a kernel per chunk from their bit width (see `u128_kernel_for`).
        let compressed = match bits_per_value {
            8 => Self::bitpack_chunked::<u8>(data),
            16 => Self::bitpack_chunked::<u16>(data),
            32 => Self::bitpack_chunked::<u32>(data),
            64 => Self::bitpack_chunked::<u64>(data),
            128 => Self::bitpack_chunked_u128_dispatch(data),
            _ => unreachable!(
                "InlineBitpacking::chunk_data: unsupported bits_per_value={}; \
                 supported widths are 8, 16, 32, 64, or 128",
                bits_per_value
            ),
        };
        (compressed, EncodingUtils::inline_bitpacking(bits_per_value))
    }

    #[inline]
    fn parse_chunk<T: ArrowNativeType + BitPackingUninit + Pod>(
        data: &[u8],
        num_values: u64,
    ) -> Result<(usize, Cow<'_, [T]>)> {
        #[cfg(test)]
        CHUNK_PARSES.set(CHUNK_PARSES.get() + 1);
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

    /// Select items from the consecutive segments of an unstable 2.3 FSL leaf.
    /// The list decoder validates the requested range before calling this method.
    #[cfg(feature = "bitpacking")]
    pub(crate) fn decompress_fsl_leaf_range(
        &self,
        data: LanceBuffer,
        num_values: u64,
        range: Range<u64>,
    ) -> Result<DataBlock> {
        match self.uncompressed_bit_width {
            8 => Self::unchunk_segments::<u8>(&data, num_values, range),
            16 => Self::unchunk_segments::<u16>(&data, num_values, range),
            32 => Self::unchunk_segments::<u32>(&data, num_values, range),
            64 => Self::unchunk_segments::<u64>(&data, num_values, range),
            bits => Err(Error::invalid_input(format!(
                "Invalid FSL inline bitpacking width {bits}"
            ))),
        }
    }

    #[cfg(feature = "bitpacking")]
    fn unchunk_segments<T: ArrowNativeType + BitPackingUninit + Pod>(
        mut data: &[u8],
        num_values: u64,
        range: Range<u64>,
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
        let selected = range.end - range.start;
        let mut decoded = try_vec_with_capacity::<T>(selected, "FSL inline bitpacking output")?;
        let mut scratch = Vec::new();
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
            data = remaining;
            let segment_start = segment * ELEMS_PER_CHUNK;
            let start = range.start.saturating_sub(segment_start);
            let end = range.end.saturating_sub(segment_start).min(ELEMS_PER_CHUNK);
            // Check the framing of skipped segments as well, including the final tail.
            if start >= end {
                continue;
            }
            let packed = &frame[word_bytes..];
            let words = match bytemuck::try_cast_slice::<u8, T>(packed) {
                Ok(words) => Cow::Borrowed(words),
                Err(_) => Cow::Owned(bytemuck::pod_collect_to_vec::<u8, T>(packed)),
            };
            if end - start == ELEMS_PER_CHUNK {
                Self::unpack_chunk_into(width, &words, &mut decoded);
            } else if end - start <= Self::SPARSE_UNPACK_THRESHOLD {
                for index in start as usize..end as usize {
                    // SAFETY: the segment's width and packed length were checked above,
                    // and the index is within this 1024-item segment.
                    decoded.push(unsafe { T::unchecked_unpack_single(width, &words, index) });
                }
            } else {
                scratch.clear();
                scratch.reserve(ELEMS_PER_CHUNK as usize);
                Self::unpack_chunk_into(width, &words, &mut scratch);
                decoded.extend_from_slice(&scratch[start as usize..end as usize]);
            }
        }
        if !data.is_empty() {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!("FSL bitpacking buffer has {} trailing bytes", data.len()),
            ));
        }
        Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(decoded),
            bits_per_value: (word_bytes * 8) as u64,
            num_values: selected,
            block_info: BlockInfo::new(),
        }))
    }

    /// u128-specific `unchunk` that mirrors `bitpack_chunked_u128_dispatch`: read the
    /// 16-byte u128 header, validate body length against the header's bit_width, then
    /// dispatch the body decode to the matching narrow kernel (u32 / u64 / u128), and keep
    /// the values in `range`. The caller checks `range.end <= num_values`.
    fn unchunk_u128_dispatch(
        data: LanceBuffer,
        num_values: u64,
        range: Range<u64>,
    ) -> Result<DataBlock> {
        if data.len() < std::mem::size_of::<u128>() {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!(
                    "bitpacking buffer too short for u128 header: got {} bytes, need at least {}",
                    data.len(),
                    std::mem::size_of::<u128>()
                ),
            ));
        }
        if num_values > ELEMS_PER_CHUNK {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!(
                    "bitpacking num_values {num_values} exceeds chunk capacity {ELEMS_PER_CHUNK}"
                ),
            ));
        }

        let header_bytes = &data[..std::mem::size_of::<u128>()];
        let raw = LittleEndian::read_u128(header_bytes);
        if raw > 128 {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!("bitpacking header out of range: {raw} > 128"),
            ));
        }
        let bit_width = raw as usize;

        let body = &data[std::mem::size_of::<u128>()..];
        let expected_bytes = bit_width * ELEMS_PER_CHUNK as usize / 8;
        if body.len() != expected_bytes {
            return Err(Error::corrupt_file_named(
                "inline_bitpacking",
                format!(
                    "bitpacking chunk body length mismatch: got {} bytes, \
                     expected {expected_bytes} bytes for bit_width={bit_width}",
                    body.len()
                ),
            ));
        }

        if range.is_empty() {
            return Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::reinterpret_vec(Vec::<u128>::new()),
                bits_per_value: 128,
                num_values: 0,
                block_info: BlockInfo::new(),
            }));
        }
        let mut decompressed = vec![0u128; ELEMS_PER_CHUNK as usize];
        // SAFETY: the header is at most 128, `body` has exactly `bit_width * 128` bytes (both
        // checked above), and `decompressed` is one block.
        unsafe { unpack_u128_chunk(bit_width, body, &mut decompressed) };

        // `allocates_output` promises exact capacity, so a partial range gets its own `Vec`.
        let selected = if range == (0..ELEMS_PER_CHUNK) {
            decompressed
        } else {
            decompressed[range.start as usize..range.end as usize].to_vec()
        };
        Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(selected),
            bits_per_value: 128,
            num_values: range.end - range.start,
            block_info: BlockInfo::new(),
        }))
    }

    /// Maximum number of values to extract via `O(1)` FastLanes single-element unpacking
    /// before falling back to a full 1024-element SIMD unpack.
    pub(crate) const SPARSE_UNPACK_THRESHOLD: u64 = 32;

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

    /// Parse one chunk for the entire group. The iterator lets the caller gather
    /// definition levels in lockstep without staging a second list of ranges.
    pub(crate) fn append_selected_ranges<T: ArrowNativeType + BitPackingUninit + Pod>(
        data: &[u8],
        num_values: u64,
        selections: impl ExactSizeIterator<Item = Result<Range<u64>>>,
        selected_rows: u64,
        output: &mut Vec<T>,
        scratch: &mut Vec<T>,
    ) -> Result<()> {
        let mut selections = selections
            .map(|selection| {
                let selection = selection?;
                if selection.start > selection.end || selection.end > num_values {
                    return Err(Error::corrupt_file_named(
                        "inline_bitpacking",
                        format!("selection {selection:?} exceeds {num_values} decoded values"),
                    ));
                }
                Ok(selection.start as usize..selection.end as usize)
            })
            .peekable();
        if num_values == 0 {
            return selections.try_for_each(|range| range.map(|_| ()));
        }
        let (width, words) = Self::parse_chunk::<T>(data, num_values)?;
        if selections.len() == 1
            && num_values == ELEMS_PER_CHUNK
            && matches!(selections.peek(), Some(Ok(range)) if range == &(0..ELEMS_PER_CHUNK as usize))
        {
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
            return Ok(());
        }

        if selected_rows <= Self::SPARSE_UNPACK_THRESHOLD {
            let packed = &words[1..];
            for selection in selections {
                for idx in selection? {
                    // SAFETY: parse_chunk validated the packed input and the
                    // iterator checks each range against num_values <= 1024.
                    output.push(unsafe { T::unchecked_unpack_single(width, packed, idx) });
                }
            }
            return Ok(());
        }

        scratch.clear();
        scratch.reserve(ELEMS_PER_CHUNK as usize);
        unsafe {
            // SAFETY: parse_chunk checked width and packed length. The kernel
            // initializes all 1024 slots before set_len exposes them.
            T::unchecked_unpack_uninit(
                width,
                &words[1..],
                &mut scratch.spare_capacity_mut()[..ELEMS_PER_CHUNK as usize],
            );
            scratch.set_len(ELEMS_PER_CHUNK as usize);
        }
        for selection in selections {
            output.extend_from_slice(&scratch[selection?]);
        }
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
            128 => LanceBuffer::reinterpret_vec(Vec::<u128>::new()),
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
            EncodingUtils::inline_bitpacking(self.uncompressed_bit_width),
        ))
    }
}

impl MiniBlockDecompressor for InlineBitpacking {
    fn allocates_output(&self) -> bool {
        true
    }

    fn inline_bitpacking_width(&self) -> Option<u64> {
        // The direct decode path unpacks one `BitPackingUninit` word type per chunk. 128-bit
        // chunks are laid out by `u128_kernel_for`, so they decode through `decompress`.
        (self.uncompressed_bit_width != 128).then_some(self.uncompressed_bit_width)
    }

    fn decompress_single_fixed(
        &self,
        buffers: &[&[u8]],
        num_values: u64,
        row_idx: u64,
        out: &mut [u8],
    ) -> Option<Result<()>> {
        if buffers.len() != 1 || num_values == 0 || row_idx >= num_values {
            return None;
        }
        let data = buffers[0];
        let idx = row_idx as usize;
        match (self.uncompressed_bit_width, out.len()) {
            (8, 1) => Some((|| {
                let (width, words) = Self::parse_chunk::<u8>(data, num_values)?;
                // SAFETY: parse_chunk validated width <= 8 and exact packed input length, and idx < num_values <= 1024.
                let val = unsafe { u8::unchecked_unpack_single(width, &words[1..], idx) };
                out[0] = val;
                Ok(())
            })()),
            (16, 2) => Some((|| {
                let (width, words) = Self::parse_chunk::<u16>(data, num_values)?;
                // SAFETY: parse_chunk validated width <= 16 and exact packed input length, and idx < num_values <= 1024.
                let val = unsafe { u16::unchecked_unpack_single(width, &words[1..], idx) };
                out.copy_from_slice(&val.to_ne_bytes());
                Ok(())
            })()),
            (32, 4) => Some((|| {
                let (width, words) = Self::parse_chunk::<u32>(data, num_values)?;
                // SAFETY: parse_chunk validated width <= 32 and exact packed input length, and idx < num_values <= 1024.
                let val = unsafe { u32::unchecked_unpack_single(width, &words[1..], idx) };
                out.copy_from_slice(&val.to_ne_bytes());
                Ok(())
            })()),
            (64, 8) => Some((|| {
                let (width, words) = Self::parse_chunk::<u64>(data, num_values)?;
                // SAFETY: parse_chunk validated width <= 64 and exact packed input length, and idx < num_values <= 1024.
                let val = unsafe { u64::unchecked_unpack_single(width, &words[1..], idx) };
                out.copy_from_slice(&val.to_ne_bytes());
                Ok(())
            })()),
            _ => None,
        }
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
            128 => Self::unchunk_u128_dispatch(data, num_values, 0..num_values),
            w => Err(Error::invalid_input(format!(
                "Bitpacking word size must be 8, 16, 32, 64, or 128, got {w}"
            ))),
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
            128 => Self::unchunk_u128_dispatch(data, num_values, range),
            w => Err(Error::invalid_input(format!(
                "Bitpacking word size must be 8, 16, 32, 64, or 128, got {w}"
            ))),
        }
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        num_values
            .checked_mul(self.uncompressed_bit_width)
            .map(|bits| bits.div_ceil(8))
    }
}

impl BlockDecompressor for InlineBitpacking {
    fn decompress_single_fixed(
        &self,
        data: &[u8],
        num_values: u64,
        index: usize,
        out: &mut [u8],
    ) -> Option<Result<()>> {
        if num_values == 0 || num_values > ELEMS_PER_CHUNK || (index as u64) >= num_values {
            return None;
        }
        MiniBlockDecompressor::decompress_single_fixed(self, &[data], num_values, index as u64, out)
    }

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
            128 => Self::unchunk_u128_dispatch(data, num_values, 0..num_values),
            w => Err(Error::invalid_input(format!(
                "Bitpacking word size must be 8, 16, 32, 64, or 128, got {w}"
            ))),
        }
    }
}

/// Append one packed u128 chunk to `output` and record its `MiniBlockChunk`
/// entry in `chunks`. Encoder helper extracted from
/// `bitpack_chunked_u128_dispatch`.
///
/// This is intentionally a free function (rather than the captured-state
/// closure used in earlier revisions) so the encoder doesn't borrow the
/// outer scope while writing chunks, and so each call site is independently
/// auditable.
///
/// The body is written by first growing `output` to its final length with
/// zero-init u128 slots, then handing a regular `&mut [u128]` slice to
/// `pack_u128_chunk`. This keeps the function entirely in safe Rust and
/// avoids any `&mut [u128]` reference materialized over uninitialized
/// memory (which would be undefined behavior even if every byte is
/// subsequently overwritten by `pack_u128_chunk`). The zero-init cost is a
/// `memset` of `packed_chunk_size * 16` bytes per chunk (≤ 16 KiB at
/// `bit_width = 128`), bounded by the FastLanes pack work itself.
///
/// Panic safety: u128 has no invalid bit patterns and no `Drop`, so even if
/// `pack_u128_chunk` panics partway through (e.g. a per-value
/// `debug_assert!(v >> bit_width == 0)` fires), the partially-filled body
/// holds well-defined zero / partially-packed u128 values, the `Vec` is at
/// its declared length, and unwinding is no-op-equivalent.
fn append_u128_chunk(
    output: &mut Vec<u128>,
    chunks: &mut Vec<MiniBlockChunk>,
    src: &[u128],
    bit_width_u64: u64,
    packed_chunk_size: usize,
    log_num_values: u8,
) {
    debug_assert!(
        bit_width_u64 <= 128,
        "append_u128_chunk: Stat::BitWidth produced out-of-range value {bit_width_u64} for u128"
    );
    let bit_width = bit_width_u64 as usize;
    output.push(bit_width as u128);
    let header_end = output.len();
    // Zero-init the body slots, then write through a safe `&mut [u128]`.
    // `resize` is `O(packed_chunk_size)` memset + reserve; capacity was
    // already reserved by the caller, so this is just a length bump and
    // memset. See the function-level rustdoc for the soundness rationale
    // (avoids materializing `&mut [u128]` over uninit memory).
    output.resize(header_end + packed_chunk_size, 0u128);
    let body_dest = &mut output[header_end..header_end + packed_chunk_size];
    // SAFETY: `pack_u128_chunk` requires `src.len() == ELEMS_PER_CHUNK`,
    // `bit_width <= 128`, and `dest.len() * 16 == bit_width * ELEMS_PER_CHUNK / 8`.
    // (1) Caller of `append_u128_chunk` slices `src` to exactly one chunk; the
    // call sites in `bitpack_chunked_u128_dispatch` always pass a 1024-element
    // window. (2) `bit_width_u64 <= 128` is debug-asserted at function entry
    // and `Stat::BitWidth` is `<= bits_per_value = 128` by construction.
    // (3) `packed_chunk_size = bit_width * ELEMS_PER_CHUNK / 128` (in u128
    // words), matching the framing formula exactly.
    unsafe { pack_u128_chunk(bit_width, src, body_dest) };
    chunks.push(MiniBlockChunk {
        buffer_sizes: smallvec::smallvec![
            ((1 + packed_chunk_size) * std::mem::size_of::<u128>()) as u32
        ],
        log_num_values,
    });
}

/// Pack a 1024-element u128 chunk with width-based dispatch. The body byte count
/// is always `bit_width * 1024 / 8`, identical across all five branches:
///   - bit_width == 0: no body bytes (`dest_u128` is empty).
///   - bit_width 1..=32: write FastLanes u32 lane×row layout into `dest_u128` (cast to u32).
///   - bit_width 33..=64: write FastLanes u64 lane×row layout (cast to u64).
///   - bit_width 65..=127: low 64 bits as u64 words, then the high bits in FastLanes u64
///     layout at width `bit_width - 64`.
///   - bit_width == 128: identity — body holds raw u128 values, written via `copy_nonoverlapping`.
///
/// The branch is selected by `u128_kernel_for(bit_width)` (single source of truth shared
/// with `unpack_u128_chunk`). `dest_u128.len()` must equal `1024 * bit_width / 128`, the
/// standard u128 framing used by the generic `bitpack_chunked` machinery — alignment is
/// sufficient for `bytemuck::cast_slice_mut::<u128, u32>` / `<u64>` because u128 is
/// 16-byte aligned.
///
/// Every value must be below `2^bit_width`. Lance writers take the width from the bitwise OR
/// of the same values, so a negative i128 always gets `bit_width = 128`. In every branch, a
/// value that does not fit keeps only its low `bit_width` bits, as in the 8 to 64-bit
/// kernels, and is never read or written out of bounds. Debug builds assert each value.
///
/// # Safety
/// Caller guarantees:
/// - `src.len() == ELEMS_PER_CHUNK` (1024).
/// - `dest_u128.len() * 16 == bit_width * ELEMS_PER_CHUNK / 8`.
/// - `dest_u128` is a `&mut [u128]`, so its base pointer is 16-byte aligned;
///   `bytemuck::cast_slice_mut::<u128, u32>` and `<u128, u64>` therefore
///   satisfy their alignment requirements unconditionally — there is no
///   alignment-failure path for the narrow branches.
/// - `bit_width <= 128`.
/// - `BitPacking::unchecked_pack`'s contract requires `bit_width <= size_of::<T>() * 8`,
///   which is satisfied by construction: `T = u32` for 1..=32, `u64` for 33..=64, and
///   `u64` at `bit_width - 64` for the high bits of 65..=127. The 0 and 128 arms
///   short-circuit and never call into `BitPacking`.
unsafe fn pack_u128_chunk(bit_width: usize, src: &[u128], dest_u128: &mut [u128]) {
    debug_assert_eq!(src.len(), ELEMS_PER_CHUNK as usize);
    debug_assert!(
        bit_width <= 128,
        "pack_u128_chunk: bit_width={bit_width} > 128"
    );
    let expected_body_bytes = bit_width * ELEMS_PER_CHUNK as usize / 8;
    debug_assert_eq!(std::mem::size_of_val(dest_u128), expected_body_bytes);

    match u128_kernel_for(bit_width) {
        U128Kernel::Zero => {
            // bit_width == 0: every value is implicitly zero, body is empty.
            debug_assert!(
                src.iter().all(|&v| v == 0),
                "pack_u128_chunk: bit_width=0 requires all values zero"
            );
        }
        U128Kernel::Memcpy => {
            // bit_width == 128: every value occupies one whole u128 word in the body.
            debug_assert_eq!(dest_u128.len(), ELEMS_PER_CHUNK as usize);
            // SAFETY: `src` and `dest_u128` both hold 1024 values at width 128, and
            // `dest_u128` is a unique borrow, so the copy stays in bounds and cannot overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dest_u128.as_mut_ptr(), src.len());
            }
        }
        U128Kernel::NarrowU32 => {
            // bit_width 1..=32: values below `2^bit_width` have their high 96 bits clear, so
            // casting to `u32` is lossless.
            let mut narrow = [std::mem::MaybeUninit::<u32>::uninit(); ELEMS_PER_CHUNK as usize];
            for (n, &v) in narrow.iter_mut().zip(src.iter()) {
                debug_assert!(
                    v >> bit_width == 0,
                    "pack_u128_chunk narrow-u32: value {v:#x} exceeds bit_width={bit_width}"
                );
                n.write(v as u32);
            }
            // SAFETY: caller guarantees `src.len() == ELEMS_PER_CHUNK`, so every element of
            // `narrow` was initialized above. `MaybeUninit<u32>` has the same layout and
            // alignment as `u32`.
            let narrow = unsafe {
                std::slice::from_raw_parts(narrow.as_ptr().cast::<u32>(), ELEMS_PER_CHUNK as usize)
            };
            let dest_u32 = bytemuck::cast_slice_mut::<u128, u32>(dest_u128);
            // SAFETY: `narrow` is 1024 values, `dest_u32` is `32 * bit_width` words, which
            // is `1024 * bit_width / 32`, and `bit_width <= 32` here.
            unsafe { BitPacking::unchecked_pack(bit_width, narrow, dest_u32) };
        }
        U128Kernel::NarrowU64 => {
            // bit_width 33..=64: values below `2^bit_width` fit in a `u64`.
            let mut narrow = [std::mem::MaybeUninit::<u64>::uninit(); ELEMS_PER_CHUNK as usize];
            for (n, &v) in narrow.iter_mut().zip(src.iter()) {
                debug_assert!(
                    v >> bit_width == 0,
                    "pack_u128_chunk narrow-u64: value {v:#x} exceeds bit_width={bit_width}"
                );
                n.write(v as u64);
            }
            // SAFETY: caller guarantees `src.len() == ELEMS_PER_CHUNK`, so every element of
            // `narrow` was initialized above. `MaybeUninit<u64>` has the same layout and
            // alignment as `u64`.
            let narrow = unsafe {
                std::slice::from_raw_parts(narrow.as_ptr().cast::<u64>(), ELEMS_PER_CHUNK as usize)
            };
            let dest_u64 = bytemuck::cast_slice_mut::<u128, u64>(dest_u128);
            // SAFETY: `narrow` is 1024 values, `dest_u64` is `16 * bit_width` words, which
            // is `1024 * bit_width / 64`, and `bit_width <= 64` here.
            unsafe { BitPacking::unchecked_pack(bit_width, narrow, dest_u64) };
        }
        U128Kernel::SplitU64 => {
            // bit_width 65..=127: the first 1024 u64 words hold the low halves; the
            // remaining `16 * (bit_width - 64)` words hold the packed high halves.
            let dest_u64 = bytemuck::cast_slice_mut::<u128, u64>(dest_u128);
            let (low, high) = dest_u64.split_at_mut(ELEMS_PER_CHUNK as usize);
            let mut high_halves =
                [std::mem::MaybeUninit::<u64>::uninit(); ELEMS_PER_CHUNK as usize];
            for ((l, h), &v) in low.iter_mut().zip(high_halves.iter_mut()).zip(src.iter()) {
                debug_assert!(
                    v >> bit_width == 0,
                    "pack_u128_chunk split-u64: value {v:#x} exceeds bit_width={bit_width}"
                );
                *l = v as u64;
                h.write((v >> 64) as u64);
            }
            // SAFETY: caller guarantees `src.len() == ELEMS_PER_CHUNK`, so every element of
            // `high_halves` was initialized above. `MaybeUninit<u64>` has the same layout and
            // alignment as `u64`.
            let high_halves = unsafe {
                std::slice::from_raw_parts(
                    high_halves.as_ptr().cast::<u64>(),
                    ELEMS_PER_CHUNK as usize,
                )
            };
            // SAFETY: `high_halves` is 1024 values and `high` is the remaining
            // `16 * (bit_width - 64)` words, which is `1024 * (bit_width - 64) / 64`, with
            // `bit_width - 64 < 64`.
            unsafe { BitPacking::unchecked_pack(bit_width - 64, high_halves, high) };
        }
    }
}

/// Unpack a 1024-element u128 chunk with width-based dispatch matching
/// `pack_u128_chunk` exactly (both call `u128_kernel_for`). `body_bytes` is the
/// chunk body (after the 16-byte header) and must have length
/// `bit_width * 1024 / 8`. `dest.len()` must be 1024.
///
/// For each kernel branch, aligned `body_bytes` are borrowed directly without copying;
/// unaligned slices are staged into an uninitialized stack-local typed buffer (no heap
/// allocation, no zero-fill) via byte-level `copy_nonoverlapping`. `BitPackingUninit::
/// unchecked_unpack_uninit` unpacks directly into an uninitialized stack buffer, and the
/// narrow branches zero-extend each lane back to `u128`; unpacked values are below
/// `2^bit_width` by construction. The `bit_width == 128` arm short-circuits to a single
/// byte-level memcpy that mirrors the encoder's `copy_nonoverlapping`
/// fast-path — no intermediate `Vec`, no second `copy_from_slice`.
///
/// # Safety
/// Caller guarantees:
/// - `body_bytes.len() == bit_width * ELEMS_PER_CHUNK / 8`
///   (also asserted hard at the function entry).
/// - `dest.len() == ELEMS_PER_CHUNK` (1024).
/// - `bit_width <= 128`.
/// - `BitPacking::unchecked_unpack`'s contract requires `bit_width <= size_of::<T>() * 8`,
///   which is satisfied by construction: `T = u32` for 1..=32, `u64` for 33..=64, and
///   `u64` at `bit_width - 64` for the high bits of 65..=127. The 0 and 128 arms
///   short-circuit (zero-fill and memcpy respectively) and never call into `BitPacking`.
unsafe fn unpack_u128_chunk(bit_width: usize, body_bytes: &[u8], dest: &mut [u128]) {
    debug_assert_eq!(dest.len(), ELEMS_PER_CHUNK as usize);
    debug_assert!(
        bit_width <= 128,
        "unpack_u128_chunk: bit_width={bit_width} > 128"
    );
    // Hard-asserted at the decode-input boundary: the body byte count is the only
    // contract surface that is reachable from on-disk framing, so a corrupt or
    // truncated chunk must produce a defined panic in release builds rather than
    // out-of-bounds reads inside the kernel branches.
    assert_eq!(
        body_bytes.len(),
        bit_width * ELEMS_PER_CHUNK as usize / 8,
        "unpack_u128_chunk: body_bytes.len()={} does not match bit_width={} (expected {})",
        body_bytes.len(),
        bit_width,
        bit_width * ELEMS_PER_CHUNK as usize / 8
    );

    match u128_kernel_for(bit_width) {
        U128Kernel::Zero => {
            // bit_width == 0: body is empty; every value is implicitly zero.
            dest.fill(0);
        }
        U128Kernel::Memcpy => {
            // bit_width == 128: identity. Body is exactly `ELEMS_PER_CHUNK` u128
            // values byte-for-byte, mirroring the encoder's `copy_nonoverlapping`
            // fast-path. Single byte-level memcpy: no alignment requirement on
            // the on-disk source, no intermediate heap allocation, no second
            // copy. Important for the worst case (negative i128 columns) which
            // hits this path on every chunk.
            debug_assert_eq!(
                body_bytes.len(),
                ELEMS_PER_CHUNK as usize * 16,
                "unpack_u128_chunk Memcpy: body bytes must be exactly 1024 * 16; \
                 got {} (header outer-assertion already covers this for bit_width=128)",
                body_bytes.len()
            );
            // SAFETY: `body_bytes` is `1024 * 16` bytes (asserted at entry) and `dest`
            // holds 1024 u128 values, which have no invalid bit patterns.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    body_bytes.as_ptr(),
                    dest.as_mut_ptr() as *mut u8,
                    body_bytes.len(),
                );
            }
        }
        U128Kernel::NarrowU32 => {
            // bit_width 1..=32: borrow `body_bytes` directly when already u32-aligned;
            // otherwise stage into an uninitialized stack buffer (no heap alloc, no
            // zero-fill). Unpack into an uninitialized stack buffer, then zero-extend
            // each lane to u128. `words <= ELEMS_PER_CHUNK` for `bit_width <= 32`.
            let words = bit_width * (ELEMS_PER_CHUNK as usize / 32);
            debug_assert!(words <= ELEMS_PER_CHUNK as usize);
            let mut packed_buf = [std::mem::MaybeUninit::<u32>::uninit(); ELEMS_PER_CHUNK as usize];
            let packed: &[u32] =
                if let Ok(aligned) = bytemuck::try_cast_slice::<u8, u32>(body_bytes) {
                    aligned
                } else {
                    // SAFETY: `body_bytes` is `words * size_of::<u32>()` bytes (asserted at
                    // entry), with `words <= ELEMS_PER_CHUNK`, so copying into `packed_buf`
                    // stays in bounds, cannot overlap, and initializes the first `words`
                    // elements. Only that initialized prefix is exposed as `&[u32]`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            body_bytes.as_ptr(),
                            packed_buf.as_mut_ptr().cast::<u8>(),
                            body_bytes.len(),
                        );
                        std::slice::from_raw_parts(packed_buf.as_ptr().cast::<u32>(), words)
                    }
                };
            let mut narrow = [std::mem::MaybeUninit::<u32>::uninit(); ELEMS_PER_CHUNK as usize];
            // SAFETY: `packed` has `words = 1024 * bit_width / 32` initialized elements,
            // `narrow` has 1024 slots, and `bit_width <= 32`. `unchecked_unpack_uninit`
            // initializes every element of `narrow` before returning.
            let narrow = unsafe {
                BitPackingUninit::unchecked_unpack_uninit(bit_width, packed, &mut narrow);
                std::slice::from_raw_parts(narrow.as_ptr().cast::<u32>(), ELEMS_PER_CHUNK as usize)
            };
            for (d, &v) in dest.iter_mut().zip(narrow.iter()) {
                *d = v as u128;
            }
        }
        U128Kernel::NarrowU64 => {
            // bit_width 33..=64: same borrow-or-uninit-stage pattern with u64 lanes.
            let words = bit_width * (ELEMS_PER_CHUNK as usize / 64);
            debug_assert!(words <= ELEMS_PER_CHUNK as usize);
            let mut packed_buf = [std::mem::MaybeUninit::<u64>::uninit(); ELEMS_PER_CHUNK as usize];
            let packed: &[u64] =
                if let Ok(aligned) = bytemuck::try_cast_slice::<u8, u64>(body_bytes) {
                    aligned
                } else {
                    // SAFETY: `body_bytes` is `words * size_of::<u64>()` bytes (asserted at
                    // entry), with `words <= ELEMS_PER_CHUNK`, so copying into `packed_buf`
                    // stays in bounds, cannot overlap, and initializes the first `words`
                    // elements. Only that initialized prefix is exposed as `&[u64]`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            body_bytes.as_ptr(),
                            packed_buf.as_mut_ptr().cast::<u8>(),
                            body_bytes.len(),
                        );
                        std::slice::from_raw_parts(packed_buf.as_ptr().cast::<u64>(), words)
                    }
                };
            let mut narrow = [std::mem::MaybeUninit::<u64>::uninit(); ELEMS_PER_CHUNK as usize];
            // SAFETY: `packed` has `words = 1024 * bit_width / 64` initialized elements,
            // `narrow` has 1024 slots, and `bit_width <= 64`. `unchecked_unpack_uninit`
            // initializes every element of `narrow` before returning.
            let narrow = unsafe {
                BitPackingUninit::unchecked_unpack_uninit(bit_width, packed, &mut narrow);
                std::slice::from_raw_parts(narrow.as_ptr().cast::<u64>(), ELEMS_PER_CHUNK as usize)
            };
            for (d, &v) in dest.iter_mut().zip(narrow.iter()) {
                *d = v as u128;
            }
        }
        U128Kernel::SplitU64 => {
            // bit_width 65..=127: borrow the low halves and packed high halves directly
            // when u64-aligned; otherwise stage into uninitialized stack buffers, unpack
            // the high halves into an uninitialized buffer, then join.
            let low_bytes = ELEMS_PER_CHUNK as usize * 8;
            let high_width = bit_width - 64;
            let high_words = high_width * (ELEMS_PER_CHUNK as usize / 64);
            let (low_src, high_src) = body_bytes.split_at(low_bytes);
            let mut low_buf = [std::mem::MaybeUninit::<u64>::uninit(); ELEMS_PER_CHUNK as usize];
            let low: &[u64] = if let Ok(aligned) = bytemuck::try_cast_slice::<u8, u64>(low_src) {
                aligned
            } else {
                // SAFETY: `low_src` is `ELEMS_PER_CHUNK * size_of::<u64>()` bytes
                // (asserted at entry), cannot overlap the local buffer, and initializes
                // every element of `low_buf`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        low_src.as_ptr(),
                        low_buf.as_mut_ptr().cast::<u8>(),
                        low_bytes,
                    );
                    std::slice::from_raw_parts(
                        low_buf.as_ptr().cast::<u64>(),
                        ELEMS_PER_CHUNK as usize,
                    )
                }
            };
            let mut packed_buf = [std::mem::MaybeUninit::<u64>::uninit(); ELEMS_PER_CHUNK as usize];
            let packed: &[u64] = if let Ok(aligned) = bytemuck::try_cast_slice::<u8, u64>(high_src)
            {
                aligned
            } else {
                // SAFETY: `high_src` is `high_words * size_of::<u64>()` bytes (asserted
                // at entry), with `high_words < ELEMS_PER_CHUNK`, so copying into
                // `packed_buf` stays in bounds, cannot overlap, and initializes the first
                // `high_words` elements. Only that initialized prefix is exposed as
                // `&[u64]`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        high_src.as_ptr(),
                        packed_buf.as_mut_ptr().cast::<u8>(),
                        high_src.len(),
                    );
                    std::slice::from_raw_parts(packed_buf.as_ptr().cast::<u64>(), high_words)
                }
            };
            let mut high = [std::mem::MaybeUninit::<u64>::uninit(); ELEMS_PER_CHUNK as usize];
            // SAFETY: `packed` has `high_words = 1024 * high_width / 64` initialized
            // elements, `high` has 1024 slots, and `high_width < 64`.
            // `unchecked_unpack_uninit` initializes every element of `high` before
            // returning.
            let high = unsafe {
                BitPackingUninit::unchecked_unpack_uninit(high_width, packed, &mut high);
                std::slice::from_raw_parts(high.as_ptr().cast::<u64>(), ELEMS_PER_CHUNK as usize)
            };
            for ((d, &l), &h) in dest.iter_mut().zip(low.iter()).zip(high.iter()) {
                *d = (u128::from(h) << 64) | u128::from(l);
            }
        }
    }
}

/// Out-of-line bitpacking for 128-bit values. Every complete block of 1024 values goes
/// through `pack_u128_chunk`, so the payload uses the same per-width layout as inline chunks.
/// The tail is padded or stored raw by the same rule as [`bitpack_out_of_line_vec`].
fn bitpack_out_of_line_u128(data: FixedWidthDataBlock, compressed_bit_width: usize) -> LanceBuffer {
    let values = data.data.borrow_to_typed_slice::<u128>();
    let values = values.as_ref();
    let chunk_len = ELEMS_PER_CHUNK as usize;
    let words_per_chunk = chunk_len * compressed_bit_width / 128;
    let num_whole_chunks = values.len() / chunk_len;
    let tail = &values[num_whole_chunks * chunk_len..];
    let pad_tail = !tail.is_empty()
        && compressed_bit_width * (chunk_len - tail.len())
            < 128_usize.saturating_sub(compressed_bit_width) * tail.len();
    let tail_words = if pad_tail {
        words_per_chunk
    } else {
        tail.len()
    };
    let tail_start = num_whole_chunks * words_per_chunk;
    let mut output = vec![0u128; tail_start + tail_words];

    for chunk_idx in 0..num_whole_chunks {
        let src = &values[chunk_idx * chunk_len..][..chunk_len];
        let dest = &mut output[chunk_idx * words_per_chunk..][..words_per_chunk];
        // SAFETY: `src` is one block, `dest` holds `compressed_bit_width * 8` words, and
        // `compress` rejects widths above 128. The selector passes the largest per-block
        // `Stat::BitWidth`, so every value fits; see `pack_u128_chunk` for one that does not.
        unsafe { pack_u128_chunk(compressed_bit_width, src, dest) };
    }
    if pad_tail {
        let mut padded = vec![0u128; chunk_len];
        padded[..tail.len()].copy_from_slice(tail);
        // SAFETY: as above; zero padding fits in any width.
        unsafe { pack_u128_chunk(compressed_bit_width, &padded, &mut output[tail_start..]) };
    } else {
        output[tail_start..].copy_from_slice(tail);
    }
    LanceBuffer::reinterpret_vec(output)
}

/// Inverse of [`bitpack_out_of_line_u128`]. The caller has checked that `data` has the
/// raw-tail or padded-tail length for `num_values` (`out_of_line_payload_byte_lengths`).
/// A zero-width payload holds at most a raw tail, so it does not bound `num_values`; a count
/// whose output length overflows or cannot be allocated returns an error.
fn unpack_out_of_line_u128(
    data: &LanceBuffer,
    num_values: usize,
    compressed_bit_width: usize,
) -> Result<FixedWidthDataBlock> {
    let chunk_len = ELEMS_PER_CHUNK as usize;
    let body_bytes = chunk_len * compressed_bit_width / 8;
    let num_whole_chunks = num_values / chunk_len;
    let tail_len = num_values % chunk_len;
    let tail_start = num_whole_chunks * body_bytes;
    // At equal lengths the writer stores the tail raw, so check that layout first.
    let tail_is_raw = tail_len > 0 && data.len() == tail_start + tail_len * 16;
    let tail_values = if tail_is_raw || tail_len == 0 {
        tail_len
    } else {
        chunk_len
    };
    let decoded_len = (num_whole_chunks * chunk_len)
        .checked_add(tail_values)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "Out-of-line bitpacking output length overflows usize for {num_values} values"
            ))
        })?;
    let mut decoded: Vec<u128> =
        try_vec_with_capacity(decoded_len as u64, "Out-of-line bitpacking output")?;
    decoded.resize(decoded_len, 0);

    for chunk_idx in 0..num_whole_chunks {
        let body = &data[chunk_idx * body_bytes..][..body_bytes];
        let dest = &mut decoded[chunk_idx * chunk_len..][..chunk_len];
        // SAFETY: the payload length check covers every complete block; `dest` is one block.
        unsafe { unpack_u128_chunk(compressed_bit_width, body, dest) };
    }
    let tail_dest = &mut decoded[num_whole_chunks * chunk_len..];
    if tail_is_raw {
        bytemuck::cast_slice_mut::<u128, u8>(tail_dest).copy_from_slice(&data[tail_start..]);
    } else if tail_len > 0 {
        // SAFETY: a padded tail is one full packed block and `tail_dest` is one block.
        unsafe {
            unpack_u128_chunk(
                compressed_bit_width,
                &data[tail_start..][..body_bytes],
                tail_dest,
            )
        };
        decoded.truncate(num_values);
    }

    Ok(FixedWidthDataBlock {
        data: LanceBuffer::reinterpret_vec(decoded),
        bits_per_value: 128,
        num_values: num_values as u64,
        block_info: BlockInfo::new(),
    })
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

    pub(crate) fn from_description(description: &metadata::OutOfLineBitpacking) -> Result<Self> {
        Ok(Self::new(
            description.packed_width()?,
            description.uncompressed_bits_per_value,
        ))
    }

    pub(crate) fn from_fsl(description: &metadata::OutOfLineBitpacking) -> Result<Self> {
        let width = description.uncompressed_bits_per_value;
        if !matches!(width, 8 | 16 | 32 | 64) {
            return Err(Error::invalid_input(format!(
                "FSL out-of-line bitpacking requires an 8, 16, 32, or 64-bit word, got {width}"
            )));
        }
        let packed = description.packed_width()?;
        out_of_line_payload_byte_lengths(0, width, packed)?;
        Ok(Self::new(packed, width))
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
        let mut aligned_words: Vec<std::mem::MaybeUninit<T>> = Vec::new();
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
                // `MaybeUninit` skips zero-filling words that the copy overwrites anyway.
                let needed = row.len() / std::mem::size_of::<T>();
                aligned_words.resize(needed, std::mem::MaybeUninit::uninit());
                // SAFETY: `row` holds `needed * size_of::<T>()` bytes and `aligned_words`
                // has `needed` slots; copying those bytes in fully initializes every slot
                // before `from_raw_parts` reads them.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        row.as_ptr(),
                        aligned_words.as_mut_ptr().cast::<u8>(),
                        row.len(),
                    );
                    std::slice::from_raw_parts(aligned_words.as_ptr().cast::<T>(), needed)
                }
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
        if self.compressed_bit_width > self.uncompressed_bit_width {
            return Err(Error::invalid_input(format!(
                "Out-of-line bitpacking width {} exceeds {}-bit values",
                self.compressed_bit_width, self.uncompressed_bit_width
            )));
        }
        let compressed = match fixed_width.bits_per_value {
            8 => bitpack_out_of_line::<u8>(fixed_width, self.compressed_bit_width as usize),
            16 => bitpack_out_of_line::<u16>(fixed_width, self.compressed_bit_width as usize),
            32 => bitpack_out_of_line::<u32>(fixed_width, self.compressed_bit_width as usize),
            64 => bitpack_out_of_line::<u64>(fixed_width, self.compressed_bit_width as usize),
            128 => bitpack_out_of_line_u128(fixed_width, self.compressed_bit_width as usize),
            w => {
                return Err(Error::invalid_input(format!(
                    "Bitpacking word size must be 8, 16, 32, 64, or 128, got {w}"
                )));
            }
        };
        Ok((
            Some(compressed),
            EncodingUtils::out_of_line_bitpacking(
                self.uncompressed_bit_width,
                self.compressed_bit_width,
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

    fn decompress_single_fixed(
        &self,
        data: &[u8],
        num_values: u64,
        index: usize,
        out: &mut [u8],
    ) -> Option<Result<()>> {
        if self.compressed_bit_width > self.uncompressed_bit_width || (index as u64) >= num_values {
            return None;
        }
        let num_values_usize = usize::try_from(num_values).ok()?;
        let [raw_tail_bytes, padded_tail_bytes] = out_of_line_payload_byte_lengths(
            num_values,
            self.uncompressed_bit_width,
            self.compressed_bit_width,
        )
        .ok()?;
        if data.len() as u64 != raw_tail_bytes && data.len() as u64 != padded_tail_bytes {
            return None;
        }
        let bit_width = self.compressed_bit_width as usize;
        let num_whole_chunks = num_values_usize / ELEMS_PER_CHUNK as usize;
        let tail_values = num_values_usize % ELEMS_PER_CHUNK as usize;
        let chunk_idx = index / ELEMS_PER_CHUNK as usize;
        let in_chunk = index % ELEMS_PER_CHUNK as usize;

        macro_rules! unpack_ool {
            ($ty:ty, $bits:expr) => {{
                let words: std::borrow::Cow<'_, [$ty]> =
                    match bytemuck::try_cast_slice::<u8, $ty>(data) {
                        Ok(slice) => std::borrow::Cow::Borrowed(slice),
                        Err(_) => std::borrow::Cow::Owned(
                            data.chunks_exact(std::mem::size_of::<$ty>())
                                .map(|c| <$ty>::from_le_bytes(c.try_into().unwrap()))
                                .collect(),
                        ),
                    };
                let words_per_chunk = (ELEMS_PER_CHUNK as usize * bit_width).div_ceil($bits);
                let expected_full_words = num_whole_chunks * words_per_chunk;
                let tail_is_raw =
                    tail_values > 0 && words.len() == expected_full_words + tail_values;
                let val = if chunk_idx == num_whole_chunks && tail_is_raw {
                    words[expected_full_words + in_chunk]
                } else if bit_width == 0 {
                    0 as $ty
                } else {
                    let chunk_start = chunk_idx * words_per_chunk;
                    // SAFETY: payload length validated against out_of_line_payload_byte_lengths,
                    // bit_width <= $bits, and in_chunk < ELEMS_PER_CHUNK (1024).
                    unsafe {
                        <$ty>::unchecked_unpack_single(
                            bit_width,
                            &words[chunk_start..chunk_start + words_per_chunk],
                            in_chunk,
                        )
                    }
                };
                out.copy_from_slice(&val.to_ne_bytes());
                Some(Ok(()))
            }};
        }

        match (self.uncompressed_bit_width, out.len()) {
            (8, 1) => unpack_ool!(u8, 8),
            (16, 2) => unpack_ool!(u16, 16),
            (32, 4) => unpack_ool!(u32, 32),
            (64, 8) => unpack_ool!(u64, 64),
            _ => None,
        }
    }

    fn decompress_single_u16(
        &self,
        data: &[u8],
        num_values: u64,
        index: usize,
    ) -> Option<Result<u16>> {
        if self.uncompressed_bit_width != 16 || self.compressed_bit_width > 16 {
            return None;
        }
        let Ok(num_values_usize) = usize::try_from(num_values) else {
            return Some(Err(Error::invalid_input(
                "Out-of-line bitpacking cardinality does not fit usize",
            )));
        };
        if index >= num_values_usize {
            return Some(Err(Error::corrupt_file_named(
                "out-of-line bitpacking",
                format!("index {index} out of bounds for {num_values} values"),
            )));
        }
        let [raw_tail_bytes, padded_tail_bytes] = match out_of_line_payload_byte_lengths(
            num_values,
            self.uncompressed_bit_width,
            self.compressed_bit_width,
        ) {
            Ok(lengths) => lengths,
            Err(err) => return Some(Err(err)),
        };
        if data.len() as u64 != raw_tail_bytes && data.len() as u64 != padded_tail_bytes {
            return Some(Err(Error::corrupt_file_named(
                "out-of-line bitpacking",
                format!(
                    "payload has {} bytes, expected {raw_tail_bytes} bytes (raw tail) or \
                     {padded_tail_bytes} bytes (padded tail) for {num_values} values",
                    data.len()
                ),
            )));
        }
        let bit_width = self.compressed_bit_width as usize;
        let words: std::borrow::Cow<'_, [u16]> = match bytemuck::try_cast_slice::<u8, u16>(data) {
            Ok(slice) => std::borrow::Cow::Borrowed(slice),
            Err(_) => std::borrow::Cow::Owned(
                data.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect(),
            ),
        };
        let words_per_chunk = (ELEMS_PER_CHUNK as usize * bit_width).div_ceil(16);
        let num_whole_chunks = num_values_usize / ELEMS_PER_CHUNK as usize;
        let tail_values = num_values_usize % ELEMS_PER_CHUNK as usize;
        let expected_full_words = num_whole_chunks * words_per_chunk;
        let tail_is_raw = tail_values > 0 && words.len() == expected_full_words + tail_values;
        let chunk_idx = index / ELEMS_PER_CHUNK as usize;
        let in_chunk = index % ELEMS_PER_CHUNK as usize;
        if chunk_idx == num_whole_chunks && tail_is_raw {
            Some(Ok(words[expected_full_words + in_chunk]))
        } else if bit_width == 0 {
            Some(Ok(0))
        } else {
            let chunk_start = chunk_idx * words_per_chunk;
            // SAFETY: payload length was validated against out_of_line_payload_byte_lengths,
            // bit_width <= 16, and in_chunk < ELEMS_PER_CHUNK (1024).
            Some(Ok(unsafe {
                u16::unchecked_unpack_single(
                    bit_width,
                    &words[chunk_start..chunk_start + words_per_chunk],
                    in_chunk,
                )
            }))
        }
    }

    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let data = require_block_payload(data, "Out-of-line bitpacking")?;
        let word_size = match self.uncompressed_bit_width {
            8 => std::mem::size_of::<u8>(),
            16 => std::mem::size_of::<u16>(),
            32 => std::mem::size_of::<u32>(),
            64 => std::mem::size_of::<u64>(),
            128 => std::mem::size_of::<u128>(),
            bits => {
                return Err(Error::invalid_input(format!(
                    "Bitpacking word size must be 8, 16, 32, 64, or 128, got {bits}"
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
            128 => unpack_out_of_line_u128(
                &block.data,
                num_values,
                self.compressed_bit_width as usize,
            )?,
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
        ELEMS_PER_CHUNK, InlineBitpacking, OutOfLineBitpacking, U128Kernel, bitpack_out_of_line,
        pack_u128_chunk, u128_kernel_for, unpack_out_of_line, unpack_u128_chunk,
    };
    use crate::{
        buffer::LanceBuffer,
        compression::{BlockCompressor, BlockDecompressor, MiniBlockDecompressor},
        data::{BlockInfo, DataBlock, FixedWidthDataBlock},
        encodings::logical::primitive::miniblock::{
            MiniBlockCompressionContext, MiniBlockCompressor,
        },
        statistics::ComputeStat,
        testing::{TestCases, check_round_trip_encoding_of_data},
    };
    use lance_core::Error;
    use proptest::prelude::*;

    /// The framing context a mini-block page hands a value codec. These tests drive the
    /// codec directly, so they use the same defaults the other physical codecs' tests do.
    fn test_compression_context() -> MiniBlockCompressionContext {
        MiniBlockCompressionContext::new(0, true, true)
    }

    #[rstest]
    #[case::u8(8)]
    #[case::u16(16)]
    #[case::u32(32)]
    #[case::u64(64)]
    #[case::u128(128)]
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
    #[case::u128(128)]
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
        // Arrow checks alignment even for empty buffers when building an array.
        assert_eq!(
            block.data.as_ptr().align_offset((bit_width / 8) as usize),
            0
        );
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
        InlineBitpacking::append_selected_ranges(
            &data,
            num_values as u64,
            std::iter::once(Ok(0..num_values as u64)),
            num_values as u64,
            &mut output,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(output, values[..num_values]);
        if num_values == ELEMS_PER_CHUNK as usize {
            assert!(
                scratch.is_empty() && scratch.capacity() == 0,
                "singleton full-chunk decode must write directly to output without allocating scratch"
            );
        } else {
            assert_eq!(scratch.len(), ELEMS_PER_CHUNK as usize);
        }

        // Sparse O(1) extraction avoids allocating or populating scratch, including
        // when multiple sparse instructions stay within SPARSE_UNPACK_THRESHOLD.
        let mut sparse_out = Vec::<T>::with_capacity(20);
        let mut sparse_scratch = Vec::<T>::new();
        InlineBitpacking::append_selected_ranges(
            &data,
            num_values as u64,
            [Ok(10..20), Ok(25..35)].into_iter(),
            20,
            &mut sparse_out,
            &mut sparse_scratch,
        )
        .unwrap();
        assert_eq!(sparse_out, [&values[10..20], &values[25..35]].concat());
        assert!(sparse_scratch.is_empty() && sparse_scratch.capacity() == 0);

        // Multi-instruction groups exceeding SPARSE_UNPACK_THRESHOLD unpack once into
        // scratch even when each individual range is <= SPARSE_UNPACK_THRESHOLD.
        let prev_len = output.len();
        output.reserve(40);
        InlineBitpacking::append_selected_ranges(
            &data,
            num_values as u64,
            [Ok(10..30), Ok(15..35)].into_iter(),
            40,
            &mut output,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(
            &output[prev_len..],
            [&values[10..30], &values[15..35]].concat()
        );
        assert_eq!(scratch.len(), ELEMS_PER_CHUNK as usize);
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
        let error = InlineBitpacking::append_selected_ranges(
            &0_u32.to_le_bytes(),
            1,
            [Ok(0..1), Ok(0..2)].into_iter(),
            3,
            &mut output,
            &mut scratch,
        )
        .unwrap_err();
        assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
        assert!(error.to_string().contains("selection"));
        let error = InlineBitpacking::append_selected_ranges(
            &33_u32.to_le_bytes(),
            1,
            std::iter::once(Ok(0..1)),
            1,
            &mut output,
            &mut scratch,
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

    // End-to-end guard for the version gate: on 2.3 (the only version whose strategy composes
    // the wide bitpacking selector) the chooser must pick inline bitpacking for Decimal128 data
    // and the file must round-trip through the per-chunk u128 dispatch. Every value is distinct
    // so the page is not dictionary encoded; otherwise only the dictionary indices would be
    // bitpacked and the u128 path would never run. The non-null cases pin that 128-bit pages
    // stay off the direct inline-bitpacking decode path; the nullable case adds definition
    // levels, which takes the generic path regardless.
    #[rstest]
    #[case::narrow_u32(24, false)]
    #[case::narrow_u64(40, false)]
    #[case::split_u64(100, false)]
    #[case::narrow_then_memcpy(128, false)]
    #[case::narrow_u32_with_nulls(24, true)]
    #[test_log::test(tokio::test)]
    async fn test_decimal128_u128_bitpacking_round_trips_on_2_3(
        #[case] bit_width: u32,
        #[case] with_nulls: bool,
    ) {
        use crate::testing::TestEncoding;
        use arrow_array::Decimal128Array;

        // The ranges and indices start, end, or cross the 1024-value chunk boundary.
        let test_cases = TestCases::default()
            .with_range(0..500)
            .with_range(1000..1100)
            .with_range(1500..2048)
            .with_indices(vec![0])
            .with_indices(vec![1023, 1024])
            .with_indices(vec![5, 1500, 2047])
            .with_expected_encoding("inline_bitpacking")
            .with_encodings([TestEncoding::StructuralSparse]);

        // 2048 distinct values spanning two 1024-value chunks. Setting bit `bit_width - 1`
        // pins each chunk's bit width. A page of only full-width chunks is not bitpacked at
        // all, so the 128-bit case packs a narrow first chunk and a negative second chunk.
        let pinned_width = if bit_width == 128 { 24 } else { bit_width };
        let values = (0..2048_i128).map(|i| {
            let value = if bit_width == 128 && i >= 1024 {
                -i
            } else {
                (1_i128 << (pinned_width - 1)) | i
            };
            (!with_nulls || i % 7 != 0).then_some(value)
        });
        let array = Decimal128Array::from_iter(values)
            .with_precision_and_scale(38, 0)
            .unwrap();
        let arrays = vec![Arc::new(array) as Arc<dyn Array>];

        // Disable BSS so bitpacking (not byte-stream split) is the selected encoding, and
        // dictionary encoding so the values themselves are bitpacked.
        let metadata = HashMap::from([
            ("lance-encoding:bss".to_string(), "off".to_string()),
            (
                "lance-encoding:dict-divisor".to_string(),
                "100000".to_string(),
            ),
        ]);

        check_round_trip_encoding_of_data(arrays, &test_cases, metadata).await;
    }

    /// Builds a `Decimal32` or `Decimal64` array of `data_type` from unscaled values.
    fn decimal_array(data_type: &DataType, values: Vec<Option<i64>>) -> Arc<dyn Array> {
        use arrow_array::{Decimal32Array, Decimal64Array};

        match data_type {
            DataType::Decimal32(precision, scale) => Arc::new(
                Decimal32Array::from_iter(values.into_iter().map(|v| v.map(|v| v as i32)))
                    .with_precision_and_scale(*precision, *scale)
                    .unwrap(),
            ),
            DataType::Decimal64(precision, scale) => Arc::new(
                Decimal64Array::from_iter(values)
                    .with_precision_and_scale(*precision, *scale)
                    .unwrap(),
            ),
            other => panic!("not a Decimal32 or Decimal64 type: {other}"),
        }
    }

    /// Decimal32 and Decimal64 are fixed-width 32 and 64-bit values, which only 2.3 accepts.
    /// The values mix signs, nulls and the largest magnitude the precision allows.
    #[rstest]
    #[case::decimal32(DataType::Decimal32(9, 2), 999_999_999)]
    #[case::decimal64(DataType::Decimal64(18, 3), 999_999_999_999_999_999)]
    #[test_log::test(tokio::test)]
    async fn test_decimal32_and_decimal64_round_trip_on_2_3(
        #[case] data_type: DataType,
        #[case] max_unscaled: i64,
    ) {
        use crate::testing::TestEncoding;

        // The ranges and indices start, end, or cross the 1024-value chunk boundary.
        let test_cases = TestCases::default()
            .with_range(0..500)
            .with_range(1000..1100)
            .with_range(1500..2048)
            .with_indices(vec![0])
            .with_indices(vec![1023, 1024])
            .with_indices(vec![5, 1500, 2047])
            .with_encodings([TestEncoding::StructuralSparse]);
        let values = (0..2048_i64)
            .map(|i| match i % 7 {
                0 => None,
                1 => Some(max_unscaled),
                2 => Some(-max_unscaled),
                _ if i % 2 == 0 => Some(i),
                _ => Some(-i),
            })
            .collect();

        check_round_trip_encoding_of_data(
            vec![decimal_array(&data_type, values)],
            &test_cases,
            HashMap::new(),
        )
        .await;
    }

    /// Small non-negative values reach the existing 32 and 64-bit inline bitpacking.
    #[rstest]
    #[case::decimal32(DataType::Decimal32(9, 2))]
    #[case::decimal64(DataType::Decimal64(18, 2))]
    #[test_log::test(tokio::test)]
    async fn test_small_decimal32_and_decimal64_values_are_bitpacked_on_2_3(
        #[case] data_type: DataType,
        #[values(false, true)] with_nulls: bool,
    ) {
        use crate::testing::TestEncoding;

        let test_cases = TestCases::default()
            .with_range(1000..1100)
            .with_indices(vec![1023, 1024])
            .with_expected_encoding("inline_bitpacking")
            .with_encodings([TestEncoding::StructuralSparse]);
        // Every value is distinct so the page is not dictionary encoded.
        let values = (0..2048_i64)
            .map(|i| (!with_nulls || i % 7 != 0).then_some((1 << 20) | i))
            .collect();
        let metadata = HashMap::from([
            ("lance-encoding:bss".to_string(), "off".to_string()),
            (
                "lance-encoding:dict-divisor".to_string(),
                "100000".to_string(),
            ),
        ]);

        check_round_trip_encoding_of_data(
            vec![decimal_array(&data_type, values)],
            &test_cases,
            metadata,
        )
        .await;
    }

    /// `FixedSizeBinary(16)` reaches the same 128-bit selector as `Decimal128`.
    #[test_log::test(tokio::test)]
    async fn test_fixed_size_binary_16_bitpacking_round_trips_on_2_3() {
        use crate::testing::TestEncoding;
        use arrow_array::FixedSizeBinaryArray;

        let test_cases = TestCases::default()
            .with_expected_encoding("inline_bitpacking")
            .with_encodings([TestEncoding::StructuralSparse]);
        let values = (0..2048_u128).map(|i| ((1 << 23) | i).to_le_bytes());
        let array = FixedSizeBinaryArray::try_from_iter(values).unwrap();
        let arrays = vec![Arc::new(array) as Arc<dyn Array>];
        let metadata = HashMap::from([
            ("lance-encoding:bss".to_string(), "off".to_string()),
            (
                "lance-encoding:dict-divisor".to_string(),
                "100000".to_string(),
            ),
        ]);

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

    /// 128-bit blocks (2.3 dictionary items) through the selector, `BlockCompressor`, and the
    /// decompressor built from the written encoding. 1024 values or fewer use inline
    /// bitpacking; larger blocks use out-of-line bitpacking with a raw or padded tail.
    #[rstest]
    #[case::inline(1000, false)]
    #[case::inline_full_chunk(1024, false)]
    #[case::raw_tail(1025, true)]
    #[case::padded_tail(2000, true)]
    #[case::no_tail(2048, true)]
    // 192 = 8 * 24 tail values: the raw and padded tails are both 3072 bytes, and the raw
    // layout must win on both sides.
    #[case::equal_length_tail(1216, true)]
    fn test_u128_block_round_trip(#[case] num_values: u64, #[case] is_out_of_line: bool) {
        use crate::compression::{
            DecompressionStrategy, DefaultDecompressionStrategy, try_wide_bitpacking_block,
        };
        use crate::format::metadata::compressive_encoding::Compression;

        let values: Vec<u128> = (0..num_values as u128).map(|i| (1 << 23) | i).collect();
        let mut block = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(values.clone()),
            bits_per_value: 128,
            num_values,
            block_info: BlockInfo::new(),
        });
        block.compute_stat();

        let compressor = try_wide_bitpacking_block(&block).expect("128-bit block is bitpacked");
        let (payload, encoding) = compressor.compress(block).unwrap();
        assert_eq!(
            matches!(
                encoding.compression,
                Some(Compression::OutOfLineBitpacking(_))
            ),
            is_out_of_line,
            "{encoding:?}"
        );
        let decompressor = DefaultDecompressionStrategy::default()
            .create_block_decompressor(&encoding)
            .unwrap();
        let decoded = decompressor.decompress(payload, num_values).unwrap();
        let DataBlock::FixedWidth(decoded) = decoded else {
            panic!("expected fixed-width data");
        };
        assert_eq!(
            decoded.data.borrow_to_typed_slice::<u128>().as_ref(),
            values
        );
    }

    /// `decompress_range` on one 128-bit chunk returns exactly the selected values in a
    /// buffer of exact capacity, which the single-instruction take path hands to Arrow as is.
    #[rstest]
    #[case::zero(0)]
    #[case::narrow_u32(24)]
    #[case::narrow_u64(40)]
    #[case::split_u64(80)]
    #[case::full_width(128)]
    fn test_u128_inline_decompress_range(#[case] bit_width: u32) {
        for num_values in [1000_u64, ELEMS_PER_CHUNK] {
            let values: Vec<u128> = (0..num_values as u128)
                .map(|i| match bit_width {
                    0 => 0,
                    128 => u128::MAX - i,
                    w => (1 << (w - 1)) | i,
                })
                .collect();
            let mut block = DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::reinterpret_vec(values.clone()),
                bits_per_value: 128,
                num_values,
                block_info: BlockInfo::new(),
            });
            block.compute_stat();
            let codec = InlineBitpacking::new(128);
            let (payload, _) = BlockCompressor::compress(&codec, block).unwrap();
            let payload = payload.unwrap();

            let n = num_values;
            for range in [0..0, 5..6, 60..75, n - 1..n, 0..n] {
                let decoded = codec
                    .decompress_range(vec![payload.clone()], n, range.clone())
                    .unwrap();
                let DataBlock::FixedWidth(decoded) = decoded else {
                    panic!("expected fixed-width data");
                };
                assert_eq!(decoded.num_values, range.end - range.start);
                assert_eq!(
                    decoded.data.borrow_to_typed_slice::<u128>().as_ref(),
                    &values[range.start as usize..range.end as usize],
                    "{range:?}"
                );
                let buffer = decoded.data.into_buffer();
                assert_eq!(buffer.capacity(), buffer.len(), "{range:?}");
            }
            for range in [std::ops::Range { start: 3, end: 2 }, 0..n + 1] {
                let error = codec
                    .decompress_range(vec![payload.clone()], n, range)
                    .unwrap_err();
                assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
                assert!(error.to_string().contains("selection"), "{error}");
            }
        }
    }

    /// Pins the per-width layout of a 128-bit packed block, the format contract in the
    /// Bitpacking section of the spec: inline chunk bodies and out-of-line blocks must be the
    /// bytes the table's kernel writes.
    #[rstest]
    #[case::zero(0)]
    #[case::narrow_u32(24)]
    #[case::narrow_u64(40)]
    #[case::split_u64_lowest(65)]
    #[case::split_u64(100)]
    #[case::split_u64_highest(127)]
    #[case::full_width(128)]
    fn test_u128_block_layout_follows_kernel_table(#[case] bit_width: usize) {
        let values: Vec<u128> = (0..ELEMS_PER_CHUNK as u128)
            .map(|i| match bit_width {
                0 => 0,
                128 => u128::MAX - i,
                w => (1 << (w - 1)) | (i * 0x9E37_79B9) & ((1 << (w - 1)) - 1),
            })
            .collect();
        let expected: Vec<u8> = match bit_width {
            0 => Vec::new(),
            1..=32 => {
                let narrow: Vec<u32> = values.iter().map(|&v| v as u32).collect();
                let mut packed = vec![0u32; ELEMS_PER_CHUNK as usize * bit_width / 32];
                // SAFETY: `narrow` is 1024 values and `packed` is `1024 * bit_width / 32`
                // words.
                unsafe { BitPacking::unchecked_pack(bit_width, &narrow, &mut packed) };
                bytemuck::cast_slice(&packed).to_vec()
            }
            33..=64 => {
                let narrow: Vec<u64> = values.iter().map(|&v| v as u64).collect();
                let mut packed = vec![0u64; ELEMS_PER_CHUNK as usize * bit_width / 64];
                // SAFETY: `narrow` is 1024 values and `packed` is `1024 * bit_width / 64`
                // words.
                unsafe { BitPacking::unchecked_pack(bit_width, &narrow, &mut packed) };
                bytemuck::cast_slice(&packed).to_vec()
            }
            65..=127 => {
                // The low 64 bits of every value, then the high bits packed at `w - 64`.
                let high: Vec<u64> = values.iter().map(|&v| (v >> 64) as u64).collect();
                let mut packed = vec![0u64; ELEMS_PER_CHUNK as usize * (bit_width - 64) / 64];
                // SAFETY: `high` is 1024 values and `packed` is
                // `1024 * (bit_width - 64) / 64` words.
                unsafe { BitPacking::unchecked_pack(bit_width - 64, &high, &mut packed) };
                values
                    .iter()
                    .flat_map(|&v| (v as u64).to_le_bytes())
                    .chain(bytemuck::cast_slice::<u64, u8>(&packed).iter().copied())
                    .collect()
            }
            _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };

        let block = || {
            let mut block = DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::reinterpret_vec(values.clone()),
                bits_per_value: 128,
                num_values: ELEMS_PER_CHUNK,
                block_info: BlockInfo::new(),
            });
            block.compute_stat();
            block
        };
        let (inline, _) = MiniBlockCompressor::compress(
            &InlineBitpacking::new(128),
            test_compression_context(),
            block(),
        )
        .unwrap();
        let inline = inline.data[0].as_ref();
        assert_eq!(&inline[..16], &(bit_width as u128).to_le_bytes());
        assert_eq!(&inline[16..], expected.as_slice());

        if bit_width < 128 {
            let (out_of_line, _) = OutOfLineBitpacking::new(bit_width as u64, 128)
                .compress(block())
                .unwrap();
            assert_eq!(out_of_line.unwrap().as_ref(), expected.as_slice());
        }
    }

    /// Build a `LanceBuffer` for `InlineBitpacking::unchunk::<u128>` whose 16-byte
    /// header advertises `header_bit_width` and whose body has `body_words` u128
    /// elements. The body is zero-filled — sufficient to exercise validation
    /// without needing a valid bit-packed stream.
    fn make_u128_inline_buffer(header_bit_width: u128, body_words: usize) -> LanceBuffer {
        let mut bytes = Vec::with_capacity(16 + body_words * 16);
        bytes.extend_from_slice(&header_bit_width.to_le_bytes());
        bytes.extend(std::iter::repeat_n(0u8, body_words * 16));
        LanceBuffer::from(bytes)
    }

    #[test]
    fn test_inline_bitpack_u128_corrupt_header_returns_err() {
        // Header advertises bit_width = 200, which exceeds the 128-bit ceiling.
        // This must surface as `CorruptFile` rather than wrapping silently and
        // feeding an out-of-range width into `unchecked_unpack` (UB).
        let body_words = (200 * ELEMS_PER_CHUNK) as usize / (8 * 16);
        let buf = make_u128_inline_buffer(200, body_words);

        let decoder = InlineBitpacking::new(128);
        let err = MiniBlockDecompressor::decompress(&decoder, vec![buf], ELEMS_PER_CHUNK)
            .expect_err("corrupt u128 header must yield Err");
        assert!(
            matches!(err, Error::CorruptFile { .. }),
            "expected CorruptFile, got: {err:?}"
        );
    }

    #[test]
    fn test_inline_bitpack_u128_body_length_mismatch_returns_err() {
        // Header is valid (24 bits) but the body has only 1 u128 word — far
        // less than (24 * 1024 / 8) = 3072 bytes = 192 u128 words.
        let buf = make_u128_inline_buffer(24, 1);

        let decoder = InlineBitpacking::new(128);
        let err = MiniBlockDecompressor::decompress(&decoder, vec![buf], ELEMS_PER_CHUNK)
            .expect_err("body-length mismatch must yield Err");
        assert!(
            matches!(err, Error::CorruptFile { .. }),
            "expected CorruptFile, got: {err:?}"
        );
    }

    #[test]
    fn test_inline_bitpack_u128_buffer_too_short_returns_err() {
        // Buffer is 15 bytes, one short of the 16-byte u128 header. The entry-point
        // validation in `unchunk_u128_dispatch` must reject this with `CorruptFile`
        // rather than letting `LittleEndian::read_u128` panic on an under-length slice.
        // `num_values` has to be nonzero: an empty page returns an empty block before
        // any header is read.
        let buf = LanceBuffer::from(vec![0u8; std::mem::size_of::<u128>() - 1]);

        let decoder = InlineBitpacking::new(128);
        let err = MiniBlockDecompressor::decompress(&decoder, vec![buf], 1)
            .expect_err("under-length buffer must yield Err");
        assert!(
            matches!(err, Error::CorruptFile { .. }),
            "expected CorruptFile, got: {err:?}"
        );
    }

    #[test]
    fn test_inline_bitpack_u128_num_values_exceeds_chunk_returns_err() {
        // num_values > ELEMS_PER_CHUNK (1024) violates the per-chunk capacity
        // invariant. `unchunk_u128_dispatch` must reject this before
        // dispatching to a kernel — otherwise the post-unpack
        // `decompressed.truncate(num_values)` would silently no-op (per
        // `Vec::truncate` semantics: when `new_len >= self.len()` truncate
        // returns without changing the Vec), and the function would return a
        // `FixedWidthDataBlock { num_values: 1025, data.len()/16 == 1024 }`
        // — a length that the underlying buffer doesn't actually contain.
        let buf = make_u128_inline_buffer(24, (24 * ELEMS_PER_CHUNK) as usize / (8 * 16));

        let decoder = InlineBitpacking::new(128);
        let err = MiniBlockDecompressor::decompress(&decoder, vec![buf], ELEMS_PER_CHUNK + 1)
            .expect_err("num_values > ELEMS_PER_CHUNK must yield Err");
        assert!(
            matches!(err, Error::CorruptFile { .. }),
            "expected CorruptFile, got: {err:?}"
        );
    }

    #[test]
    fn test_inline_bitpack_unsupported_width_returns_err() {
        // 7 is not in {8,16,32,64,128}, so the dispatch arm must return Err (it used to
        // panic via `unimplemented!`). `num_values` has to be nonzero: an empty page
        // returns an empty block before the width is dispatched.
        let decoder = InlineBitpacking::new(7);
        let buf = LanceBuffer::from(vec![0u8; 16]);
        let err = MiniBlockDecompressor::decompress(&decoder, vec![buf], 1)
            .expect_err("unsupported width must yield Err");
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput, got: {err:?}"
        );

        // Same for `BlockDecompressor` dispatch.
        let buf = LanceBuffer::from(vec![0u8; 16]);
        let err = BlockDecompressor::decompress(&decoder, Some(buf), 1)
            .expect_err("unsupported width must yield Err");
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput, got: {err:?}"
        );
    }

    #[test]
    fn test_inline_bitpack_u128_width_24_narrow_u32() {
        // Happy-path round-trip through the framed [16-byte header | body] format
        // for the narrow u32 dispatch path (bit_width <= 32). Width=24 mirrors a
        // Decimal128(7,2)-shaped workload — the motivating use case. The body is
        // produced by `BitPacking::unchecked_pack::<u32>` (FastLanes layout),
        // matching what the new u128 encoder writes for narrow chunks.
        let bit_width: usize = 24;
        let values: Vec<u128> = (0..ELEMS_PER_CHUNK as u128).map(|i| i & 0xFFFFFF).collect();
        let narrow: Vec<u32> = values.iter().map(|&v| v as u32).collect();
        let words_per_chunk = ELEMS_PER_CHUNK as usize * bit_width / 32;
        let mut packed: Vec<u32> = vec![0u32; words_per_chunk];
        // SAFETY: `narrow` is 1024 values and `packed` is `1024 * bit_width / 32` words.
        unsafe {
            BitPacking::unchecked_pack(bit_width, &narrow, &mut packed);
        }

        let mut bytes = Vec::with_capacity(16 + words_per_chunk * 4);
        bytes.extend_from_slice(&(bit_width as u128).to_le_bytes());
        for word in &packed {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        let buf = LanceBuffer::from(bytes);

        let decoder = InlineBitpacking::new(128);
        let block = MiniBlockDecompressor::decompress(&decoder, vec![buf], ELEMS_PER_CHUNK)
            .expect("framed u128 chunk must decode");
        let DataBlock::FixedWidth(fw) = block else {
            panic!("expected FixedWidth DataBlock");
        };
        assert_eq!(fw.bits_per_value, 128);
        assert_eq!(fw.num_values, ELEMS_PER_CHUNK);
        let decoded = fw.data.borrow_to_typed_slice::<u128>().to_vec();
        assert_eq!(decoded, values);
    }

    /// Helper: end-to-end compress→decompress round-trip through the public
    /// MiniBlockCompressor / MiniBlockDecompressor surface. Returns the decoded
    /// values in original order. Used by the per-regime u128 tests below.
    fn u128_compress_decompress_roundtrip(values: Vec<u128>) -> Vec<u128> {
        let total = values.len() as u64;
        let input = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(values),
            bits_per_value: 128,
            num_values: total,
            block_info: BlockInfo::new(),
        };

        let codec = InlineBitpacking::new(128);
        let mut block = DataBlock::FixedWidth(input);
        block.compute_stat();
        let (compressed, _enc) =
            MiniBlockCompressor::compress(&codec, test_compression_context(), block)
                .expect("u128 compress must succeed");
        assert_eq!(compressed.num_values, total);
        assert_eq!(compressed.data.len(), 1);

        let buf = compressed.data.into_iter().next().unwrap();
        let mut offset = 0usize;
        let mut decoded: Vec<u128> = Vec::with_capacity(total as usize);
        let mut consumed = 0u64;
        for chunk in &compressed.chunks {
            let chunk_len = chunk.buffer_sizes[0] as usize;
            let chunk_buf = buf.slice_with_length(offset, chunk_len);
            offset += chunk_len;
            let nv = chunk.num_values(consumed, total);
            consumed += nv;
            let block = MiniBlockDecompressor::decompress(&codec, vec![chunk_buf], nv)
                .expect("u128 chunk decompress must succeed");
            let DataBlock::FixedWidth(fw) = block else {
                panic!("expected FixedWidth DataBlock");
            };
            assert_eq!(fw.bits_per_value, 128);
            assert_eq!(fw.num_values, nv);
            decoded.extend_from_slice(fw.data.borrow_to_typed_slice::<u128>().as_ref());
        }
        assert_eq!(decoded.len(), total as usize);
        decoded
    }

    #[test]
    fn test_inline_bitpack_u128_width_40_narrow_u64() {
        // bit_width in (32, 64] routes through the u64 narrow dispatch.
        // Use values with bit 33 set (forces width >= 34) but stay <= 40 bits.
        let mask: u128 = (1u128 << 40) - 1;
        let values: Vec<u128> = (0..ELEMS_PER_CHUNK as u128 * 2 + 7)
            .map(|i| ((i.wrapping_mul(0x9E37_79B9_7F4A_7C15)) | (1u128 << 33)) & mask)
            .collect();
        let decoded = u128_compress_decompress_roundtrip(values.clone());
        assert_eq!(decoded, values);
    }

    #[test]
    fn test_inline_bitpack_u128_width_80_split_u64() {
        // bit_width in (64, 127] splits each value into a raw low u64 and packed high bits.
        // Values with bit 79 set force width >= 80; stay below 2^80 so high bits
        // remain zero and width does not escalate to 128.
        let mask: u128 = (1u128 << 80) - 1;
        let values: Vec<u128> = (0..ELEMS_PER_CHUNK as u128 + 5)
            .map(|i| ((i.wrapping_mul(0xDEAD_BEEF_CAFE_F00D)) | (1u128 << 79)) & mask)
            .collect();
        let decoded = u128_compress_decompress_roundtrip(values.clone());
        assert_eq!(decoded, values);
    }

    #[test]
    fn test_inline_bitpack_u128_width_128_all_negatives_memcpy() {
        // i128 negatives have the sign bit set ⇒ as u128, bit 127 is set ⇒
        // chunk bit_width = 128 ⇒ no compression possible; encoder writes the
        // raw u128 stream. Decoder must reproduce bit-for-bit.
        let raw_negatives: Vec<i128> = (0..ELEMS_PER_CHUNK as i128 + 3)
            .map(|i| -(i + 1) * 0x0123_4567_89AB_CDEF)
            .collect();
        let values: Vec<u128> = raw_negatives.iter().map(|&v| v as u128).collect();
        let decoded = u128_compress_decompress_roundtrip(values.clone());
        assert_eq!(decoded, values);
    }

    #[test]
    fn test_inline_bitpack_u128_mixed_sign_small_magnitude_routes_to_memcpy() {
        // Sign-safety regression test: a chunk with mixed positive/negative i128
        // values where the magnitudes are small (would fit in 24 bits in absolute
        // value) MUST still route to bit_width=128 / memcpy because the negatives'
        // two's-complement bit pattern has the high bit set when reinterpreted as
        // u128. If a future change to `Stat::BitWidth` ever computes width from
        // signed magnitude instead of OR-folding the raw bits, this test fires:
        // the narrow dispatch debug_assert (`v >> bit_width == 0`) trips on the
        // first negative, or the round-trip diverges.
        let mut raw: Vec<i128> = Vec::with_capacity(ELEMS_PER_CHUNK as usize + 17);
        for i in 0..ELEMS_PER_CHUNK as i128 + 17 {
            // Alternate small positives and small negatives, magnitudes <= 2^20.
            let mag = (i.wrapping_mul(7) & 0xF_FFFF) + 1;
            raw.push(if i % 2 == 0 { mag } else { -mag });
        }
        let values: Vec<u128> = raw.iter().map(|&v| v as u128).collect();
        let decoded = u128_compress_decompress_roundtrip(values.clone());
        assert_eq!(decoded, values);
    }

    #[test]
    fn test_inline_bitpack_u128_mixed_widths_per_chunk_dispatch() {
        // Three full chunks crafted so each lands in a different dispatch
        // regime: chunk 0 → u32 narrow (width=24), chunk 1 → u64 narrow
        // (width=40), chunk 2 → split u64 (width=80). This exercises the
        // per-chunk Stat::BitWidth driving distinct kernels in the same array.
        let mask24: u128 = (1u128 << 24) - 1;
        let mask40: u128 = (1u128 << 40) - 1;
        let mask80: u128 = (1u128 << 80) - 1;

        let mut values: Vec<u128> = Vec::with_capacity(ELEMS_PER_CHUNK as usize * 3);
        // Chunk 0: width 24
        for i in 0..ELEMS_PER_CHUNK as u128 {
            values.push((i.wrapping_mul(31) | (1u128 << 23)) & mask24);
        }
        // Chunk 1: width 40
        for i in 0..ELEMS_PER_CHUNK as u128 {
            values.push((i.wrapping_mul(0x1_0000_0001) | (1u128 << 39)) & mask40);
        }
        // Chunk 2: width 80
        for i in 0..ELEMS_PER_CHUNK as u128 {
            values.push((i.wrapping_mul(0x0BAD_F00D_DEAD_BEEF) | (1u128 << 79)) & mask80);
        }

        let decoded = u128_compress_decompress_roundtrip(values.clone());
        assert_eq!(decoded, values);
    }

    #[rstest]
    fn test_inline_bitpack_u128_adjacent_kernels(
        #[values(0, 24, 40, 100, 128)] first_width: u32,
        #[values(0, 24, 40, 100, 128)] second_width: u32,
    ) {
        let chunk = |width: u32| -> Vec<u128> {
            (0..ELEMS_PER_CHUNK as u128)
                .map(|i| match width {
                    0 => 0,
                    128 => u128::MAX - i,
                    w => (1 << (w - 1)) | i,
                })
                .collect()
        };
        let mut values = chunk(first_width);
        values.extend(chunk(second_width));
        assert_eq!(u128_compress_decompress_roundtrip(values.clone()), values);
    }

    #[test]
    fn test_u128_kernel_for_exhaustive_table_and_roundtrip() {
        // Pin the dispatch table for every legal `bit_width` (0..=128). The
        // table here is a hand-written ground truth; if `u128_kernel_for`
        // changes, this assertion forces the change to be deliberate. We
        // additionally exercise an end-to-end round-trip at every width to
        // catch any width where encode and decode disagree on the kernel.
        for bit_width in 0usize..=128 {
            let expected = match bit_width {
                0 => U128Kernel::Zero,
                1..=32 => U128Kernel::NarrowU32,
                33..=64 => U128Kernel::NarrowU64,
                65..=127 => U128Kernel::SplitU64,
                128 => U128Kernel::Memcpy,
                _ => unreachable!("bit_width loop bound is 128"),
            };
            assert_eq!(
                u128_kernel_for(bit_width),
                expected,
                "u128_kernel_for({bit_width}) drifted from expected table"
            );

            // End-to-end round-trip: one full chunk (1024 values) plus a few
            // tail values, every value masked to `2^bit_width - 1` so the
            // encoder's `Stat::BitWidth` lands exactly at `bit_width` and the
            // expected kernel fires. The mask is identity at width 128.
            let mask: u128 = match bit_width {
                0 => 0,
                128 => u128::MAX,
                w => (1u128 << w) - 1,
            };
            // Pattern that, when masked, still has bit `bit_width - 1` set
            // for any `bit_width >= 1` (so `Stat::BitWidth` does not fall
            // below the target width). Exception: `bit_width == 0` is all
            // zeros by mask construction.
            let high_bit: u128 = if bit_width == 0 {
                0
            } else if bit_width == 128 {
                1u128 << 127
            } else {
                1u128 << (bit_width - 1)
            };
            let total = ELEMS_PER_CHUNK as usize + 7;
            let values: Vec<u128> = (0..total as u128)
                .map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | high_bit) & mask)
                .collect();
            let decoded = u128_compress_decompress_roundtrip(values.clone());
            assert_eq!(
                decoded, values,
                "round-trip mismatch at bit_width={bit_width}"
            );
        }
    }

    #[test]
    fn test_inline_bitpack_u128_compress_decompress_roundtrip() {
        // End-to-end coverage of the u128 inline path through the public
        // `MiniBlockCompressor` / `MiniBlockDecompressor` surface — i.e. the
        // path that real decimal128 columns travel. Spans 2 full chunks plus
        // a short trailing chunk to also exercise the last-chunk handling.
        let total: u64 = ELEMS_PER_CHUNK * 2 + 137;
        let values: Vec<u128> = (0..total as u128).map(|i| i & 0xFFFFFF).collect();
        let input = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(values.clone()),
            bits_per_value: 128,
            num_values: total,
            block_info: BlockInfo::new(),
        };

        let codec = InlineBitpacking::new(128);
        let mut block = DataBlock::FixedWidth(input);
        block.compute_stat();
        let (compressed, _enc) =
            MiniBlockCompressor::compress(&codec, test_compression_context(), block)
                .expect("u128 compress must succeed");
        assert_eq!(compressed.num_values, total);
        assert_eq!(compressed.chunks.len(), 3);
        assert_eq!(compressed.data.len(), 1);

        let buf = compressed.data.into_iter().next().unwrap();
        let mut offset = 0usize;
        let mut decoded: Vec<u128> = Vec::with_capacity(total as usize);
        let mut consumed = 0u64;
        for chunk in &compressed.chunks {
            let chunk_len = chunk.buffer_sizes[0] as usize;
            let chunk_buf = buf.slice_with_length(offset, chunk_len);
            offset += chunk_len;
            let nv = chunk.num_values(consumed, total);
            consumed += nv;
            let block = MiniBlockDecompressor::decompress(&codec, vec![chunk_buf], nv)
                .expect("u128 chunk decompress must succeed");
            let DataBlock::FixedWidth(fw) = block else {
                panic!("expected FixedWidth DataBlock");
            };
            assert_eq!(fw.bits_per_value, 128);
            assert_eq!(fw.num_values, nv);
            decoded.extend_from_slice(fw.data.borrow_to_typed_slice::<u128>().as_ref());
        }
        assert_eq!(decoded.len(), total as usize);
        assert_eq!(decoded, values);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        /// Fuzz the u128 inline bitpacking round-trip across the full dispatch
        /// matrix. For each case, we pick:
        ///   * `bit_width` in `0..=128` — covers all five kernels (zero-fill,
        ///     u32 narrow, u64 narrow, split u64, memcpy at width=128).
        ///   * `len` in `1..=3 * ELEMS_PER_CHUNK` — exercises 0..2 full chunks
        ///     and any partial trailing chunk size, including exactly
        ///     `2 * ELEMS_PER_CHUNK` and `3 * ELEMS_PER_CHUNK` (multiple-of-1024
        ///     boundaries). Using a range strategy (rather than a fixed length
        ///     plus a separate `tail`) lets proptest's shrinker minimize both
        ///     the value count and the per-element bytes on failure.
        ///   * Per-value bytes via `prop::collection::vec(any::<u128>(), …)` so
        ///     proptest's shrinker can produce minimal counterexamples on
        ///     failure (a hand-rolled PRNG would only shrink the seed and
        ///     produce noise). Each value is masked to `2^bit_width - 1` after
        ///     generation so every value satisfies the narrow-branch invariant
        ///     by construction; at `bit_width == 128` the mask is `u128::MAX`
        ///     (a no-op) so the unmasked sign-bit / full-magnitude case is
        ///     exercised on the memcpy path.
        ///
        /// We assert the public compress→decompress surface is bit-exact for
        /// every (width, count, payload) triple. This is the safety net behind
        /// the per-regime hand-written tests above: if a future refactor of
        /// the dispatch logic, the FastLanes packers, or the split-u64
        /// kernel breaks any width, proptest will surface a minimal failing
        /// example.
        #[test]
        fn proptest_inline_bitpack_u128_roundtrip(
            bit_width in 0usize..=128,
            raw in prop::collection::vec(any::<u128>(), 1..=3 * ELEMS_PER_CHUNK as usize),
        ) {
            // bit_width = 0 → mask = 0 (every value clamped to zero, exercises
            // the Zero kernel). bit_width = 128 → mask = u128::MAX (identity,
            // raw values flow through to the memcpy path including any sign
            // bit / full-magnitude pattern). 1..=127 use the standard
            // `(1 << bit_width) - 1` mask.
            let mask: u128 = match bit_width {
                0 => 0,
                128 => u128::MAX,
                w => (1u128 << w) - 1,
            };
            let values: Vec<u128> = raw.into_iter().map(|v| v & mask).collect();
            let decoded = u128_compress_decompress_roundtrip(values.clone());
            prop_assert_eq!(decoded, values);
        }

        /// Fuzz the per-chunk dispatch with **independent** widths per chunk.
        /// The single-width proptest above proves each kernel correct in
        /// isolation across counts and payloads, but it cannot catch a bug
        /// where chunk N's encode/decode is influenced by chunk N-1's kernel
        /// (e.g. shared mutable state in the encoder, off-by-one in the
        /// per-chunk slice math, or a stale `bit_width` reused across chunks).
        ///
        /// Strategy: pick 1..=3 chunk widths, each kernel equally likely, fill
        /// `ELEMS_PER_CHUNK` values per chunk masked to that chunk's width, and
        /// assert the round-trip is bit-exact.
        #[test]
        fn proptest_inline_bitpack_u128_mixed_widths(
            bit_widths in prop::collection::vec(
                prop_oneof![
                    Just(0usize),
                    1usize..=32,
                    33usize..=64,
                    65usize..=127,
                    Just(128usize),
                ],
                1..=3,
            ),
            seed in any::<u64>(),
        ) {
            // Deterministic per-chunk payload from the shrinkable seed so
            // failures shrink to a minimal `(widths, seed)` pair. Each chunk
            // is filled with `ELEMS_PER_CHUNK` values whose bytes come from a
            // simple xorshift derived from `seed + chunk_index * salt`, then
            // masked to that chunk's width.
            let mut values: Vec<u128> = Vec::with_capacity(
                bit_widths.len() * ELEMS_PER_CHUNK as usize,
            );
            for (chunk_idx, &bit_width) in bit_widths.iter().enumerate() {
                let mask: u128 = match bit_width {
                    0 => 0,
                    128 => u128::MAX,
                    w => (1u128 << w) - 1,
                };
                // `| 1` defends against the xorshift fixed-point at 0: when
                // proptest's shrinker drives `seed` to 0 and chunk 0 is
                // selected, `seed + chunk_idx * salt = 0` would loop on
                // state==0 forever and produce all-zero values, masking
                // a genuine non-zero failure mode. Forcing the low bit
                // makes every chunk's stream non-degenerate.
                let mut state = seed
                    .wrapping_add((chunk_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    | 1;
                for _ in 0..ELEMS_PER_CHUNK as usize {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let hi = state;
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let lo = state;
                    let v = ((hi as u128) << 64) | (lo as u128);
                    values.push(v & mask);
                }
            }
            let decoded = u128_compress_decompress_roundtrip(values.clone());
            prop_assert_eq!(decoded, values);
        }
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

    /// A zero-width 128-bit payload with a padded tail is empty, so a declared count whose
    /// output does not fit or cannot be allocated must be an error rather than a panic or an
    /// abort.
    #[test]
    fn test_u128_out_of_line_zero_width_rejects_unallocatable_count() {
        let decompressor = OutOfLineBitpacking::new(0, 128);
        // The first two pad a short tail to a block, which overflows the output length.
        for num_values in [
            u64::MAX,
            u64::MAX - 1022,
            u64::MAX - 2048,
            isize::MAX as u64 / 16 + 1,
            (1_u64 << 60) / 16,
        ] {
            let error = decompressor
                .decompress(Some(LanceBuffer::empty()), num_values)
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        }
    }

    #[rstest]
    #[case::u16(17, 16)]
    #[case::u128(129, 128)]
    fn test_out_of_line_bitpack_rejects_width_above_value_width(
        #[case] compressed_bit_width: u64,
        #[case] uncompressed_bit_width: u64,
    ) {
        let num_values = ELEMS_PER_CHUNK;
        let error = OutOfLineBitpacking::new(compressed_bit_width, uncompressed_bit_width)
            .compress(DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::from(vec![
                    0_u8;
                    (num_values * uncompressed_bit_width / 8) as usize
                ]),
                bits_per_value: uncompressed_bit_width,
                num_values,
                block_info: BlockInfo::new(),
            }))
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("exceeds"), "{error}");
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

    #[test]
    fn test_out_of_line_bitpack_decompress_single_fixed() {
        // Test full chunk + tail (both packed tail and raw tail) across 8/16/32/64-bit
        // and bit_width == 0.
        for &(uncompressed_bits, bit_width, num_values) in &[
            (8u64, 0u64, 1500usize),
            (8, 3, 1500),
            (16, 7, 1050),
            (32, 11, 2100),
            (32, 20, 1030),
            (64, 19, 1300),
        ] {
            let width = (uncompressed_bits / 8) as usize;
            let mask: u64 = if bit_width == 0 {
                0
            } else {
                (1u64 << bit_width) - 1
            };
            let mut raw_bytes = Vec::with_capacity(num_values * width);
            for i in 0..num_values {
                let v = ((i as u64).wrapping_mul(37).wrapping_add(13)) & mask;
                raw_bytes.extend_from_slice(&v.to_le_bytes()[..width]);
            }
            let input = DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::from(raw_bytes.clone()),
                bits_per_value: uncompressed_bits,
                num_values: num_values as u64,
                block_info: BlockInfo::new(),
            });
            let codec = OutOfLineBitpacking::new(bit_width, uncompressed_bits);
            let (compressed, _) = codec.compress(input).unwrap();
            let compressed_bytes = compressed.as_deref().map_or(&[][..], |b| b);

            for idx in [0, 1, 511, 1023, 1024, num_values - 1] {
                let mut out = [0u8; 8];
                codec
                    .decompress_single_fixed(
                        compressed_bytes,
                        num_values as u64,
                        idx,
                        &mut out[..width],
                    )
                    .expect("supported bit width")
                    .unwrap();
                assert_eq!(
                    &out[..width],
                    &raw_bytes[idx * width..(idx + 1) * width],
                    "mismatch for ({uncompressed_bits}, {bit_width}, {num_values}) at idx={idx}"
                );
            }
        }
    }

    #[test]
    fn test_out_of_line_bitpacking_zero_bit_width_raw_tail_matches_full_decompress() {
        // Construct a bit_width = 0 payload with 1 full chunk (0 packed bytes)
        // plus a 5-element raw tail containing non-zero values.
        let num_values = ELEMS_PER_CHUNK + 5;

        // u16 (also exercises definition-level decompress_single_u16)
        let tail_u16: [u16; 5] = [1, 0, 2, 7, 13];
        let payload_u16: Vec<u8> = tail_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let codec_u16 = OutOfLineBitpacking::new(0, 16);
        let full_u16 = codec_u16
            .decompress(Some(LanceBuffer::from(payload_u16.clone())), num_values)
            .unwrap()
            .as_fixed_width()
            .unwrap();
        let full_u16_slice = bytemuck::cast_slice::<u8, u16>(full_u16.data.as_ref());
        for idx in [0usize, 511, 1023, 1024, 1025, 1026, 1027, 1028] {
            let single_u16 = codec_u16
                .decompress_single_u16(&payload_u16, num_values, idx)
                .unwrap()
                .unwrap();
            assert_eq!(single_u16, full_u16_slice[idx], "u16 mismatch at idx={idx}");
            let mut out = [0u8; 2];
            codec_u16
                .decompress_single_fixed(&payload_u16, num_values, idx, &mut out)
                .unwrap()
                .unwrap();
            assert_eq!(
                u16::from_le_bytes(out),
                full_u16_slice[idx],
                "fixed u16 mismatch at idx={idx}"
            );
        }

        // u32
        let tail_u32: [u32; 5] = [10, 20, 30, 40, 50];
        let payload_u32: Vec<u8> = tail_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let codec_u32 = OutOfLineBitpacking::new(0, 32);
        let full_u32 = codec_u32
            .decompress(Some(LanceBuffer::from(payload_u32.clone())), num_values)
            .unwrap()
            .as_fixed_width()
            .unwrap();
        let full_u32_slice = bytemuck::cast_slice::<u8, u32>(full_u32.data.as_ref());
        for idx in [0usize, 1023, 1024, 1026, 1028] {
            let mut out = [0u8; 4];
            codec_u32
                .decompress_single_fixed(&payload_u32, num_values, idx, &mut out)
                .unwrap()
                .unwrap();
            assert_eq!(
                u32::from_le_bytes(out),
                full_u32_slice[idx],
                "fixed u32 mismatch at idx={idx}"
            );
        }
    }

    #[test]
    fn test_u128_chunk_roundtrip_aligned_and_unaligned() {
        let n = ELEMS_PER_CHUNK as usize;
        // Include 0, 1, alternating high/low patterns, and max-width values.
        for bit_width in 0usize..=128 {
            let mask: u128 = match bit_width {
                0 => 0,
                128 => u128::MAX,
                w => (1u128 << w) - 1,
            };
            let alt_even = 0xAAAA_AAAA_AAAA_AAAA_AAAA_AAAA_AAAA_AAAA_u128 & mask;
            let alt_odd = 0x5555_5555_5555_5555_5555_5555_5555_5555_u128 & mask;
            let src: Vec<u128> = (0..n)
                .map(|i| match i {
                    0 => 0,
                    1 => 1 & mask,
                    2 => mask,
                    3 => alt_even,
                    4 => alt_odd,
                    _ => {
                        ((i as u128).wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C834)) & mask
                    }
                })
                .collect();

            let packed_words = n * bit_width / 128;
            let mut packed = vec![0u128; packed_words];
            // SAFETY: `src.len() == 1024`, `packed.len() == 1024 * bit_width / 128`,
            // `bit_width <= 128`, and every value in `src` is masked to `bit_width` bits.
            unsafe { pack_u128_chunk(bit_width, &src, &mut packed) };

            let body_bytes = bytemuck::cast_slice::<u128, u8>(&packed);
            let mut decoded = vec![0u128; n];

            // Aligned path (backing Vec<u128> is 16-byte aligned).
            // SAFETY: `body_bytes.len() == bit_width * 1024 / 8`, `decoded.len() == 1024`.
            unsafe { unpack_u128_chunk(bit_width, body_bytes, &mut decoded) };
            assert_eq!(decoded, src, "aligned mismatch at bit_width={bit_width}");

            // Unaligned paths (shift by 1, 2, 3, 5, 7 bytes).
            let mut scratch = vec![0xFFu8; body_bytes.len() + 8];
            for shift in [1usize, 2, 3, 5, 7] {
                scratch[shift..shift + body_bytes.len()].copy_from_slice(body_bytes);
                decoded.fill(0xDEAD_BEEF);
                // SAFETY: slice length is still `bit_width * 1024 / 8`, `decoded.len() == 1024`.
                unsafe {
                    unpack_u128_chunk(
                        bit_width,
                        &scratch[shift..shift + body_bytes.len()],
                        &mut decoded,
                    )
                };
                assert_eq!(
                    decoded, src,
                    "unaligned shift={shift} mismatch at bit_width={bit_width}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "does not match bit_width=24")]
    fn test_unpack_u128_chunk_panics_on_truncated_body() {
        let bit_width = 24usize;
        let expected = bit_width * ELEMS_PER_CHUNK as usize / 8;
        let body = vec![0u8; expected - 1];
        let mut decoded = vec![0u128; ELEMS_PER_CHUNK as usize];
        // SAFETY: intentionally exercises the hard length assertion at entry.
        unsafe { unpack_u128_chunk(bit_width, &body, &mut decoded) };
    }

    #[test]
    #[should_panic(expected = "does not match bit_width=100")]
    fn test_unpack_u128_chunk_panics_on_oversized_body() {
        let bit_width = 100usize;
        let expected = bit_width * ELEMS_PER_CHUNK as usize / 8;
        let body = vec![0u8; expected + 1];
        let mut decoded = vec![0u128; ELEMS_PER_CHUNK as usize];
        // SAFETY: intentionally exercises the hard length assertion at entry.
        unsafe { unpack_u128_chunk(bit_width, &body, &mut decoded) };
    }
}
