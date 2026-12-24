// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shifted bitpacking for unstable Lance 2.3 fixed-size-list leaves.
//!
//! Every element is an unsigned `W`-bit word (the little-endian bit pattern of
//! an integer or IEEE-754 value) whose lowest `z` bits are zero and whose bits
//! at and above `z + b` are zero. The writer stores the `b`-bit window
//! `x >> z` and the reader restores `x = w << z`, so the bit pattern round
//! trips exactly, including NaN payloads, infinities and signed zeros.
//!
//! A sequence of `n` elements is `n / 1024` FastLanes blocks of `128 * b`
//! bytes, followed by the `n % 1024` remaining windows packed densely,
//! least-significant bit first, in `ceil(r * b / 8)` bytes whose unused high
//! bits are zero. A sequence has no header, so its length depends only on `n`
//! and `b`. See "Shifted Bitpacking" in `docs/src/format/file/encoding.md`.

use arrow_buffer::ArrowNativeType;
use bytemuck::Pod;
use lance_bitpacking::BitPackingUninit;
use lance_core::{Error, Result};
use num_traits::PrimInt;
use std::mem::{MaybeUninit, align_of};

use crate::buffer::LanceBuffer;
use crate::data::{BlockInfo, FixedWidthDataBlock};
use crate::encodings::logical::primitive::miniblock::{MiniBlockChunk, MiniBlockCompressed};
use crate::encodings::physical::bitpacking::ELEMS_PER_CHUNK;
use crate::encodings::physical::try_vec_with_capacity;
use crate::format::{EncodingUtils, metadata};

const BLOCK_ITEMS: usize = ELEMS_PER_CHUNK as usize;

/// An unsigned word that shifted bitpacking can pack.
pub trait ShiftedWord: ArrowNativeType + BitPackingUninit + PrimInt + Pod {
    fn widen(self) -> u128;
    /// Keeps the low bits of `value`. Callers mask it to the packed width first.
    fn truncate(value: u128) -> Self;
}

macro_rules! shifted_word {
    ($($ty:ty),*) => {
        $(impl ShiftedWord for $ty {
            fn widen(self) -> u128 {
                self.into()
            }
            fn truncate(value: u128) -> Self {
                value as Self
            }
        })*
    };
}
shifted_word!(u16, u32, u64);

/// The validated parameters of a `ShiftedBitpacking` descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShiftedBitpacking {
    /// The physical element width `W`: 16, 32, or 64.
    bits_per_value: u64,
    /// The packed window width `b`, with `1 <= b <= W - z`.
    packed_bits: u64,
    /// The number of discarded zero low bits `z`, with `1 <= z < W`.
    shift: u64,
}

impl ShiftedBitpacking {
    /// Validates the widths of a descriptor. The checks run in an order that
    /// cannot overflow, since every field can be an arbitrary `u64` on disk.
    pub fn try_new(bits_per_value: u64, packed_bits: u64, shift: u64) -> Result<Self> {
        if !matches!(bits_per_value, 16 | 32 | 64) {
            return Err(Error::invalid_input(format!(
                "Shifted bitpacking requires a 16, 32, or 64-bit element width, got {bits_per_value}"
            )));
        }
        if shift == 0 || shift >= bits_per_value {
            return Err(Error::invalid_input(format!(
                "Shifted bitpacking of {bits_per_value}-bit values requires 1 to {} trailing zero bits, got {shift}",
                bits_per_value - 1
            )));
        }
        if packed_bits == 0 || packed_bits > bits_per_value - shift {
            return Err(Error::invalid_input(format!(
                "Shifted bitpacking of {bits_per_value}-bit values with {shift} trailing zero bits requires \
                 a packed width from 1 to {}, got {packed_bits}",
                bits_per_value - shift
            )));
        }
        Ok(Self {
            bits_per_value,
            packed_bits,
            shift,
        })
    }

    pub(crate) fn from_description(description: &metadata::ShiftedBitpacking) -> Result<Self> {
        Self::try_new(
            description.uncompressed_bits_per_value,
            description.compressed_bits_per_value,
            description.trailing_zero_bits,
        )
    }

    /// Chooses the narrowest window that holds `valid_bits`, the bitwise OR of
    /// every valid element, and returns `None` when the window is not worth
    /// packing.
    ///
    /// Shifted bitpacking replaces zero-copy Flat values with an unpack and a
    /// shift on every read. It is only proposed when it drops at least one
    /// eighth of each word, which keeps one- and two-bit savings on Flat while
    /// accepting half-precision values widened to `f32` (16 or 19 of 32 bits)
    /// and quantized or scaled values. Pages without trailing zero bits use the
    /// ordinary integer bitpacking, and all-zero pages use the cheaper zero-width
    /// or constant encodings.
    pub(crate) fn select(bits_per_value: u64, valid_bits: u64) -> Option<Self> {
        if !matches!(bits_per_value, 16 | 32 | 64) || valid_bits == 0 {
            return None;
        }
        let shift = u64::from(valid_bits.trailing_zeros());
        let packed_bits = u64::from(u64::BITS - valid_bits.leading_zeros()) - shift;
        if shift == 0 || packed_bits * 8 > bits_per_value * 7 {
            return None;
        }
        Self::try_new(bits_per_value, packed_bits, shift).ok()
    }

    pub(crate) fn encoding(&self) -> metadata::CompressiveEncoding {
        EncodingUtils::shifted_bitpacking(self.bits_per_value, self.packed_bits, self.shift)
    }

    pub(crate) fn bits_per_value(&self) -> u64 {
        self.bits_per_value
    }

    /// Whether shifted bitpacking already drops at least 25% of each word, so
    /// the default BSS + LZ4 split trial can be skipped without sacrificing
    /// compression (for example widened `f16` at 19/32 or `bf16` at 16/32).
    pub(crate) fn replaces_default_split(&self) -> bool {
        self.packed_bits * 4 <= self.bits_per_value * 3
    }

    /// The exact payload length of a sequence of `num_values` elements.
    pub(crate) fn packed_bytes(&self, num_values: u64) -> Result<u64> {
        let overflow = || {
            Error::invalid_input(format!(
                "Shifted bitpacking payload for {num_values} values of {} bits overflows u64",
                self.packed_bits
            ))
        };
        let full_blocks = (num_values / ELEMS_PER_CHUNK)
            .checked_mul(128 * self.packed_bits)
            .ok_or_else(overflow)?;
        // The remainder is below 1024 elements of at most 63 bits each.
        let remainder = (num_values % ELEMS_PER_CHUNK * self.packed_bits).div_ceil(8);
        full_blocks.checked_add(remainder).ok_or_else(overflow)
    }

    /// Appends the packed sequence of `values` to `output`.
    ///
    /// Returns an error if any element has a bit set outside the packed window,
    /// which means the selected parameters do not describe the values.
    pub fn pack<T: ShiftedWord>(&self, values: &[T], output: &mut Vec<u8>) -> Result<()> {
        // `pack` is public, so a mismatched word width must be rejected here
        // rather than left to a debug-only assertion: the descriptor selects a
        // decoder of `bits_per_value` width, so the wrong `T` would otherwise
        // silently reorder values in release builds.
        if size_of::<T>() as u64 * 8 != self.bits_per_value {
            return Err(Error::invalid_input(format!(
                "Shifted bitpacking of {}-bit values expected, got {}-bit words",
                self.bits_per_value,
                size_of::<T>() * 8,
            )));
        }
        let shift = self.shift as usize;
        let packed_bits = self.packed_bits as usize;
        let window = (T::max_value() >> (size_of::<T>() * 8 - packed_bits)) << shift;
        let outside_window = !window;
        let words_per_block = BLOCK_ITEMS * packed_bits / (size_of::<T>() * 8);
        let mut shifted = [T::zero(); BLOCK_ITEMS];
        // Scratch words used only when the output tail is not `T`-aligned. The aligned
        // fast path packs straight into `output`, so this is only touched then.
        let mut packed = [T::zero(); BLOCK_ITEMS];
        let (blocks, remainder) = values.as_chunks::<BLOCK_ITEMS>();
        output.reserve(self.packed_bytes(values.len() as u64)? as usize);
        for block in blocks {
            let mut stray_bits = T::zero();
            for (window, &value) in shifted.iter_mut().zip(block) {
                stray_bits = stray_bits | (value & outside_window);
                *window = value >> shift;
            }
            self.check_window(stray_bits)?;
            let words_bytes = words_per_block * size_of::<T>();
            // SAFETY: `shifted` holds 1024 values and, on the aligned path, the kernel
            // writes `words_per_block` words into the reserved tail of `output` before
            // `set_len` exposes them. `b < W` was validated on construction, so the
            // output length stays a whole number of `T` words and the tail pointer is
            // only used when it is `T`-aligned. The fallback packs into the aligned
            // `packed` scratch and copies it, mirroring the decode-side alignment path.
            unsafe {
                let out_ptr = output.as_mut_ptr().add(output.len());
                if out_ptr.align_offset(align_of::<T>()) == 0 {
                    let words = core::slice::from_raw_parts_mut(
                        out_ptr.cast::<MaybeUninit<T>>(),
                        words_per_block,
                    );
                    lance_bitpacking::BitPackingUninit::unchecked_pack_uninit(
                        packed_bits,
                        &shifted,
                        words,
                    );
                    output.set_len(output.len() + words_bytes);
                } else {
                    lance_bitpacking::BitPacking::unchecked_pack(
                        packed_bits,
                        &shifted,
                        &mut packed[..words_per_block],
                    );
                    output.extend_from_slice(bytemuck::cast_slice(&packed[..words_per_block]));
                }
            }
        }

        let mut stray_bits = T::zero();
        if packed_bits.is_multiple_of(8) {
            // Byte-aligned windows, such as bfloat16 values widened to f32, are
            // the low bytes of each shifted little-endian word.
            let window_bytes = packed_bits / 8;
            for &value in remainder {
                stray_bits = stray_bits | (value & outside_window);
                let window = (value >> shift).to_le();
                output.extend_from_slice(&bytemuck::bytes_of(&window)[..window_bytes]);
            }
            return self.check_window(stray_bits);
        }
        let mut pending = 0_u128;
        let mut pending_bits = 0;
        for &value in remainder {
            stray_bits = stray_bits | (value & outside_window);
            pending |= (value >> shift).widen() << pending_bits;
            pending_bits += packed_bits;
            while pending_bits >= 8 {
                output.push(pending as u8);
                pending >>= 8;
                pending_bits -= 8;
            }
        }
        self.check_window(stray_bits)?;
        if pending_bits > 0 {
            // Unused high bits of the final byte stay zero.
            output.push(pending as u8);
        }
        Ok(())
    }

    fn check_window<T: ShiftedWord>(&self, stray_bits: T) -> Result<()> {
        if stray_bits.is_zero() {
            return Ok(());
        }
        Err(Error::internal(format!(
            "Shifted bitpacking with {} trailing zero bits and {}-bit windows cannot store \
             {}-bit values with bits {:#x} set",
            self.shift,
            self.packed_bits,
            self.bits_per_value,
            stray_bits.widen()
        )))
    }

    /// Appends `num_values` decoded elements of the sequence `packed` to `output`.
    ///
    /// `packed` must have exactly the length given by [`Self::packed_bytes`] and
    /// zero padding bits after the remainder.
    fn unpack_into<T: ShiftedWord>(
        &self,
        packed: &[u8],
        num_values: usize,
        output: &mut Vec<T>,
    ) -> Result<()> {
        debug_assert_eq!(size_of::<T>() as u64 * 8, self.bits_per_value);
        let expected = self.packed_bytes(num_values as u64)?;
        if packed.len() as u64 != expected {
            return Err(Error::corrupt_file_named(
                "shifted_bitpacking",
                format!(
                    "Shifted bitpacking of {num_values} values at {} bits has {} bytes, expected {expected}",
                    self.packed_bits,
                    packed.len()
                ),
            ));
        }
        let shift = self.shift as usize;
        let packed_bits = self.packed_bits as usize;
        let block_bytes = 128 * packed_bits;
        let num_blocks = num_values / BLOCK_ITEMS;
        let (blocks, remainder) = packed.split_at(num_blocks * block_bytes);
        output.reserve(num_values);
        // Lazily allocated scratch for rows whose packed bytes are not `T`-aligned.
        // Aligned rows read directly and never allocate or zero it.
        let mut aligned: Option<Vec<T>> = None;
        for block in blocks.chunks_exact(block_bytes) {
            let words = if let Ok(words) = bytemuck::try_cast_slice::<u8, T>(block) {
                words
            } else {
                // Rows after their validity bytes can start at any byte offset.
                let scratch = aligned.get_or_insert_with(|| vec![T::zero(); BLOCK_ITEMS]);
                let words = &mut scratch[..block.len() / size_of::<T>()];
                bytemuck::cast_slice_mut(words).copy_from_slice(block);
                &*words
            };
            let start = output.len();
            // SAFETY: `words` holds the `1024 * b / W` words of one block, `b < W` was
            // validated on construction, and 1024 slots were reserved above. The kernel
            // initializes all of them before `set_len` exposes them.
            unsafe {
                BitPackingUninit::unchecked_unpack_uninit(
                    packed_bits,
                    words,
                    &mut output.spare_capacity_mut()[..BLOCK_ITEMS],
                );
                output.set_len(start + BLOCK_ITEMS);
            }
            for value in &mut output[start..] {
                *value = *value << shift;
            }
        }

        if packed_bits.is_multiple_of(8) {
            // Byte-aligned windows end on a byte boundary, so there are no padding bits.
            let window_bytes = packed_bits / 8;
            for window in remainder.chunks_exact(window_bytes) {
                let mut word = T::zero();
                bytemuck::bytes_of_mut(&mut word)[..window_bytes].copy_from_slice(window);
                output.push(T::from_le(word) << shift);
            }
            return Ok(());
        }
        let window_mask = (1_u128 << packed_bits) - 1;
        let mut pending = 0_u128;
        let mut pending_bits = 0;
        let mut bytes = remainder.iter();
        for _ in 0..num_values % BLOCK_ITEMS {
            while pending_bits < packed_bits {
                // The exact length check above leaves enough bytes for every window.
                let Some(&byte) = bytes.next() else {
                    return Err(Error::internal("Shifted bitpacking remainder ended early"));
                };
                pending |= u128::from(byte) << pending_bits;
                pending_bits += 8;
            }
            output.push(T::truncate(pending & window_mask) << shift);
            pending >>= packed_bits;
            pending_bits -= packed_bits;
        }
        if pending != 0 {
            return Err(Error::corrupt_file_named(
                "shifted_bitpacking",
                format!(
                    "Shifted bitpacking remainder of {} values has nonzero padding bits {pending:#x}",
                    num_values % BLOCK_ITEMS
                ),
            ));
        }
        Ok(())
    }

    /// Decodes one sequence of `num_values` elements.
    pub fn decompress(&self, packed: &[u8], num_values: u64) -> Result<FixedWidthDataBlock> {
        self.decompress_rows(std::iter::once(packed), num_values)
    }

    /// Decodes rows that each hold an independent sequence of `items_per_row` elements.
    pub(crate) fn decompress_rows<'a>(
        &self,
        rows: impl ExactSizeIterator<Item = &'a [u8]>,
        items_per_row: u64,
    ) -> Result<FixedWidthDataBlock> {
        match self.bits_per_value {
            16 => self.decompress_typed_rows::<u16>(rows, items_per_row),
            32 => self.decompress_typed_rows::<u32>(rows, items_per_row),
            64 => self.decompress_typed_rows::<u64>(rows, items_per_row),
            bits => Err(Error::internal(format!(
                "Shifted bitpacking width {bits} was not validated"
            ))),
        }
    }

    fn decompress_typed_rows<'a, T: ShiftedWord>(
        &self,
        rows: impl ExactSizeIterator<Item = &'a [u8]>,
        items_per_row: u64,
    ) -> Result<FixedWidthDataBlock> {
        let num_values = (rows.len() as u64)
            .checked_mul(items_per_row)
            .ok_or_else(|| Error::invalid_input("Shifted bitpacking value count overflows u64"))?;
        let mut values = try_vec_with_capacity::<T>(num_values, "Shifted bitpacking output")?;
        let items_per_row = usize::try_from(items_per_row)
            .map_err(|_| Error::invalid_input("Shifted bitpacking row length exceeds usize"))?;
        for row in rows {
            self.unpack_into(row, items_per_row, &mut values)?;
        }
        Ok(FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(values),
            bits_per_value: self.bits_per_value,
            num_values,
            block_info: BlockInfo::new(),
        })
    }

    /// Packs chunks of `rows_per_chunk` fixed-size list rows into mini-block
    /// leaf buffers. Each chunk is one sequence of its flattened items.
    pub(crate) fn compress_rows(
        &self,
        data: &FixedWidthDataBlock,
        rows_per_chunk: usize,
        items_per_row: usize,
    ) -> Result<MiniBlockCompressed> {
        match self.bits_per_value {
            16 => self.compress_typed_rows::<u16>(data, rows_per_chunk, items_per_row),
            32 => self.compress_typed_rows::<u32>(data, rows_per_chunk, items_per_row),
            64 => self.compress_typed_rows::<u64>(data, rows_per_chunk, items_per_row),
            bits => Err(Error::internal(format!(
                "Shifted bitpacking width {bits} was not validated"
            ))),
        }
    }

    fn compress_typed_rows<T: ShiftedWord>(
        &self,
        data: &FixedWidthDataBlock,
        rows_per_chunk: usize,
        items_per_row: usize,
    ) -> Result<MiniBlockCompressed> {
        if data.bits_per_value != self.bits_per_value {
            return Err(Error::internal(format!(
                "Shifted bitpacking expects {}-bit values, got {}",
                self.bits_per_value, data.bits_per_value
            )));
        }
        let values = super::checked_fixed_values::<T>(data, "Shifted bitpacking values")?;
        let items_per_chunk = rows_per_chunk * items_per_row;
        let mut packed = Vec::with_capacity(self.packed_bytes(data.num_values)? as usize);
        let mut chunks = Vec::with_capacity(values.len().div_ceil(items_per_chunk));
        for chunk in values.chunks(items_per_chunk) {
            let start = packed.len();
            self.pack(chunk, &mut packed)?;
            let bytes = u32::try_from(packed.len() - start).map_err(|_| {
                Error::invalid_input("FSL shifted bitpacking chunk exceeds u32 bytes")
            })?;
            chunks.push(MiniBlockChunk {
                buffer_sizes: vec![bytes],
                log_num_values: MiniBlockChunk::log_for_fixed_width_chunk(
                    (chunk.len() / items_per_row) as u64,
                ),
            });
        }
        Ok(MiniBlockCompressed {
            data: vec![LanceBuffer::from(packed)],
            chunks,
            num_values: data.num_values / items_per_row as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    /// Packs the remainder one bit at a time, as the specification describes it.
    fn reference_remainder(windows: &[u64], packed_bits: u64) -> Vec<u8> {
        let mut bytes = vec![0_u8; (windows.len() as u64 * packed_bits).div_ceil(8) as usize];
        for (index, window) in windows.iter().enumerate() {
            for bit in 0..packed_bits {
                if window >> bit & 1 == 1 {
                    let position = index as u64 * packed_bits + bit;
                    bytes[(position / 8) as usize] |= 1 << (position % 8);
                }
            }
        }
        bytes
    }

    fn sample_words<T: ShiftedWord>(codec: &ShiftedBitpacking, count: usize) -> Vec<T> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let window = state & (u64::MAX >> (64 - codec.packed_bits));
                T::truncate(u128::from(window) << codec.shift)
            })
            .collect()
    }

    fn round_trip<T: ShiftedWord + std::fmt::Debug>(codec: ShiftedBitpacking, count: usize) {
        let values = sample_words::<T>(&codec, count);
        let mut packed = Vec::new();
        codec.pack(&values, &mut packed).unwrap();
        assert_eq!(
            packed.len() as u64,
            codec.packed_bytes(count as u64).unwrap()
        );
        let decoded = codec.decompress(&packed, count as u64).unwrap();
        assert_eq!(decoded.bits_per_value, codec.bits_per_value);
        assert_eq!(decoded.data.borrow_to_typed_slice::<T>().as_ref(), values);

        let full_bytes = count / BLOCK_ITEMS * 128 * codec.packed_bits as usize;
        let windows: Vec<u64> = values[count / BLOCK_ITEMS * BLOCK_ITEMS..]
            .iter()
            .map(|value| (value.widen() >> codec.shift) as u64)
            .collect();
        assert_eq!(
            &packed[full_bytes..],
            reference_remainder(&windows, codec.packed_bits)
        );
    }

    #[rstest]
    #[case::bf16_in_f32(32, 16, 16)]
    #[case::fp16_in_f32(32, 19, 13)]
    #[case::w16(16, 7, 3)]
    #[case::w16_full_window(16, 15, 1)]
    #[case::w64(64, 37, 11)]
    #[case::w64_widest(64, 63, 1)]
    #[case::w64_narrowest(64, 1, 63)]
    fn sequences_round_trip(
        #[case] bits_per_value: u64,
        #[case] packed_bits: u64,
        #[case] shift: u64,
        #[values(0, 1, 3, 7, 63, 64, 1023, 1024, 1025, 2048, 3077)] count: usize,
    ) {
        let codec = ShiftedBitpacking::try_new(bits_per_value, packed_bits, shift).unwrap();
        match bits_per_value {
            16 => round_trip::<u16>(codec, count),
            32 => round_trip::<u32>(codec, count),
            64 => round_trip::<u64>(codec, count),
            _ => unreachable!(),
        }
    }

    #[test]
    fn preserves_ieee_754_bit_patterns() {
        // Each value has at least 13 trailing zero bits.
        let values = [
            0.0_f32,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0xffa0_0000),
            f32::from_bits(0x0040_0000),
            f32::from_bits(0x8000_2000),
            1.0,
            -65504.0,
        ];
        let words: Vec<u32> = values.iter().map(|value| value.to_bits()).collect();
        let valid_bits = words.iter().fold(0, |bits, word| bits | u64::from(*word));
        let codec = ShiftedBitpacking::select(32, valid_bits).unwrap();
        assert_eq!(codec, ShiftedBitpacking::try_new(32, 19, 13).unwrap());
        let mut packed = Vec::new();
        codec.pack(&words, &mut packed).unwrap();
        let decoded = codec.decompress(&packed, words.len() as u64).unwrap();
        assert_eq!(decoded.data.borrow_to_typed_slice::<u32>().as_ref(), words);
    }

    #[test]
    fn decodes_unaligned_rows() {
        let codec = ShiftedBitpacking::try_new(64, 20, 8).unwrap();
        let values = sample_words::<u64>(&codec, 2 * 1030);
        let mut rows = Vec::new();
        for row in values.chunks(1030) {
            rows.push(0xa5);
            codec.pack(row, &mut rows).unwrap();
        }
        let row_bytes = rows.len() / 2;
        let decoded = codec
            .decompress_rows(rows.chunks(row_bytes).map(|row| &row[1..]), 1030)
            .unwrap();
        assert_eq!(decoded.data.borrow_to_typed_slice::<u64>().as_ref(), values);
    }

    #[rstest]
    #[case::bf16_in_f32(32, 0xffff_0000, Some((16, 16)))]
    #[case::fp16_in_f32(32, 0xbfff_e000, Some((19, 13)))]
    #[case::shifted_integers(64, 0x00ff_ff00, Some((16, 8)))]
    #[case::one_bit_saved(32, 0xffff_fffe, None)]
    #[case::three_bits_saved(32, 0x7fff_fffc, None)]
    #[case::four_bits_saved(32, 0x7fff_fff8, Some((28, 3)))]
    #[case::two_bits_of_16(16, 0x7ffe, Some((14, 1)))]
    #[case::no_trailing_zeros(32, 0x0000_ffff, None)]
    #[case::all_zero(32, 0, None)]
    #[case::top_bit_only(64, 1 << 63, Some((1, 63)))]
    #[case::unsupported_width(8, 0xf0, None)]
    fn selects_the_narrowest_window(
        #[case] bits_per_value: u64,
        #[case] valid_bits: u64,
        #[case] expected: Option<(u64, u64)>,
    ) {
        let expected = expected.map(|(packed_bits, shift)| {
            ShiftedBitpacking::try_new(bits_per_value, packed_bits, shift).unwrap()
        });
        assert_eq!(
            ShiftedBitpacking::select(bits_per_value, valid_bits),
            expected
        );
    }

    #[rstest]
    #[case::width_8(8, 4, 2, "16, 32, or 64-bit element width")]
    #[case::width_128(128, 4, 2, "16, 32, or 64-bit element width")]
    #[case::zero_shift(32, 16, 0, "1 to 31 trailing zero bits, got 0")]
    #[case::full_shift(32, 1, 32, "1 to 31 trailing zero bits, got 32")]
    #[case::zero_width(32, 0, 16, "packed width from 1 to 16, got 0")]
    #[case::window_past_word(32, 17, 16, "packed width from 1 to 16, got 17")]
    #[case::max_width(64, u64::MAX, 1, "packed width from 1 to 63")]
    #[case::max_shift(64, 1, u64::MAX, "1 to 63 trailing zero bits")]
    #[case::max_both(64, u64::MAX, u64::MAX, "1 to 63 trailing zero bits")]
    fn rejects_invalid_descriptors(
        #[case] bits_per_value: u64,
        #[case] packed_bits: u64,
        #[case] shift: u64,
        #[case] message: &str,
    ) {
        let error = ShiftedBitpacking::from_description(&metadata::ShiftedBitpacking {
            uncompressed_bits_per_value: bits_per_value,
            compressed_bits_per_value: packed_bits,
            trailing_zero_bits: shift,
        })
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn rejects_payload_length_mismatch() {
        let codec = ShiftedBitpacking::try_new(32, 19, 13).unwrap();
        // Two full blocks and three remainder windows.
        let expected = 2 * 128 * 19 + (3 * 19_usize).div_ceil(8);
        assert_eq!(codec.packed_bytes(2051).unwrap(), expected as u64);
        for len in [0, expected - 1, expected + 1] {
            let error = codec.decompress(&vec![0; len], 2051).unwrap_err();
            assert!(
                error.to_string().contains(&format!("expected {expected}")),
                "{error}"
            );
        }
        let error = ShiftedBitpacking::try_new(64, 63, 1)
            .unwrap()
            .packed_bytes(u64::MAX)
            .unwrap_err();
        assert!(error.to_string().contains("overflows u64"), "{error}");
    }

    #[rstest]
    #[case::full_padding(16, 3, 1, 0x80)]
    #[case::one_padding_bit(16, 7, 1, 0x80)]
    #[case::w64_remainder(64, 9, 5, 0x20)]
    fn rejects_nonzero_padding_bits(
        #[case] bits_per_value: u64,
        #[case] packed_bits: u64,
        #[case] count: usize,
        #[case] padding_bit: u8,
    ) {
        let codec = ShiftedBitpacking::try_new(bits_per_value, packed_bits, 1).unwrap();
        let mut packed = vec![0; codec.packed_bytes(count as u64).unwrap() as usize];
        *packed.last_mut().unwrap() |= padding_bit;
        let error = codec.decompress(&packed, count as u64).unwrap_err();
        assert!(
            error.to_string().contains("nonzero padding bits"),
            "{error}"
        );
    }

    #[rstest]
    #[case::low_bit(0x0001_0000, 0x8000)]
    #[case::high_bit(0x4000_0000, 0x8000_0000)]
    fn pack_rejects_values_outside_the_window(#[case] valid: u32, #[case] stray: u32) {
        let codec = ShiftedBitpacking::try_new(32, 15, 16).unwrap();
        for count in [3, 1024] {
            let mut values = vec![valid; count];
            values[count - 1] = stray;
            let error = codec.pack(&values, &mut Vec::new()).unwrap_err();
            assert!(matches!(error, Error::Internal { .. }), "{error:?}");
        }
    }

    #[test]
    fn pack_rejects_mismatched_word_width() {
        // A 32-bit descriptor must reject 64-bit words even though the packed
        // window fits: the descriptor picks a u32 decoder, so u64 input would
        // silently move values to other lanes in release builds.
        let codec = ShiftedBitpacking::try_new(32, 1, 1).unwrap();
        let values = vec![0_u64; 1024];
        let error = codec.pack(&values, &mut Vec::new()).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    }
}
