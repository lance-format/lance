// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_buffer::{ArrowNativeType, BooleanBuffer};
use bytemuck::Pod;
use lance_bitpacking::BitPackingUninit;
use lance_core::{Error, Result};
use num_traits::{PrimInt, Unsigned};

use super::FixedSizeListValues;
use crate::buffer::LanceBuffer;
use crate::data::{BlockInfo, FixedWidthDataBlock};
use crate::encodings::logical::primitive::miniblock::{
    MAX_MINIBLOCK_VALUES, MiniBlockChunk, MiniBlockCompressed, MiniBlockCompressionContext,
};
use crate::encodings::physical::bitpacking::{
    ELEMS_PER_CHUNK, InlineBitpacking, OutOfLineBitpacking, bitpack_out_of_line_slice_into,
};
use crate::encodings::physical::shifted_bitpacking::ShiftedBitpacking;
use crate::format::{EncodingUtils, metadata::CompressiveEncoding};
use crate::statistics::{GetStat, Stat};

pub struct InlineListPlan {
    pub(crate) chunks: Vec<MiniBlockChunk>,
    pub(crate) encoding: CompressiveEncoding,
    widths: Vec<u8>,
    leaf_bytes: u64,
    rows_per_chunk: u64,
}

pub struct ZippedListPlan {
    pub(crate) row_bytes: u64,
    pub(crate) encoding: CompressiveEncoding,
    pub(super) leaf: ZippedListLeaf,
}

/// The codec that packs the leaf items of each fixed zipped row.
pub(super) enum ZippedListLeaf {
    OutOfLine { width: u64 },
    Shifted(ShiftedBitpacking),
}

impl FixedSizeListValues<'_> {
    pub(super) fn bitpacking_masks(
        &self,
        row_validity: Option<&BooleanBuffer>,
    ) -> Result<Vec<(usize, BooleanBuffer)>> {
        let dimension = self.shape.dimension();
        let mut masks =
            Vec::with_capacity(self.validity.len() + usize::from(row_validity.is_some()));
        if let Some(validity) = row_validity {
            if validity.len() as u64 != self.num_rows {
                return Err(Error::internal(format!(
                    "FSL row mask length {} does not match {} rows",
                    validity.len(),
                    self.num_rows,
                )));
            }
            if validity.count_set_bits() != validity.len() {
                masks.push((dimension as usize, validity.clone()));
            }
        }
        for (layer, bitmap) in self.shape.validity_layers().zip(&self.validity) {
            let children = self.num_rows * layer.cumulative_dimension;
            let validity =
                BooleanBuffer::new((*bitmap).clone().into_buffer(), 0, children as usize);
            masks.push(((dimension / layer.cumulative_dimension) as usize, validity));
        }
        Ok(masks)
    }

    /// Clears masked leaf items to zero so that packed payloads depend only on
    /// valid items. Later calls on the same values have no effect.
    pub(crate) fn clear_masked_values(
        &mut self,
        row_validity: Option<&BooleanBuffer>,
    ) -> Result<()> {
        if self.is_normalized {
            return Ok(());
        }
        self.is_normalized = true;
        let masks = self.bitpacking_masks(row_validity)?;
        if !masks.is_empty() {
            // Only the input to the bitpacker is normalized. The original validity
            // buffers still describe the Arrow values, including nested child masks.
            let leaf = &mut self.leaf;
            let bytes_per_item = (leaf.bits_per_value / 8) as usize;
            // The leaf is always shared with the source block: `try_new` clones it
            // and the encoding candidates retain the source `DataBlock` to estimate
            // the unmasked flat payload. `into_mutable` would therefore never reuse
            // the allocation, so normalize a copy and leave the source leaf intact.
            let mut values = leaf.data.to_vec();
            for (items_per_bit, validity) in &masks {
                clear_masked_items(&mut values, validity, items_per_bit * bytes_per_item);
            }
            leaf.data = LanceBuffer::from(values);
            // The cloned leaf shares the source block's statistics. Recompute
            // segment widths on demand if the Inline candidate needs them.
            leaf.block_info = BlockInfo::new();
            leaf.compute_stat_with_deferred_bit_width();
        }
        Ok(())
    }

    fn segment_widths(&self, items_per_chunk: usize) -> Vec<u8> {
        if (items_per_chunk.is_multiple_of(ELEMS_PER_CHUNK as usize)
            || items_per_chunk as u64 == self.leaf.num_values)
            && let Some(widths) = self.leaf.get_stat(Stat::BitWidth)
        {
            return widths
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .map(|&width| width as u8)
                .collect();
        }
        fn compute_widths<T: ArrowNativeType + PrimInt>(
            data: &LanceBuffer,
            items_per_chunk: usize,
        ) -> Vec<u8> {
            data.borrow_to_typed_slice::<T>()
                .chunks(items_per_chunk)
                .flat_map(|chunk| chunk.chunks(ELEMS_PER_CHUNK as usize))
                .map(|segment| {
                    let bits = segment.iter().fold(T::zero(), |bits, &value| bits | value);
                    (size_of::<T>() as u32 * 8 - bits.leading_zeros()) as u8
                })
                .collect()
        }
        match self.leaf.bits_per_value {
            8 => compute_widths::<u8>(&self.leaf.data, items_per_chunk),
            16 => compute_widths::<u16>(&self.leaf.data, items_per_chunk),
            32 => compute_widths::<u32>(&self.leaf.data, items_per_chunk),
            64 => compute_widths::<u64>(&self.leaf.data, items_per_chunk),
            _ => unreachable!("Integer FSL word width was checked on construction"),
        }
    }

    pub(crate) fn inline_plan(
        &self,
        context: MiniBlockCompressionContext,
    ) -> Option<InlineListPlan> {
        debug_assert!(context.supports_large_chunk());
        let dimension = self.shape.dimension();
        let word_bytes = self.leaf.bits_per_value / 8;
        let uncompressed_bytes = |rows: u64| {
            self.validity_bytes(rows).fold(
                rows.saturating_mul(dimension).saturating_mul(word_bytes),
                u64::saturating_add,
            )
        };
        let rows_per_chunk = match context.fixed_width_values_per_chunk(
            self.num_rows,
            1,
            self.validity.len() as u64 + 1,
            uncompressed_bytes,
        ) {
            Ok(Some(rows)) => rows,
            Ok(None) => {
                // Aim for at least one full FastLanes segment, with at least two
                // complete list rows in each non-final chunk. Shape determines the
                // amortization of segment padding without splitting any list row.
                let preferred_rows = ELEMS_PER_CHUNK
                    .div_ceil(dimension)
                    .next_power_of_two()
                    .max(2);
                preferred_rows.min(1 << MAX_MINIBLOCK_VALUES.ilog2())
            }
            // The explicit uncompressed target cannot hold the needed rows.
            Err(_) => return None,
        };
        if rows_per_chunk < 2 && self.num_rows > rows_per_chunk {
            return None;
        }
        let rows_per_chunk = rows_per_chunk.min(self.num_rows);
        let widths = self.segment_widths((rows_per_chunk * dimension) as usize);
        let leaf_bytes = widths
            .iter()
            .map(|&width| word_bytes + InlineBitpacking::min_size_bytes(u64::from(width)))
            .sum();
        if leaf_bytes >= self.leaf.data.len() as u64 {
            return None;
        }
        let segments_per_chunk = (rows_per_chunk * dimension).div_ceil(ELEMS_PER_CHUNK) as usize;
        let chunks = widths
            .chunks(segments_per_chunk)
            .enumerate()
            .map(|(index, widths)| {
                let rows = rows_per_chunk.min(self.num_rows - index as u64 * rows_per_chunk);
                let bytes: u64 = widths
                    .iter()
                    .map(|&width| word_bytes + InlineBitpacking::min_size_bytes(u64::from(width)))
                    .sum();
                let buffer_sizes = self
                    .validity_bytes(rows)
                    .chain(std::iter::once(bytes))
                    .map(u32::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .ok()?;
                Some(MiniBlockChunk {
                    buffer_sizes,
                    log_num_values: MiniBlockChunk::log_for_fixed_width_chunk(rows),
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(InlineListPlan {
            chunks,
            encoding: self.encoding(EncodingUtils::inline_bitpacking(self.leaf.bits_per_value)),
            widths,
            leaf_bytes,
            rows_per_chunk,
        })
    }

    pub(crate) fn compress_inline(
        &self,
        plan: InlineListPlan,
    ) -> (MiniBlockCompressed, CompressiveEncoding) {
        let mut data = self.compress_validity(&plan.chunks);
        let items_per_chunk = (plan.rows_per_chunk * self.shape.dimension()) as usize;
        let payload = match self.leaf.bits_per_value {
            8 => self.pack_inline::<u8>(&plan, items_per_chunk),
            16 => self.pack_inline::<u16>(&plan, items_per_chunk),
            32 => self.pack_inline::<u32>(&plan, items_per_chunk),
            64 => self.pack_inline::<u64>(&plan, items_per_chunk),
            _ => unreachable!("Integer FSL word width was checked on construction"),
        };
        data.push(payload);
        let compressed = MiniBlockCompressed {
            data,
            chunks: plan.chunks,
            num_values: self.num_rows,
        };
        (compressed, plan.encoding)
    }

    fn pack_inline<T: ArrowNativeType + BitPackingUninit + PrimInt + From<u8>>(
        &self,
        plan: &InlineListPlan,
        items_per_chunk: usize,
    ) -> LanceBuffer {
        const SEGMENT_ITEMS: usize = ELEMS_PER_CHUNK as usize;
        let values = self.leaf.data.borrow_to_typed_slice::<T>();
        let segments = values
            .chunks(items_per_chunk)
            .flat_map(|chunk| chunk.chunks(SEGMENT_ITEMS));
        let mut packed = Vec::with_capacity(plan.leaf_bytes as usize / size_of::<T>());
        let mut tail = [T::zero(); SEGMENT_ITEMS];
        for (values, &width) in segments.zip(&plan.widths) {
            packed.push(<T as From<u8>>::from(width).to_le());
            let segment = if values.len() == SEGMENT_ITEMS {
                values
            } else {
                tail[..values.len()].copy_from_slice(values);
                tail[values.len()..].fill(T::zero());
                &tail
            };
            bitpack_out_of_line_slice_into(segment, width as usize, &mut packed);
        }
        debug_assert_eq!(packed.len() * size_of::<T>(), plan.leaf_bytes as usize);
        LanceBuffer::reinterpret_vec(packed)
    }

    pub(crate) fn zipped_plan(
        &self,
        row_validity: Option<&BooleanBuffer>,
    ) -> Result<Option<ZippedListPlan>> {
        let masks = if self.is_normalized {
            Vec::new()
        } else {
            self.bitpacking_masks(row_validity)?
        };
        self.zipped_plan_for_width(self.zipped_bit_width(&masks))
    }

    fn zipped_bit_width(&self, masks: &[(usize, BooleanBuffer)]) -> u64 {
        let full_width = self.leaf.bits_per_value;
        // Raw segment widths include masked garbage. They are usable only when
        // there are no masks or the leaf has already been normalized for Inline.
        if masks.is_empty()
            && let Some(widths) = self.leaf.cached_stat(Stat::BitWidth)
        {
            let mut max_width = 0;
            for &width in widths.as_primitive::<UInt64Type>().values() {
                if width == full_width {
                    return full_width;
                }
                max_width = max_width.max(width);
            }
            return max_width;
        }
        match full_width {
            8 => scan_zipped_bit_width::<u8>(&self.leaf.data, masks),
            16 => scan_zipped_bit_width::<u16>(&self.leaf.data, masks),
            32 => scan_zipped_bit_width::<u32>(&self.leaf.data, masks),
            64 => scan_zipped_bit_width::<u64>(&self.leaf.data, masks),
            _ => unreachable!("Integer FSL word width was checked on construction"),
        }
    }

    fn zipped_plan_for_width(&self, mut width: u64) -> Result<Option<ZippedListPlan>> {
        if width == self.leaf.bits_per_value {
            return Ok(None);
        }
        let validity_bytes = self.shape.row_validity_bytes()?;
        // Fixed zip requires a positive row width even when every item is zero.
        if validity_bytes == 0 {
            width = width.max(1);
        }
        let leaf = OutOfLineBitpacking::new(width, self.leaf.bits_per_value);
        let dimension = self.shape.dimension();
        let packed_bytes = leaf.packed_row_bytes(dimension)?;
        if packed_bytes >= dimension * (self.leaf.bits_per_value / 8) {
            return Ok(None);
        }
        let row_bytes = packed_bytes
            .checked_add(validity_bytes)
            .ok_or_else(|| Error::invalid_input("Bitpacked FSL row byte width overflows"))?;
        if row_bytes > u64::from(u32::MAX / 8) {
            return Ok(None);
        }
        let encoding = self.encoding(EncodingUtils::out_of_line_bitpacking(
            self.leaf.bits_per_value,
            width,
        ));
        Ok(Some(ZippedListPlan {
            row_bytes,
            encoding,
            leaf: ZippedListLeaf::OutOfLine { width },
        }))
    }

    /// Packs fixed zipped rows. Masked items must be cleared first.
    pub(crate) fn compress_zipped(&self, plan: &ZippedListPlan) -> Result<FixedWidthDataBlock> {
        let data = match (&plan.leaf, self.leaf.bits_per_value) {
            (ZippedListLeaf::OutOfLine { width }, 8) => self.pack_zipped::<u8>(plan, *width),
            (ZippedListLeaf::OutOfLine { width }, 16) => self.pack_zipped::<u16>(plan, *width),
            (ZippedListLeaf::OutOfLine { width }, 32) => self.pack_zipped::<u32>(plan, *width),
            (ZippedListLeaf::OutOfLine { width }, 64) => self.pack_zipped::<u64>(plan, *width),
            (ZippedListLeaf::Shifted(codec), _) => self.pack_shifted_zipped(plan, codec)?,
            _ => unreachable!("Integer FSL word width was checked on construction"),
        };
        Ok(FixedWidthDataBlock {
            data,
            num_values: self.num_rows,
            bits_per_value: plan.row_bytes * 8,
            block_info: BlockInfo::new(),
        })
    }

    fn pack_zipped<T: ArrowNativeType + BitPackingUninit + Pod>(
        &self,
        plan: &ZippedListPlan,
        width: u64,
    ) -> LanceBuffer {
        let values = self.leaf.data.borrow_to_typed_slice::<T>();
        let rows = values.chunks_exact(self.shape.dimension() as usize);
        let width = width as usize;
        let page_bytes = (self.num_rows * plan.row_bytes) as usize;
        if self.validity.is_empty() {
            let mut packed = Vec::with_capacity(page_bytes / size_of::<T>());
            for row in rows {
                bitpack_out_of_line_slice_into(row, width, &mut packed);
            }
            debug_assert_eq!(packed.len() * size_of::<T>(), page_bytes);
            return LanceBuffer::reinterpret_vec(packed);
        }
        let mut output = Vec::with_capacity(page_bytes);
        let mut packed = Vec::with_capacity(plan.row_bytes as usize / size_of::<T>());
        for (row_index, row) in rows.enumerate() {
            self.append_row_validity(row_index, &mut output);
            packed.clear();
            bitpack_out_of_line_slice_into(row, width, &mut packed);
            output.extend_from_slice(bytemuck::cast_slice(&packed));
        }
        debug_assert_eq!(output.len(), page_bytes);
        LanceBuffer::from(output)
    }
}

impl FixedSizeListValues<'_> {
    /// Appends the child validity bitmaps of one fixed zipped row.
    pub(super) fn append_row_validity(&self, row_index: usize, output: &mut Vec<u8>) {
        for (layer, validity) in self.shape.validity_layers().zip(&self.validity) {
            let dimension = layer.cumulative_dimension as usize;
            let bitmap = validity.bit_slice_le_with_length(row_index * dimension, dimension);
            output.extend_from_slice(&bitmap);
        }
    }
}

fn scan_zipped_bit_width<T: ArrowNativeType + PrimInt + Unsigned>(
    data: &LanceBuffer,
    masks: &[(usize, BooleanBuffer)],
) -> u64 {
    let words = data.borrow_to_typed_slice::<T>();
    if masks.is_empty() {
        // High-entropy pages usually need full width within a few words. Keep
        // the longer reduction vectorizable for pages that can be bitpacked.
        let (prefix, tail) = words.split_at(words.len().min(32));
        let segments = tail
            .chunks(ELEMS_PER_CHUNK as usize)
            .map(|segment| segment.iter().fold(T::zero(), |bits, &word| bits | word));
        bit_width_until_full(prefix.iter().copied().chain(segments), |_| true)
    } else {
        bit_width_until_full(words.iter().copied(), |index| {
            masks
                .iter()
                .all(|(items_per_bit, validity)| validity.value(index / items_per_bit))
        })
    }
}

fn bit_width_until_full<T: PrimInt + Unsigned>(
    words: impl IntoIterator<Item = T>,
    is_valid: impl Fn(usize) -> bool,
) -> u64 {
    // The bitpacker stores raw unsigned patterns. A negative signed word has
    // its high bit set and therefore needs the full physical width as well.
    let full_width = (size_of::<T>() * 8) as u64;
    let high_bit = T::one() << (full_width - 1) as usize;
    let mut max_word = T::zero();
    for (index, word) in words.into_iter().enumerate() {
        if word > max_word && is_valid(index) {
            if word >= high_bit {
                return full_width;
            }
            max_word = word;
        }
    }
    full_width - u64::from(max_word.leading_zeros())
}

fn clear_masked_items(values: &mut [u8], validity: &BooleanBuffer, bytes_per_item: usize) {
    let mut previous_end = 0;
    for (start, end) in validity.set_slices() {
        values[previous_end * bytes_per_item..start * bytes_per_item].fill(0);
        previous_end = end;
    }
    values[previous_end * bytes_per_item..].fill(0);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, FixedSizeListArray, UInt16Array};
    use arrow_schema::{DataType, Field};

    use super::*;
    use crate::data::DataBlock;

    #[test]
    fn zipped_width_does_not_materialize_segment_statistics() {
        let array: ArrayRef = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::UInt16, false)),
            1024,
            Arc::new(UInt16Array::from(vec![0x8000; 2048])),
            None,
        ));
        let block = DataBlock::from_arrays_with_deferred_bit_width(&[array], 2);
        let values = FixedSizeListValues::try_new(&block).unwrap().unwrap();
        assert!(values.zipped_plan(None).unwrap().is_none());
        assert!(values.leaf.cached_stat(Stat::BitWidth).is_none());

        // Inline still gets exact, cached segment widths when it requests them.
        assert_eq!(values.segment_widths(1024), vec![16, 16]);
        assert!(values.leaf.cached_stat(Stat::BitWidth).is_some());
    }

    #[test]
    fn zipped_width_stops_at_first_valid_full_width_word() {
        let words = [0xff_u8, 0x7f, 0x80];
        assert_eq!(
            bit_width_until_full(words[..2].iter().copied(), |i| i != 0),
            7
        );
        let with_unread_tail = words.into_iter().chain(std::iter::from_fn(|| {
            panic!("full width is already established by the third word")
        }));
        assert_eq!(bit_width_until_full(with_unread_tail, |i| i != 0), 8);
    }
}
