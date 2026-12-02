// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_buffer::{ArrowNativeType, BooleanBuffer};
use bytemuck::Pod;
use lance_bitpacking::BitPackingUninit;
use lance_core::{Error, Result};
use num_traits::PrimInt;

use super::{FixedSizeListLayer, FixedSizeListShape};
use crate::buffer::LanceBuffer;
use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
use crate::encodings::logical::primitive::miniblock::{
    MAX_MINIBLOCK_VALUES, MiniBlockChunk, MiniBlockCompressed, MiniBlockCompressionContext,
};
use crate::encodings::physical::bitpacking::{
    ELEMS_PER_CHUNK, InlineBitpacking, OutOfLineBitpacking, bitpack_out_of_line_slice_into,
};
use crate::format::{EncodingUtils, metadata::CompressiveEncoding};
use crate::statistics::{ComputeStat, GetStat, Stat};

pub(crate) struct IntegerListValues<'a> {
    shape: FixedSizeListShape,
    validity: Vec<&'a LanceBuffer>,
    leaf: FixedWidthDataBlock,
    num_rows: u64,
}

pub(crate) struct InlineListPlan {
    pub(crate) chunks: Vec<MiniBlockChunk>,
    pub(crate) encoding: CompressiveEncoding,
    widths: Vec<u8>,
    leaf_bytes: u64,
    rows_per_chunk: u64,
}

pub(crate) struct ZippedListPlan {
    pub(crate) row_bytes: u64,
    pub(crate) encoding: CompressiveEncoding,
    width: u64,
}

impl<'a> IntegerListValues<'a> {
    pub(crate) fn try_new(
        data: &'a DataBlock,
        row_validity: Option<&BooleanBuffer>,
    ) -> Result<Option<Self>> {
        let mut shape = FixedSizeListShape::default();
        let mut validity = Vec::new();
        let mut child = data;
        let mut dimension = 1_u64;
        while let DataBlock::FixedSizeList(list) = child {
            if list.dimension == 0 {
                return Ok(None);
            }
            dimension = dimension
                .checked_mul(list.dimension)
                .ok_or_else(|| Error::invalid_input("FSL dimension product overflows"))?;
            child = list.child.as_ref();
            let has_validity = if let DataBlock::Nullable(nullable) = child {
                validity.push(&nullable.nulls);
                child = nullable.data.as_ref();
                true
            } else {
                false
            };
            shape.layers.push(FixedSizeListLayer {
                dimension: list.dimension,
                cumulative_dimension: dimension,
                has_validity,
            });
        }
        // The regular Flat/Constant writers handle payload-free all-null children.
        let DataBlock::FixedWidth(leaf) = child else {
            return Ok(None);
        };
        if shape.layers.is_empty() || !matches!(leaf.bits_per_value, 8 | 16 | 32 | 64) {
            return Ok(None);
        }
        let num_rows = leaf.num_values / dimension;
        if num_rows == 0 {
            return Ok(None);
        }
        if !leaf.num_values.is_multiple_of(dimension)
            || row_validity.is_some_and(|validity| validity.len() as u64 != num_rows)
        {
            return Err(Error::internal(format!(
                "FSL leaf count {} or row mask length {:?} does not match row dimension {dimension}",
                leaf.num_values,
                row_validity.map(BooleanBuffer::len),
            )));
        }
        let bytes_per_item = (leaf.bits_per_value / 8) as usize;
        let mut leaf = leaf.clone();
        if !validity.is_empty()
            || row_validity.is_some_and(|bits| bits.count_set_bits() != bits.len())
        {
            // Only the input to the bitpacker is normalized. The original validity
            // buffers still describe the Arrow values, including nested child masks.
            let mut values = leaf.data.to_vec();
            if let Some(row_validity) = row_validity {
                clear_masked_items(
                    &mut values,
                    row_validity,
                    dimension as usize * bytes_per_item,
                );
            }
            for (layer, bitmap) in shape.validity_layers().zip(&validity) {
                let children = num_rows * layer.cumulative_dimension;
                let validity =
                    BooleanBuffer::new((*bitmap).clone().into_buffer(), 0, children as usize);
                let items_per_child = dimension / layer.cumulative_dimension;
                clear_masked_items(
                    &mut values,
                    &validity,
                    items_per_child as usize * bytes_per_item,
                );
            }
            leaf.data = LanceBuffer::from(values);
            // The cloned leaf shares the source block's statistics.
            leaf.block_info = BlockInfo::new();
            leaf.compute_stat();
        }
        Ok(Some(Self {
            shape,
            validity,
            leaf,
            num_rows,
        }))
    }

    fn encoding(&self, leaf: CompressiveEncoding) -> CompressiveEncoding {
        self.shape
            .layers
            .iter()
            .rev()
            .fold(leaf, |encoding, layer| {
                EncodingUtils::fsl(layer.dimension, layer.has_validity, encoding)
            })
    }

    fn validity_bytes(&self, rows: u64) -> impl Iterator<Item = u64> + '_ {
        self.shape
            .validity_layers()
            .map(move |layer| rows.saturating_mul(layer.cumulative_dimension).div_ceil(8))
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
            encoding: self.encoding(EncodingUtils::inline_bitpacking(
                self.leaf.bits_per_value,
                None,
            )),
            widths,
            leaf_bytes,
            rows_per_chunk,
        })
    }

    pub(crate) fn compress_inline(
        &self,
        plan: InlineListPlan,
    ) -> (MiniBlockCompressed, CompressiveEncoding) {
        let mut validity: Vec<_> = self
            .validity
            .iter()
            .map(|bitmap| Vec::with_capacity(bitmap.len()))
            .collect();
        let mut row_offset = 0;
        for chunk in &plan.chunks {
            let rows = chunk.num_values(row_offset, self.num_rows);
            for ((layer, bitmap), output) in self
                .shape
                .validity_layers()
                .zip(&self.validity)
                .zip(&mut validity)
            {
                let dimension = layer.cumulative_dimension;
                let bitmap = bitmap.bit_slice_le_with_length(
                    (row_offset * dimension) as usize,
                    (rows * dimension) as usize,
                );
                output.extend_from_slice(&bitmap);
            }
            row_offset += rows;
        }
        let items_per_chunk = (plan.rows_per_chunk * self.shape.dimension()) as usize;
        let payload = match self.leaf.bits_per_value {
            8 => self.pack_inline::<u8>(&plan, items_per_chunk),
            16 => self.pack_inline::<u16>(&plan, items_per_chunk),
            32 => self.pack_inline::<u32>(&plan, items_per_chunk),
            64 => self.pack_inline::<u64>(&plan, items_per_chunk),
            _ => unreachable!("Integer FSL word width was checked on construction"),
        };
        let compressed = MiniBlockCompressed {
            data: validity
                .into_iter()
                .map(LanceBuffer::from)
                .chain([payload])
                .collect(),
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

    pub(crate) fn zipped_plan(&self) -> Result<Option<ZippedListPlan>> {
        let mut width = self
            .segment_widths(self.leaf.num_values as usize)
            .into_iter()
            .max()
            .map_or(0, u64::from);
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
            EncodingUtils::flat(width, None),
        ));
        Ok(Some(ZippedListPlan {
            row_bytes,
            encoding,
            width,
        }))
    }

    pub(crate) fn compress_zipped(&self, plan: &ZippedListPlan) -> FixedWidthDataBlock {
        let data = match self.leaf.bits_per_value {
            8 => self.pack_zipped::<u8>(plan),
            16 => self.pack_zipped::<u16>(plan),
            32 => self.pack_zipped::<u32>(plan),
            64 => self.pack_zipped::<u64>(plan),
            _ => unreachable!("Integer FSL word width was checked on construction"),
        };
        FixedWidthDataBlock {
            data,
            num_values: self.num_rows,
            bits_per_value: plan.row_bytes * 8,
            block_info: BlockInfo::new(),
        }
    }

    fn pack_zipped<T: ArrowNativeType + BitPackingUninit + Pod>(
        &self,
        plan: &ZippedListPlan,
    ) -> LanceBuffer {
        let values = self.leaf.data.borrow_to_typed_slice::<T>();
        let rows = values.chunks_exact(self.shape.dimension() as usize);
        let width = plan.width as usize;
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
            for (layer, validity) in self.shape.validity_layers().zip(&self.validity) {
                let dimension = layer.cumulative_dimension as usize;
                let bitmap = validity.bit_slice_le_with_length(row_index * dimension, dimension);
                output.extend_from_slice(&bitmap);
            }
            packed.clear();
            bitpack_out_of_line_slice_into(row, width, &mut packed);
            output.extend_from_slice(bytemuck::cast_slice(&packed));
        }
        debug_assert_eq!(output.len(), page_bytes);
        LanceBuffer::from(output)
    }
}

fn clear_masked_items(values: &mut [u8], validity: &BooleanBuffer, bytes_per_item: usize) {
    let mut previous_end = 0;
    for (start, end) in validity.set_slices() {
        values[previous_end * bytes_per_item..start * bytes_per_item].fill(0);
        previous_end = end;
    }
    values[previous_end * bytes_per_item..].fill(0);
}
