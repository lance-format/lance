// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cost the two integer list value layouts after dictionary selection.

use super::*;
use crate::compression::try_planar_fixed_size_list_miniblock;
use crate::encodings::physical::cost::{BlockCost, wire_bytes};
use crate::encodings::physical::fixed_size_list::bitpacking::{InlineListPlan, IntegerListValues};
use crate::format::{
    pb23,
    planar::{from_dense_execution, sparse_values_from_execution},
};

pub(crate) enum IntegerListLayouts {
    Auto { flat_is_chunked: bool },
    Chunked,
    Zipped,
}

impl IntegerListLayouts {
    pub(crate) fn dense(data: &DataBlock, metadata: &HashMap<String, String>) -> Option<Self> {
        match metadata.get(STRUCTURAL_ENCODING_META_KEY) {
            None => Some(Self::Auto {
                flat_is_chunked: PrimitiveStructuralEncoder::is_narrow(data),
            }),
            Some(requested) if requested.eq_ignore_ascii_case(STRUCTURAL_ENCODING_MINIBLOCK) => {
                Some(Self::Chunked)
            }
            Some(requested) if requested.eq_ignore_ascii_case(STRUCTURAL_ENCODING_FULLZIP) => {
                Some(Self::Zipped)
            }
            _ => None,
        }
    }

    fn flat_is_chunked(&self) -> bool {
        matches!(
            self,
            Self::Chunked
                | Self::Auto {
                    flat_is_chunked: true
                }
        )
    }
}

pub(crate) struct IntegerListPage<'a> {
    pub(crate) column_idx: u32,
    pub(crate) field: &'a Field,
    pub(crate) strategy: &'a dyn CompressionStrategy,
    pub(crate) repdef: &'a SerializedRepDefs,
    pub(crate) row_number: u64,
    pub(crate) num_rows: u64,
    pub(crate) buffer_alignment: u64,
    pub(crate) layouts: IntegerListLayouts,
    pub(crate) is_sparse: bool,
}

impl IntegerListPage<'_> {
    /// Sparse chunks cover all slots; sparse fixed-width zip only stores the
    /// materialized rows. Dense pages use the same values for both candidates.
    pub(crate) fn try_encode(
        &self,
        data: &DataBlock,
        compact: Option<&DataBlock>,
        row_validity: Option<&BooleanBuffer>,
    ) -> Result<Option<EncodedPage>> {
        let Some(chunked) = IntegerListValues::try_new(data, row_validity)? else {
            return Ok(None);
        };
        let target = self.strategy.minichunk_size(self.field)?;
        // An explicit target on a page that would use Flat mini-blocks keeps
        // their sizing contract, including errors when the target is too small.
        let allows_zip = !(matches!(self.layouts, IntegerListLayouts::Chunked)
            || (target.is_some() && self.layouts.flat_is_chunked()));
        let compact_values;
        let zipped_values = if !allows_zip {
            None
        } else if let Some(compact) = compact {
            compact_values = IntegerListValues::try_new(compact, None)?;
            compact_values.as_ref()
        } else {
            Some(&chunked)
        };
        let zipped_data = compact.unwrap_or(data);
        let zipped_rows = zipped_data.num_values();
        let zipped = if let Some(values) = zipped_values
            && let Some(plan) = values.zipped_plan()?
        {
            let cost =
                self.zipped_cost(zipped_rows, plan.row_bytes, plan.encoding.clone(), true)?;
            Some((values, plan, cost))
        } else {
            None
        };

        let context = MiniBlockCompressionContext::new(
            u64::from(self.repdef.repetition_levels.is_some())
                + u64::from(self.repdef.definition_levels.is_some()),
            true,
            true,
        );
        let context = if let Some(target) = target {
            context.with_fixed_width_chunk_target(target)
        } else {
            context
        };
        let inline = if matches!(self.layouts, IntegerListLayouts::Zipped) {
            None
        } else {
            self.inline_candidate(&chunked, data.num_values(), context)?
        };
        if zipped.is_none() && inline.is_none() {
            return Ok(None);
        }

        let flat_cost = if self.layouts.flat_is_chunked() {
            self.flat_chunked_cost(data, context)?
        } else {
            let DataBlock::FixedSizeList(list) = zipped_data else {
                return Ok(None);
            };
            let encoding = ValueEncoder::fsl_to_encoding(list);
            let Some(metadata::compressive_encoding::Compression::FixedSizeList(list)) =
                encoding.compression.as_ref()
            else {
                return Err(Error::internal(
                    "Flat FSL encoder dropped the list descriptor",
                ));
            };
            let row_bytes = ValueDecompressor::from_fsl(list)?.bits_per_value() / 8;
            self.zipped_cost(zipped_rows, row_bytes, encoding, false)?
        };
        let zipped = zipped.filter(|(_, _, cost)| *cost < flat_cost);
        let inline = inline.filter(|(_, _, cost)| *cost < flat_cost);
        if let Some((plan, levels, cost)) = inline
            && zipped
                .as_ref()
                .is_none_or(|(_, _, zip_cost)| cost < *zip_cost)
        {
            let (compressed, encoding) = chunked.compress_inline(plan);
            return PrimitiveStructuralEncoder::finish_miniblock(
                self.column_idx,
                self.field,
                self.strategy,
                self.repdef,
                self.row_number,
                None,
                self.num_rows,
                data.num_values(),
                MiniblockChunkSize::U32,
                compressed,
                encoding,
                levels,
            )
            .map(Some);
        }
        if let Some((values, plan, _)) = zipped {
            let compressed = values.compress_zipped(&plan);
            return PrimitiveStructuralEncoder::finish_full_zip(
                self.column_idx,
                self.repdef,
                PerValueDataBlock::Fixed(compressed),
                plan.encoding,
                self.num_items(zipped_rows),
                zipped_rows,
                self.row_number,
                self.num_rows,
                false,
            )
            .map(Some);
        }
        Ok(None)
    }

    fn inline_candidate(
        &self,
        values: &IntegerListValues<'_>,
        num_items: u64,
        mut context: MiniBlockCompressionContext,
    ) -> Result<Option<(InlineListPlan, CompressedMiniBlockLevels, u64)>> {
        while let Some(plan) = values.inline_plan(context) {
            let levels = PrimitiveStructuralEncoder::compress_miniblock_levels(
                self.repdef,
                num_items,
                self.strategy,
                &plan.chunks,
            )?;
            if let Some(cost) = self.chunked_cost(
                num_items,
                &plan.chunks,
                &levels,
                &plan.encoding,
                context,
                true,
            )? {
                return Ok(Some((plan, levels, cost)));
            }
            if !context.reduce_fixed_width_chunk_limit(plan.chunks[0].num_values(0, num_items)) {
                break;
            }
        }
        Ok(None)
    }

    fn flat_chunked_cost(
        &self,
        data: &DataBlock,
        context: MiniBlockCompressionContext,
    ) -> Result<u64> {
        let compressor = try_planar_fixed_size_list_miniblock(data)
            .ok_or_else(|| Error::internal("Integer FSL requires a Flat mini-block encoder"))?;
        let num_items = data.num_values();
        match compressor.compress(context, data.clone()) {
            Ok((flat, encoding)) => {
                let levels = PrimitiveStructuralEncoder::compress_miniblock_levels(
                    self.repdef,
                    num_items,
                    self.strategy,
                    &flat.chunks,
                )?;
                // Use the unframed payload as a lower bound if the ordinary Flat
                // encoder would need to retry with smaller chunks to fit the levels.
                Ok(self
                    .chunked_cost(num_items, &flat.chunks, &levels, &encoding, context, false)?
                    .unwrap_or_else(|| data.data_size()))
            }
            // A forced mini-block of wide lists can exceed the raw codec's default
            // chunk budget. Only choose bitpacking if it beats even the raw payload.
            Err(Error::InvalidInput { .. }) => Ok(data.data_size()),
            Err(error) => Err(error),
        }
    }

    fn chunked_cost(
        &self,
        num_items: u64,
        chunks: &[MiniBlockChunk],
        levels: &CompressedMiniBlockLevels,
        encoding: &CompressiveEncoding,
        context: MiniBlockCompressionContext,
        is_bitpacked: bool,
    ) -> Result<Option<u64>> {
        let align = |bytes: u64| bytes.next_multiple_of(MINIBLOCK_ALIGNMENT as u64);
        let value_buffers = chunks[0].buffer_sizes.len() as u64;
        let header_bytes = context.chunk_header_bytes(value_buffers);
        let mut data_bytes = 0;
        for (index, chunk) in chunks.iter().enumerate() {
            let mut bytes = header_bytes;
            for levels in [&levels.repetition, &levels.definition]
                .into_iter()
                .flatten()
            {
                let level = &levels.data[index];
                if !level.fits_chunk_header() {
                    return Ok(None);
                }
                bytes += align(level.data.len() as u64);
            }
            bytes += chunk
                .buffer_sizes
                .iter()
                .map(|&size| align(u64::from(size)))
                .sum::<u64>();
            if bytes > MAX_LARGE_MINIBLOCK_BYTES {
                return Ok(None);
            }
            data_bytes += bytes;
        }
        let mut buffers = vec![chunks.len() as u64 * size_of::<u32>() as u64, data_bytes];
        let rep_index = levels
            .repetition
            .as_ref()
            .and_then(|levels| levels.rep_index.as_ref());
        if let Some(index) = rep_index {
            buffers.push(index.len() as u64);
        }
        let layout = EncodingUtils::miniblock_layout(
            levels
                .repetition
                .as_ref()
                .map(|levels| levels.compression.clone()),
            levels
                .definition
                .as_ref()
                .map(|levels| levels.compression.clone()),
            encoding.clone(),
            u32::from(rep_index.is_some()),
            value_buffers,
            None,
            &self.repdef.def_meaning,
            num_items,
            true,
        );
        Ok(Some(self.page_cost(layout, &buffers, is_bitpacked)?))
    }

    fn num_items(&self, visible_items: u64) -> u64 {
        self.repdef
            .repetition_levels
            .as_ref()
            .map_or(visible_items, |rep| rep.len() as u64)
    }

    fn zipped_cost(
        &self,
        rows: u64,
        row_bytes: u64,
        encoding: CompressiveEncoding,
        is_bitpacked: bool,
    ) -> Result<u64> {
        let num_items = self.num_items(rows);
        let controls = PrimitiveStructuralEncoder::full_zip_control_words(self.repdef, num_items);
        let data_bytes = rows * row_bytes + num_items * controls.bytes_per_word() as u64;
        let mut buffers = vec![data_bytes];
        if controls.has_repetition() {
            // The zip index stores byte offsets at the smallest 1/2/4/8-byte width.
            let offset_bytes = (u64::BITS - data_bytes.leading_zeros())
                .div_ceil(8)
                .next_power_of_two();
            buffers.push((self.num_rows + 1) * u64::from(offset_bytes));
        }
        let layout = EncodingUtils::fixed_full_zip_layout(
            controls.bits_rep(),
            controls.bits_def(),
            (row_bytes * 8) as u32,
            encoding,
            &self.repdef.def_meaning,
            num_items as u32,
            rows as u32,
        );
        self.page_cost(layout, &buffers, is_bitpacked)
    }

    fn page_cost(
        &self,
        layout: metadata::PageLayout,
        buffers: &[u64],
        is_bitpacked: bool,
    ) -> Result<u64> {
        let values = if self.is_sparse {
            pb23::ValuePlane {
                codec: Some(sparse_values_from_execution(layout)?),
            }
        } else {
            from_dense_execution(layout)?
                .values
                .ok_or_else(|| Error::internal("Missing FSL value plane"))?
        };
        // The file sink assigns page offsets after encoding. Charge packed
        // candidates two maximum-width u64 varints per buffer for the offset
        // and length, and use a lower bound for Flat. Both costs include the
        // aligned payload and the value descriptor.
        let buffer_overhead = if is_bitpacked { 20 } else { 0 };
        Ok(wire_bytes(
            &values,
            true,
            buffers,
            BlockCost::new(buffer_overhead, self.buffer_alignment),
        ))
    }
}
