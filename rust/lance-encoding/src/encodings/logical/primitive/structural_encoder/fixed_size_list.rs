// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compare planar list value layouts after dictionary selection.

use super::*;
use crate::compression::try_planar_fixed_size_list_miniblock;
use crate::compression_config::CompressionFieldParams;
use crate::encodings::physical::cost::{BlockCost, wire_bytes};
use crate::encodings::physical::fixed_size_list::FixedSizeListValues;
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::fixed_size_list::bitpacking::InlineListPlan;
use crate::format::{
    pb23,
    planar::{from_dense_execution, sparse_values_from_execution},
};

pub enum FixedSizeListLayouts {
    Auto { flat_is_chunked: bool },
    Chunked,
    Zipped,
}

impl FixedSizeListLayouts {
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

pub struct FixedSizeListPage<'a> {
    pub(crate) column_idx: u32,
    pub(crate) field: &'a Field,
    pub(crate) strategy: &'a dyn CompressionStrategy,
    pub(crate) repdef: &'a SerializedRepDefs,
    pub(crate) row_number: u64,
    pub(crate) num_rows: u64,
    pub(crate) buffer_alignment: u64,
    pub(crate) layouts: FixedSizeListLayouts,
    pub(crate) is_sparse: bool,
}

struct CompressedLeafCandidate {
    data: MiniBlockCompressed,
    encoding: CompressiveEncoding,
    levels: CompressedMiniBlockLevels,
    cost: u64,
}

impl FixedSizeListPage<'_> {
    pub(crate) fn allows_chunked_candidates(&self, has_compact: bool) -> bool {
        match self.layouts {
            FixedSizeListLayouts::Chunked => true,
            FixedSizeListLayouts::Zipped => false,
            FixedSizeListLayouts::Auto { flat_is_chunked } => {
                flat_is_chunked || !(self.is_sparse && has_compact)
            }
        }
    }

    /// Sparse chunks cover all slots. Wide sparse Auto pages can omit the
    /// all-slot block and evaluate only Zipped with the materialized rows.
    pub(crate) fn try_encode(
        &self,
        slots: Option<&DataBlock>,
        compact: Option<&DataBlock>,
        row_validity: Option<&BooleanBuffer>,
    ) -> Result<Option<EncodedPage>> {
        #[cfg(not(feature = "bitpacking"))]
        let _ = row_validity;
        let bitpack = cfg!(feature = "bitpacking")
            && self.strategy.default_integer_fsl_bitpacking(self.field);
        let allows_chunked = self.allows_chunked_candidates(compact.is_some());
        let leaf_params = if allows_chunked {
            self.strategy.fixed_size_list_miniblock_params(self.field)
        } else {
            None
        };
        if !bitpack && leaf_params.is_none() {
            return Ok(None);
        }
        let data = if allows_chunked {
            slots.ok_or_else(|| Error::internal("Chunked FSL candidates require all slots"))?
        } else {
            compact
                .or(slots)
                .ok_or_else(|| Error::internal("Zipped FSL candidate requires row values"))?
        };
        let Some(values) = FixedSizeListValues::try_new(data)? else {
            return Ok(None);
        };
        let target = self.strategy.minichunk_size(self.field)?;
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
        let num_items = data.num_values();
        let leaf = match leaf_params {
            Some(params) => self.leaf_candidate(&values, &params, num_items, context)?,
            None => None,
        };
        let zipped_data = compact.unwrap_or(data);
        let zipped_rows = zipped_data.num_values();
        #[cfg(feature = "bitpacking")]
        let zipped_row_validity = if compact.is_some() {
            None
        } else {
            row_validity
        };
        #[cfg(feature = "bitpacking")]
        let mut values = values;
        #[cfg(feature = "bitpacking")]
        let (inline, zipped, mut compact_values) = if bitpack {
            let inline = if allows_chunked {
                values.clear_masked_values(row_validity)?;
                self.inline_candidate(&values, num_items, context)?
            } else {
                None
            };
            // An explicit target on a page that would use Flat mini-blocks keeps
            // their sizing contract, including errors when the target is too small.
            let allows_zip = !(matches!(self.layouts, FixedSizeListLayouts::Chunked)
                || (target.is_some() && self.layouts.flat_is_chunked()));
            let mut compact_values = None;
            let zipped = if allows_zip {
                let plan = match (allows_chunked, compact) {
                    (true, Some(compact)) => {
                        compact_values = FixedSizeListValues::try_new(compact)?;
                        if let Some(values) = &compact_values {
                            values.zipped_plan(None)?
                        } else {
                            None
                        }
                    }
                    (true, None) => values.zipped_plan_from_normalized_values()?,
                    (false, _) => values.zipped_plan(zipped_row_validity)?,
                };
                if let Some(plan) = plan {
                    let cost =
                        self.zipped_cost(zipped_rows, plan.row_bytes, plan.encoding.clone(), true)?;
                    Some((plan, cost))
                } else {
                    None
                }
            } else {
                None
            };
            (inline, zipped, compact_values)
        } else {
            (None, None, None)
        };
        #[cfg(feature = "bitpacking")]
        let has_bitpacked = inline.is_some() || zipped.is_some();
        #[cfg(not(feature = "bitpacking"))]
        let has_bitpacked = false;
        if leaf.is_none() && !has_bitpacked {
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
        let leaf = leaf.filter(|candidate| candidate.cost < flat_cost);
        #[cfg(feature = "bitpacking")]
        {
            let wins =
                |cost| cost < flat_cost && leaf.as_ref().is_none_or(|leaf| cost <= leaf.cost);
            let zipped = zipped.filter(|(_, cost)| wins(*cost));
            if let Some((plan, levels, cost)) = inline
                && wins(cost)
                && zipped.as_ref().is_none_or(|(_, zip_cost)| cost < *zip_cost)
            {
                let (data, encoding) = values.compress_inline(plan);
                return self
                    .finish_chunked(num_items, data, encoding, levels)
                    .map(Some);
            }
            if let Some((plan, _)) = zipped {
                let values = if let Some(values) = &mut compact_values {
                    values.clear_masked_values(None)?;
                    values
                } else {
                    if !allows_chunked {
                        values.clear_masked_values(zipped_row_validity)?;
                    }
                    &mut values
                };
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
        }
        leaf.map(|leaf| self.finish_chunked(num_items, leaf.data, leaf.encoding, leaf.levels))
            .transpose()
    }

    fn finish_chunked(
        &self,
        num_items: u64,
        data: MiniBlockCompressed,
        encoding: CompressiveEncoding,
        levels: CompressedMiniBlockLevels,
    ) -> Result<EncodedPage> {
        PrimitiveStructuralEncoder::finish_miniblock(
            self.column_idx,
            self.field,
            self.strategy,
            self.repdef,
            self.row_number,
            None,
            self.num_rows,
            num_items,
            MiniblockChunkSize::U32,
            data,
            encoding,
            levels,
        )
    }

    fn leaf_candidate(
        &self,
        values: &FixedSizeListValues<'_>,
        params: &CompressionFieldParams,
        num_items: u64,
        context: MiniBlockCompressionContext,
    ) -> Result<Option<CompressedLeafCandidate>> {
        let mut best: Option<CompressedLeafCandidate> = None;
        for codec in values.miniblock_leaf_codecs(
            &self.field.data_type(),
            params,
            self.layouts.flat_is_chunked(),
        ) {
            let mut context = context;
            while let Some((data, encoding)) = values.compress_miniblock_leaf(codec, context)? {
                let levels = PrimitiveStructuralEncoder::compress_miniblock_levels(
                    self.repdef,
                    num_items,
                    self.strategy,
                    &data.chunks,
                )?;
                if let Some(cost) =
                    self.chunked_cost(num_items, &data.chunks, &levels, &encoding, context, true)?
                {
                    if best.as_ref().is_none_or(|candidate| cost < candidate.cost) {
                        best = Some(CompressedLeafCandidate {
                            data,
                            encoding,
                            levels,
                            cost,
                        });
                    }
                    break;
                }
                if !context.reduce_fixed_width_chunk_limit(data.chunks[0].num_values(0, num_items))
                {
                    break;
                }
            }
        }
        Ok(best)
    }

    #[cfg(feature = "bitpacking")]
    fn inline_candidate(
        &self,
        values: &FixedSizeListValues<'_>,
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
            .ok_or_else(|| Error::internal("FSL requires a Flat mini-block encoder"))?;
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
        is_candidate: bool,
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
        Ok(Some(self.page_cost(layout, &buffers, is_candidate)?))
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
        is_candidate: bool,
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
        self.page_cost(layout, &buffers, is_candidate)
    }

    fn page_cost(
        &self,
        layout: metadata::PageLayout,
        buffers: &[u64],
        is_candidate: bool,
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
        // Both costs include the value descriptor and each aligned page buffer
        // in the value layout. The file sink assigns offsets after encoding, so
        // charge candidates 20 bytes per page buffer for the two entries in the
        // packed offset and size arrays. Flat omits this charge for a lower bound.
        let buffer_overhead = if is_candidate { 20 } else { 0 };
        Ok(wire_bytes(
            &values,
            true,
            buffers,
            BlockCost::new(buffer_overhead, self.buffer_alignment),
        ))
    }
}
