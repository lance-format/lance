// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compare planar list value layouts after dictionary selection.

use super::*;
use crate::compression::{has_half_float_leaf, try_planar_fixed_size_list_miniblock};
use crate::compression_config::CompressionFieldParams;
use crate::encodings::physical::block::{CompressionConfig, PARALLEL_MIN_BYTES};
use crate::encodings::physical::byte_stream_split::ByteStreamSplitEncoder;
use crate::encodings::physical::cost::{BlockCost, wire_bytes};
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::fixed_size_list::bitpacking::{InlineListPlan, ZippedListPlan};
use crate::encodings::physical::fixed_size_list::{FixedSizeListValues, miniblock::ListLeafCodec};
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::shifted_bitpacking::ShiftedBitpacking;
use crate::format::{
    pb23,
    planar::{from_dense_execution, sparse_values_from_execution},
};

#[derive(Clone, Copy)]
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
    /// Whether this candidate is the default float split, which must clear
    /// [`DEFAULT_SPLIT_MAX_COST_PERCENT`] of the Flat cost.
    is_default_split: bool,
}

/// The default float split replaces Flat values only when its page costs at most
/// this percentage of Flat, so a page that barely compresses keeps raw values.
const DEFAULT_SPLIT_MAX_COST_PERCENT: u64 = 85;

impl CompressedLeafCandidate {
    fn beats_flat(&self, flat_cost: u64) -> bool {
        if self.is_default_split {
            self.cost * 100 <= flat_cost * DEFAULT_SPLIT_MAX_COST_PERCENT
        } else {
            self.cost < flat_cost
        }
    }
}

pub(in crate::encodings::logical::primitive) enum FixedSizeListFallback {
    Dense {
        encoding_metadata: Arc<HashMap<String, String>>,
        miniblock_chunk_size: MiniblockChunkSize,
    },
    Sparse {
        flat_is_chunked: bool,
        num_visible_items: u64,
        arrays: Vec<ArrayRef>,
        positions: crate::encodings::logical::primitive::sparse::SparsePositionPlan,
    },
}

pub(in crate::encodings::logical::primitive) struct FixedSizeListRequest {
    pub(in crate::encodings::logical::primitive) column_idx: u32,
    pub(in crate::encodings::logical::primitive) field: Field,
    pub(in crate::encodings::logical::primitive) compression_strategy: Arc<dyn CompressionStrategy>,
    pub(in crate::encodings::logical::primitive) data_block: DataBlock,
    pub(in crate::encodings::logical::primitive) compact: Option<DataBlock>,
    pub(in crate::encodings::logical::primitive) repdef: SerializedRepDefs,
    pub(in crate::encodings::logical::primitive) leaf_validity: Option<BooleanBuffer>,
    pub(in crate::encodings::logical::primitive) row_number: u64,
    pub(in crate::encodings::logical::primitive) num_rows: u64,
    pub(in crate::encodings::logical::primitive) buffer_alignment: u64,
    pub(in crate::encodings::logical::primitive) layouts: FixedSizeListLayouts,
    pub(in crate::encodings::logical::primitive) bss_config: CompressionConfig,
    pub(in crate::encodings::logical::primitive) fallback: FixedSizeListFallback,
    pub(in crate::encodings::logical::primitive) finalizer: PageFinalizer,
}

enum FslLeafEval {
    Selected(Box<CompressedLeafCandidate>),
    Retry { first_chunk_values: u64 },
    Stop,
}

enum FslAsyncOutcome {
    Encoded(EncodedPage),
    MiniBlock(Box<MiniBlockRequest>),
    FullZip(Box<FullZipRequest>),
}

impl FixedSizeListRequest {
    fn as_page(&self) -> FixedSizeListPage<'_> {
        FixedSizeListPage {
            column_idx: self.column_idx,
            field: &self.field,
            strategy: self.compression_strategy.as_ref(),
            repdef: &self.repdef,
            row_number: self.row_number,
            num_rows: self.num_rows,
            buffer_alignment: self.buffer_alignment,
            layouts: self.layouts,
            is_sparse: matches!(self.fallback, FixedSizeListFallback::Sparse { .. }),
        }
    }

    pub(super) async fn encode_async(mut self) -> Result<EncodedPage> {
        let (target, context) = self.as_page().miniblock_context()?;
        let is_default_split = self
            .compression_strategy
            .fixed_size_list_miniblock_params(&self.field)
            .is_some_and(|params| params.compression.is_none());
        let mut leaf_context = context;
        let num_items = self.data_block.num_values();
        let mut leaf: Option<CompressedLeafCandidate> = None;

        loop {
            let plan = {
                let Some(values) = FixedSizeListValues::try_new(&self.data_block)? else {
                    break;
                };
                values
                    .plan_miniblock_leaf_rows(
                        ListLeafCodec::ByteStreamSplit(self.bss_config),
                        leaf_context,
                    )?
                    .map(|(rows, dimension)| (values.leaf_block(), rows, dimension))
            };
            let Some((leaf_block, rows, dimension)) = plan else {
                break;
            };
            let encoded = ByteStreamSplitEncoder::new(leaf_block.bits_per_value as usize)
                .compress_rows_with_general_async(leaf_block, rows, dimension, self.bss_config)
                .await?;
            let Some((compressed, leaf_encoding)) = encoded else {
                break;
            };
            let current_context = leaf_context;
            let (request_back, eval) = spawn_cpu(move || -> Result<_> {
                let Some(values) = FixedSizeListValues::try_new(&self.data_block)? else {
                    return Ok((self, FslLeafEval::Stop));
                };
                let (data, encoding) = values.finish_miniblock_leaf(compressed, leaf_encoding)?;
                let eval = self.as_page().eval_leaf_candidate(
                    num_items,
                    data,
                    encoding,
                    current_context,
                    is_default_split,
                )?;
                Ok((self, eval))
            })
            .await?;
            self = request_back;
            match eval {
                FslLeafEval::Selected(candidate) => {
                    leaf = Some(*candidate);
                    break;
                }
                FslLeafEval::Retry { first_chunk_values } => {
                    if !leaf_context.reduce_fixed_width_chunk_limit(first_chunk_values) {
                        break;
                    }
                }
                FslLeafEval::Stop => break,
            }
        }

        let outcome = spawn_cpu(move || {
            let list_page = self.as_page();
            let bitpack = cfg!(feature = "bitpacking")
                && list_page
                    .strategy
                    .default_integer_fsl_bitpacking(list_page.field);
            if let Some(values) = FixedSizeListValues::try_new(&self.data_block)?
                && let Some(encoded) = list_page.finish_try_encode(
                    &self.data_block,
                    values,
                    self.compact.as_ref(),
                    self.leaf_validity.as_ref(),
                    target,
                    context,
                    bitpack,
                    true,
                    leaf,
                )?
            {
                return Ok(FslAsyncOutcome::Encoded(self.finalizer.finalize(encoded)?));
            }
            let Self {
                column_idx,
                field,
                compression_strategy,
                data_block,
                compact,
                repdef,
                row_number,
                num_rows,
                fallback,
                finalizer,
                ..
            } = self;
            match fallback {
                FixedSizeListFallback::Dense {
                    encoding_metadata,
                    miniblock_chunk_size,
                } => {
                    if PrimitiveStructuralEncoder::prefers_miniblock(
                        &data_block,
                        encoding_metadata.as_ref(),
                    ) {
                        match PrimitiveStructuralEncoder::prepare_or_encode_miniblock(
                            column_idx,
                            field,
                            compression_strategy,
                            data_block,
                            repdef,
                            row_number,
                            None,
                            num_rows,
                            miniblock_chunk_size,
                            None,
                        )? {
                            DensePageEncoding::Encoded(page) => {
                                Ok(FslAsyncOutcome::Encoded(finalizer.finalize(page)?))
                            }
                            DensePageEncoding::MiniBlock(mut req) => {
                                req.finalizer = finalizer;
                                Ok(FslAsyncOutcome::MiniBlock(req))
                            }
                            _ => Err(Error::internal(
                                "prepare_or_encode_miniblock returned unexpected dense page variant",
                            )),
                        }
                    } else if PrimitiveStructuralEncoder::prefers_fullzip(
                        encoding_metadata.as_ref(),
                    ) {
                        let mut req = PrimitiveStructuralEncoder::prepare_full_zip(
                            column_idx,
                            &field,
                            compression_strategy.as_ref(),
                            data_block,
                            repdef,
                            row_number,
                            num_rows,
                        )?;
                        req.finalizer = finalizer;
                        Ok(FslAsyncOutcome::FullZip(Box::new(req)))
                    } else {
                        Err(Error::invalid_input_source(
                            format!(
                                "Cannot determine structural encoding for field {}.  This typically indicates an invalid value of the field metadata key {}",
                                field.name, STRUCTURAL_ENCODING_META_KEY
                            )
                            .into(),
                        ))
                    }
                }
                FixedSizeListFallback::Sparse {
                    flat_is_chunked,
                    num_visible_items,
                    arrays,
                    positions,
                } => {
                    if flat_is_chunked {
                        match PrimitiveStructuralEncoder::prepare_or_encode_miniblock(
                            column_idx,
                            field,
                            compression_strategy,
                            data_block,
                            repdef,
                            row_number,
                            None,
                            num_visible_items,
                            MiniblockChunkSize::U32,
                            None,
                        )? {
                            DensePageEncoding::Encoded(page) => {
                                Ok(FslAsyncOutcome::Encoded(finalizer.finalize(page)?))
                            }
                            DensePageEncoding::MiniBlock(mut req) => {
                                req.finalizer = finalizer;
                                Ok(FslAsyncOutcome::MiniBlock(req))
                            }
                            _ => Err(Error::internal(
                                "Sparse mini-block encoder returned unexpected dense page variant",
                            )),
                        }
                    } else {
                        let data = if let Some(data) = compact {
                            data
                        } else {
                            crate::encodings::logical::primitive::sparse::planar::materialize_sparse_values(
                                &arrays, &positions,
                            )?
                        };
                        let mut req = PrimitiveStructuralEncoder::prepare_full_zip(
                            column_idx,
                            &field,
                            compression_strategy.as_ref(),
                            data,
                            repdef,
                            row_number,
                            positions.len(),
                        )?;
                        req.finalizer = finalizer;
                        Ok(FslAsyncOutcome::FullZip(Box::new(req)))
                    }
                }
            }
        })
        .await?;

        match outcome {
            FslAsyncOutcome::Encoded(page) => Ok(page),
            FslAsyncOutcome::MiniBlock(req) => {
                PrimitiveStructuralEncoder::encode_miniblock_async(*req).await
            }
            FslAsyncOutcome::FullZip(req) => {
                PrimitiveStructuralEncoder::encode_full_zip_async(*req).await
            }
        }
    }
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

    fn miniblock_context(&self) -> Result<(Option<u64>, MiniBlockCompressionContext)> {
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
        Ok((target, context))
    }

    fn eval_leaf_candidate(
        &self,
        num_items: u64,
        data: MiniBlockCompressed,
        encoding: CompressiveEncoding,
        context: MiniBlockCompressionContext,
        is_default_split: bool,
    ) -> Result<FslLeafEval> {
        let levels = PrimitiveStructuralEncoder::compress_miniblock_levels(
            self.repdef,
            num_items,
            self.strategy,
            &data.chunks,
        )?;
        if let Some(cost) =
            self.chunked_cost(num_items, &data.chunks, &levels, &encoding, context, true)?
        {
            return Ok(FslLeafEval::Selected(Box::new(CompressedLeafCandidate {
                data,
                encoding,
                levels,
                cost,
                is_default_split,
            })));
        }
        let first_chunk_values = data.chunks[0].num_values(0, num_items);
        Ok(FslLeafEval::Retry { first_chunk_values })
    }

    /// Returns the general compression config when this page should defer
    /// ByteStreamSplit + General chunk compression to the async fan-out path.
    ///
    /// This covers explicit `lz4`/`zstd` pages and the default float split, but
    /// only when ByteStreamSplit is the page's sole leaf codec candidate.
    pub(crate) fn deferred_bss_config(
        &self,
        data: &DataBlock,
        has_compact: bool,
        row_validity: Option<&BooleanBuffer>,
    ) -> Result<Option<CompressionConfig>> {
        #[cfg(not(feature = "bitpacking"))]
        let _ = row_validity;
        if data.data_size() < PARALLEL_MIN_BYTES as u64
            || !self.allows_chunked_candidates(has_compact)
        {
            return Ok(None);
        }
        let Some(params) = self.strategy.fixed_size_list_miniblock_params(self.field) else {
            return Ok(None);
        };
        let Some(values) = FixedSizeListValues::try_new(data)? else {
            return Ok(None);
        };
        if values.leaf_data_len() < PARALLEL_MIN_BYTES {
            return Ok(None);
        }
        let (_, context) = self.miniblock_context()?;
        let data_type = self.field.data_type();
        // Skip the default async BSS + LZ4 fan-out when ShiftedBitpacking
        // already saves >= 25% losslessly without general compression CPU
        // (e.g. widened f16/bf16 embeddings).
        #[cfg(feature = "bitpacking")]
        let skip_default_split = params.compression.is_none()
            && self.allows_shifted_bitpacking()
            && values
                .shifted_bitpacking(row_validity)?
                .is_some_and(|codec| codec.replaces_default_split());
        #[cfg(not(feature = "bitpacking"))]
        let skip_default_split = false;
        let mut codecs = values.miniblock_leaf_codecs(
            &data_type,
            has_half_float_leaf(self.field),
            &params,
            self.layouts.flat_is_chunked(),
            context,
            skip_default_split,
        )?;
        match (codecs.next(), codecs.next()) {
            (Some(ListLeafCodec::ByteStreamSplit(config)), None) => Ok(Some(config)),
            _ => Ok(None),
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
        let bitpack = cfg!(feature = "bitpacking")
            && self.strategy.default_integer_fsl_bitpacking(self.field);
        let allows_chunked = self.allows_chunked_candidates(compact.is_some());
        let leaf_params = if allows_chunked {
            self.strategy.fixed_size_list_miniblock_params(self.field)
        } else {
            None
        };
        if !bitpack && !self.allows_shifted_bitpacking() && leaf_params.is_none() {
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
        let (target, context) = self.miniblock_context()?;
        let num_items = data.num_values();
        #[cfg(feature = "bitpacking")]
        let skip_default_split = leaf_params
            .as_ref()
            .is_some_and(|p| p.compression.is_none())
            && self.allows_shifted_bitpacking()
            && values
                .shifted_bitpacking(row_validity)?
                .is_some_and(|codec| codec.replaces_default_split());
        #[cfg(not(feature = "bitpacking"))]
        let skip_default_split = false;
        let leaf = match leaf_params {
            Some(params) => {
                self.leaf_candidate(&values, &params, num_items, context, skip_default_split)?
            }
            None => None,
        };
        self.finish_try_encode(
            data,
            values,
            compact,
            row_validity,
            target,
            context,
            bitpack,
            allows_chunked,
            leaf,
        )
    }

    fn allows_shifted_bitpacking(&self) -> bool {
        cfg!(feature = "bitpacking") && self.strategy.allows_fsl_shifted_bitpacking(self.field)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_try_encode(
        &self,
        data: &DataBlock,
        values: FixedSizeListValues<'_>,
        compact: Option<&DataBlock>,
        row_validity: Option<&BooleanBuffer>,
        target: Option<u64>,
        context: MiniBlockCompressionContext,
        bitpack: bool,
        allows_chunked: bool,
        leaf: Option<CompressedLeafCandidate>,
    ) -> Result<Option<EncodedPage>> {
        #[cfg(not(feature = "bitpacking"))]
        let _ = (values, row_validity, target, bitpack, allows_chunked);
        let num_items = data.num_values();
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
        let mut shifted_leaf = None;
        #[cfg(feature = "bitpacking")]
        let shifted = self.allows_shifted_bitpacking();
        #[cfg(feature = "bitpacking")]
        let (inline, zipped, mut compact_values) = if bitpack || shifted {
            let inline = if allows_chunked {
                // Masked items still occupy packed positions, so both codecs pack
                // them as zero. Shifted bitpacking skips them when it scans.
                if shifted && let Some(codec) = values.shifted_bitpacking(row_validity)? {
                    values.clear_masked_values(row_validity)?;
                    shifted_leaf =
                        self.shifted_leaf_candidate(&values, codec, num_items, context)?;
                }
                if bitpack {
                    values.clear_masked_values(row_validity)?;
                    self.inline_candidate(&values, num_items, context)?
                } else {
                    None
                }
            } else {
                None
            };
            // An explicit target on a page that would use Flat mini-blocks keeps
            // their sizing contract, including errors when the target is too small.
            let allows_zip = !(matches!(self.layouts, FixedSizeListLayouts::Chunked)
                || (target.is_some() && self.layouts.flat_is_chunked()));
            let mut compact_values = None;
            let zipped = if allows_zip {
                // Chunked candidates cover all slots, while zipped rows may use
                // compact values that hold only the materialized rows.
                let zipped_values = match (allows_chunked, compact) {
                    (true, Some(compact)) => {
                        compact_values = FixedSizeListValues::try_new(compact)?;
                        compact_values.as_mut()
                    }
                    _ => Some(&mut values),
                };
                let mut plans = Vec::with_capacity(2);
                if let Some(zipped_values) = zipped_values {
                    if shifted
                        && let Some(codec) =
                            zipped_values.shifted_bitpacking(zipped_row_validity)?
                    {
                        plans.extend(zipped_values.shifted_zipped_plan(codec)?);
                    }
                    if bitpack {
                        plans.extend(zipped_values.zipped_plan(zipped_row_validity)?);
                    }
                }
                let mut best: Option<(ZippedListPlan, u64)> = None;
                for plan in plans {
                    let cost =
                        self.zipped_cost(zipped_rows, plan.row_bytes, plan.encoding.clone(), true)?;
                    if best.as_ref().is_none_or(|(_, best_cost)| cost < *best_cost) {
                        best = Some((plan, cost));
                    }
                }
                best
            } else {
                None
            };
            (inline, zipped, compact_values)
        } else {
            (None, None, None)
        };
        #[cfg(feature = "bitpacking")]
        let has_bitpacked = shifted_leaf.is_some() || inline.is_some() || zipped.is_some();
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
        #[cfg(feature = "bitpacking")]
        let mut leaf = leaf.filter(|candidate| candidate.beats_flat(flat_cost));
        #[cfg(not(feature = "bitpacking"))]
        let leaf = leaf.filter(|candidate| candidate.beats_flat(flat_cost));
        #[cfg(feature = "bitpacking")]
        if let Some(candidate) = shifted_leaf.filter(|candidate| candidate.beats_flat(flat_cost))
            && leaf.as_ref().is_none_or(|leaf| candidate.cost < leaf.cost)
        {
            leaf = Some(candidate);
        }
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
                    values.clear_masked_values(zipped_row_validity)?;
                    &mut values
                };
                let compressed = values.compress_zipped(&plan)?;
                return PrimitiveStructuralEncoder::finish_full_zip(
                    self.column_idx,
                    self.repdef,
                    PerValueDataBlock::Fixed(compressed),
                    plan.encoding,
                    self.num_items(zipped_rows),
                    zipped_rows,
                    self.row_number,
                    self.num_rows,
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
        skip_default_split: bool,
    ) -> Result<Option<CompressedLeafCandidate>> {
        let mut best: Option<CompressedLeafCandidate> = None;
        for codec in values.miniblock_leaf_codecs(
            &self.field.data_type(),
            has_half_float_leaf(self.field),
            params,
            self.layouts.flat_is_chunked(),
            context,
            skip_default_split,
        )? {
            let is_default_split =
                matches!(codec, ListLeafCodec::ByteStreamSplit(_)) && params.compression.is_none();
            // The default split is a fallback after RLE and ALP, not a competitor.
            if is_default_split && best.is_some() {
                break;
            }
            let mut context = context;
            while let Some((data, encoding)) = values.compress_miniblock_leaf(codec, context)? {
                match self.eval_leaf_candidate(
                    num_items,
                    data,
                    encoding,
                    context,
                    is_default_split,
                )? {
                    FslLeafEval::Selected(candidate) => {
                        if best.as_ref().is_none_or(|b| candidate.cost < b.cost) {
                            best = Some(*candidate);
                        }
                        break;
                    }
                    FslLeafEval::Retry { first_chunk_values } => {
                        if !context.reduce_fixed_width_chunk_limit(first_chunk_values) {
                            break;
                        }
                    }
                    FslLeafEval::Stop => break,
                }
            }
        }
        Ok(best)
    }

    /// A shifted bitpacking mini-block leaf whose chunks fit the levels.
    /// Masked items in `values` must already be cleared.
    #[cfg(feature = "bitpacking")]
    fn shifted_leaf_candidate(
        &self,
        values: &FixedSizeListValues<'_>,
        codec: ShiftedBitpacking,
        num_items: u64,
        mut context: MiniBlockCompressionContext,
    ) -> Result<Option<CompressedLeafCandidate>> {
        let codec = ListLeafCodec::Shifted(codec);
        while let Some((data, encoding)) = values.compress_miniblock_leaf(codec, context)? {
            match self.eval_leaf_candidate(num_items, data, encoding, context, false)? {
                FslLeafEval::Selected(candidate) => return Ok(Some(*candidate)),
                FslLeafEval::Retry { first_chunk_values } => {
                    if !context.reduce_fixed_width_chunk_limit(first_chunk_values) {
                        break;
                    }
                }
                FslLeafEval::Stop => break,
            }
        }
        Ok(None)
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
