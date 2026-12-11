// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Additional leaf codecs for planar fixed-size-list mini-blocks.

use arrow_schema::DataType;
use lance_core::{Error, Result};

use super::{FixedSizeListValues, validate_fixed_buffer};
use crate::compression::{rle_is_applicable, rle_payload_lower_bound};
use crate::compression_config::{AlpMode, BssMode, CompressionFieldParams};
use crate::encodings::logical::primitive::miniblock::{
    MAX_MINIBLOCK_BYTES, MAX_MINIBLOCK_VALUES, MiniBlockCompressed, MiniBlockCompressionContext,
};
use crate::encodings::physical::alp::{AlpMiniBlockEncoder, should_use_alp};
use crate::encodings::physical::block::CompressionConfig;
use crate::encodings::physical::byte_stream_split::{ByteStreamSplitEncoder, should_use_bss};
use crate::encodings::physical::rle::{RleEncoder, select_run_length_width};
use crate::format::metadata::CompressiveEncoding;

#[derive(Clone, Copy)]
pub enum ListLeafCodec {
    Rle,
    Alp,
    ByteStreamSplit(CompressionConfig),
}

impl FixedSizeListValues<'_> {
    pub(crate) fn miniblock_leaf_codecs(
        &self,
        data_type: &DataType,
        params: &CompressionFieldParams,
        flat_is_chunked: bool,
    ) -> impl Iterator<Item = ListLeafCodec> {
        let mut leaf_type = data_type;
        while let DataType::FixedSizeList(child, _) = leaf_type {
            leaf_type = child.data_type();
        }
        let candidates = if let Some(scheme) = &params.compression {
            // Wide integer tensors may already use per-row General or AxisDelta.
            // Leave that decision with the per-value encoder.
            let bss = (flat_is_chunked || !leaf_type.is_integer())
                && should_use_bss(&self.leaf, params.bss.unwrap_or(BssMode::Auto));
            let config = scheme
                .parse()
                .ok()
                .filter(|_| bss)
                .map(|scheme| CompressionConfig::new(scheme, params.compression_level));
            [config.map(ListLeafCodec::ByteStreamSplit), None]
        } else {
            let alp_mode = params.alp.unwrap_or(AlpMode::Auto);
            let alp = cfg!(feature = "bitpacking")
                && matches!(leaf_type, DataType::Float32 | DataType::Float64)
                && should_use_alp(&self.leaf, alp_mode);
            let rle = !(alp && alp_mode == AlpMode::On)
                && rle_is_applicable(&self.leaf, params)
                    .is_some_and(|raw| rle_payload_lower_bound(&self.leaf) < raw);
            [
                rle.then_some(ListLeafCodec::Rle),
                alp.then_some(ListLeafCodec::Alp),
            ]
        };
        candidates.into_iter().flatten()
    }

    pub(crate) fn plan_miniblock_leaf_rows(
        &self,
        codec: ListLeafCodec,
        context: MiniBlockCompressionContext,
    ) -> Result<Option<(usize, usize)>> {
        validate_fixed_buffer(
            &self.leaf.data,
            self.leaf.num_values,
            self.leaf.bits_per_value,
        )?;
        let dimension = self.shape.dimension();
        let leaf_buffers = match codec {
            ListLeafCodec::Alp => 4,
            ListLeafCodec::Rle => 2,
            ListLeafCodec::ByteStreamSplit(_) => 1,
        };
        let bytes_per_row = dimension * (self.leaf.bits_per_value / 8);
        let raw_bytes = |rows: u64| {
            self.validity_bytes(rows)
                .fold(rows.saturating_mul(bytes_per_row), u64::saturating_add)
        };
        let rows_per_chunk = match context.fixed_width_values_per_chunk(
            self.num_rows,
            1,
            self.validity.len() as u64 + leaf_buffers,
            raw_bytes,
        ) {
            Ok(Some(rows)) => rows.min(self.num_rows),
            Ok(None) => {
                let default_rows = match codec {
                    ListLeafCodec::Alp => AlpMiniBlockEncoder::VALUES_PER_CHUNK / dimension,
                    _ => MAX_MINIBLOCK_BYTES / raw_bytes(1),
                };
                let limit = default_rows.max(2).min(*MAX_MINIBLOCK_VALUES);
                (1 << limit.ilog2()).min(self.num_rows)
            }
            Err(Error::InvalidInput { .. }) => return Ok(None),
            Err(error) => return Err(error),
        };
        if (rows_per_chunk < 2 && rows_per_chunk < self.num_rows)
            || (matches!(codec, ListLeafCodec::Alp)
                && rows_per_chunk > AlpMiniBlockEncoder::MAX_LIST_CHUNK_ITEMS / dimension)
        {
            return Ok(None);
        }
        Ok(Some((rows_per_chunk as usize, dimension as usize)))
    }

    pub(crate) fn finish_miniblock_leaf(
        &self,
        mut compressed: MiniBlockCompressed,
        leaf: CompressiveEncoding,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        debug_assert_eq!(compressed.num_values, self.num_rows);
        if !self.validity.is_empty() {
            let mut validity = self.compress_validity(&compressed.chunks);
            let mut row_offset = 0;
            for chunk in &mut compressed.chunks {
                let rows = chunk.num_values(row_offset, self.num_rows);
                let sizes = self
                    .validity_bytes(rows)
                    .map(u32::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|_| Error::invalid_input("FSL validity buffer exceeds u32 bytes"))?;
                chunk.buffer_sizes.splice(..0, sizes);
                row_offset += rows;
            }
            validity.extend(compressed.data);
            compressed.data = validity;
        }
        Ok((compressed, self.encoding(leaf)))
    }

    pub(crate) fn compress_miniblock_leaf(
        &self,
        codec: ListLeafCodec,
        context: MiniBlockCompressionContext,
    ) -> Result<Option<(MiniBlockCompressed, CompressiveEncoding)>> {
        let Some((rows, dimension)) = self.plan_miniblock_leaf_rows(codec, context)? else {
            return Ok(None);
        };
        let encoded = match codec {
            ListLeafCodec::Alp => AlpMiniBlockEncoder::new(self.leaf.bits_per_value)
                .try_compress_rows(&self.leaf, rows, dimension)?,
            ListLeafCodec::Rle => {
                let (width, _) = select_run_length_width(
                    &self.leaf.data,
                    self.leaf.num_values,
                    self.leaf.bits_per_value,
                    Some((rows * dimension) as u64),
                )?;
                Some(
                    RleEncoder::with_run_length_width(width)
                        .compress_rows(&self.leaf, rows, dimension)?,
                )
            }
            ListLeafCodec::ByteStreamSplit(config) => {
                ByteStreamSplitEncoder::new(self.leaf.bits_per_value as usize)
                    .compress_rows_with_general(&self.leaf, rows, dimension, config)?
            }
        };
        let Some((compressed, leaf)) = encoded else {
            return Ok(None);
        };
        self.finish_miniblock_leaf(compressed, leaf).map(Some)
    }
}
