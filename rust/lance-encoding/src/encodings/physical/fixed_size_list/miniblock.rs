// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Additional leaf codecs for planar fixed-size-list mini-blocks.

use arrow_schema::DataType;
use lance_core::{Error, Result};

use super::{FixedSizeListValues, validate_fixed_buffer};
use crate::compression::{rle_is_applicable, rle_payload_lower_bound};
use crate::compression_config::{AlpMode, BssMode, CompressionFieldParams};
use crate::data::FixedWidthDataBlock;
use crate::encodings::logical::primitive::miniblock::{
    MAX_MINIBLOCK_BYTES, MAX_MINIBLOCK_VALUES, MiniBlockCompressed, MiniBlockCompressionContext,
};
use crate::encodings::physical::alp::{AlpMiniBlockEncoder, alp_sample_applicable, should_use_alp};
use crate::encodings::physical::block::{
    CompressionConfig, CompressionScheme, GeneralBufferCompressor,
};
use crate::encodings::physical::byte_stream_split::{
    ByteStreamSplitEncoder, ListGeneralEncoder, bss_mode_applies_to, should_use_bss,
    should_use_half_float_bss,
};
use crate::encodings::physical::rle::{RleEncoder, select_run_length_width};
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::{
    bitpacking::ELEMS_PER_CHUNK, shifted_bitpacking::ShiftedBitpacking,
};
use crate::format::metadata::CompressiveEncoding;

#[derive(Clone, Copy)]
pub enum ListLeafCodec {
    Rle,
    Alp,
    /// General over split streams, or over Flat for single-byte items.
    General(CompressionConfig),
    /// Each chunk packs its flattened items as one sequence. The leaf must have
    /// its masked items cleared, and is never wrapped in General compression.
    #[cfg(feature = "bitpacking")]
    Shifted(ShiftedBitpacking),
}

/// Explicit list compression is shared by layout selection and direct mini-block writes.
pub(crate) fn explicit_list_compression(
    leaf: &FixedWidthDataBlock,
    is_half_float: bool,
    params: &CompressionFieldParams,
) -> Option<CompressionConfig> {
    if params.bss != Some(BssMode::On) || params.axis_delta.is_some() {
        return None;
    }
    let scheme = match params.compression.as_deref()? {
        "lz4" => CompressionScheme::Lz4,
        "zstd" => CompressionScheme::Zstd,
        _ => return None,
    };
    (leaf.bits_per_value == 8
        || should_use_bss(leaf, BssMode::On)
        || (is_half_float && should_use_half_float_bss(leaf, BssMode::On)))
    .then(|| CompressionConfig::new(scheme, params.compression_level))
}

/// Largest row that may use the default float split. Rows wider than 4 KiB use
/// two-row chunks, so at this cap a random read decodes up to 64 KiB for one row.
const DEFAULT_SPLIT_MAX_ROW_BYTES: u64 = 32 * 1024;
/// Smallest leaf payload that may use the default float split. Small pages keep
/// raw values, so short appends do not pay for a compression trial.
const DEFAULT_SPLIT_MIN_PAGE_BYTES: usize = 64 * 1024;
/// The default float split is only tried when the probed chunks compress to at
/// most this percentage of their raw size.
const DEFAULT_SPLIT_MAX_PROBE_PERCENT: usize = 80;

impl FixedSizeListValues<'_> {
    /// Leaf codecs to try for this page.
    ///
    /// `is_half_float` marks `Float16` and `lance.bfloat16` leaves, the only
    /// 16-bit values that may be split. With an explicit `lz4` or `zstd`
    /// scheme, General wraps ByteStreamSplit or a single flat byte stream.
    /// Otherwise RLE and ALP come first when their estimates apply. For a
    /// float leaf whose BSS mode is not off
    /// (unless `skip_default_split` is set, e.g. when ShiftedBitpacking already
    /// gives strong lossless savings without general compression),
    /// ByteStreamSplit + LZ4 follows as the default split if
    /// [`Self::probe_default_split`] finds it worthwhile. The caller tries the
    /// default split only when no earlier codec produced a candidate.
    pub(crate) fn miniblock_leaf_codecs(
        &self,
        data_type: &DataType,
        is_half_float: bool,
        params: &CompressionFieldParams,
        flat_is_chunked: bool,
        context: MiniBlockCompressionContext,
        skip_default_split: bool,
    ) -> Result<impl Iterator<Item = ListLeafCodec> + use<>> {
        let mut leaf_type = data_type;
        while let DataType::FixedSizeList(child, _) = leaf_type {
            leaf_type = child.data_type();
        }
        let candidates = if params.bss == Some(BssMode::On) && params.compression.is_some() {
            let config = explicit_list_compression(&self.leaf, is_half_float, params);
            [config.map(ListLeafCodec::General), None, None]
        } else if let Some(scheme) = &params.compression {
            // Wide integer tensors may already use per-row General or AxisDelta.
            // Leave that decision with the per-value encoder.
            let mode = params.bss.unwrap_or(BssMode::Auto);
            let bss = (flat_is_chunked || !leaf_type.is_integer())
                && ((bss_mode_applies_to(mode, leaf_type) && should_use_bss(&self.leaf, mode))
                    || (is_half_float && should_use_half_float_bss(&self.leaf, mode)));
            let config = scheme
                .parse()
                .ok()
                .filter(|_| bss)
                .map(|scheme| CompressionConfig::new(scheme, params.compression_level));
            [config.map(ListLeafCodec::General), None, None]
        } else {
            let is_float = matches!(leaf_type, DataType::Float32 | DataType::Float64);
            let split_allowed = cfg!(feature = "lz4")
                && !skip_default_split
                && is_float
                && params.bss != Some(BssMode::Off)
                && self.fits_default_split();
            let split = if split_allowed {
                self.probe_default_split(context)?
            } else {
                None
            };
            let alp_mode = params.alp.unwrap_or(AlpMode::Auto);
            let mut alp =
                cfg!(feature = "bitpacking") && is_float && should_use_alp(&self.leaf, alp_mode);
            // The entropy gate also admits widened f16/bf16 values, which ALP then
            // rejects for the whole page. When the split already pays off, keep ALP
            // only if its own sample estimate wins, so such pages offer the split
            // alone and can take the parallel path.
            if alp && split.is_some() && alp_mode == AlpMode::Auto {
                alp = alp_sample_applicable(&self.leaf, self.shape.dimension() as usize);
            }
            let rle = !(alp && alp_mode == AlpMode::On)
                && rle_is_applicable(&self.leaf, params)
                    .is_some_and(|raw| rle_payload_lower_bound(&self.leaf) < raw);
            [
                rle.then_some(ListLeafCodec::Rle),
                alp.then_some(ListLeafCodec::Alp),
                split.map(ListLeafCodec::General),
            ]
        };
        Ok(candidates.into_iter().flatten())
    }

    fn fits_default_split(&self) -> bool {
        let row_bytes = self.shape.dimension() * (self.leaf.bits_per_value / 8);
        row_bytes <= DEFAULT_SPLIT_MAX_ROW_BYTES
            && self.leaf.data.len() >= DEFAULT_SPLIT_MIN_PAGE_BYTES
    }

    /// Compress a few planned chunks with ByteStreamSplit + LZ4 and return the
    /// config when they shrink by at least 20%. The probe reads at most 32 KiB,
    /// which separates low-precision or structured floats from full-precision
    /// noise without compressing the page.
    fn probe_default_split(
        &self,
        context: MiniBlockCompressionContext,
    ) -> Result<Option<CompressionConfig>> {
        let config = CompressionConfig::new(CompressionScheme::Lz4, None);
        let Some((rows, dimension)) =
            self.plan_miniblock_leaf_rows(ListLeafCodec::General(config), context)?
        else {
            return Ok(None);
        };
        let compressor = GeneralBufferCompressor::get_compressor(config)?;
        let (raw_bytes, compressed_bytes) =
            ByteStreamSplitEncoder::new(self.leaf.bits_per_value as usize)
                .probe_rows_with_general(&self.leaf, rows, dimension, compressor.as_ref())?;
        let worthwhile =
            raw_bytes > 0 && compressed_bytes * 100 <= raw_bytes * DEFAULT_SPLIT_MAX_PROBE_PERCENT;
        Ok(worthwhile.then_some(config))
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
            ListLeafCodec::General(_) => 1,
            #[cfg(feature = "bitpacking")]
            ListLeafCodec::Shifted(_) => 1,
        };
        let bytes_per_row = dimension * (self.leaf.bits_per_value / 8);
        // Shifted bitpacking sizes chunks by its exact payload. The other codecs
        // bound their payloads by the raw leaf size.
        let leaf_bytes = |rows: u64| match codec {
            #[cfg(feature = "bitpacking")]
            ListLeafCodec::Shifted(shifted) => shifted
                .packed_bytes(rows.saturating_mul(dimension))
                .unwrap_or(u64::MAX),
            _ => rows.saturating_mul(bytes_per_row),
        };
        let raw_bytes = |rows: u64| {
            self.validity_bytes(rows)
                .fold(leaf_bytes(rows), u64::saturating_add)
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
                    // Keep at least one full FastLanes block in each chunk, since
                    // the remainder of a chunk is packed one window at a time.
                    #[cfg(feature = "bitpacking")]
                    ListLeafCodec::Shifted(_) => (MAX_MINIBLOCK_BYTES / raw_bytes(1).max(1))
                        .max(ELEMS_PER_CHUNK.div_ceil(dimension)),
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
            ListLeafCodec::General(config) => {
                ListGeneralEncoder::new(self.leaf.bits_per_value as usize)
                    .compress_rows_with_general(&self.leaf, rows, dimension, config)?
            }
            #[cfg(feature = "bitpacking")]
            ListLeafCodec::Shifted(shifted) => Some((
                shifted.compress_rows(&self.leaf, rows, dimension)?,
                shifted.encoding(),
            )),
        };
        let Some((compressed, leaf)) = encoded else {
            return Ok(None);
        };
        self.finish_miniblock_leaf(compressed, leaf).map(Some)
    }
}
