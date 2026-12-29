// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compression traits and definitions for Lance 2.1
//!
//! In 2.1 the first step of encoding is structural encoding, where we shred inputs into
//! leaf arrays and take care of the validity / offsets structure.  Then we pick a structural
//! encoding (mini-block or full-zip) and then we compress the data.
//!
//! This module defines the traits for the compression step.  Each structural encoding has its
//! own compression strategy.
//!
//! Miniblock compression is a block based approach for small data.  Since we introduce some read
//! amplification and decompress entire blocks we are able to use opaque compression.
//!
//! Fullzip compression is a per-value approach where we require that values are transparently
//! compressed so that we can locate them later.

mod planar;

pub use planar::PlanarDecompressionStrategy;

use crate::encodings::physical::axis_delta::AxisDeltaDecompressor;
pub use crate::encodings::physical::axis_delta::try_tensor_per_value;
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::bitpacking::{
    ELEMS_PER_CHUNK, InlineBitpacking, OutOfLineBitpacking,
};
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::integer_bitpacking::{
    IntegerMiniBlockCompressor, IntegerMiniBlockDecompressor, physical_width,
};
#[cfg(feature = "pcodec")]
use crate::encodings::physical::pcodec::{PcodecMiniBlockDecompressor, PcodecMiniBlockEncoder};
use crate::{
    buffer::LanceBuffer,
    compression_config::{AlpMode, BssMode, CompressionFieldParams},
    constants::{
        ALP_META_KEY, BSS_META_KEY, COMPRESSION_LEVEL_META_KEY, COMPRESSION_META_KEY,
        PCODEC_COMPRESSION, RLE_THRESHOLD_META_KEY,
    },
    data::{
        DataBlock, DataBlockBuilder, FixedSizeListBlock, FixedWidthDataBlock, VariableWidthBlock,
    },
    encodings::{
        logical::primitive::{
            fullzip::PerValueCompressor,
            miniblock::{
                MAX_MINIBLOCK_VALUES, MiniBlockCompressed, MiniBlockCompressionContext,
                MiniBlockCompressor,
            },
        },
        physical::{
            alp::{AlpMiniBlockDecompressor, AlpMiniBlockEncoder, should_use_alp},
            binary::{
                BinaryBlockDecompressor, BinaryMiniBlockDecompressor, BinaryMiniBlockEncoder,
                VariableDecoder, VariableEncoder,
            },
            block::{
                CompressedBufferEncoder, CompressionConfig, CompressionScheme,
                GeneralBlockDecompressor,
            },
            byte_stream_split::{
                ByteStreamSplitDecompressor, ByteStreamSplitEncoder, bss_mode_applies_to,
                should_use_bss, should_use_half_float_bss,
            },
            constant::{ConstantBlockDecompressor, ConstantDecompressor},
            delta::DeltaDecompressor,
            dictionary::BlockDictionaryDecompressor,
            fsst::{
                FsstBlockEncoder, FsstMiniBlockDecompressor, FsstMiniBlockEncoder,
                FsstPerValueDecompressor, FsstPerValueEncoder, fsst_beats_per_value_compression,
            },
            general::{
                FixedWidthGeneralBlockDecompressor, FixedWidthGeneralPerValueDecompressor,
                GeneralBlockCompressor, GeneralMiniBlockCompressor, GeneralMiniBlockDecompressor,
            },
            packed::{
                PackedStructFixedPerValueDecompressor, PackedStructFixedPerValueEncoder,
                PackedStructFixedWidthMiniBlockDecompressor,
                PackedStructFixedWidthMiniBlockEncoder, PackedStructVariablePerValueDecompressor,
                PackedStructVariablePerValueEncoder, VariablePackedStructFieldDecoder,
                VariablePackedStructFieldKind,
            },
            range::RangeDecompressor,
            rle::{
                BlockRleDecompressor, BlockRleRunCount, RleChildDecompressor, RleDecompressor,
                RleEncoder, RunLengthWidth, rle_encoded_size, rle_encoded_size_from_entries,
                select_miniblock_run_length_width, select_run_length_width,
            },
            value::{PlanarFixedSizeListEncoder, ValueDecompressor, ValueEncoder},
        },
    },
    format::metadata::{CompressiveEncoding, compressive_encoding::Compression},
    statistics::{GetStat, Stat},
};

use arrow_array::{cast::AsArray, types::UInt64Type};
use arrow_schema::DataType;
use fsst::fsst::{FSST_LEAST_INPUT_MAX_LENGTH, FSST_LEAST_INPUT_SIZE};
use lance_arrow::bfloat16::{BFLOAT16_EXT_NAME, is_bfloat16_field};
use lance_core::{Error, Result, datatypes::Field, error::LanceOptionExt};
use std::{ops::Range, str::FromStr, sync::Arc};

/// Default threshold for RLE compression selection when the user explicitly provides a threshold.
///
/// If no threshold is provided, we use a size model instead of a fixed run ratio.
/// This preserves existing behavior for users relying on the default, while making
/// the default selection more type-aware.
const DEFAULT_RLE_COMPRESSION_THRESHOLD: f64 = 0.5;

// Minimum block size (32kb) to trigger general block compression
const MIN_BLOCK_SIZE_FOR_GENERAL_COMPRESSION: u64 = 32 * 1024;
pub(crate) const PER_VALUE_COMPRESSION_MIN_VALUE_BYTES: u64 = 32 * 1024;
/// Values sampled before choosing default per-value compression.
const PER_VALUE_PROBE_SAMPLES: usize = 4;
/// Bytes compressed from each sampled value, so a probe costs at most 256 KiB of input.
const PER_VALUE_PROBE_MAX_VALUE_BYTES: usize = 64 * 1024;
/// Default per-value compression must shrink the sampled bytes by at least this percentage.
const PER_VALUE_PROBE_MIN_SAVINGS_PERCENT: usize = 15;
/// Longest text value for which FSST may replace a requested per-value codec.
/// Longer values hold enough repetition for a general codec on its own.
const FSST_PREFERRED_MAX_VALUE_BYTES: u64 = 4 * 1024;
const RLE_BLOCK_HEADER_BYTES: u128 = std::mem::size_of::<u64>() as u128;

/// Trait for compression algorithms that compress an entire block of data into one opaque
/// and self-described chunk.
///
/// This is actually a _third_ compression strategy used in a few corner cases today (TODO: remove?)
///
/// This is the most general type of compression.  There are no constraints on the method
/// of compression it is assumed that the entire block of data will be present at decompression.
///
/// This is the least appropriate strategy for random access because we must load the entire
/// block to access any single value.  This should only be used for cases where random access is never
/// required (e.g. when encoding metadata buffers like a dictionary or for encoding rep/def
/// mini-block chunks)
pub trait BlockCompressor: std::fmt::Debug + Send + Sync {
    /// Compress the data into zero or one buffers and describe the codec used.
    ///
    /// `None` represents a metadata-only codec. `Some` represents a physical
    /// payload, including a zero-byte payload.
    fn compress(&self, data: DataBlock) -> Result<(Option<LanceBuffer>, CompressiveEncoding)>;
}

/// A trait to pick which compression to use for given data
///
/// There are several different kinds of compression.
///
/// - Block compression is the most generic, but most difficult to use efficiently
/// - Per-value compression results in either a fixed width data block or a variable
///   width data block.  In other words, there is some number of bits per value.
///   In addition, each value should be independently decompressible.
/// - Mini-block compression results in a small block of opaque data for chunks
///   of rows.  Each block is somewhere between 0 and 16KiB in size.  This is
///   used for narrow data types (both fixed and variable length) where we can
///   fit many values into an 16KiB block.
pub trait CompressionStrategy: Send + Sync + std::fmt::Debug {
    /// Whether to try building a page dictionary from the input values.
    fn allows_dictionary(&self) -> bool {
        true
    }

    /// Create a block compressor for the given data.
    fn create_block_compressor(
        &self,
        field: &Field,
        data: &DataBlock,
    ) -> Result<Box<dyn BlockCompressor>>;

    /// Create a per-value compressor for the given data
    fn create_per_value(
        &self,
        field: &Field,
        data: &DataBlock,
    ) -> Result<Box<dyn PerValueCompressor>>;

    /// Resolve and validate the byte target for mini-block chunks of this field.
    /// `None` leaves the chunk size to the selected codec.
    fn minichunk_size(&self, _field: &Field) -> Result<Option<u64>> {
        Ok(None)
    }

    /// Create a mini-block compressor for the given data
    fn create_miniblock_compressor(
        &self,
        field: &Field,
        data: &DataBlock,
    ) -> Result<Box<dyn MiniBlockCompressor>>;

    /// Select a codec for indices into a page dictionary. The default uses the
    /// ordinary value policy; implementations can account for dictionary lookup
    /// already adding a decode stage.
    fn create_dictionary_index_compressor(
        &self,
        field: &Field,
        data: &DataBlock,
    ) -> Result<Box<dyn MiniBlockCompressor>> {
        self.create_miniblock_compressor(field, data)
    }

    /// Whether planar pages may consider integer bitpacking for fixed-size lists.
    /// The default is disabled. An overriding strategy should defer to explicit codecs.
    fn default_integer_fsl_bitpacking(&self, _field: &Field) -> bool {
        false
    }

    /// Whether planar pages may consider shifted bitpacking for fixed-size-list leaves.
    /// The default is disabled because only unstable Lance 2.3 readers decode it.
    /// The codec cannot be wrapped in General compression, so an overriding strategy
    /// should only allow it for fields without explicit compression.
    fn allows_fsl_shifted_bitpacking(&self, _field: &Field) -> bool {
        false
    }

    /// Parameters for selecting additional fixed-size-list mini-block leaf codecs.
    /// `None` leaves the page to its existing layout and codec selection.
    fn fixed_size_list_miniblock_params(&self, _field: &Field) -> Option<CompressionFieldParams> {
        None
    }

    /// Whether a full-zip page may store the boolean items of a fixed-size list
    /// as one byte each.
    ///
    /// Released 2.1 and 2.2 readers expect those items bit-packed and return
    /// wrong values for byte-wide ones without an error, so only strategies for
    /// file versions after 2.2 allow it.
    fn allows_byte_wide_fsl_booleans(&self) -> bool {
        false
    }

    /// Whether a full-zip page may store a packed struct that has only
    /// fixed-width children.
    ///
    /// Lance 2.1 and 2.2 define that layout only for mini-block pages. Strategies
    /// for those versions keep the default, which writes wide packed structs as
    /// mini-blocks as long as a chunk can hold their rows.
    fn allows_fixed_packed_struct_full_zip(&self) -> bool {
        false
    }
}

pub(crate) fn compress_required_block(
    strategy: &dyn CompressionStrategy,
    field: &Field,
    data: DataBlock,
) -> Result<(LanceBuffer, CompressiveEncoding)> {
    let compressor = strategy.create_block_compressor(field, &data)?;
    let (payload, encoding) = compressor.compress(data)?;
    let payload = payload.ok_or_else(|| {
        Error::internal("Required block compressor selected a metadata-only codec".to_string())
    })?;
    Ok((payload, encoding))
}

fn try_bss_for_mini_block(
    data: &FixedWidthDataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    // BSS requires general compression to be effective
    // If compression is not set or explicitly disabled, skip BSS
    if params.compression.is_none() || params.compression.as_deref() == Some("none") {
        return None;
    }

    let mode = params.bss.unwrap_or(BssMode::Auto);
    // should_use_bss already checks for supported bit widths (32/64)
    if should_use_bss(data, mode) {
        return Some(Box::new(ByteStreamSplitEncoder::new(
            data.bits_per_value as usize,
        )));
    }
    None
}

#[derive(Debug)]
struct AlpWithFallbackCompressor {
    alp: AlpMiniBlockEncoder,
    fallback: Box<dyn MiniBlockCompressor>,
    compare_fallback: bool,
}

impl AlpWithFallbackCompressor {
    fn total_cost(compressed: &MiniBlockCompressed) -> usize {
        let payload: usize = compressed.data.iter().map(|b| b.len()).sum();
        payload.saturating_add(compressed.chunks.len().saturating_mul(8))
    }
}

impl MiniBlockCompressor for AlpWithFallbackCompressor {
    fn compress(
        &self,
        context: MiniBlockCompressionContext,
        page: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        let DataBlock::FixedWidth(data) = page else {
            return Err(Error::invalid_input(
                "ALP encoding only supports FixedWidth data blocks",
            ));
        };
        if data.num_values == 0 {
            return self.alp.compress(context, DataBlock::FixedWidth(data));
        }
        let Some(alp_encoded) =
            self.alp
                .try_compress_rows(&data, AlpMiniBlockEncoder::VALUES_PER_CHUNK as usize, 1)?
        else {
            return self.fallback.compress(context, DataBlock::FixedWidth(data));
        };
        if self.compare_fallback {
            let fallback_encoded = self
                .fallback
                .compress(context, DataBlock::FixedWidth(data))?;
            if Self::total_cost(&fallback_encoded.0) < Self::total_cost(&alp_encoded.0) {
                return Ok(fallback_encoded);
            }
        }
        Ok(alp_encoded)
    }
}

fn try_alp_for_mini_block(
    field: &Field,
    data: &FixedWidthDataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    // Auto is the default: the entropy pre-gate rejects incompressible pages
    // before the candidate scan, and the page-level fallback already guarantees
    // ALP never enlarges data. Only v2.3 writers call this path.
    let mode = params.alp.unwrap_or(AlpMode::Auto);
    // ALP packets and inline bitpacking both use 1024-value groups. An
    // explicitly selected ALP codec keeps that framing. Automatic ALP
    // yields to a different requested General compression unit, or to
    // an explicit BSS request paired with that byte target.
    if mode == AlpMode::Auto
        && let Some(target) = explicit_general_chunk_target(params)
        && (params.bss == Some(BssMode::On)
            || general_chunk_target_conflicts(data, target, AlpMiniBlockEncoder::VALUES_PER_CHUNK))
    {
        return None;
    }
    if !should_use_alp(data, mode) {
        return None;
    }
    let alp = match (field.data_type(), data.bits_per_value) {
        (DataType::Float32, 32) => AlpMiniBlockEncoder::new(32),
        (DataType::Float64, 64) => AlpMiniBlockEncoder::new(64),
        _ => return None,
    };

    if mode == AlpMode::Auto
        && params.bss != Some(BssMode::On)
        && let Some((rle_compressor, rle_bytes)) =
            try_child_rle_for_mini_block_with_estimate(data, params)
    {
        // Non-constant 1024-value ALP chunks require >= 1 bit/value plus packet headers,
        // and constant 1024-value chunks use U16 RLE (6-10B) < ALP packet header (12-20B).
        // When RLE is already < 1 bit/value on a full chunk+, skip the ALP scan outright.
        if data.num_values >= AlpMiniBlockEncoder::VALUES_PER_CHUNK
            && rle_bytes < (data.num_values as u128) / 8
        {
            return Some(rle_compressor);
        }
        return Some(Box::new(AlpWithFallbackCompressor {
            alp,
            fallback: rle_compressor,
            compare_fallback: true,
        }));
    }

    let fallback = try_bss_for_mini_block(data, params)
        .or_else(|| try_child_rle_for_mini_block(data, params))
        .or_else(|| {
            try_bitpack_for_mini_block_with_target(
                &DataBlock::FixedWidth(data.clone()),
                params,
                BitpackWidths::WithU128,
            )
        })
        .unwrap_or_else(|| Box::new(ValueEncoder::default()));
    Some(Box::new(AlpWithFallbackCompressor {
        alp,
        fallback,
        compare_fallback: false,
    }))
}

pub(crate) fn rle_is_applicable(
    data: &FixedWidthDataBlock,
    params: &CompressionFieldParams,
) -> Option<u128> {
    let bits = data.bits_per_value;
    if !matches!(bits, 8 | 16 | 32 | 64) {
        return None;
    }

    let type_size = bits / 8;
    let run_count = data.expect_single_stat::<UInt64Type>(Stat::RunCount);
    let threshold = params
        .rle_threshold
        .unwrap_or(DEFAULT_RLE_COMPRESSION_THRESHOLD);

    // If the user explicitly provided a threshold then honor it as an additional guard.
    // A lower threshold makes RLE harder to trigger and can be used to avoid CPU overhead.
    let passes_threshold = match params.rle_threshold {
        Some(_) => (run_count as f64) < (data.num_values as f64) * threshold,
        None => true,
    };

    if !passes_threshold {
        return None;
    }

    Some((data.num_values as u128) * (type_size as u128))
}

/// Lower bound for RLE with flat children. Each run stores at least one
/// full-width value and one length byte.
pub(crate) fn rle_payload_lower_bound(data: &FixedWidthDataBlock) -> u128 {
    let run_count = data.expect_single_stat::<UInt64Type>(Stat::RunCount);
    rle_encoded_size_from_entries(run_count, data.bits_per_value, RunLengthWidth::U8)
}

/// Upper bound on the `U8` RLE payload derived purely from `(num_values, RunCount)`.
///
/// Across `R` runs summing to `N` values (`N - R` intra-run steps), at most
/// `(N - R) / M` steps cross a segment boundary of size `M`, and at most
/// `(N - R) / 255` steps cross a `u8::MAX` run-length split (segment resets can
/// only delay a 255-step rollover). When even this worst-case entry count beats
/// raw and bitpacking, we can select `U8` RLE without scanning the page again.
fn rle_u8_payload_upper_bound(
    data: &FixedWidthDataBlock,
    max_segment_values: Option<u64>,
) -> Option<u128> {
    let type_size = (data.bits_per_value / 8) as usize;
    let expected_bytes = usize::try_from(data.num_values)
        .ok()?
        .checked_mul(type_size)?;
    if data.data.len() != expected_bytes {
        return None;
    }
    let run_count = data.expect_single_stat::<UInt64Type>(Stat::RunCount);
    if run_count == 0 || data.num_values < run_count {
        return None;
    }
    let extra_values = data.num_values - run_count;
    let max_entries = run_count
        .saturating_add(extra_values / (u8::MAX as u64))
        .saturating_add(max_segment_values.map_or(0, |seg| extra_values / seg.max(1)));
    Some(rle_encoded_size_from_entries(
        max_entries,
        data.bits_per_value,
        RunLengthWidth::U8,
    ))
}

fn rle_beats_raw_and_bitpacking(
    data: &FixedWidthDataBlock,
    encoded_bytes: u128,
    raw_bytes: u128,
) -> bool {
    if encoded_bytes >= raw_bytes {
        return false;
    }

    #[cfg(feature = "bitpacking")]
    {
        if let Some(bitpack_bytes) =
            estimate_inline_bitpacking_bytes(data, BitpackWidths::Narrow).map(u128::from)
            && bitpack_bytes < encoded_bytes
        {
            return false;
        }
    }
    true
}

fn try_fixed_u8_rle_for_mini_block(
    data: &FixedWidthDataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    let raw_bytes = rle_is_applicable(data, params)?;
    // Skip the value scan when even the lower bound cannot win.
    if !rle_beats_raw_and_bitpacking(data, rle_payload_lower_bound(data), raw_bytes) {
        return None;
    }
    if let Some(upper_bound) = rle_u8_payload_upper_bound(data, Some(*MAX_MINIBLOCK_VALUES))
        && rle_beats_raw_and_bitpacking(data, upper_bound, raw_bytes)
    {
        return Some(Box::new(RleEncoder::with_run_length_width(
            RunLengthWidth::U8,
        )));
    }
    let rle_bytes = estimate_rle_size_for_width_from_data(
        data,
        Some(*MAX_MINIBLOCK_VALUES),
        RunLengthWidth::U8,
    )
    .ok()?;
    rle_beats_raw_and_bitpacking(data, rle_bytes, raw_bytes)
        .then(|| Box::new(RleEncoder::with_run_length_width(RunLengthWidth::U8)) as _)
}

fn try_child_rle_for_mini_block(
    data: &FixedWidthDataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    try_child_rle_for_mini_block_with_estimate(data, params).map(|(compressor, _)| compressor)
}

fn try_child_rle_for_mini_block_with_estimate(
    data: &FixedWidthDataBlock,
    params: &CompressionFieldParams,
) -> Option<(Box<dyn MiniBlockCompressor>, u128)> {
    let raw_bytes = rle_is_applicable(data, params)?;
    let child_compression = rle_child_compression_config(params);
    if child_compression.is_none() {
        #[cfg(feature = "bitpacking")]
        let lower_bound = RleEncoder::bitpacked_payload_lower_bound(data);
        #[cfg(not(feature = "bitpacking"))]
        let lower_bound = rle_payload_lower_bound(data);
        if !rle_beats_raw_and_bitpacking(data, lower_bound, raw_bytes) {
            return None;
        }
    }
    // Plain u8 runs retain full blocks. Composite RLE uses smaller blocks to
    // bound child materialization during random reads; estimate both in one pass.
    let (run_length_width, estimated_bytes, max_values) = select_miniblock_run_length_width(
        data,
        *MAX_MINIBLOCK_VALUES,
        (*MAX_MINIBLOCK_VALUES).min(2048),
    )
    .ok()?;
    let encoder = RleEncoder::with_child_encoding(
        run_length_width,
        child_compression,
        child_compression,
        true,
    )
    .with_max_miniblock_values(max_values as usize);
    if params.rle_threshold.is_none()
        && let Some(target) = explicit_general_chunk_target(params)
        && data.expect_single_stat::<UInt64Type>(Stat::RunCount) == data.num_values
        && general_chunk_target_values(data, target)
            .is_none_or(|values| !encoder.singleton_chunks_match(data, values))
    {
        // A singleton run adds a length entry to every value. Give General
        // the requested chunk boundaries when RLE would change them.
        return None;
    }

    #[cfg(feature = "bitpacking")]
    let bitpack_bytes =
        estimate_inline_bitpacking_bytes(data, BitpackWidths::Narrow).map(u128::from);
    #[cfg(not(feature = "bitpacking"))]
    let bitpack_bytes = None::<u128>;

    let should_measure_children = (child_compression.is_some() || cfg!(feature = "bitpacking"))
        && (estimated_bytes >= raw_bytes
            || bitpack_bytes.is_some_and(|bytes| bytes < estimated_bytes));
    let selected_bytes = if should_measure_children {
        encoder.estimated_payload_size(data).ok()?
    } else {
        estimated_bytes
    };

    rle_beats_raw_and_bitpacking(data, selected_bytes, raw_bytes).then(|| {
        (
            Box::new(encoder) as Box<dyn MiniBlockCompressor>,
            selected_bytes,
        )
    })
}

fn rle_child_compression_config(params: &CompressionFieldParams) -> Option<CompressionConfig> {
    let raw = params.compression.as_deref()?;
    if matches!(raw, "none" | "fsst") {
        return None;
    }
    let scheme = CompressionScheme::from_str(raw).ok()?;
    Some(CompressionConfig::new(scheme, params.compression_level))
}

fn try_rle_for_block_with_width(
    data: &FixedWidthDataBlock,
    params: &CompressionFieldParams,
    estimate: impl FnOnce() -> Result<(RunLengthWidth, u128)>,
) -> Result<Option<Box<dyn BlockCompressor>>> {
    let bits = data.bits_per_value;
    if !matches!(bits, 8 | 16 | 32 | 64) {
        return Ok(None);
    }

    let run_count = data.expect_single_stat::<UInt64Type>(Stat::RunCount);
    let threshold = params
        .rle_threshold
        .unwrap_or(DEFAULT_RLE_COMPRESSION_THRESHOLD);

    let passes_threshold = match params.rle_threshold {
        Some(_) => (run_count as f64) < (data.num_values as f64) * threshold,
        None => true,
    };

    if !passes_threshold {
        return Ok(None);
    }

    let raw_bytes = (data.num_values as u128) * ((bits / 8) as u128);
    #[cfg(feature = "bitpacking")]
    let bitpack_bytes = estimate_block_bitpacking_bytes(data, BitpackWidths::Narrow);
    #[cfg(not(feature = "bitpacking"))]
    let bitpack_bytes = None::<u128>;
    let beats = |payload_bytes: u128| {
        let rle_bytes = payload_bytes.saturating_add(RLE_BLOCK_HEADER_BYTES);
        rle_bytes < raw_bytes && !bitpack_bytes.is_some_and(|bytes| bytes < rle_bytes)
    };

    // Skip the value scan when even the lower bound cannot win.
    if !beats(rle_payload_lower_bound(data)) {
        return Ok(None);
    }
    let (run_length_width, rle_payload_bytes) = estimate()?;
    if !beats(rle_payload_bytes) {
        return Ok(None);
    }

    Ok(Some(Box::new(RleEncoder::with_run_length_width(
        run_length_width,
    ))))
}

fn try_fixed_u8_rle_for_block(
    data: &FixedWidthDataBlock,
    params: &CompressionFieldParams,
) -> Result<Option<Box<dyn BlockCompressor>>> {
    if !matches!(data.bits_per_value, 8 | 16 | 32 | 64) {
        return Ok(None);
    }
    try_rle_for_block_with_width(data, params, || {
        let bytes = estimate_rle_size_for_width_from_data(data, None, RunLengthWidth::U8)?;
        Ok((RunLengthWidth::U8, bytes))
    })
}

fn try_variable_rle_for_block(
    data: &FixedWidthDataBlock,
    params: &CompressionFieldParams,
) -> Result<Option<Box<dyn BlockCompressor>>> {
    if !matches!(data.bits_per_value, 8 | 16 | 32 | 64) {
        return Ok(None);
    }
    try_rle_for_block_with_width(data, params, || {
        estimate_rle_width_and_size_from_data(data, None)
    })
}

fn estimate_rle_width_and_size_from_data(
    data: &FixedWidthDataBlock,
    max_segment_values: Option<u64>,
) -> Result<(RunLengthWidth, u128)> {
    select_run_length_width(
        &data.data,
        data.num_values,
        data.bits_per_value,
        max_segment_values,
    )
}

fn estimate_rle_size_for_width_from_data(
    data: &FixedWidthDataBlock,
    max_segment_values: Option<u64>,
    run_length_width: RunLengthWidth,
) -> Result<u128> {
    rle_encoded_size(
        &data.data,
        data.num_values,
        data.bits_per_value,
        max_segment_values,
        run_length_width,
    )
}

/// Which value widths a bitpacking selector may accept.
///
/// 128-bit inline bitpacking (what makes `Decimal128` columns compressible) is an encoding
/// the 2.3 format introduced, and a reader that only accepts an earlier version decodes
/// 8/16/32/64-bit bitpacking alone. So the width set is not a property of the data: it comes
/// from which selector a version's strategy composes, and only the 2.3 strategy reaches for
/// [`Self::WithU128`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BitpackWidths {
    Narrow,
    WithU128,
}

impl BitpackWidths {
    fn accepts(self, bits_per_value: u64) -> bool {
        match self {
            Self::Narrow => matches!(bits_per_value, 8 | 16 | 32 | 64),
            Self::WithU128 => matches!(bits_per_value, 8 | 16 | 32 | 64 | 128),
        }
    }
}

fn try_bitpack_for_mini_block(
    _data: &FixedWidthDataBlock,
    _widths: BitpackWidths,
) -> Option<Box<dyn MiniBlockCompressor>> {
    #[cfg(feature = "bitpacking")]
    {
        let bits = _data.bits_per_value;
        if estimate_inline_bitpacking_bytes(_data, _widths).is_some() {
            return Some(Box::new(InlineBitpacking::new(bits)));
        }
        None
    }
    #[cfg(not(feature = "bitpacking"))]
    {
        None
    }
}

#[cfg(feature = "bitpacking")]
fn estimate_inline_bitpacking_bytes(
    data: &FixedWidthDataBlock,
    widths: BitpackWidths,
) -> Option<u64> {
    use arrow_array::cast::AsArray;

    let bits = data.bits_per_value;
    if !widths.accepts(bits) {
        return None;
    }
    if data.num_values == 0 {
        return None;
    }

    let bit_widths = data.expect_stat(Stat::BitWidth);
    let widths = bit_widths.as_primitive::<UInt64Type>();

    let words_per_chunk: u128 = 1;
    let word_bytes: u128 = (bits / 8) as u128;
    let mut total_words: u128 = 0;
    for i in 0..widths.len() {
        let bit_width = widths.value(i) as u128;
        let packed_words = (1024u128 * bit_width) / (bits as u128);
        total_words = total_words.saturating_add(words_per_chunk.saturating_add(packed_words));
    }

    let estimated_bytes = total_words.saturating_mul(word_bytes);
    let raw_bytes = data.data_size() as u128;

    if estimated_bytes >= raw_bytes {
        return None;
    }

    u64::try_from(estimated_bytes).ok()
}

fn try_bitpack_for_block(
    data: &FixedWidthDataBlock,
    widths: BitpackWidths,
) -> Option<Box<dyn BlockCompressor>> {
    let bits = data.bits_per_value;
    if !widths.accepts(bits) {
        return None;
    }

    let bit_widths = data.expect_stat(Stat::BitWidth);
    let widths = bit_widths.as_primitive::<UInt64Type>();
    let max_bit_width = *widths.values().iter().max().unwrap();

    // Full-width values save no space and leave no bit savings for a runt tail.
    if max_bit_width >= bits {
        return None;
    }

    let too_small =
        widths.len() == 1 && InlineBitpacking::min_size_bytes(widths.value(0)) >= data.data_size();

    if too_small {
        return None;
    }

    if data.num_values <= 1024 {
        Some(Box::new(InlineBitpacking::new(bits)))
    } else {
        Some(Box::new(OutOfLineBitpacking::new(max_bit_width, bits)))
    }
}

#[cfg(feature = "bitpacking")]
fn estimate_block_bitpacking_bytes(
    data: &FixedWidthDataBlock,
    widths: BitpackWidths,
) -> Option<u128> {
    let bits = data.bits_per_value;
    if !widths.accepts(bits) || data.num_values == 0 {
        return None;
    }

    let bit_widths = data.expect_stat(Stat::BitWidth);
    let widths = bit_widths.as_primitive::<UInt64Type>();
    let max_bit_width = *widths.values().iter().max()?;
    let word_bytes = (bits / 8) as u128;

    let bitpacked_words = if data.num_values <= 1024 {
        1 + (1024u128 * (max_bit_width as u128)) / (bits as u128)
    } else {
        estimate_out_of_line_bitpacking_words(data.num_values, max_bit_width, bits)?
    };
    let bitpacked_bytes = bitpacked_words.saturating_mul(word_bytes);
    if bitpacked_bytes >= data.data_size() as u128 {
        return None;
    }

    Some(bitpacked_bytes)
}

#[cfg(feature = "bitpacking")]
fn estimate_out_of_line_bitpacking_words(
    num_values: u64,
    compressed_bits_per_value: u64,
    bits_per_value: u64,
) -> Option<u128> {
    let num_values = usize::try_from(num_values).ok()?;
    let compressed_bits_per_value = usize::try_from(compressed_bits_per_value).ok()?;
    let bits_per_value = usize::try_from(bits_per_value).ok()?;
    if compressed_bits_per_value >= bits_per_value {
        return None;
    }

    let elems_per_chunk = 1024usize;
    let num_chunks = num_values.div_ceil(elems_per_chunk);
    let words_per_chunk = (elems_per_chunk * compressed_bits_per_value).div_ceil(bits_per_value);
    let last_chunk_is_runt = !num_values.is_multiple_of(elems_per_chunk);

    if !last_chunk_is_runt {
        return Some((num_chunks * words_per_chunk) as u128);
    }

    let num_whole_chunks = num_chunks - 1;
    let remaining_items = num_values - num_whole_chunks * elems_per_chunk;
    let tail_bit_savings = bits_per_value - compressed_bits_per_value;
    let padding_cost = compressed_bits_per_value * (elems_per_chunk - remaining_items);
    let tail_pack_savings = tail_bit_savings * remaining_items;
    let tail_words = if padding_cost < tail_pack_savings {
        words_per_chunk
    } else {
        remaining_items
    };

    Some((num_whole_chunks * words_per_chunk + tail_words) as u128)
}

fn maybe_wrap_general_for_mini_block(
    inner: Box<dyn MiniBlockCompressor>,
    params: &CompressionFieldParams,
) -> Result<Box<dyn MiniBlockCompressor>> {
    match params.compression.as_deref() {
        None | Some("none") | Some("fsst") => Ok(inner),
        Some(raw) => {
            let scheme = CompressionScheme::from_str(raw)
                .map_err(|_| Error::invalid_input(format!("Unknown compression scheme: {raw}")))?;
            let cfg = CompressionConfig::new(scheme, params.compression_level);
            Ok(Box::new(GeneralMiniBlockCompressor::new(inner, cfg)))
        }
    }
}

fn try_general_compression(
    field_params: &CompressionFieldParams,
    data: &DataBlock,
) -> Result<Option<(Box<dyn BlockCompressor>, CompressionConfig)>> {
    // Explicitly disable general compression.
    if field_params.compression.as_deref() == Some("none") {
        return Ok(None);
    }

    // User-requested compression (unused today but perhaps still used
    // in the future someday)
    if let Some(compression_scheme) = &field_params.compression {
        let scheme: CompressionScheme = compression_scheme.parse()?;
        let config = CompressionConfig::new(scheme, field_params.compression_level);
        let compressor = Box::new(CompressedBufferEncoder::try_new(config)?);
        return Ok(Some((compressor, config)));
    }

    // Automatic compression for large blocks
    if data.data_size() > MIN_BLOCK_SIZE_FOR_GENERAL_COMPRESSION {
        let compressor = Box::new(CompressedBufferEncoder::default());
        let config = compressor.compressor.config();
        return Ok(Some((compressor, config)));
    }

    Ok(None)
}

/// Parse field-level compression metadata without applying format-specific constraints.
/// AxisDelta metadata is validated separately when selecting a per-value compressor.
pub fn field_metadata_params(field: &Field) -> CompressionFieldParams {
    let mut params = CompressionFieldParams::default();

    if let Some(compression) = field.metadata.get(COMPRESSION_META_KEY) {
        params.compression = Some(compression.clone());
    }
    if let Some(level) = field.metadata.get(COMPRESSION_LEVEL_META_KEY) {
        params.compression_level = level.parse().ok();
    }
    if let Some(threshold) = field.metadata.get(RLE_THRESHOLD_META_KEY) {
        params.rle_threshold = threshold.parse().ok();
    }
    if let Some(bss_str) = field.metadata.get(BSS_META_KEY) {
        match BssMode::parse(bss_str) {
            Some(mode) => params.bss = Some(mode),
            None => log::warn!("Invalid BSS mode '{}', using default", bss_str),
        }
    }
    if let Some(alp_str) = field.metadata.get(ALP_META_KEY) {
        match AlpMode::parse(alp_str) {
            Some(mode) => params.alp = Some(mode),
            None => log::warn!("Invalid ALP mode '{}', using default", alp_str),
        }
    }
    match crate::compression_config::minichunk_size_from_metadata(field) {
        Ok(size) => params.minichunk_size = size,
        Err(error) => log::warn!("{error}"),
    }

    params
}

/// Apply general-purpose compression requested for a fixed-width miniblock.
pub fn finalize_miniblock_compressor(
    data: &DataBlock,
    compressor: Box<dyn MiniBlockCompressor>,
    params: &CompressionFieldParams,
) -> Result<Box<dyn MiniBlockCompressor>> {
    if matches!(data, DataBlock::FixedWidth(_)) {
        maybe_wrap_general_for_mini_block(compressor, params)
    } else {
        Ok(compressor)
    }
}

/// Honor an explicit `compression = none` request for fixed-width miniblocks.
pub fn try_uncompressed_fixed_width_miniblock(
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    (matches!(data, DataBlock::FixedWidth(_)) && params.compression.as_deref() == Some("none"))
        .then(|| Box::new(ValueEncoder::default()) as _)
}

/// Select byte-stream-split compression for an applicable fixed-width miniblock.
pub fn try_byte_stream_split_miniblock(
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    let DataBlock::FixedWidth(data) = data else {
        return None;
    };
    try_bss_for_mini_block(data, params)
}

/// Select byte-stream-split compression for a fixed-width miniblock whose
/// values have the logical type `data_type`, as Lance 2.3 writers do.
///
/// Automatic selection only considers Float32 and Float64 values, so integer
/// and temporal pages keep their dedicated codecs. An explicit `bss = on`
/// applies to any 32-bit or 64-bit values, as in
/// [`try_byte_stream_split_miniblock`].
pub fn try_byte_stream_split_miniblock_for_type(
    data_type: &DataType,
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    if !bss_mode_applies_to(params.bss.unwrap_or(BssMode::Auto), data_type) {
        return None;
    }
    try_byte_stream_split_miniblock(data, params)
}

/// Whether `field`'s values, or the leaf values of its fixed-size lists, are
/// half-precision floats: Arrow `Float16` or the `lance.bfloat16` extension.
pub(crate) fn has_half_float_leaf(field: &Field) -> bool {
    let mut data_type = field.data_type();
    let mut is_bfloat16 = field.extension_name() == Some(BFLOAT16_EXT_NAME);
    while let DataType::FixedSizeList(child, _) = data_type {
        is_bfloat16 = is_bfloat16_field(&child);
        data_type = child.data_type().clone();
    }
    match data_type {
        DataType::Float16 => true,
        DataType::FixedSizeBinary(2) => is_bfloat16,
        _ => false,
    }
}

/// Select 16-bit byte-stream-split compression for half-precision floats.
///
/// Only unstable Lance 2.3 readers decode 16-bit byte stream split, so only the
/// 2.3 strategy may compose this selector. It applies to `Float16` and
/// `lance.bfloat16` values under the same mode and general compression
/// requirements as [`try_byte_stream_split_miniblock`].
pub fn try_half_float_byte_stream_split_miniblock(
    field: &Field,
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    let DataBlock::FixedWidth(data) = data else {
        return None;
    };
    if !has_half_float_leaf(field)
        || params.compression.is_none()
        || params.compression.as_deref() == Some("none")
        || !should_use_half_float_bss(data, params.bss.unwrap_or(BssMode::Auto))
    {
        return None;
    }
    Some(Box::new(ByteStreamSplitEncoder::new(16)))
}

fn explicit_general_chunk_target(params: &CompressionFieldParams) -> Option<u64> {
    if matches!(params.compression.as_deref(), Some("lz4" | "zstd")) {
        params
            .minichunk_size
            .filter(|&size| size > 0)
            .map(|size| size as u64)
    } else {
        None
    }
}

fn general_chunk_target_values(data: &FixedWidthDataBlock, target: u64) -> Option<u64> {
    let context =
        MiniBlockCompressionContext::new(0, true, true).with_fixed_width_chunk_target(target);
    context
        .fixed_width_values_per_chunk(data.num_values, 1, 1, |values| {
            values * (data.bits_per_value / 8)
        })
        .ok()
        .flatten()
}

fn general_chunk_target_conflicts(
    data: &FixedWidthDataBlock,
    target: u64,
    codec_chunk_values: u64,
) -> bool {
    if !matches!(data.bits_per_value, 8 | 16 | 32 | 64 | 128) {
        return false;
    }
    // Let the encoder that handles explicit targets report an unusable budget.
    general_chunk_target_values(data, target).is_none_or(|values| {
        values != codec_chunk_values && data.num_values > values.min(codec_chunk_values)
    })
}

/// Select modern ALP compression for an applicable floating-point miniblock.
pub fn try_alp_miniblock(
    field: &Field,
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    let DataBlock::FixedWidth(data) = data else {
        return None;
    };
    try_alp_for_mini_block(field, data, params)
}

/// Select Pcodec compression when the field requests `compression=pcodec`.
///
/// Pcodec applies to integers, floats, dates, times, timestamps, durations,
/// Decimal128, Decimal256 and fixed-size lists of these types.
/// Requests for other types return an error. Lists with null items fall back to
/// another encoding. For an eligible page, a build that omits the `pcodec` Cargo
/// feature returns [`Error::NotSupported`].
pub fn try_pcodec_miniblock(
    field: &Field,
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Result<Option<Box<dyn MiniBlockCompressor>>> {
    if params.compression.as_deref() != Some(PCODEC_COMPRESSION) {
        return Ok(None);
    }
    let mut item_type = field.data_type();
    while let DataType::FixedSizeList(item, _) = item_type {
        item_type = item.data_type().clone();
    }
    if !item_type.is_integer()
        && !item_type.is_floating()
        && !matches!(
            item_type,
            DataType::Date32
                | DataType::Date64
                | DataType::Time32(_)
                | DataType::Time64(_)
                | DataType::Timestamp(..)
                | DataType::Duration(_)
                | DataType::Decimal128(..)
                | DataType::Decimal256(..)
        )
    {
        return Err(Error::invalid_input(format!(
            "pcodec compression requires supported numeric or temporal values or fixed-size lists of them, \
             but field '{}' has type {}",
            field.name,
            field.data_type()
        )));
    }
    if let DataBlock::FixedSizeList(fsl) = data
        && fsl.clone().try_into_flat().is_none()
    {
        log::warn!(
            "Field '{}' requests pcodec but has null list items; storing the page uncompressed",
            field.name
        );
        return Ok(None);
    }
    #[cfg(feature = "pcodec")]
    {
        Ok(Some(Box::new(
            PcodecMiniBlockEncoder::try_new(params.compression_level)?.with_item_type(&item_type),
        )))
    }
    #[cfg(not(feature = "pcodec"))]
    {
        Err(Error::not_supported_source(
            format!(
                "Cannot write Pcodec-compressed values for field '{}' because this Lance binary was \
                 built without the `pcodec` Cargo feature. Enable `lance-encoding/pcodec` and rebuild \
                 or choose another compression scheme.",
                field.name
            )
            .into(),
        ))
    }
}

/// Select the original fixed-u8 RLE miniblock grammar.
pub fn try_fixed_u8_rle_miniblock(
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    let DataBlock::FixedWidth(data) = data else {
        return None;
    };
    try_fixed_u8_rle_for_mini_block(data, params)
}

/// Select variable-width RLE with independently encoded children.
pub fn try_child_rle_miniblock(
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    let DataBlock::FixedWidth(data) = data else {
        return None;
    };
    try_child_rle_for_mini_block(data, params)
}

/// Select inline bitpacking for applicable fixed-width miniblocks.
pub fn try_bitpacking_miniblock(data: &DataBlock) -> Option<Box<dyn MiniBlockCompressor>> {
    let DataBlock::FixedWidth(data) = data else {
        return None;
    };
    try_bitpack_for_mini_block(data, BitpackWidths::Narrow)
}

/// Select inline bitpacking for applicable fixed-width miniblocks, 128-bit values included.
///
/// Only for versions whose readers decode 128-bit inline bitpacking; every other version
/// composes [`try_bitpacking_miniblock`] instead.
pub fn try_wide_bitpacking_miniblock(data: &DataBlock) -> Option<Box<dyn MiniBlockCompressor>> {
    let DataBlock::FixedWidth(data) = data else {
        return None;
    };
    try_bitpack_for_mini_block(data, BitpackWidths::WithU128)
}

/// Consider unstable Lance 2.3 integer bitpacking in place of the default
/// Flat or InlineBitpacking mini-block compressor. Explicit compression and
/// mini-block size settings keep the selected compressor and its sizing policy.
#[deprecated(
    note = "use `finalize_integer_miniblock_compressor`, which also competes with explicit lz4 and zstd"
)]
pub fn with_integer_bitpacking_miniblock(
    _field: &Field,
    _data: &DataBlock,
    _params: &CompressionFieldParams,
    fallback: Box<dyn MiniBlockCompressor>,
) -> Box<dyn MiniBlockCompressor> {
    #[cfg(feature = "bitpacking")]
    if _params.compression.is_none()
        && _params.compression_level.is_none()
        && _params.rle_threshold.is_none()
        && _params.minichunk_size.is_none()
        && let DataBlock::FixedWidth(data) = _data
        && physical_width(&_field.data_type()).map(u64::from) == Some(data.bits_per_value)
    {
        return Box::new(IntegerMiniBlockCompressor::new(fallback));
    }
    fallback
}

/// The compressor that Lance 2.3 integer bitpacking competes with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegerFallback {
    /// Flat values or InlineBitpacking, whose sizes follow from the page statistics.
    FlatOrInline,
    /// Run-length encoding, which only yields to integer bitpacking when an
    /// explicit general codec makes its size measurable.
    Rle,
}

/// Apply the requested general compression to `fallback` and consider
/// unstable Lance 2.3 integer bitpacking in its place.
///
/// Integer bitpacking applies to integer and temporal fields whose physical
/// width matches the page. With default settings it competes with a Flat or
/// InlineBitpacking `fallback`. With an explicit `lz4` or `zstd` request it
/// competes with the General-wrapped `fallback` by serialized size, because
/// readers require integer bitpacking chunks to be stored directly. Explicit
/// mini-block sizes, RLE thresholds and `bss = on` keep the selected
/// compressor and its sizing policy.
///
/// The returned compressor is final: do not pass it to
/// [`finalize_miniblock_compressor`].
pub fn finalize_integer_miniblock_compressor(
    field: &Field,
    data: &DataBlock,
    params: &CompressionFieldParams,
    fallback: Box<dyn MiniBlockCompressor>,
    fallback_kind: IntegerFallback,
) -> Result<Box<dyn MiniBlockCompressor>> {
    #[cfg(feature = "bitpacking")]
    if params.rle_threshold.is_none()
        && params.minichunk_size.is_none()
        && let DataBlock::FixedWidth(fixed) = data
        && physical_width(&field.data_type()).map(u64::from) == Some(fixed.bits_per_value)
    {
        match (params.compression.as_deref(), fallback_kind) {
            (None, IntegerFallback::FlatOrInline) if params.compression_level.is_none() => {
                return Ok(Box::new(IntegerMiniBlockCompressor::new(fallback)));
            }
            (Some("lz4" | "zstd"), _) if params.bss != Some(BssMode::On) => {
                let general = maybe_wrap_general_for_mini_block(fallback, params)?;
                return Ok(Box::new(
                    IntegerMiniBlockCompressor::with_measured_fallback(general),
                ));
            }
            _ => {}
        }
    }
    finalize_miniblock_compressor(data, fallback, params)
}

/// Select inline bitpacking unless its fixed group size conflicts with an
/// explicit General compression byte target.
pub fn try_bitpacking_miniblock_with_target(
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    try_bitpack_for_mini_block_with_target(data, params, BitpackWidths::Narrow)
}

/// [`try_bitpacking_miniblock_with_target`], 128-bit values included.
///
/// Only for versions whose readers decode 128-bit inline bitpacking.
pub fn try_wide_bitpacking_miniblock_with_target(
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn MiniBlockCompressor>> {
    try_bitpack_for_mini_block_with_target(data, params, BitpackWidths::WithU128)
}

fn try_bitpack_for_mini_block_with_target(
    data: &DataBlock,
    _params: &CompressionFieldParams,
    widths: BitpackWidths,
) -> Option<Box<dyn MiniBlockCompressor>> {
    let DataBlock::FixedWidth(data) = data else {
        return None;
    };
    #[cfg(feature = "bitpacking")]
    if let Some(target) = explicit_general_chunk_target(_params)
        && general_chunk_target_conflicts(data, target, ELEMS_PER_CHUNK)
    {
        return None;
    }
    try_bitpack_for_mini_block(data, widths)
}

/// Store fixed-width miniblock values without a value codec.
pub fn try_raw_fixed_width_miniblock(data: &DataBlock) -> Option<Box<dyn MiniBlockCompressor>> {
    matches!(data, DataBlock::FixedWidth(_)).then(|| Box::new(ValueEncoder::default()) as _)
}

/// Encode variable-width miniblocks with binary or FSST encoding.
pub fn try_variable_width_miniblock(
    field: &Field,
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Result<Option<Box<dyn MiniBlockCompressor>>> {
    try_variable_width_miniblock_impl(field, data, params, false)
}

/// Encode variable-width miniblocks whose offset chunks may use generic block codecs.
///
/// Only the unstable Lance 2.3 compression strategy may select this grammar.
/// Stable 2.1/2.2 strategies must use [`try_variable_width_miniblock`].
pub fn try_variable_width_miniblock_with_generic_offsets(
    field: &Field,
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Result<Option<Box<dyn MiniBlockCompressor>>> {
    try_variable_width_miniblock_impl(field, data, params, true)
}

fn try_variable_width_miniblock_impl(
    field: &Field,
    data: &DataBlock,
    params: &CompressionFieldParams,
    allow_generic_offsets: bool,
) -> Result<Option<Box<dyn MiniBlockCompressor>>> {
    let DataBlock::VariableWidth(data) = data else {
        return Ok(None);
    };
    if data.bits_per_offset != 32 && data.bits_per_offset != 64 {
        return Err(Error::invalid_input(format!(
            "Variable width compression not supported for {} bit offsets",
            data.bits_per_offset
        )));
    }

    let compression = params.compression.as_deref();
    let data_size = data.expect_single_stat::<UInt64Type>(Stat::DataSize);
    let max_len = data.expect_single_stat::<UInt64Type>(Stat::MaxLength);
    if compression == Some("none") {
        return Ok(Some(if allow_generic_offsets {
            Box::new(BinaryMiniBlockEncoder::with_generic_offsets(
                params.minichunk_size,
                params.clone(),
            ))
        } else {
            Box::new(BinaryMiniBlockEncoder::new(params.minichunk_size))
        }));
    }

    let use_fsst = compression == Some("fsst")
        || (compression.is_none()
            && !matches!(field.data_type(), DataType::Binary | DataType::LargeBinary)
            && max_len >= FSST_LEAST_INPUT_MAX_LENGTH
            && data_size >= FSST_LEAST_INPUT_SIZE as u64);
    let mut encoder: Box<dyn MiniBlockCompressor> = if use_fsst {
        Box::new(FsstMiniBlockEncoder::new(params.minichunk_size))
    } else if allow_generic_offsets && compression.is_none() {
        // An explicit general codec wraps the first mini-block buffer. Generic
        // offsets may add a leading offset buffer, so keep the legacy container
        // to preserve which bytes the override compresses.
        Box::new(BinaryMiniBlockEncoder::with_generic_offsets(
            params.minichunk_size,
            params.clone(),
        ))
    } else {
        Box::new(BinaryMiniBlockEncoder::new(params.minichunk_size))
    };
    if let Some(compression_scheme) = compression.filter(|scheme| *scheme != "fsst") {
        let scheme: CompressionScheme = compression_scheme.parse()?;
        let config = CompressionConfig::new(scheme, params.compression_level);
        encoder = Box::new(GeneralMiniBlockCompressor::new(encoder, config));
    }
    Ok(Some(encoder))
}

/// Encode fixed-width packed structs as miniblocks.
pub fn try_fixed_packed_struct_miniblock(
    data: &DataBlock,
) -> Result<Option<Box<dyn MiniBlockCompressor>>> {
    let DataBlock::Struct(data) = data else {
        return Ok(None);
    };
    if data.has_variable_width_child() {
        return Err(Error::invalid_input(
            "Packed struct mini-block encoding supports only fixed-width children",
        ));
    }
    // The packing writes `bits_per_value / 8` bytes per child, so a sub-byte
    // child such as Boolean would write no bytes.
    if let Some(bits) = data
        .children
        .iter()
        .filter_map(|child| child.as_fixed_width_ref())
        .map(|fixed| fixed.bits_per_value)
        .find(|bits| *bits == 0 || !bits.is_multiple_of(8))
    {
        return Err(Error::invalid_input(format!(
            "Packed struct mini-block encoding requires byte-aligned fixed-width children, got a {bits}-bit child"
        )));
    }
    Ok(Some(Box::new(
        PackedStructFixedWidthMiniBlockEncoder::default(),
    )))
}

/// The value encoder can store fixed-size lists only when every layer wraps
/// fixed-width values or an all-null leaf.
fn fixed_size_list_can_use_value_encoder(fsl: &FixedSizeListBlock) -> bool {
    matches!(fsl.leaf(), DataBlock::FixedWidth(_) | DataBlock::AllNull(_))
}

/// Store fixed-size-list miniblocks without a value codec.
pub fn try_raw_fixed_size_list_miniblock(data: &DataBlock) -> Option<Box<dyn MiniBlockCompressor>> {
    matches!(data, DataBlock::FixedSizeList(fsl) if fixed_size_list_can_use_value_encoder(fsl))
        .then(|| Box::new(ValueEncoder::default()) as _)
}

/// Store fixed-size-list miniblocks in unstable 2.3 Planar pages.
/// An all-null leaf uses the payload-free Constant descriptor.
pub fn try_planar_fixed_size_list_miniblock(
    data: &DataBlock,
) -> Option<Box<dyn MiniBlockCompressor>> {
    matches!(data, DataBlock::FixedSizeList(fsl) if fixed_size_list_can_use_value_encoder(fsl))
        .then(|| Box::new(PlanarFixedSizeListEncoder) as _)
}

/// Store fixed-width and fixed-size-list values directly in full-zip pages.
pub fn try_raw_per_value(data: &DataBlock) -> Option<Box<dyn PerValueCompressor>> {
    let raw = match data {
        DataBlock::FixedWidth(_) => true,
        DataBlock::FixedSizeList(fsl) => fixed_size_list_can_use_value_encoder(fsl),
        _ => false,
    };
    raw.then(|| Box::new(ValueEncoder::default()) as _)
}

/// Reject a packed struct whose children cannot be stored as one packed value.
///
/// Packed structs are encoded as a single primitive column, so every child,
/// including the children of nested structs and fixed-size lists, must be a
/// value type. A list, map or similar child would otherwise panic while the
/// column is converted into a data block, so this runs when the encoder is
/// created, before any data is written.
pub fn validate_packed_struct_children(field: &Field) -> Result<()> {
    fn find_unsupported<'a>(
        path: &mut Vec<&'a str>,
        name: &'a str,
        data_type: &'a DataType,
    ) -> Option<&'a DataType> {
        path.push(name);
        let found = match data_type {
            DataType::Struct(fields) => fields
                .iter()
                .find_map(|child| find_unsupported(path, child.name(), child.data_type())),
            DataType::FixedSizeList(item, _) => {
                find_unsupported(path, item.name(), item.data_type())
            }
            DataType::List(_)
            | DataType::LargeList(_)
            | DataType::ListView(_)
            | DataType::LargeListView(_)
            | DataType::Map(_, _)
            | DataType::RunEndEncoded(_, _)
            | DataType::Union(_, _) => Some(data_type),
            _ => None,
        };
        if found.is_none() {
            path.pop();
        }
        found
    }

    let DataType::Struct(fields) = field.data_type() else {
        return Ok(());
    };
    let mut path = Vec::new();
    if let Some(data_type) = fields
        .iter()
        .find_map(|child| find_unsupported(&mut path, child.name(), child.data_type()))
    {
        return Err(Error::not_supported_source(
            format!(
                "Packed struct field '{}' has a child '{}' of type {}, which packed struct encoding does not support",
                field.name,
                path.join("."),
                data_type,
            )
            .into(),
        ));
    }
    Ok(())
}

fn validate_packed_struct(field: &Field, data: &DataBlock) -> Result<Option<bool>> {
    let DataBlock::Struct(data) = data else {
        return Ok(None);
    };
    if field.children.len() != data.children.len() {
        return Err(Error::invalid_input(
            "Struct field metadata does not match data block children",
        ));
    }
    Ok(Some(data.has_variable_width_child()))
}

/// Reject variable-width packed structs while preserving the fixed-width error.
pub fn reject_packed_struct_per_value(
    field: &Field,
    data: &DataBlock,
) -> Result<Option<Box<dyn PerValueCompressor>>> {
    let Some(has_variable_child) = validate_packed_struct(field, data)? else {
        return Ok(None);
    };
    if has_variable_child {
        return Err(Error::not_supported_source(
            "Variable packed struct encoding is not enabled by the selected file format".into(),
        ));
    }
    Err(Error::invalid_input(
        "Packed struct per-value compression should not be used for fixed-width-only structs",
    ))
}

/// Encode variable-width packed structs with the exact strategy recursively.
pub fn try_variable_packed_struct_per_value(
    strategy: Arc<dyn CompressionStrategy>,
    field: &Field,
    data: &DataBlock,
) -> Result<Option<Box<dyn PerValueCompressor>>> {
    let Some(has_variable_child) = validate_packed_struct(field, data)? else {
        return Ok(None);
    };
    if !has_variable_child {
        return Err(Error::invalid_input(
            "Packed struct per-value compression should not be used for fixed-width-only structs",
        ));
    }
    Ok(Some(Box::new(PackedStructVariablePerValueEncoder::new(
        strategy,
        field.children.clone(),
    ))))
}

/// Encode all packed structs with the exact strategy recursively.
pub fn try_packed_struct_per_value(
    strategy: Arc<dyn CompressionStrategy>,
    field: &Field,
    data: &DataBlock,
) -> Result<Option<Box<dyn PerValueCompressor>>> {
    let Some(has_variable_child) = validate_packed_struct(field, data)? else {
        return Ok(None);
    };
    if has_variable_child {
        return Ok(Some(Box::new(PackedStructVariablePerValueEncoder::new(
            strategy,
            field.children.clone(),
        ))));
    }

    Ok(Some(Box::new(PackedStructFixedPerValueEncoder::new(
        field.children.clone(),
    ))))
}

/// Encode packed structs for Lance 2.3 planar pages with adaptive per-value child encoding
/// (`Constant`, fixed-length `Variable(Range)`, and fixed-width `ZippedValues` promotion).
pub fn try_planar_packed_struct_per_value(
    strategy: Arc<dyn CompressionStrategy>,
    field: &Field,
    data: &DataBlock,
) -> Result<Option<Box<dyn PerValueCompressor>>> {
    let Some(has_variable_child) = validate_packed_struct(field, data)? else {
        return Ok(None);
    };
    if has_variable_child {
        return Ok(Some(Box::new(
            PackedStructVariablePerValueEncoder::new(strategy, field.children.clone())
                .with_adaptive_encoding(true),
        )));
    }

    Ok(Some(Box::new(PackedStructFixedPerValueEncoder::new(
        field.children.clone(),
    ))))
}

/// Which explicitly requested general codecs variable-width per-value compression honors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerValueGeneralCompression {
    /// Only `zstd`; released readers fail on LZ4 full-zip pages that contain nulls.
    ZstdOnly,
    /// Every requested codec.
    Any,
}

/// Encode variable-width values directly, with FSST or per-value compression
/// when applicable.
pub fn try_variable_width_per_value(
    field: &Field,
    data: &DataBlock,
    params: &CompressionFieldParams,
    general_compression: PerValueGeneralCompression,
) -> Result<Option<Box<dyn PerValueCompressor>>> {
    let DataBlock::VariableWidth(data) = data else {
        return Ok(None);
    };
    let compression = params.compression.as_deref();
    if compression == Some("none") {
        return Ok(Some(Box::new(VariableEncoder::default())));
    }
    if data.bits_per_offset != 32 && data.bits_per_offset != 64 {
        return Err(Error::invalid_input(format!(
            "Per-value compression does not support variable-width data with {}-bit offsets",
            data.bits_per_offset
        )));
    }

    let max_len = data.expect_single_stat::<UInt64Type>(Stat::MaxLength);
    let data_size = data.expect_single_stat::<UInt64Type>(Stat::DataSize);
    let per_value_requested = compression.is_some_and(|compression| compression != "fsst");
    if (max_len > PER_VALUE_COMPRESSION_MIN_VALUE_BYTES || per_value_requested)
        && data_size >= FSST_LEAST_INPUT_SIZE as u64
    {
        // FSST uses a dedicated encoder and cannot be a general buffer compressor.
        // Keep the existing default fallback when large values request FSST.
        let requested_scheme = match (general_compression, compression) {
            (_, None | Some("fsst")) => None,
            (PerValueGeneralCompression::ZstdOnly, Some(compression)) => {
                if compression != "zstd" {
                    // Released 2.1/2.2 readers cannot decode nullable lz4 full-zip pages.
                    // This runs once per page, so warn once per process.
                    static WARNED: std::sync::Once = std::sync::Once::new();
                    WARNED.call_once(|| {
                        log::warn!(
                            "field '{}': per-value compression honors only zstd in this file version, ignoring requested '{}'",
                            field.name,
                            compression
                        )
                    });
                }
                (compression == "zstd").then_some(CompressionScheme::Zstd)
            }
            (PerValueGeneralCompression::Any, Some(compression)) => Some(compression.parse()?),
        };
        if let Some(scheme) = requested_scheme {
            let config = CompressionConfig::new(scheme, params.compression_level);
            return Ok(Some(Box::new(CompressedBufferEncoder::try_new(config)?)));
        }
        let default_encoder = CompressedBufferEncoder::default();
        // An explicit request is honored as is. Without one, large values that are already
        // compressed (images, video, archives) would pay compression CPU on every write and
        // decompression CPU on every read for no savings, so store them raw instead. FSST is
        // not a fallback here because it has no expansion guard either.
        if compression.is_some()
            || default_per_value_compression_saves_space(data, &default_encoder)?
        {
            return Ok(Some(Box::new(default_encoder)));
        }
        return Ok(Some(Box::new(VariableEncoder::default())));
    }

    let encoder = Box::new(VariableEncoder::default());
    let use_fsst = compression == Some("fsst")
        || (compression.is_none()
            && !matches!(field.data_type(), DataType::Binary | DataType::LargeBinary)
            && max_len >= FSST_LEAST_INPUT_MAX_LENGTH
            && data_size >= FSST_LEAST_INPUT_SIZE as u64);
    Ok(Some(if use_fsst {
        Box::new(FsstPerValueEncoder::new(encoder))
    } else {
        encoder
    }))
}

/// Compress a few byte-stratified samples with `encoder` and report whether the estimated
/// page-level compression saves at least [`PER_VALUE_PROBE_MIN_SAVINGS_PERCENT`] of bytes.
///
/// Each probe point picks the midpoint of an equal byte stratum of the value buffer, so every
/// stratum already carries equal weight of the page's bytes. Averaging each stratum's local
/// compression ratio avoids double-weighting large outliers, and centering the capped window
/// around the hit byte inside very large values avoids inspecting only their prefix.
fn default_per_value_compression_saves_space(
    data: &VariableWidthBlock,
    encoder: &CompressedBufferEncoder,
) -> Result<bool> {
    let bytes_per_offset = usize::from(data.bits_per_offset / 8);
    let offsets = data.offsets.as_ref();
    let num_offsets = offsets.len() / bytes_per_offset;
    if num_offsets < 2 {
        return Ok(false);
    }
    let offset_at = |index: usize| -> usize {
        let bytes = &offsets[index * bytes_per_offset..(index + 1) * bytes_per_offset];
        match bytes_per_offset {
            4 => u32::from_le_bytes(bytes.try_into().unwrap()) as usize,
            _ => u64::from_le_bytes(bytes.try_into().unwrap()) as usize,
        }
    };
    let last_value = num_offsets - 1;
    let first_byte = offset_at(0);
    let total_bytes = offset_at(last_value) - first_byte;
    if total_bytes == 0 {
        return Ok(false);
    }

    let mut ratio_sum = 0.0f64;
    let mut compressed = Vec::new();
    let mut previous_window: Option<(usize, usize, f64)> = None;
    for sample in 0..PER_VALUE_PROBE_SAMPLES {
        // Midpoint of each equal byte stratum (in u128 to prevent overflow on 32-bit targets).
        let target = first_byte
            + ((2 * sample + 1) as u128 * total_bytes as u128
                / (2 * PER_VALUE_PROBE_SAMPLES) as u128) as usize;
        // Find the value containing `target`: offset_at(low) <= target < offset_at(high).
        let (mut low, mut high) = (0, last_value);
        while high - low > 1 {
            let middle = low + (high - low) / 2;
            if offset_at(middle) <= target {
                low = middle;
            } else {
                high = middle;
            }
        }

        let val_start = offset_at(low);
        let val_end = offset_at(low + 1);
        let (win_start, win_end) = if val_end - val_start <= PER_VALUE_PROBE_MAX_VALUE_BYTES {
            (val_start, val_end)
        } else {
            let half = PER_VALUE_PROBE_MAX_VALUE_BYTES / 2;
            let start = target
                .saturating_sub(half)
                .max(val_start)
                .min(val_end - PER_VALUE_PROBE_MAX_VALUE_BYTES);
            (start, start + PER_VALUE_PROBE_MAX_VALUE_BYTES)
        };

        let ratio = match previous_window {
            Some((prev_start, prev_end, prev_ratio))
                if prev_start == win_start && prev_end == win_end =>
            {
                prev_ratio
            }
            _ => {
                compressed.clear();
                encoder
                    .compressor
                    .compress(&data.data[win_start..win_end], &mut compressed)?;
                let ratio = compressed.len() as f64 / (win_end - win_start) as f64;
                previous_window = Some((win_start, win_end, ratio));
                ratio
            }
        };
        ratio_sum += ratio;
    }
    let max_ratio_sum =
        (PER_VALUE_PROBE_SAMPLES * (100 - PER_VALUE_PROBE_MIN_SAVINGS_PERCENT)) as f64 / 100.0;
    Ok(ratio_sum <= max_ratio_sum)
}

/// Keep FSST for short text whose field requests per-value `lz4` or `zstd`,
/// when one page-wide FSST symbol table stores the page in fewer bytes.
///
/// [`try_variable_width_per_value`] compresses each value on its own frame
/// for such a request, which cannot share context across rows. This only
/// applies to Utf8 and LargeUtf8 pages whose longest value is at most 4 KiB,
/// and it compares sampled encodings of the page both ways. Lance 2.3 writers
/// call it before [`try_variable_width_per_value`]; earlier versions keep the
/// requested codec.
pub fn try_fsst_over_per_value_compression(
    field: &Field,
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Result<Option<Box<dyn PerValueCompressor>>> {
    let DataBlock::VariableWidth(data) = data else {
        return Ok(None);
    };
    if !matches!(field.data_type(), DataType::Utf8 | DataType::LargeUtf8) {
        return Ok(None);
    }
    let scheme = match params.compression.as_deref() {
        Some("lz4") => CompressionScheme::Lz4,
        Some("zstd") => CompressionScheme::Zstd,
        _ => return Ok(None),
    };
    let max_len = data.expect_single_stat::<UInt64Type>(Stat::MaxLength);
    let data_size = data.expect_single_stat::<UInt64Type>(Stat::DataSize);
    if data_size < FSST_LEAST_INPUT_SIZE as u64
        || !(FSST_LEAST_INPUT_MAX_LENGTH..=FSST_PREFERRED_MAX_VALUE_BYTES).contains(&max_len)
    {
        return Ok(None);
    }
    let requested =
        CompressedBufferEncoder::try_new(CompressionConfig::new(scheme, params.compression_level))?;
    if !fsst_beats_per_value_compression(data, requested.compressor.as_ref())? {
        return Ok(None);
    }
    Ok(Some(Box::new(FsstPerValueEncoder::new(Box::new(
        VariableEncoder::default(),
    )))))
}

/// Select fixed-u8 RLE for block compression.
pub fn try_fixed_u8_rle_block(
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Result<Option<Box<dyn BlockCompressor>>> {
    let DataBlock::FixedWidth(data) = data else {
        return Ok(None);
    };
    try_fixed_u8_rle_for_block(data, params)
}

/// Select variable-width RLE for block compression.
pub fn try_variable_rle_block(
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Result<Option<Box<dyn BlockCompressor>>> {
    let DataBlock::FixedWidth(data) = data else {
        return Ok(None);
    };
    try_variable_rle_for_block(data, params)
}

/// Select block bitpacking for applicable fixed-width values.
pub fn try_bitpacking_block(data: &DataBlock) -> Option<Box<dyn BlockCompressor>> {
    let DataBlock::FixedWidth(data) = data else {
        return None;
    };
    try_bitpack_for_block(data, BitpackWidths::Narrow)
}

/// Select bitpacking for an applicable fixed-width block, 128-bit values included.
///
/// Only for versions whose readers decode 128-bit bitpacking; every other version composes
/// [`try_bitpacking_block`] instead.
pub fn try_wide_bitpacking_block(data: &DataBlock) -> Option<Box<dyn BlockCompressor>> {
    let DataBlock::FixedWidth(data) = data else {
        return None;
    };
    try_bitpack_for_block(data, BitpackWidths::WithU128)
}

/// Select explicitly requested or automatic general-purpose block compression.
pub fn try_general_block(
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Result<Option<Box<dyn BlockCompressor>>> {
    let Some((compressor, _config)) = try_general_compression(params, data)? else {
        return Ok(None);
    };
    Ok(Some(compressor))
}

/// Select FSST for explicitly requested variable-width dictionary blocks in Lance 2.3.
pub fn try_fsst_block(
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Option<Box<dyn BlockCompressor>> {
    if matches!(data, DataBlock::VariableWidth(_)) && params.compression.as_deref() == Some("fsst")
    {
        Some(Box::new(FsstBlockEncoder))
    } else {
        None
    }
}

/// Store fixed- and variable-width block values without block compression.
pub fn try_raw_block(data: &DataBlock) -> Option<Box<dyn BlockCompressor>> {
    match data {
        DataBlock::FixedWidth(_) => {
            Some(Box::new(ValueEncoder::default()) as Box<dyn BlockCompressor>)
        }
        DataBlock::VariableWidth(_) => {
            Some(Box::new(VariableEncoder::default()) as Box<dyn BlockCompressor>)
        }
        _ => None,
    }
}

/// Encode a dictionary of fixed-size vectors using typed per-row values.
///
/// The current-format policy calls this before generic block selection so that
/// dimensions and child validity survive compression.
pub fn try_fixed_size_list_block(
    data: &DataBlock,
    params: &CompressionFieldParams,
) -> Result<Option<Box<dyn BlockCompressor>>> {
    if !matches!(data, DataBlock::FixedSizeList(_)) {
        return Ok(None);
    }
    let encoder: Box<dyn BlockCompressor> = Box::new(ValueEncoder::default());
    match params.compression.as_deref() {
        None | Some("none") => Ok(Some(encoder)),
        Some(scheme) => Ok(Some(Box::new(GeneralBlockCompressor::new(
            encoder,
            CompressionConfig::new(scheme.parse()?, params.compression_level),
        )))),
    }
}

/// Pre-selected variable-width spans produced during planning for codecs whose
/// offset tables are compressed, avoiding both a second offset decompression and
/// an intermediate payload copy on disjoint selections.
///
/// Represents **only the selected values in `ranges` order** (`0..num_values`,
/// where `num_values == sum(r.end - r.start)`):
/// - `offsets` holds validated 0-based end offsets of those selected values
///   (`len == (num_values + 1) * (bits_per_offset / 8)`).
/// - `spans` are source byte spans inside `data` whose concatenated length
///   equals the exact selected payload byte count (`last_offset`).
#[derive(Debug)]
pub struct SelectedVariableRanges {
    pub data: LanceBuffer,
    pub offsets: LanceBuffer,
    pub spans: Vec<Range<usize>>,
    pub bits_per_offset: u8,
    pub num_values: u64,
}

pub trait MiniBlockDecompressor: std::fmt::Debug + Send + Sync {
    fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> Result<DataBlock>;

    /// Estimated inline + owned heap memory footprint of this decompressor.
    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of_val(self)
    }

    /// Offset width for a single buffer containing absolute offsets followed by raw bytes.
    /// Only codecs with independently materialized output offsets may opt in.
    fn interleaved_binary_offset_bits(&self) -> Option<u8> {
        None
    }

    /// Decompress only `range` (`0 <= range.start <= range.end <= num_values`) from a mini-block
    /// chunk containing `num_values` items.
    ///
    /// Codecs that support random or prefix/sub-range extraction override this to avoid
    /// materializing unselected items during point `take` and sub-chunk reads.
    fn decompress_range(
        &self,
        data: Vec<LanceBuffer>,
        num_values: u64,
        range: Range<u64>,
    ) -> Result<DataBlock> {
        if range.start > range.end || range.end > num_values {
            return Err(Error::corrupt_file_named(
                "mini-block",
                format!(
                    "mini-block selection {:?} exceeds {} values in chunk",
                    range, num_values
                ),
            ));
        }
        let block = self.decompress(data, num_values)?;
        if range == (0..num_values) {
            return Ok(block);
        }
        let estimated_bytes = self
            .decoded_size_bytes(range.end - range.start)
            .unwrap_or(64);
        let mut builder = DataBlockBuilder::with_capacity_estimate(estimated_bytes);
        builder.append(&block, range)?;
        Ok(builder.finish())
    }

    /// Decode a single fixed-width element at `row_idx` directly into `out`
    /// (whose length must match the element byte width), avoiding `Vec` and
    /// `DataBlock` allocation on point lookups.
    ///
    /// Returns `None` when this codec does not support direct single-element extraction.
    fn decompress_single_fixed(
        &self,
        _buffers: &[&[u8]],
        _num_values: u64,
        _row_idx: u64,
        _out: &mut [u8],
    ) -> Option<Result<()>> {
        None
    }

    /// Byte width of each fixed-width value when [`Self::decompress_single_fixed`]
    /// is supported and produces a flat [`DataBlock::FixedWidth`] with
    /// `bits_per_value == bytes * 8` and default [`crate::data::BlockInfo`].
    fn single_fixed_value_bytes(&self) -> Option<usize> {
        None
    }

    /// Whether [`Self::plan_variable_ranges`] is implemented for this codec.
    /// Checked before decoding chunk rep/def levels during bridge planning so
    /// unsupported codecs avoid redundant level scans on fallback reads.
    fn supports_variable_range_plan(&self) -> bool {
        false
    }

    /// Returns `(bits_per_offset, exact_payload_bytes, selected)` when this codec can
    /// append the values selected by `ranges` (`0 <= r.start <= r.end <= num_values`)
    /// directly into shared variable-width buffers.
    ///
    /// When `selected` is `Some(selected)`, it holds **only the selected values in
    /// `ranges` order** (`0..selected.num_values`, where
    /// `selected.num_values == sum(r.end - r.start)`): its `spans` inside
    /// `selected.data` sum to `exact_payload_bytes`, and `selected.offsets` are
    /// validated 0-based end offsets of those selected values (`num_values + 1`
    /// elements of width `bits_per_offset`). Callers copy each span directly from
    /// `selected.data` and rebase `selected.offsets[1..]` into the shared output
    /// buffers without decompressing offsets a second time or copying unselected
    /// payload bytes during planning.
    ///
    /// When `selected` is `None`, callers must invoke [`Self::decompress_ranges_into`],
    /// which appends exactly `exact_payload_bytes` bytes to `out_data` and
    /// `sum(r.end - r.start)` end offsets to `out_offsets`.
    fn plan_variable_ranges(
        &self,
        _chunk_buffers: &[LanceBuffer],
        _num_values: u64,
        _ranges: &[Range<u64>],
    ) -> Option<(u8, u64, Option<SelectedVariableRanges>)> {
        None
    }

    /// Appends the values selected by `ranges` (`0 <= r.start <= r.end <= num_values`)
    /// directly into `out_data` and their end offsets, measured from the start of
    /// `out_data`, into `out_offsets`.
    ///
    /// Callers must pass an `out_offsets` variant matching the `bits_per_offset`
    /// reported by [`Self::plan_variable_ranges`] that already contains the current
    /// starting offset.
    ///
    /// # Errors
    ///
    /// Returns `Error::NotSupported` when direct range append is unsupported,
    /// `Error::InvalidInput` if `out_offsets` does not match `bits_per_offset` or
    /// its starting offset, or a corruption/decompression error if the chunk payload
    /// or ranges are invalid.
    fn decompress_ranges_into(
        &self,
        _chunk_buffers: Vec<LanceBuffer>,
        _num_values: u64,
        _ranges: &[Range<u64>],
        _out_data: &mut Vec<u8>,
        _out_offsets: &mut VariableWidthOffsets,
    ) -> Result<()> {
        Err(Error::not_supported(
            "Direct variable-width mini-block range decompression is not supported".to_string(),
        ))
    }

    /// Whether repeated [`Self::decompress_single_fixed`] calls within one chunk avoid
    /// per-row prefix accumulation over earlier rows. Codecs with prefix-sum chunk modes
    /// (such as non-zero-width delta encoding) return `false` for those chunks so multi-row
    /// takes fall back to [`Self::decompress_range`].
    fn single_fixed_is_random_access(&self, _buffers: &[&[u8]]) -> bool {
        true
    }

    /// Physical width in bits when this decompressor is an `IntegerMiniBlockDecompressor`.
    fn integer_bitpacking_width(&self) -> Option<u32> {
        None
    }

    /// Number of payload buffers consumed by each independently decoded chunk.
    /// Decoders with multiple buffers must override the single-buffer default.
    fn num_buffers(&self) -> usize {
        1
    }

    /// Whether every buffer returned by `decompress_range` is newly allocated with exact
    /// capacity (never a `slice_with_length` view pinning the raw mini-block/page buffer).
    fn allocates_output(&self) -> bool {
        false
    }

    /// Returns the output bit width when this is the single-buffer inline
    /// bitpacking codec of 8, 16, 32 or 64-bit values. The mini-block reader
    /// uses this optional capability to unpack directly into a typed output
    /// buffer; other codecs, 128-bit inline bitpacking included, keep the
    /// generic path.
    fn inline_bitpacking_width(&self) -> Option<u64> {
        None
    }

    /// Returns the exact aggregate decoded size when it is determined solely by the value count.
    ///
    /// Implementations should only return `Some` when this aggregate estimate can be used by
    /// [`DataBlockBuilder`] to preallocate the decoded output
    /// exactly. Outputs with multiple buffers or whose layout-dependent allocation cannot be
    /// represented by one aggregate estimate should return `None`.
    fn decoded_size_bytes(&self, _num_values: u64) -> Option<u64> {
        None
    }

    /// Returns an exact count or conservative upper bound on the decoded byte count
    /// for `num_rows` values in this chunk starting at `offset_in_chunk`, without
    /// decompressing the values.
    ///
    /// `chunk_buffers` is the raw buffer data for this chunk (as stored in the file).
    /// `offset_in_chunk` is the number of rows already consumed from the start of the chunk.
    ///
    /// The default implementation delegates to [`Self::decoded_size_bytes`], which
    /// returns `Some` for fixed-width codecs whose output size depends solely on
    /// `num_rows` and `None` otherwise. Implementations for variable-width types
    /// (e.g. binary) should override this to read the offset table from
    /// `chunk_buffers` directly.
    fn decoded_bytes_from_chunk(
        &self,
        _chunk_buffers: &[crate::buffer::LanceBuffer],
        _offset_in_chunk: u64,
        num_rows: u64,
    ) -> Option<u64> {
        self.decoded_size_bytes(num_rows)
    }

    /// Estimates decoded bytes for a selected range in a chunk containing `num_values` items.
    ///
    /// Unlike [`Self::decoded_bytes_from_chunk`], this provides the full chunk count so
    /// codecs can decode compressed offsets without decompressing value bytes. Returns
    /// `None` for invalid ranges or when no reliable estimate is available. The default
    /// delegates to the existing chunk estimator after checking the range.
    ///
    /// ```
    /// use lance_encoding::{
    ///     buffer::LanceBuffer, compression::MiniBlockDecompressor,
    ///     encodings::physical::binary::BinaryMiniBlockDecompressor,
    ///     format::{EncodingUtils, metadata::Variable},
    /// };
    /// let decoder = BinaryMiniBlockDecompressor::from_variable(&Variable {
    ///     offsets: Some(Box::new(EncodingUtils::range(32, 0, 3))),
    /// })?;
    /// let buffers = [LanceBuffer::from(vec![0_u8; 6])];
    /// // One three-byte value and two four-byte output offsets.
    /// assert_eq!(decoder.decoded_bytes_from_range(&buffers, 2, 1..2), Some(11));
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    fn decoded_bytes_from_range(
        &self,
        chunk_buffers: &[LanceBuffer],
        num_values: u64,
        range: Range<u64>,
    ) -> Option<u64> {
        if range.start > range.end || range.end > num_values {
            return None;
        }
        self.decoded_bytes_from_chunk(chunk_buffers, range.start, range.end - range.start)
    }

    /// Additional buffer bytes to include in the stored-chunk allocation bound.
    ///
    /// The MiniBlock planner takes the maximum of the selected decoded size and the
    /// stored chunk size plus this allowance before accounting for allocation growth.
    /// The default preserves existing codec bounds. Returns `None` if the allowance
    /// cannot be represented.
    ///
    /// ```
    /// use lance_encoding::{
    ///     compression::MiniBlockDecompressor,
    ///     encodings::physical::binary::BinaryMiniBlockDecompressor,
    ///     format::{EncodingUtils, metadata::Variable},
    /// };
    /// let decoder = BinaryMiniBlockDecompressor::from_variable(&Variable {
    ///     offsets: Some(Box::new(EncodingUtils::range(32, 0, 3))),
    /// })?;
    /// // Two four-byte output offsets are allocated separately from value bytes.
    /// assert_eq!(decoder.stored_chunk_allocation_overhead(1), Some(8));
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    fn stored_chunk_allocation_overhead(&self, _num_values: u64) -> Option<u64> {
        Some(0)
    }

    /// Returns a conservative decoded byte bound using only the lengths of this
    /// codec's input buffers, for example after an outer General wrapper.
    ///
    /// The range has the same meaning as in [`Self::decoded_bytes_from_chunk`].
    /// Unlike that method, this cannot inspect offsets or other buffer contents,
    /// so it may bound the whole chunk even for a partial selection. Returns
    /// `None` when lengths alone cannot bound expansion by this codec.
    ///
    /// ```
    /// use lance_encoding::compression::MiniBlockDecompressor;
    /// use lance_encoding::encodings::physical::binary::BinaryMiniBlockDecompressor;
    ///
    /// let decoder = BinaryMiniBlockDecompressor::new(32)?;
    /// // The 64-byte chunk includes the offset table and values for this selection.
    /// assert_eq!(decoder.decoded_bytes_from_buffer_sizes(&[64], 1, 2), Some(64));
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    fn decoded_bytes_from_buffer_sizes(
        &self,
        _buffer_sizes: &[u64],
        _offset_in_chunk: u64,
        _num_rows: u64,
    ) -> Option<u64> {
        None
    }
}

pub trait FixedPerValueDecompressor: std::fmt::Debug + Send + Sync {
    /// Decompress one or more values
    fn decompress(&self, data: FixedWidthDataBlock, num_values: u64) -> Result<DataBlock>;

    /// Whether every decoded value is explicitly all-null, independent of input.
    /// This lets field planning account for schema-based null materialization.
    fn is_all_null(&self) -> bool {
        false
    }

    /// A conservative bound on decoded DataBlock buffers. Unlike
    /// `decoded_size_bytes`, this need not describe an exact builder reservation.
    /// Logical field restoration accounts for Arrow offsets and validity separately.
    fn decoded_size_bound(&self, num_values: u64) -> Option<u64> {
        self.decoded_size_bytes(num_values)
    }

    /// Estimated inline + owned heap memory footprint of this decompressor.
    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of_val(self)
    }
    /// The number of bits in each value
    ///
    /// Currently (and probably long term) this must be a multiple of 8
    fn bits_per_value(&self) -> u64;

    /// Returns the exact aggregate decoded size when it is determined solely by the value count.
    ///
    /// Implementations should only return `Some` when this aggregate estimate can be used by
    /// [`DataBlockBuilder`] to preallocate the decoded output
    /// exactly. Outputs with multiple buffers or whose layout-dependent allocation cannot be
    /// represented by one aggregate estimate should return `None`.
    fn decoded_size_bytes(&self, _num_values: u64) -> Option<u64> {
        None
    }
}

/// Destination offsets for a variable-width decode, including the initial zero.
#[derive(Debug)]
pub enum VariableWidthOffsets {
    /// Offsets for Binary and Utf8.
    U32(Vec<u32>),
    /// Offsets for LargeBinary and LargeUtf8.
    U64(Vec<u64>),
}

pub trait VariablePerValueDecompressor: std::fmt::Debug + Send + Sync {
    /// Decompress one or more values
    fn decompress(&self, data: VariableWidthBlock) -> Result<DataBlock>;

    /// Estimated inline + owned heap memory footprint of this decompressor.
    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of_val(self)
    }

    /// Returns the exact number of bytes that [`Self::decompress_into`] will append
    /// to `out_data` for the values delimited by `offsets` in `data`.
    ///
    /// `offsets` must contain 0-based little-endian `bits_per_offset`-bit offsets
    /// (`32` or `64`) into `data`.
    ///
    /// Returns `None` when direct append is unsupported or when an exact output size
    /// cannot be determined without decompressing.
    ///
    /// Implementations returning `Some` must also implement [`Self::decompress_into`]
    /// and append the exact reported byte count.
    fn appended_size(&self, _data: &[u8], _offsets: &[u8], _bits_per_offset: u8) -> Option<u64> {
        None
    }

    /// Decompresses the values in `data` into `out_data` and appends their end offsets,
    /// measured from the start of `out_data`, to `out_offsets`.
    ///
    /// Callers must pass an `out_offsets` variant matching `data.bits_per_offset`
    /// that already contains the initial starting offset, and `data.offsets` must
    /// contain 0-based offsets into `data.data`.
    ///
    /// # Errors
    ///
    /// Returns `Error::NotSupported` when direct append is unsupported,
    /// `Error::InvalidInput` if `out_offsets` does not match `data.bits_per_offset`,
    /// or a corruption/decompression error if `data` is invalid. On error,
    /// `out_data` and `out_offsets` may be partially modified.
    fn decompress_into(
        &self,
        _data: VariableWidthBlock,
        _out_data: &mut Vec<u8>,
        _out_offsets: &mut VariableWidthOffsets,
    ) -> Result<()> {
        Err(lance_core::Error::not_supported(
            "Direct variable-width decompression is not supported".to_string(),
        ))
    }

    /// Whether every buffer returned by `decompress` is newly allocated, never a
    /// view of the input, on all paths.
    ///
    /// Full-zip decoding copies a batch's input out of the page buffer unless this
    /// is true, so that output batches never keep the whole page alive.
    fn allocates_output(&self) -> bool {
        false
    }

    /// Returns an exact count or conservative upper bound on the total decompressed
    /// size for a slice of `num_values` compressed values.
    ///
    /// `data` is the raw byte buffer covering exactly those values (pre-rebased).
    /// `offsets_bytes` is the corresponding slice of the offsets buffer
    /// (`offset_starts[start]..offset_starts[end] + bytes_per_offset`), and
    /// `bits_per_offset` is either 32 or 64.
    ///
    /// The offsets let implementations iterate per-value frames to read embedded
    /// size headers (LZ4, Zstd), or apply a fixed multiplier (FSST, plain).
    ///
    /// Returns `None` when no exact count or reliable upper bound is available.
    fn decompressed_size(
        &self,
        _data: &[u8],
        _offsets_bytes: &[u8],
        _bits_per_offset: u8,
    ) -> Option<u64> {
        None
    }
}

pub trait BlockDecompressor: std::fmt::Debug + Send + Sync {
    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock>;

    /// Whether this codec consumes one payload buffer.
    fn requires_payload(&self) -> bool {
        true
    }

    /// Inspect a block for an exact payload-derived value count when supported.
    ///
    /// This must not materialize the decoded values. `None` means the encoding requires an
    /// external count or cannot safely prove one from this payload.
    fn infer_num_values(&self, _data: &LanceBuffer) -> Result<Option<u64>> {
        Ok(None)
    }

    /// Recover a legacy structural level count whose u16 header wrapped modulo 65536.
    ///
    /// Unlike [`Self::infer_num_values`], the payload alone does not identify the count;
    /// the declared residue selects among the layouts the payload size allows. Returns an
    /// exact count only when the codec can prove a unique one without decoding or
    /// allocating. Unsupported codecs return `None`; inconsistent supported layouts return
    /// an error. Only called for mini-block structural levels.
    fn infer_u16_wrapped_count(
        &self,
        _data: &LanceBuffer,
        _declared_count: u16,
    ) -> Result<Option<u64>> {
        Ok(None)
    }
    /// Decode a single `u16` value at `index` from a block of `num_values` elements
    /// without materializing the rest of the block.
    ///
    /// Returns `None` when this codec does not support single-element random access.
    fn decompress_single_u16(
        &self,
        _data: &[u8],
        _num_values: u64,
        _index: usize,
    ) -> Option<Result<u16>> {
        None
    }

    /// Decode a single fixed-width element at `index` directly into `out`
    /// without materializing the rest of the block.
    ///
    /// Returns `None` when this codec does not support direct single-element access.
    fn decompress_single_fixed(
        &self,
        _data: &[u8],
        _num_values: u64,
        _index: usize,
        _out: &mut [u8],
    ) -> Option<Result<()>> {
        None
    }
}

pub(crate) fn require_block_payload(data: Option<LanceBuffer>, codec: &str) -> Result<LanceBuffer> {
    data.ok_or_else(|| Error::invalid_input(format!("{codec} requires one payload")))
}

pub(crate) fn require_no_block_payload(data: Option<LanceBuffer>, codec: &str) -> Result<()> {
    if data.is_some() {
        return Err(Error::invalid_input(format!("{codec} expects no payload")));
    }
    Ok(())
}

/// Checks an `InlineBitpacking` description before any payload is read, so an empty block,
/// which the decoder returns without reading its buffer, cannot carry an invalid width.
fn validate_inline_bitpacking(
    description: &crate::format::metadata::InlineBitpacking,
) -> Result<()> {
    let width = description.uncompressed_bits_per_value;
    if !matches!(width, 8 | 16 | 32 | 64 | 128) {
        return Err(Error::invalid_input(format!(
            "Inline bitpacking requires an 8, 16, 32, 64, or 128-bit width, got {width}"
        )));
    }
    Ok(())
}

pub trait DecompressionStrategy: std::fmt::Debug + Send + Sync {
    fn create_miniblock_decompressor(
        &self,
        description: &CompressiveEncoding,
        decompression_strategy: &dyn DecompressionStrategy,
    ) -> Result<Box<dyn MiniBlockDecompressor>>;

    fn create_fixed_per_value_decompressor(
        &self,
        description: &CompressiveEncoding,
    ) -> Result<Box<dyn FixedPerValueDecompressor>>;

    fn create_variable_per_value_decompressor(
        &self,
        description: &CompressiveEncoding,
    ) -> Result<Box<dyn VariablePerValueDecompressor>>;

    fn create_block_decompressor(
        &self,
        description: &CompressiveEncoding,
    ) -> Result<Box<dyn BlockDecompressor>>;
}

#[derive(Debug, Default)]
pub struct DefaultDecompressionStrategy {}

impl DecompressionStrategy for DefaultDecompressionStrategy {
    fn create_miniblock_decompressor(
        &self,
        description: &CompressiveEncoding,
        decompression_strategy: &dyn DecompressionStrategy,
    ) -> Result<Box<dyn MiniBlockDecompressor>> {
        let compression = description.compression.as_ref().ok_or_else(|| {
            Error::invalid_input("Mini-block encoding is missing its compression variant")
        })?;
        match compression {
            Compression::Flat(flat) => {
                if flat.bits_per_value == 0 {
                    return Err(Error::invalid_input(
                        "Flat mini-block requires a positive bit width",
                    ));
                }
                Ok(Box::new(ValueDecompressor::from_flat(flat)))
            }
            #[cfg(feature = "bitpacking")]
            Compression::InlineBitpacking(description) => {
                validate_inline_bitpacking(description)?;
                Ok(Box::new(InlineBitpacking::from_description(description)))
            }
            #[cfg(not(feature = "bitpacking"))]
            Compression::InlineBitpacking(_) => Err(Error::not_supported_source(
                "this runtime was not built with bitpacking support".into(),
            )),
            #[cfg(feature = "bitpacking")]
            Compression::IntegerBitpacking(description) => Ok(Box::new(
                IntegerMiniBlockDecompressor::new(description.bits_per_value)?,
            )),
            #[cfg(not(feature = "bitpacking"))]
            Compression::IntegerBitpacking(_) => Err(Error::not_supported_source(
                "this runtime was not built with bitpacking support".into(),
            )),
            Compression::Variable(variable) => Ok(Box::new(
                BinaryMiniBlockDecompressor::from_variable(variable)?,
            )),
            Compression::Fsst(description) => {
                if description.symbol_table.is_empty()
                    || !matches!(
                        description
                            .values
                            .as_deref()
                            .and_then(|v| v.compression.as_ref()),
                        Some(Compression::Variable(_))
                    )
                {
                    return Err(Error::invalid_input(
                        "FSST requires a symbol table and Variable values",
                    ));
                }
                let inner_decompressor = decompression_strategy.create_miniblock_decompressor(
                    description.values.as_ref().ok_or_else(|| {
                        Error::invalid_input("FSST mini-block encoding is missing its values codec")
                    })?,
                    decompression_strategy,
                )?;
                Ok(Box::new(FsstMiniBlockDecompressor::new(
                    description,
                    inner_decompressor,
                )))
            }
            Compression::PackedStruct(description) => Ok(Box::new(
                PackedStructFixedWidthMiniBlockDecompressor::try_new(description)?,
            )),
            Compression::VariablePackedStruct(_) => Err(Error::not_supported_source(
                "variable packed struct decoding is not yet implemented".into(),
            )),
            Compression::FixedSizeList(fsl) => Ok(Box::new(ValueDecompressor::from_fsl(fsl)?)),
            Compression::Rle(rle) => Ok(Box::new(create_rle_decompressor(
                rle,
                decompression_strategy,
            )?)),
            Compression::ByteStreamSplit(bss) => {
                // Stable descriptors only carry 32 or 64; see `format::stable`.
                if !matches!(bss.bits_per_value, 16 | 32 | 64) {
                    return Err(Error::invalid_input(format!(
                        "ByteStreamSplit requires 16, 32, or 64 bits per value, got {}",
                        bss.bits_per_value
                    )));
                }
                Ok(Box::new(ByteStreamSplitDecompressor::new(
                    bss.bits_per_value as usize,
                )))
            }
            Compression::Alp(description) => Ok(Box::new(
                AlpMiniBlockDecompressor::from_description(description)?,
            )),
            #[cfg(feature = "pcodec")]
            Compression::Pcodec(description) => Ok(Box::new(
                PcodecMiniBlockDecompressor::from_description(description)?,
            )),
            #[cfg(not(feature = "pcodec"))]
            Compression::Pcodec(_) => Err(Error::not_supported_source(
                "Cannot read Pcodec-compressed values because this Lance binary was built without \
                 the `pcodec` Cargo feature. Use a build with `lance-encoding/pcodec` enabled."
                    .into(),
            )),
            Compression::General(general) => {
                let values = general.values.as_ref().ok_or_else(|| {
                    Error::invalid_input("GeneralMiniBlock missing inner encoding")
                })?;
                if matches!(values.compression, Some(Compression::IntegerBitpacking(_))) {
                    return Err(Error::invalid_input(
                        "Integer bitpacking requires direct chunked values",
                    ));
                }
                let inner_decompressor =
                    self.create_miniblock_decompressor(values, decompression_strategy)?;

                // Parse compression config
                let compression = general.compression.as_ref().ok_or_else(|| {
                    Error::invalid_input("GeneralMiniBlock missing compression config")
                })?;

                let scheme = compression.scheme().try_into()?;

                let compression_config = CompressionConfig::new(scheme, compression.level);

                Ok(Box::new(GeneralMiniBlockDecompressor::new(
                    inner_decompressor,
                    compression_config,
                )))
            }
            compression @ (Compression::Range(_) | Compression::MonotonicDelta(_)) => {
                Err(Error::not_supported_source(
                    format!(
                        "{} compression is only supported in block positions",
                        compression_name(compression)
                    )
                    .into(),
                ))
            }
            other => Err(Error::not_supported_source(
                format!(
                    "{} is not supported for mini-block decompression",
                    compression_name(other)
                )
                .into(),
            )),
        }
    }

    fn create_fixed_per_value_decompressor(
        &self,
        description: &CompressiveEncoding,
    ) -> Result<Box<dyn FixedPerValueDecompressor>> {
        let compression = description.compression.as_ref().ok_or_else(|| {
            Error::invalid_input("Fixed per-value encoding is missing its compression variant")
        })?;
        match compression {
            Compression::Constant(constant) => Ok(Box::new(ConstantDecompressor::new(
                constant
                    .value
                    .as_ref()
                    .map(|v| LanceBuffer::from_bytes(v.clone(), 1)),
            ))),
            Compression::Flat(flat) => Ok(Box::new(ValueDecompressor::from_flat(flat))),
            Compression::FixedSizeList(fsl) => Ok(Box::new(ValueDecompressor::from_fsl(fsl)?)),
            Compression::AxisDelta(delta) => Ok(Box::new(AxisDeltaDecompressor::try_new(delta)?)),
            Compression::PackedStruct(description) => Ok(Box::new(
                PackedStructFixedPerValueDecompressor::new(description)?,
            )),
            other => Err(Error::not_supported_source(
                format!(
                    "{} is not supported for fixed per-value decompression",
                    compression_name(other)
                )
                .into(),
            )),
        }
    }

    fn create_variable_per_value_decompressor(
        &self,
        description: &CompressiveEncoding,
    ) -> Result<Box<dyn VariablePerValueDecompressor>> {
        let compression = description.compression.as_ref().ok_or_else(|| {
            Error::invalid_input("Variable per-value encoding is missing its compression variant")
        })?;
        match compression {
            Compression::Variable(variable) => {
                let offsets = variable.offsets.as_ref().ok_or_else(|| {
                    Error::invalid_input("Variable per-value encoding is missing offsets")
                })?;
                let Compression::Flat(offsets) = offsets.compression.as_ref().ok_or_else(|| {
                    Error::invalid_input(
                        "Variable per-value offsets are missing a compression variant",
                    )
                })?
                else {
                    return Err(Error::invalid_input(
                        "Variable per-value compression only supports Flat offsets",
                    ));
                };
                if offsets.bits_per_value >= u8::MAX as u64 {
                    return Err(Error::invalid_input(format!(
                        "Variable per-value offset width {} does not fit u8",
                        offsets.bits_per_value
                    )));
                }
                Ok(Box::new(VariableDecoder::default()))
            }
            Compression::Fsst(fsst) => Ok(Box::new(FsstPerValueDecompressor::new(
                LanceBuffer::from_bytes(fsst.symbol_table.clone(), 1),
                Box::new(VariableDecoder::default()),
            ))),
            Compression::General(general) => {
                let compression = general.compression.as_ref().expect_ok()?;
                if let Some(inner) = general.values.as_deref()
                    && matches!(
                        inner.compression,
                        Some(Compression::FixedSizeList(_) | Compression::AxisDelta(_))
                    )
                {
                    return Ok(Box::new(FixedWidthGeneralPerValueDecompressor::new(
                        self.create_fixed_per_value_decompressor(inner)?,
                        CompressionConfig::new(compression.scheme().try_into()?, compression.level),
                    )));
                }
                Ok(Box::new(CompressedBufferEncoder::from_scheme(
                    compression.scheme(),
                )?))
            }
            Compression::VariablePackedStruct(description) => {
                let mut fields = Vec::with_capacity(description.fields.len());
                for field in &description.fields {
                    let value_encoding = field.value.as_ref().ok_or_else(|| {
                        Error::invalid_input("VariablePackedStruct field is missing value encoding")
                    })?;
                    let decoder = match field.layout.as_ref().ok_or_else(|| {
                        Error::invalid_input("VariablePackedStruct field is missing layout details")
                    })? {
                        crate::format::metadata::variable_packed_struct::field_encoding::Layout::BitsPerValue(
                            bits_per_value,
                        ) => {
                            let decompressor =
                                self.create_fixed_per_value_decompressor(value_encoding)?;
                            VariablePackedStructFieldDecoder {
                                kind: VariablePackedStructFieldKind::Fixed {
                                    bits_per_value: *bits_per_value,
                                    decompressor: Arc::from(decompressor),
                                },
                            }
                        }
                        crate::format::metadata::variable_packed_struct::field_encoding::Layout::BitsPerLength(
                            bits_per_length,
                        ) => {
                            let decompressor =
                                self.create_variable_per_value_decompressor(value_encoding)?;
                            VariablePackedStructFieldDecoder {
                                kind: VariablePackedStructFieldKind::Variable {
                                    bits_per_length: *bits_per_length,
                                    decompressor: Arc::from(decompressor),
                                },
                            }
                        }
                    };
                    fields.push(decoder);
                }
                Ok(Box::new(PackedStructVariablePerValueDecompressor::new(
                    fields,
                )))
            }
            other => Err(Error::not_supported_source(
                format!(
                    "{} is not supported for variable per-value decompression",
                    compression_name(other)
                )
                .into(),
            )),
        }
    }

    fn create_block_decompressor(
        &self,
        description: &CompressiveEncoding,
    ) -> Result<Box<dyn BlockDecompressor>> {
        let compression = description.compression.as_ref().ok_or_else(|| {
            Error::invalid_input("Block encoding is missing its compression variant")
        })?;
        match compression {
            Compression::InlineBitpacking(inline_bitpacking) => {
                validate_inline_bitpacking(inline_bitpacking)?;
                Ok(Box::new(InlineBitpacking::from_description(
                    inline_bitpacking,
                )))
            }
            Compression::Flat(flat) => Ok(Box::new(ValueDecompressor::from_flat(flat))),
            Compression::Constant(constant) => {
                let scalar = constant
                    .value
                    .as_ref()
                    .map(|v| LanceBuffer::from_bytes(v.clone(), 1));
                Ok(Box::new(ConstantDecompressor::new(scalar)))
            }
            Compression::Variable(_) => Ok(Box::new(BinaryBlockDecompressor::default())),
            Compression::FixedSizeList(fsl) => {
                Ok(Box::new(ValueDecompressor::from_fsl(fsl.as_ref())?))
            }
            Compression::OutOfLineBitpacking(out_of_line) => Ok(Box::new(
                OutOfLineBitpacking::from_description(out_of_line)?,
            )),
            Compression::General(general) => {
                let inner_desc = general
                    .values
                    .as_ref()
                    .ok_or_else(|| {
                        Error::invalid_input("General compression missing inner encoding")
                    })?
                    .as_ref();
                let inner_decompressor = self.create_block_decompressor(inner_desc)?;

                let compression = general.compression.as_ref().ok_or_else(|| {
                    Error::invalid_input("General compression missing compression config")
                })?;
                let scheme = compression.scheme().try_into()?;
                let config = CompressionConfig::new(scheme, compression.level);
                if let Some(Compression::FixedSizeList(fsl)) = &inner_desc.compression {
                    let decoder = ValueDecompressor::from_fsl(fsl)?;
                    return Ok(Box::new(FixedWidthGeneralBlockDecompressor::new(
                        inner_decompressor,
                        config,
                        FixedPerValueDecompressor::bits_per_value(&decoder),
                    )));
                }
                let general_decompressor =
                    GeneralBlockDecompressor::try_new(inner_decompressor, config)?;

                Ok(Box::new(general_decompressor))
            }
            Compression::Rle(rle) => Ok(Box::new(create_rle_decompressor(rle, self)?)),
            Compression::Range(range) => create_fixed_width_block_decompressor(
                description,
                range.uncompressed_bits_per_value,
            ),
            Compression::MonotonicDelta(delta) => create_fixed_width_block_decompressor(
                description,
                delta.uncompressed_bits_per_value,
            ),
            other => Err(Error::not_supported_source(
                format!(
                    "{} is not supported for block decompression",
                    compression_name(other)
                )
                .into(),
            )),
        }
    }
}

pub(crate) fn infer_fixed_width_block_bits(description: &CompressiveEncoding) -> Result<u64> {
    fn infer(description: &CompressiveEncoding, depth: u8) -> Result<u64> {
        if depth > 2 {
            return Err(Error::invalid_input(
                "Generic block encoding exceeds the supported nesting depth",
            ));
        }
        let compression = description.compression.as_ref().ok_or_else(|| {
            Error::invalid_input("Block encoding is missing its compression variant")
        })?;
        match compression {
            Compression::Flat(flat) => Ok(flat.bits_per_value),
            Compression::Constant(constant) => constant
                .value
                .as_ref()
                .map(|value| value.len() as u64 * 8)
                .ok_or_else(|| Error::invalid_input("Typed Constant is missing its scalar value")),
            Compression::Range(range) => Ok(range.uncompressed_bits_per_value),
            Compression::MonotonicDelta(delta) => Ok(delta.uncompressed_bits_per_value),
            Compression::InlineBitpacking(bitpacking) => Ok(bitpacking.uncompressed_bits_per_value),
            Compression::OutOfLineBitpacking(bitpacking) => {
                Ok(bitpacking.uncompressed_bits_per_value)
            }
            Compression::General(general) => infer(
                general.values.as_deref().ok_or_else(|| {
                    Error::invalid_input("General block compression is missing its values encoding")
                })?,
                depth + 1,
            ),
            Compression::Rle(rle) => infer(
                rle.values.as_deref().ok_or_else(|| {
                    Error::invalid_input("RLE compression is missing its values encoding")
                })?,
                depth + 1,
            ),
            Compression::Dictionary(dictionary) => infer(
                dictionary.items.as_deref().ok_or_else(|| {
                    Error::invalid_input("Dictionary is missing its items encoding")
                })?,
                depth + 1,
            ),
            other => Err(Error::invalid_input(format!(
                "Cannot infer fixed-width output from {}",
                compression_name(other)
            ))),
        }
    }

    let bits = infer(description, 0)?;
    if !matches!(bits, 32 | 64) {
        return Err(Error::invalid_input(format!(
            "Generic block offsets require 32 or 64-bit values, got {bits}"
        )));
    }
    Ok(bits)
}

/// Builds the bounded decoder tree used by generic unsigned block sequences.
///
/// This is intentionally separate from [`DecompressionStrategy::create_block_decompressor`]:
/// stable 2.1/2.2 block readers keep their existing grammar and framing, while
/// the 2.3 offset and sparse containers opt into this typed grammar explicitly.
/// The expected output width must be 32 or 64 bits. Construction validates the
/// codec tree; payloads are checked by [`BlockDecompressor::decompress`].
///
/// ```
/// use lance_encoding::{compression::create_fixed_width_block_decompressor, format::EncodingUtils};
///
/// let decoder = create_fixed_width_block_decompressor(&EncodingUtils::flat(32), 32)?;
/// assert!(decoder.requires_payload());
/// # Ok::<(), lance_core::Error>(())
/// ```
pub fn create_fixed_width_block_decompressor(
    description: &CompressiveEncoding,
    expected_bits_per_value: u64,
) -> Result<Box<dyn BlockDecompressor>> {
    if !matches!(expected_bits_per_value, 32 | 64) {
        return Err(Error::invalid_input(format!(
            "Generic block decoding only supports 32 or 64-bit values, got {expected_bits_per_value}"
        )));
    }
    create_fixed_width_block_decompressor_inner(description, expected_bits_per_value, true)
}

/// Validates a generic unsigned block descriptor with its container-owned cardinality.
///
/// This grammar is for unstable 2.3 containers. Empty sequences require a Constant
/// with no scalar. Payload framing and decoded values are checked when the block is read.
pub fn validate_fixed_width_block_sequence(
    description: &CompressiveEncoding,
    bits_per_value: u64,
    num_values: u64,
) -> Result<()> {
    crate::encodings::physical::sequence::SequenceDecoder::try_new(
        description,
        bits_per_value,
        num_values,
    )
    .map(|_| ())
}

fn create_fixed_width_block_decompressor_inner(
    description: &CompressiveEncoding,
    expected_bits_per_value: u64,
    allow_composite: bool,
) -> Result<Box<dyn BlockDecompressor>> {
    let compression = description
        .compression
        .as_ref()
        .ok_or_else(|| Error::invalid_input("Block encoding is missing its compression variant"))?;
    match compression {
        Compression::Flat(flat) => {
            if flat.bits_per_value != expected_bits_per_value {
                return Err(Error::invalid_input(format!(
                    "Flat declares {}-bit values, expected {expected_bits_per_value}",
                    flat.bits_per_value
                )));
            }
            Ok(Box::new(ValueDecompressor::from_flat(flat)))
        }
        Compression::Constant(constant) => {
            let value = constant
                .value
                .as_ref()
                .map(|_| decode_fixed_width_constant(constant, expected_bits_per_value))
                .transpose()?;
            Ok(Box::new(ConstantBlockDecompressor::new(
                expected_bits_per_value,
                value,
            )))
        }
        Compression::Range(range) => {
            if range.uncompressed_bits_per_value != expected_bits_per_value {
                return Err(Error::invalid_input(format!(
                    "Range declares {}-bit values, expected {expected_bits_per_value}",
                    range.uncompressed_bits_per_value
                )));
            }
            Ok(Box::new(RangeDecompressor::new(
                expected_bits_per_value,
                range.start,
                range.step,
            )))
        }
        Compression::InlineBitpacking(bitpacking) => {
            if bitpacking.uncompressed_bits_per_value != expected_bits_per_value {
                return Err(Error::invalid_input(format!(
                    "Inline bitpacking declares {}-bit values, expected {expected_bits_per_value}",
                    bitpacking.uncompressed_bits_per_value
                )));
            }
            #[cfg(feature = "bitpacking")]
            {
                Ok(Box::new(InlineBitpacking::from_description(bitpacking)))
            }
            #[cfg(not(feature = "bitpacking"))]
            {
                Err(Error::not_supported_source(
                    "this runtime was not built with bitpacking support".into(),
                ))
            }
        }
        Compression::OutOfLineBitpacking(bitpacking) => {
            if bitpacking.uncompressed_bits_per_value != expected_bits_per_value {
                return Err(Error::invalid_input(format!(
                    "Out-of-line bitpacking declares {}-bit values, expected {expected_bits_per_value}",
                    bitpacking.uncompressed_bits_per_value
                )));
            }
            let compressed_bits = bitpacking.packed_width()?;
            if compressed_bits == 0 || compressed_bits >= expected_bits_per_value {
                return Err(Error::invalid_input(format!(
                    "Out-of-line bitpacking width {compressed_bits} is invalid for {expected_bits_per_value}-bit values"
                )));
            }
            #[cfg(feature = "bitpacking")]
            {
                Ok(Box::new(OutOfLineBitpacking::new(
                    compressed_bits,
                    expected_bits_per_value,
                )))
            }
            #[cfg(not(feature = "bitpacking"))]
            {
                Err(Error::not_supported_source(
                    "this runtime was not built with bitpacking support".into(),
                ))
            }
        }
        Compression::MonotonicDelta(delta) if allow_composite => {
            if delta.uncompressed_bits_per_value != expected_bits_per_value {
                return Err(Error::invalid_input(format!(
                    "MonotonicDelta declares {}-bit values, expected {expected_bits_per_value}",
                    delta.uncompressed_bits_per_value
                )));
            }
            let child = delta.deltas.as_deref().ok_or_else(|| {
                Error::invalid_input("MonotonicDelta is missing its deltas child encoding")
            })?;
            let child =
                create_fixed_width_block_decompressor_inner(child, expected_bits_per_value, false)?;
            Ok(Box::new(DeltaDecompressor::new(
                expected_bits_per_value,
                delta.base,
                child,
            )))
        }
        Compression::General(general) if allow_composite => {
            let child = general.values.as_deref().ok_or_else(|| {
                Error::invalid_input("General block compression is missing its values encoding")
            })?;
            if !matches!(
                child.compression.as_ref(),
                Some(Compression::Flat(flat))
                    if flat.bits_per_value == expected_bits_per_value
            ) {
                return Err(Error::invalid_input(
                    "Generic General compression must wrap plain Flat values",
                ));
            }
            let child =
                create_fixed_width_block_decompressor_inner(child, expected_bits_per_value, false)?;
            let compression = general.compression.as_ref().ok_or_else(|| {
                Error::invalid_input("General block compression is missing its compression config")
            })?;
            let scheme = compression.scheme().try_into()?;
            let config = CompressionConfig::new(scheme, compression.level);
            Ok(Box::new(FixedWidthGeneralBlockDecompressor::new(
                child,
                config,
                expected_bits_per_value,
            )))
        }
        Compression::Rle(rle) if allow_composite => {
            let values = rle.values.as_deref().ok_or_else(|| {
                Error::invalid_input("RLE compression is missing its values encoding")
            })?;
            let run_lengths = rle.run_lengths.as_deref().ok_or_else(|| {
                Error::invalid_input("RLE compression is missing its run-length encoding")
            })?;
            let run_count = match run_lengths.compression.as_ref() {
                Some(Compression::Constant(constant)) => {
                    BlockRleRunCount::ConstantRunLength(decode_fixed_width_constant(constant, 32)?)
                }
                Some(Compression::Range(range)) if range.uncompressed_bits_per_value == 32 => {
                    BlockRleRunCount::RangeRunLengths {
                        start: range.start,
                        step: range.step,
                    }
                }
                _ if matches!(values.compression.as_ref(), Some(Compression::Flat(flat)) if flat.bits_per_value == expected_bits_per_value) => {
                    BlockRleRunCount::FlatValues
                }
                _ if matches!(run_lengths.compression.as_ref(), Some(Compression::Flat(flat)) if flat.bits_per_value == 32) => {
                    BlockRleRunCount::FlatRunLengths
                }
                _ => {
                    return Err(Error::invalid_input(
                        "RLE requires metadata run lengths or one plain Flat child to recover the run count",
                    ));
                }
            };
            let values = create_fixed_width_block_decompressor_inner(
                values,
                expected_bits_per_value,
                false,
            )?;
            let run_lengths = create_fixed_width_block_decompressor_inner(run_lengths, 32, false)?;
            Ok(Box::new(BlockRleDecompressor::try_new(
                expected_bits_per_value,
                values,
                run_lengths,
                run_count,
            )?))
        }
        Compression::Dictionary(dictionary) if allow_composite => {
            let indices = dictionary.indices.as_deref().ok_or_else(|| {
                Error::invalid_input("Dictionary is missing its indices encoding")
            })?;
            let items = dictionary
                .items
                .as_deref()
                .ok_or_else(|| Error::invalid_input("Dictionary is missing its items encoding"))?;
            let indices = create_fixed_width_block_decompressor_inner(indices, 32, false)?;
            let items =
                create_fixed_width_block_decompressor_inner(items, expected_bits_per_value, false)?;
            Ok(Box::new(BlockDictionaryDecompressor::try_new(
                expected_bits_per_value,
                dictionary.num_dictionary_items,
                indices,
                items,
            )?))
        }
        other => Err(Error::invalid_input(format!(
            "{} is not allowed at this position in a generic block encoding",
            compression_name(other)
        ))),
    }
}

fn decode_fixed_width_constant(
    constant: &crate::format::metadata::Constant,
    bits_per_value: u64,
) -> Result<u64> {
    let value = constant
        .value
        .as_ref()
        .ok_or_else(|| Error::invalid_input("Typed Constant is missing its scalar value"))?;
    let expected_bytes = usize::try_from(bits_per_value / 8)
        .map_err(|_| Error::invalid_input("Constant scalar width does not fit usize"))?;
    if value.len() != expected_bytes {
        return Err(Error::invalid_input(format!(
            "Constant scalar has {} bytes, expected {expected_bytes}",
            value.len()
        )));
    }
    Ok(match bits_per_value {
        32 => u64::from(u32::from_le_bytes(
            value
                .as_ref()
                .try_into()
                .expect("constant width was checked"),
        )),
        64 => u64::from_le_bytes(
            value
                .as_ref()
                .try_into()
                .expect("constant width was checked"),
        ),
        _ => {
            return Err(Error::invalid_input(format!(
                "Constant only supports 32 or 64-bit values, got {bits_per_value}"
            )));
        }
    })
}

pub(crate) fn validate_delta_child_encoding(
    child: &CompressiveEncoding,
    expected_bits_per_value: u64,
) -> Result<()> {
    let child_bits_per_value = match child.compression.as_ref() {
        Some(Compression::Flat(flat)) => flat.bits_per_value,
        Some(Compression::Constant(constant)) => {
            decode_fixed_width_constant(constant, expected_bits_per_value)?;
            expected_bits_per_value
        }
        Some(Compression::Range(range)) => range.uncompressed_bits_per_value,
        Some(Compression::InlineBitpacking(bitpacking)) => bitpacking.uncompressed_bits_per_value,
        Some(Compression::OutOfLineBitpacking(bitpacking)) => {
            bitpacking.uncompressed_bits_per_value
        }
        Some(other) => {
            return Err(Error::invalid_input(format!(
                "MonotonicDelta does not support a {} child",
                compression_name(other)
            )));
        }
        None => {
            return Err(Error::invalid_input(
                "MonotonicDelta child is missing its compression variant",
            ));
        }
    };
    if child_bits_per_value != expected_bits_per_value {
        return Err(Error::invalid_input(format!(
            "MonotonicDelta child declares {child_bits_per_value}-bit values, expected {expected_bits_per_value}"
        )));
    }
    Ok(())
}

pub(crate) fn create_rle_decompressor(
    rle: &crate::format::metadata::Rle,
    decompression_strategy: &dyn DecompressionStrategy,
) -> Result<RleDecompressor> {
    let values = rle
        .values
        .as_ref()
        .ok_or_else(|| Error::invalid_input("RLE compression missing values encoding"))?;
    let run_lengths = rle
        .run_lengths
        .as_ref()
        .ok_or_else(|| Error::invalid_input("RLE compression missing run lengths encoding"))?;

    let values = create_rle_child_decompressor(values, "values", decompression_strategy)?;
    let run_lengths =
        create_rle_child_decompressor(run_lengths, "run lengths", decompression_strategy)?;

    if !matches!(values.bits_per_value(), 8 | 16 | 32 | 64) {
        return Err(Error::invalid_input(format!(
            "RLE compression only supports 8, 16, 32, or 64-bit values, got {}",
            values.bits_per_value()
        )));
    }

    let run_length_width =
        RunLengthWidth::from_bits(run_lengths.bits_per_value()).ok_or_else(|| {
            Error::invalid_input(format!(
                "RLE compression only supports 8, 16, or 32-bit run lengths, got {}",
                run_lengths.bits_per_value()
            ))
        })?;

    if values.requires_num_values() && run_lengths.requires_num_values() {
        return Err(Error::invalid_input(
            "RLE values and run lengths child encodings cannot both require the run count",
        ));
    }

    if values.is_identity() && run_lengths.is_identity() {
        return Ok(RleDecompressor::with_run_length_width(
            values.bits_per_value(),
            run_length_width,
        ));
    }

    Ok(RleDecompressor::with_child_decompressors(
        values.bits_per_value(),
        run_length_width,
        values,
        run_lengths,
    ))
}

fn create_rle_child_decompressor(
    encoding: &CompressiveEncoding,
    role: &str,
    decompression_strategy: &dyn DecompressionStrategy,
) -> Result<RleChildDecompressor> {
    let compression = encoding
        .compression
        .as_ref()
        .ok_or_else(|| Error::invalid_input(format!("RLE {role} missing child compression")))?;
    let (bits_per_value, requires_num_values, needs_decompressor) =
        validate_rle_child_compression(compression, role)?;

    if needs_decompressor {
        Ok(RleChildDecompressor::block(
            bits_per_value,
            decompression_strategy.create_block_decompressor(encoding)?,
            requires_num_values,
        ))
    } else {
        Ok(RleChildDecompressor::flat(bits_per_value))
    }
}

fn validate_rle_child_compression(
    compression: &Compression,
    role: &str,
) -> Result<(u64, bool, bool)> {
    match compression {
        Compression::Flat(flat) => Ok((flat.bits_per_value, false, false)),
        Compression::General(general) => {
            general.compression.as_ref().ok_or_else(|| {
                Error::invalid_input(format!(
                    "RLE {role} general child missing compression config"
                ))
            })?;
            let values = general.values.as_ref().ok_or_else(|| {
                Error::invalid_input(format!("RLE {role} general child missing inner encoding"))
            })?;
            let inner = values.compression.as_ref().ok_or_else(|| {
                Error::invalid_input(format!(
                    "RLE {role} general child missing inner compression"
                ))
            })?;
            let (bits_per_value, requires_num_values) =
                validate_rle_block_child_inner(inner, role)?;
            Ok((bits_per_value, requires_num_values, true))
        }
        Compression::OutOfLineBitpacking(out_of_line) => {
            Ok((out_of_line.uncompressed_bits_per_value, true, true))
        }
        other => Err(Error::invalid_input(format!(
            "RLE {role} only supports flat, general, or out-of-line bitpacking child encodings, got {}",
            compression_name(other)
        ))),
    }
}

fn validate_rle_block_child_inner(compression: &Compression, role: &str) -> Result<(u64, bool)> {
    match compression {
        Compression::Flat(flat) => Ok((flat.bits_per_value, false)),
        Compression::OutOfLineBitpacking(out_of_line) => {
            Ok((out_of_line.uncompressed_bits_per_value, true))
        }
        other => Err(Error::invalid_input(format!(
            "RLE {role} general child only supports flat or out-of-line bitpacking inner encodings, got {}",
            compression_name(other)
        ))),
    }
}

pub(crate) fn compression_name(compression: &Compression) -> &'static str {
    match compression {
        Compression::Flat(_) => "flat",
        Compression::Variable(_) => "variable",
        Compression::Fsst(_) => "fsst",
        Compression::OutOfLineBitpacking(_) => "out-of-line bitpacking",
        Compression::InlineBitpacking(_) => "inline bitpacking",
        Compression::General(_) => "general",
        Compression::Constant(_) => "constant",
        Compression::Dictionary(_) => "dictionary",
        Compression::ByteStreamSplit(_) => "byte stream split",
        Compression::AxisDelta(_) => "axis delta",
        Compression::PackedStruct(_) => "packed struct",
        Compression::FixedSizeList(_) => "fixed-size list",
        Compression::VariablePackedStruct(_) => "variable packed struct",
        Compression::Rle(_) => "rle",
        Compression::Range(_) => "range",
        Compression::MonotonicDelta(_) => "monotonic delta",
        Compression::Alp(_) => "alp",
        Compression::Pcodec(_) => "pcodec",
        Compression::IntegerBitpacking(_) => "integer bitpacking",
        Compression::ShiftedBitpacking(_) => "shifted bitpacking",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::LanceBuffer;
    use crate::compression_config::CompressionParams;
    use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
    #[cfg(all(feature = "lz4", feature = "zstd"))]
    use crate::encodings::logical::primitive::fullzip::PerValueDataBlock;
    use crate::encodings::logical::primitive::miniblock::MiniBlockCompressionContext;
    use crate::format::EncodingUtils;
    use crate::statistics::ComputeStat;
    use crate::testing::{TestEncoding, extract_array_encoding_chain, test_compression_strategy};
    #[cfg(not(feature = "pcodec"))]
    use arrow_array::{ArrayRef, FixedSizeListArray, Float32Array};
    use arrow_schema::{DataType, Field as ArrowField};
    use lance_core::datatypes::FieldId;
    use std::{collections::HashMap, sync::Mutex};

    #[cfg(not(feature = "pcodec"))]
    #[rstest::rstest]
    #[case::direct(None)]
    #[case::wrapped(Some(CompressionScheme::Zstd))]
    fn pcodec_miniblock_read_without_feature(#[case] wrapper: Option<CompressionScheme>) {
        let values = EncodingUtils::pcodec(EncodingUtils::flat(32));
        let encoding = if let Some(scheme) = wrapper {
            EncodingUtils::wrapped(CompressionConfig::new(scheme, None), values).unwrap()
        } else {
            values
        };

        let strategy = DefaultDecompressionStrategy::default();
        let error = strategy
            .create_miniblock_decompressor(&encoding, &strategy)
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        let message = error.to_string();
        assert!(
            message.contains("this Lance binary was built without the `pcodec` Cargo feature"),
            "{message}"
        );
        assert!(message.contains("`lance-encoding/pcodec`"), "{message}");
    }

    #[cfg(not(feature = "pcodec"))]
    #[rstest::rstest]
    #[case::eligible(Some(2.0))]
    #[case::null_item(None)]
    fn pcodec_miniblock_write_without_feature(#[case] second_item: Option<f32>) {
        let item_field = Arc::new(ArrowField::new("item", DataType::Float32, true));
        let items = Arc::new(Float32Array::from(vec![
            Some(1.0),
            second_item,
            Some(3.0),
            Some(4.0),
        ]));
        let array: ArrayRef = Arc::new(FixedSizeListArray::new(item_field, 2, items, None));
        let field = create_test_field("signal", array.data_type().clone());
        let data = DataBlock::from_arrays(&[array], 2);
        let params = CompressionFieldParams {
            compression: Some(PCODEC_COMPRESSION.to_string()),
            ..Default::default()
        };

        let result = try_pcodec_miniblock(&field, &data, &params);
        if second_item.is_none() {
            assert!(result.unwrap().is_none());
            return;
        }
        let error = result.unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        let message = error.to_string();
        assert!(message.contains("field 'signal'"), "{message}");
        assert!(
            message.contains("this Lance binary was built without the `pcodec` Cargo feature"),
            "{message}"
        );
        assert!(message.contains("`lance-encoding/pcodec`"), "{message}");
    }

    #[rstest::rstest]
    #[case(EncodingUtils::flat(0), "positive bit width")]
    #[case(
        EncodingUtils::fsl(0, false, EncodingUtils::flat(32)),
        "dimension must be positive"
    )]
    #[case(
        EncodingUtils::fsl(u64::MAX, false, EncodingUtils::flat(32)),
        "overflows"
    )]
    #[case(EncodingUtils::packed_struct(EncodingUtils::flat(32), vec![16]), "must match")]
    #[case(EncodingUtils::packed_struct(EncodingUtils::flat(1), vec![1]), "positive byte widths")]
    fn mini_block_descriptor_errors_are_owned_by_codecs(
        #[case] encoding: CompressiveEncoding,
        #[case] message: &str,
    ) {
        let strategy = DefaultDecompressionStrategy::default();
        let error = strategy
            .create_miniblock_decompressor(&encoding, &strategy)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn fixed_packed_struct_miniblock_rejects_sub_byte_child() {
        use arrow_array::{ArrayRef, BooleanArray, Int32Array, StructArray};
        use arrow_schema::Fields;

        let fields = Fields::from(vec![
            ArrowField::new("b", DataType::Boolean, false),
            ArrowField::new("i", DataType::Int32, false),
        ]);
        let array = Arc::new(StructArray::new(
            fields,
            vec![
                Arc::new(BooleanArray::from(vec![true, false, true])) as ArrayRef,
                Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
            ],
            None,
        )) as ArrayRef;
        let block = DataBlock::from_arrays(&[array], 3);

        let error = try_fixed_packed_struct_miniblock(&block).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("byte-aligned") && error.to_string().contains("1-bit child"),
            "unexpected error: {error}"
        );
    }

    #[rstest::rstest]
    #[case(EncodingUtils::flat(32), vec![], 1, "buffers")]
    #[case(EncodingUtils::flat(32), vec![vec![0; 3]], 1, "expected 4")]
    #[case(EncodingUtils::fsl(2, true, EncodingUtils::flat(32)), vec![vec![], vec![0; 8]], 1, "expected 1")]
    #[case(EncodingUtils::fsl(2, false, EncodingUtils::flat(32)), vec![vec![]], u64::MAX, "overflows")]
    fn mini_block_payload_errors_are_owned_by_codecs(
        #[case] encoding: CompressiveEncoding,
        #[case] buffers: Vec<Vec<u8>>,
        #[case] count: u64,
        #[case] message: &str,
    ) {
        let strategy = DefaultDecompressionStrategy::default();
        let decoder = strategy
            .create_miniblock_decompressor(&encoding, &strategy)
            .unwrap();
        let error = decoder
            .decompress(buffers.into_iter().map(LanceBuffer::from).collect(), count)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }
    fn strategy(encoding: TestEncoding, params: CompressionParams) -> Arc<dyn CompressionStrategy> {
        test_compression_strategy(encoding, params)
    }

    fn baseline_strategy(params: CompressionParams) -> Arc<dyn CompressionStrategy> {
        strategy(TestEncoding::StructuralU16, params)
    }

    fn selected_block_codec(
        strategy: &Arc<dyn CompressionStrategy>,
        field: &Field,
        data: &DataBlock,
    ) -> (Box<dyn BlockCompressor>, CompressiveEncoding) {
        let compressor = strategy.create_block_compressor(field, data).unwrap();
        let (_, encoding) = compressor.compress(data.clone()).unwrap();
        (compressor, encoding)
    }

    fn miniblock_context() -> MiniBlockCompressionContext {
        MiniBlockCompressionContext::new(0, true, true)
    }

    fn create_test_field(name: &str, data_type: DataType) -> Field {
        let arrow_field = ArrowField::new(name, data_type, true);
        let mut field = Field::try_from(&arrow_field).unwrap();
        field.id = FieldId::UNASSIGNED;
        field
    }

    fn create_fixed_width_block_with_stats(
        bits_per_value: u64,
        num_values: u64,
        run_count: u64,
    ) -> DataBlock {
        // Create varied data to avoid low entropy
        let bytes_per_value = (bits_per_value / 8) as usize;
        let total_bytes = bytes_per_value * num_values as usize;
        let mut data = vec![0u8; total_bytes];

        // Create data with specified run count
        let values_per_run = (num_values / run_count).max(1);
        let mut run_value = 0u8;

        for i in 0..num_values as usize {
            if i % values_per_run as usize == 0 {
                run_value = run_value.wrapping_add(17); // Use prime to get varied values
            }
            // Fill all bytes of the value to create high entropy
            for j in 0..bytes_per_value {
                let byte_offset = i * bytes_per_value + j;
                if byte_offset < data.len() {
                    data[byte_offset] = run_value.wrapping_add(j as u8);
                }
            }
        }

        let mut block = FixedWidthDataBlock {
            bits_per_value,
            data: LanceBuffer::reinterpret_vec(data),
            num_values,
            block_info: BlockInfo::default(),
        };

        // Compute all statistics including BytePositionEntropy
        use crate::statistics::ComputeStat;
        block.compute_stat();

        DataBlock::FixedWidth(block)
    }

    fn create_fixed_width_block(bits_per_value: u64, num_values: u64) -> DataBlock {
        // Create data with some variety to avoid always triggering BSS
        let bytes_per_value = (bits_per_value / 8) as usize;
        let total_bytes = bytes_per_value * num_values as usize;
        let mut data = vec![0u8; total_bytes];

        // Add some variation to the data to make it more realistic
        for i in 0..num_values as usize {
            let byte_offset = i * bytes_per_value;
            if byte_offset < data.len() {
                data[byte_offset] = (i % 256) as u8;
            }
        }

        let mut block = FixedWidthDataBlock {
            bits_per_value,
            data: LanceBuffer::reinterpret_vec(data),
            num_values,
            block_info: BlockInfo::default(),
        };

        // Compute all statistics including BytePositionEntropy
        use crate::statistics::ComputeStat;
        block.compute_stat();

        DataBlock::FixedWidth(block)
    }

    fn rle_run_length_bits(encoding: &CompressiveEncoding) -> u64 {
        let Compression::Rle(rle) = encoding.compression.as_ref().unwrap() else {
            panic!("expected RLE encoding");
        };
        let Compression::Flat(run_lengths) = rle
            .run_lengths
            .as_ref()
            .unwrap()
            .compression
            .as_ref()
            .unwrap()
        else {
            panic!("expected flat run lengths");
        };
        run_lengths.bits_per_value
    }

    fn expect_rle_encoding(encoding: &CompressiveEncoding) -> &crate::format::metadata::Rle {
        match encoding.compression.as_ref().unwrap() {
            Compression::Rle(rle) => rle,
            Compression::General(general) => {
                let inner = general.values.as_ref().unwrap();
                let Compression::Rle(rle) = inner.compression.as_ref().unwrap() else {
                    panic!("expected wrapped RLE encoding");
                };
                rle
            }
            other => panic!("expected RLE encoding, got {}", compression_name(other)),
        }
    }

    fn create_variable_width_block(
        bits_per_offset: u8,
        num_values: u64,
        avg_value_size: usize,
    ) -> DataBlock {
        use crate::statistics::ComputeStat;

        // Create offsets buffer (num_values + 1 offsets)
        let mut offsets = Vec::with_capacity((num_values + 1) as usize);
        let mut current_offset = 0i64;
        offsets.push(current_offset);

        // Generate offsets with varying value sizes
        for i in 0..num_values {
            let value_size = if avg_value_size == 0 {
                1
            } else {
                ((avg_value_size as i64 + (i as i64 % 8) - 4).max(1) as usize)
                    .min(avg_value_size * 2)
            };
            current_offset += value_size as i64;
            offsets.push(current_offset);
        }

        // Create data buffer with realistic content
        let total_data_size = current_offset as usize;
        let mut data = vec![0u8; total_data_size];

        // Fill data with varied content
        for i in 0..num_values {
            let start_offset = offsets[i as usize] as usize;
            let end_offset = offsets[(i + 1) as usize] as usize;

            let content = (i % 256) as u8;
            for j in 0..end_offset - start_offset {
                data[start_offset + j] = content.wrapping_add(j as u8);
            }
        }

        // Convert offsets to appropriate lance buffer
        let offsets_buffer = match bits_per_offset {
            32 => {
                let offsets_32: Vec<i32> = offsets.iter().map(|&o| o as i32).collect();
                LanceBuffer::reinterpret_vec(offsets_32)
            }
            64 => LanceBuffer::reinterpret_vec(offsets),
            _ => panic!("Unsupported bits_per_offset: {}", bits_per_offset),
        };

        let mut block = VariableWidthBlock {
            data: LanceBuffer::from(data),
            offsets: offsets_buffer,
            bits_per_offset,
            num_values,
            block_info: BlockInfo::default(),
        };

        block.compute_stat();
        DataBlock::VariableWidth(block)
    }

    fn create_fsst_candidate_variable_width_block() -> DataBlock {
        create_variable_width_block(32, 4096, FSST_LEAST_INPUT_MAX_LENGTH as usize + 16)
    }

    #[test]
    fn test_parameter_based_compression() {
        let mut params = CompressionParams::new();

        // Configure RLE for ID columns with BSS explicitly disabled
        params.columns.insert(
            "*_id".to_string(),
            CompressionFieldParams {
                rle_threshold: Some(0.3),
                compression: Some("lz4".to_string()),
                compression_level: None,
                bss: Some(BssMode::Off), // Explicitly disable BSS to test RLE
                alp: None,
                axis_delta: None,
                minichunk_size: None,
            },
        );

        let strategy = baseline_strategy(params);
        let field = create_test_field("user_id", DataType::Int32);

        // Create data with low run count for RLE
        // Use create_fixed_width_block_with_stats which properly sets run count
        let data = create_fixed_width_block_with_stats(32, 1000, 100); // 100 runs out of 1000 values

        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        // Should use RLE due to low threshold (0.3) and low run count (100/1000 = 0.1)
        let debug_str = format!("{:?}", compressor);

        // The compressor should be RLE wrapped in general compression
        assert!(debug_str.contains("GeneralMiniBlockCompressor"));
        assert!(debug_str.contains("RleEncoder"));
    }

    #[test]
    fn test_type_level_parameters() {
        let mut params = CompressionParams::new();

        // Configure all Int32 to use specific settings
        params.types.insert(
            "Int32".to_string(),
            CompressionFieldParams {
                rle_threshold: Some(0.1), // Very low threshold
                compression: Some("zstd".to_string()),
                compression_level: Some(3),
                bss: Some(BssMode::Off), // Disable BSS to test RLE
                alp: None,
                axis_delta: None,
                minichunk_size: None,
            },
        );

        let strategy = baseline_strategy(params);
        let field = create_test_field("some_column", DataType::Int32);
        // Create data with very low run count (50 runs for 1000 values = 0.05 ratio)
        let data = create_fixed_width_block_with_stats(32, 1000, 50);

        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        // Should use RLE due to very low threshold
        assert!(format!("{:?}", compressor).contains("RleEncoder"));
    }

    // Regression for #6626: an all-zero stat segment (e.g. rep/def for a long
    // run of empty lists) used to disable block bitpacking entirely.
    #[test]
    #[cfg(feature = "bitpacking")]
    fn test_block_bitpacks_with_zero_segment() {
        let strategy = baseline_strategy(CompressionParams::default());
        let field = create_test_field("levels", DataType::UInt16);

        // First 1024 zeros, then 1024 ones; max bit width is 1.
        let mut values: Vec<u16> = vec![0; 1024];
        values.extend(std::iter::repeat_n(1u16, 1024));
        let mut block = FixedWidthDataBlock {
            bits_per_value: 16,
            data: LanceBuffer::reinterpret_vec(values),
            num_values: 2048,
            block_info: BlockInfo::default(),
        };
        block.compute_stat();
        let data = DataBlock::FixedWidth(block);

        let compressor = strategy.create_block_compressor(&field, &data).unwrap();
        let debug_str = format!("{:?}", compressor);
        assert!(
            debug_str.contains("OutOfLineBitpacking"),
            "expected OutOfLineBitpacking, got: {debug_str}"
        );
    }

    #[rstest::rstest]
    #[case::runt_tail(1600)]
    #[case::whole_chunks(2048)]
    #[cfg(feature = "bitpacking")]
    fn test_block_skips_full_width_bitpacking(#[case] num_values: usize) {
        let mut block = FixedWidthDataBlock {
            bits_per_value: 64,
            data: LanceBuffer::reinterpret_vec(vec![-1_i64; num_values]),
            num_values: num_values as u64,
            block_info: BlockInfo::default(),
        };
        block.compute_stat();

        assert!(try_bitpacking_block(&DataBlock::FixedWidth(block)).is_none());
    }

    #[test]
    fn test_rle_block_accounts_for_header_before_selecting() {
        let strategy = strategy(TestEncoding::StructuralSparse, CompressionParams::default());
        let field = create_test_field("small_constant", DataType::Int32);
        let values = vec![42i32; 2];
        let mut block = FixedWidthDataBlock {
            bits_per_value: 32,
            data: LanceBuffer::reinterpret_vec(values),
            num_values: 2,
            block_info: BlockInfo::default(),
        };
        block.compute_stat();
        let data = DataBlock::FixedWidth(block);

        let (compressor, encoding) = selected_block_codec(&strategy, &field, &data);

        assert!(format!("{compressor:?}").contains("ValueEncoder"));
        assert!(matches!(
            encoding.compression.as_ref(),
            Some(Compression::Flat(_))
        ));
    }

    #[test]
    #[cfg(feature = "bitpacking")]
    fn test_rle_block_prefers_bitpacking_when_smaller() {
        let strategy = strategy(TestEncoding::StructuralSparse, CompressionParams::default());
        let field = create_test_field("levels", DataType::UInt16);

        let mut values = Vec::with_capacity(2048);
        for run_idx in 0..1024 {
            values.extend(std::iter::repeat_n((run_idx % 2) as u16, 2));
        }
        let mut block = FixedWidthDataBlock {
            bits_per_value: 16,
            data: LanceBuffer::reinterpret_vec(values),
            num_values: 2048,
            block_info: BlockInfo::default(),
        };
        block.compute_stat();
        let data = DataBlock::FixedWidth(block);

        let (compressor, encoding) = selected_block_codec(&strategy, &field, &data);
        let debug_str = format!("{compressor:?}");
        assert!(
            debug_str.contains("OutOfLineBitpacking"),
            "expected OutOfLineBitpacking, got: {debug_str}"
        );
        assert!(matches!(
            encoding.compression.as_ref(),
            Some(Compression::OutOfLineBitpacking(_))
        ));
    }

    #[test]
    #[cfg(feature = "bitpacking")]
    fn test_low_cardinality_prefers_bitpacking_over_rle() {
        let strategy = baseline_strategy(CompressionParams::default());
        let field = create_test_field("int_score", DataType::Int64);

        // Low cardinality values (3/4/5) but with moderate run count:
        // RLE compresses vs raw, yet bitpacking should be smaller.
        let mut values: Vec<u64> = Vec::with_capacity(256);
        for run_idx in 0..64 {
            let value = match run_idx % 3 {
                0 => 3u64,
                1 => 4u64,
                _ => 5u64,
            };
            values.extend(std::iter::repeat_n(value, 4));
        }

        let mut block = FixedWidthDataBlock {
            bits_per_value: 64,
            data: LanceBuffer::reinterpret_vec(values),
            num_values: 256,
            block_info: BlockInfo::default(),
        };

        use crate::statistics::ComputeStat;
        block.compute_stat();

        let data = DataBlock::FixedWidth(block);
        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        let debug_str = format!("{:?}", compressor);
        assert!(
            debug_str.contains("InlineBitpacking"),
            "expected InlineBitpacking, got: {debug_str}"
        );
        assert!(
            !debug_str.contains("RleEncoder"),
            "expected RLE to be skipped when bitpacking is smaller, got: {debug_str}"
        );
    }

    fn check_uncompressed_encoding(encoding: &CompressiveEncoding, variable: bool) {
        let chain = extract_array_encoding_chain(encoding);
        if variable {
            assert_eq!(chain.len(), 2);
            assert_eq!(chain.first().unwrap().as_str(), "variable");
            assert_eq!(chain.get(1).unwrap().as_str(), "flat");
        } else {
            assert_eq!(chain.len(), 1);
            assert_eq!(chain.first().unwrap().as_str(), "flat");
        }
    }

    #[test]
    fn test_none_compression() {
        let mut params = CompressionParams::new();

        // Disable compression for embeddings
        params.columns.insert(
            "embeddings".to_string(),
            CompressionFieldParams {
                compression: Some("none".to_string()),
                ..Default::default()
            },
        );

        let strategy = baseline_strategy(params);
        let field = create_test_field("embeddings", DataType::Float32);
        let fixed_data = create_fixed_width_block(32, 1000);
        let variable_data = create_variable_width_block(32, 10, 32 * 1024);

        // Test miniblock
        let compressor = strategy
            .create_miniblock_compressor(&field, &fixed_data)
            .unwrap();
        let (_block, encoding) = compressor
            .compress(miniblock_context(), fixed_data.clone())
            .unwrap();
        check_uncompressed_encoding(&encoding, false);
        let compressor = strategy
            .create_miniblock_compressor(&field, &variable_data)
            .unwrap();
        let (_block, encoding) = compressor
            .compress(miniblock_context(), variable_data.clone())
            .unwrap();
        check_uncompressed_encoding(&encoding, true);

        // Test pervalue
        let compressor = strategy.create_per_value(&field, &fixed_data).unwrap();
        let (_block, encoding) = compressor.compress(fixed_data).unwrap();
        check_uncompressed_encoding(&encoding, false);
        let compressor = strategy.create_per_value(&field, &variable_data).unwrap();
        let (_block, encoding) = compressor.compress(variable_data).unwrap();
        check_uncompressed_encoding(&encoding, true);
    }

    #[test]
    fn test_field_metadata_none_compression() {
        // Prepare field with metadata for none compression
        let mut arrow_field = ArrowField::new("simple_col", DataType::Binary, true);
        let mut metadata = HashMap::new();
        metadata.insert(COMPRESSION_META_KEY.to_string(), "none".to_string());
        arrow_field = arrow_field.with_metadata(metadata);
        let field = Field::try_from(&arrow_field).unwrap();

        let strategy = baseline_strategy(CompressionParams::new());

        // Test miniblock
        let fixed_data = create_fixed_width_block(32, 1000);
        let variable_data = create_variable_width_block(32, 10, 32 * 1024);

        let compressor = strategy
            .create_miniblock_compressor(&field, &fixed_data)
            .unwrap();
        let (_block, encoding) = compressor
            .compress(miniblock_context(), fixed_data.clone())
            .unwrap();
        check_uncompressed_encoding(&encoding, false);

        let compressor = strategy
            .create_miniblock_compressor(&field, &variable_data)
            .unwrap();
        let (_block, encoding) = compressor
            .compress(miniblock_context(), variable_data.clone())
            .unwrap();
        check_uncompressed_encoding(&encoding, true);

        // Test pervalue
        let compressor = strategy.create_per_value(&field, &fixed_data).unwrap();
        let (_block, encoding) = compressor.compress(fixed_data).unwrap();
        check_uncompressed_encoding(&encoding, false);

        let compressor = strategy.create_per_value(&field, &variable_data).unwrap();
        let (_block, encoding) = compressor.compress(variable_data).unwrap();
        check_uncompressed_encoding(&encoding, true);
    }

    #[test]
    fn test_auto_fsst_disabled_for_binary_fields() {
        let strategy = baseline_strategy(CompressionParams::default());
        let field = create_test_field("bytes", DataType::Binary);
        let variable_data = create_fsst_candidate_variable_width_block();

        let miniblock = strategy
            .create_miniblock_compressor(&field, &variable_data)
            .unwrap();
        let miniblock_debug = format!("{:?}", miniblock);
        assert!(
            miniblock_debug.contains("BinaryMiniBlockEncoder"),
            "expected BinaryMiniBlockEncoder, got: {miniblock_debug}"
        );
        assert!(
            !miniblock_debug.contains("FsstMiniBlockEncoder"),
            "did not expect FsstMiniBlockEncoder, got: {miniblock_debug}"
        );

        let per_value = strategy.create_per_value(&field, &variable_data).unwrap();
        let per_value_debug = format!("{:?}", per_value);
        assert!(
            per_value_debug.contains("VariableEncoder"),
            "expected VariableEncoder, got: {per_value_debug}"
        );
        assert!(
            !per_value_debug.contains("FsstPerValueEncoder"),
            "did not expect FsstPerValueEncoder, got: {per_value_debug}"
        );
    }

    #[test]
    fn test_auto_fsst_still_enabled_for_utf8_fields() {
        let strategy = baseline_strategy(CompressionParams::default());
        let field = create_test_field("text", DataType::Utf8);
        let variable_data = create_fsst_candidate_variable_width_block();

        let miniblock = strategy
            .create_miniblock_compressor(&field, &variable_data)
            .unwrap();
        let miniblock_debug = format!("{:?}", miniblock);
        assert!(
            miniblock_debug.contains("FsstMiniBlockEncoder"),
            "expected FsstMiniBlockEncoder, got: {miniblock_debug}"
        );

        let per_value = strategy.create_per_value(&field, &variable_data).unwrap();
        let per_value_debug = format!("{:?}", per_value);
        assert!(
            per_value_debug.contains("FsstPerValueEncoder"),
            "expected FsstPerValueEncoder, got: {per_value_debug}"
        );
    }

    #[test]
    fn test_explicit_fsst_still_supported_for_binary_fields() {
        let mut params = CompressionParams::new();
        params.columns.insert(
            "bytes".to_string(),
            CompressionFieldParams {
                compression: Some("fsst".to_string()),
                ..Default::default()
            },
        );

        let strategy = baseline_strategy(params);
        let field = create_test_field("bytes", DataType::Binary);
        let variable_data = create_fsst_candidate_variable_width_block();

        let miniblock = strategy
            .create_miniblock_compressor(&field, &variable_data)
            .unwrap();
        let miniblock_debug = format!("{:?}", miniblock);
        assert!(
            miniblock_debug.contains("FsstMiniBlockEncoder"),
            "expected FsstMiniBlockEncoder, got: {miniblock_debug}"
        );

        let per_value = strategy.create_per_value(&field, &variable_data).unwrap();
        let per_value_debug = format!("{:?}", per_value);
        assert!(
            per_value_debug.contains("FsstPerValueEncoder"),
            "expected FsstPerValueEncoder, got: {per_value_debug}"
        );
    }

    #[test]
    #[cfg(feature = "zstd")]
    fn test_compression_level_honored_for_large_per_value() {
        let mut params = CompressionParams::new();
        params.columns.insert(
            "html".to_string(),
            CompressionFieldParams {
                compression: Some("zstd".to_string()),
                compression_level: Some(19),
                ..Default::default()
            },
        );
        let strategy = baseline_strategy(params);
        let field = create_test_field("html", DataType::Utf8);
        let large = create_variable_width_block(32, 64, 40 * 1024);

        let per_value = strategy.create_per_value(&field, &large).unwrap();
        let debug = format!("{per_value:?}");
        assert!(
            debug.contains("ZstdBufferCompressor") && debug.contains("compression_level: 19"),
            "expected zstd level 19 to reach the per-value compressor, got: {debug}"
        );
    }

    #[rstest::rstest]
    #[cfg(all(feature = "lz4", feature = "zstd"))]
    #[case(32, 4096)]
    #[case(64, 4096)]
    #[case(32, 40 * 1024)]
    #[case(64, 40 * 1024)]
    fn test_per_value_explicit_lz4(
        #[case] bits_per_offset: u8,
        #[case] value_size: usize,
        #[values(
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        test_encoding: TestEncoding,
    ) {
        let mut field = create_test_field("body", DataType::Binary);
        field
            .metadata
            .insert(COMPRESSION_META_KEY.to_string(), "lz4".to_string());
        let strategy = strategy(test_encoding, CompressionParams::default());
        let data = create_variable_width_block(bits_per_offset, 16, value_size);
        let compressor = strategy.create_per_value(&field, &data).unwrap();
        let (compressed, encoding) = compressor.compress(data.clone()).unwrap();
        let Some(Compression::General(general)) = encoding.compression.as_ref() else {
            panic!("Expected general per-value compression");
        };
        let expected_scheme = if test_encoding == TestEncoding::StructuralSparse {
            crate::format::pb23::CompressionScheme::Lz4
        } else {
            crate::format::pb23::CompressionScheme::Zstd
        };
        assert_eq!(
            general.compression.as_ref().unwrap().scheme(),
            expected_scheme,
            "encoding={test_encoding}"
        );

        let PerValueDataBlock::Variable(compressed) = compressed else {
            panic!("Expected variable-width compressed values");
        };
        let decoder = DefaultDecompressionStrategy::default()
            .create_variable_per_value_decompressor(&encoding)
            .unwrap();
        let decoded = decoder.decompress(compressed).unwrap();
        let expected = data.as_variable_width().unwrap();
        let actual = decoded.as_variable_width().unwrap();
        assert_eq!(actual.data.as_ref(), expected.data.as_ref());
        assert_eq!(actual.offsets.as_ref(), expected.offsets.as_ref());
    }

    /// Eight values above the per-value threshold, mixed with nulls and empty values.
    fn large_variable_width_values(payload: &str, bits_per_offset: u8) -> DataBlock {
        use rand::{RngCore, SeedableRng, rngs::SmallRng};

        let mut rng = SmallRng::seed_from_u64(42);
        let mut values: Vec<Option<Vec<u8>>> = Vec::new();
        for row in 0..8u32 {
            let value = match payload {
                "random" => {
                    let mut bytes = vec![0u8; 40 * 1024];
                    rng.fill_bytes(&mut bytes);
                    bytes
                }
                "json" => {
                    let mut text = String::new();
                    for item in 0..700 {
                        text.push_str(&format!(
                            r#"{{"row":{row},"item":{item},"name":"user-{}","tags":["a","b"]}},"#,
                            rng.next_u32() % 10_000
                        ));
                    }
                    text.into_bytes()
                }
                "counters" => (0..10 * 1024u32)
                    .flat_map(|i| (row * 7 + i % 500).to_le_bytes())
                    .collect(),
                _ => unreachable!(),
            };
            values.push(Some(value));
            values.push(None);
            values.push(Some(Vec::new()));
        }
        let array: arrow_array::ArrayRef = if bits_per_offset == 32 {
            Arc::new(arrow_array::BinaryArray::from_iter(values))
        } else {
            Arc::new(arrow_array::LargeBinaryArray::from_iter(values))
        };
        let num_values = array.len() as u64;
        let block = DataBlock::from_arrays(&[array], num_values);
        assert!(matches!(block, DataBlock::Nullable(_)));
        let block = block.remove_outer_validity();
        assert!(
            block.expect_single_stat::<UInt64Type>(Stat::MaxLength)
                > PER_VALUE_COMPRESSION_MIN_VALUE_BYTES
        );
        block
    }

    #[rstest::rstest]
    #[case::random_binary(DataType::Binary, "random", None, false)]
    #[case::random_large_binary(DataType::LargeBinary, "random", None, false)]
    #[case::random_utf8(DataType::Utf8, "random", None, false)]
    #[case::random_large_utf8(DataType::LargeUtf8, "random", None, false)]
    #[case::json_utf8(DataType::Utf8, "json", None, true)]
    #[case::json_large_utf8(DataType::LargeUtf8, "json", None, true)]
    #[case::counters_binary(DataType::Binary, "counters", None, true)]
    #[case::counters_large_binary(DataType::LargeBinary, "counters", None, true)]
    #[case::random_explicit_zstd(DataType::Binary, "random", Some("zstd"), true)]
    #[case::random_explicit_fsst(DataType::Utf8, "random", Some("fsst"), true)]
    #[case::json_explicit_none(DataType::Utf8, "json", Some("none"), false)]
    #[cfg(feature = "zstd")]
    fn test_default_per_value_compression_probe(
        #[case] data_type: DataType,
        #[case] payload: &str,
        #[case] requested: Option<&str>,
        #[case] expect_general: bool,
        #[values(
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        test_encoding: TestEncoding,
    ) {
        let bits_per_offset = match data_type {
            DataType::Binary | DataType::Utf8 => 32,
            _ => 64,
        };
        let mut field = create_test_field("values", data_type);
        if let Some(requested) = requested {
            field
                .metadata
                .insert(COMPRESSION_META_KEY.to_string(), requested.to_string());
        }
        let strategy = strategy(test_encoding, CompressionParams::default());
        let data = large_variable_width_values(payload, bits_per_offset);
        let compressor = strategy.create_per_value(&field, &data).unwrap();
        let (compressed, encoding) = compressor.compress(data.clone()).unwrap();

        let chain = extract_array_encoding_chain(&encoding);
        if expect_general {
            assert_eq!(
                chain.first().map(String::as_str),
                Some("general"),
                "{chain:?}"
            );
        } else {
            assert_eq!(chain, ["variable", "flat"], "encoding={test_encoding}");
        }

        let PerValueDataBlock::Variable(compressed) = compressed else {
            panic!("expected variable-width per-value data");
        };
        let expected = data.as_variable_width().unwrap();
        if expect_general && requested.is_none() {
            assert!(
                compressed.data.len() * 100 < expected.data.len() * 85,
                "compressed {} of {} bytes",
                compressed.data.len(),
                expected.data.len()
            );
        }
        let decoder = DefaultDecompressionStrategy::default()
            .create_variable_per_value_decompressor(&encoding)
            .unwrap();
        let decoded = decoder.decompress(compressed).unwrap();
        let actual = decoded.as_variable_width().unwrap();
        assert_eq!(actual.data.as_ref(), expected.data.as_ref());
        assert_eq!(actual.offsets.as_ref(), expected.offsets.as_ref());
    }

    #[rstest::rstest]
    #[case::large_random_prefix_compressible_tail(true)]
    #[case::large_compressible_prefix_random_tail(false)]
    #[cfg(feature = "zstd")]
    fn test_probe_samples_interior_of_multi_megabyte_values(#[case] compressible_tail: bool) {
        use rand::{RngCore, SeedableRng, rngs::SmallRng};

        let mut rng = SmallRng::seed_from_u64(7);
        let values: Vec<Vec<u8>> = (0..2)
            .map(|_| {
                let mut buf = vec![0u8; 2 * 1024 * 1024];
                if compressible_tail {
                    rng.fill_bytes(&mut buf[..64 * 1024]);
                } else {
                    rng.fill_bytes(&mut buf[64 * 1024..]);
                }
                buf
            })
            .collect();
        let array: arrow_array::ArrayRef =
            Arc::new(arrow_array::BinaryArray::from_iter_values(&values));
        let data = DataBlock::from_arrays(&[array], values.len() as u64);
        let field = create_test_field("values", DataType::Binary);
        let strategy = strategy(TestEncoding::StructuralSparse, CompressionParams::default());
        let compressor = strategy.create_per_value(&field, &data).unwrap();
        let (_, encoding) = compressor.compress(data).unwrap();
        let chain = extract_array_encoding_chain(&encoding);
        if compressible_tail {
            assert_eq!(chain.first().map(String::as_str), Some("general"));
        } else {
            assert_eq!(chain, ["variable", "flat"]);
        }
    }

    #[test]
    #[cfg(feature = "zstd")]
    fn test_probe_does_not_double_weight_single_large_outlier() {
        use rand::{RngCore, SeedableRng, rngs::SmallRng};

        let mut rng = SmallRng::seed_from_u64(99);
        let mut values: Vec<Vec<u8>> = Vec::with_capacity(10_001);
        for i in 0..10_000 {
            if i == 1_000 {
                let mut random_blob = vec![0u8; 100 * 1024];
                rng.fill_bytes(&mut random_blob);
                values.push(random_blob);
            }
            values.push(format!("event-{i:06}-{}", "a".repeat(87)).into_bytes());
        }
        let array: arrow_array::ArrayRef =
            Arc::new(arrow_array::BinaryArray::from_iter_values(&values));
        let data = DataBlock::from_arrays(&[array], values.len() as u64);
        let field = create_test_field("values", DataType::Binary);
        let strategy = strategy(TestEncoding::StructuralSparse, CompressionParams::default());
        let compressor = strategy.create_per_value(&field, &data).unwrap();
        let (compressed, encoding) = compressor.compress(data.clone()).unwrap();
        let chain = extract_array_encoding_chain(&encoding);
        assert_eq!(
            chain.first().map(String::as_str),
            Some("general"),
            "mostly-compressible page with a 9% random outlier should still compress"
        );
        let PerValueDataBlock::Variable(compressed) = compressed else {
            panic!("expected variable-width per-value data");
        };
        let expected = data.as_variable_width().unwrap();
        assert!(
            compressed.data.len() * 100 < expected.data.len() * 50,
            "compressed {} of {} bytes",
            compressed.data.len(),
            expected.data.len()
        );
    }

    #[test]
    fn test_parameter_merge_priority() {
        let mut params = CompressionParams::new();

        // Set type-level
        params.types.insert(
            "Int32".to_string(),
            CompressionFieldParams {
                rle_threshold: Some(0.5),
                compression: Some("lz4".to_string()),
                ..Default::default()
            },
        );

        // Set column-level (highest priority)
        params.columns.insert(
            "user_id".to_string(),
            CompressionFieldParams {
                rle_threshold: Some(0.2),
                compression: Some("zstd".to_string()),
                compression_level: Some(6),
                bss: None,
                alp: None,
                axis_delta: None,
                minichunk_size: None,
            },
        );

        // Get merged params
        let merged = params.get_field_params("user_id", &DataType::Int32);

        // Column params should override type params
        assert_eq!(merged.rle_threshold, Some(0.2));
        assert_eq!(merged.compression, Some("zstd".to_string()));
        assert_eq!(merged.compression_level, Some(6));

        // Test field with only type params
        let merged = params.get_field_params("other_field", &DataType::Int32);
        assert_eq!(merged.rle_threshold, Some(0.5));
        assert_eq!(merged.compression, Some("lz4".to_string()));
        assert_eq!(merged.compression_level, None);
    }

    #[test]
    fn test_pattern_matching() {
        let mut params = CompressionParams::new();

        // Configure pattern for log files
        params.columns.insert(
            "log_*".to_string(),
            CompressionFieldParams {
                compression: Some("zstd".to_string()),
                compression_level: Some(6),
                ..Default::default()
            },
        );

        // Should match pattern
        let merged = params.get_field_params("log_messages", &DataType::Utf8);
        assert_eq!(merged.compression, Some("zstd".to_string()));
        assert_eq!(merged.compression_level, Some(6));

        // Should not match
        let merged = params.get_field_params("messages_log", &DataType::Utf8);
        assert_eq!(merged.compression, None);
    }

    #[test]
    fn test_legacy_metadata_support() {
        let params = CompressionParams::new();
        let strategy = baseline_strategy(params);

        // Test field with "none" compression metadata
        let mut metadata = HashMap::new();
        metadata.insert(COMPRESSION_META_KEY.to_string(), "none".to_string());
        let mut field = create_test_field("some_column", DataType::Int32);
        field.metadata = metadata;

        let data = create_fixed_width_block(32, 1000);
        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();

        // Should respect metadata and use ValueEncoder
        assert!(format!("{:?}", compressor).contains("ValueEncoder"));
    }

    #[test]
    fn test_default_behavior() {
        // Empty params should fall back to default behavior
        let params = CompressionParams::new();
        let strategy = baseline_strategy(params);

        let field = create_test_field("random_column", DataType::Int32);
        // Create data with high run count that won't trigger RLE (600 runs for 1000 values = 0.6 ratio)
        let data = create_fixed_width_block_with_stats(32, 1000, 600);

        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        // Should use default strategy's decision
        let debug_str = format!("{:?}", compressor);
        assert!(debug_str.contains("ValueEncoder") || debug_str.contains("InlineBitpacking"));
    }

    #[test]
    fn test_field_metadata_compression() {
        let params = CompressionParams::new();
        let strategy = baseline_strategy(params);

        // Test field with compression metadata
        let mut metadata = HashMap::new();
        metadata.insert(COMPRESSION_META_KEY.to_string(), "zstd".to_string());
        metadata.insert(COMPRESSION_LEVEL_META_KEY.to_string(), "6".to_string());
        let mut field = create_test_field("test_column", DataType::Int32);
        field.metadata = metadata;

        let data = create_fixed_width_block(32, 1000);
        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();

        // Should use zstd with level 6
        let debug_str = format!("{:?}", compressor);
        assert!(debug_str.contains("GeneralMiniBlockCompressor"));
    }

    #[test]
    fn test_field_metadata_rle_threshold() {
        let params = CompressionParams::new();
        let strategy = baseline_strategy(params);

        // Test field with RLE threshold metadata
        let mut metadata = HashMap::new();
        metadata.insert(RLE_THRESHOLD_META_KEY.to_string(), "0.8".to_string());
        metadata.insert(BSS_META_KEY.to_string(), "off".to_string()); // Disable BSS to test RLE
        let mut field = create_test_field("test_column", DataType::Int32);
        field.metadata = metadata;

        // Create data with low run count (e.g., 100 runs for 1000 values = 0.1 ratio)
        // This ensures run_count (100) < num_values * threshold (1000 * 0.8 = 800)
        let data = create_fixed_width_block_with_stats(32, 1000, 100);

        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();

        // Should use RLE because run_count (100) < num_values * threshold (800)
        let debug_str = format!("{:?}", compressor);
        assert!(debug_str.contains("RleEncoder"));
    }

    #[test]
    fn test_rle_v2_miniblock_selects_u16_run_lengths() {
        let mut metadata = HashMap::new();
        metadata.insert(RLE_THRESHOLD_META_KEY.to_string(), "1.0".to_string());
        metadata.insert(BSS_META_KEY.to_string(), "off".to_string());
        let mut field = create_test_field("test_column", DataType::Int32);
        field.metadata = metadata;

        let values = vec![7i32; 1000];
        let mut data = FixedWidthDataBlock {
            bits_per_value: 32,
            data: LanceBuffer::reinterpret_vec(values),
            num_values: 1000,
            block_info: BlockInfo::default(),
        };
        data.compute_stat();
        let data = DataBlock::FixedWidth(data);

        let strategy = strategy(TestEncoding::StructuralSparse, CompressionParams::default());
        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        let (_compressed, encoding) = compressor.compress(miniblock_context(), data).unwrap();
        assert_eq!(rle_run_length_bits(&encoding), 16);
    }

    #[test]
    fn test_rle_v2_miniblock_keeps_u8_run_lengths_before_v2_3() {
        for version in [TestEncoding::StructuralU16, TestEncoding::StructuralU32] {
            let mut metadata = HashMap::new();
            metadata.insert(RLE_THRESHOLD_META_KEY.to_string(), "1.0".to_string());
            metadata.insert(BSS_META_KEY.to_string(), "off".to_string());
            let mut field = create_test_field("test_column", DataType::Int32);
            field.metadata = metadata;

            let values = vec![7i32; 1000];
            let mut data = FixedWidthDataBlock {
                bits_per_value: 32,
                data: LanceBuffer::reinterpret_vec(values),
                num_values: 1000,
                block_info: BlockInfo::default(),
            };
            data.compute_stat();
            let data = DataBlock::FixedWidth(data);

            let strategy = strategy(version, CompressionParams::default());
            let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
            let (_compressed, encoding) = compressor.compress(miniblock_context(), data).unwrap();
            assert_eq!(rle_run_length_bits(&encoding), 8, "version={version}");
        }
    }

    #[test]
    fn test_rle_v2_uses_selected_width_cost_before_bitpacking() {
        let mut metadata = HashMap::new();
        metadata.insert(RLE_THRESHOLD_META_KEY.to_string(), "1.0".to_string());
        metadata.insert(BSS_META_KEY.to_string(), "off".to_string());
        let mut field = create_test_field("test_column", DataType::Int32);
        field.metadata = metadata;

        let values = vec![0i32; 4096];
        let mut data = FixedWidthDataBlock {
            bits_per_value: 32,
            data: LanceBuffer::reinterpret_vec(values),
            num_values: 4096,
            block_info: BlockInfo::default(),
        };
        data.compute_stat();
        let data = DataBlock::FixedWidth(data);

        let strategy = strategy(TestEncoding::StructuralSparse, CompressionParams::default());
        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        let debug_str = format!("{compressor:?}");
        assert!(debug_str.contains("RleEncoder"));

        let (_compressed, encoding) = compressor.compress(miniblock_context(), data).unwrap();
        assert_eq!(rle_run_length_bits(&encoding), 16);
    }

    #[test]
    fn test_rle_v2_sorted_dictionary_indices_select_u16_run_lengths() {
        let field = create_test_field("dict_indices", DataType::Int32);

        let mut values = Vec::with_capacity(1_200);
        for value in 0..4 {
            values.extend(std::iter::repeat_n(value, 300));
        }
        let mut data = FixedWidthDataBlock {
            bits_per_value: 32,
            data: LanceBuffer::reinterpret_vec(values),
            num_values: 1_200,
            block_info: BlockInfo::default(),
        };
        data.compute_stat();
        let data = DataBlock::FixedWidth(data);

        let strategy = strategy(TestEncoding::StructuralSparse, CompressionParams::default());
        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        let (_compressed, encoding) = compressor.compress(miniblock_context(), data).unwrap();
        assert_eq!(rle_run_length_bits(&encoding), 16);
    }

    #[test]
    fn test_rle_v2_short_runs_keep_u8_run_lengths() {
        let field = create_test_field("dict_indices", DataType::Int32);

        let mut values = Vec::with_capacity(1_280);
        for value in 0..10 {
            values.extend(std::iter::repeat_n(value, 128));
        }
        let mut data = FixedWidthDataBlock {
            bits_per_value: 32,
            data: LanceBuffer::reinterpret_vec(values),
            num_values: 1_280,
            block_info: BlockInfo::default(),
        };
        data.compute_stat();
        let data = DataBlock::FixedWidth(data);

        let strategy = strategy(TestEncoding::StructuralSparse, CompressionParams::default());
        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        let (_compressed, encoding) = compressor.compress(miniblock_context(), data).unwrap();
        assert_eq!(rle_run_length_bits(&encoding), 8);
    }

    #[test]
    #[cfg(any(feature = "lz4", feature = "zstd"))]
    fn test_rle_miniblock_released_versions_keep_flat_children_when_compression_requested() {
        for version in [TestEncoding::StructuralU16, TestEncoding::StructuralU32] {
            let mut params = CompressionParams::new();
            params.columns.insert(
                "dict_indices".to_string(),
                CompressionFieldParams {
                    compression: Some(
                        if cfg!(feature = "lz4") { "lz4" } else { "zstd" }.to_string(),
                    ),
                    rle_threshold: Some(1.0),
                    bss: Some(BssMode::Off),
                    ..Default::default()
                },
            );
            let strategy = strategy(version, params);
            let field = create_test_field("dict_indices", DataType::UInt32);

            let mut values = Vec::with_capacity(8192 * 4);
            for value in 0..8192u32 {
                values.extend(std::iter::repeat_n(value, 4));
            }
            let mut data = FixedWidthDataBlock {
                bits_per_value: 32,
                data: LanceBuffer::reinterpret_vec(values),
                num_values: 8192 * 4,
                block_info: BlockInfo::default(),
            };
            data.compute_stat();
            let data = DataBlock::FixedWidth(data);

            let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
            let (_compressed, encoding) = compressor.compress(miniblock_context(), data).unwrap();
            let rle = expect_rle_encoding(&encoding);

            assert!(
                matches!(
                    rle.values.as_ref().unwrap().compression.as_ref().unwrap(),
                    Compression::Flat(_)
                ),
                "version={version}"
            );
            assert!(
                matches!(
                    rle.run_lengths
                        .as_ref()
                        .unwrap()
                        .compression
                        .as_ref()
                        .unwrap(),
                    Compression::Flat(_)
                ),
                "version={version}"
            );
        }
    }

    #[test]
    #[cfg(feature = "bitpacking")]
    fn test_rle_miniblock_strategy_bitpacks_child_values_when_smaller() {
        let field = create_test_field("dict_indices", DataType::Int32);

        let mut values = Vec::with_capacity(8192 * 4);
        for value in 0..8192 {
            values.extend(std::iter::repeat_n(value, 4));
        }
        let mut data = FixedWidthDataBlock {
            bits_per_value: 32,
            data: LanceBuffer::reinterpret_vec(values),
            num_values: 8192 * 4,
            block_info: BlockInfo::default(),
        };
        data.compute_stat();
        let data = DataBlock::FixedWidth(data);

        let strategy = strategy(TestEncoding::StructuralSparse, CompressionParams::default());
        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        let debug_str = format!("{compressor:?}");
        assert!(debug_str.contains("RleEncoder"));

        let (_compressed, encoding) = compressor.compress(miniblock_context(), data).unwrap();
        let Compression::Rle(rle) = encoding.compression.as_ref().unwrap() else {
            panic!("expected RLE encoding");
        };
        assert!(matches!(
            rle.values.as_ref().unwrap().compression.as_ref().unwrap(),
            Compression::OutOfLineBitpacking(_)
        ));
        assert!(matches!(
            rle.run_lengths
                .as_ref()
                .unwrap()
                .compression
                .as_ref()
                .unwrap(),
            Compression::Flat(_)
        ));
    }

    #[test]
    #[cfg(feature = "bitpacking")]
    fn test_rle_miniblock_keeps_child_bitpacked_rle_when_smaller_than_inline_bitpacking() {
        let field = create_test_field("int_score", DataType::UInt64);

        let mut values = Vec::with_capacity(8192 * 8);
        for run_idx in 0..8192 {
            let value = match run_idx % 3 {
                0 => 3u64,
                1 => 4u64,
                _ => 5u64,
            };
            values.extend(std::iter::repeat_n(value, 8));
        }
        let mut data = FixedWidthDataBlock {
            bits_per_value: 64,
            data: LanceBuffer::reinterpret_vec(values),
            num_values: 8192 * 8,
            block_info: BlockInfo::default(),
        };
        data.compute_stat();
        let data = DataBlock::FixedWidth(data);

        let strategy = strategy(TestEncoding::StructuralSparse, CompressionParams::default());
        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        let debug_str = format!("{compressor:?}");
        assert!(
            debug_str.contains("RleEncoder"),
            "expected RLE to beat inline bitpacking after child selection, got: {debug_str}"
        );

        let (_compressed, encoding) = compressor.compress(miniblock_context(), data).unwrap();
        let rle = expect_rle_encoding(&encoding);
        assert!(matches!(
            rle.values.as_ref().unwrap().compression.as_ref().unwrap(),
            Compression::OutOfLineBitpacking(_)
        ));
        assert!(matches!(
            rle.run_lengths
                .as_ref()
                .unwrap()
                .compression
                .as_ref()
                .unwrap(),
            Compression::Flat(_)
        ));
    }

    #[test]
    #[cfg(feature = "bitpacking")]
    fn test_rle_miniblock_keeps_bitpacked_run_lengths_for_full_width_floats() {
        // Repeat one value every eight rows. With flat children the length bytes
        // would outweigh the savings from the short runs.
        let values = arrow_array::Float32Array::from_iter_values((0..1024_usize).map(|index| {
            let value_index = index - usize::from(index % 8 == 1);
            -1.0 - value_index as f32
        }));
        let data = DataBlock::from_array(values);
        let raw_bytes = data.data_size();

        let compressor = try_child_rle_miniblock(&data, &CompressionFieldParams::default())
            .expect("RLE with bitpacked lengths should beat raw float values");
        let (compressed, encoding) = compressor.compress(miniblock_context(), data).unwrap();
        let rle = expect_rle_encoding(&encoding);
        assert!(matches!(
            rle.values.as_ref().unwrap().compression.as_ref().unwrap(),
            Compression::Flat(_)
        ));
        assert!(matches!(
            rle.run_lengths
                .as_ref()
                .unwrap()
                .compression
                .as_ref()
                .unwrap(),
            Compression::OutOfLineBitpacking(_)
        ));
        let compressed_bytes: u64 = compressed.data.iter().map(|buf| buf.len() as u64).sum();
        assert!(compressed_bytes < raw_bytes);
    }

    #[test]
    fn test_field_metadata_override_params() {
        // Set up params with one configuration
        let mut params = CompressionParams::new();
        params.columns.insert(
            "test_column".to_string(),
            CompressionFieldParams {
                rle_threshold: Some(0.3),
                compression: Some("lz4".to_string()),
                compression_level: None,
                bss: None,
                alp: None,
                axis_delta: None,
                minichunk_size: None,
            },
        );

        let strategy = baseline_strategy(params);

        // Field metadata should override params
        let mut metadata = HashMap::new();
        metadata.insert(COMPRESSION_META_KEY.to_string(), "none".to_string());
        let mut field = create_test_field("test_column", DataType::Int32);
        field.metadata = metadata;

        let data = create_fixed_width_block(32, 1000);
        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();

        // Should use none compression (from metadata) instead of lz4 (from params)
        assert!(format!("{:?}", compressor).contains("ValueEncoder"));
    }

    #[test]
    fn test_field_metadata_mixed_configuration() {
        // Configure type-level params
        let mut params = CompressionParams::new();
        params.types.insert(
            "Int32".to_string(),
            CompressionFieldParams {
                rle_threshold: Some(0.5),
                compression: Some("lz4".to_string()),
                ..Default::default()
            },
        );

        let strategy = baseline_strategy(params);

        // Field metadata provides partial override
        let mut metadata = HashMap::new();
        metadata.insert(COMPRESSION_LEVEL_META_KEY.to_string(), "3".to_string());
        let mut field = create_test_field("test_column", DataType::Int32);
        field.metadata = metadata;

        let data = create_fixed_width_block(32, 1000);
        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();

        // Should use lz4 (from type params) with level 3 (from metadata)
        let debug_str = format!("{:?}", compressor);
        assert!(debug_str.contains("GeneralMiniBlockCompressor"));
    }

    #[test]
    fn test_bss_field_metadata() {
        let params = CompressionParams::new();
        let strategy = baseline_strategy(params);

        // Test BSS "on" mode with compression enabled (BSS requires compression to be effective)
        let mut metadata = HashMap::new();
        metadata.insert(BSS_META_KEY.to_string(), "on".to_string());
        metadata.insert(COMPRESSION_META_KEY.to_string(), "lz4".to_string());
        let arrow_field =
            ArrowField::new("temperature", DataType::Float32, false).with_metadata(metadata);
        let field = Field::try_from(&arrow_field).unwrap();

        // Create float data
        let data = create_fixed_width_block(32, 100);

        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        let debug_str = format!("{:?}", compressor);
        assert!(debug_str.contains("ByteStreamSplitEncoder"));
    }

    #[test]
    fn test_bss_with_compression() {
        let params = CompressionParams::new();
        let strategy = baseline_strategy(params);

        // Test BSS with LZ4 compression
        let mut metadata = HashMap::new();
        metadata.insert(BSS_META_KEY.to_string(), "on".to_string());
        metadata.insert(COMPRESSION_META_KEY.to_string(), "lz4".to_string());
        let arrow_field =
            ArrowField::new("sensor_data", DataType::Float64, false).with_metadata(metadata);
        let field = Field::try_from(&arrow_field).unwrap();

        // Create double data
        let data = create_fixed_width_block(64, 100);

        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        let debug_str = format!("{:?}", compressor);
        // Should have BSS wrapped in general compression
        assert!(debug_str.contains("GeneralMiniBlockCompressor"));
        assert!(debug_str.contains("ByteStreamSplitEncoder"));
    }

    #[test]
    #[cfg(any(feature = "lz4", feature = "zstd"))]
    fn test_general_block_decompression_fixed_width_v2_2() {
        // Request general compression via the write path (2.2 requirement) and ensure the read path mirrors it.
        let mut params = CompressionParams::new();
        params.columns.insert(
            "dict_values".to_string(),
            CompressionFieldParams {
                compression: Some(if cfg!(feature = "lz4") { "lz4" } else { "zstd" }.to_string()),
                ..Default::default()
            },
        );

        let strategy = strategy(TestEncoding::StructuralU32, params);

        let field = create_test_field("dict_values", DataType::FixedSizeBinary(3));
        let data = create_fixed_width_block(24, 1024);
        let DataBlock::FixedWidth(expected_block) = &data else {
            panic!("expected fixed width block");
        };
        let expected_bits = expected_block.bits_per_value;
        let expected_num_values = expected_block.num_values;
        let num_values = expected_num_values;

        let compressor = strategy
            .create_block_compressor(&field, &data)
            .expect("general compression should be selected");
        let (compressed_buffer, encoding) = compressor
            .compress(data.clone())
            .expect("write path general compression should succeed");
        match encoding.compression.as_ref() {
            Some(Compression::General(_)) => {}
            other => panic!("expected general compression, got {:?}", other),
        }

        let decompressor = DefaultDecompressionStrategy::default()
            .create_block_decompressor(&encoding)
            .expect("general block decompressor should be created");

        let decoded = decompressor
            .decompress(compressed_buffer, num_values)
            .expect("decompression should succeed");

        match decoded {
            DataBlock::FixedWidth(block) => {
                assert_eq!(block.bits_per_value, expected_bits);
                assert_eq!(block.num_values, expected_num_values);
                assert_eq!(block.data.as_ref(), expected_block.data.as_ref());
            }
            _ => panic!("expected fixed width block"),
        }
    }

    #[cfg(any(feature = "lz4", feature = "zstd"))]
    fn assert_general_block_preserves_compression_level(
        compression: &str,
        expected_scheme: crate::format::metadata::CompressionScheme,
        compression_level: Option<i32>,
    ) {
        let mut params = CompressionParams::new();
        params.columns.insert(
            "dict_values".to_string(),
            CompressionFieldParams {
                compression: Some(compression.to_string()),
                compression_level,
                ..Default::default()
            },
        );
        let strategy = strategy(TestEncoding::StructuralU32, params);
        let field = create_test_field("dict_values", DataType::FixedSizeBinary(3));
        let data = create_fixed_width_block(24, 1024);

        let compressor = strategy.create_block_compressor(&field, &data).unwrap();
        let (_, encoding) = compressor.compress(data).unwrap();
        let Some(Compression::General(general)) = encoding.compression.as_ref() else {
            panic!("expected general compression");
        };

        assert_eq!(
            general.compression.as_ref(),
            Some(&crate::format::metadata::BufferCompression {
                scheme: expected_scheme as i32,
                level: compression_level,
            })
        );
    }

    #[test]
    #[cfg(feature = "zstd")]
    fn test_general_block_preserves_absent_zstd_level() {
        assert_general_block_preserves_compression_level(
            "zstd",
            crate::format::metadata::CompressionScheme::Zstd,
            None,
        );
    }

    #[test]
    #[cfg(feature = "lz4")]
    fn test_general_block_preserves_explicit_lz4_level() {
        assert_general_block_preserves_compression_level(
            "lz4",
            crate::format::metadata::CompressionScheme::Lz4,
            Some(7),
        );
    }

    #[test]
    #[cfg(any(feature = "lz4", feature = "zstd"))]
    fn test_general_compression_not_selected_for_v2_1_even_if_requested() {
        let mut params = CompressionParams::new();
        params.columns.insert(
            "dict_values".to_string(),
            CompressionFieldParams {
                compression: Some(if cfg!(feature = "lz4") { "lz4" } else { "zstd" }.to_string()),
                ..Default::default()
            },
        );

        let strategy = strategy(TestEncoding::StructuralU16, params);
        let field = create_test_field("dict_values", DataType::FixedSizeBinary(3));
        let data = create_fixed_width_block(24, 1024);

        let compressor = strategy
            .create_block_compressor(&field, &data)
            .expect("block compressor selection should succeed");
        let (_, encoding) = compressor.compress(data).unwrap();

        assert!(
            !matches!(encoding.compression.as_ref(), Some(Compression::General(_))),
            "general compression should not be selected for V2.1"
        );
    }

    #[test]
    fn test_none_compression_disables_auto_general_block_compression() {
        let mut params = CompressionParams::new();
        params.columns.insert(
            "dict_values".to_string(),
            CompressionFieldParams {
                compression: Some("none".to_string()),
                ..Default::default()
            },
        );

        let strategy = strategy(TestEncoding::StructuralU32, params);
        let field = create_test_field("dict_values", DataType::FixedSizeBinary(3));
        let data = create_fixed_width_block(24, 20_000);

        assert!(
            data.data_size() > MIN_BLOCK_SIZE_FOR_GENERAL_COMPRESSION,
            "test requires block size above automatic general compression threshold"
        );

        let compressor = strategy
            .create_block_compressor(&field, &data)
            .expect("block compressor selection should succeed");
        let (_, encoding) = compressor.compress(data).unwrap();

        assert!(
            !matches!(encoding.compression.as_ref(), Some(Compression::General(_))),
            "compression=none should disable automatic block general compression"
        );
    }

    #[test]
    fn test_rle_v2_block_selects_u32_run_lengths() {
        let field = create_test_field("dict_indices", DataType::Int32);
        let expected_values = vec![42i32; 70_000];
        let mut block = FixedWidthDataBlock {
            bits_per_value: 32,
            data: LanceBuffer::reinterpret_vec(expected_values.clone()),
            num_values: expected_values.len() as u64,
            block_info: BlockInfo::default(),
        };
        block.compute_stat();
        let data = DataBlock::FixedWidth(block);

        let strategy = strategy(TestEncoding::StructuralSparse, CompressionParams::new());
        let compressor = strategy.create_block_compressor(&field, &data).unwrap();
        let (compressed, encoding) = compressor.compress(data).unwrap();
        assert_eq!(rle_run_length_bits(&encoding), 32);
        let decompressor = DefaultDecompressionStrategy::default()
            .create_block_decompressor(&encoding)
            .unwrap();
        let decoded = decompressor
            .decompress(compressed, expected_values.len() as u64)
            .unwrap();

        match decoded {
            DataBlock::FixedWidth(block) => {
                let values = block.data.borrow_to_typed_slice::<i32>();
                assert_eq!(values.as_ref(), expected_values);
            }
            _ => panic!("expected fixed-width block"),
        }
    }

    #[test]
    fn test_rle_v2_block_keeps_u8_run_lengths_for_v2_2() {
        let field = create_test_field("dict_indices", DataType::Int32);
        let values = vec![42i32; 70_000];
        let mut block = FixedWidthDataBlock {
            bits_per_value: 32,
            data: LanceBuffer::reinterpret_vec(values),
            num_values: 70_000,
            block_info: BlockInfo::default(),
        };
        block.compute_stat();
        let data = DataBlock::FixedWidth(block);

        let strategy = strategy(TestEncoding::StructuralU32, CompressionParams::new());
        let compressor = strategy.create_block_compressor(&field, &data).unwrap();
        let (_, encoding) = compressor.compress(data).unwrap();
        assert_eq!(rle_run_length_bits(&encoding), 8);
    }

    #[test]
    fn test_rle_block_used_for_version_v2_2() {
        let field = create_test_field("test_repdef", DataType::UInt16);

        // Create highly repetitive data
        let num_values = 1000u64;
        let mut data = Vec::with_capacity(num_values as usize);
        for i in 0..10 {
            for _ in 0..100 {
                data.push(i as u16);
            }
        }

        let mut block = FixedWidthDataBlock {
            bits_per_value: 16,
            data: LanceBuffer::reinterpret_vec(data),
            num_values,
            block_info: BlockInfo::default(),
        };

        block.compute_stat();

        let data_block = DataBlock::FixedWidth(block);

        let strategy = strategy(TestEncoding::StructuralU32, CompressionParams::new());

        let compressor = strategy
            .create_block_compressor(&field, &data_block)
            .unwrap();

        let debug_str = format!("{:?}", compressor);
        assert!(debug_str.contains("RleEncoder"));
    }

    #[test]
    fn test_rle_block_not_used_for_version_v2_1() {
        let field = create_test_field("test_repdef", DataType::UInt16);

        // Create highly repetitive data
        let num_values = 1000u64;
        let mut data = Vec::with_capacity(num_values as usize);
        for i in 0..10 {
            for _ in 0..100 {
                data.push(i as u16);
            }
        }

        let mut block = FixedWidthDataBlock {
            bits_per_value: 16,
            data: LanceBuffer::reinterpret_vec(data),
            num_values,
            block_info: BlockInfo::default(),
        };

        block.compute_stat();

        let data_block = DataBlock::FixedWidth(block);

        let strategy = strategy(TestEncoding::StructuralU16, CompressionParams::new());

        let compressor = strategy
            .create_block_compressor(&field, &data_block)
            .unwrap();

        let debug_str = format!("{:?}", compressor);
        assert!(
            !debug_str.contains("RleEncoder"),
            "RLE should not be used for V2.1"
        );
    }

    #[test]
    fn generic_block_rle_round_trips_metadata_children() {
        use crate::encodings::physical::{
            constant::ConstantEncoder, range::RangeEncoder, rle::BlockRleEncoder,
        };

        let values = vec![10_u64, 10, 20, 20, 30, 30];
        let block = DataBlock::FixedWidth(FixedWidthDataBlock {
            bits_per_value: 64,
            data: LanceBuffer::reinterpret_vec(values.clone()),
            num_values: values.len() as u64,
            block_info: BlockInfo::default(),
        });
        let encoder = BlockRleEncoder::try_new(
            64,
            Box::new(RangeEncoder::new(64, 10, 10)),
            Box::new(ConstantEncoder::new(32, 2)),
        )
        .unwrap();
        let (payload, encoding) = encoder.compress(block).unwrap();
        assert!(payload.is_none());

        let decoder = create_fixed_width_block_decompressor(&encoding, 64).unwrap();
        let decoded = decoder.decompress(None, values.len() as u64).unwrap();
        assert_eq!(
            decoded
                .as_fixed_width()
                .unwrap()
                .data
                .borrow_to_typed_slice::<u64>()
                .as_ref(),
            values
        );
    }

    #[test]
    fn generic_block_dictionary_uses_the_typed_decoder_tree() {
        use crate::encodings::physical::{dictionary::BlockDictionaryEncoder, value::ValueEncoder};

        let values = vec![10_u64, 20, 10, 20];
        let block = DataBlock::FixedWidth(FixedWidthDataBlock {
            bits_per_value: 64,
            data: LanceBuffer::reinterpret_vec(values.clone()),
            num_values: values.len() as u64,
            block_info: BlockInfo::default(),
        });
        let encoder = BlockDictionaryEncoder::try_new(
            64,
            Arc::from([10, 20]),
            Box::new(ValueEncoder::default()),
            Box::new(ValueEncoder::default()),
        )
        .unwrap();
        let (payload, encoding) = encoder.compress(block).unwrap();
        let decoder = create_fixed_width_block_decompressor(&encoding, 64).unwrap();
        let decoded = decoder.decompress(payload, values.len() as u64).unwrap();
        assert_eq!(
            decoded
                .as_fixed_width()
                .unwrap()
                .data
                .borrow_to_typed_slice::<u64>()
                .as_ref(),
            values
        );
    }

    #[test]
    fn decompressor_dispatch_rejects_missing_variants() {
        let strategy = DefaultDecompressionStrategy::default();
        let missing = CompressiveEncoding::default();
        assert!(
            strategy
                .create_miniblock_decompressor(&missing, &strategy)
                .is_err()
        );
        assert!(
            strategy
                .create_fixed_per_value_decompressor(&missing)
                .is_err()
        );
        assert!(
            strategy
                .create_variable_per_value_decompressor(&missing)
                .is_err()
        );
        assert!(strategy.create_block_decompressor(&missing).is_err());
    }

    #[derive(Debug, Default)]
    struct RecordingFixedDecoderStrategy {
        base: DefaultDecompressionStrategy,
        fixed_widths: Mutex<Vec<u64>>,
    }

    impl DecompressionStrategy for RecordingFixedDecoderStrategy {
        fn create_miniblock_decompressor(
            &self,
            description: &CompressiveEncoding,
            strategy: &dyn DecompressionStrategy,
        ) -> Result<Box<dyn MiniBlockDecompressor>> {
            self.base
                .create_miniblock_decompressor(description, strategy)
        }

        fn create_fixed_per_value_decompressor(
            &self,
            description: &CompressiveEncoding,
        ) -> Result<Box<dyn FixedPerValueDecompressor>> {
            let decoder = self.base.create_fixed_per_value_decompressor(description)?;
            self.fixed_widths
                .lock()
                .unwrap()
                .push(decoder.bits_per_value());
            Ok(decoder)
        }

        fn create_variable_per_value_decompressor(
            &self,
            description: &CompressiveEncoding,
        ) -> Result<Box<dyn VariablePerValueDecompressor>> {
            self.base
                .create_variable_per_value_decompressor(description)
        }

        fn create_block_decompressor(
            &self,
            description: &CompressiveEncoding,
        ) -> Result<Box<dyn BlockDecompressor>> {
            self.base.create_block_decompressor(description)
        }
    }

    #[rstest::rstest]
    #[case::fixed_zip(true)]
    #[case::variable_zip(false)]
    fn planar_packed_struct_constructs_fixed_children_once(
        #[case] is_fixed_zip: bool,
    ) -> Result<()> {
        let nested = EncodingUtils::packed_struct_variable(vec![
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::flat(8), 8),
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::flat(16), 16),
        ]);
        let mut fields = vec![
            EncodingUtils::packed_struct_field_fixed(nested, 24),
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::flat(32), 32),
        ];
        if !is_fixed_zip {
            fields.push(EncodingUtils::packed_struct_field_variable(
                EncodingUtils::variable(EncodingUtils::flat(32)),
                32,
            ));
        }
        let encoding = EncodingUtils::packed_struct_variable(fields);
        let base = RecordingFixedDecoderStrategy::default();
        let strategy = PlanarDecompressionStrategy::new(&base);
        if is_fixed_zip {
            strategy.validate_fixed_zip_width(&encoding, 56)?;
        } else {
            drop(strategy.create_variable_per_value_decompressor(&encoding)?);
        }
        let mut fixed_widths = base.fixed_widths.into_inner().unwrap();
        fixed_widths.sort_unstable();
        assert_eq!(fixed_widths, [8, 16, 32]);
        Ok(())
    }

    /// An empty block decodes without reading its payload, so a bad descriptor has to fail
    /// when the decompressor is created.
    #[cfg(feature = "bitpacking")]
    #[rstest::rstest]
    #[case::inline_width(EncodingUtils::inline_bitpacking(7), "got 7")]
    #[case::out_of_line_width(EncodingUtils::out_of_line_bitpacking(128, 129), "width 129")]
    fn decompressors_reject_invalid_bitpacking_descriptors(
        #[case] encoding: CompressiveEncoding,
        #[case] message: &str,
    ) {
        let base = DefaultDecompressionStrategy::default();
        let strategy = PlanarDecompressionStrategy::new(&base);
        let mut errors = vec![strategy.create_block_decompressor(&encoding).unwrap_err()];
        if matches!(encoding.compression, Some(Compression::InlineBitpacking(_))) {
            errors.push(
                strategy
                    .create_miniblock_decompressor(&encoding, &strategy)
                    .unwrap_err(),
            );
        }
        for error in errors {
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[cfg(feature = "bitpacking")]
    #[test]
    fn out_of_line_packed_width_presence() {
        use crate::format::pb23::OutOfLineBitpacking;
        use prost::Message;

        let base = DefaultDecompressionStrategy::default();
        let strategy = PlanarDecompressionStrategy::new(&base);
        let encoding = |wire: &[u8]| CompressiveEncoding {
            compression: Some(Compression::OutOfLineBitpacking(
                OutOfLineBitpacking::decode(wire).unwrap(),
            )),
        };
        let missing = encoding(&[8, 32]);
        let error = strategy.create_block_decompressor(&missing).unwrap_err();
        assert!(error.to_string().contains("missing its packed width"));

        let zero = encoding(&[8, 32, 16, 0]);
        assert_eq!(zero, EncodingUtils::out_of_line_bitpacking(32, 0));
        let block = strategy
            .create_block_decompressor(&zero)
            .unwrap()
            .decompress(Some(LanceBuffer::empty()), 3)
            .unwrap()
            .as_fixed_width()
            .unwrap();
        assert_eq!(block.num_values, 3);
        assert_eq!(block.data.as_ref(), &[0; 12]);
    }

    /// A 128-bit block of low-magnitude values, the shape a `Decimal128` column produces.
    fn decimal128_block() -> DataBlock {
        let num_values = 2048u64;
        let data: Vec<u128> = (0..num_values).map(|i| (i % 1000) as u128).collect();
        let mut block = FixedWidthDataBlock {
            bits_per_value: 128,
            data: LanceBuffer::reinterpret_vec(data),
            num_values,
            block_info: BlockInfo::default(),
        };
        block.compute_stat();
        DataBlock::FixedWidth(block)
    }

    /// 128-bit bitpacking is an encoding 2.3 introduced, so only the 2.3 strategy composes
    /// the selector that offers it. Readers limited to an earlier version decode 8/16/32/64-bit
    /// bitpacking alone, and would get a page they cannot read.
    #[test]
    fn test_u128_bitpacking_used_for_version_v2_3() {
        let field = create_test_field("decimal", DataType::Decimal128(38, 0));
        let strategy = strategy(TestEncoding::StructuralSparse, CompressionParams::new());

        let compressor = strategy
            .create_block_compressor(&field, &decimal128_block())
            .unwrap();

        let debug_str = format!("{:?}", compressor);
        assert!(
            debug_str.contains("Bitpacking"),
            "2.3 must bitpack 128-bit values, got: {debug_str}"
        );
    }

    #[test]
    fn test_u128_bitpacking_not_used_for_earlier_versions() {
        let field = create_test_field("decimal", DataType::Decimal128(38, 0));

        for encoding in [
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
        ] {
            let strategy = strategy(encoding, CompressionParams::new());
            let compressor = strategy
                .create_block_compressor(&field, &decimal128_block())
                .unwrap();

            let debug_str = format!("{:?}", compressor);
            assert!(
                !debug_str.contains("Bitpacking"),
                "{encoding} must not bitpack 128-bit values, got: {debug_str}"
            );
        }
    }
}
