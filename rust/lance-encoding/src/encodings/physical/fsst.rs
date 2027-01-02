// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! FSST encoding
//!
//! FSST is a lightweight encoding for variable width data.  This module includes
//! adapters for block, miniblock and per-value encoding.
//!
//! FSST encoding creates a small symbol table that is needed for decoding.  Currently
//! we create one symbol table per disk page and store it in the description.
//!
//! TODO: This seems to be potentially limiting.  Perhaps we should create one symbol
//! table per mini-block chunk?  In the per-value compression it may even make sense to
//! create multiple symbol tables for a single value!
//!
//! FSST encoding is transparent.

use std::sync::Arc;

use arrow_array::OffsetSizeTrait;
use fsst::fsst::{FSST_SYMBOL_TABLE_SIZE, FsstCompressor, FsstDecompressor};
use futures::FutureExt;
use futures::future::try_join_all;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};

use crate::{
    buffer::LanceBuffer,
    compression::{
        BlockCompressor, BlockDecompressor, MiniBlockDecompressor, VariablePerValueDecompressor,
        require_block_payload,
    },
    data::{BlockInfo, DataBlock, VariableWidthBlock},
    encodings::{
        logical::primitive::{
            fullzip::{PerValueCompressor, PerValueDataBlock},
            miniblock::{MiniBlockCompressed, MiniBlockCompressionContext, MiniBlockCompressor},
        },
        physical::block::{BufferCompressor, LargePagesInFlight, chunk_bounds},
    },
    format::{
        EncodingUtils,
        metadata::{self, CompressiveEncoding, compressive_encoding::Compression},
    },
};

use super::binary::{BinaryBlockDecompressor, BinaryMiniBlockEncoder, VariableEncoder};

pub(crate) fn map_fsst_error(err: std::io::Error) -> Error {
    match err.kind() {
        std::io::ErrorKind::InvalidData => Error::corrupt_file_named("fsst", err.to_string()),
        _ => err.into(),
    }
}

pub(crate) type ParsedFsstDecompressor =
    std::result::Result<Box<FsstDecompressor>, (std::io::ErrorKind, String)>;

pub(crate) fn parse_fsst_symbol_table(symbol_table: &[u8]) -> ParsedFsstDecompressor {
    FsstDecompressor::try_new(symbol_table)
        .map(Box::new)
        .map_err(|err| (err.kind(), err.to_string()))
}

#[inline]
pub(crate) fn get_fsst_decompressor(parsed: &ParsedFsstDecompressor) -> Result<&FsstDecompressor> {
    match parsed {
        Ok(dec) => Ok(dec.as_ref()),
        Err((kind, msg)) => Err(map_fsst_error(std::io::Error::new(*kind, msg.clone()))),
    }
}

struct FsstCompressed {
    data: VariableWidthBlock,
    symbol_table: Vec<u8>,
}

impl FsstCompressed {
    fn fsst_compress(data: DataBlock) -> Result<Self> {
        match data {
            DataBlock::VariableWidth(variable_width) => {
                let bytes_data = variable_width.data.as_ref();
                let mut symbol_table = vec![0_u8; fsst::fsst::FSST_SYMBOL_TABLE_SIZE];

                match variable_width.bits_per_offset {
                    32 => {
                        let offsets = variable_width.offsets.borrow_to_typed_slice::<i32>();
                        let (dest_values, dest_offsets) = fsst::fsst::compress_into(
                            &mut symbol_table,
                            bytes_data,
                            offsets.as_ref(),
                        )?;

                        let compressed = VariableWidthBlock {
                            data: LanceBuffer::reinterpret_vec(dest_values),
                            bits_per_offset: 32,
                            offsets: LanceBuffer::reinterpret_vec(dest_offsets),
                            num_values: variable_width.num_values,
                            block_info: BlockInfo::new(),
                        };

                        Ok(Self {
                            data: compressed,
                            symbol_table,
                        })
                    }
                    64 => {
                        let offsets = variable_width.offsets.borrow_to_typed_slice::<i64>();
                        let (dest_values, dest_offsets) = fsst::fsst::compress_into(
                            &mut symbol_table,
                            bytes_data,
                            offsets.as_ref(),
                        )?;

                        let compressed = VariableWidthBlock {
                            data: LanceBuffer::reinterpret_vec(dest_values),
                            bits_per_offset: 64,
                            offsets: LanceBuffer::reinterpret_vec(dest_offsets),
                            num_values: variable_width.num_values,
                            block_info: BlockInfo::new(),
                        };

                        Ok(Self {
                            data: compressed,
                            symbol_table,
                        })
                    }
                    _ => panic!(
                        "Unsupported offsets type {}",
                        variable_width.bits_per_offset
                    ),
                }
            }
            _ => Err(Error::invalid_input_source(
                format!(
                    "Cannot compress a data block of type {} with FsstEncoder",
                    data.name()
                )
                .into(),
            )),
        }
    }
}

#[derive(Debug)]
pub(crate) struct FsstBlockEncoder;

impl BlockCompressor for FsstBlockEncoder {
    fn compress(&self, data: DataBlock) -> Result<(Option<LanceBuffer>, CompressiveEncoding)> {
        let DataBlock::VariableWidth(block) = &data else {
            return Err(Error::invalid_input(
                "FSST blocks require variable-width values",
            ));
        };
        let width = match block.bits_per_offset {
            32 if block.data.len() > i32::MAX as usize => {
                return Err(Error::invalid_input(
                    "FSST data exceeds the signed 32-bit offset range",
                ));
            }
            32 if block.offsets.len() > u32::MAX as usize - 8 => {
                return Err(Error::invalid_input(
                    "FSST block data position exceeds 32 bits",
                ));
            }
            32 => 4,
            64 => 8,
            bits => {
                return Err(Error::invalid_input(format!(
                    "Unsupported FSST offset width {bits}"
                )));
            }
        };
        let expected = block
            .num_values
            .checked_add(1)
            .and_then(|n| n.checked_mul(width as u64));
        if expected != Some(block.offsets.len() as u64) {
            return Err(Error::invalid_input(format!(
                "FSST block has {} offset bytes for {} values with {}-bit offsets",
                block.offsets.len(),
                block.num_values,
                block.bits_per_offset
            )));
        }
        // The FSST library validates monotonicity but also accepts slices.
        let end = (block.data.len() as u64).to_le_bytes();
        if !block.offsets.starts_with(&[0; 8][..width]) || !block.offsets.ends_with(&end[..width]) {
            return Err(Error::invalid_input(
                "FSST block offsets must cover the entire data buffer",
            ));
        }
        let compressed = FsstCompressed::fsst_compress(data)?;
        let (payload, values) = BlockCompressor::compress(
            &VariableEncoder::default(),
            DataBlock::VariableWidth(compressed.data),
        )?;
        Ok((
            payload,
            EncodingUtils::fsst(values, compressed.symbol_table),
        ))
    }
}

#[derive(Debug)]
pub(crate) struct FsstBlockDecompressor {
    // The scheduler owns this codec behind an Arc and charges its concrete size.
    decoder: FsstDecompressor,
    bits_per_offset: u64,
    symbol_count: Option<u8>,
}

impl FsstBlockDecompressor {
    pub(crate) fn try_new(description: &metadata::Fsst) -> Result<Self> {
        let Some(Compression::Variable(variable)) = description
            .values
            .as_deref()
            .and_then(|v| v.compression.as_ref())
        else {
            return Err(Error::invalid_input("FSST block requires Variable values"));
        };
        let Some(Compression::Flat(flat)) = variable
            .offsets
            .as_deref()
            .and_then(|v| v.compression.as_ref())
        else {
            return Err(Error::invalid_input("FSST block requires Flat offsets"));
        };
        if !matches!(flat.bits_per_value, 32 | 64) {
            return Err(Error::invalid_input(
                "FSST block requires plain 32 or 64-bit offsets and no nested compression",
            ));
        }
        let table = &description.symbol_table;
        let decoder = FsstDecompressor::try_new(table)
            .map_err(|e| Error::corrupt_file_named("FSST block", e.to_string()))?;
        if table[4..8] != 0x46535354_u32.to_le_bytes() || table[3] > 1 {
            return Err(Error::corrupt_file_named(
                "FSST block",
                "Invalid symbol table header",
            ));
        }
        Ok(Self {
            decoder,
            bits_per_offset: flat.bits_per_value,
            symbol_count: (table[3] == 1).then_some(table[0]),
        })
    }

    fn decode<T: OffsetSizeTrait>(&self, block: VariableWidthBlock) -> Result<DataBlock> {
        let offsets = block.offsets.borrow_to_typed_slice::<T>();
        if offsets.last().copied() != T::from_usize(block.data.len()) {
            return Err(Error::corrupt_file_named(
                "FSST block",
                "Final offset must equal the compressed data length",
            ));
        }
        // The shared decoder treats undeclared codes as zero-length symbols.
        // It checks escape boundaries and monotonic offsets during expansion.
        if let Some(count) = self.symbol_count.filter(|&count| count < u8::MAX) {
            let mut codes = block.data.iter().copied();
            while let Some(code) = codes.next() {
                if code == u8::MAX {
                    codes.next();
                } else if code >= count {
                    return Err(Error::corrupt_file_named(
                        "FSST block",
                        format!("Undeclared symbol {code} in table of {count} symbols"),
                    ));
                }
            }
        }
        let (mut data, offsets) = self
            .decoder
            .decompress_into(&block.data, offsets.as_ref())
            .map_err(map_fsst_error)?;
        // Release the decoder's 8x headroom before the page cache retains the dictionary.
        data.shrink_to_fit();
        Ok(DataBlock::VariableWidth(VariableWidthBlock {
            data: LanceBuffer::from(data),
            offsets: LanceBuffer::reinterpret_vec(offsets),
            ..block
        }))
    }
}

impl BlockDecompressor for FsstBlockDecompressor {
    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let data = require_block_payload(data, "FSST block")?;
        // Require the standard Variable header before invoking its legacy-aware parser.
        let width = self.bits_per_offset as usize / 8;
        if !data.starts_with(&self.bits_per_offset.to_le_bytes()[..width]) {
            return Err(Error::corrupt_file_named(
                "FSST block",
                format!("Expected a {}-bit Variable header", self.bits_per_offset),
            ));
        }
        let DataBlock::VariableWidth(block) =
            BinaryBlockDecompressor::default().decompress(Some(data), num_values)?
        else {
            return Err(Error::internal(
                "Variable block decoder returned fixed-width values",
            ));
        };
        if self.bits_per_offset == 32 {
            self.decode::<i32>(block)
        } else {
            self.decode::<i64>(block)
        }
    }
}

#[derive(Debug, Default)]
pub struct FsstMiniBlockEncoder {
    minichunk_size: Option<i64>,
}

impl FsstMiniBlockEncoder {
    pub fn new(minichunk_size: Option<i64>) -> Self {
        Self { minichunk_size }
    }
}

impl MiniBlockCompressor for FsstMiniBlockEncoder {
    fn compress(
        &self,
        context: MiniBlockCompressionContext,
        data: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        let compressed = FsstCompressed::fsst_compress(data)?;

        let data_block = DataBlock::VariableWidth(compressed.data);

        // compress the fsst compressed data using `BinaryMiniBlockEncoder`
        let binary_compressor = Box::new(BinaryMiniBlockEncoder::new(self.minichunk_size))
            as Box<dyn MiniBlockCompressor>;

        let (binary_miniblock_compressed, binary_array_encoding) =
            binary_compressor.compress(context, data_block)?;

        Ok((
            binary_miniblock_compressed,
            EncodingUtils::fsst(binary_array_encoding, compressed.symbol_table),
        ))
    }
}

#[derive(Debug)]
pub struct FsstPerValueEncoder {
    inner: Box<dyn PerValueCompressor>,
}

impl FsstPerValueEncoder {
    pub fn new(inner: Box<dyn PerValueCompressor>) -> Self {
        Self { inner }
    }
}

impl PerValueCompressor for FsstPerValueEncoder {
    fn compress(&self, data: DataBlock) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let compressed = FsstCompressed::fsst_compress(data)?;

        let data_block = DataBlock::VariableWidth(compressed.data);

        let (binary_compressed, binary_array_encoding) = self.inner.compress(data_block)?;

        Ok((
            binary_compressed,
            EncodingUtils::fsst(binary_array_encoding, compressed.symbol_table),
        ))
    }

    /// Trains one symbol table for the page, then compresses its value ranges on
    /// several CPU tasks with that table.
    ///
    /// Every value is compressed independently with the same table, so the
    /// concatenated ranges are byte-identical to [`Self::compress`] while the
    /// page keeps one symbol table and one page.
    fn compress_with_validity_async(
        self: Arc<Self>,
        data: DataBlock,
        _validity: Option<arrow_buffer::BooleanBuffer>,
    ) -> futures::future::BoxFuture<'static, Result<(PerValueDataBlock, CompressiveEncoding)>> {
        async move {
            let values = match data {
                DataBlock::VariableWidth(values) => values,
                other => {
                    let fallback = self.clone();
                    return spawn_cpu(move || fallback.compress(other)).await;
                }
            };
            let total = values.data.len();
            // Share the large-page gate with general per-value compression: a
            // page fans out only while at most half the pool is claimed by
            // other large pages, so concurrent wide columns do not each stage
            // a full set of chunks.
            let gate = LargePagesInFlight::enter(total);
            let chunks = gate.parallelism(total);
            if chunks <= 1 {
                let fallback = self.clone();
                return spawn_cpu(move || fallback.compress(DataBlock::VariableWidth(values)))
                    .await;
            }

            let bits_per_offset = values.bits_per_offset;
            let offsets = values.offsets.clone();
            let data_bytes = values.data.clone();
            let (compressor, symbol_table, bounds) = {
                let data = data_bytes.clone();
                let offsets = offsets.clone();
                spawn_cpu(move || train_fsst_page(bits_per_offset, &data, &offsets, chunks)).await?
            };

            let (compressed, out_offsets) = match bits_per_offset {
                32 => compress_fsst_chunks::<i32>(compressor, data_bytes, offsets, bounds).await?,
                64 => compress_fsst_chunks::<i64>(compressor, data_bytes, offsets, bounds).await?,
                bits => {
                    return Err(Error::invalid_input(format!(
                        "FSST per-value encoding does not support {bits}-bit offsets"
                    )));
                }
            };

            let compressed = VariableWidthBlock {
                data: LanceBuffer::from(compressed),
                bits_per_offset,
                offsets: out_offsets,
                num_values: values.num_values,
                block_info: BlockInfo::new(),
            };
            let (binary_compressed, binary_array_encoding) =
                spawn_cpu(move || self.inner.compress(DataBlock::VariableWidth(compressed)))
                    .await?;

            Ok((
                binary_compressed,
                EncodingUtils::fsst(binary_array_encoding, symbol_table),
            ))
        }
        .boxed()
    }
}

/// Trains the page's symbol table and returns it with the value-range
/// boundaries to compress in parallel.
fn train_fsst_page(
    bits_per_offset: u8,
    data: &LanceBuffer,
    offsets: &LanceBuffer,
    chunks: usize,
) -> Result<(Arc<FsstCompressor>, Vec<u8>, Vec<usize>)> {
    let mut symbol_table = vec![0_u8; FSST_SYMBOL_TABLE_SIZE];
    let compressor = match bits_per_offset {
        32 => {
            let offsets = offsets.borrow_to_typed_slice::<i32>();
            FsstCompressor::train(data.as_ref(), offsets.as_ref()).map_err(map_fsst_error)?
        }
        64 => {
            let offsets = offsets.borrow_to_typed_slice::<i64>();
            FsstCompressor::train(data.as_ref(), offsets.as_ref()).map_err(map_fsst_error)?
        }
        bits => {
            return Err(Error::invalid_input(format!(
                "FSST per-value encoding does not support {bits}-bit offsets"
            )));
        }
    };
    compressor.export_symbol_table(&mut symbol_table);

    let bounds = match bits_per_offset {
        32 => chunk_bounds(offsets.borrow_to_typed_slice::<i32>().as_ref(), chunks),
        _ => chunk_bounds(offsets.borrow_to_typed_slice::<i64>().as_ref(), chunks),
    };
    Ok((Arc::new(compressor), symbol_table, bounds))
}

async fn compress_fsst_chunks<T: OffsetSizeTrait + Send + Sync + 'static>(
    compressor: Arc<FsstCompressor>,
    data: LanceBuffer,
    offsets: LanceBuffer,
    bounds: Vec<usize>,
) -> Result<(Vec<u8>, LanceBuffer)> {
    let ranges = bounds.windows(2).map(|w| (w[0], w[1]));
    let tasks = ranges.map(|(start, end)| {
        let compressor = compressor.clone();
        let data = data.clone();
        let offsets = offsets.clone();
        spawn_cpu(move || -> Result<(Vec<u8>, Vec<T>)> {
            let offsets = offsets.borrow_to_typed_slice::<T>();
            let range = &offsets.as_ref()[start..=end];
            let input_bytes = range
                .last()
                .map(|last| last.as_usize())
                .unwrap_or_default()
                .saturating_sub(
                    range
                        .first()
                        .map(|first| first.as_usize())
                        .unwrap_or_default(),
                );
            let mut out = Vec::with_capacity(input_bytes);
            let mut out_offsets = Vec::with_capacity(range.len());
            compressor
                .compress_into(data.as_ref(), range, &mut out, &mut out_offsets)
                .map_err(map_fsst_error)?;
            Ok((out, out_offsets))
        })
    });
    let parts = try_join_all(tasks).await?;

    let mut merged = Vec::new();
    let mut merged_offsets = Vec::with_capacity(bounds.last().copied().unwrap_or_default() + 1);
    for (index, part) in parts.into_iter().enumerate() {
        let (chunk, chunk_offsets) = part;
        let base = T::from_usize(merged.len()).ok_or_else(|| {
            Error::internal("FSST compressed page exceeds the offset type".to_string())
        })?;
        // Every range starts its offsets at zero; the first one keeps that
        // zero, later ones continue from the merged length.
        let skip = usize::from(index > 0);
        merged_offsets.extend(chunk_offsets[skip..].iter().map(|offset| *offset + base));
        merged.extend_from_slice(&chunk);
    }
    Ok((merged, LanceBuffer::reinterpret_vec(merged_offsets)))
}

/// String bytes sampled to compare FSST with per-value general compression.
const PER_VALUE_SAMPLE_BYTES: usize = 64 * 1024;
/// Values sampled to compare FSST with per-value general compression. Empty
/// values add no bytes, so the byte budget alone does not bound the sample.
const PER_VALUE_SAMPLE_VALUES: usize = 1024;
/// Evenly spaced windows of consecutive values that make up a large page's sample.
const PER_VALUE_SAMPLE_WINDOWS: usize = 16;

/// Whether FSST stores `data` in fewer bytes than compressing each value on its
/// own with `compressor`.
///
/// Per-value compression cannot reuse context across values, so short values
/// often compress better with one page-wide FSST symbol table. The estimate
/// compresses a bounded sample of the page both ways and charges FSST for its
/// symbol table. Per-value compression also frames every value, empty ones
/// included, so that overhead is projected by value count and the compressed
/// content by bytes. Both encodings keep one offset per value, so offsets are
/// not counted.
pub(crate) fn fsst_beats_per_value_compression(
    data: &VariableWidthBlock,
    compressor: &dyn BufferCompressor,
) -> Result<bool> {
    match data.bits_per_offset {
        32 => fsst_beats_per_value_compression_typed::<i32>(data, compressor),
        64 => fsst_beats_per_value_compression_typed::<i64>(data, compressor),
        _ => Ok(false),
    }
}

fn fsst_beats_per_value_compression_typed<T: OffsetSizeTrait>(
    data: &VariableWidthBlock,
    compressor: &dyn BufferCompressor,
) -> Result<bool> {
    let offsets = data.offsets.borrow_to_typed_slice::<T>();
    let offsets = offsets.as_ref();
    let Some(num_values) = offsets.len().checked_sub(1).filter(|&count| count > 0) else {
        return Ok(false);
    };
    let bytes = data.data.as_ref();
    let first_byte = offsets[0].as_usize();
    let page_bytes = offsets[num_values].as_usize() - first_byte;
    if page_bytes == 0 {
        return Ok(false);
    }
    let windows = if page_bytes <= PER_VALUE_SAMPLE_BYTES && num_values <= PER_VALUE_SAMPLE_VALUES {
        1
    } else {
        PER_VALUE_SAMPLE_WINDOWS
    };
    let window_bytes_budget = (page_bytes.min(PER_VALUE_SAMPLE_BYTES) / windows).max(1);
    let window_values_budget = (PER_VALUE_SAMPLE_VALUES / windows).max(1);

    // The frame a value gets regardless of its content.
    let mut compressed_value = Vec::new();
    compressor.compress(&[], &mut compressed_value)?;
    let frame_bytes = compressed_value.len();

    let mut sample = Vec::with_capacity(page_bytes.min(PER_VALUE_SAMPLE_BYTES));
    let mut sample_offsets = Vec::with_capacity(PER_VALUE_SAMPLE_VALUES + 1);
    sample_offsets.push(T::zero());
    let mut per_value_bytes = 0_usize;

    for window in 0..windows {
        let first = (window as u128 * num_values as u128 / windows as u128) as usize;
        let end = (((window + 1) as u128 * num_values as u128 / windows as u128) as usize)
            .min(first.saturating_add(window_values_budget));
        let mut window_bytes = 0;
        for index in first..end {
            let value = &bytes[offsets[index].as_usize()..offsets[index + 1].as_usize()];
            if !value.is_empty()
                && ((window_bytes > 0 && window_bytes + value.len() > window_bytes_budget)
                    || sample.len() + value.len() > PER_VALUE_SAMPLE_BYTES)
            {
                break;
            }
            if value.is_empty() {
                per_value_bytes += frame_bytes;
            } else {
                compressed_value.clear();
                compressor.compress(value, &mut compressed_value)?;
                per_value_bytes += compressed_value.len();
                sample.extend_from_slice(value);
            }
            sample_offsets.push(T::from_usize(sample.len()).ok_or_else(|| {
                Error::internal("FSST sample offsets overflow the page offset type")
            })?);
            window_bytes += value.len();
        }
    }

    // If row-strided windows landed exclusively on empty strings in a sparse
    // page with non-empty text, sample by content byte position so we still
    // measure real text content and compare per-value frame overhead.
    if sample.is_empty() {
        sample_offsets.truncate(1);
        per_value_bytes = 0;
        let mut previous_index = None;
        for slot in 0..PER_VALUE_SAMPLE_WINDOWS {
            let target = first_byte
                + ((2 * slot + 1) as u128 * page_bytes as u128
                    / (2 * PER_VALUE_SAMPLE_WINDOWS) as u128) as usize;
            let (mut low, mut high) = (0, num_values);
            while high - low > 1 {
                let mid = low + (high - low) / 2;
                if offsets[mid].as_usize() <= target {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            if previous_index == Some(low) {
                continue;
            }
            let value = &bytes[offsets[low].as_usize()..offsets[low + 1].as_usize()];
            if value.is_empty() || sample.len() + value.len() > PER_VALUE_SAMPLE_BYTES {
                continue;
            }
            previous_index = Some(low);
            compressed_value.clear();
            compressor.compress(value, &mut compressed_value)?;
            per_value_bytes += compressed_value.len();
            sample.extend_from_slice(value);
            sample_offsets.push(T::from_usize(sample.len()).ok_or_else(|| {
                Error::internal("FSST sample offsets overflow the page offset type")
            })?);
        }
    }
    if sample.is_empty() {
        return Ok(false);
    }
    let sampled_values = sample_offsets.len() - 1;

    // FSST copies a sample below its minimum input size. The page itself is
    // large enough for a symbol table, so that copy only understates FSST.
    let mut symbol_table = vec![0_u8; fsst::fsst::FSST_SYMBOL_TABLE_SIZE];
    let (fsst_bytes, _) = fsst::fsst::compress_into(&mut symbol_table, &sample, &sample_offsets)?;

    let scale_by_bytes =
        |sampled: usize| sampled as u128 * page_bytes as u128 / sample.len() as u128;
    let per_value_content = per_value_bytes.saturating_sub(sampled_values * frame_bytes);
    let page_per_value_bytes =
        num_values as u128 * frame_bytes as u128 + scale_by_bytes(per_value_content);
    let page_fsst_bytes =
        scale_by_bytes(fsst_bytes.len()) + fsst::fsst::FSST_SYMBOL_TABLE_SIZE as u128;
    Ok(page_fsst_bytes < page_per_value_bytes)
}

#[derive(Debug)]
pub struct FsstPerValueDecompressor {
    decompressor: ParsedFsstDecompressor,
    inner_decompressor: Box<dyn VariablePerValueDecompressor>,
}

impl FsstPerValueDecompressor {
    pub fn new(
        symbol_table: LanceBuffer,
        inner_decompressor: Box<dyn VariablePerValueDecompressor>,
    ) -> Self {
        Self {
            decompressor: parse_fsst_symbol_table(symbol_table.as_ref()),
            inner_decompressor,
        }
    }
}

impl VariablePerValueDecompressor for FsstPerValueDecompressor {
    fn allocates_output(&self) -> bool {
        true
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self
                .decompressor
                .as_ref()
                .map_or(0, |_| std::mem::size_of::<FsstDecompressor>())
            + self.inner_decompressor.estimated_size_bytes()
    }

    fn decompress(&self, data: VariableWidthBlock) -> Result<DataBlock> {
        let decompressor = get_fsst_decompressor(&self.decompressor)?;

        // Step 1. Run inner decompressor
        let compressed_variable_data = self
            .inner_decompressor
            .decompress(data)?
            .as_variable_width()
            .unwrap();

        // Step 2. FSST decompress
        let bytes = compressed_variable_data.data.as_ref();
        let num_values = compressed_variable_data.num_values;
        let num_offsets = (num_values + 1) as usize;

        match compressed_variable_data.bits_per_offset {
            32 => {
                let offsets = compressed_variable_data
                    .offsets
                    .borrow_to_typed_slice::<i32>();
                let offsets = &offsets.as_ref()[..num_offsets.min(offsets.len())];
                let (mut decompress_bytes_buf, decompress_offset_buf) = decompressor
                    .decompress_into(bytes, offsets)
                    .map_err(map_fsst_error)?;
                // The values become the batch's buffer, so release the unused 8x headroom
                decompress_bytes_buf.shrink_to_fit();

                Ok(DataBlock::VariableWidth(VariableWidthBlock {
                    data: LanceBuffer::from(decompress_bytes_buf),
                    offsets: LanceBuffer::reinterpret_vec(decompress_offset_buf),
                    bits_per_offset: 32,
                    num_values,
                    block_info: BlockInfo::new(),
                }))
            }
            64 => {
                let offsets = compressed_variable_data
                    .offsets
                    .borrow_to_typed_slice::<i64>();
                let offsets = &offsets.as_ref()[..num_offsets.min(offsets.len())];
                let (mut decompress_bytes_buf, decompress_offset_buf) = decompressor
                    .decompress_into(bytes, offsets)
                    .map_err(map_fsst_error)?;
                // The values become the batch's buffer, so release the unused 8x headroom
                decompress_bytes_buf.shrink_to_fit();

                Ok(DataBlock::VariableWidth(VariableWidthBlock {
                    data: LanceBuffer::from(decompress_bytes_buf),
                    offsets: LanceBuffer::reinterpret_vec(decompress_offset_buf),
                    bits_per_offset: 64,
                    num_values,
                    block_info: BlockInfo::new(),
                }))
            }
            _ => panic!(
                "Unsupported offset type {}",
                compressed_variable_data.bits_per_offset,
            ),
        }
    }

    fn decompressed_size(
        &self,
        data: &[u8],
        offsets_bytes: &[u8],
        bits_per_offset: u8,
    ) -> Option<u64> {
        let fsst_compressed_size =
            self.inner_decompressor
                .decompressed_size(data, offsets_bytes, bits_per_offset)?;
        // The vendored FSST decoder expands each compressed value by at most 8x.
        fsst_compressed_size.checked_mul(8)
    }
}

#[derive(Debug)]
pub struct FsstMiniBlockDecompressor {
    decompressor: ParsedFsstDecompressor,
    inner_decompressor: Box<dyn MiniBlockDecompressor>,
}

impl FsstMiniBlockDecompressor {
    pub fn new(
        description: &metadata::Fsst,
        inner_decompressor: Box<dyn MiniBlockDecompressor>,
    ) -> Self {
        Self {
            decompressor: parse_fsst_symbol_table(description.symbol_table.as_ref()),
            inner_decompressor,
        }
    }
}

impl MiniBlockDecompressor for FsstMiniBlockDecompressor {
    fn num_buffers(&self) -> usize {
        self.inner_decompressor.num_buffers()
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self
                .decompressor
                .as_ref()
                .map_or(0, |_| std::mem::size_of::<FsstDecompressor>())
            + self.inner_decompressor.estimated_size_bytes()
    }

    fn decoded_bytes_from_chunk(
        &self,
        chunk_buffers: &[LanceBuffer],
        offset_in_chunk: u64,
        num_rows: u64,
    ) -> Option<u64> {
        self.inner_decompressor
            .decoded_bytes_from_chunk(chunk_buffers, offset_in_chunk, num_rows)?
            .checked_mul(8)
    }

    fn decoded_bytes_from_range(
        &self,
        chunk_buffers: &[LanceBuffer],
        num_values: u64,
        range: std::ops::Range<u64>,
    ) -> Option<u64> {
        // FSST expands compressed bytes by at most 8x; scaling offset bytes too is conservative.
        self.inner_decompressor
            .decoded_bytes_from_range(chunk_buffers, num_values, range)?
            .checked_mul(8)
    }

    fn stored_chunk_allocation_overhead(&self, num_values: u64) -> Option<u64> {
        self.inner_decompressor
            .stored_chunk_allocation_overhead(num_values)
    }

    fn decoded_bytes_from_buffer_sizes(
        &self,
        buffer_sizes: &[u64],
        offset_in_chunk: u64,
        num_rows: u64,
    ) -> Option<u64> {
        // FSST expands values by at most 8x; scaling offset bytes too is conservative.
        self.inner_decompressor
            .decoded_bytes_from_buffer_sizes(buffer_sizes, offset_in_chunk, num_rows)?
            .checked_mul(8)
    }

    fn allocates_output(&self) -> bool {
        true
    }

    fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        self.decompress_range(data, num_values, 0..num_values)
    }

    fn decompress_range(
        &self,
        data: Vec<LanceBuffer>,
        num_values: u64,
        range: std::ops::Range<u64>,
    ) -> Result<DataBlock> {
        if range.start > range.end || range.end > num_values {
            return Err(Error::corrupt_file_named(
                "fsst mini-block",
                format!(
                    "selection {:?} exceeds {} values in fsst mini-block chunk",
                    range, num_values
                ),
            ));
        }
        let decompressor = get_fsst_decompressor(&self.decompressor)?;
        let selected_values = range.end - range.start;

        // Step 1. decompress selected range using the inner mini-block decompressor
        let compressed_data_block = self
            .inner_decompressor
            .decompress_range(data, num_values, range)?;
        let DataBlock::VariableWidth(compressed_data_block) = compressed_data_block else {
            return Err(Error::corrupt_file_named(
                "fsst mini-block",
                "FSST inner mini-block decompressor must output VariableWidth DataBlock",
            ));
        };

        // Step 2. FSST decompress only the selected range using the pre-parsed symbol table
        let bytes = compressed_data_block.data.as_ref();
        let num_offsets = usize::try_from(selected_values)
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| {
                Error::corrupt_file_named(
                    "fsst mini-block",
                    format!("FSST selection count {selected_values} overflows usize"),
                )
            })?;
        let (mut decompress_bytes_buf, decompress_offset_buf) = match compressed_data_block
            .bits_per_offset
        {
            64 => {
                let offsets = compressed_data_block.offsets.borrow_to_typed_slice::<i64>();
                let offsets = offsets.as_ref();
                if offsets.len() < num_offsets {
                    return Err(Error::corrupt_file_named(
                        "fsst mini-block",
                        format!(
                            "FSST inner mini-block returned {} offsets, expected at least {num_offsets}",
                            offsets.len()
                        ),
                    ));
                }
                let (bytes_buf, offset_buf) = decompressor
                    .decompress_into(bytes, &offsets[..num_offsets])
                    .map_err(map_fsst_error)?;
                (bytes_buf, LanceBuffer::reinterpret_vec(offset_buf))
            }
            32 => {
                let offsets = compressed_data_block.offsets.borrow_to_typed_slice::<i32>();
                let offsets = offsets.as_ref();
                if offsets.len() < num_offsets {
                    return Err(Error::corrupt_file_named(
                        "fsst mini-block",
                        format!(
                            "FSST inner mini-block returned {} offsets, expected at least {num_offsets}",
                            offsets.len()
                        ),
                    ));
                }
                let (bytes_buf, offset_buf) = decompressor
                    .decompress_into(bytes, &offsets[..num_offsets])
                    .map_err(map_fsst_error)?;
                (bytes_buf, LanceBuffer::reinterpret_vec(offset_buf))
            }
            bits => {
                return Err(Error::corrupt_file_named(
                    "fsst mini-block",
                    format!("unsupported FSST offset width {bits}"),
                ));
            }
        };

        // Release unused 8x decompression headroom so `allocates_output() == true`
        // upholds exact capacity without pinning oversized buffers.
        decompress_bytes_buf.shrink_to_fit();

        Ok(DataBlock::VariableWidth(VariableWidthBlock {
            data: LanceBuffer::from(decompress_bytes_buf),
            offsets: decompress_offset_buf,
            bits_per_offset: compressed_data_block.bits_per_offset,
            num_values: selected_values,
            block_info: BlockInfo::new(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use arrow_array::{LargeStringArray, StringArray};
    use fsst::fsst::{FSST_SYMBOL_TABLE_SIZE, compress, decompress};
    use lance_core::Error;
    use lance_core::utils::tokio::with_compute_concurrency;
    use lance_datagen::{ByteCount, RowCount};

    use super::{
        FsstBlockEncoder, FsstMiniBlockDecompressor, FsstPerValueEncoder, VariableEncoder,
        map_fsst_error,
    };
    use crate::encodings::logical::primitive::fullzip::PerValueCompressor;
    use crate::{
        buffer::LanceBuffer,
        compression::{
            BlockCompressor, DecompressionStrategy, DefaultDecompressionStrategy,
            MiniBlockDecompressor, PlanarDecompressionStrategy,
        },
        data::DataBlock,
        encodings::physical::{binary::BinaryMiniBlockDecompressor, value::ValueDecompressor},
        format::{EncodingUtils, metadata},
        testing::{TestCases, TestEncoding, check_round_trip_encoding_of_data},
    };

    #[test]
    fn fsst_block_preserves_empty_items_and_uses_the_standard_variable_header() {
        let (payload, encoding) = FsstBlockEncoder
            .compress(DataBlock::from_array(StringArray::from(vec!["", "a", ""])))
            .unwrap();
        let payload = payload.unwrap();
        let mut expected = [32_u32, 24, 0, 0, 1, 1]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        expected.push(b'a');
        assert_eq!(payload.as_ref(), expected.as_slice());
        let base = DefaultDecompressionStrategy::default();
        let error = base.create_block_decompressor(&encoding).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("fsst"), "{error}");
        let decoder = PlanarDecompressionStrategy::new(&base)
            .create_block_decompressor(&encoding)
            .unwrap();
        let decoded = decoder
            .decompress(Some(payload), 3)
            .unwrap()
            .as_variable_width()
            .unwrap();
        assert_eq!(decoded.data.as_ref(), b"a");
        assert_eq!(
            decoded.offsets.borrow_to_typed_slice::<i32>().as_ref(),
            &[0, 0, 1, 1]
        );
    }

    #[rstest::rstest]
    #[case::wrong_width(&[64, 20, 0, 1, 2], &[0, 0], "header")]
    #[case::missing_offset(&[32, 16, 0, 1, 2], &[0, 0], "offset bytes")]
    #[case::nonzero_start(&[32, 20, 1, 1, 2], &[0, 0], "first offset")]
    #[case::out_of_bounds(&[32, 20, 0, 2, 1], &[0], "out of bounds")]
    #[case::decreasing(&[32, 24, 0, 2, 1, 2], &[0, 0], "decreases")]
    #[case::trailing_data(&[32, 20, 0, 0, 1], &[0, 0], "Final offset")]
    #[case::undeclared(&[32, 20, 0, 0, 1], &[1], "Undeclared symbol")]
    #[case::split_escape(&[32, 20, 0, 1, 2], &[255, 0], "escape")]
    fn fsst_block_rejects_corrupt_payloads(
        #[case] words: &[u32],
        #[case] bytes: &[u8],
        #[case] message: &str,
    ) {
        // One symbol, code 0, expands to the byte 'x'.
        let mut table = vec![0; FSST_SYMBOL_TABLE_SIZE];
        table[..8].copy_from_slice(&0x46535354_01000001_u64.to_le_bytes());
        table[8] = b'x';
        table[16] = 1;
        let encoding = EncodingUtils::fsst(EncodingUtils::variable(EncodingUtils::flat(32)), table);
        let base = DefaultDecompressionStrategy::default();
        let decoder = PlanarDecompressionStrategy::new(&base)
            .create_block_decompressor(&encoding)
            .unwrap();
        let mut payload = words
            .iter()
            .copied()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        payload.extend_from_slice(bytes);
        let error = decoder
            .decompress(Some(LanceBuffer::from(payload)), words.len() as u64 - 3)
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[rstest::rstest]
    #[case::valid(&[64], 1, 2, Some(512))]
    #[case::empty_selection(&[16], 1, 0, Some(128))]
    #[case::largest_aligned_bound(&[u64::MAX / 8 - 7], 0, 1, Some(u64::MAX - 63))]
    #[case::expansion_overflow(&[u64::MAX / 8 + 1], 0, 1, None)]
    #[case::missing_buffer(&[], 0, 1, None)]
    #[case::extra_buffer(&[16, 16], 0, 1, None)]
    #[case::unaligned(&[15], 0, 1, None)]
    #[case::missing_offsets(&[0], 0, 1, None)]
    #[case::range_exceeds_buffer(&[16], 3, 1, None)]
    #[case::range_overflow(&[16], u64::MAX, 1, None)]
    fn test_fsst_miniblock_buffer_size_estimate(
        #[case] sizes: &[u64],
        #[case] offset: u64,
        #[case] num_rows: u64,
        #[case] expected: Option<u64>,
        #[values(32, 64)] bits_per_offset: u8,
    ) {
        let decoder = FsstMiniBlockDecompressor::new(
            &metadata::Fsst::default(),
            Box::new(BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap()),
        );
        assert_eq!(
            decoder.decoded_bytes_from_buffer_sizes(sizes, offset, num_rows),
            expected
        );
    }

    #[test]
    fn test_fsst_miniblock_buffer_size_estimate_requires_inner_bound() {
        let decoder = FsstMiniBlockDecompressor::new(
            &metadata::Fsst::default(),
            Box::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 32,
            })),
        );
        assert_eq!(decoder.decoded_bytes_from_buffer_sizes(&[64], 0, 1), None);
    }

    #[test]
    fn test_fsst_miniblock_range_estimate_generic_binary() {
        let inner = BinaryMiniBlockDecompressor::from_variable(&metadata::Variable {
            offsets: Some(Box::new(EncodingUtils::range(32, 0, 3))),
        })
        .unwrap();
        let decoder = FsstMiniBlockDecompressor::new(&metadata::Fsst::default(), Box::new(inner));
        let buffers = [LanceBuffer::from(vec![0_u8; 6])];

        // Generic binary layout cannot size chunks without knowing num_values.
        assert_eq!(decoder.decoded_bytes_from_chunk(&buffers, 0, 2), None);
        // Range sizing delegates to the generic binary inner decompressor and scales by 8x.
        // 1 value of 3 compressed bytes + 2 u32 offsets (8 bytes) = 11 -> 88 bytes.
        assert_eq!(
            decoder.decoded_bytes_from_range(&buffers, 2, 1..2),
            Some(88)
        );
        // 2 values of 6 compressed bytes + 3 u32 offsets (12 bytes) = 18 -> 144 bytes.
        assert_eq!(
            decoder.decoded_bytes_from_range(&buffers, 2, 0..2),
            Some(144)
        );
        assert_eq!(decoder.decoded_bytes_from_range(&buffers, 2, 0..3), None);
        assert_eq!(decoder.stored_chunk_allocation_overhead(2), Some(12));
    }

    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_fsst(
        #[values(false, true)] explicit: bool,
        #[values(
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        let test_cases = TestCases::default()
            .with_expected_encoding("fsst")
            .with_encoding(encoding);

        // Generate data suitable for FSST (large strings, total size > 32KB)
        let arr = lance_datagen::gen_batch()
            .anon_col(lance_datagen::array::rand_utf8(ByteCount::from(100), false))
            .into_batch_rows(RowCount::from(5000))
            .unwrap()
            .column(0)
            .clone();

        let metadata = if explicit {
            HashMap::from([("lance-encoding:compression".to_string(), "fsst".to_string())])
        } else {
            // Automatic selection requires max_len >= 5 and total_size >= 32KB.
            HashMap::new()
        };
        check_round_trip_encoding_of_data(vec![arr], &test_cases, metadata).await;
    }

    #[test]
    fn test_corrupt_fsst_symbol_table_is_corrupt_file() {
        let input = "the rain in spain stays mainly in the plain ".repeat(2048);
        let array = StringArray::from(vec![input.as_str()]);
        let mut symbol_table = [0u8; FSST_SYMBOL_TABLE_SIZE];
        let mut compressed = vec![0u8; array.value_data().len().max(1)];
        let mut compressed_offsets = vec![0i32; array.value_offsets().len()];
        compress(
            symbol_table.as_mut(),
            array.value_data(),
            array.value_offsets(),
            &mut compressed,
            &mut compressed_offsets,
        )
        .unwrap();

        let st_info = u64::from_ne_bytes(symbol_table[..8].try_into().unwrap());
        assert!(st_info & (1 << 24) != 0, "expected decoder_switch_on input");
        let n_symbols = (st_info & 255) as usize;
        assert!(n_symbols > 0);
        symbol_table[8 + n_symbols * 8] = 9;

        let mut out = vec![0u8; compressed.len() * 8];
        let mut out_offsets = vec![0i32; compressed_offsets.len()];
        let err = decompress(
            &symbol_table,
            &compressed,
            &compressed_offsets,
            &mut out,
            &mut out_offsets,
        )
        .map_err(map_fsst_error)
        .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("symbol length"), "{err}");
    }

    /// A page of mostly empty strings stops sampling at the value budget,
    /// and still charges per-value compression its frame for every row.
    #[test]
    fn test_fsst_per_value_probe_bounds_empty_values() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::data::{BlockInfo, VariableWidthBlock};
        use crate::encodings::physical::block::{BufferCompressor, CompressionConfig};

        /// Stores each value uncompressed behind an 8-byte length frame.
        #[derive(Debug, Default)]
        struct FramedCopy {
            calls: AtomicUsize,
            input_bytes: AtomicUsize,
        }
        impl BufferCompressor for FramedCopy {
            fn compress(&self, input: &[u8], output: &mut Vec<u8>) -> lance_core::Result<()> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.input_bytes.fetch_add(input.len(), Ordering::Relaxed);
                output.extend_from_slice(&(input.len() as u64).to_le_bytes());
                output.extend_from_slice(input);
                Ok(())
            }
            fn decompress(&self, _input: &[u8], _output: &mut Vec<u8>) -> lance_core::Result<()> {
                unreachable!()
            }
            fn config(&self) -> CompressionConfig {
                CompressionConfig::default()
            }
        }

        let num_values = 1_000_000;
        let text = b"the history of the city by the river was founded in a century";
        let mut bytes = Vec::new();
        let mut offsets = vec![0_i32];
        for row in 0..num_values {
            if row % 1000 == 0 {
                bytes.extend_from_slice(text);
            }
            offsets.push(bytes.len() as i32);
        }
        let data = VariableWidthBlock {
            data: LanceBuffer::from(bytes),
            offsets: LanceBuffer::reinterpret_vec(offsets),
            bits_per_offset: 32,
            num_values: num_values as u64,
            block_info: BlockInfo::new(),
        };
        let compressor = FramedCopy::default();
        assert!(super::fsst_beats_per_value_compression(&data, &compressor).unwrap());
        let calls = compressor.calls.load(Ordering::Relaxed);
        let input_bytes = compressor.input_bytes.load(Ordering::Relaxed);
        assert!(calls <= super::PER_VALUE_SAMPLE_VALUES + 1, "{calls} calls");
        assert!(
            input_bytes <= super::PER_VALUE_SAMPLE_BYTES,
            "{input_bytes} bytes"
        );

        // 1,024 rows of 4,095 bytes must still respect the 64 KiB sample cap.
        let near_max = b"the quick brown fox jumps over the lazy dog 0123456789 ".repeat(75);
        let near_max = &near_max[..4095];
        let mut bytes = Vec::with_capacity(1024 * near_max.len());
        let mut offsets = Vec::with_capacity(1025);
        offsets.push(0_i32);
        for _ in 0..1024 {
            bytes.extend_from_slice(near_max);
            offsets.push(bytes.len() as i32);
        }
        let data = VariableWidthBlock {
            data: LanceBuffer::from(bytes),
            offsets: LanceBuffer::reinterpret_vec(offsets),
            bits_per_offset: 32,
            num_values: 1024,
            block_info: BlockInfo::new(),
        };
        let compressor = FramedCopy::default();
        assert!(super::fsst_beats_per_value_compression(&data, &compressor).unwrap());
        assert!(
            compressor.input_bytes.load(Ordering::Relaxed) <= super::PER_VALUE_SAMPLE_BYTES,
            "compressed {} bytes",
            compressor.input_bytes.load(Ordering::Relaxed)
        );

        // Sparse text where row-strided windows miss every non-empty row:
        // byte-position fallback still locates non-empty text and selects FSST.
        let mut bytes = Vec::new();
        let mut offsets = Vec::with_capacity(65_537);
        offsets.push(0_i32);
        for row in 0..65_536 {
            if row % 4096 == 100 {
                bytes.extend_from_slice(near_max);
            }
            offsets.push(bytes.len() as i32);
        }
        let data = VariableWidthBlock {
            data: LanceBuffer::from(bytes),
            offsets: LanceBuffer::reinterpret_vec(offsets),
            bits_per_offset: 32,
            num_values: 65_536,
            block_info: BlockInfo::new(),
        };
        let compressor = FramedCopy::default();
        assert!(super::fsst_beats_per_value_compression(&data, &compressor).unwrap());
        assert!(
            compressor.input_bytes.load(Ordering::Relaxed) <= super::PER_VALUE_SAMPLE_BYTES,
            "compressed {} bytes",
            compressor.input_bytes.load(Ordering::Relaxed)
        );
    }

    #[test]
    fn test_fsst_miniblock_decompress_range_and_allocates_output() {
        use crate::compression::MiniBlockDecompressor;
        use crate::data::VariableWidthBlock;
        use crate::encodings::physical::binary::BinaryMiniBlockDecompressor;
        use crate::format::pb23 as metadata;

        fn encode_fsst_legacy_chunk(
            values: &[&str],
            bits_per_offset: u8,
        ) -> (LanceBuffer, Vec<u8>) {
            let mut raw = Vec::new();
            let mut symbol_table = vec![0_u8; FSST_SYMBOL_TABLE_SIZE];
            let chunk = if bits_per_offset == 64 {
                let mut offs = Vec::with_capacity(values.len() + 1);
                offs.push(0_i64);
                for s in values {
                    raw.extend_from_slice(s.as_bytes());
                    offs.push(raw.len() as i64);
                }
                let (fsst_bytes, fsst_offsets) =
                    fsst::fsst::compress_into(&mut symbol_table, &raw, &offs).unwrap();
                let bytes_start = (fsst_offsets.len() * std::mem::size_of::<u64>()) as u64;
                let mut buf = Vec::with_capacity(bytes_start as usize + fsst_bytes.len());
                for off in fsst_offsets {
                    buf.extend_from_slice(&(off as u64 + bytes_start).to_le_bytes());
                }
                buf.extend_from_slice(&fsst_bytes);
                while !buf.len().is_multiple_of(8) {
                    buf.push(0);
                }
                buf
            } else {
                let mut offs = Vec::with_capacity(values.len() + 1);
                offs.push(0_i32);
                for s in values {
                    raw.extend_from_slice(s.as_bytes());
                    offs.push(raw.len() as i32);
                }
                let (fsst_bytes, fsst_offsets) =
                    fsst::fsst::compress_into(&mut symbol_table, &raw, &offs).unwrap();
                let bytes_start = (fsst_offsets.len() * std::mem::size_of::<u32>()) as u32;
                let mut buf = Vec::with_capacity(bytes_start as usize + fsst_bytes.len());
                for off in fsst_offsets {
                    buf.extend_from_slice(&(off as u32 + bytes_start).to_le_bytes());
                }
                buf.extend_from_slice(&fsst_bytes);
                while !buf.len().is_multiple_of(8) {
                    buf.push(0);
                }
                buf
            };
            (LanceBuffer::from(chunk), symbol_table)
        }

        fn extract_strings(block: &VariableWidthBlock) -> Vec<String> {
            let bytes = block.data.as_ref();
            let n = block.num_values as usize;
            if block.bits_per_offset == 64 {
                let offs = block.offsets.borrow_to_typed_slice::<i64>();
                (0..n)
                    .map(|i| {
                        let s = offs.as_ref()[i] as usize;
                        let e = offs.as_ref()[i + 1] as usize;
                        String::from_utf8(bytes[s..e].to_vec()).unwrap()
                    })
                    .collect()
            } else {
                let offs = block.offsets.borrow_to_typed_slice::<i32>();
                (0..n)
                    .map(|i| {
                        let s = offs.as_ref()[i] as usize;
                        let e = offs.as_ref()[i + 1] as usize;
                        String::from_utf8(bytes[s..e].to_vec()).unwrap()
                    })
                    .collect()
            }
        }

        // Use > 32 KiB raw payload (~60 KiB) so FSST actually trains a symbol table and
        // activates `decoder_switch_on == true` (making the `shrink_to_fit()` exact-capacity
        // assertion genuinely non-vacuous).
        let owned_strings: Vec<String> = (0..1024)
            .map(|i| {
                if i % 17 == 0 {
                    String::new()
                } else {
                    format!(
                        "https://example.org/users/{i:04}/events/stream_payload_record_{}",
                        i % 13
                    )
                }
            })
            .collect();
        let raw_payload_bytes: usize = owned_strings.iter().map(String::len).sum();
        assert!(
            raw_payload_bytes > 32 * 1024,
            "FSST test corpus must exceed 32 KiB compression threshold"
        );
        let refs: Vec<&str> = owned_strings.iter().map(String::as_str).collect();
        let chunk_values = refs.len() as u64;

        for bits_per_offset in [32_u8, 64_u8] {
            let (chunk_buf, symbol_table) = encode_fsst_legacy_chunk(&refs, bits_per_offset);
            let offsets_header_bytes = (refs.len() + 1) * (bits_per_offset as usize / 8);
            assert!(
                chunk_buf.len() < offsets_header_bytes + raw_payload_bytes,
                "FSST compression must be active (compressed={}, raw+offsets={})",
                chunk_buf.len(),
                offsets_header_bytes + raw_payload_bytes
            );
            let inner: Box<dyn MiniBlockDecompressor> =
                Box::new(BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap());
            let decompressor = FsstMiniBlockDecompressor::new(
                &metadata::Fsst {
                    symbol_table: symbol_table.into(),
                    values: None,
                },
                inner,
            );
            assert!(decompressor.allocates_output());

            let input_start = chunk_buf.as_ptr() as usize;
            let input_end = input_start + chunk_buf.len();

            let full = decompressor
                .decompress(vec![chunk_buf.clone()], chunk_values)
                .unwrap();
            let DataBlock::VariableWidth(full_vw) = full else {
                panic!("expected VariableWidth");
            };
            let full_strings = extract_strings(&full_vw);
            assert_eq!(full_strings, owned_strings);

            let ranges = [
                0..0,
                7..7,
                chunk_values..chunk_values,
                0..1,
                1..2,
                17..18,
                (chunk_values - 1)..chunk_values,
                3..19,
                0..chunk_values,
            ];
            for r in ranges {
                let sub = decompressor
                    .decompress_range(vec![chunk_buf.clone()], chunk_values, r.clone())
                    .unwrap();
                let DataBlock::VariableWidth(sub_vw) = sub else {
                    panic!("expected VariableWidth");
                };
                assert_eq!(sub_vw.bits_per_offset, bits_per_offset);
                assert_eq!(sub_vw.num_values, r.end - r.start);
                assert_eq!(
                    extract_strings(&sub_vw),
                    full_strings[r.start as usize..r.end as usize]
                );

                // Verify `allocates_output() == true` exact capacity and non-pinning.
                let data_arrow = sub_vw.data.into_buffer();
                assert_eq!(
                    data_arrow.capacity(),
                    data_arrow.len(),
                    "FSST data buffer must have exact capacity for range {r:?}"
                );
                if !data_arrow.is_empty() {
                    let ptr = data_arrow.as_ptr() as usize;
                    assert!(
                        ptr < input_start || ptr >= input_end,
                        "FSST data buffer must not pin input chunk"
                    );
                }
                let offs_arrow = sub_vw.offsets.into_buffer();
                assert_eq!(
                    offs_arrow.capacity(),
                    offs_arrow.len(),
                    "FSST offsets buffer must have exact capacity for range {r:?}"
                );
                let offs_ptr = offs_arrow.as_ptr() as usize;
                assert!(
                    offs_ptr < input_start || offs_ptr >= input_end,
                    "FSST offsets buffer must not pin input chunk"
                );
            }

            // Out-of-bounds and inverted ranges must return CorruptFile, never panic.
            for bad in [
                chunk_values..(chunk_values + 1),
                std::ops::Range { start: 5, end: 3 },
                0..(chunk_values + 1),
            ] {
                let err = decompressor
                    .decompress_range(vec![chunk_buf.clone()], chunk_values, bad)
                    .unwrap_err();
                assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
            }
        }

        // Verify `decoder_switch_on == false` (tiny input below FSST compression threshold)
        // still returns exact-capacity, non-pinning buffers.
        let (raw_buf, passthrough_table) = encode_fsst_legacy_chunk(&["abc", "", "xyz"], 32);
        let passthrough = FsstMiniBlockDecompressor::new(
            &metadata::Fsst {
                symbol_table: passthrough_table.clone().into(),
                values: None,
            },
            Box::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
        );
        let DataBlock::VariableWidth(sub) = passthrough
            .decompress_range(vec![raw_buf.clone()], 3, 1..3)
            .unwrap()
        else {
            panic!("expected VariableWidth");
        };
        assert_eq!(extract_strings(&sub), vec!["", "xyz"]);
        let raw_ptr_start = raw_buf.as_ptr() as usize;
        let raw_ptr_end = raw_ptr_start + raw_buf.len();
        let data_arrow = sub.data.into_buffer();
        assert_eq!(data_arrow.capacity(), data_arrow.len());
        let data_ptr = data_arrow.as_ptr() as usize;
        assert!(data_ptr < raw_ptr_start || data_ptr >= raw_ptr_end);

        // Non-VariableWidth inner decompressor must return CorruptFile instead of panicking.
        let fixed_inner: Box<dyn MiniBlockDecompressor> = Box::new(
            crate::encodings::physical::value::ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 32,
            }),
        );
        let bad_fsst = FsstMiniBlockDecompressor::new(
            &metadata::Fsst {
                symbol_table: passthrough_table.into(),
                values: None,
            },
            fixed_inner,
        );
        let err = bad_fsst
            .decompress_range(vec![LanceBuffer::from(vec![0_u8; 16])], 4, 0..2)
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
    }

    /// Distinct, incompressible ASCII values so dictionary/constant detection
    /// cannot shorten the encode and FSST has to do real work.
    fn varied_values(count: usize, width: usize) -> Vec<String> {
        (0..count)
            .map(|row| {
                let mut state = (row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                let mut value = String::with_capacity(width);
                for _ in 0..width {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    value.push((b'a' + (state % 26) as u8) as char);
                }
                value
            })
            .collect()
    }

    fn assert_same_per_value(
        actual: &super::PerValueDataBlock,
        expected: &super::PerValueDataBlock,
    ) {
        let (
            super::PerValueDataBlock::Variable(actual),
            super::PerValueDataBlock::Variable(expected),
        ) = (actual, expected)
        else {
            panic!("expected variable per-value blocks, got {actual:?} / {expected:?}");
        };
        assert_eq!(actual.bits_per_offset, expected.bits_per_offset);
        assert_eq!(actual.num_values, expected.num_values);
        assert_eq!(actual.data.as_ref(), expected.data.as_ref());
        assert_eq!(actual.offsets.as_ref(), expected.offsets.as_ref());
    }

    /// The chunked async path must produce exactly the bytes of the single-task
    /// path, including the symbol table, for both offset widths.
    #[rstest::rstest]
    #[case::utf8(false)]
    #[case::large_utf8(true)]
    #[tokio::test]
    async fn test_chunked_fsst_matches_sync(#[case] large_utf8: bool) {
        let values = varied_values(4_096, 512);
        let block = if large_utf8 {
            DataBlock::from_array(LargeStringArray::from_iter_values(values))
        } else {
            DataBlock::from_array(StringArray::from_iter_values(values))
        };
        let compressor = Arc::new(FsstPerValueEncoder::new(Box::new(
            VariableEncoder::default(),
        )));

        let (sync_block, sync_encoding) = compressor.compress(block.clone()).unwrap();
        let (async_block, async_encoding) = with_compute_concurrency(
            NonZeroUsize::new(4).unwrap(),
            compressor.clone().compress_with_validity_async(block, None),
        )
        .await
        .unwrap();

        assert_eq!(sync_encoding, async_encoding);
        assert_same_per_value(&async_block, &sync_block);
    }

    /// Empty and repeated values still split into ranges and must round-trip
    /// byte-for-byte, offsets included.
    #[tokio::test]
    async fn test_chunked_fsst_matches_sync_with_empty_and_repeated_values() {
        let mut values: Vec<String> = (0..2_400)
            .map(|row| format!("{:0>width$}", row % 97, width = 512))
            .collect();
        values[0].clear();
        values[1_000].clear();
        let block = DataBlock::from_array(StringArray::from_iter_values(values));
        let compressor = Arc::new(FsstPerValueEncoder::new(Box::new(
            VariableEncoder::default(),
        )));

        let (sync_block, sync_encoding) = compressor.compress(block.clone()).unwrap();
        let (async_block, async_encoding) = with_compute_concurrency(
            NonZeroUsize::new(4).unwrap(),
            compressor.clone().compress_with_validity_async(block, None),
        )
        .await
        .unwrap();

        assert_eq!(sync_encoding, async_encoding);
        assert_same_per_value(&async_block, &sync_block);
    }

    /// A page below the parallel floor keeps the single-task path and still
    /// matches the synchronous encode.
    #[tokio::test]
    async fn test_small_fsst_page_matches_sync() {
        let values = varied_values(128, 256);
        let block = DataBlock::from_array(StringArray::from_iter_values(values));
        let compressor = Arc::new(FsstPerValueEncoder::new(Box::new(
            VariableEncoder::default(),
        )));

        let (sync_block, sync_encoding) = compressor.compress(block.clone()).unwrap();
        let (async_block, async_encoding) = with_compute_concurrency(
            NonZeroUsize::new(4).unwrap(),
            compressor.clone().compress_with_validity_async(block, None),
        )
        .await
        .unwrap();

        assert_eq!(sync_encoding, async_encoding);
        assert_same_per_value(&async_block, &sync_block);
    }
}
