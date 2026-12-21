// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! # Byte Stream Split (BSS) Miniblock Format
//!
//! Byte Stream Split is a data transformation technique that improves compression
//! by reorganizing multi-byte values to group bytes from the same position together.
//! This is particularly effective for data where some byte positions have low entropy.
//!
//! ## How It Works
//!
//! BSS splits multi-byte values by byte position, creating separate streams
//! for each byte position across all values. This transformation is most beneficial
//! when certain byte positions have low entropy (e.g., high-order bytes that are
//! mostly zeros, sign-extended bytes, or floating-point sign/exponent bytes that
//! cluster around common values).
//!
//! ### Example
//!
//! Input data (f32): `[1.0, 2.0, 3.0, 4.0]`
//!
//! In little-endian bytes:
//! - 1.0 = `[00, 00, 80, 3F]`
//! - 2.0 = `[00, 00, 00, 40]`
//! - 3.0 = `[00, 00, 40, 40]`
//! - 4.0 = `[00, 00, 80, 40]`
//!
//! After BSS transformation:
//! - Byte stream 0: `[00, 00, 00, 00]` (all first bytes)
//! - Byte stream 1: `[00, 00, 00, 00]` (all second bytes)
//! - Byte stream 2: `[80, 00, 40, 80]` (all third bytes)
//! - Byte stream 3: `[3F, 40, 40, 40]` (all fourth bytes)
//!
//! Output: `[00, 00, 00, 00, 00, 00, 00, 00, 80, 00, 40, 80, 3F, 40, 40, 40]`
//!
//! ## Compression Benefits
//!
//! BSS itself doesn't compress data - it reorders it. The compression benefit
//! comes when BSS is combined with general-purpose compression (e.g., LZ4):
//!
//! 1. **Timestamps**: Sequential timestamps have similar high-order bytes
//! 2. **Sensor data**: Readings often vary in a small range, sharing exponent bits
//! 3. **Financial data**: Prices may cluster around certain values
//!
//! ## Supported Types
//!
//! - 16-bit values (Lance 2.3 only): Arrow `Float16` and `lance.bfloat16`
//! - 32-bit values (f32, 32-bit timestamps and similar)
//! - 64-bit values (f64, 64-bit timestamps and similar)
//!
//! ## Chunk Handling
//!
//! - The default maximum chunk size depends on data type:
//!   - 16-bit: 2048 values (4KB per chunk)
//!   - f32: 1024 values (4KB per chunk)
//!   - f64: 512 values (4KB per chunk)
//! - Lance 2.2 and later support an explicit byte target for chunks
//! - All chunks share a single global buffer
//! - Non-last chunks always contain power-of-2 values

use std::fmt::Debug;
use std::sync::Arc;

use arrow_array::{cast::AsArray, types::UInt64Type};
use arrow_schema::DataType;
use futures::future::join_all;
#[cfg(target_arch = "x86_64")]
use lance_core::utils::cpu::CpuFeatures;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};

use crate::buffer::LanceBuffer;
use crate::compression::MiniBlockDecompressor;
use crate::compression_config::BssMode;
use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
use crate::encodings::logical::primitive::miniblock::{
    MiniBlockChunk, MiniBlockCompressed, MiniBlockCompressionContext, MiniBlockCompressor,
};
use crate::encodings::physical::block::{
    BufferCompressor, CompressionConfig, GeneralBufferCompressor, LargePagesInFlight,
};
use crate::format::EncodingUtils;
use crate::format::metadata::CompressiveEncoding;
use crate::statistics::{GetStat, Stat};

/// Number of chunk windows [`ByteStreamSplitEncoder::probe_rows_with_general`] compresses.
const PROBE_WINDOWS: usize = 4;
/// Largest window the probe compresses per chunk, bounding a probe to 32 KiB of input.
const PROBE_WINDOW_BYTES: usize = 8 * 1024;

/// Byte Stream Split encoder for floating point values
///
/// This encoding splits floating point values by byte position and stores
/// each byte stream separately. This improves compression ratios for
/// floating point data with similar patterns.
///
/// 16-bit values are part of the unstable Lance 2.3 grammar only. Stable
/// writers must keep selecting 32- or 64-bit values.
#[derive(Debug, Clone)]
pub struct ByteStreamSplitEncoder {
    bits_per_value: usize,
}

impl ByteStreamSplitEncoder {
    pub fn new(bits_per_value: usize) -> Self {
        assert!(
            matches!(bits_per_value, 16 | 32 | 64),
            "ByteStreamSplit only supports 16, 32, or 64-bit values"
        );
        Self { bits_per_value }
    }

    fn bytes_per_value(&self) -> usize {
        self.bits_per_value / 8
    }
}

/// General compression of whole list rows. A byte leaf already forms one
/// stream, so it needs neither a transpose buffer nor a BSS descriptor.
#[derive(Clone)]
pub(crate) enum ListGeneralEncoder {
    Flat8,
    Split(ByteStreamSplitEncoder),
}

impl ListGeneralEncoder {
    pub(crate) fn new(bits_per_value: usize) -> Self {
        match bits_per_value {
            8 => Self::Flat8,
            bits => Self::Split(ByteStreamSplitEncoder::new(bits)),
        }
    }

    fn bytes_per_value(&self) -> usize {
        match self {
            Self::Flat8 => 1,
            Self::Split(encoder) => encoder.bytes_per_value(),
        }
    }

    fn encoding(&self, config: CompressionConfig) -> Result<CompressiveEncoding> {
        let leaf = match self {
            Self::Flat8 => EncodingUtils::flat(8),
            Self::Split(encoder) => EncodingUtils::byte_stream_split(encoder.bits_per_value as u64),
        };
        EncodingUtils::wrapped(config, leaf)
    }

    fn compress_chunk_range(
        &self,
        data: &[u8],
        chunk_lo: usize,
        chunk_hi: usize,
        bytes_per_row: usize,
        bytes_per_chunk: usize,
        compressor: &dyn BufferCompressor,
    ) -> Result<(Vec<u8>, Vec<MiniBlockChunk>)> {
        let byte_lo = chunk_lo * bytes_per_chunk;
        let byte_hi = (chunk_hi * bytes_per_chunk).min(data.len());
        let slice = &data[byte_lo..byte_hi];
        let mut compressed = Vec::with_capacity(slice.len());
        let mut chunks = Vec::with_capacity(chunk_hi - chunk_lo);
        let mut compress = |input: &[u8]| -> Result<()> {
            let start = compressed.len();
            compressor.compress(input, &mut compressed)?;
            let bytes = u32::try_from(compressed.len() - start)
                .map_err(|_| Error::invalid_input("Compressed FSL buffer exceeds u32 bytes"))?;
            chunks.push(MiniBlockChunk {
                buffer_sizes: vec![bytes],
                log_num_values: MiniBlockChunk::log_for_fixed_width_chunk(
                    (input.len() / bytes_per_row) as u64,
                ),
            });
            Ok(())
        };
        let mut inputs = slice.chunks(bytes_per_chunk);
        match self {
            Self::Flat8 => inputs.try_for_each(compress)?,
            Self::Split(encoder) => {
                let width = encoder.bytes_per_value();
                let mut split = vec![0; bytes_per_chunk.min(slice.len())];
                for input in inputs {
                    let output = &mut split[..input.len()];
                    // SAFETY: input and output are separate buffers of equal length. Each
                    // contains a whole number of rows, and thus of fixed-width leaf values.
                    unsafe {
                        split_streams(
                            input.as_ptr(),
                            output.as_mut_ptr(),
                            input.len() / width,
                            width,
                        );
                    }
                    compress(output)?;
                }
            }
        }
        Ok((compressed, chunks))
    }
}

impl ByteStreamSplitEncoder {
    /// Estimate the savings of list compression from a few chunks.
    ///
    /// Splits and compresses up to [`PROBE_WINDOWS`] windows taken at evenly spaced
    /// chunk starts, each at most [`PROBE_WINDOW_BYTES`] of the chunk, and returns
    /// `(raw_bytes, compressed_bytes)` over those windows. Sampling across the page
    /// keeps a skewed first row from deciding for the whole page.
    pub(crate) fn probe_rows_with_general(
        &self,
        data: &FixedWidthDataBlock,
        rows_per_chunk: usize,
        items_per_row: usize,
        compressor: &dyn BufferCompressor,
    ) -> Result<(usize, usize)> {
        let bytes_per_value = self.bytes_per_value();
        let bytes_per_chunk = rows_per_chunk * items_per_row * bytes_per_value;
        let num_chunks = data.data.len().div_ceil(bytes_per_chunk);
        let window_bytes =
            bytes_per_chunk.min(PROBE_WINDOW_BYTES) / bytes_per_value * bytes_per_value;
        let num_windows = num_chunks.min(PROBE_WINDOWS);
        let mut split = vec![0; window_bytes];
        let mut compressed = Vec::with_capacity(num_windows * window_bytes);
        let mut raw_bytes = 0;
        for window in 0..num_windows {
            let start = window * num_chunks / num_windows * bytes_per_chunk;
            let end = (start + window_bytes).min(data.data.len());
            let input = &data.data[start..end];
            let output = &mut split[..input.len()];
            // SAFETY: input and output are separate buffers of equal length. Chunk
            // starts and the window length are multiples of the value width, and so
            // is the page length, so the window holds whole values.
            unsafe {
                split_streams(
                    input.as_ptr(),
                    output.as_mut_ptr(),
                    input.len() / bytes_per_value,
                    bytes_per_value,
                );
            }
            compressor.compress(output, &mut compressed)?;
            raw_bytes += input.len();
        }
        Ok((raw_bytes, compressed.len()))
    }
}

impl ListGeneralEncoder {
    /// Compress independent chunks of whole FSL rows.
    pub(super) fn compress_rows_with_general(
        &self,
        data: &FixedWidthDataBlock,
        rows_per_chunk: usize,
        items_per_row: usize,
        config: CompressionConfig,
    ) -> Result<Option<(MiniBlockCompressed, CompressiveEncoding)>> {
        let bytes_per_row = items_per_row * self.bytes_per_value();
        let bytes_per_chunk = rows_per_chunk * bytes_per_row;
        let num_rows = data.num_values / items_per_row as u64;
        let num_chunks = data.data.len().div_ceil(bytes_per_chunk);
        let compressor = GeneralBufferCompressor::get_compressor(config)?;
        let (compressed, chunks) = self.compress_chunk_range(
            &data.data,
            0,
            num_chunks,
            bytes_per_row,
            bytes_per_chunk,
            compressor.as_ref(),
        )?;
        if compressed.len() >= data.data.len() {
            return Ok(None);
        }
        let encoding = self.encoding(config)?;
        Ok(Some((
            MiniBlockCompressed {
                data: vec![LanceBuffer::from(compressed)],
                chunks,
                num_values: num_rows,
            },
            encoding,
        )))
    }

    /// Asynchronous counterpart of [`Self::compress_rows_with_general`] that fans out
    /// independent chunk ranges across the CPU pool for large pages.
    pub(crate) async fn compress_rows_with_general_async(
        &self,
        data: FixedWidthDataBlock,
        rows_per_chunk: usize,
        items_per_row: usize,
        config: CompressionConfig,
    ) -> Result<Option<(MiniBlockCompressed, CompressiveEncoding)>> {
        let compressor: Arc<dyn BufferCompressor> =
            Arc::from(GeneralBufferCompressor::get_compressor(config)?);
        self.compress_rows_with_compressor_async(
            data,
            rows_per_chunk,
            items_per_row,
            config,
            compressor,
        )
        .await
    }

    async fn compress_rows_with_compressor_async(
        &self,
        data: FixedWidthDataBlock,
        rows_per_chunk: usize,
        items_per_row: usize,
        config: CompressionConfig,
        compressor: Arc<dyn BufferCompressor>,
    ) -> Result<Option<(MiniBlockCompressed, CompressiveEncoding)>> {
        let bytes_per_row = items_per_row * self.bytes_per_value();
        let bytes_per_chunk = rows_per_chunk * bytes_per_row;
        let num_rows = data.num_values / items_per_row as u64;
        let total = data.data.len();
        let num_chunks = total.div_ceil(bytes_per_chunk);
        let encoder = self.clone();

        let in_flight = LargePagesInFlight::enter(total);
        let num_tasks = in_flight.parallelism(total);
        if num_tasks <= 1 || num_chunks <= 1 {
            let (compressed, chunks) = spawn_cpu(move || {
                encoder.compress_chunk_range(
                    &data.data,
                    0,
                    num_chunks,
                    bytes_per_row,
                    bytes_per_chunk,
                    compressor.as_ref(),
                )
            })
            .await?;
            if compressed.len() >= total {
                return Ok(None);
            }
            let encoding = self.encoding(config)?;
            return Ok(Some((
                MiniBlockCompressed {
                    data: vec![LanceBuffer::from(compressed)],
                    chunks,
                    num_values: num_rows,
                },
                encoding,
            )));
        }

        let chunks_per_task = num_chunks.div_ceil(num_tasks);
        let raw = data.data;
        let mut tasks = Vec::with_capacity(num_tasks);
        let mut lo = 0;
        while lo < num_chunks {
            let hi = (lo + chunks_per_task).min(num_chunks);
            let encoder = encoder.clone();
            let raw = raw.clone();
            let compressor = compressor.clone();
            tasks.push(spawn_cpu(move || {
                encoder.compress_chunk_range(
                    &raw,
                    lo,
                    hi,
                    bytes_per_row,
                    bytes_per_chunk,
                    compressor.as_ref(),
                )
            }));
            lo = hi;
        }

        let parts = join_all(tasks)
            .await
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let total_compressed: usize = parts.iter().map(|(buf, _)| buf.len()).sum();
        if total_compressed >= total {
            return Ok(None);
        }

        let (compressed, chunks) = spawn_cpu(move || {
            let mut compressed = Vec::with_capacity(total_compressed);
            let mut chunks = Vec::with_capacity(num_chunks);
            for (buf, part_chunks) in parts {
                compressed.extend_from_slice(&buf);
                chunks.extend(part_chunks);
            }
            Ok::<_, Error>((compressed, chunks))
        })
        .await?;
        let encoding = self.encoding(config)?;
        Ok(Some((
            MiniBlockCompressed {
                data: vec![LanceBuffer::from(compressed)],
                chunks,
                num_values: num_rows,
            },
            encoding,
        )))
    }
}

impl ByteStreamSplitEncoder {
    fn max_chunk_size(&self) -> usize {
        // For ByteStreamSplit, total bytes = bytes_per_value * chunk_size
        // MAX_MINIBLOCK_BYTES = 8186
        // For 16-bit (2 bytes): 8186 / 2 = 4093, so max chunk = 2048 (power of 2)
        // For f32 (4 bytes): 8186 / 4 = 2046, so max chunk = 1024 (power of 2)
        // For f64 (8 bytes): 8186 / 8 = 1023, so max chunk = 512 (power of 2)
        match self.bits_per_value {
            16 => 2048,
            32 => 1024,
            64 => 512,
            _ => unreachable!("ByteStreamSplit only supports 16, 32, or 64 bit values"),
        }
    }
}

impl MiniBlockCompressor for ByteStreamSplitEncoder {
    fn compress(
        &self,
        context: MiniBlockCompressionContext,
        page: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        match page {
            DataBlock::FixedWidth(data) => {
                let num_values = data.num_values;
                let bytes_per_value = self.bytes_per_value();

                if num_values == 0 {
                    return Ok((
                        MiniBlockCompressed {
                            data: vec![],
                            chunks: vec![],
                            num_values: 0,
                        },
                        EncodingUtils::byte_stream_split(self.bits_per_value as u64),
                    ));
                }

                let num_values_usize = usize::try_from(num_values).map_err(|_| {
                    lance_core::Error::invalid_input_source(
                        format!("ByteStreamSplit value count {num_values} overflows usize").into(),
                    )
                })?;
                let total_size =
                    num_values_usize
                        .checked_mul(bytes_per_value)
                        .ok_or_else(|| {
                            lance_core::Error::invalid_input_source(
                                format!(
                                    "ByteStreamSplit byte length overflows usize for {num_values} values"
                                )
                                .into(),
                            )
                        })?;
                let data_slice = data.data.as_ref();
                if data_slice.len() != total_size {
                    return Err(lance_core::Error::invalid_input_source(
                        format!(
                            "Expected {} bytes for ByteStreamSplit compression, but got {}",
                            total_size,
                            data_slice.len()
                        )
                        .into(),
                    ));
                }

                let max_chunk_size = context
                    .fixed_width_values_per_chunk(num_values, 1, 1, |values| {
                        values * bytes_per_value as u64
                    })?
                    .map_or_else(|| self.max_chunk_size(), |values| values as usize);
                let mut global_buffer: Vec<u8> = Vec::with_capacity(total_size);
                let dst_base = global_buffer.as_mut_ptr();
                let mut chunks = Vec::with_capacity(num_values_usize.div_ceil(max_chunk_size));
                let mut processed_values = 0usize;

                while processed_values < num_values_usize {
                    let chunk_size = (num_values_usize - processed_values).min(max_chunk_size);
                    let chunk_offset = processed_values * bytes_per_value;
                    let chunk_bytes = chunk_size * bytes_per_value;

                    // SAFETY: `chunk_offset + chunk_bytes <= total_size == global_buffer.capacity()`
                    // and `data_slice` has length `total_size`. Each iteration writes every byte
                    // in `dst_base.add(chunk_offset)..dst_base.add(chunk_offset + chunk_bytes)`.
                    unsafe {
                        split_streams(
                            data_slice.as_ptr().add(chunk_offset),
                            dst_base.add(chunk_offset),
                            chunk_size,
                            bytes_per_value,
                        );
                    }

                    let log_num_values = if processed_values + chunk_size == num_values_usize {
                        0 // Last chunk
                    } else {
                        chunk_size.ilog2() as u8
                    };

                    debug_assert!(chunk_bytes > 0);
                    chunks.push(MiniBlockChunk {
                        buffer_sizes: vec![chunk_bytes as u32],
                        log_num_values,
                    });

                    processed_values += chunk_size;
                }

                // SAFETY: The loop above partitioned `0..num_values_usize` without gaps and
                // `split_streams` initialized all `chunk_size * bytes_per_value` bytes of each
                // chunk, covering `0..total_size`.
                unsafe {
                    global_buffer.set_len(total_size);
                }

                let data_buffers = vec![LanceBuffer::from(global_buffer)];

                let encoding = EncodingUtils::byte_stream_split(self.bits_per_value as u64);

                Ok((
                    MiniBlockCompressed {
                        data: data_buffers,
                        chunks,
                        num_values,
                    },
                    encoding,
                ))
            }
            _ => Err(lance_core::Error::invalid_input_source(
                "ByteStreamSplit encoding only supports FixedWidth data blocks".into(),
            )),
        }
    }
}

/// Byte Stream Split decompressor
#[derive(Debug)]
pub struct ByteStreamSplitDecompressor {
    bits_per_value: usize,
}

impl ByteStreamSplitDecompressor {
    pub fn new(bits_per_value: usize) -> Self {
        assert!(
            matches!(bits_per_value, 16 | 32 | 64),
            "ByteStreamSplit only supports 16, 32, or 64-bit values"
        );
        Self { bits_per_value }
    }

    fn bytes_per_value(&self) -> usize {
        self.bits_per_value / 8
    }
}

impl MiniBlockDecompressor for ByteStreamSplitDecompressor {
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
            return Err(lance_core::Error::corrupt_file_named(
                "byte-stream-split",
                format!(
                    "mini-block selection {:?} exceeds {} values in chunk",
                    range, num_values
                ),
            ));
        }
        if num_values == 0 {
            return Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::empty(),
                bits_per_value: self.bits_per_value as u64,
                num_values: 0,
                block_info: BlockInfo::new(),
            }));
        }

        let bytes_per_value = self.bytes_per_value();
        let num_values_usize = usize::try_from(num_values).map_err(|_| {
            lance_core::Error::invalid_input_source(
                format!("ByteStreamSplit value count {num_values} overflows usize").into(),
            )
        })?;
        let total_bytes = num_values_usize
            .checked_mul(bytes_per_value)
            .ok_or_else(|| {
                lance_core::Error::invalid_input_source(
                    format!("ByteStreamSplit byte length overflows usize for {num_values} values")
                        .into(),
                )
            })?;

        if data.len() != 1 {
            return Err(lance_core::Error::invalid_input_source(
                format!(
                    "ByteStreamSplit decompression expects 1 buffer, but got {}",
                    data.len()
                )
                .into(),
            ));
        }

        let input_buffer = &data[0];

        if input_buffer.len() != total_bytes {
            return Err(lance_core::Error::invalid_input_source(
                format!(
                    "Expected {} bytes for decompression, but got {}",
                    total_bytes,
                    input_buffer.len()
                )
                .into(),
            ));
        }

        let selected_values = range.end - range.start;
        if selected_values == 0 {
            return Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::empty(),
                bits_per_value: self.bits_per_value as u64,
                num_values: 0,
                block_info: BlockInfo::new(),
            }));
        }

        let range_start = range.start as usize;
        let selected_usize = selected_values as usize;
        let output_bytes = selected_usize * bytes_per_value;
        let mut output: Vec<u8> = Vec::with_capacity(output_bytes);
        // SAFETY: `input_buffer` has length `num_values_usize * bytes_per_value`,
        // `range_start + selected_usize <= num_values_usize` with `selected_usize > 0`,
        // and `output` has capacity `output_bytes == selected_usize * bytes_per_value`.
        // `unsplit_streams_range` reads only within `input_buffer` and writes every byte
        // in `0..output_bytes` before `set_len`.
        unsafe {
            unsplit_streams_range(
                input_buffer.as_ptr().add(range_start),
                output.as_mut_ptr(),
                selected_usize,
                num_values_usize,
                bytes_per_value,
            );
            output.set_len(output_bytes);
        }

        Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::from(output),
            bits_per_value: self.bits_per_value as u64,
            num_values: selected_values,
            block_info: BlockInfo::new(),
        }))
    }

    fn single_fixed_value_bytes(&self) -> Option<usize> {
        Some(self.bytes_per_value())
    }

    fn decompress_single_fixed(
        &self,
        buffers: &[&[u8]],
        num_values: u64,
        row_idx: u64,
        out: &mut [u8],
    ) -> Option<Result<()>> {
        Some((|| {
            if row_idx >= num_values {
                return Err(lance_core::Error::corrupt_file_named(
                    "byte-stream-split",
                    format!(
                        "row index {} exceeds {} values in chunk",
                        row_idx, num_values
                    ),
                ));
            }
            let bytes_per_value = self.bytes_per_value();
            if out.len() != bytes_per_value {
                return Err(lance_core::Error::invalid_input_source(
                    format!(
                        "ByteStreamSplit single-value output expects {} bytes, got {}",
                        bytes_per_value,
                        out.len()
                    )
                    .into(),
                ));
            }
            if buffers.len() != 1 {
                return Err(lance_core::Error::invalid_input_source(
                    format!(
                        "ByteStreamSplit decompression expects 1 buffer, but got {}",
                        buffers.len()
                    )
                    .into(),
                ));
            }
            let num_values_usize = usize::try_from(num_values).map_err(|_| {
                lance_core::Error::invalid_input_source(
                    format!("ByteStreamSplit value count {num_values} overflows usize").into(),
                )
            })?;
            let total_bytes = num_values_usize
                .checked_mul(bytes_per_value)
                .ok_or_else(|| {
                    lance_core::Error::invalid_input_source(
                        format!(
                            "ByteStreamSplit byte length overflows usize for {num_values} values"
                        )
                        .into(),
                    )
                })?;
            let src = buffers[0];
            if src.len() != total_bytes {
                return Err(lance_core::Error::invalid_input_source(
                    format!(
                        "Expected {} bytes for decompression, but got {}",
                        total_bytes,
                        src.len()
                    )
                    .into(),
                ));
            }
            let row = row_idx as usize;
            for (j, byte) in out.iter_mut().enumerate() {
                *byte = src[j * num_values_usize + row];
            }
            Ok(())
        })())
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        num_values.checked_mul(self.bytes_per_value() as u64)
    }
}

/// Splits `num_values` elements of `bytes_per_value` (`2`, `4`, or `8`) bytes from `src`
/// into `bytes_per_value` contiguous byte streams in `dst`.
///
/// # Safety
///
/// `src` must be valid for reads of `num_values * bytes_per_value` bytes, `dst` must be
/// valid for non-overlapping writes of `num_values * bytes_per_value` bytes, and
/// `bytes_per_value` must be `2`, `4`, or `8`.
#[inline]
unsafe fn split_streams(src: *const u8, dst: *mut u8, num_values: usize, bytes_per_value: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if CpuFeatures::host().contains(CpuFeatures::AVX2) {
            match bytes_per_value {
                2 => return x86_64_avx2::split_w2(src, dst, num_values),
                4 => return x86_64_avx2::split_w4(src, dst, num_values),
                8 => return x86_64_avx2::split_w8(src, dst, num_values),
                _ => unreachable!("ByteStreamSplit only supports 2, 4, or 8 byte values"),
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        match bytes_per_value {
            2 => aarch64_neon::split_w2(src, dst, num_values),
            4 => aarch64_neon::split_w4(src, dst, num_values),
            8 => aarch64_neon::split_w8(src, dst, num_values),
            _ => unreachable!("ByteStreamSplit only supports 2, 4, or 8 byte values"),
        }
    }
    // NEON is mandatory on little-endian aarch64 and covers every supported
    // width, so the scalar fallback is unreachable there and must not be
    // compiled.
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    match bytes_per_value {
        2 => split_scalar_range::<2>(src, dst, num_values, 0),
        4 => split_scalar_range::<4>(src, dst, num_values, 0),
        8 => split_scalar_range::<8>(src, dst, num_values, 0),
        _ => unreachable!("ByteStreamSplit only supports 2, 4, or 8 byte values"),
    }
}

/// Reassembles `count` elements of `bytes_per_value` (`2`, `4`, or `8`) bytes into
/// `dst` from `bytes_per_value` strided byte streams starting at `src` (separated by
/// `stream_stride` bytes).
///
/// # Safety
///
/// `count > 0`, `count <= stream_stride`, `src.add(j * stream_stride)` must be valid for
/// reads of `count` bytes for each `j in 0..bytes_per_value`, `dst` must be valid for
/// non-overlapping writes of `count * bytes_per_value` bytes, and `bytes_per_value` must
/// be `2`, `4`, or `8`.
#[inline]
unsafe fn unsplit_streams_range(
    src: *const u8,
    dst: *mut u8,
    count: usize,
    stream_stride: usize,
    bytes_per_value: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if CpuFeatures::host().contains(CpuFeatures::AVX2) {
            match bytes_per_value {
                2 => return x86_64_avx2::unsplit_w2(src, dst, count, stream_stride),
                4 => return x86_64_avx2::unsplit_w4(src, dst, count, stream_stride),
                8 => return x86_64_avx2::unsplit_w8(src, dst, count, stream_stride),
                _ => unreachable!("ByteStreamSplit only supports 2, 4, or 8 byte values"),
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        match bytes_per_value {
            2 => aarch64_neon::unsplit_w2(src, dst, count, stream_stride),
            4 => aarch64_neon::unsplit_w4(src, dst, count, stream_stride),
            8 => aarch64_neon::unsplit_w8(src, dst, count, stream_stride),
            _ => unreachable!("ByteStreamSplit only supports 2, 4, or 8 byte values"),
        }
    }
    // NEON is mandatory on little-endian aarch64 and covers every supported
    // width, so the scalar fallback is unreachable there and must not be
    // compiled.
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    match bytes_per_value {
        2 => unsplit_scalar_range::<2>(src, dst, count, stream_stride, 0),
        4 => unsplit_scalar_range::<4>(src, dst, count, stream_stride, 0),
        8 => unsplit_scalar_range::<8>(src, dst, count, stream_stride, 0),
        _ => unreachable!("ByteStreamSplit only supports 2, 4, or 8 byte values"),
    }
}

#[inline]
unsafe fn split_scalar_range<const WIDTH: usize>(
    src: *const u8,
    dst: *mut u8,
    num_values: usize,
    start: usize,
) {
    for i in start..num_values {
        let src_val = src.add(i * WIDTH);
        for j in 0..WIDTH {
            *dst.add(j * num_values + i) = *src_val.add(j);
        }
    }
}

#[inline]
unsafe fn unsplit_scalar_range<const WIDTH: usize>(
    src: *const u8,
    dst: *mut u8,
    count: usize,
    stream_stride: usize,
    start: usize,
) {
    for i in start..count {
        let dst_val = dst.add(i * WIDTH);
        for j in 0..WIDTH {
            *dst_val.add(j) = *src.add(j * stream_stride + i);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_64_avx2 {
    use std::arch::x86_64::*;

    use super::{split_scalar_range, unsplit_scalar_range};

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn split_w2(src: *const u8, dst: *mut u8, num_values: usize) {
        // Within each 128-bit lane, gather the eight low bytes, then the eight high bytes.
        let shuf = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3,
            5, 7, 9, 11, 13, 15,
        );
        let dst0 = dst;
        let dst1 = dst.add(num_values);

        let mut i = 0usize;
        while i + 32 <= num_values {
            let base = src.add(i * 2);
            let v0 = _mm256_loadu_si256(base.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(base.add(32).cast::<__m256i>());

            // Reorder the 64-bit groups to `[low 0..8, low 8..16, high 0..8, high 8..16]`.
            let p0 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_shuffle_epi8(v0, shuf));
            let p1 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_shuffle_epi8(v1, shuf));

            _mm256_storeu_si256(
                dst0.add(i).cast::<__m256i>(),
                _mm256_permute2x128_si256(p0, p1, 0x20),
            );
            _mm256_storeu_si256(
                dst1.add(i).cast::<__m256i>(),
                _mm256_permute2x128_si256(p0, p1, 0x31),
            );

            i += 32;
        }

        split_scalar_range::<2>(src, dst, num_values, i);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn unsplit_w2(
        src: *const u8,
        dst: *mut u8,
        count: usize,
        stream_stride: usize,
    ) {
        let src0 = src;
        let src1 = src.add(stream_stride);

        let mut i = 0usize;
        while i + 32 <= count {
            let s0 = _mm256_loadu_si256(src0.add(i).cast::<__m256i>());
            let s1 = _mm256_loadu_si256(src1.add(i).cast::<__m256i>());

            // Values 0..8 and 16..24, then values 8..16 and 24..32.
            let lo = _mm256_unpacklo_epi8(s0, s1);
            let hi = _mm256_unpackhi_epi8(s0, s1);

            let out_base = dst.add(i * 2);
            _mm256_storeu_si256(
                out_base.cast::<__m256i>(),
                _mm256_permute2x128_si256(lo, hi, 0x20),
            );
            _mm256_storeu_si256(
                out_base.add(32).cast::<__m256i>(),
                _mm256_permute2x128_si256(lo, hi, 0x31),
            );

            i += 32;
        }

        unsplit_scalar_range::<2>(src, dst, count, stream_stride, i);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn split_w4(src: *const u8, dst: *mut u8, num_values: usize) {
        let shuf = _mm256_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6,
            10, 14, 3, 7, 11, 15,
        );
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

        let dst0 = dst;
        let dst1 = dst.add(num_values);
        let dst2 = dst.add(num_values * 2);
        let dst3 = dst.add(num_values * 3);

        let mut i = 0usize;
        while i + 32 <= num_values {
            let base = src.add(i * 4);
            let v0 = _mm256_loadu_si256(base.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(base.add(32).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(base.add(64).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(base.add(96).cast::<__m256i>());

            // Group 4 bytes per stream inside each 128-bit lane, then pack low/high lanes
            // into four 64-bit chunks `[s0(8B), s1(8B), s2(8B), s3(8B)]`.
            let p0 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v0, shuf), perm);
            let p1 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v1, shuf), perm);
            let p2 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v2, shuf), perm);
            let p3 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v3, shuf), perm);

            let u01_lo = _mm256_unpacklo_epi64(p0, p1);
            let u01_hi = _mm256_unpackhi_epi64(p0, p1);
            let u23_lo = _mm256_unpacklo_epi64(p2, p3);
            let u23_hi = _mm256_unpackhi_epi64(p2, p3);

            let s0 = _mm256_permute2x128_si256(u01_lo, u23_lo, 0x20);
            let s1 = _mm256_permute2x128_si256(u01_hi, u23_hi, 0x20);
            let s2 = _mm256_permute2x128_si256(u01_lo, u23_lo, 0x31);
            let s3 = _mm256_permute2x128_si256(u01_hi, u23_hi, 0x31);

            _mm256_storeu_si256(dst0.add(i).cast::<__m256i>(), s0);
            _mm256_storeu_si256(dst1.add(i).cast::<__m256i>(), s1);
            _mm256_storeu_si256(dst2.add(i).cast::<__m256i>(), s2);
            _mm256_storeu_si256(dst3.add(i).cast::<__m256i>(), s3);

            i += 32;
        }

        split_scalar_range::<4>(src, dst, num_values, i);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn unsplit_w4(
        src: *const u8,
        dst: *mut u8,
        count: usize,
        stream_stride: usize,
    ) {
        let src0 = src;
        let src1 = src.add(stream_stride);
        let src2 = src.add(stream_stride * 2);
        let src3 = src.add(stream_stride * 3);

        let mut i = 0usize;
        while i + 32 <= count {
            let s0 = _mm256_loadu_si256(src0.add(i).cast::<__m256i>());
            let s1 = _mm256_loadu_si256(src1.add(i).cast::<__m256i>());
            let s2 = _mm256_loadu_si256(src2.add(i).cast::<__m256i>());
            let s3 = _mm256_loadu_si256(src3.add(i).cast::<__m256i>());

            let lo_01 = _mm256_unpacklo_epi8(s0, s1);
            let hi_01 = _mm256_unpackhi_epi8(s0, s1);
            let lo_23 = _mm256_unpacklo_epi8(s2, s3);
            let hi_23 = _mm256_unpackhi_epi8(s2, s3);

            let v_0_16 = _mm256_unpacklo_epi16(lo_01, lo_23);
            let v_4_20 = _mm256_unpackhi_epi16(lo_01, lo_23);
            let v_8_24 = _mm256_unpacklo_epi16(hi_01, hi_23);
            let v_12_28 = _mm256_unpackhi_epi16(hi_01, hi_23);

            let out_base = dst.add(i * 4);
            _mm256_storeu_si256(
                out_base.cast::<__m256i>(),
                _mm256_permute2x128_si256(v_0_16, v_4_20, 0x20),
            );
            _mm256_storeu_si256(
                out_base.add(32).cast::<__m256i>(),
                _mm256_permute2x128_si256(v_8_24, v_12_28, 0x20),
            );
            _mm256_storeu_si256(
                out_base.add(64).cast::<__m256i>(),
                _mm256_permute2x128_si256(v_0_16, v_4_20, 0x31),
            );
            _mm256_storeu_si256(
                out_base.add(96).cast::<__m256i>(),
                _mm256_permute2x128_si256(v_8_24, v_12_28, 0x31),
            );

            i += 32;
        }

        unsplit_scalar_range::<4>(src, dst, count, stream_stride, i);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn split_w8(src: *const u8, dst: *mut u8, num_values: usize) {
        let shuf8 = _mm256_setr_epi8(
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12,
            5, 13, 6, 14, 7, 15,
        );
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

        let mut i = 0usize;
        while i + 16 <= num_values {
            let base = src.add(i * 8);
            let v0 = _mm256_loadu_si256(base.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(base.add(32).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(base.add(64).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(base.add(96).cast::<__m256i>());

            let t0 = _mm256_shuffle_epi8(v0, shuf8);
            let t1 = _mm256_shuffle_epi8(v1, shuf8);
            let t2 = _mm256_shuffle_epi8(v2, shuf8);
            let t3 = _mm256_shuffle_epi8(v3, shuf8);

            let a0 = _mm256_permute2x128_si256(t0, t1, 0x20);
            let a1 = _mm256_permute2x128_si256(t0, t1, 0x31);
            let b_lo = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi16(a0, a1), perm);
            let b_hi = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi16(a0, a1), perm);

            let c0 = _mm256_permute2x128_si256(t2, t3, 0x20);
            let c1 = _mm256_permute2x128_si256(t2, t3, 0x31);
            let d_lo = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi16(c0, c1), perm);
            let d_hi = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi16(c0, c1), perm);

            let s02 = _mm256_unpacklo_epi64(b_lo, d_lo);
            let s13 = _mm256_unpackhi_epi64(b_lo, d_lo);
            let s46 = _mm256_unpacklo_epi64(b_hi, d_hi);
            let s57 = _mm256_unpackhi_epi64(b_hi, d_hi);

            _mm_storeu_si128(dst.add(i).cast::<__m128i>(), _mm256_castsi256_si128(s02));
            _mm_storeu_si128(
                dst.add(num_values + i).cast::<__m128i>(),
                _mm256_castsi256_si128(s13),
            );
            _mm_storeu_si128(
                dst.add(num_values * 2 + i).cast::<__m128i>(),
                _mm256_extracti128_si256::<1>(s02),
            );
            _mm_storeu_si128(
                dst.add(num_values * 3 + i).cast::<__m128i>(),
                _mm256_extracti128_si256::<1>(s13),
            );
            _mm_storeu_si128(
                dst.add(num_values * 4 + i).cast::<__m128i>(),
                _mm256_castsi256_si128(s46),
            );
            _mm_storeu_si128(
                dst.add(num_values * 5 + i).cast::<__m128i>(),
                _mm256_castsi256_si128(s57),
            );
            _mm_storeu_si128(
                dst.add(num_values * 6 + i).cast::<__m128i>(),
                _mm256_extracti128_si256::<1>(s46),
            );
            _mm_storeu_si128(
                dst.add(num_values * 7 + i).cast::<__m128i>(),
                _mm256_extracti128_si256::<1>(s57),
            );

            i += 16;
        }

        split_scalar_range::<8>(src, dst, num_values, i);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_interleaved_w8_group(
        a01: __m256i,
        a23: __m256i,
        a45: __m256i,
        a67: __m256i,
        out_base: *mut u8,
    ) {
        let q03_lo = _mm256_unpacklo_epi16(a01, a23);
        let q03_hi = _mm256_unpackhi_epi16(a01, a23);
        let q47_lo = _mm256_unpacklo_epi16(a45, a67);
        let q47_hi = _mm256_unpackhi_epi16(a45, a67);

        let r0 = _mm256_unpacklo_epi32(q03_lo, q47_lo);
        let r1 = _mm256_unpackhi_epi32(q03_lo, q47_lo);
        let r2 = _mm256_unpacklo_epi32(q03_hi, q47_hi);
        let r3 = _mm256_unpackhi_epi32(q03_hi, q47_hi);

        _mm256_storeu_si256(
            out_base.cast::<__m256i>(),
            _mm256_permute2x128_si256(r0, r1, 0x20),
        );
        _mm256_storeu_si256(
            out_base.add(32).cast::<__m256i>(),
            _mm256_permute2x128_si256(r2, r3, 0x20),
        );
        _mm256_storeu_si256(
            out_base.add(128).cast::<__m256i>(),
            _mm256_permute2x128_si256(r0, r1, 0x31),
        );
        _mm256_storeu_si256(
            out_base.add(160).cast::<__m256i>(),
            _mm256_permute2x128_si256(r2, r3, 0x31),
        );
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn unsplit_w8(
        src: *const u8,
        dst: *mut u8,
        count: usize,
        stream_stride: usize,
    ) {
        let mut i = 0usize;
        while i + 32 <= count {
            let s0 = _mm256_loadu_si256(src.add(i).cast::<__m256i>());
            let s1 = _mm256_loadu_si256(src.add(stream_stride + i).cast::<__m256i>());
            let s2 = _mm256_loadu_si256(src.add(stream_stride * 2 + i).cast::<__m256i>());
            let s3 = _mm256_loadu_si256(src.add(stream_stride * 3 + i).cast::<__m256i>());
            let s4 = _mm256_loadu_si256(src.add(stream_stride * 4 + i).cast::<__m256i>());
            let s5 = _mm256_loadu_si256(src.add(stream_stride * 5 + i).cast::<__m256i>());
            let s6 = _mm256_loadu_si256(src.add(stream_stride * 6 + i).cast::<__m256i>());
            let s7 = _mm256_loadu_si256(src.add(stream_stride * 7 + i).cast::<__m256i>());

            let p01_lo = _mm256_unpacklo_epi8(s0, s1);
            let p01_hi = _mm256_unpackhi_epi8(s0, s1);
            let p23_lo = _mm256_unpacklo_epi8(s2, s3);
            let p23_hi = _mm256_unpackhi_epi8(s2, s3);
            let p45_lo = _mm256_unpacklo_epi8(s4, s5);
            let p45_hi = _mm256_unpackhi_epi8(s4, s5);
            let p67_lo = _mm256_unpacklo_epi8(s6, s7);
            let p67_hi = _mm256_unpackhi_epi8(s6, s7);

            let out_base = dst.add(i * 8);
            store_interleaved_w8_group(p01_lo, p23_lo, p45_lo, p67_lo, out_base);
            store_interleaved_w8_group(p01_hi, p23_hi, p45_hi, p67_hi, out_base.add(64));

            i += 32;
        }

        unsplit_scalar_range::<8>(src, dst, count, stream_stride, i);
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod aarch64_neon {
    use std::arch::aarch64::*;

    use super::{split_scalar_range, unsplit_scalar_range};

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn split_w2(src: *const u8, dst: *mut u8, num_values: usize) {
        let mut i = 0usize;
        while i + 16 <= num_values {
            let streams = vld2q_u8(src.add(i * 2));
            vst1q_u8(dst.add(i), streams.0);
            vst1q_u8(dst.add(num_values + i), streams.1);
            i += 16;
        }
        split_scalar_range::<2>(src, dst, num_values, i);
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn unsplit_w2(
        src: *const u8,
        dst: *mut u8,
        count: usize,
        stream_stride: usize,
    ) {
        let mut i = 0usize;
        while i + 16 <= count {
            let streams = uint8x16x2_t(vld1q_u8(src.add(i)), vld1q_u8(src.add(stream_stride + i)));
            vst2q_u8(dst.add(i * 2), streams);
            i += 16;
        }
        unsplit_scalar_range::<2>(src, dst, count, stream_stride, i);
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn split_w4(src: *const u8, dst: *mut u8, num_values: usize) {
        let mut i = 0usize;
        while i + 16 <= num_values {
            let streams = vld4q_u8(src.add(i * 4));
            vst1q_u8(dst.add(i), streams.0);
            vst1q_u8(dst.add(num_values + i), streams.1);
            vst1q_u8(dst.add(num_values * 2 + i), streams.2);
            vst1q_u8(dst.add(num_values * 3 + i), streams.3);
            i += 16;
        }
        split_scalar_range::<4>(src, dst, num_values, i);
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn unsplit_w4(
        src: *const u8,
        dst: *mut u8,
        count: usize,
        stream_stride: usize,
    ) {
        let mut i = 0usize;
        while i + 16 <= count {
            let streams = uint8x16x4_t(
                vld1q_u8(src.add(i)),
                vld1q_u8(src.add(stream_stride + i)),
                vld1q_u8(src.add(stream_stride * 2 + i)),
                vld1q_u8(src.add(stream_stride * 3 + i)),
            );
            vst4q_u8(dst.add(i * 4), streams);
            i += 16;
        }
        unsplit_scalar_range::<4>(src, dst, count, stream_stride, i);
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn split_w8(src: *const u8, dst: *mut u8, num_values: usize) {
        let mut i = 0usize;
        while i + 16 <= num_values {
            let lo = vld4q_u8(src.add(i * 8));
            let hi = vld4q_u8(src.add(i * 8 + 64));

            vst1q_u8(dst.add(i), vuzp1q_u8(lo.0, hi.0));
            vst1q_u8(dst.add(num_values + i), vuzp1q_u8(lo.1, hi.1));
            vst1q_u8(dst.add(num_values * 2 + i), vuzp1q_u8(lo.2, hi.2));
            vst1q_u8(dst.add(num_values * 3 + i), vuzp1q_u8(lo.3, hi.3));
            vst1q_u8(dst.add(num_values * 4 + i), vuzp2q_u8(lo.0, hi.0));
            vst1q_u8(dst.add(num_values * 5 + i), vuzp2q_u8(lo.1, hi.1));
            vst1q_u8(dst.add(num_values * 6 + i), vuzp2q_u8(lo.2, hi.2));
            vst1q_u8(dst.add(num_values * 7 + i), vuzp2q_u8(lo.3, hi.3));
            i += 16;
        }
        split_scalar_range::<8>(src, dst, num_values, i);
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn unsplit_w8(
        src: *const u8,
        dst: *mut u8,
        count: usize,
        stream_stride: usize,
    ) {
        let mut i = 0usize;
        while i + 16 <= count {
            let s0 = vld1q_u8(src.add(i));
            let s1 = vld1q_u8(src.add(stream_stride + i));
            let s2 = vld1q_u8(src.add(stream_stride * 2 + i));
            let s3 = vld1q_u8(src.add(stream_stride * 3 + i));
            let s4 = vld1q_u8(src.add(stream_stride * 4 + i));
            let s5 = vld1q_u8(src.add(stream_stride * 5 + i));
            let s6 = vld1q_u8(src.add(stream_stride * 6 + i));
            let s7 = vld1q_u8(src.add(stream_stride * 7 + i));

            let lo = uint8x16x4_t(
                vzip1q_u8(s0, s4),
                vzip1q_u8(s1, s5),
                vzip1q_u8(s2, s6),
                vzip1q_u8(s3, s7),
            );
            let hi = uint8x16x4_t(
                vzip2q_u8(s0, s4),
                vzip2q_u8(s1, s5),
                vzip2q_u8(s2, s6),
                vzip2q_u8(s3, s7),
            );

            vst4q_u8(dst.add(i * 8), lo);
            vst4q_u8(dst.add(i * 8 + 64), hi);
            i += 16;
        }
        unsplit_scalar_range::<8>(src, dst, count, stream_stride, i);
    }
}

/// Whether `mode` lets BSS consider values of `data_type`.
///
/// Automatic selection only considers floating-point values, whose sign and
/// exponent bytes cluster after the split. Integer and temporal values have
/// dedicated codecs (bitpacking, RLE, dictionary) that a split would otherwise
/// displace whenever general compression is requested. An explicit `on` still
/// applies to every supported width.
pub fn bss_mode_applies_to(mode: BssMode, data_type: &DataType) -> bool {
    mode != BssMode::Auto || matches!(data_type, DataType::Float32 | DataType::Float64)
}

/// Determine if BSS should be used based on mode and data characteristics
///
/// This applies to 32-bit and 64-bit values, the widths every file version
/// can read. Lance 2.3 writers use [`should_use_half_float_bss`] for 16-bit
/// floating-point values.
pub fn should_use_bss(data: &FixedWidthDataBlock, mode: BssMode) -> bool {
    // BSS is most effective for these common types (floats, timestamps, etc.)
    if data.bits_per_value != 32 && data.bits_per_value != 64 {
        return false;
    }
    should_split_streams(data, mode)
}

/// Determine if 16-bit BSS should be used for half-precision floats.
///
/// 16-bit byte stream split is only part of the Lance 2.3 grammar. The caller
/// must check that the values are `Float16` or `lance.bfloat16`: those keep
/// their sign and exponent in the high byte, which BSS groups into one stream.
/// Other 16-bit values, such as plain `FixedSizeBinary(2)`, are not split.
pub fn should_use_half_float_bss(data: &FixedWidthDataBlock, mode: BssMode) -> bool {
    data.bits_per_value == 16 && should_split_streams(data, mode)
}

fn should_split_streams(data: &FixedWidthDataBlock, mode: BssMode) -> bool {
    let sensitivity = mode.to_sensitivity();

    // Fast paths
    if sensitivity <= 0.0 {
        return false;
    }
    if sensitivity >= 1.0 {
        return true;
    }

    // Auto mode: check byte position entropy
    evaluate_entropy_for_bss(data, sensitivity)
}

/// Evaluate if BSS should be used based on byte position entropy
fn evaluate_entropy_for_bss(data: &FixedWidthDataBlock, sensitivity: f32) -> bool {
    // Get the precomputed entropy statistics
    let Some(entropy_stat) = data.get_stat(Stat::BytePositionEntropy) else {
        return false; // No entropy data available
    };

    let entropies = entropy_stat.as_primitive::<UInt64Type>();
    if entropies.is_empty() {
        return false;
    }

    // Calculate average entropy across all byte positions
    let sum: u64 = entropies.values().iter().sum();
    let avg_entropy = sum as f64 / entropies.len() as f64 / 1000.0; // Scale back from integer

    // Entropy threshold based on sensitivity
    // sensitivity = 0.5 (default auto) -> threshold = 4.0 bits
    // sensitivity = 0.0 (off) -> threshold = 0.0 (never use)
    // sensitivity = 1.0 (on) -> threshold = 8.0 (always use)
    let entropy_threshold = sensitivity as f64 * 8.0;

    // Use BSS if average entropy is below threshold
    // Lower entropy means more repetitive byte patterns
    avg_entropy < entropy_threshold
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encodings::physical::block::{CompressionScheme, PARALLEL_MIN_BYTES};
    use crate::encodings::physical::general::GeneralMiniBlockDecompressor;
    use crate::encodings::physical::value::ValueDecompressor;
    use crate::format::metadata::Flat;
    use rstest::rstest;

    #[test]
    fn test_round_trip_f32() {
        let encoder = ByteStreamSplitEncoder::new(32);
        let decompressor = ByteStreamSplitDecompressor::new(32);

        let values: Vec<f32> = vec![
            1.0,
            2.5,
            -3.7,
            4.2,
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let data_block = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::from(bytes),
            bits_per_value: 32,
            num_values: values.len() as u64,
            block_info: BlockInfo::new(),
        });

        let (compressed, _encoding) = encoder
            .compress(MiniBlockCompressionContext::new(0, true, true), data_block)
            .unwrap();

        let decompressed = decompressor
            .decompress(compressed.data, values.len() as u64)
            .unwrap();
        let DataBlock::FixedWidth(decompressed_fixed) = &decompressed else {
            panic!("Expected FixedWidth DataBlock")
        };

        let result_bytes = decompressed_fixed.data.as_ref();
        let result_values: Vec<f32> = result_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();

        assert_eq!(values, result_values);
    }

    #[test]
    fn test_round_trip_f64() {
        let encoder = ByteStreamSplitEncoder::new(64);
        let decompressor = ByteStreamSplitDecompressor::new(64);

        let values: Vec<f64> = vec![
            1.0,
            2.5,
            -3.7,
            4.2,
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let data_block = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::from(bytes),
            bits_per_value: 64,
            num_values: values.len() as u64,
            block_info: BlockInfo::new(),
        });

        let (compressed, _encoding) = encoder
            .compress(MiniBlockCompressionContext::new(0, true, true), data_block)
            .unwrap();

        let decompressed = decompressor
            .decompress(compressed.data, values.len() as u64)
            .unwrap();
        let DataBlock::FixedWidth(decompressed_fixed) = &decompressed else {
            panic!("Expected FixedWidth DataBlock")
        };

        let result_bytes = decompressed_fixed.data.as_ref();
        let result_values: Vec<f64> = result_bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| f64::from_le_bytes(*chunk))
            .collect();

        assert_eq!(values, result_values);
    }

    #[test]
    fn test_empty_data() {
        let encoder = ByteStreamSplitEncoder::new(32);
        let decompressor = ByteStreamSplitDecompressor::new(32);

        let data_block = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::empty(),
            bits_per_value: 32,
            num_values: 0,
            block_info: BlockInfo::new(),
        });

        let (compressed, _encoding) = encoder
            .compress(MiniBlockCompressionContext::new(0, true, true), data_block)
            .unwrap();

        let decompressed = decompressor.decompress(compressed.data, 0).unwrap();
        let DataBlock::FixedWidth(decompressed_fixed) = &decompressed else {
            panic!("Expected FixedWidth DataBlock")
        };

        assert_eq!(decompressed_fixed.num_values, 0);
        assert!(decompressed_fixed.data.is_empty());
    }

    #[test]
    fn test_16_bit_byte_order() {
        let values = [0x1234_u16, 0xabcd];
        let (compressed, encoding) = ByteStreamSplitEncoder::new(16)
            .compress(
                MiniBlockCompressionContext::new(0, true, true),
                DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::reinterpret_vec(values.to_vec()),
                    bits_per_value: 16,
                    num_values: 2,
                    block_info: BlockInfo::new(),
                }),
            )
            .unwrap();
        assert_eq!(encoding, EncodingUtils::byte_stream_split(16));
        assert_eq!(compressed.data[0].as_ref(), [0x34, 0xcd, 0x12, 0xab]);
        let decoded = ByteStreamSplitDecompressor::new(16)
            .decompress(compressed.data, 2)
            .unwrap();
        assert_eq!(
            decoded.as_fixed_width_ref().unwrap().data.as_ref(),
            [0x34, 0x12, 0xcd, 0xab]
        );
    }

    #[test]
    fn test_16_bit_default_chunks_hold_4_kib() {
        let num_values = 5000_u64;
        let (compressed, _) = ByteStreamSplitEncoder::new(16)
            .compress(
                MiniBlockCompressionContext::new(0, true, true),
                DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::from(vec![7; num_values as usize * 2]),
                    bits_per_value: 16,
                    num_values,
                    block_info: BlockInfo::new(),
                }),
            )
            .unwrap();
        let sizes: Vec<_> = compressed
            .chunks
            .iter()
            .map(|chunk| (chunk.buffer_sizes[0], chunk.log_num_values))
            .collect();
        assert_eq!(sizes, [(4096, 11), (4096, 11), (1808, 0)]);
    }

    #[rstest]
    #[case::w2(2, 16)]
    #[case::w4(4, 32)]
    #[case::w8(8, 64)]
    fn test_simd_matches_reference_across_boundary_lengths(
        #[case] width: usize,
        #[case] bits_per_value: usize,
    ) {
        let encoder = ByteStreamSplitEncoder::new(bits_per_value);
        let decompressor = ByteStreamSplitDecompressor::new(bits_per_value);

        for num_values in (0..=70).chain([511, 512, 513, 1023, 1024, 1025, 2117]) {
            let total_bytes = num_values * width;
            let input: Vec<u8> = (0..total_bytes)
                .map(|idx| ((idx.wrapping_mul(131).wrapping_add(17)) ^ (idx >> 3)) as u8)
                .collect();

            // Verify single-chunk split & unsplit byte-for-byte against scalar reference
            if num_values > 0 && num_values <= encoder.max_chunk_size() {
                // The format defines `output[j * n + i]` as byte `j` of value `i`.
                let mut expected_split = vec![0u8; total_bytes];
                for (value, bytes) in input.chunks_exact(width).enumerate() {
                    for (byte_index, &byte) in bytes.iter().enumerate() {
                        expected_split[byte_index * num_values + value] = byte;
                    }
                }

                let (compressed, _) = encoder
                    .compress(
                        MiniBlockCompressionContext::new(0, true, true),
                        DataBlock::FixedWidth(FixedWidthDataBlock {
                            data: LanceBuffer::from(input.clone()),
                            bits_per_value: bits_per_value as u64,
                            num_values: num_values as u64,
                            block_info: BlockInfo::new(),
                        }),
                    )
                    .unwrap();
                assert_eq!(compressed.data[0].as_ref(), expected_split.as_slice());

                let decoded = decompressor
                    .decompress(compressed.data, num_values as u64)
                    .unwrap();
                assert_eq!(
                    decoded.as_fixed_width_ref().unwrap().data.as_ref(),
                    input.as_slice()
                );
            } else {
                // Multi-chunk encoder round-trip across chunks + unaligned tail
                let (compressed, _) = encoder
                    .compress(
                        MiniBlockCompressionContext::new(0, true, true),
                        DataBlock::FixedWidth(FixedWidthDataBlock {
                            data: LanceBuffer::from(input.clone()),
                            bits_per_value: bits_per_value as u64,
                            num_values: num_values as u64,
                            block_info: BlockInfo::new(),
                        }),
                    )
                    .unwrap();

                let mut rebuilt = Vec::with_capacity(total_bytes);
                let mut offset = 0usize;
                let mut remaining = num_values;
                for chunk in &compressed.chunks {
                    let chunk_bytes = chunk.buffer_sizes[0] as usize;
                    let chunk_vals = if chunk.log_num_values == 0 {
                        remaining
                    } else {
                        1usize << chunk.log_num_values
                    };
                    let slice = compressed.data[0].slice_with_length(offset, chunk_bytes);
                    let decoded = decompressor
                        .decompress(vec![slice], chunk_vals as u64)
                        .unwrap();
                    rebuilt.extend_from_slice(decoded.as_fixed_width_ref().unwrap().data.as_ref());
                    offset += chunk_bytes;
                    remaining -= chunk_vals;
                }
                assert_eq!(rebuilt, input);
            }
        }
    }

    /// The probe compresses one bounded window from each of four chunks spread
    /// across the page, so a compressible prefix cannot decide for the page.
    #[test]
    #[cfg(feature = "lz4")]
    fn test_probe_rows_samples_spread_windows() {
        let rows_per_chunk = 2;
        let dimension = 2048;
        let num_chunks = 16;
        let chunk_values = rows_per_chunk * dimension;
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let values: Vec<u32> = (0..num_chunks * chunk_values)
            .map(|index| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // Only the first chunk is constant.
                if index < chunk_values {
                    0
                } else {
                    state as u32
                }
            })
            .collect();
        let data = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(values),
            bits_per_value: 32,
            num_values: (num_chunks * chunk_values) as u64,
            block_info: BlockInfo::new(),
        };
        let compressor = GeneralBufferCompressor::get_compressor(CompressionConfig::new(
            CompressionScheme::Lz4,
            None,
        ))
        .unwrap();
        let (raw, compressed) = ByteStreamSplitEncoder::new(32)
            .probe_rows_with_general(&data, rows_per_chunk, dimension, compressor.as_ref())
            .unwrap();
        assert_eq!(raw, PROBE_WINDOWS * PROBE_WINDOW_BYTES);
        // Three of four windows are noise, so the probe sees little savings.
        assert!(compressed * 100 > raw * 70, "{compressed} of {raw}");
    }

    /// The SIMD kernels run on hosts that have them, so also pin the scalar
    /// kernels to the byte order the format defines.
    #[rstest]
    #[case::w2(2)]
    #[case::w4(4)]
    #[case::w8(8)]
    fn test_scalar_kernels_match_format(#[case] width: usize) {
        for num_values in (0..=65).chain([1023, 1025]) {
            let input: Vec<u8> = (0..num_values * width)
                .map(|idx| (idx.wrapping_mul(97) ^ (idx >> 2)) as u8)
                .collect();
            let mut expected = vec![0u8; input.len()];
            for (value, bytes) in input.chunks_exact(width).enumerate() {
                for (byte_index, &byte) in bytes.iter().enumerate() {
                    expected[byte_index * num_values + value] = byte;
                }
            }
            let mut split = vec![0u8; input.len()];
            let mut unsplit = vec![0u8; input.len()];
            // SAFETY: all three buffers hold `num_values * WIDTH` bytes.
            unsafe {
                match width {
                    2 => {
                        split_scalar_range::<2>(input.as_ptr(), split.as_mut_ptr(), num_values, 0);
                        unsplit_scalar_range::<2>(
                            split.as_ptr(),
                            unsplit.as_mut_ptr(),
                            num_values,
                            num_values,
                            0,
                        );
                    }
                    4 => {
                        split_scalar_range::<4>(input.as_ptr(), split.as_mut_ptr(), num_values, 0);
                        unsplit_scalar_range::<4>(
                            split.as_ptr(),
                            unsplit.as_mut_ptr(),
                            num_values,
                            num_values,
                            0,
                        );
                    }
                    _ => {
                        split_scalar_range::<8>(input.as_ptr(), split.as_mut_ptr(), num_values, 0);
                        unsplit_scalar_range::<8>(
                            split.as_ptr(),
                            unsplit.as_mut_ptr(),
                            num_values,
                            num_values,
                            0,
                        );
                    }
                }
            }
            assert_eq!(split, expected, "{num_values} values of {width} bytes");
            assert_eq!(unsplit, input, "{num_values} values of {width} bytes");
        }
    }

    /// Stable selection keeps 32- and 64-bit values; only the half-float
    /// selector splits 16-bit values.
    #[rstest]
    #[case::half_float_on(16, BssMode::On, false, true)]
    #[case::half_float_off(16, BssMode::Off, false, false)]
    #[case::half_float_auto_low_entropy(16, BssMode::Auto, false, true)]
    #[case::float32_on(32, BssMode::On, true, false)]
    fn test_half_float_bss_selection(
        #[case] bits_per_value: u64,
        #[case] mode: BssMode,
        #[case] expected_bss: bool,
        #[case] expected_half_float_bss: bool,
    ) {
        use crate::statistics::ComputeStat;

        // f16 values in [1, 2): the sign and exponent byte is constant.
        let num_values = 256;
        let data: Vec<u8> = (0..num_values)
            .flat_map(|value| {
                let bytes = (0x3c00_u16 | value as u16).to_le_bytes();
                if bits_per_value == 16 {
                    bytes.to_vec()
                } else {
                    [bytes, [0, 0]].concat()
                }
            })
            .collect();
        let mut block = FixedWidthDataBlock {
            data: LanceBuffer::from(data),
            bits_per_value,
            num_values: num_values as u64,
            block_info: BlockInfo::new(),
        };
        block.compute_stat();
        assert_eq!(should_use_bss(&block, mode), expected_bss);
        assert_eq!(
            should_use_half_float_bss(&block, mode),
            expected_half_float_bss
        );
    }

    #[test]
    fn test_half_float_bss_auto_rejects_high_entropy() {
        use crate::statistics::ComputeStat;

        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let data: Vec<u8> = (0..512)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            })
            .collect();
        let mut block = FixedWidthDataBlock {
            data: LanceBuffer::from(data),
            bits_per_value: 16,
            num_values: 256,
            block_info: BlockInfo::new(),
        };
        block.compute_stat();
        let entropy = block.get_stat(Stat::BytePositionEntropy).unwrap();
        assert_eq!(entropy.len(), 2);
        assert!(!should_use_half_float_bss(&block, BssMode::Auto));
    }

    #[test]
    fn test_invalid_buffer_size_rejected() {
        let encoder = ByteStreamSplitEncoder::new(32);
        let decompressor = ByteStreamSplitDecompressor::new(32);

        let encode_err = encoder
            .compress(
                MiniBlockCompressionContext::new(0, true, true),
                DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::from(vec![0u8; 10]),
                    bits_per_value: 32,
                    num_values: 4,
                    block_info: BlockInfo::new(),
                }),
            )
            .unwrap_err();
        assert!(matches!(encode_err, lance_core::Error::InvalidInput { .. }));
        assert!(encode_err.to_string().contains("Expected 16 bytes"));

        let decode_err = decompressor
            .decompress(vec![LanceBuffer::from(vec![0u8; 10])], 4)
            .unwrap_err();
        assert!(matches!(decode_err, lance_core::Error::InvalidInput { .. }));
        assert!(decode_err.to_string().contains("Expected 16 bytes"));
    }

    #[rstest::rstest]
    #[case::zstd_compressible(CompressionScheme::Zstd, true, 32)]
    #[case::lz4_compressible(CompressionScheme::Lz4, true, 32)]
    #[case::lz4_incompressible(CompressionScheme::Lz4, false, 32)]
    #[case::lz4_flat8(CompressionScheme::Lz4, true, 8)]
    #[test_log::test(tokio::test)]
    async fn test_bss_fsl_general_parallel_matches_sequential(
        #[case] scheme: CompressionScheme,
        #[case] compressible: bool,
        #[case] bits_per_value: usize,
    ) {
        // Reuse the same 9 MiB of input for BSS and Flat8, with 1152 independent 8 KiB chunks.
        let rows = 2304usize;
        let bytes_per_row = 4096usize;
        let items_per_row = bytes_per_row / (bits_per_value / 8);
        let rows_per_chunk = 2usize;
        let num_floats = rows * bytes_per_row / size_of::<f32>();
        let floats: Vec<f32> = if compressible {
            (0..num_floats)
                .map(|i| 0.5 + ((i % 32) as f32) * 0.0005)
                .collect()
        } else {
            let mut state = 0xfeed_face_cafe_beef_u64;
            (0..num_floats)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    f32::from_bits(state as u32)
                })
                .collect()
        };
        let raw_bytes: Vec<u8> = bytemuck::cast_slice(&floats).to_vec();
        let block = FixedWidthDataBlock {
            data: LanceBuffer::from(raw_bytes.clone()),
            bits_per_value: bits_per_value as u64,
            num_values: (rows * items_per_row) as u64,
            block_info: BlockInfo::new(),
        };
        let encoder = ListGeneralEncoder::new(bits_per_value);
        let config = CompressionConfig::new(scheme, None);

        let seq = encoder
            .compress_rows_with_general(&block, rows_per_chunk, items_per_row, config)
            .unwrap();
        let par = encoder
            .compress_rows_with_general_async(block, rows_per_chunk, items_per_row, config)
            .await
            .unwrap();

        if !compressible {
            assert!(seq.is_none());
            assert!(par.is_none());
            return;
        }
        let (seq_compressed, seq_encoding) = seq.expect("sequential encoding should compress");
        let (par_compressed, par_encoding) = par.expect("async encoding should compress");
        assert_eq!(seq_encoding, par_encoding);
        assert_eq!(seq_compressed.num_values, par_compressed.num_values);
        assert_eq!(seq_compressed.data.len(), 1);
        assert_eq!(par_compressed.data.len(), 1);
        assert_eq!(
            seq_compressed.data[0].as_ref(),
            par_compressed.data[0].as_ref()
        );
        assert_eq!(seq_compressed.chunks.len(), par_compressed.chunks.len());
        for (a, b) in seq_compressed.chunks.iter().zip(&par_compressed.chunks) {
            assert_eq!(a.buffer_sizes, b.buffer_sizes);
            assert_eq!(a.log_num_values, b.log_num_values);
        }

        let inner: Box<dyn MiniBlockDecompressor> = if bits_per_value == 8 {
            Box::new(ValueDecompressor::from_flat(&Flat { bits_per_value: 8 }))
        } else {
            Box::new(ByteStreamSplitDecompressor::new(bits_per_value))
        };
        let decompressor = GeneralMiniBlockDecompressor::new(inner, config);
        let mut rebuilt = Vec::with_capacity(raw_bytes.len());
        let mut byte_offset = 0usize;
        let mut row_offset = 0u64;
        for chunk in &par_compressed.chunks {
            let chunk_rows = chunk.num_values(row_offset, par_compressed.num_values);
            let size = chunk.buffer_sizes[0] as usize;
            let slice = par_compressed.data[0].slice_with_length(byte_offset, size);
            let decoded = decompressor
                .decompress(vec![slice], chunk_rows * items_per_row as u64)
                .unwrap();
            rebuilt.extend_from_slice(decoded.as_fixed_width_ref().unwrap().data.as_ref());
            byte_offset += size;
            row_offset += chunk_rows;
        }
        assert_eq!(row_offset, rows as u64);
        assert_eq!(rebuilt, raw_bytes);
    }

    #[test_log::test(tokio::test)]
    async fn test_bss_fsl_general_async_releases_guard_on_error() {
        #[derive(Debug)]
        struct FailingCompressor;

        impl BufferCompressor for FailingCompressor {
            fn compress(&self, _input_buf: &[u8], _output_buf: &mut Vec<u8>) -> Result<()> {
                Err(Error::internal("injected bss compression failure"))
            }

            fn decompress(&self, _input_buf: &[u8], _output_buf: &mut Vec<u8>) -> Result<()> {
                Err(Error::internal("injected bss decompression failure"))
            }

            fn config(&self) -> CompressionConfig {
                CompressionConfig::new(CompressionScheme::Lz4, None)
            }
        }

        let items_per_row = 1024usize;
        let rows = PARALLEL_MIN_BYTES / (items_per_row * 4);
        let raw = LanceBuffer::from(vec![0u8; PARALLEL_MIN_BYTES]);
        let encoder = ListGeneralEncoder::new(32);
        let config = CompressionConfig::new(CompressionScheme::Lz4, None);
        let failing: Arc<dyn BufferCompressor> = Arc::new(FailingCompressor);

        let block = FixedWidthDataBlock {
            data: raw,
            bits_per_value: 32,
            num_values: (rows * items_per_row) as u64,
            block_info: BlockInfo::new(),
        };
        let err = encoder
            .compress_rows_with_compressor_async(block, 2, items_per_row, config, failing)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Internal { .. }));
        assert!(err.to_string().contains("injected bss compression failure"));
    }

    #[test]
    fn test_bss_decompress_range_single_fixed_and_allocates_output() {
        for bits_per_value in [16usize, 32, 64] {
            let width = bits_per_value / 8;
            let num_values = 103u64;
            let raw: Vec<u8> = (0..(num_values as usize * width))
                .map(|i| ((i * 37 + 11) % 251) as u8)
                .collect();
            let block = DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::from(raw.clone()),
                bits_per_value: bits_per_value as u64,
                num_values,
                block_info: BlockInfo::new(),
            });
            let encoder = ByteStreamSplitEncoder::new(bits_per_value);
            let (compressed, _) = encoder
                .compress(MiniBlockCompressionContext::new(0, true, true), block)
                .unwrap();
            let chunk = &compressed.chunks[0];
            let chunk_values = chunk.num_values(0, compressed.num_values);
            assert_eq!(chunk_values, num_values);
            let chunk_buf = compressed.data[0].slice_with_length(0, chunk.buffer_sizes[0] as usize);
            let input_start = chunk_buf.as_ptr() as usize;
            let input_end = input_start + chunk_buf.len();

            let decompressor = ByteStreamSplitDecompressor::new(bits_per_value);
            assert!(decompressor.allocates_output());

            // Check `decompress_range` across scalar, SIMD-aligned, and odd-tail sub-ranges.
            let ranges = [
                0..0,
                19..19,
                num_values..num_values,
                0..1,
                1..2,
                (num_values - 1)..num_values,
                3..10,
                5..21,
                7..24,
                1..33,
                13..46,
                17..82,
                0..num_values,
            ];
            for r in ranges {
                let decoded = decompressor
                    .decompress_range(vec![chunk_buf.clone()], num_values, r.clone())
                    .unwrap();
                let DataBlock::FixedWidth(fw) = decoded else {
                    panic!("expected FixedWidthDataBlock");
                };
                assert_eq!(fw.bits_per_value, bits_per_value as u64);
                assert_eq!(fw.num_values, r.end - r.start);
                assert_eq!(
                    fw.data.as_ref(),
                    &raw[r.start as usize * width..r.end as usize * width],
                    "width={width} range={r:?}"
                );
                let arrow_buf = fw.data.into_buffer();
                assert_eq!(arrow_buf.capacity(), arrow_buf.len());
                if !arrow_buf.is_empty() {
                    let ptr = arrow_buf.as_ptr() as usize;
                    assert!(ptr < input_start || ptr >= input_end);
                }
            }

            // Check `decompress_single_fixed` matches every single row with zero allocation.
            let mut single = vec![0u8; width];
            for row in 0..num_values {
                decompressor
                    .decompress_single_fixed(&[chunk_buf.as_ref()], num_values, row, &mut single)
                    .expect("BSS must support decompress_single_fixed")
                    .unwrap();
                assert_eq!(
                    single.as_slice(),
                    &raw[row as usize * width..(row as usize + 1) * width],
                    "width={width} row={row}"
                );
            }

            // Error contracts: out-of-bounds range, out-of-bounds single row, bad out len, short buf.
            for bad in [
                num_values..(num_values + 1),
                std::ops::Range { start: 10, end: 5 },
                0..(num_values + 1),
            ] {
                let err = decompressor
                    .decompress_range(vec![chunk_buf.clone()], num_values, bad)
                    .unwrap_err();
                assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
            }
            let err = decompressor
                .decompress_single_fixed(&[chunk_buf.as_ref()], num_values, num_values, &mut single)
                .unwrap()
                .unwrap_err();
            assert!(matches!(err, Error::CorruptFile { .. }), "{err}");

            let mut wrong_out = vec![0u8; width + 1];
            let err = decompressor
                .decompress_single_fixed(&[chunk_buf.as_ref()], num_values, 0, &mut wrong_out)
                .unwrap()
                .unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");

            let err = decompressor
                .decompress_single_fixed(
                    &[&chunk_buf.as_ref()[..width]],
                    num_values,
                    0,
                    &mut single,
                )
                .unwrap()
                .unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");

            // Wrapped inside GeneralMiniBlockDecompressor (Zstd) must propagate `allocates_output`
            // and return exact sub-ranges.
            let zstd_cfg = CompressionConfig::new(CompressionScheme::Zstd, None);
            let mut zstd_bytes = Vec::new();
            GeneralBufferCompressor::get_compressor(zstd_cfg)
                .unwrap()
                .compress(chunk_buf.as_ref(), &mut zstd_bytes)
                .unwrap();
            let general_dec = GeneralMiniBlockDecompressor::new(
                Box::new(ByteStreamSplitDecompressor::new(bits_per_value)),
                zstd_cfg,
            );
            assert!(general_dec.allocates_output());
            let sub = general_dec
                .decompress_range(vec![LanceBuffer::from(zstd_bytes)], num_values, 11..45)
                .unwrap();
            let DataBlock::FixedWidth(sub_fw) = sub else {
                panic!("expected FixedWidthDataBlock");
            };
            assert_eq!(sub_fw.data.as_ref(), &raw[11 * width..45 * width]);
        }
    }
}
