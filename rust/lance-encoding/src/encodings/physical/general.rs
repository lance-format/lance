// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_buffer::{ArrowNativeType, BooleanBuffer};
use futures::{
    FutureExt,
    future::{BoxFuture, join_all},
};
use lance_core::{Error, utils::tokio::spawn_cpu};
use log::trace;

use crate::{
    Result,
    buffer::LanceBuffer,
    compression::{
        BlockCompressor, BlockDecompressor, FixedPerValueDecompressor, MiniBlockDecompressor,
        VariablePerValueDecompressor, require_block_payload,
    },
    data::{BlockInfo, DataBlock, FixedWidthDataBlock, VariableWidthBlock},
    encodings::{
        logical::primitive::fullzip::{PerValueCompressor, PerValueDataBlock},
        logical::primitive::miniblock::{
            MiniBlockChunk, MiniBlockCompressed, MiniBlockCompressionContext, MiniBlockCompressor,
        },
        physical::{
            block::{
                BufferCompressor, CompressionConfig, GeneralBufferCompressor, LargePagesInFlight,
                PARALLEL_MIN_BYTES, chunk_bounds, stitch_chunks,
            },
            value::ValueEncoder,
        },
    },
    format::{EncodingUtils, metadata::CompressiveEncoding},
};

/// Compress fixed-width rows independently, retaining their logical type description.
#[derive(Debug)]
pub(crate) struct FixedWidthGeneralPerValueCompressor {
    compression: CompressionConfig,
}

enum FixedWidthCompressStage {
    Done((PerValueDataBlock, CompressiveEncoding)),
    Pending {
        data: FixedWidthDataBlock,
        encoding: CompressiveEncoding,
    },
}

fn validate_fixed_width_rows(data: &FixedWidthDataBlock) -> Result<(usize, usize)> {
    let width = usize::try_from(data.bits_per_value / 8)
        .map_err(|_| Error::invalid_input("Per-row byte width exceeds usize"))?;
    let rows = usize::try_from(data.num_values)
        .map_err(|_| Error::invalid_input("Per-row value count exceeds usize"))?;
    if !data.bits_per_value.is_multiple_of(8) || rows.checked_mul(width) != Some(data.data.len()) {
        return Err(Error::invalid_input(format!(
            "Invalid fixed-width rows: {} values, {} bits per value, {} bytes",
            data.num_values,
            data.bits_per_value,
            data.data.len()
        )));
    }
    rows.checked_add(1)
        .ok_or_else(|| Error::invalid_input("Per-row offset count exceeds usize"))?;
    Ok((rows, width))
}

impl FixedWidthGeneralPerValueCompressor {
    pub(crate) fn new(compression: CompressionConfig) -> Self {
        Self { compression }
    }

    fn compress_rows_serial(
        data: &FixedWidthDataBlock,
        compressor: &dyn BufferCompressor,
        rows: usize,
        width: usize,
    ) -> Result<VariableWidthBlock> {
        let mut compressed = Vec::with_capacity(data.data.len());
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0_u64);
        for row in 0..rows {
            compressor.compress(&data.data[row * width..(row + 1) * width], &mut compressed)?;
            offsets.push(compressed.len() as u64);
        }
        Ok(VariableWidthBlock {
            data: LanceBuffer::from(compressed),
            offsets: LanceBuffer::reinterpret_vec(offsets),
            bits_per_offset: 64,
            num_values: data.num_values,
            block_info: BlockInfo::new(),
        })
    }

    /// Frame already encoded fixed-width rows without running their child codec again.
    pub(crate) fn compress_encoded(
        data: FixedWidthDataBlock,
        encoding: CompressiveEncoding,
        compression: CompressionConfig,
    ) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let (rows, width) = validate_fixed_width_rows(&data)?;
        let compressor = GeneralBufferCompressor::get_compressor(compression)?;
        let compressed = Self::compress_rows_serial(&data, compressor.as_ref(), rows, width)?;
        Ok((
            PerValueDataBlock::Variable(compressed),
            EncodingUtils::wrapped(compression, encoding)?,
        ))
    }

    /// Asynchronous counterpart of [`Self::compress_encoded`] that fans out
    /// independent row ranges across the CPU pool for large pages.
    pub(crate) async fn compress_encoded_async(
        data: FixedWidthDataBlock,
        encoding: CompressiveEncoding,
        compression: CompressionConfig,
    ) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let compressor: Arc<dyn BufferCompressor> =
            Arc::from(GeneralBufferCompressor::get_compressor(compression)?);
        let wrapped_encoding = EncodingUtils::wrapped(compression, encoding)?;
        let compressed = Self::compress_rows_async(data, compressor).await?;
        Ok((PerValueDataBlock::Variable(compressed), wrapped_encoding))
    }

    async fn compress_rows_async(
        data: FixedWidthDataBlock,
        compressor: Arc<dyn BufferCompressor>,
    ) -> Result<VariableWidthBlock> {
        let (rows, width) = validate_fixed_width_rows(&data)?;
        let total = data.data.len();
        let in_flight = LargePagesInFlight::enter(total);
        let num_tasks = in_flight.parallelism(total);
        if num_tasks <= 1 || rows <= 1 {
            return spawn_cpu(move || {
                Self::compress_rows_serial(&data, compressor.as_ref(), rows, width)
            })
            .await;
        }

        let num_values = data.num_values;
        let data = Arc::new(data);
        let rows_per_task = rows.div_ceil(num_tasks);
        let mut tasks = Vec::with_capacity(num_tasks);
        let mut lo = 0;
        while lo < rows {
            let hi = (lo + rows_per_task).min(rows);
            let compressor = compressor.clone();
            let chunk_data = data.clone();
            tasks.push(spawn_cpu(move || {
                let mut out = Vec::with_capacity((hi - lo) * width);
                let mut ends = Vec::with_capacity(hi - lo);
                for row in lo..hi {
                    compressor
                        .compress(&chunk_data.data[row * width..(row + 1) * width], &mut out)?;
                    ends.push(out.len());
                }
                Ok::<_, Error>((out, ends))
            }));
            lo = hi;
        }
        let parts = join_all(tasks)
            .await
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let (compressed, offsets) = spawn_cpu(move || stitch_chunks::<u64>(parts)).await?;
        Ok(VariableWidthBlock {
            data: LanceBuffer::from(compressed),
            offsets,
            bits_per_offset: 64,
            num_values,
            block_info: BlockInfo::new(),
        })
    }
}

impl PerValueCompressor for FixedWidthGeneralPerValueCompressor {
    fn compress(&self, data: DataBlock) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let (data, encoding) = PerValueCompressor::compress(&ValueEncoder::default(), data)?;
        let PerValueDataBlock::Fixed(data) = data else {
            return Err(Error::invalid_input(
                "Per-row general compression requires fixed-width rows",
            ));
        };
        Self::compress_encoded(data, encoding, self.compression)
    }

    fn compress_with_validity_async(
        self: Arc<Self>,
        data: DataBlock,
        _validity: Option<BooleanBuffer>,
    ) -> BoxFuture<'static, Result<(PerValueDataBlock, CompressiveEncoding)>> {
        async move {
            let compression = self.compression;
            let stage = spawn_cpu(move || {
                let (data, encoding) =
                    PerValueCompressor::compress(&ValueEncoder::default(), data)?;
                let PerValueDataBlock::Fixed(data) = data else {
                    return Err(Error::invalid_input(
                        "Per-row general compression requires fixed-width rows",
                    ));
                };
                if data.data.len() < PARALLEL_MIN_BYTES {
                    return Ok(FixedWidthCompressStage::Done(Self::compress_encoded(
                        data,
                        encoding,
                        compression,
                    )?));
                }
                Ok(FixedWidthCompressStage::Pending { data, encoding })
            })
            .await?;
            match stage {
                FixedWidthCompressStage::Done(result) => Ok(result),
                FixedWidthCompressStage::Pending { data, encoding } => {
                    Self::compress_encoded_async(data, encoding, compression).await
                }
            }
        }
        .boxed()
    }
}

/// Decode individually compressed rows into the fixed-width child's logical type.
#[derive(Debug)]
pub(crate) struct FixedWidthGeneralPerValueDecompressor {
    child: Box<dyn FixedPerValueDecompressor>,
    compression: CompressionConfig,
}

impl FixedWidthGeneralPerValueDecompressor {
    pub(crate) fn new(
        child: Box<dyn FixedPerValueDecompressor>,
        compression: CompressionConfig,
    ) -> Self {
        Self { child, compression }
    }

    fn decompress_rows<T: ArrowNativeType>(&self, data: VariableWidthBlock) -> Result<DataBlock> {
        let bits_per_value = self.child.bits_per_value();
        let width = usize::try_from(bits_per_value / 8)
            .map_err(|_| Error::invalid_input("Decoded row width exceeds usize"))?;
        let rows = usize::try_from(data.num_values)
            .map_err(|_| Error::invalid_input("Decoded row count exceeds usize"))?;
        let expected_bytes = rows
            .checked_mul(width)
            .ok_or_else(|| Error::invalid_input("Decoded rows exceed usize"))?;
        let offsets = data.offsets.borrow_to_typed_slice::<T>();
        if !bits_per_value.is_multiple_of(8) || rows.checked_add(1) != Some(offsets.len()) {
            return Err(Error::invalid_input(format!(
                "Invalid compressed rows: {rows} values, {bits_per_value} bits per value, {} offsets",
                offsets.len()
            )));
        }
        let compressor = GeneralBufferCompressor::get_compressor(self.compression)?;
        let mut decoded = Vec::new();
        decoded.try_reserve_exact(expected_bytes).map_err(|err| {
            Error::invalid_input(format!(
                "Cannot allocate {expected_bytes} bytes for decoded rows: {err}"
            ))
        })?;
        for offsets in offsets.windows(2) {
            let start = offsets[0]
                .to_usize()
                .ok_or_else(|| Error::invalid_input("Row offset exceeds usize"))?;
            let end = offsets[1]
                .to_usize()
                .ok_or_else(|| Error::invalid_input("Row offset exceeds usize"))?;
            let frame = data.data.get(start..end).ok_or_else(|| {
                Error::invalid_input(format!(
                    "Compressed row offsets {start}..{end} exceed payload size {}",
                    data.data.len()
                ))
            })?;
            // Dense FullZip supplies an empty slot for a visible null tensor.
            // Real compressed tensors always have a frame header, even at width zero.
            // Its bytes are hidden by the structural validity after reconstruction.
            if frame.is_empty() {
                decoded.resize(decoded.len() + width, 0);
            } else {
                // Validate each frame against the typed row width before decoding it.
                compressor.decompress_exact(frame, &mut decoded, width)?;
            }
        }
        self.child.decompress(
            FixedWidthDataBlock {
                data: LanceBuffer::from(decoded),
                bits_per_value,
                num_values: data.num_values,
                block_info: BlockInfo::new(),
            },
            data.num_values,
        )
    }
}

impl VariablePerValueDecompressor for FixedWidthGeneralPerValueDecompressor {
    fn decompress(&self, data: VariableWidthBlock) -> Result<DataBlock> {
        match data.bits_per_offset {
            32 => self.decompress_rows::<u32>(data),
            64 => self.decompress_rows::<u64>(data),
            bits => Err(Error::invalid_input(format!(
                "Unsupported compressed row offset width: {bits}"
            ))),
        }
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>().saturating_add(self.child.estimated_size_bytes())
    }
}

/// General-purpose compressor that wraps one payload-bearing block codec.
#[derive(Debug)]
pub struct GeneralBlockCompressor {
    child: Box<dyn BlockCompressor>,
    compression: CompressionConfig,
}

impl GeneralBlockCompressor {
    pub fn new(child: Box<dyn BlockCompressor>, compression: CompressionConfig) -> Self {
        Self { child, compression }
    }
}

impl BlockCompressor for GeneralBlockCompressor {
    fn compress(&self, data: DataBlock) -> Result<(Option<LanceBuffer>, CompressiveEncoding)> {
        let (payload, child_encoding) = self.child.compress(data)?;
        let payload = payload.ok_or_else(|| {
            Error::invalid_input("General block compression requires a payload-bearing child")
        })?;
        let compressor = GeneralBufferCompressor::get_compressor(self.compression)?;
        let mut compressed = Vec::new();
        compressor.compress(&payload, &mut compressed)?;
        Ok((
            Some(LanceBuffer::from(compressed)),
            EncodingUtils::wrapped(self.compression, child_encoding)?,
        ))
    }
}

/// Bounded fixed-width decoder for a general-compressed block payload.
#[derive(Debug)]
pub(crate) struct FixedWidthGeneralBlockDecompressor {
    child: Box<dyn BlockDecompressor>,
    compression: CompressionConfig,
    bits_per_value: u64,
}

impl FixedWidthGeneralBlockDecompressor {
    pub(crate) fn new(
        child: Box<dyn BlockDecompressor>,
        compression: CompressionConfig,
        bits_per_value: u64,
    ) -> Self {
        Self {
            child,
            compression,
            bits_per_value,
        }
    }
}

impl BlockDecompressor for FixedWidthGeneralBlockDecompressor {
    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let data = require_block_payload(data, "General fixed-width block")?;
        let expected_bytes = usize::try_from(num_values)
            .ok()
            .and_then(|num_values| {
                num_values.checked_mul(usize::try_from(self.bits_per_value / 8).ok()?)
            })
            .ok_or_else(|| {
                Error::invalid_input("General fixed-width output length overflows usize")
            })?;
        let compressor = GeneralBufferCompressor::get_compressor(self.compression)?;
        let mut decompressed = Vec::new();
        compressor.decompress_exact(&data, &mut decompressed, expected_bytes)?;
        self.child
            .decompress(Some(LanceBuffer::from(decompressed)), num_values)
    }
}

/// A miniblock compressor that wraps another miniblock compressor and applies
/// general-purpose compression (LZ4, Zstd) to the resulting buffers.
#[derive(Debug)]
pub struct GeneralMiniBlockCompressor {
    inner: Box<dyn MiniBlockCompressor>,
    compression: CompressionConfig,
}

impl GeneralMiniBlockCompressor {
    pub fn new(inner: Box<dyn MiniBlockCompressor>, compression: CompressionConfig) -> Self {
        Self { inner, compression }
    }

    fn compress_inner_serial(
        inner_compressed: MiniBlockCompressed,
        inner_encoding: CompressiveEncoding,
        compression: CompressionConfig,
        compressor: &dyn BufferCompressor,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        let first_buffer = &inner_compressed.data[0];
        let mut compressed_first_buffer = Vec::new();
        let mut new_chunks = Vec::with_capacity(inner_compressed.chunks.len());
        let mut offset = 0usize;
        let mut total_original_size = 0usize;

        for chunk in &inner_compressed.chunks {
            let chunk_first_buffer_size = chunk.buffer_sizes[0] as usize;

            let chunk_data = &first_buffer.as_ref()[offset..offset + chunk_first_buffer_size];
            total_original_size += chunk_first_buffer_size;

            let compressed_start = compressed_first_buffer.len();
            compressor.compress(chunk_data, &mut compressed_first_buffer)?;
            let compressed_size = u32::try_from(compressed_first_buffer.len() - compressed_start)
                .map_err(|_| {
                Error::invalid_input("General mini-block compressed chunk exceeds u32 bytes")
            })?;

            let mut new_buffer_sizes = chunk.buffer_sizes.clone();
            new_buffer_sizes[0] = compressed_size;

            new_chunks.push(MiniBlockChunk {
                buffer_sizes: new_buffer_sizes,
                log_num_values: chunk.log_num_values,
            });

            offset += chunk_first_buffer_size;
        }

        let compressed_total_size = compressed_first_buffer.len();
        if compressed_total_size >= total_original_size {
            return Ok((inner_compressed, inner_encoding));
        }

        trace!(
            "First buffer compressed from {} to {} bytes (ratio: {:.2})",
            total_original_size,
            compressed_total_size,
            compressed_total_size as f32 / total_original_size as f32
        );

        let mut final_buffers = vec![LanceBuffer::from(compressed_first_buffer)];
        final_buffers.extend(inner_compressed.data.into_iter().skip(1));

        let compressed_result = MiniBlockCompressed {
            data: final_buffers,
            chunks: new_chunks,
            num_values: inner_compressed.num_values,
        };

        let encoding = EncodingUtils::wrapped(compression, inner_encoding)?;
        Ok((compressed_result, encoding))
    }

    async fn compress_inner_with_compressor_async(
        inner_compressed: MiniBlockCompressed,
        inner_encoding: CompressiveEncoding,
        compression: CompressionConfig,
        compressor: Arc<dyn BufferCompressor>,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        if inner_compressed.data.is_empty()
            || inner_compressed.data[0].len() < MIN_BUFFER_SIZE_FOR_COMPRESSION
        {
            return Ok((inner_compressed, inner_encoding));
        }

        let total_bytes = inner_compressed.data[0].len();
        let in_flight = LargePagesInFlight::enter(total_bytes);
        let num_tasks = in_flight.parallelism(total_bytes);
        if num_tasks <= 1 || inner_compressed.chunks.len() <= 1 {
            return spawn_cpu(move || {
                Self::compress_inner_serial(
                    inner_compressed,
                    inner_encoding,
                    compression,
                    compressor.as_ref(),
                )
            })
            .await;
        }

        let num_chunks = inner_compressed.chunks.len();
        let mut chunk_offsets = Vec::with_capacity(num_chunks + 1);
        let mut offset = 0_u64;
        chunk_offsets.push(0_u64);
        for chunk in &inner_compressed.chunks {
            let chunk_size = u64::from(*chunk.buffer_sizes.first().ok_or_else(|| {
                Error::internal("General mini-block chunk is missing its first buffer size")
            })?);
            offset = offset
                .checked_add(chunk_size)
                .ok_or_else(|| Error::internal("General mini-block chunk offsets overflow u64"))?;
            chunk_offsets.push(offset);
        }
        let total_original_size = usize::try_from(offset)
            .map_err(|_| Error::internal("General mini-block input size overflows usize"))?;
        if total_original_size > total_bytes {
            return Err(Error::internal(format!(
                "General mini-block chunk sizes ({total_original_size}) exceed first buffer length ({total_bytes})"
            )));
        }
        if total_original_size == 0 {
            return Ok((inner_compressed, inner_encoding));
        }

        let bounds = chunk_bounds(&chunk_offsets, num_tasks);
        let first_buffer = inner_compressed.data[0].clone();
        let chunk_offsets = Arc::new(chunk_offsets);
        let mut tasks = Vec::with_capacity(bounds.len().saturating_sub(1));
        for window in bounds.windows(2) {
            let (lo, hi) = (window[0], window[1]);
            let compressor = compressor.clone();
            let first_buffer = first_buffer.clone();
            let chunk_offsets = chunk_offsets.clone();
            tasks.push(spawn_cpu(move || {
                let range_bytes = (chunk_offsets[hi] - chunk_offsets[lo]) as usize;
                let mut out = Vec::with_capacity(range_bytes);
                let mut sizes = Vec::with_capacity(hi - lo);
                for idx in lo..hi {
                    let start = chunk_offsets[idx] as usize;
                    let end = chunk_offsets[idx + 1] as usize;
                    let compressed_start = out.len();
                    compressor.compress(&first_buffer.as_ref()[start..end], &mut out)?;
                    let compressed_size =
                        u32::try_from(out.len() - compressed_start).map_err(|_| {
                            Error::invalid_input(
                                "General mini-block compressed chunk exceeds u32 bytes",
                            )
                        })?;
                    sizes.push(compressed_size);
                }
                Ok::<_, Error>((out, sizes))
            }));
        }

        let parts = join_all(tasks)
            .await
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let compressed_total_size: usize = parts.iter().map(|(out, _)| out.len()).sum();
        if compressed_total_size >= total_original_size {
            return Ok((inner_compressed, inner_encoding));
        }

        trace!(
            "First buffer compressed from {} to {} bytes (ratio: {:.2})",
            total_original_size,
            compressed_total_size,
            compressed_total_size as f32 / total_original_size as f32
        );

        let encoding = EncodingUtils::wrapped(compression, inner_encoding)?;
        spawn_cpu(move || {
            let mut compressed_first_buffer = Vec::with_capacity(compressed_total_size);
            let mut new_chunks = Vec::with_capacity(num_chunks);
            let mut old_chunks = inner_compressed.chunks.into_iter();
            for (part, sizes) in parts {
                compressed_first_buffer.extend_from_slice(&part);
                for size in sizes {
                    let mut chunk = old_chunks.next().ok_or_else(|| {
                        Error::internal("General mini-block chunk count mismatch during stitch")
                    })?;
                    chunk.buffer_sizes[0] = size;
                    new_chunks.push(chunk);
                }
            }
            let mut final_buffers = Vec::with_capacity(inner_compressed.data.len());
            final_buffers.push(LanceBuffer::from(compressed_first_buffer));
            final_buffers.extend(inner_compressed.data.into_iter().skip(1));
            Ok((
                MiniBlockCompressed {
                    data: final_buffers,
                    chunks: new_chunks,
                    num_values: inner_compressed.num_values,
                },
                encoding,
            ))
        })
        .await
    }
}

/// Minimum buffer size to consider for compression
const MIN_BUFFER_SIZE_FOR_COMPRESSION: usize = 4 * 1024;

impl MiniBlockCompressor for GeneralMiniBlockCompressor {
    fn compress(
        &self,
        context: MiniBlockCompressionContext,
        page: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        // First, compress with the inner compressor
        let (inner_compressed, inner_encoding) = self.inner.compress(context, page)?;

        // Return the original encoding without compression if there's no data or
        // the first buffer is not large enough
        if inner_compressed.data.is_empty()
            || inner_compressed.data[0].len() < MIN_BUFFER_SIZE_FOR_COMPRESSION
        {
            return Ok((inner_compressed, inner_encoding));
        }

        let compressor = GeneralBufferCompressor::get_compressor(self.compression)?;
        Self::compress_inner_serial(
            inner_compressed,
            inner_encoding,
            self.compression,
            compressor.as_ref(),
        )
    }

    fn prefers_async(&self, page: &DataBlock) -> bool {
        page.data_size() >= PARALLEL_MIN_BYTES as u64
    }

    fn compress_async(
        self: Arc<Self>,
        context: MiniBlockCompressionContext,
        page: DataBlock,
    ) -> BoxFuture<'static, Result<(MiniBlockCompressed, CompressiveEncoding)>> {
        async move {
            let this = self.clone();
            let (inner_compressed, inner_encoding) =
                spawn_cpu(move || this.inner.compress(context, page)).await?;
            if inner_compressed.data.is_empty()
                || inner_compressed.data[0].len() < MIN_BUFFER_SIZE_FOR_COMPRESSION
            {
                return Ok((inner_compressed, inner_encoding));
            }
            let compressor: Arc<dyn BufferCompressor> =
                Arc::from(GeneralBufferCompressor::get_compressor(self.compression)?);
            Self::compress_inner_with_compressor_async(
                inner_compressed,
                inner_encoding,
                self.compression,
                compressor,
            )
            .await
        }
        .boxed()
    }
}

/// A miniblock decompressor that first decompresses buffers using general-purpose
/// compression (LZ4, Zstd) and then delegates to an inner miniblock decompressor.
#[derive(Debug)]
pub struct GeneralMiniBlockDecompressor {
    inner: Box<dyn MiniBlockDecompressor>,
    compression: CompressionConfig,
}

impl GeneralMiniBlockDecompressor {
    pub fn new(inner: Box<dyn MiniBlockDecompressor>, compression: CompressionConfig) -> Self {
        Self { inner, compression }
    }
}

impl MiniBlockDecompressor for GeneralMiniBlockDecompressor {
    fn num_buffers(&self) -> usize {
        self.inner.num_buffers()
    }

    fn allocates_output(&self) -> bool {
        self.inner.allocates_output()
    }

    fn decompress(&self, mut data: Vec<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        if data.len() != self.num_buffers() || data.is_empty() {
            return Err(Error::invalid_input(format!(
                "General mini-block has {} buffers, expected {}",
                data.len(),
                self.num_buffers()
            )));
        }
        let mut decompressed_buffer = Vec::new();

        let decompressor = GeneralBufferCompressor::get_compressor(self.compression)?;
        decompressor.decompress(&data[0], &mut decompressed_buffer)?;
        data[0] = LanceBuffer::from(decompressed_buffer);

        self.inner.decompress(data, num_values)
    }

    fn decompress_range(
        &self,
        mut data: Vec<LanceBuffer>,
        num_values: u64,
        range: std::ops::Range<u64>,
    ) -> Result<DataBlock> {
        if data.len() != self.num_buffers() || data.is_empty() {
            return Err(Error::invalid_input(format!(
                "General mini-block has {} buffers, expected {}",
                data.len(),
                self.num_buffers()
            )));
        }
        let mut decompressed_buffer = Vec::new();
        let decompressor = GeneralBufferCompressor::get_compressor(self.compression)?;
        decompressor.decompress(&data[0], &mut decompressed_buffer)?;
        data[0] = LanceBuffer::from(decompressed_buffer);

        self.inner.decompress_range(data, num_values, range)
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        self.inner.decoded_size_bytes(num_values)
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>().saturating_add(self.inner.estimated_size_bytes())
    }

    fn decoded_bytes_from_chunk(
        &self,
        chunk_buffers: &[LanceBuffer],
        offset_in_chunk: u64,
        num_rows: u64,
    ) -> Option<u64> {
        if chunk_buffers.len() != self.num_buffers() || chunk_buffers.is_empty() {
            return None;
        }
        let decompressor = GeneralBufferCompressor::get_compressor(self.compression).ok()?;
        // Raw Zstd streams can contain multiple frames; a single frame's content
        // size does not bound the stream. Only use a bounded length-prefixed frame.
        let first_size = decompressor.exact_decompressed_size_of_value(&chunk_buffers[0])?;
        let mut buffer_sizes = Vec::with_capacity(chunk_buffers.len());
        buffer_sizes.push(first_size);
        for buffer in &chunk_buffers[1..] {
            buffer_sizes.push(u64::try_from(buffer.len()).ok()?);
        }
        // General only compresses the first buffer. The inner codec must account
        // for its own layout and expansion before these lengths become a bound.
        self.inner
            .decoded_bytes_from_buffer_sizes(&buffer_sizes, offset_in_chunk, num_rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compression::{DecompressionStrategy, DefaultDecompressionStrategy};
    use crate::data::{BlockInfo, FixedWidthDataBlock};
    use crate::encodings::physical::binary::{BinaryMiniBlockDecompressor, BinaryMiniBlockEncoder};
    use crate::encodings::physical::block::CompressionScheme;
    use crate::encodings::physical::byte_stream_split::ByteStreamSplitEncoder;
    use crate::encodings::physical::fsst::FsstMiniBlockDecompressor;
    use crate::encodings::physical::rle::RleEncoder;
    use crate::encodings::physical::value::ValueEncoder;
    use crate::format::metadata;
    use crate::format::metadata::compressive_encoding::Compression;
    use arrow_array::{
        ArrayRef, FixedSizeListArray, Float32Array, Float64Array, Int32Array, LargeStringArray,
        StringArray, UInt32Array,
    };
    use arrow_buffer::NullBuffer;
    use arrow_schema::{DataType, Field};
    use lance_core::utils::tokio::get_num_compute_intensive_cpus;
    use std::sync::Arc;

    fn miniblock_context() -> MiniBlockCompressionContext {
        MiniBlockCompressionContext::new(0, true, true)
    }

    #[rstest::rstest]
    fn test_general_miniblock_binary_estimates(
        #[values(CompressionScheme::Lz4, CompressionScheme::Zstd)] scheme: CompressionScheme,
        #[values(32, 64)] bits_per_offset: u8,
    ) {
        let values = (0..32)
            .map(|row| format!("row {row}: {}", "abc".repeat(row * 7)))
            .collect::<Vec<_>>();
        let expected: ArrayRef = if bits_per_offset == 32 {
            Arc::new(StringArray::from(values))
        } else {
            Arc::new(LargeStringArray::from(values))
        };
        let compression = CompressionConfig::new(scheme, None);
        let compressor = GeneralMiniBlockCompressor::new(
            Box::new(BinaryMiniBlockEncoder::new(Some(2048))),
            compression,
        );
        let (encoded, encoding) = compressor
            .compress(
                miniblock_context(),
                DataBlock::from_arrays(std::slice::from_ref(&expected), expected.len() as u64),
            )
            .unwrap();
        assert!(matches!(
            encoding.compression,
            Some(Compression::General(_))
        ));
        assert!(encoded.chunks.len() > 1);
        let strategy = DefaultDecompressionStrategy::default();
        let decoder = strategy
            .create_miniblock_decompressor(&encoding, &strategy)
            .unwrap();
        let frame = GeneralBufferCompressor::get_compressor(compression).unwrap();
        let mut byte_offset = 0;
        let mut row_offset = 0;
        for chunk in &encoded.chunks {
            let num_rows = if chunk.log_num_values == 0 {
                encoded.num_values - row_offset
            } else {
                1_u64 << chunk.log_num_values
            };
            let size = chunk.buffer_sizes[0] as usize;
            let data = encoded.data[0].slice_with_length(byte_offset, size);
            let bound = frame.exact_decompressed_size_of_value(&data).unwrap();
            for range in [0..0, 0..1, num_rows / 2..num_rows, 0..num_rows] {
                let planned = decoder
                    .decoded_bytes_from_chunk(
                        std::slice::from_ref(&data),
                        range.start,
                        range.end - range.start,
                    )
                    .unwrap();
                assert_eq!(planned, bound);
                let decoded = decoder
                    .decompress_range(vec![data.clone()], num_rows, range.clone())
                    .unwrap();
                assert!(planned >= decoded.data_size());
                assert_eq!(
                    decoded
                        .into_arrow(expected.data_type().clone(), true)
                        .unwrap(),
                    expected
                        .slice(
                            (row_offset + range.start) as usize,
                            (range.end - range.start) as usize,
                        )
                        .to_data()
                );
            }
            byte_offset += size;
            row_offset += num_rows;
        }
        assert_eq!(row_offset, expected.len() as u64);
    }

    #[rstest::rstest]
    #[case::valid(16, 0, 1, Some(16))]
    #[case::empty_selection(16, 1, 0, Some(16))]
    #[case::unaligned(15, 0, 1, None)]
    #[case::missing_offsets(4, 0, 1, None)]
    #[case::range_overflow(16, u64::MAX, 1, None)]
    #[case::offset_count_overflow(16, 0, u64::MAX, None)]
    #[case::offset_bytes_overflow(16, 0, u64::MAX / 4, None)]
    fn test_general_miniblock_estimate_from_header(
        #[case] size: u32,
        #[case] offset: u64,
        #[case] num_rows: u64,
        #[case] expected: Option<u64>,
        #[values(CompressionScheme::Lz4, CompressionScheme::Zstd)] scheme: CompressionScheme,
        #[values(32, 64)] bits_per_offset: u8,
        #[values(false, true)] is_fsst_encoded: bool,
    ) {
        let inner: Box<dyn MiniBlockDecompressor> =
            Box::new(BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap());
        let inner = if is_fsst_encoded {
            Box::new(FsstMiniBlockDecompressor::new(
                &metadata::Fsst::default(),
                inner,
            )) as Box<dyn MiniBlockDecompressor>
        } else {
            inner
        };
        let decoder =
            GeneralMiniBlockDecompressor::new(inner, CompressionConfig::new(scheme, None));
        let expected = expected.map(|bound| if is_fsst_encoded { bound * 8 } else { bound });
        // A header with no compressed body proves that planning does not decode values.
        let header = LanceBuffer::from(match scheme {
            CompressionScheme::Lz4 => size.to_le_bytes().to_vec(),
            CompressionScheme::Zstd => u64::from(size).to_le_bytes().to_vec(),
            _ => unreachable!(),
        });
        assert_eq!(
            decoder.decoded_bytes_from_chunk(std::slice::from_ref(&header), offset, num_rows),
            expected
        );
        assert_eq!(
            decoder.decoded_bytes_from_chunk(&[], offset, num_rows),
            None
        );
        assert_eq!(
            decoder.decoded_bytes_from_chunk(&[header.clone(), header.clone()], offset, num_rows),
            None
        );
        for len in 0..header.len() {
            assert_eq!(
                decoder.decoded_bytes_from_chunk(
                    &[header.slice_with_length(0, len)],
                    offset,
                    num_rows,
                ),
                None
            );
        }
    }

    #[rstest::rstest]
    fn test_general_miniblock_estimate_requires_inner_bound(
        #[values(CompressionScheme::Lz4, CompressionScheme::Zstd)] scheme: CompressionScheme,
        #[values(1, 2)] num_buffers: usize,
    ) {
        #[derive(Debug)]
        struct ExpandingDecoder(usize);

        impl MiniBlockDecompressor for ExpandingDecoder {
            fn num_buffers(&self) -> usize {
                self.0
            }

            fn decompress(&self, _data: Vec<LanceBuffer>, _num_values: u64) -> Result<DataBlock> {
                panic!("planning must not decompress values")
            }
        }

        let compression = CompressionConfig::new(scheme, None);
        let mut compressed = Vec::new();
        GeneralBufferCompressor::get_compressor(compression)
            .unwrap()
            .compress(&[0; 16], &mut compressed)
            .unwrap();
        let mut buffers = vec![LanceBuffer::from(compressed)];
        buffers.extend((1..num_buffers).map(|_| LanceBuffer::from(vec![0; 16])));
        let decoder =
            GeneralMiniBlockDecompressor::new(Box::new(ExpandingDecoder(num_buffers)), compression);
        assert_eq!(decoder.decoded_bytes_from_chunk(&buffers, 0, 1), None);
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn test_general_miniblock_estimate_declines_raw_zstd_stream() {
        let decoder = GeneralMiniBlockDecompressor::new(
            Box::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
            CompressionConfig::new(CompressionScheme::Zstd, None),
        );
        let frame = zstd::bulk::compress(&[0; 16], 1).unwrap();
        let stream = LanceBuffer::from([frame.as_slice(), frame.as_slice()].concat());
        assert_eq!(decoder.decoded_bytes_from_chunk(&[stream], 0, 1), None);
    }

    #[rstest::rstest]
    #[case::declared_length("declared length")]
    #[case::offset_bounds("offset bounds")]
    #[case::offset_count("offset count")]
    fn test_tensor_per_value_rejects_corruption(#[case] corruption: &str) {
        let array = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Int32, false)),
            64,
            Arc::new(Int32Array::from(vec![7; 128])),
            None,
        );
        let compressor = FixedWidthGeneralPerValueCompressor::new(CompressionConfig::new(
            CompressionScheme::Zstd,
            Some(3),
        ));
        let (encoded, description) = compressor.compress(DataBlock::from_array(array)).unwrap();
        let PerValueDataBlock::Variable(mut encoded) = encoded else {
            panic!("expected variable frames")
        };
        let expected_error = match corruption {
            "declared length" => {
                let mut bytes = encoded.data.to_vec();
                bytes[..8].copy_from_slice(&u64::MAX.to_le_bytes());
                encoded.data = LanceBuffer::from(bytes);
                "expected 256"
            }
            "offset bounds" => {
                encoded.offsets = LanceBuffer::reinterpret_vec(vec![0_u64, u64::MAX, u64::MAX]);
                "exceed payload size"
            }
            "offset count" => {
                encoded.num_values = 3;
                "Invalid compressed rows"
            }
            _ => unreachable!(),
        };
        let decoder = DefaultDecompressionStrategy::default()
            .create_variable_per_value_decompressor(&description)
            .unwrap();
        let error = decoder.decompress(encoded).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(expected_error), "{error}");
    }

    #[derive(Debug)]
    struct TestCase {
        name: &'static str,
        inner_encoder: Box<dyn MiniBlockCompressor>,
        compression: CompressionConfig,
        data: DataBlock,
        expected_compressed: bool, // Whether we expect compression to be applied
        min_compression_ratio: f32, // Minimum compression ratio if compressed
    }

    fn create_test_cases() -> Vec<TestCase> {
        vec![
            // Small data with RLE - should not compress due to size threshold
            TestCase {
                name: "small_rle_data",
                inner_encoder: Box::new(RleEncoder::new()),
                compression: CompressionConfig {
                    scheme: CompressionScheme::Lz4,
                    level: None,
                },
                data: create_repeated_i32_block(vec![1, 1, 1, 1, 2, 2, 2, 2]),
                expected_compressed: false,
                min_compression_ratio: 1.0,
            },
            // Large repeated data with RLE + LZ4
            TestCase {
                name: "large_rle_lz4",
                inner_encoder: Box::new(RleEncoder::new()),
                compression: CompressionConfig {
                    scheme: CompressionScheme::Lz4,
                    level: None,
                },
                data: create_pattern_i32_block(2048, |i| (i / 8) as i32),
                expected_compressed: false, // RLE already compresses well, additional LZ4 may not help
                min_compression_ratio: 1.0,
            },
            // Large repeated data with RLE + Zstd
            TestCase {
                name: "large_rle_zstd",
                inner_encoder: Box::new(RleEncoder::new()),
                compression: CompressionConfig {
                    scheme: CompressionScheme::Zstd,
                    level: Some(3),
                },
                data: create_pattern_i32_block(8192, |i| (i / 16) as i32),
                expected_compressed: true, // Zstd might provide additional compression
                min_compression_ratio: 0.9, // But not as much since RLE already compressed
            },
            // Sequential data with ValueEncoder + LZ4
            TestCase {
                name: "sequential_value_lz4",
                inner_encoder: Box::new(ValueEncoder {}),
                compression: CompressionConfig {
                    scheme: CompressionScheme::Lz4,
                    level: None,
                },
                data: create_pattern_i32_block(1024, |i| i as i32),
                expected_compressed: false, // Sequential data doesn't compress well
                min_compression_ratio: 1.0,
            },
            // Float data with ValueEncoder + Zstd
            TestCase {
                name: "float_value_zstd",
                inner_encoder: Box::new(ValueEncoder {}),
                compression: CompressionConfig {
                    scheme: CompressionScheme::Zstd,
                    level: Some(3),
                },
                data: create_pattern_f64_block(1024, |i| i as f64 * 0.1),
                expected_compressed: true,
                min_compression_ratio: 0.9,
            },
        ]
    }

    fn create_repeated_i32_block(values: Vec<i32>) -> DataBlock {
        let array = Int32Array::from(values);
        DataBlock::from_array(array)
    }

    fn create_pattern_i32_block<F>(size: usize, pattern: F) -> DataBlock
    where
        F: Fn(usize) -> i32,
    {
        let values: Vec<i32> = (0..size).map(pattern).collect();
        let array = Int32Array::from(values);
        DataBlock::from_array(array)
    }

    fn create_pattern_f64_block<F>(size: usize, pattern: F) -> DataBlock
    where
        F: Fn(usize) -> f64,
    {
        let values: Vec<f64> = (0..size).map(pattern).collect();
        let array = Float64Array::from(values);
        DataBlock::from_array(array)
    }

    fn run_round_trip_test(test_case: TestCase) {
        let compressor =
            GeneralMiniBlockCompressor::new(test_case.inner_encoder, test_case.compression);

        // Compress the data
        let (compressed, encoding) = compressor
            .compress(miniblock_context(), test_case.data)
            .unwrap();

        // Check if compression was applied as expected
        match &encoding.compression {
            Some(Compression::General(cm)) => {
                assert!(
                    test_case.expected_compressed,
                    "{}: Expected compression to be applied",
                    test_case.name
                );
                assert_eq!(
                    CompressionScheme::try_from(cm.compression.as_ref().unwrap().scheme()).unwrap(),
                    test_case.compression.scheme
                );
            }
            _ => {
                // Could be RLE or other encoding if compression didn't help
                if test_case.expected_compressed {
                    // Check if it's RLE encoding (which means compression didn't help)
                    match &encoding.compression {
                        Some(Compression::Rle(_)) => {
                            // RLE encoding returned - compression didn't help
                        }
                        Some(Compression::Flat(_)) => {
                            // Flat encoding returned - compression didn't help
                        }
                        _ => {
                            panic!(
                                "{}: Expected GeneralMiniBlock but got {:?}",
                                test_case.name, encoding.compression
                            );
                        }
                    }
                }
            }
        }

        // Verify chunks are created correctly
        assert!(
            !compressed.chunks.is_empty(),
            "{}: No chunks created",
            test_case.name
        );

        // Test decompression by simulating the actual miniblock decoding process
        let decompressed_data = decompress_miniblock_chunks(&compressed, &encoding);

        // Verify round trip by checking data size
        // We expect the decompressed data to match the original number of values
        // The bytes per value depends on the test case
        let bytes_per_value = if test_case.name.contains("float") {
            8 // f64
        } else {
            4 // i32
        };
        let expected_bytes = compressed.num_values as usize * bytes_per_value;
        assert_eq!(
            expected_bytes,
            decompressed_data.len(),
            "{}: Data size mismatch",
            test_case.name
        );

        // Check compression ratio if applicable
        if test_case.expected_compressed {
            let compression_ratio = compressed.data[0].len() as f32 / expected_bytes as f32;
            assert!(
                compression_ratio <= test_case.min_compression_ratio,
                "{}: Compression ratio {} > expected {}",
                test_case.name,
                compression_ratio,
                test_case.min_compression_ratio
            );
        }
    }

    fn decompress_miniblock_chunks(
        compressed: &MiniBlockCompressed,
        encoding: &CompressiveEncoding,
    ) -> Vec<u8> {
        let mut decompressed_data = Vec::new();
        let mut offsets = vec![0usize; compressed.data.len()]; // Track offset for each buffer
        let decompression_strategy = DefaultDecompressionStrategy::default();

        for chunk in &compressed.chunks {
            let chunk_values = if chunk.log_num_values > 0 {
                1u64 << chunk.log_num_values
            } else {
                // Last chunk - calculate remaining values
                let decompressed_values =
                    decompressed_data.len() as u64 / get_bytes_per_value(compressed) as u64;
                compressed.num_values.saturating_sub(decompressed_values)
            };

            // Extract buffers for this chunk
            let mut chunk_buffers = Vec::new();
            for (i, &size) in chunk.buffer_sizes.iter().enumerate() {
                if i < compressed.data.len() {
                    let buffer_data =
                        compressed.data[i].slice_with_length(offsets[i], size as usize);
                    chunk_buffers.push(buffer_data);
                    offsets[i] += size as usize;
                }
            }

            // Create a decompressor for this chunk
            let decompressor = decompression_strategy
                .create_miniblock_decompressor(encoding, &decompression_strategy)
                .unwrap();

            // Decompress the chunk
            let chunk_decompressed = decompressor
                .decompress(chunk_buffers, chunk_values)
                .unwrap();

            match chunk_decompressed {
                DataBlock::FixedWidth(ref block) => {
                    decompressed_data.extend_from_slice(block.data.as_ref());
                }
                _ => panic!("Expected FixedWidth block"),
            }
        }

        decompressed_data
    }

    fn get_bytes_per_value(compressed: &MiniBlockCompressed) -> usize {
        // This is a simplification - in reality we'd need to know the data type
        // For our tests, we mostly use i32 (4 bytes) or f64 (8 bytes)
        // We can try to guess based on the data size
        if compressed.num_values == 0 {
            return 4; // Default to i32
        }

        // For float tests, the number is usually 1024 and we use f64
        if compressed.num_values == 1024 {
            return 8; // Likely f64
        }

        4 // Default to i32
    }

    #[test]
    fn test_compressed_mini_block_table_driven() {
        for test_case in create_test_cases() {
            run_round_trip_test(test_case);
        }
    }

    #[test]
    fn test_compressed_mini_block_threshold() {
        // Test that small buffers don't get compressed
        let small_test = TestCase {
            name: "small_buffer_no_compression",
            inner_encoder: Box::new(RleEncoder::new()),
            compression: CompressionConfig {
                scheme: CompressionScheme::Lz4,
                level: None,
            },
            data: create_repeated_i32_block(vec![1, 1, 2, 2]),
            expected_compressed: false,
            min_compression_ratio: 1.0,
        };
        run_round_trip_test(small_test);
    }

    #[test]
    fn test_compressed_mini_block_with_doubles() {
        // Test with large sequential doubles that should compress well with Zstd
        // The test focuses on verifying that GeneralMiniBlock works correctly
        // when wrapping a simple ValueEncoder
        let test_case = TestCase {
            name: "float_values_with_zstd",
            inner_encoder: Box::new(ValueEncoder {}),
            compression: CompressionConfig {
                scheme: CompressionScheme::Zstd,
                level: Some(3),
            },
            // Create enough data to ensure compression is applied
            data: create_pattern_f64_block(1024, |i| (i / 10) as f64),
            expected_compressed: true,
            min_compression_ratio: 0.5, // Zstd should achieve good compression on repetitive data
        };

        run_round_trip_test(test_case);
    }

    #[test]
    fn test_compressed_mini_block_large_buffers() {
        // Use value encoding which doesn't compress data, ensuring large buffers
        // Create 1024 i32 values (4KB of data)
        let values: Vec<i32> = (0..1024).collect();
        let data = LanceBuffer::from_bytes(
            bytemuck::cast_slice(&values).to_vec().into(),
            std::mem::align_of::<i32>() as u64,
        );
        let block = DataBlock::FixedWidth(FixedWidthDataBlock {
            bits_per_value: 32,
            data,
            num_values: 1024,
            block_info: BlockInfo::new(),
        });

        // Create compressor with ValueEncoder (no compression) and Zstd wrapper
        let inner = Box::new(ValueEncoder {});
        let compression = CompressionConfig {
            scheme: CompressionScheme::Zstd,
            level: Some(3),
        };
        let compressor = GeneralMiniBlockCompressor::new(inner, compression);

        // Compress the data
        let (compressed, encoding) = compressor.compress(miniblock_context(), block).unwrap();

        // Should get GeneralMiniBlock encoding since buffer is 4KB
        match &encoding.compression {
            Some(Compression::General(cm)) => {
                assert!(cm.values.is_some());
                assert_eq!(
                    cm.compression.as_ref().unwrap().scheme(),
                    metadata::CompressionScheme::CompressionAlgorithmZstd
                );
                assert_eq!(cm.compression.as_ref().unwrap().level, Some(3));

                // Verify inner encoding is Flat (from ValueEncoder)
                match &cm.values.as_ref().unwrap().compression {
                    Some(Compression::Flat(flat)) => {
                        assert_eq!(flat.bits_per_value, 32);
                    }
                    _ => panic!("Expected Flat inner encoding"),
                }
            }
            _ => panic!("Expected GeneralMiniBlock encoding"),
        }

        assert_eq!(compressed.num_values, 1024);
        // ValueEncoder produces 1 buffer, so compressed result also has 1 buffer
        assert_eq!(compressed.data.len(), 1);
    }

    // Special test cases that don't fit the table-driven pattern

    #[test]
    fn test_compressed_mini_block_rle_multiple_buffers() {
        // RLE produces 2 buffers (values and lengths), test that both are handled correctly
        let data = create_repeated_i32_block(vec![1; 100]);
        let compressor = GeneralMiniBlockCompressor::new(
            Box::new(RleEncoder::new()),
            CompressionConfig {
                scheme: CompressionScheme::Lz4,
                level: None,
            },
        );

        let (compressed, _) = compressor.compress(miniblock_context(), data).unwrap();
        // RLE produces 2 buffers, but only the first one is compressed
        assert_eq!(compressed.data.len(), 2);
    }

    #[test]
    fn test_rle_with_general_miniblock_wrapper() {
        // Test that RLE encoding with bits_per_value >= 32 is automatically wrapped
        // in GeneralMiniBlock with LZ4 compression

        // This test directly tests the RLE encoder behavior
        // When bits_per_value >= 32, RLE should be wrapped in GeneralMiniBlock with LZ4

        // Test case 1: 32-bit RLE data
        let test_32 = TestCase {
            name: "rle_32bit_with_general_wrapper",
            inner_encoder: Box::new(RleEncoder::new()),
            compression: CompressionConfig {
                scheme: CompressionScheme::Lz4,
                level: None,
            },
            data: create_repeated_i32_block(vec![1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]),
            expected_compressed: false, // RLE already compresses well, LZ4 might not help much
            min_compression_ratio: 1.0,
        };

        // For 32-bit RLE, the compression strategy should automatically wrap it
        // Let's directly test the compressor
        let compressor = GeneralMiniBlockCompressor::new(
            Box::new(RleEncoder::new()),
            CompressionConfig {
                scheme: CompressionScheme::Lz4,
                level: None,
            },
        );

        let (_compressed, encoding) = compressor
            .compress(miniblock_context(), test_32.data)
            .unwrap();

        // Verify the encoding structure
        match &encoding.compression {
            Some(Compression::General(cm)) => {
                // Check inner encoding is RLE
                match &cm.values.as_ref().unwrap().compression {
                    Some(Compression::Rle(rle)) => {
                        let Compression::Flat(values) =
                            rle.values.as_ref().unwrap().compression.as_ref().unwrap()
                        else {
                            panic!("Expected flat for RLE values")
                        };
                        let Compression::Flat(run_lengths) = rle
                            .run_lengths
                            .as_ref()
                            .unwrap()
                            .compression
                            .as_ref()
                            .unwrap()
                        else {
                            panic!("Expected flat for RLE run lengths")
                        };
                        assert_eq!(values.bits_per_value, 32);
                        assert_eq!(run_lengths.bits_per_value, 8);
                    }
                    _ => panic!("Expected RLE as inner encoding"),
                }
                // Check compression is LZ4
                assert_eq!(
                    cm.compression.as_ref().unwrap().scheme(),
                    metadata::CompressionScheme::CompressionAlgorithmLz4
                );
            }
            Some(Compression::Rle(_)) => {
                // Also acceptable if compression didn't help
            }
            _ => panic!("Expected GeneralMiniBlock or Rle encoding"),
        }

        // Test case 2: 64-bit RLE data
        let values_64: Vec<i64> = vec![100i64; 50]
            .into_iter()
            .chain(vec![200i64; 50])
            .chain(vec![300i64; 50])
            .collect();
        let array_64 = arrow_array::Int64Array::from(values_64);
        let block_64 = DataBlock::from_array(array_64);

        let compressor_64 = GeneralMiniBlockCompressor::new(
            Box::new(RleEncoder::new()),
            CompressionConfig {
                scheme: CompressionScheme::Lz4,
                level: None,
            },
        );

        let (_compressed_64, encoding_64) = compressor_64
            .compress(miniblock_context(), block_64)
            .unwrap();

        // Verify the encoding structure for 64-bit
        match &encoding_64.compression {
            Some(Compression::General(cm)) => {
                // Check inner encoding is RLE
                match &cm.values.as_ref().unwrap().compression {
                    Some(Compression::Rle(rle)) => {
                        let Compression::Flat(values) =
                            rle.values.as_ref().unwrap().compression.as_ref().unwrap()
                        else {
                            panic!("Expected flat for RLE values")
                        };
                        let Compression::Flat(run_lengths) = rle
                            .run_lengths
                            .as_ref()
                            .unwrap()
                            .compression
                            .as_ref()
                            .unwrap()
                        else {
                            panic!("Expected flat for RLE run lengths")
                        };
                        assert_eq!(values.bits_per_value, 64);
                        assert_eq!(run_lengths.bits_per_value, 8);
                    }
                    _ => panic!("Expected RLE as inner encoding for 64-bit"),
                }
                // Check compression is LZ4
                assert_eq!(
                    cm.compression.as_ref().unwrap().scheme(),
                    metadata::CompressionScheme::CompressionAlgorithmLz4
                );
            }
            Some(Compression::Rle(_)) => {
                // Also acceptable if compression didn't help
            }
            _ => panic!("Expected GeneralMiniBlock or Rle encoding for 64-bit"),
        }
    }

    #[test]
    fn test_compressed_mini_block_empty_data() {
        let empty_array = Int32Array::from(vec![] as Vec<i32>);
        let empty_block = DataBlock::from_array(empty_array);

        let compressor = GeneralMiniBlockCompressor::new(
            Box::new(ValueEncoder {}),
            CompressionConfig {
                scheme: CompressionScheme::Lz4,
                level: None,
            },
        );

        let result = compressor.compress(miniblock_context(), empty_block);
        match result {
            Ok((compressed, _)) => {
                assert_eq!(compressed.num_values, 0);
            }
            Err(_) => {
                // Empty data might not be supported by ValueEncoder
            }
        }
    }

    #[derive(Debug)]
    struct FailingBufferCompressor {
        config: CompressionConfig,
    }

    impl BufferCompressor for FailingBufferCompressor {
        fn compress(&self, _input_buf: &[u8], _output_buf: &mut Vec<u8>) -> Result<()> {
            Err(Error::internal("injected compression failure"))
        }

        fn decompress(&self, _input_buf: &[u8], _output_buf: &mut Vec<u8>) -> Result<()> {
            Err(Error::internal("injected decompression failure"))
        }

        fn config(&self) -> CompressionConfig {
            self.config
        }
    }

    #[rstest::rstest]
    #[case::zstd_large(CompressionScheme::Zstd, true, false)]
    #[case::zstd_large_nulls(CompressionScheme::Zstd, true, true)]
    #[case::zstd_small(CompressionScheme::Zstd, false, false)]
    #[case::lz4_large(CompressionScheme::Lz4, true, false)]
    #[case::lz4_large_nulls(CompressionScheme::Lz4, true, true)]
    #[case::lz4_small(CompressionScheme::Lz4, false, true)]
    #[test_log::test(tokio::test)]
    async fn test_fixed_width_per_value_parallel_matches_sequential(
        #[case] scheme: CompressionScheme,
        #[case] above_threshold: bool,
        #[case] has_child_nulls: bool,
    ) {
        let dim = 2048usize;
        // 1152 * 2048 * 4 = 9 MiB (> PARALLEL_MIN_BYTES); 16 rows = 128 KiB (< PARALLEL_MIN_BYTES).
        let rows = if above_threshold { 1152 } else { 16 };
        let values = (0..rows * dim)
            .map(|i| ((i % 257) * 13 + (i / dim)) as u32)
            .collect::<Vec<_>>();
        let child_nulls =
            has_child_nulls.then(|| NullBuffer::from_iter((0..rows * dim).map(|i| (i % 19) != 0)));
        let child: ArrayRef = Arc::new(UInt32Array::new(values.into(), child_nulls));
        let array: ArrayRef = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::UInt32, has_child_nulls)),
            dim as i32,
            child,
            None,
        ));
        let data = DataBlock::from_array(array.clone());
        let compression = CompressionConfig::new(scheme, None);
        let compressor = Arc::new(FixedWidthGeneralPerValueCompressor::new(compression));

        let (seq_block, seq_encoding) = compressor.compress(data.clone()).unwrap();
        let (async_block, async_encoding) = compressor
            .compress_with_validity_async(data, None)
            .await
            .unwrap();

        assert_eq!(seq_encoding, async_encoding);
        let (PerValueDataBlock::Variable(seq_var), PerValueDataBlock::Variable(async_var)) =
            (seq_block, async_block)
        else {
            panic!("expected variable-width compressed rows");
        };
        assert_eq!(seq_var.bits_per_offset, async_var.bits_per_offset);
        assert_eq!(seq_var.num_values, async_var.num_values);
        assert_eq!(seq_var.data.as_ref(), async_var.data.as_ref());
        assert_eq!(seq_var.offsets.as_ref(), async_var.offsets.as_ref());

        let decoder = DefaultDecompressionStrategy::default()
            .create_variable_per_value_decompressor(&async_encoding)
            .unwrap();
        let decoded = decoder.decompress(async_var).unwrap();
        assert_eq!(
            decoded.into_arrow(array.data_type().clone(), true).unwrap(),
            array.to_data()
        );
    }

    #[rstest::rstest]
    #[case::zstd_compressible(CompressionScheme::Zstd, true)]
    #[case::lz4_compressible(CompressionScheme::Lz4, true)]
    #[case::lz4_incompressible(CompressionScheme::Lz4, false)]
    #[test_log::test(tokio::test)]
    async fn test_general_miniblock_parallel_matches_sequential(
        #[case] scheme: CompressionScheme,
        #[case] compressible: bool,
    ) {
        // 2,359,296 f32 values = 9 MiB (> PARALLEL_MIN_BYTES) across 2,304 4 KiB chunks.
        let num_values = 2304 * 1024usize;
        let values: Vec<f32> = if compressible {
            (0..num_values)
                .map(|i| 1.0 + ((i % 64) as f32) * 0.001)
                .collect()
        } else {
            let mut state = 0x1234_5678_9abc_def0_u64;
            (0..num_values)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    f32::from_bits(state as u32)
                })
                .collect()
        };
        let array: ArrayRef = Arc::new(Float32Array::from(values));
        let data = DataBlock::from_array(array.clone());
        let compression = CompressionConfig::new(scheme, None);
        let compressor = Arc::new(GeneralMiniBlockCompressor::new(
            Box::new(ByteStreamSplitEncoder::new(32)),
            compression,
        ));
        assert!(compressor.prefers_async(&data));
        let small = DataBlock::from_array(Float32Array::from(vec![1.0_f32; 1024]));
        assert!(!compressor.prefers_async(&small));

        let (seq_compressed, seq_encoding) = compressor
            .compress(miniblock_context(), data.clone())
            .unwrap();
        let (async_compressed, async_encoding) = compressor
            .clone()
            .compress_async(miniblock_context(), data)
            .await
            .unwrap();

        assert_eq!(seq_encoding, async_encoding);
        assert_eq!(
            matches!(async_encoding.compression, Some(Compression::General(_))),
            compressible
        );
        assert_eq!(seq_compressed.num_values, async_compressed.num_values);
        assert_eq!(seq_compressed.data.len(), async_compressed.data.len());
        for (a, b) in seq_compressed.data.iter().zip(&async_compressed.data) {
            assert_eq!(a.as_ref(), b.as_ref());
        }
        assert_eq!(seq_compressed.chunks.len(), async_compressed.chunks.len());
        for (a, b) in seq_compressed.chunks.iter().zip(&async_compressed.chunks) {
            assert_eq!(a.buffer_sizes, b.buffer_sizes);
            assert_eq!(a.log_num_values, b.log_num_values);
        }

        let strategy = DefaultDecompressionStrategy::default();
        let decoder = strategy
            .create_miniblock_decompressor(&async_encoding, &strategy)
            .unwrap();
        let mut byte_offset = 0usize;
        let mut val_offset = 0u64;
        for chunk in &async_compressed.chunks {
            let chunk_vals = chunk.num_values(val_offset, async_compressed.num_values);
            let size = chunk.buffer_sizes[0] as usize;
            let slice = async_compressed.data[0].slice_with_length(byte_offset, size);
            let decoded = decoder.decompress(vec![slice], chunk_vals).unwrap();
            assert_eq!(
                decoded.into_arrow(DataType::Float32, true).unwrap(),
                array
                    .slice(val_offset as usize, chunk_vals as usize)
                    .to_data()
            );
            byte_offset += size;
            val_offset += chunk_vals;
        }
        assert_eq!(val_offset, async_compressed.num_values);
    }

    #[test_log::test(tokio::test)]
    async fn test_parallel_general_compressors_release_guard_on_error() {
        let failing: Arc<dyn BufferCompressor> = Arc::new(FailingBufferCompressor {
            config: CompressionConfig::new(CompressionScheme::Lz4, None),
        });
        let cpus = get_num_compute_intensive_cpus();
        let iterations = cpus + 2;

        // 1. FixedWidthGeneralPerValueCompressor error path over > PARALLEL_MIN_BYTES.
        let raw = LanceBuffer::from(vec![42u8; PARALLEL_MIN_BYTES]);
        let rows = (PARALLEL_MIN_BYTES / 8192) as u64;
        for _ in 0..iterations {
            let block = FixedWidthDataBlock {
                data: raw.clone(),
                bits_per_value: 8192 * 8,
                num_values: rows,
                block_info: BlockInfo::new(),
            };
            let err =
                FixedWidthGeneralPerValueCompressor::compress_rows_async(block, failing.clone())
                    .await
                    .unwrap_err();
            assert!(matches!(err, Error::Internal { .. }));
            assert!(err.to_string().contains("injected compression failure"));
        }

        // 2. GeneralMiniBlockCompressor error path over > PARALLEL_MIN_BYTES.
        let chunk_size = 8192u32;
        let num_chunks = PARALLEL_MIN_BYTES / chunk_size as usize;
        let chunks = (0..num_chunks)
            .map(|i| MiniBlockChunk {
                buffer_sizes: vec![chunk_size],
                log_num_values: if i + 1 == num_chunks { 0 } else { 11 },
            })
            .collect::<Vec<_>>();
        for _ in 0..iterations {
            let inner = MiniBlockCompressed {
                data: vec![raw.clone()],
                chunks: chunks
                    .iter()
                    .map(|c| MiniBlockChunk {
                        buffer_sizes: c.buffer_sizes.clone(),
                        log_num_values: c.log_num_values,
                    })
                    .collect(),
                num_values: num_chunks as u64 * 2048,
            };
            let err = GeneralMiniBlockCompressor::compress_inner_with_compressor_async(
                inner,
                EncodingUtils::flat(32, None),
                CompressionConfig::new(CompressionScheme::Lz4, None),
                failing.clone(),
            )
            .await
            .unwrap_err();
            assert!(matches!(err, Error::Internal { .. }));
            assert!(err.to_string().contains("injected compression failure"));
        }

        // If any failing call leaked LargePagesInFlight, the counter would now exceed `cpus`.
        if cpus >= 2 {
            let probe = LargePagesInFlight::enter(PARALLEL_MIN_BYTES);
            assert!(
                probe.parallelism(PARALLEL_MIN_BYTES * 2) > 1,
                "LARGE_PAGES_IN_FLIGHT leaked across failed async compressions"
            );
        }
    }
}
