// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_schema::DataType;
use bytes::Bytes;
use futures::{FutureExt, future::BoxFuture};
use log::trace;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use crate::array_encoding::v20_budget::{
    Lz4CacheHandle, Lz4DecodedCache, V20BudgetConfig, V20CodecMemoryPool, ZstdCursorHandle,
    ZstdStreamCursor, decompress_lz4_ranges_with_cache, decompress_zstd_ranges_with_cursor,
};
use crate::buffer::LanceBuffer;
use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
use crate::encodings::physical::block::{
    CompressionConfig, CompressionScheme, GeneralBufferCompressor,
};
use crate::encodings::physical::value::ValueEncoder;
use crate::format::ProtobufUtils;
use crate::{
    EncodingsIo,
    decoder::{PageScheduler, PrimitivePageDecoder},
    encoder::{ArrayEncoder, EncodedArray},
};

use lance_core::{Error, Result};

/// Scheduler for a simple encoding where buffers of fixed-size items are stored as-is on disk
#[derive(Clone)]
pub struct ValuePageScheduler {
    // TODO: do we really support values greater than 2^32 bytes per value?
    // I think we want to, in theory, but will need to test this case.
    bytes_per_value: u64,
    buffer_offset: u64,
    buffer_size: u64,
    compression_config: CompressionConfig,
    v20_budget: Option<V20BudgetConfig>,
    codec_pool: Option<Arc<V20CodecMemoryPool>>,
    zstd_cursor: Option<Arc<tokio::sync::Mutex<Option<ZstdStreamCursor>>>>,
    lz4_cache: Option<Arc<tokio::sync::Mutex<Option<Lz4DecodedCache>>>>,
}

impl std::fmt::Debug for ValuePageScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("ValuePageScheduler");
        s.field("bytes_per_value", &self.bytes_per_value)
            .field("buffer_offset", &self.buffer_offset)
            .field("buffer_size", &self.buffer_size)
            .field("compression_config", &self.compression_config);
        if let Some(budget) = &self.v20_budget {
            s.field("v20_budget", budget);
        }
        s.finish()
    }
}

impl ValuePageScheduler {
    pub fn new(
        bytes_per_value: u64,
        buffer_offset: u64,
        buffer_size: u64,
        compression_config: CompressionConfig,
    ) -> Self {
        Self {
            bytes_per_value,
            buffer_offset,
            buffer_size,
            compression_config,
            v20_budget: None,
            codec_pool: None,
            zstd_cursor: None,
            lz4_cache: None,
        }
    }

    pub(crate) fn with_v20_budget(
        mut self,
        v20_budget: Option<V20BudgetConfig>,
        codec_pool: Option<Arc<V20CodecMemoryPool>>,
    ) -> Self {
        self.zstd_cursor =
            if v20_budget.is_some() && self.compression_config.scheme == CompressionScheme::Zstd {
                Some(Arc::new(tokio::sync::Mutex::new(None)))
            } else {
                None
            };
        self.lz4_cache =
            if v20_budget.is_some() && self.compression_config.scheme == CompressionScheme::Lz4 {
                Some(Arc::new(tokio::sync::Mutex::new(None)))
            } else {
                None
            };
        self.v20_budget = v20_budget;
        self.codec_pool = codec_pool;
        self
    }

    pub(crate) fn lz4_cache_handle(&self) -> Option<Lz4CacheHandle> {
        self.lz4_cache.as_ref().map(Arc::downgrade)
    }

    pub(crate) fn zstd_cursor_handle(&self) -> Option<ZstdCursorHandle> {
        self.zstd_cursor.as_ref().map(Arc::downgrade)
    }
}

impl PageScheduler for ValuePageScheduler {
    fn schedule_ranges(
        &self,
        ranges: &[std::ops::Range<u64>],
        scheduler: &Arc<dyn EncodingsIo>,
        top_level_row: u64,
    ) -> BoxFuture<'static, Result<Box<dyn PrimitivePageDecoder>>> {
        let bytes_per_value = self.bytes_per_value;
        let compression_config = self.compression_config;

        if let Some(budget) = self.v20_budget
            && matches!(
                compression_config.scheme,
                CompressionScheme::Zstd | CompressionScheme::Lz4
            )
        {
            let range_offsets: Vec<Range<usize>> = ranges
                .iter()
                .map(|range| {
                    let start = (range.start * bytes_per_value) as usize;
                    let end = (range.end * bytes_per_value) as usize;
                    start..end
                })
                .collect();
            let buffer_offset = self.buffer_offset;
            let buffer_size = self.buffer_size;
            let io = scheduler.clone();
            let zstd_cursor = self.zstd_cursor.clone();
            let lz4_cache = self.lz4_cache.clone();
            let codec_pool = self.codec_pool.clone();
            return async move {
                let data = match compression_config.scheme {
                    CompressionScheme::Zstd => {
                        if let Some(cursor_mutex) = zstd_cursor {
                            let cursor_weak = Arc::downgrade(&cursor_mutex);
                            let mut guard = cursor_mutex.lock().await;
                            decompress_zstd_ranges_with_cursor(
                                &mut guard,
                                buffer_offset,
                                buffer_size,
                                &range_offsets,
                                &io,
                                top_level_row,
                                budget,
                                codec_pool.as_ref(),
                                Some(cursor_weak),
                            )
                            .await?
                        } else {
                            let mut one_shot = None;
                            decompress_zstd_ranges_with_cursor(
                                &mut one_shot,
                                buffer_offset,
                                buffer_size,
                                &range_offsets,
                                &io,
                                top_level_row,
                                budget,
                                codec_pool.as_ref(),
                                None,
                            )
                            .await?
                        }
                    }
                    CompressionScheme::Lz4 => {
                        if let Some(cache_mutex) = lz4_cache {
                            let cache_weak = Arc::downgrade(&cache_mutex);
                            let mut guard = cache_mutex.lock().await;
                            decompress_lz4_ranges_with_cache(
                                Some(&mut *guard),
                                Some(cache_weak),
                                buffer_offset,
                                buffer_size,
                                &range_offsets,
                                &io,
                                top_level_row,
                                budget,
                                codec_pool.as_ref(),
                            )
                            .await?
                        } else {
                            decompress_lz4_ranges_with_cache(
                                None,
                                None,
                                buffer_offset,
                                buffer_size,
                                &range_offsets,
                                &io,
                                top_level_row,
                                budget,
                                codec_pool.as_ref(),
                            )
                            .await?
                        }
                    }
                    _ => unreachable!(),
                };
                Ok(Box::new(ValuePageDecoder {
                    bytes_per_value,
                    data,
                    uncompressed_data: Arc::new(Mutex::new(None)),
                    // Already decompressed and sliced to the exact requested ranges.
                    uncompressed_range_offsets: Vec::new(),
                    compression_config,
                }) as Box<dyn PrimitivePageDecoder>)
            }
            .boxed();
        }

        let (mut min, mut max) = (u64::MAX, 0);
        let byte_ranges = if self.compression_config.scheme == CompressionScheme::None {
            ranges
                .iter()
                .map(|range| {
                    let start = self.buffer_offset + (range.start * self.bytes_per_value);
                    let end = self.buffer_offset + (range.end * self.bytes_per_value);
                    min = min.min(start);
                    max = max.max(end);
                    start..end
                })
                .collect::<Vec<_>>()
        } else {
            min = self.buffer_offset;
            max = self.buffer_offset + self.buffer_size;
            // for compressed page, the ranges are always the entire page,
            // and it is guaranteed that only one range is passed
            vec![Range {
                start: min,
                end: max,
            }]
        };

        trace!(
            "Scheduling I/O for {} ranges spread across byte range {}..{}",
            byte_ranges.len(),
            min,
            max
        );
        let bytes = scheduler.submit_request(byte_ranges, top_level_row);

        let range_offsets = if self.compression_config.scheme != CompressionScheme::None {
            ranges
                .iter()
                .map(|range| {
                    let start = (range.start * bytes_per_value) as usize;
                    let end = (range.end * bytes_per_value) as usize;
                    start..end
                })
                .collect::<Vec<_>>()
        } else {
            vec![]
        };

        async move {
            let bytes = bytes.await?;

            Ok(Box::new(ValuePageDecoder {
                bytes_per_value,
                data: bytes,
                uncompressed_data: Arc::new(Mutex::new(None)),
                uncompressed_range_offsets: range_offsets,
                compression_config,
            }) as Box<dyn PrimitivePageDecoder>)
        }
        .boxed()
    }
}

struct ValuePageDecoder {
    bytes_per_value: u64,
    data: Vec<Bytes>,
    uncompressed_data: Arc<Mutex<Option<Vec<Bytes>>>>,
    uncompressed_range_offsets: Vec<std::ops::Range<usize>>,
    compression_config: CompressionConfig,
}

impl ValuePageDecoder {
    fn decompress(&self) -> Result<Vec<Bytes>> {
        // for compressed page, it is guaranteed that only one range is passed
        let buffer_compressor = GeneralBufferCompressor::get_compressor(self.compression_config)?;
        let mut uncompressed_bytes: Vec<u8> = Vec::new();
        buffer_compressor.decompress(&self.data[0], &mut uncompressed_bytes)?;

        let total_requested = self
            .uncompressed_range_offsets
            .iter()
            .fold(0usize, |acc, r| {
                acc.saturating_add(r.end.saturating_sub(r.start))
            });
        let mut bytes_in_ranges: Vec<Bytes> =
            Vec::with_capacity(self.uncompressed_range_offsets.len());
        if total_requested.saturating_mul(2) >= uncompressed_bytes.len() {
            let uncompressed = Bytes::from(uncompressed_bytes);
            for range in &self.uncompressed_range_offsets {
                bytes_in_ranges.push(uncompressed.slice(range.start..range.end));
            }
        } else {
            for range in &self.uncompressed_range_offsets {
                bytes_in_ranges.push(Bytes::copy_from_slice(
                    &uncompressed_bytes[range.start..range.end],
                ));
            }
        }
        Ok(bytes_in_ranges)
    }

    fn get_uncompressed_bytes(&self) -> Result<Arc<Mutex<Option<Vec<Bytes>>>>> {
        let mut uncompressed_bytes = self.uncompressed_data.lock().unwrap();
        if uncompressed_bytes.is_none() {
            *uncompressed_bytes = Some(self.decompress()?);
        }
        Ok(Arc::clone(&self.uncompressed_data))
    }

    fn is_compressed(&self) -> bool {
        !self.uncompressed_range_offsets.is_empty()
    }

    fn decode_buffers<'a>(
        &'a self,
        buffers: impl IntoIterator<Item = &'a Bytes>,
        mut bytes_to_skip: u64,
        mut bytes_to_take: u64,
    ) -> LanceBuffer {
        let mut dest: Option<Vec<u8>> = None;

        for buf in buffers.into_iter() {
            let buf_len = buf.len() as u64;
            if bytes_to_skip > buf_len {
                bytes_to_skip -= buf_len;
            } else {
                let bytes_to_take_here = (buf_len - bytes_to_skip).min(bytes_to_take);
                bytes_to_take -= bytes_to_take_here;
                let start = bytes_to_skip as usize;
                let end = start + bytes_to_take_here as usize;
                let slice = buf.slice(start..end);
                match (&mut dest, bytes_to_take) {
                    (None, 0) => {
                        // The entire request is contained in one buffer so we can maybe zero-copy
                        // if the slice is aligned properly
                        return LanceBuffer::from_bytes(slice, self.bytes_per_value);
                    }
                    (None, _) => {
                        dest.replace(Vec::with_capacity(bytes_to_take as usize));
                    }
                    _ => {}
                }
                dest.as_mut().unwrap().extend_from_slice(&slice);
                bytes_to_skip = 0;
            }
        }
        LanceBuffer::from(dest.unwrap_or_default())
    }
}

impl PrimitivePageDecoder for ValuePageDecoder {
    fn decode(&self, rows_to_skip: u64, num_rows: u64) -> Result<DataBlock> {
        let bytes_to_skip = rows_to_skip * self.bytes_per_value;
        let bytes_to_take = num_rows * self.bytes_per_value;

        let data_buffer = if self.is_compressed() {
            let decoding_data = self.get_uncompressed_bytes()?;
            let buffers = decoding_data.lock().unwrap();
            self.decode_buffers(buffers.as_ref().unwrap(), bytes_to_skip, bytes_to_take)
        } else {
            self.decode_buffers(&self.data, bytes_to_skip, bytes_to_take)
        };
        Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            bits_per_value: self.bytes_per_value * 8,
            data: data_buffer,
            num_values: num_rows,
            block_info: BlockInfo::new(),
        }))
    }
}

impl ArrayEncoder for ValueEncoder {
    fn encode(
        &self,
        data: DataBlock,
        _data_type: &DataType,
        buffer_index: &mut u32,
    ) -> Result<EncodedArray> {
        let index = *buffer_index;
        *buffer_index += 1;

        let encoding = match &data {
            DataBlock::FixedWidth(fixed_width) => Ok(ProtobufUtils::flat_encoding(
                fixed_width.bits_per_value,
                index,
                None,
            )),
            _ => Err(Error::invalid_input_source(
                format!(
                    "Cannot encode a data block of type {} with ValueEncoder",
                    data.name()
                )
                .into(),
            )),
        }?;
        Ok(EncodedArray { data, encoding })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_payload(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (((i * 31 + 17) ^ (i >> 8) ^ (i >> 16)) & 0xff) as u8)
            .collect()
    }

    fn make_decoder(
        config: CompressionConfig,
        payload: &[u8],
        ranges: Vec<Range<usize>>,
    ) -> ValuePageDecoder {
        let compressor = GeneralBufferCompressor::get_compressor(config).unwrap();
        let mut compressed = Vec::new();
        compressor.compress(payload, &mut compressed).unwrap();
        ValuePageDecoder {
            bytes_per_value: 8,
            data: vec![Bytes::from(compressed)],
            uncompressed_data: Arc::new(Mutex::new(None)),
            uncompressed_range_offsets: ranges,
            compression_config: config,
        }
    }

    #[test]
    fn test_decompress_full_dense_sparse_lz4_and_zstd() {
        let size = 64 * 1024;
        let payload = make_payload(size);
        let full_ranges = vec![0..size];

        let chunk = size / 8;
        let dense_len = (chunk * 6) / 10;
        let dense_ranges: Vec<Range<usize>> = (0..8)
            .map(|i| {
                let start = i * chunk;
                start..(start + dense_len)
            })
            .collect();

        let half_ranges = vec![0..(size / 2)];
        let sparse_ranges = vec![1024..2048, 16384..17408, 32768..33280];

        for config in [
            CompressionConfig::new(CompressionScheme::Lz4, None),
            CompressionConfig::new(CompressionScheme::Zstd, None),
        ] {
            for ranges in [&full_ranges, &dense_ranges, &half_ranges, &sparse_ranges] {
                let decoder = make_decoder(config, &payload, ranges.clone());
                let out = decoder.decompress().unwrap();
                assert_eq!(out.len(), ranges.len());
                for (slice, range) in out.iter().zip(ranges.iter()) {
                    assert_eq!(&slice[..], &payload[range.start..range.end]);
                }
            }
        }
    }

    #[test]
    fn test_decompress_sparse_does_not_retain_full_buffer() {
        let size = 64 * 1024;
        let payload = make_payload(size);
        let config = CompressionConfig::new(CompressionScheme::Lz4, None);

        // Dense read shares the single uncompressed allocation across slices.
        let dense_ranges = vec![0..20_000, 30_000..50_000];
        let dense_out = make_decoder(config, &payload, dense_ranges)
            .decompress()
            .unwrap();
        assert!(!dense_out[0].is_unique());
        assert!(!dense_out[1].is_unique());
        let expected_ptr = dense_out[0].as_ptr().wrapping_add(30_000);
        assert_eq!(dense_out[1].as_ptr(), expected_ptr);

        // Sparse read copies each small range into independent allocations so the full buffer frees.
        let sparse_ranges = vec![0..256, 32_768..33_024];
        let sparse_out = make_decoder(config, &payload, sparse_ranges)
            .decompress()
            .unwrap();
        assert!(sparse_out[0].is_unique());
        assert!(sparse_out[1].is_unique());
        assert_eq!(&sparse_out[0][..], &payload[0..256]);
        assert_eq!(&sparse_out[1][..], &payload[32_768..33_024]);
    }
}
