// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Pcodec (pco) mini-block compression for numeric and temporal values and
//! fixed-size lists of them.
//!
//! A fixed-size list of floats is usually a small vector sampled over time
//! (a pose, a joint state, an IMU reading). Neighbouring rows are similar per
//! list position, not across positions, so each chunk is transposed to
//! item-major order before compression: all values of position 0, then all of
//! position 1, and so on. The transposed chunk is written as one pco
//! standalone file, which picks its own delta order and binning per chunk.
//!
//! ```text
//! rows (n values, d items each)      chunk payload (pco input, n * d items)
//! [a0 b0 c0]                         [a0 a1 .. an-1  b0 b1 .. bn-1  c0 ..]
//! [a1 b1 c1]          ──transpose──▶
//! ...
//! ```
//!
//! Every chunk holds a power-of-two number of rows and decodes on its own, so
//! a random take of one row decodes one chunk.

use std::fmt::Debug;

use arrow_array::ArrowPrimitiveType;
use arrow_array::types::Float16Type;
use arrow_buffer::{ArrowNativeType, Buffer, MutableBuffer};
use arrow_schema::DataType;
use lance_core::{Error, Result};
use pco::data_types::{Number, NumberType};
use pco::standalone::{DecompressorItem, FileDecompressor, simple_compress_into};
use pco::{ChunkConfig, PagingSpec};

use crate::buffer::LanceBuffer;
use crate::compression::MiniBlockDecompressor;
use crate::data::{DataBlock, FixedWidthDataBlock};
use crate::encodings::logical::primitive::miniblock::{
    MAX_MINIBLOCK_VALUES, MiniBlockChunk, MiniBlockCompressed, MiniBlockCompressionContext,
    MiniBlockCompressor,
};
use crate::encodings::physical::value::{ValueDecompressor, ValueEncoder};
use crate::format::EncodingUtils;
use crate::format::metadata::{self, CompressiveEncoding, compressive_encoding::Compression};

/// Default target for the uncompressed bytes of one chunk.
///
/// pco keeps per-chunk metadata (bins, delta order) for the whole chunk, so it
/// needs a few hundred values per list position to amortize it. On recorded
/// robot trajectories (f32 and f64 vectors of 3 to 64 items), 32 KiB chunks
/// compress within 1% of 256-row chunks per stream, while the usual 8 KiB
/// mini-block budget costs up to 7% more bytes.
const TARGET_CHUNK_BYTES: u64 = 32 * 1024;

/// The highest pco compression level; pco 1.0 does not export it.
const MAX_PCODEC_LEVEL: usize = 12;

/// Arrow's float16 is `half::f16`, the same type pco compresses natively.
type F16 = <Float16Type as ArrowPrimitiveType>::Native;

#[derive(Debug, Clone, Copy)]
enum WordKind {
    Float,
    Signed,
    Unsigned,
}

/// Compresses numeric and temporal mini-blocks with pco.
#[derive(Debug, Clone)]
pub struct PcodecMiniBlockEncoder {
    config: ChunkConfig,
    kind: WordKind,
}

impl PcodecMiniBlockEncoder {
    /// `level` is the pco compression level (0 to 12).
    pub fn try_new(level: Option<i32>) -> Result<Self> {
        let level = match level {
            None => pco::DEFAULT_COMPRESSION_LEVEL,
            Some(level) => usize::try_from(level)
                .ok()
                .filter(|level| *level <= MAX_PCODEC_LEVEL)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "pcodec compression level must be between 0 and {}, got {level}",
                        MAX_PCODEC_LEVEL
                    ))
                })?,
        };
        Ok(Self {
            config: ChunkConfig::default()
                .with_compression_level(level)
                .with_enable_8_bit(true),
            kind: WordKind::Float,
        })
    }

    pub(crate) fn with_item_type(mut self, item_type: &DataType) -> Self {
        self.kind = if item_type.is_floating() {
            WordKind::Float
        } else if item_type.is_unsigned_integer() {
            WordKind::Unsigned
        } else {
            WordKind::Signed
        };
        self
    }
}

impl MiniBlockCompressor for PcodecMiniBlockEncoder {
    fn compress(
        &self,
        context: MiniBlockCompressionContext,
        page: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        if !context.supports_large_chunk() {
            return Err(Error::invalid_input(
                "pcodec requires 32-bit mini-block chunk sizes, which Lance 2.3 provides",
            ));
        }
        let (values, data) = match page {
            DataBlock::FixedWidth(data) => (EncodingUtils::flat(data.bits_per_value, None), data),
            DataBlock::FixedSizeList(fsl) => {
                let values = ValueEncoder::fsl_to_encoding(&fsl);
                let data = fsl.try_into_flat().ok_or_else(|| {
                    Error::invalid_input("pcodec does not support fixed-size lists with null items")
                })?;
                (values, data)
            }
            other => {
                return Err(Error::invalid_input(format!(
                    "pcodec cannot compress a {} data block",
                    other.name()
                )));
            }
        };
        let shape = ValueShape::try_from_values(&values)?;
        let row_bytes = data.bits_per_value / 8;
        if data.num_values.checked_mul(row_bytes) != Some(data.data.len() as u64) {
            return Err(Error::invalid_input(format!(
                "pcodec expected {} rows of {row_bytes} bytes, got {} bytes",
                data.num_values,
                data.data.len()
            )));
        }
        let chunk_rows = context
            .fixed_width_values_per_chunk(data.num_values, 1, 1, |rows| {
                rows.saturating_mul(row_bytes)
            })?
            .unwrap_or_else(|| rows_per_chunk(row_bytes)) as usize;
        let compressed = match (self.kind, shape.bits_per_item) {
            (WordKind::Signed, 8) => compress_page::<i8>(&data, shape, chunk_rows, &self.config)?,
            (WordKind::Signed, 16) => compress_page::<i16>(&data, shape, chunk_rows, &self.config)?,
            (WordKind::Signed, 32) => compress_page::<i32>(&data, shape, chunk_rows, &self.config)?,
            (WordKind::Signed, 64 | 128 | 256) => {
                compress_page::<i64>(&data, shape, chunk_rows, &self.config)?
            }
            (WordKind::Unsigned, 8) => compress_page::<u8>(&data, shape, chunk_rows, &self.config)?,
            (WordKind::Unsigned, 16) => {
                compress_page::<u16>(&data, shape, chunk_rows, &self.config)?
            }
            (WordKind::Unsigned, 32) => {
                compress_page::<u32>(&data, shape, chunk_rows, &self.config)?
            }
            (WordKind::Unsigned, 64) => {
                compress_page::<u64>(&data, shape, chunk_rows, &self.config)?
            }
            (WordKind::Float, 16) => compress_page::<F16>(&data, shape, chunk_rows, &self.config)?,
            (WordKind::Float, 32) => compress_page::<f32>(&data, shape, chunk_rows, &self.config)?,
            (WordKind::Float, 64) => compress_page::<f64>(&data, shape, chunk_rows, &self.config)?,
            (kind, bits) => {
                return Err(Error::invalid_input(format!(
                    "Invalid pcodec {kind:?} item width {bits}"
                )));
            }
        };
        Ok((compressed, EncodingUtils::pcodec(values)))
    }
}

/// Number of rows per chunk: the largest power of two whose uncompressed size
/// fits [`TARGET_CHUNK_BYTES`] and that does not exceed
/// [`MAX_MINIBLOCK_VALUES`], but never fewer than two rows. A non-final chunk
/// cannot hold one row because `log_num_values == 0` marks the final chunk.
fn rows_per_chunk(bytes_per_row: u64) -> u64 {
    let mut rows = 2;
    while rows * 2 <= TARGET_CHUNK_BYTES / bytes_per_row && rows * 2 <= *MAX_MINIBLOCK_VALUES {
        rows *= 2;
    }
    rows
}

fn compress_page<T: Number + ArrowNativeType>(
    data: &FixedWidthDataBlock,
    shape: ValueShape,
    chunk_rows: usize,
    config: &ChunkConfig,
) -> Result<MiniBlockCompressed> {
    let dimension = shape.words_per_row;
    let items = data.data.borrow_to_typed_slice::<T>();
    let items = items.as_ref();
    let num_rows = data.num_values as usize;
    debug_assert_eq!(items.len(), num_rows * dimension);

    let mut output = Vec::with_capacity(size_of_val(items) / 2);
    let mut chunks = Vec::with_capacity(num_rows.div_ceil(chunk_rows));
    let mut transposed = Vec::new();
    for (chunk_idx, row_items) in items.chunks(chunk_rows * dimension).enumerate() {
        let rows = row_items.len() / dimension;
        let chunk_items = if dimension == 1 {
            row_items
        } else {
            transposed.clear();
            transposed.reserve(row_items.len());
            for item in 0..dimension {
                transposed.extend(row_items.iter().skip(item).step_by(dimension));
            }
            transposed.as_slice()
        };
        // Keep each signed 64-bit decimal limb in its own pco chunk so that
        // sign extension in the upper limbs does not affect the lower bins.
        let limb_config;
        let config = if shape.bits_per_item > 64 {
            limb_config = config
                .clone()
                .with_paging_spec(PagingSpec::EqualPagesUpTo(rows));
            &limb_config
        } else {
            config
        };
        let start = output.len();
        output = simple_compress_into(chunk_items, config, output)
            .map_err(|err| Error::invalid_input(format!("pcodec compression failed: {err}")))?;
        let size = u32::try_from(output.len() - start).map_err(|_| {
            Error::invalid_input(format!(
                "pcodec chunk {chunk_idx} is {} bytes, which exceeds the mini-block chunk limit",
                output.len() - start
            ))
        })?;
        let is_last = (chunk_idx + 1) * chunk_rows >= num_rows;
        chunks.push(MiniBlockChunk {
            buffer_sizes: vec![size],
            // The last chunk's row count is implied by the page row count.
            log_num_values: if is_last { 0 } else { rows.ilog2() as u8 },
        });
    }
    Ok(MiniBlockCompressed {
        data: vec![LanceBuffer::from(output)],
        chunks,
        num_values: data.num_values,
    })
}

/// The item width and list dimension described by a pcodec `values` encoding.
#[derive(Debug, Clone, Copy)]
struct ValueShape {
    bits_per_item: u64,
    /// List positions per row, counting each 64-bit decimal limb separately.
    words_per_row: usize,
}

impl ValueShape {
    fn try_from_values(values: &CompressiveEncoding) -> Result<Self> {
        let mut dimension = 1_usize;
        let mut encoding = values;
        loop {
            match encoding.compression.as_ref() {
                Some(Compression::Flat(flat)) => {
                    if !matches!(flat.bits_per_value, 8 | 16 | 32 | 64 | 128 | 256)
                        || flat.data.is_some()
                    {
                        return Err(Error::invalid_input(format!(
                            "pcodec requires plain 8, 16, 32, 64, 128 or 256-bit Flat items, got {} bits{}",
                            flat.bits_per_value,
                            if flat.data.is_some() {
                                " with buffer compression"
                            } else {
                                ""
                            }
                        )));
                    }
                    return Ok(Self {
                        bits_per_item: flat.bits_per_value,
                        words_per_row: dimension
                            .checked_mul((flat.bits_per_value / 64).max(1) as usize)
                            .ok_or_else(|| {
                                Error::invalid_input("pcodec word count per row overflows")
                            })?,
                    });
                }
                Some(Compression::FixedSizeList(fsl)) => {
                    if fsl.has_validity {
                        return Err(Error::invalid_input(
                            "pcodec does not support fixed-size lists with item validity",
                        ));
                    }
                    dimension = usize::try_from(fsl.items_per_value)
                        .ok()
                        .filter(|dim| *dim > 0)
                        .and_then(|dim| dimension.checked_mul(dim))
                        .ok_or_else(|| {
                            Error::invalid_input(format!(
                                "pcodec fixed-size list has invalid dimension {}",
                                fsl.items_per_value
                            ))
                        })?;
                    encoding = fsl.values.as_deref().ok_or_else(|| {
                        Error::invalid_input("pcodec fixed-size list is missing its values")
                    })?;
                }
                other => {
                    return Err(Error::invalid_input(format!(
                        "pcodec values must be Flat or FixedSizeList, got {other:?}"
                    )));
                }
            }
        }
    }
}

/// Decompresses pcodec mini-block chunks back into their Flat or FixedSizeList layout.
#[derive(Debug)]
pub struct PcodecMiniBlockDecompressor {
    shape: ValueShape,
    /// Rebuilds the fixed-size-list layers from the row-major items.
    values: ValueDecompressor,
}

impl PcodecMiniBlockDecompressor {
    pub fn from_description(description: &metadata::Pcodec) -> Result<Self> {
        let values = description
            .values
            .as_deref()
            .ok_or_else(|| Error::invalid_input("pcodec encoding is missing its values"))?;
        let shape = ValueShape::try_from_values(values)?;
        let values = match values.compression.as_ref() {
            Some(Compression::Flat(flat)) => ValueDecompressor::from_flat(flat),
            Some(Compression::FixedSizeList(fsl)) => ValueDecompressor::from_fsl(fsl)?,
            _ => unreachable!("ValueShape only accepts Flat and FixedSizeList values"),
        };
        Ok(Self { shape, values })
    }

    fn decompress_items<T: Number + ArrowNativeType>(
        &self,
        header: &FileDecompressor,
        mut src: &[u8],
        num_values: u64,
    ) -> Result<LanceBuffer> {
        let dimension = self.shape.words_per_row;
        let num_items = usize::try_from(num_values)
            .ok()
            .and_then(|rows| rows.checked_mul(dimension))
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "pcodec chunk of {num_values} values with dimension {dimension} overflows"
                ))
            })?;
        let corrupt = |err: pco::errors::PcoError| {
            Error::corrupt_file_named(
                "pcodec chunk",
                format!("pcodec decompression failed: {err}"),
            )
        };
        // Grow only as pco chunks arrive. A corrupt list dimension must not
        // cause an allocation for the entire declared output up front.
        let mut items = Vec::new();
        loop {
            match header.chunk_decompressor::<T, _>(src).map_err(corrupt)? {
                DecompressorItem::Chunk(mut chunk) => {
                    if chunk.n() > num_items - items.len() {
                        return Err(Error::corrupt_file_named(
                            "pcodec chunk",
                            format!("pcodec decoded more words than expected {num_items}"),
                        ));
                    }
                    let start = items.len();
                    items.resize(start + chunk.n(), T::default());
                    chunk.read(&mut items[start..]).map_err(corrupt)?;
                    src = chunk.into_src();
                }
                DecompressorItem::EndOfData(rest) => {
                    if items.len() != num_items || !rest.is_empty() {
                        return Err(Error::corrupt_file_named(
                            "pcodec chunk",
                            format!(
                                "pcodec decoded {} words, expected {num_items}, trailing bytes: {}",
                                items.len(),
                                rest.len()
                            ),
                        ));
                    }
                    break;
                }
            }
        }
        if dimension == 1 || num_items == 0 {
            return Ok(LanceBuffer::reinterpret_vec(items));
        }
        let rows = num_items / dimension;
        // Arrow decimals can require stricter alignment than their i64 limbs.
        let mut output = MutableBuffer::from_len_zeroed(size_of_val(items.as_slice()));
        let row_major = output.typed_data_mut::<T>();
        for (item, column) in items.chunks_exact(rows).enumerate() {
            for (row, value) in column.iter().enumerate() {
                row_major[row * dimension + item] = *value;
            }
        }
        Ok(LanceBuffer::from(Buffer::from(output)))
    }
}

impl MiniBlockDecompressor for PcodecMiniBlockDecompressor {
    fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let [compressed] = data.as_slice() else {
            return Err(Error::invalid_input(format!(
                "pcodec mini-block has {} buffers, expected 1",
                data.len()
            )));
        };
        let (header, src) = FileDecompressor::new(compressed.as_ref())
            .map_err(|err| Error::corrupt_file_named("pcodec chunk", err.to_string()))?;
        let items = match (self.shape.bits_per_item, header.uniform_type()) {
            (8, Some(NumberType::I8)) => self.decompress_items::<i8>(&header, src, num_values)?,
            (16, Some(NumberType::I16)) => {
                self.decompress_items::<i16>(&header, src, num_values)?
            }
            (32, Some(NumberType::I32)) => {
                self.decompress_items::<i32>(&header, src, num_values)?
            }
            (64 | 128 | 256, Some(NumberType::I64)) => {
                self.decompress_items::<i64>(&header, src, num_values)?
            }
            (8, Some(NumberType::U8)) => self.decompress_items::<u8>(&header, src, num_values)?,
            (16, Some(NumberType::U16)) => {
                self.decompress_items::<u16>(&header, src, num_values)?
            }
            (32, Some(NumberType::U32)) => {
                self.decompress_items::<u32>(&header, src, num_values)?
            }
            (64, Some(NumberType::U64)) => {
                self.decompress_items::<u64>(&header, src, num_values)?
            }
            (16, Some(NumberType::F16)) => {
                self.decompress_items::<F16>(&header, src, num_values)?
            }
            (32, Some(NumberType::F32)) => {
                self.decompress_items::<f32>(&header, src, num_values)?
            }
            (64, Some(NumberType::F64)) => {
                self.decompress_items::<f64>(&header, src, num_values)?
            }
            (bits, kind) => {
                return Err(Error::corrupt_file_named(
                    "pcodec chunk",
                    format!("Invalid pcodec number type {kind:?} for {bits}-bit items"),
                ));
            }
        };
        MiniBlockDecompressor::decompress(&self.values, vec![items], num_values)
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        num_values
            .checked_mul(self.shape.words_per_row as u64)?
            .checked_mul(self.shape.bits_per_item.min(64) / 8)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::{Field as ArrowField, TimeUnit};
    use lance_core::datatypes::Field;
    use rstest::rstest;

    use super::*;
    use crate::compression::try_pcodec_miniblock;
    use crate::compression_config::CompressionFieldParams;
    use crate::data::{BlockInfo, FixedSizeListBlock};

    /// Smooth values per list position plus NaN payloads, signed zeros,
    /// infinities and subnormals, as little-endian bytes.
    fn sample_bytes(bits_per_item: u64, num_items: usize) -> Vec<u8> {
        let special = [
            f64::from_bits(0x7ff8_dead_beef_0001),
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE / 4.0,
        ];
        let values = (0..num_items).map(|i| match i % 97 {
            j if j < special.len() => special[j],
            _ => (i as f64 * 0.37).sin() * 1e3,
        });
        // Narrowing an f64 NaN drops its payload, so narrow widths write their own.
        match bits_per_item {
            16 => values
                .flat_map(|v| match v.to_bits() {
                    0x7ff8_dead_beef_0001 => 0x7e5b_u16.to_le_bytes(),
                    // The f64 subnormal underflows to zero, so use the smallest f16 subnormal.
                    _ if v == f64::MIN_POSITIVE / 4.0 => 1_u16.to_le_bytes(),
                    _ => F16::from_f64(v).to_bits().to_le_bytes(),
                })
                .collect(),
            32 => values
                .flat_map(|v| match v.to_bits() {
                    0x7ff8_dead_beef_0001 => 0x7fc0_beef_u32.to_le_bytes(),
                    _ => (v as f32).to_bits().to_le_bytes(),
                })
                .collect(),
            _ => values.flat_map(|v| v.to_bits().to_le_bytes()).collect(),
        }
    }

    fn page(bits_per_item: u64, dims: &[i32], num_rows: usize) -> DataBlock {
        let dimension = dims.iter().product::<i32>() as u64;
        let mut data_type = match bits_per_item {
            16 => DataType::Float16,
            32 => DataType::Float32,
            _ => DataType::Float64,
        };
        for dim in dims.iter().rev() {
            data_type =
                DataType::FixedSizeList(Arc::new(ArrowField::new("item", data_type, true)), *dim);
        }
        let flat = FixedWidthDataBlock {
            data: LanceBuffer::from(sample_bytes(bits_per_item, num_rows * dimension as usize)),
            bits_per_value: bits_per_item * dimension,
            num_values: num_rows as u64,
            block_info: BlockInfo::new(),
        };
        FixedSizeListBlock::from_flat(flat, &data_type)
    }

    fn into_bytes(block: DataBlock) -> Vec<u8> {
        match block {
            DataBlock::FixedWidth(data) => data.data.to_vec(),
            DataBlock::FixedSizeList(fsl) => fsl.try_into_flat().unwrap().data.to_vec(),
            other => panic!("unexpected block {}", other.name()),
        }
    }

    fn compress(page: DataBlock) -> (MiniBlockCompressed, CompressiveEncoding) {
        PcodecMiniBlockEncoder::try_new(None)
            .unwrap()
            .compress(MiniBlockCompressionContext::new(0, true, true), page)
            .unwrap()
    }

    fn decompress_chunks(
        compressed: &MiniBlockCompressed,
        encoding: &CompressiveEncoding,
    ) -> Vec<u8> {
        let Some(Compression::Pcodec(description)) = encoding.compression.as_ref() else {
            panic!("expected a pcodec encoding, got {encoding:?}");
        };
        let decompressor = PcodecMiniBlockDecompressor::from_description(description).unwrap();
        let mut decoded = Vec::new();
        let (mut rows_before, mut offset) = (0, 0);
        for chunk in &compressed.chunks {
            let rows = chunk.num_values(rows_before, compressed.num_values);
            let size = chunk.buffer_sizes[0] as usize;
            let buffer = compressed.data[0].slice_with_length(offset, size);
            decoded.extend(into_bytes(
                decompressor.decompress(vec![buffer], rows).unwrap(),
            ));
            rows_before += rows;
            offset += size;
        }
        decoded
    }

    #[rstest]
    #[case::scalar_f16(16, vec![], 5000)]
    #[case::vector_f16(16, vec![6], 3000)]
    #[case::scalar_f32(32, vec![], 5000)]
    #[case::scalar_f64(64, vec![], 5000)]
    #[case::vector_f32(32, vec![3], 2049)]
    #[case::nested_f64(64, vec![4, 4], 1000)]
    #[case::single_row(64, vec![7], 1)]
    fn test_round_trip_is_bit_exact(
        #[case] bits_per_item: u64,
        #[case] dims: Vec<i32>,
        #[case] num_rows: usize,
    ) {
        let page = page(bits_per_item, &dims, num_rows);
        let expected = into_bytes(page.clone());
        let (compressed, encoding) = compress(page);
        assert_eq!(compressed.num_values, num_rows as u64);
        assert_eq!(decompress_chunks(&compressed, &encoding), expected);
    }

    #[rstest]
    #[case::i8(DataType::Int8, NumberType::I8)]
    #[case::i16(DataType::Int16, NumberType::I16)]
    #[case::i32(DataType::Int32, NumberType::I32)]
    #[case::i64(DataType::Int64, NumberType::I64)]
    #[case::u8(DataType::UInt8, NumberType::U8)]
    #[case::u16(DataType::UInt16, NumberType::U16)]
    #[case::u32(DataType::UInt32, NumberType::U32)]
    #[case::u64(DataType::UInt64, NumberType::U64)]
    #[case::date32(DataType::Date32, NumberType::I32)]
    #[case::date64(DataType::Date64, NumberType::I64)]
    #[case::time32(DataType::Time32(TimeUnit::Second), NumberType::I32)]
    #[case::time64(DataType::Time64(TimeUnit::Nanosecond), NumberType::I64)]
    #[case::timestamp(DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())), NumberType::I64)]
    #[case::duration(DataType::Duration(TimeUnit::Millisecond), NumberType::I64)]
    #[case::decimal128(DataType::Decimal128(38, 4), NumberType::I64)]
    #[case::decimal256(DataType::Decimal256(76, 9), NumberType::I64)]
    fn numeric_words_round_trip(#[case] data_type: DataType, #[case] expected_type: NumberType) {
        let width = data_type.primitive_width().unwrap();
        // Include both signed extrema, all bits set and distinct decimal limbs.
        let mut bytes = vec![0; 5 * width];
        bytes[width - 1] = 0x80;
        bytes[width..3 * width].fill(0xff);
        bytes[2 * width - 1] = 0x7f;
        for (i, byte) in bytes[4 * width..].iter_mut().enumerate() {
            *byte = i as u8;
        }
        let field = Field::try_from(&ArrowField::new("x", data_type, false)).unwrap();
        let page = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::from(bytes.clone()),
            bits_per_value: (width * 8) as u64,
            num_values: 5,
            block_info: BlockInfo::new(),
        });
        let params = CompressionFieldParams {
            compression: Some("pcodec".into()),
            ..Default::default()
        };
        let encoder = try_pcodec_miniblock(&field, &page, &params)
            .unwrap()
            .unwrap();
        let context = MiniBlockCompressionContext::new(0, true, true)
            .with_fixed_width_chunk_target(4 * width as u64);
        let (compressed, encoding) = encoder.compress(context, page).unwrap();
        assert_eq!(compressed.chunks.len(), 2);
        assert_eq!(compressed.chunks[0].log_num_values, 2);
        let (header, _) = FileDecompressor::new(compressed.data[0].as_ref()).unwrap();
        assert_eq!(header.uniform_type(), Some(expected_type));
        assert_eq!(decompress_chunks(&compressed, &encoding), bytes);
    }

    #[test]
    fn decimal_list_limb_order() {
        // Two rows of two decimals. Read the pco stream independently to
        // distinguish row, list position and limb order.
        let words = vec![1_i64, -2, 3, 4, 5, 6, 7, -8];
        let flat = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(words),
            bits_per_value: 256,
            num_values: 2,
            block_info: BlockInfo::new(),
        };
        let item_type = DataType::Decimal128(38, 4);
        let list = DataType::new_fixed_size_list(item_type.clone(), 2, false);
        let page = FixedSizeListBlock::from_flat(flat, &list);
        let expected = into_bytes(page.clone());
        let (compressed, encoding) = PcodecMiniBlockEncoder::try_new(None)
            .unwrap()
            .with_item_type(&item_type)
            .compress(MiniBlockCompressionContext::new(0, true, true), page)
            .unwrap();
        let (file, mut src) = FileDecompressor::new(compressed.data[0].as_ref()).unwrap();
        for limb in [[1, 5], [-2, 6], [3, 7], [4, -8]] {
            let DecompressorItem::Chunk(mut chunk) =
                file.chunk_decompressor::<i64, _>(src).unwrap()
            else {
                panic!("missing decimal limb {limb:?}");
            };
            assert_eq!(chunk.n(), 2);
            let mut values = [0; 2];
            chunk.read(&mut values).unwrap();
            assert_eq!(values, limb);
            src = chunk.into_src();
        }
        assert!(matches!(
            file.chunk_decompressor::<i64, _>(src).unwrap(),
            DecompressorItem::EndOfData([])
        ));
        assert_eq!(decompress_chunks(&compressed, &encoding), expected);
    }

    #[test]
    fn test_chunks_hold_a_power_of_two_rows_within_budget() {
        assert_eq!(rows_per_chunk(4), *MAX_MINIBLOCK_VALUES);
        assert_eq!(rows_per_chunk(3 * 4), 2048);
        assert_eq!(rows_per_chunk(64 * 8), 64);
        assert_eq!(rows_per_chunk(TARGET_CHUNK_BYTES + 1), 2);

        let (compressed, _) = compress(page(64, &[64], 130));
        let log_rows: Vec<u8> = compressed.chunks.iter().map(|c| c.log_num_values).collect();
        // Two full 64-row chunks, then the remainder, whose size is implied.
        assert_eq!(log_rows, vec![6, 6, 0]);
    }

    #[test]
    fn test_rejects_invalid_level() {
        for level in [-1, 13] {
            let err = PcodecMiniBlockEncoder::try_new(Some(level)).unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }));
            assert!(err.to_string().contains("between 0 and 12"), "{err}");
        }
        assert!(PcodecMiniBlockEncoder::try_new(Some(0)).is_ok());
    }

    #[test]
    fn test_rejects_corrupt_chunks() {
        let (compressed, encoding) = compress(page(64, &[3], 100));
        let Some(Compression::Pcodec(description)) = encoding.compression.as_ref() else {
            panic!("expected a pcodec encoding");
        };
        let decompressor = PcodecMiniBlockDecompressor::from_description(description).unwrap();
        let chunk = compressed.data[0].clone();

        let truncated = chunk.slice_with_length(0, chunk.len() / 2);
        let err = decompressor.decompress(vec![truncated], 100).unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");

        let err = decompressor
            .decompress(vec![chunk.clone()], 99)
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("expected 297"), "{err}");

        let mut trailing = chunk.to_vec();
        trailing.push(0);
        let err = decompressor
            .decompress(vec![LanceBuffer::from(trailing)], 100)
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }));
        assert!(err.to_string().contains("trailing bytes: 1"), "{err}");

        let wrong_type =
            simple_compress_into(&[42_u32; 300], &ChunkConfig::default(), Vec::new()).unwrap();
        let err = decompressor
            .decompress(vec![LanceBuffer::from(wrong_type)], 100)
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }));
        assert!(err.to_string().contains("64-bit items"), "{err}");

        let err = decompressor.decompress(vec![chunk], 0).unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");

        // A chunk that really holds no values decodes to no values.
        let mut empty = Vec::new();
        simple_compress_into(&[] as &[f64], &ChunkConfig::default(), &mut empty).unwrap();
        let decoded = decompressor
            .decompress(vec![LanceBuffer::from(empty)], 0)
            .unwrap();
        assert_eq!(decoded.num_values(), 0);
    }

    #[test]
    fn test_rejects_small_chunk_context() {
        let err = PcodecMiniBlockEncoder::try_new(None)
            .unwrap()
            .compress(
                MiniBlockCompressionContext::new(0, false, true),
                page(32, &[3], 10),
            )
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(
            err.to_string().contains("32-bit mini-block chunk sizes"),
            "{err}"
        );
    }

    #[test]
    fn test_rejects_unsupported_descriptors() {
        let nullable_items =
            EncodingUtils::pcodec(EncodingUtils::fsl(3, true, EncodingUtils::flat(32, None)));
        let bit_items = EncodingUtils::pcodec(EncodingUtils::flat(1, None));
        let invalid_width = EncodingUtils::pcodec(EncodingUtils::flat(12, None));
        for encoding in [nullable_items, bit_items, invalid_width] {
            let Some(Compression::Pcodec(description)) = encoding.compression.as_ref() else {
                unreachable!()
            };
            let err = PcodecMiniBlockDecompressor::from_description(description).unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        }
    }

    #[rstest]
    #[case::string(DataType::Utf8)]
    #[case::boolean(DataType::Boolean)]
    #[case::fixed_binary(DataType::FixedSizeBinary(4))]
    fn test_selector_rejects_unsupported_fields(#[case] data_type: DataType) {
        let params = CompressionFieldParams {
            compression: Some("pcodec".to_string()),
            ..Default::default()
        };
        let field = Field::try_from(&ArrowField::new("ids", data_type, false)).unwrap();
        let err = try_pcodec_miniblock(&field, &page(32, &[], 4), &params).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("field 'ids' has type"), "{err}");
    }
}
