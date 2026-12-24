// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_buffer::{BooleanBufferBuilder, bit_util};

use crate::buffer::LanceBuffer;
use crate::compression::{
    BlockCompressor, BlockDecompressor, FixedPerValueDecompressor, MiniBlockDecompressor,
    require_block_payload,
};
use crate::data::{
    AllNullDataBlock, BlockInfo, DataBlock, FixedSizeListBlock, FixedWidthDataBlock,
    NullableDataBlock,
};
use crate::encodings::logical::primitive::fullzip::{PerValueCompressor, PerValueDataBlock};
use crate::encodings::logical::primitive::miniblock::{
    MAX_MINIBLOCK_BYTES, MAX_MINIBLOCK_VALUES, MiniBlockChunk, MiniBlockCompressed,
    MiniBlockCompressionContext, MiniBlockCompressor,
};
use crate::encodings::physical::fixed_size_list::FixedSizeListShape;
use crate::format::EncodingUtils;
use crate::format::metadata::compressive_encoding::Compression;
use crate::format::metadata::{self, CompressiveEncoding};

use lance_core::{Error, Result};

/// A compression strategy that writes fixed-width data as-is (no compression)
#[derive(Debug, Default)]
pub struct ValueEncoder {}

impl ValueEncoder {
    /// Preserve the default byte and value budgets when no target is set.
    pub(crate) fn default_values_per_chunk(
        bytes_per_word: u64,
        values_per_word: u64,
    ) -> Result<u64> {
        let mut size_bytes = 2 * bytes_per_word;
        let mut num_vals = match values_per_word {
            1 => 2,
            8 => 8,
            _ => unreachable!(),
        };

        if size_bytes >= MAX_MINIBLOCK_BYTES {
            let num_values = 2 * values_per_word;
            return Err(Error::invalid_input(format!(
                "Value is too wide for miniblock encoding: {} values require {} bytes but a \
                 miniblock chunk is limited to {} bytes.",
                num_values, size_bytes, MAX_MINIBLOCK_BYTES
            )));
        }

        while 2 * size_bytes < MAX_MINIBLOCK_BYTES && 2 * num_vals <= *MAX_MINIBLOCK_VALUES {
            size_bytes *= 2;
            num_vals *= 2;
        }

        Ok(num_vals)
    }

    fn chunk_data(
        data: FixedWidthDataBlock,
        context: MiniBlockCompressionContext,
    ) -> Result<MiniBlockCompressed> {
        // Usually there are X bytes per value.  However, when working with boolean
        // or FSL<boolean> we might have some number of bits per value that isn't
        // divisible by 8.  In this case, to avoid chunking in the middle of a byte
        // we calculate how many 8-value words we can fit in a chunk.
        if data.bits_per_value == 0 {
            return Err(Error::invalid_input(
                "Fixed-width mini-block values must have positive bit width",
            ));
        }
        let (bytes_per_word, values_per_word) = if data.bits_per_value.is_multiple_of(8) {
            (data.bits_per_value / 8, 1)
        } else {
            (data.bits_per_value, 8)
        };

        let chunk_bytes = |values: u64| values.saturating_mul(data.bits_per_value).div_ceil(8);
        let vals_per_chunk = match context.fixed_width_values_per_chunk(
            data.num_values,
            values_per_word,
            1,
            chunk_bytes,
        )? {
            Some(values) => values,
            None => Self::default_values_per_chunk(bytes_per_word, values_per_word)?,
        };
        let log_vals_per_chunk = MiniBlockChunk::log_for_fixed_width_chunk(vals_per_chunk);
        let num_chunks = bit_util::ceil(data.num_values as usize, vals_per_chunk as usize);
        debug_assert!(num_chunks <= 1 || vals_per_chunk.is_multiple_of(values_per_word));
        let bytes_per_chunk = chunk_bytes(vals_per_chunk) as u32;
        debug_assert!(bytes_per_chunk > 0);

        let data_buffer = data.data;

        let mut row_offset = 0;
        let mut chunks = Vec::with_capacity(num_chunks);

        let mut bytes_counter = 0;
        loop {
            if row_offset + vals_per_chunk <= data.num_values {
                // We can make a full chunk
                chunks.push(MiniBlockChunk {
                    log_num_values: log_vals_per_chunk,
                    buffer_sizes: smallvec::smallvec![bytes_per_chunk],
                });
                row_offset += vals_per_chunk;
                bytes_counter += bytes_per_chunk as u64;
            } else if row_offset < data.num_values {
                // Final chunk, special values
                let num_bytes = data_buffer.len() as u64 - bytes_counter;
                let num_bytes = u32::try_from(num_bytes).unwrap();
                chunks.push(MiniBlockChunk {
                    log_num_values: 0,
                    buffer_sizes: smallvec::smallvec![num_bytes],
                });
                break;
            } else {
                // If we get here then all chunks were full chunks and we have no remainder chunk
                break;
            }
        }

        debug_assert_eq!(chunks.len(), num_chunks);

        Ok(MiniBlockCompressed {
            chunks,
            data: vec![data_buffer],
            num_values: data.num_values,
        })
    }
}

#[derive(Debug)]
struct MiniblockFslLayer {
    validity: Option<LanceBuffer>,
    dimension: u64,
}

/// This impl deals with encoding FSL<FSL<...<FSL<FixedWidth>>>> data as a mini-block compressor.
/// The tricky part of FSL data is that we want to include inner validity buffers (we don't want these
/// to be part of the rep-def because that usually ends up being more expensive).
///
/// Each mini-block stores one validity buffer per FSL layer with child
/// validity, followed by a values buffer for a fixed-width leaf.
///
/// In the simple case where there is no validity inside the FSL layers, all we are doing here is flattening
/// the FSL layers into a single buffer.
///
/// Also: We don't allow a row to be broken across chunks.  This typically isn't too big of a deal since we
/// are usually dealing with relatively small vectors if we are using mini-block.
///
/// Note: when we do have validity we have to make copies of the validity buffers because they are bit buffers
/// and we need to bit slice them which requires copies or offsets.  Paying the price at write time to make
/// the copies is better than paying the price at read time to do the bit slicing.
impl ValueEncoder {
    fn make_fsl_encoding(
        layers: &[MiniblockFslLayer],
        mut encoding: CompressiveEncoding,
    ) -> CompressiveEncoding {
        for layer in layers.iter().rev() {
            let has_validity = layer.validity.is_some();
            let dimension = layer.dimension;
            encoding = EncodingUtils::fsl(dimension, has_validity, encoding);
        }
        encoding
    }

    fn extract_fsl_chunk(
        bits_per_item: Option<u64>,
        layers: &[MiniblockFslLayer],
        row_offset: usize,
        num_rows: usize,
        validity_buffers: &mut [Vec<u8>],
    ) -> smallvec::SmallVec<[u32; 1]> {
        let mut row_offset = row_offset;
        let mut num_values = num_rows;
        let mut buffer_counter = 0;
        let mut buffer_sizes = smallvec::SmallVec::with_capacity(
            validity_buffers.len() + usize::from(bits_per_item.is_some()),
        );
        for layer in layers {
            row_offset *= layer.dimension as usize;
            num_values *= layer.dimension as usize;
            if let Some(validity) = &layer.validity {
                let validity_slice = validity
                    .clone()
                    .bit_slice_le_with_length(row_offset, num_values);
                validity_buffers[buffer_counter].extend_from_slice(&validity_slice);
                buffer_sizes.push(validity_slice.len() as u32);
                buffer_counter += 1;
            }
        }

        if let Some(bits_per_item) = bits_per_item {
            let bytes_in_chunk = (bits_per_item * num_values as u64).div_ceil(8);
            let bytes_in_chunk = u32::try_from(bytes_in_chunk).unwrap();
            debug_assert!(bytes_in_chunk > 0);
            buffer_sizes.push(bytes_in_chunk);
        }

        buffer_sizes
    }

    /// Estimated bytes and rows in the smallest unit of a fixed-size-list mini-block chunk.
    ///
    /// A row is one unit when its bits fill whole bytes, otherwise eight rows are, so that
    /// chunks never split a byte. `layers` yields each layer's dimension and whether it
    /// carries item validity. It's an estimate because validity buffers may have some
    /// padding bits.
    fn fsl_word_size(
        bits_per_value: u64,
        layers: impl IntoIterator<Item = (u64, bool)>,
    ) -> (u64, u64) {
        let mut ceil_bytes_validity = 0;
        let mut cum_dim = 1;
        for (dimension, has_validity) in layers {
            cum_dim *= dimension;
            if has_validity {
                ceil_bytes_validity += cum_dim.div_ceil(8);
            }
        }
        let cum_bits_per_value = bits_per_value * cum_dim;
        let (cum_bytes_per_word, vals_per_word) = if cum_bits_per_value.is_multiple_of(8) {
            (cum_bits_per_value / 8, 1)
        } else {
            (cum_bits_per_value, 8)
        };
        (
            (ceil_bytes_validity * vals_per_word) + cum_bytes_per_word,
            vals_per_word,
        )
    }

    /// Whether mini-block chunks can hold this fixed-size list of fixed-width values.
    ///
    /// A chunk must fit two units of rows (see [`Self::fsl_word_size`]). Lists that do
    /// not fit have to be written with the full-zip layout instead.
    pub(crate) fn fsl_fits_miniblock(fsl: &FixedSizeListBlock) -> bool {
        let mut layers = Vec::new();
        let mut dimension = fsl.dimension;
        let mut child = fsl.child.as_ref();
        loop {
            let has_validity = if let DataBlock::Nullable(nullable) = child {
                child = nullable.data.as_ref();
                true
            } else {
                false
            };
            layers.push((dimension, has_validity));
            match child {
                DataBlock::FixedSizeList(inner) => {
                    dimension = inner.dimension;
                    child = inner.child.as_ref();
                }
                DataBlock::FixedWidth(fixed) => {
                    let (bytes_per_word, _) = Self::fsl_word_size(fixed.bits_per_value, layers);
                    return 2 * bytes_per_word < MAX_MINIBLOCK_BYTES;
                }
                _ => return true,
            }
        }
    }

    fn chunk_fsl(
        data: Option<FixedWidthDataBlock>,
        layers: Vec<MiniblockFslLayer>,
        num_rows: u64,
        context: MiniBlockCompressionContext,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        let bits_per_item = data.as_ref().map(|data| data.bits_per_value);
        let num_validity_buffers = layers
            .iter()
            .filter(|layer| layer.validity.is_some())
            .count();
        let leaf_width = bits_per_item.unwrap_or_default();
        let (est_bytes_per_word, vals_per_word) = Self::fsl_word_size(
            leaf_width,
            layers
                .iter()
                .map(|layer| (layer.dimension, layer.validity.is_some())),
        );
        let chunk_bytes = |mut rows: u64| {
            let mut validity_bytes = 0_u64;
            for layer in &layers {
                rows = rows.saturating_mul(layer.dimension);
                if layer.validity.is_some() {
                    validity_bytes = validity_bytes.saturating_add(rows.div_ceil(8));
                }
            }
            validity_bytes.saturating_add(rows.saturating_mul(leaf_width).div_ceil(8))
        };
        let num_value_buffers = num_validity_buffers as u64 + u64::from(bits_per_item.is_some());
        let rows_per_chunk = match context.fixed_width_values_per_chunk(
            num_rows,
            vals_per_word,
            num_value_buffers,
            chunk_bytes,
        )? {
            Some(rows) => rows,
            None => Self::default_values_per_chunk(est_bytes_per_word, vals_per_word)?,
        };
        let log_rows_per_chunk = MiniBlockChunk::log_for_fixed_width_chunk(rows_per_chunk);

        let num_chunks = num_rows.div_ceil(rows_per_chunk) as usize;

        // Allocate buffers for validity, these will be slightly bigger than the input validity buffers
        let mut chunks = Vec::with_capacity(num_chunks);
        let mut validity_buffers: Vec<Vec<u8>> = Vec::with_capacity(num_validity_buffers);
        let mut cum_dim = 1;
        for layer in &layers {
            cum_dim *= layer.dimension;
            if let Some(validity) = &layer.validity {
                let layer_bytes_validity = cum_dim.div_ceil(8);
                let validity_with_padding =
                    layer_bytes_validity as usize * num_chunks * rows_per_chunk as usize;
                debug_assert!(validity_with_padding >= validity.len());
                validity_buffers.push(Vec::with_capacity(
                    layer_bytes_validity as usize * num_chunks,
                ));
            }
        }

        // Now go through and extract validity buffers
        let mut row_offset = 0;
        while row_offset + rows_per_chunk <= num_rows {
            let buffer_sizes = Self::extract_fsl_chunk(
                bits_per_item,
                &layers,
                row_offset as usize,
                rows_per_chunk as usize,
                &mut validity_buffers,
            );
            row_offset += rows_per_chunk;
            chunks.push(MiniBlockChunk {
                log_num_values: log_rows_per_chunk,
                buffer_sizes,
            })
        }
        let rows_in_chunk = num_rows - row_offset;
        if rows_in_chunk > 0 {
            let buffer_sizes = Self::extract_fsl_chunk(
                bits_per_item,
                &layers,
                row_offset as usize,
                rows_in_chunk as usize,
                &mut validity_buffers,
            );
            chunks.push(MiniBlockChunk {
                log_num_values: 0,
                buffer_sizes,
            });
        }

        let leaf = match bits_per_item {
            Some(bits) => EncodingUtils::flat(bits),
            None => EncodingUtils::constant(None),
        };
        let encoding = Self::make_fsl_encoding(&layers, leaf);
        let buffers = validity_buffers
            .into_iter()
            .map(LanceBuffer::from)
            .chain(data.map(|data| data.data))
            .collect::<Vec<_>>();

        Ok((
            MiniBlockCompressed {
                chunks,
                data: buffers,
                num_values: num_rows,
            },
            encoding,
        ))
    }

    fn miniblock_fsl(
        fsl: FixedSizeListBlock,
        context: MiniBlockCompressionContext,
        allow_null_leaf: bool,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        let num_rows = fsl.num_values();
        let mut layers = Vec::new();
        let mut child = *fsl.child;
        let mut cur_layer = MiniblockFslLayer {
            validity: None,
            dimension: fsl.dimension,
        };
        loop {
            if let DataBlock::Nullable(nullable) = child {
                cur_layer.validity = Some(nullable.nulls);
                child = *nullable.data;
            }
            match child {
                DataBlock::FixedSizeList(inner) => {
                    layers.push(cur_layer);
                    cur_layer = MiniblockFslLayer {
                        validity: None,
                        dimension: inner.dimension,
                    };
                    child = *inner.child;
                }
                DataBlock::FixedWidth(inner) => {
                    layers.push(cur_layer);
                    return Self::chunk_fsl(Some(inner), layers, num_rows, context);
                }
                DataBlock::AllNull(_) if allow_null_leaf => {
                    layers.push(cur_layer);
                    return Self::chunk_fsl(None, layers, num_rows, context);
                }
                DataBlock::AllNull(_) => {
                    return Err(Error::not_supported_source(
                        "All-null fixed-size list children require full-zip in stable Lance files"
                            .into(),
                    ));
                }
                _ => {
                    return Err(Error::invalid_input(format!(
                        "Cannot encode {} as a fixed-size list mini-block leaf",
                        child.name()
                    )));
                }
            }
        }
    }
}

struct PerValueFslValidityIter {
    buffer: LanceBuffer,
    bits_per_row: usize,
    offset: usize,
}

/// In this section we deal with per-value encoding of FSL<FSL<...<FSL<FixedWidth>>>> data.
///
/// It's easier than mini-block.  All we need to do is flatten the FSL layers into a single buffer.
/// This includes any validity buffers we encounter on the way.
impl ValueEncoder {
    pub(crate) fn fsl_to_encoding(fsl: &FixedSizeListBlock) -> CompressiveEncoding {
        let mut inner = fsl.child.as_ref();
        let mut has_validity = false;
        if let DataBlock::Nullable(nullable) = inner {
            has_validity = true;
            inner = nullable.data.as_ref();
        }
        let inner_encoding = match inner {
            // All inner values are null.  Reserve validity bits (has_validity=true) so that
            // the decoder knows one validity byte per cum_dim items is stored per row.
            // constant(None) signals that every stored item decodes to null.
            DataBlock::AllNull(_) => {
                has_validity = true;
                EncodingUtils::constant(None)
            }
            DataBlock::FixedWidth(fixed_width) => EncodingUtils::flat(fixed_width.bits_per_value),
            DataBlock::FixedSizeList(inner) => Self::fsl_to_encoding(inner),
            _ => unreachable!(
                "Unexpected data block type in value encoder's fsl_to_encoding: {}",
                inner.name()
            ),
        };
        EncodingUtils::fsl(fsl.dimension, has_validity, inner_encoding)
    }

    fn simple_per_value_fsl(fsl: FixedSizeListBlock) -> (PerValueDataBlock, CompressiveEncoding) {
        // The simple case is zero-copy, we just return the flattened inner buffer
        let encoding = Self::fsl_to_encoding(&fsl);
        let Some(flat) = fsl.try_into_flat() else {
            unreachable!("per_value_fsl only sends FSL blocks without nullable children here")
        };
        let data = FixedWidthDataBlock {
            block_info: BlockInfo::new(),
            ..flat
        };
        (PerValueDataBlock::Fixed(data), encoding)
    }

    fn nullable_per_value_fsl(fsl: FixedSizeListBlock) -> (PerValueDataBlock, CompressiveEncoding) {
        // If there are nullable inner values then we need to zip the validity with the values
        let encoding = Self::fsl_to_encoding(&fsl);
        let num_values = fsl.num_values();
        let mut bytes_per_row = 0;
        let mut cum_dim = 1;
        let mut current = fsl;
        let mut validity_iters: Vec<PerValueFslValidityIter> = Vec::new();
        let data_bytes_per_row: usize;
        let data_buffer: LanceBuffer;
        loop {
            cum_dim *= current.dimension;
            let mut child = *current.child;
            let layer_has_validity = matches!(child, DataBlock::Nullable(_));
            if let DataBlock::Nullable(nullable) = child {
                // Each item will need this many bytes of validity prepended to it
                bytes_per_row += cum_dim.div_ceil(8) as usize;
                validity_iters.push(PerValueFslValidityIter {
                    buffer: nullable.nulls,
                    bits_per_row: cum_dim as usize,
                    offset: 0,
                });
                child = *nullable.data;
            };
            match child {
                DataBlock::FixedSizeList(inner) => {
                    current = inner;
                }
                DataBlock::FixedWidth(fixed_width) => {
                    data_bytes_per_row =
                        (fixed_width.bits_per_value.div_ceil(8) * cum_dim) as usize;
                    bytes_per_row += data_bytes_per_row;
                    data_buffer = fixed_width.data;
                    break;
                }
                DataBlock::AllNull(_) => {
                    // All inner values are null.  Add all-zero validity bits so that
                    // bytes_per_row > 0 and the FullZip layout doesn't write bits_per_value=0,
                    // which would crash the reader when there are also no ctrl-word bytes.
                    // A nullable wrapper (as produced when decoding zipped rows) already
                    // supplied this layer's validity, and `fsl_to_encoding` describes a
                    // single validity layer either way.
                    if !layer_has_validity {
                        bytes_per_row += cum_dim.div_ceil(8) as usize;
                        validity_iters.push(PerValueFslValidityIter {
                            buffer: LanceBuffer::from(vec![
                                0u8;
                                cum_dim.div_ceil(8) as usize
                                    * num_values as usize
                            ]),
                            bits_per_row: cum_dim as usize,
                            offset: 0,
                        });
                    }
                    data_bytes_per_row = 0;
                    data_buffer = LanceBuffer::empty();
                    break;
                }
                _ => unreachable!(
                    "Unexpected data block type in value encoder's nullable_per_value_fsl: {:?}",
                    child
                ),
            }
        }

        let bytes_needed = bytes_per_row * num_values as usize;
        let mut zipped = Vec::with_capacity(bytes_needed);
        let data_slice = &data_buffer;
        // Hopefully values are pretty large so we don't iterate this loop _too_ many times
        for i in 0..num_values as usize {
            for validity in validity_iters.iter_mut() {
                let validity_slice = validity
                    .buffer
                    .bit_slice_le_with_length(validity.offset, validity.bits_per_row);
                zipped.extend_from_slice(&validity_slice);
                validity.offset += validity.bits_per_row;
            }
            let start = i * data_bytes_per_row;
            let end = start + data_bytes_per_row;
            zipped.extend_from_slice(&data_slice[start..end]);
        }

        let zipped = LanceBuffer::from(zipped);
        let data = PerValueDataBlock::Fixed(FixedWidthDataBlock {
            bits_per_value: bytes_per_row as u64 * 8,
            num_values,
            data: zipped,
            block_info: BlockInfo::new(),
        });
        (data, encoding)
    }

    fn per_value_fsl(fsl: FixedSizeListBlock) -> (PerValueDataBlock, CompressiveEncoding) {
        if !fsl.child.is_nullable() {
            Self::simple_per_value_fsl(fsl)
        } else {
            Self::nullable_per_value_fsl(fsl)
        }
    }
}

impl BlockCompressor for ValueEncoder {
    fn compress(&self, data: DataBlock) -> Result<(Option<LanceBuffer>, CompressiveEncoding)> {
        if matches!(data, DataBlock::FixedSizeList(_)) {
            let (PerValueDataBlock::Fixed(values), encoding) =
                PerValueCompressor::compress(self, data)?
            else {
                return Err(Error::internal(
                    "Fixed-size-list block has variable row width",
                ));
            };
            return Ok((Some(values.data), encoding));
        }
        let DataBlock::FixedWidth(fixed_width) = data else {
            return Err(Error::invalid_input(format!(
                "ValueEncoder cannot compress a {} block",
                data.name()
            )));
        };
        Ok((
            Some(fixed_width.data),
            EncodingUtils::flat(fixed_width.bits_per_value),
        ))
    }
}

impl MiniBlockCompressor for ValueEncoder {
    fn compress(
        &self,
        context: MiniBlockCompressionContext,
        chunk: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        match chunk {
            DataBlock::FixedWidth(fixed_width) => {
                let encoding = EncodingUtils::flat(fixed_width.bits_per_value);
                Ok((Self::chunk_data(fixed_width, context)?, encoding))
            }
            DataBlock::FixedSizeList(fsl) => Self::miniblock_fsl(fsl, context, false),
            _ => Err(Error::invalid_input_source(
                format!(
                    "Cannot compress a data block of type {} with ValueEncoder",
                    chunk.name()
                )
                .into(),
            )),
        }
    }
}

/// Raw fixed-size list values in unstable Lance 2.3 use a payload-free
/// Constant leaf when all children are null.
#[derive(Debug)]
pub(crate) struct PlanarFixedSizeListEncoder;

impl MiniBlockCompressor for PlanarFixedSizeListEncoder {
    fn compress(
        &self,
        context: MiniBlockCompressionContext,
        data: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        let DataBlock::FixedSizeList(fsl) = data else {
            return Err(Error::invalid_input(
                "Expected fixed-size list values in the Planar mini-block encoder",
            ));
        };
        ValueEncoder::miniblock_fsl(fsl, context, true)
    }
}

/// A decompressor for fixed-width data that has
/// been written, as-is, to disk in single contiguous array
#[derive(Debug)]
pub struct ValueDecompressor {
    /// How many bits are in each inner-most item (e.g. FSL<Int32, 100> would be 32)
    bits_per_item: u64,
    /// How many bits are in each value (e.g. FSL<Int32, 100> would be 3200)
    ///
    /// This number is a little trickier to compute because we also have to include bytes
    /// of any inner validity
    bits_per_value: u64,
    shape: FixedSizeListShape,
}

impl ValueDecompressor {
    pub fn from_flat(description: &metadata::Flat) -> Self {
        Self {
            bits_per_item: description.bits_per_value,
            bits_per_value: description.bits_per_value,
            shape: FixedSizeListShape::default(),
        }
    }

    pub fn from_fsl(description: &metadata::FixedSizeList) -> Result<Self> {
        let (shape, leaf) = FixedSizeListShape::parse(description)?;
        Self::from_fsl_shape(shape, leaf)
    }

    pub(super) fn from_fsl_shape(shape: FixedSizeListShape, leaf: &Compression) -> Result<Self> {
        let validity_bytes = shape.row_validity_bytes()?;
        let bits_per_item = match leaf {
            Compression::Flat(flat) => {
                if flat.bits_per_value == 0 {
                    return Err(Error::invalid_input(
                        "FSL requires positive plain Flat leaf width",
                    ));
                }
                flat.bits_per_value
            }
            // Only validity bytes are stored per row. A zero item width tells
            // the full-zip decoder to restore an AllNull child block.
            Compression::Constant(_) => 0,
            _ => {
                return Err(Error::invalid_input(format!(
                    "Unexpected inner encoding type in FSL descriptor: {leaf:?}"
                )));
            }
        };
        let bits_per_value = bits_per_item
            .checked_mul(shape.dimension())
            .and_then(|bits| validity_bytes.checked_mul(8)?.checked_add(bits))
            .ok_or_else(|| Error::invalid_input("FSL value bit width overflows"))?;
        Ok(Self {
            bits_per_item,
            bits_per_value,
            shape,
        })
    }

    fn buffer_to_block(&self, data: LanceBuffer, num_values: u64) -> DataBlock {
        DataBlock::FixedWidth(FixedWidthDataBlock {
            bits_per_value: self.bits_per_item,
            num_values,
            data,
            block_info: BlockInfo::new(),
        })
    }
}

impl BlockDecompressor for ValueDecompressor {
    fn decompress_single_fixed(
        &self,
        data: &[u8],
        num_values: u64,
        index: usize,
        out: &mut [u8],
    ) -> Option<Result<()>> {
        MiniBlockDecompressor::decompress_single_fixed(self, &[data], num_values, index as u64, out)
    }

    fn decompress_single_u16(
        &self,
        data: &[u8],
        num_values: u64,
        index: usize,
    ) -> Option<Result<u16>> {
        if !self.shape.layers.is_empty() || self.bits_per_value != 16 {
            return None;
        }
        let Some(expected_bytes) = num_values
            .checked_mul(2)
            .and_then(|bytes| usize::try_from(bytes).ok())
        else {
            return Some(Err(Error::corrupt_file_named(
                "flat",
                format!("flat u16 byte length overflows for {num_values} values"),
            )));
        };
        if data.len() != expected_bytes {
            return Some(Err(Error::corrupt_file_named(
                "flat",
                format!(
                    "flat u16 block has {} bytes, expected {expected_bytes} bytes for {num_values} values",
                    data.len()
                ),
            )));
        }
        if (index as u64) >= num_values {
            return Some(Err(Error::corrupt_file_named(
                "flat",
                format!("index {index} out of bounds for {num_values} values"),
            )));
        }
        let byte_start = index * 2;
        Some(Ok(u16::from_le_bytes([
            data[byte_start],
            data[byte_start + 1],
        ])))
    }

    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let data = require_block_payload(data, "Flat block")?;
        if !self.shape.layers.is_empty() {
            let expected = num_values
                .checked_mul(self.bits_per_value)
                .and_then(|bits| usize::try_from(bits.div_ceil(8)).ok())
                .ok_or_else(|| Error::invalid_input("Fixed-size-list block length overflows"))?;
            if data.len() != expected {
                return Err(Error::invalid_input(format!(
                    "Fixed-size-list block has {} bytes, expected {expected}",
                    data.len()
                )));
            }
            return FixedPerValueDecompressor::decompress(
                self,
                FixedWidthDataBlock {
                    data,
                    bits_per_value: self.bits_per_value,
                    num_values,
                    block_info: BlockInfo::new(),
                },
                num_values,
            );
        }
        let block = self.buffer_to_block(data, num_values);
        assert_eq!(block.num_values(), num_values);
        Ok(block)
    }
}

impl MiniBlockDecompressor for ValueDecompressor {
    fn num_buffers(&self) -> usize {
        1 + self
            .shape
            .layers
            .iter()
            .filter(|layer| layer.has_validity)
            .count()
    }

    fn single_fixed_value_bytes(&self) -> Option<usize> {
        // Bound to scalar-sized fixed values (<= 256 bits) so oversized or corrupt Flat widths
        // stay on `decompress_range`, which validates the payload before touching output buffers.
        (self.shape.layers.is_empty()
            && self.bits_per_value > 0
            && self.bits_per_value <= 256
            && self.bits_per_value.is_multiple_of(8))
        .then_some((self.bits_per_value / 8) as usize)
    }

    fn decompress_single_fixed(
        &self,
        buffers: &[&[u8]],
        num_values: u64,
        row_idx: u64,
        out: &mut [u8],
    ) -> Option<Result<()>> {
        if !self.shape.layers.is_empty()
            || buffers.len() != 1
            || !self.bits_per_value.is_multiple_of(8)
            || row_idx >= num_values
        {
            return None;
        }
        let width = (self.bits_per_value / 8) as usize;
        if out.len() != width {
            return None;
        }
        let bytes = buffers[0];
        let expected_bytes = usize::try_from(num_values).ok()?.checked_mul(width)?;
        if bytes.len() != expected_bytes {
            return None;
        }
        let start = usize::try_from(row_idx).ok()?.checked_mul(width)?;
        out.copy_from_slice(&bytes[start..start + width]);
        Some(Ok(()))
    }

    fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        if data.len() != self.num_buffers() {
            return Err(Error::invalid_input(format!(
                "Flat/FSL mini-block has {} buffers, expected {}",
                data.len(),
                self.num_buffers()
            )));
        }
        let mut child_values = num_values;
        let mut buffers = data.iter();
        for layer in &self.shape.layers {
            child_values = child_values
                .checked_mul(layer.dimension)
                .ok_or_else(|| Error::invalid_input("FSL child value count overflows"))?;
            if layer.has_validity {
                validate_fixed_buffer(
                    buffers
                        .next()
                        .ok_or_else(|| Error::invalid_input("FSL validity buffer is missing"))?,
                    child_values,
                    1,
                )?;
            }
        }
        validate_fixed_buffer(
            buffers
                .next()
                .ok_or_else(|| Error::invalid_input("Flat value buffer is missing"))?,
            child_values,
            self.bits_per_item,
        )?;
        let num_items = child_values;
        let mut buffer_iter = data.into_iter().rev();

        // Always at least 1 buffer
        let data_buf = buffer_iter.next().unwrap();
        let items = self.buffer_to_block(data_buf, num_items);
        let mut lists = items;

        for layer in self.shape.layers.iter().rev() {
            if layer.has_validity {
                let validity_buf = buffer_iter.next().unwrap();
                lists = DataBlock::Nullable(NullableDataBlock {
                    data: Box::new(lists),
                    nulls: validity_buf,
                    block_info: BlockInfo::default(),
                });
            }
            lists = DataBlock::FixedSizeList(FixedSizeListBlock {
                child: Box::new(lists),
                dimension: layer.dimension,
            })
        }

        assert_eq!(lists.num_values(), num_values);
        Ok(lists)
    }

    fn decompress_range(
        &self,
        data: Vec<LanceBuffer>,
        num_values: u64,
        range: std::ops::Range<u64>,
    ) -> Result<DataBlock> {
        if self.shape.layers.is_empty()
            && self.bits_per_item > 0
            && self.bits_per_item.is_multiple_of(8)
        {
            if range.start > range.end || range.end > num_values {
                return Err(Error::corrupt_file_named(
                    "mini-block",
                    format!(
                        "Flat mini-block selection {:?} exceeds {} values in chunk",
                        range, num_values
                    ),
                ));
            }
            if data.len() != 1 {
                return Err(Error::invalid_input(format!(
                    "Flat/FSL mini-block has {} buffers, expected 1",
                    data.len()
                )));
            }
            validate_fixed_buffer(&data[0], num_values, self.bits_per_item)?;
            let bytes_per_value = (self.bits_per_item / 8) as usize;
            let start_byte = (range.start as usize) * bytes_per_value;
            let len_bytes = ((range.end - range.start) as usize) * bytes_per_value;
            let sliced = data
                .into_iter()
                .next()
                .unwrap()
                .slice_with_length(start_byte, len_bytes);
            return Ok(self.buffer_to_block(sliced, range.end - range.start));
        }

        if range.start > range.end || range.end > num_values {
            return Err(Error::corrupt_file_named(
                "mini-block",
                format!(
                    "Flat/FSL mini-block selection {:?} exceeds {} values in chunk",
                    range, num_values
                ),
            ));
        }
        let block = MiniBlockDecompressor::decompress(self, data, num_values)?;
        if range == (0..num_values) {
            return Ok(block);
        }
        let estimated_bytes =
            MiniBlockDecompressor::decoded_size_bytes(self, range.end - range.start).unwrap_or(64);
        let mut builder = crate::data::DataBlockBuilder::with_capacity_estimate(estimated_bytes);
        builder.append(&block, range)?;
        Ok(builder.finish())
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        if self.has_validity() {
            return None;
        }
        num_values
            .checked_mul(self.bits_per_value)
            .map(|bits| bits.div_ceil(8))
    }
}

pub(super) fn validate_fixed_buffer(data: &LanceBuffer, num_values: u64, bits: u64) -> Result<()> {
    let expected = num_values
        .checked_mul(bits)
        .map(|bits| bits.div_ceil(8))
        .ok_or_else(|| Error::invalid_input("Flat decoded bit length overflows"))?;
    if data.len() as u64 != expected {
        return Err(Error::invalid_input(format!(
            "Flat buffer has {} bytes, expected {expected}",
            data.len()
        )));
    }
    Ok(())
}

struct FslDecompressorValidityBuilder {
    buffer: BooleanBufferBuilder,
    bits_per_row: usize,
    bytes_per_row: usize,
}

// Helper methods for per-value decompression
impl ValueDecompressor {
    fn has_validity(&self) -> bool {
        self.shape.layers.iter().any(|layer| layer.has_validity)
    }

    // If there is no validity then decompression is zero-copy, we just need to restore any FSL layers
    fn simple_decompress(&self, data: FixedWidthDataBlock, num_rows: u64) -> DataBlock {
        let mut cum_dim = 1;
        for layer in &self.shape.layers {
            cum_dim *= layer.dimension;
        }
        debug_assert_eq!(self.bits_per_item, data.bits_per_value / cum_dim);
        let mut block = DataBlock::FixedWidth(FixedWidthDataBlock {
            bits_per_value: self.bits_per_item,
            num_values: num_rows * cum_dim,
            data: data.data,
            block_info: BlockInfo::new(),
        });
        for layer in self.shape.layers.iter().rev() {
            block = DataBlock::FixedSizeList(FixedSizeListBlock {
                child: Box::new(block),
                dimension: layer.dimension,
            });
        }
        debug_assert_eq!(num_rows, block.num_values());
        block
    }

    // If there is validity then it has been zipped in with the values and we must unzip it
    fn unzip_decompress(&self, data: FixedWidthDataBlock, num_rows: usize) -> DataBlock {
        // No support for full-zip on per-value encodings
        assert_eq!(self.bits_per_item % 8, 0);
        let bytes_per_item = self.bits_per_item / 8;
        let mut cum_dim = 1;
        let mut total_size_bytes = 0;
        let mut validity_layers = Vec::with_capacity(self.shape.layers.len());
        for layer in &self.shape.layers {
            cum_dim *= layer.dimension as usize;
            if layer.has_validity {
                let validity_size_bits = cum_dim;
                let validity_size_bytes = validity_size_bits.div_ceil(8);
                total_size_bytes += num_rows * validity_size_bytes;
                validity_layers.push((validity_size_bits, validity_size_bytes));
            }
        }
        let num_items = num_rows * cum_dim;
        let data_size = num_items * bytes_per_item as usize;
        total_size_bytes += data_size;
        let mut data_buffer = Vec::<u8>::with_capacity(data_size);

        assert_eq!(data.data.len(), total_size_bytes);

        let bytes_per_value = bytes_per_item as usize;
        let data_bytes_per_row = bytes_per_value * cum_dim;

        // Fast path for the common single-validity-layer FixedSizeList layout:
        // unpack validity and data without per-row `BooleanBufferBuilder` calls.
        let validity_bufs_vec: Vec<LanceBuffer> = if let &[(bits_per_row, bytes_per_row)] =
            validity_layers.as_slice()
            && (bits_per_row.is_multiple_of(8) || (1..=56).contains(&bits_per_row))
        {
            let row_stride = bytes_per_row + data_bytes_per_row;
            let src = data.data.as_ref();
            let src_ptr = src.as_ptr();
            let out_data_ptr = data_buffer.as_mut_ptr();
            let total_validity_bits = num_rows * bits_per_row;
            let validity_buf = if bits_per_row.is_multiple_of(8) {
                let total_validity_bytes = num_rows * bytes_per_row;
                let mut val_out = Vec::<u8>::with_capacity(total_validity_bytes);
                let val_ptr = val_out.as_mut_ptr();
                for row in 0..num_rows {
                    let row_off = row * row_stride;
                    // SAFETY: `total_size_bytes == num_rows * row_stride == src.len()`, and
                    // `val_out` / `data_buffer` have exact capacities `num_rows * bytes_per_row`
                    // and `num_rows * data_bytes_per_row`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_ptr.add(row_off),
                            val_ptr.add(row * bytes_per_row),
                            bytes_per_row,
                        );
                        std::ptr::copy_nonoverlapping(
                            src_ptr.add(row_off + bytes_per_row),
                            out_data_ptr.add(row * data_bytes_per_row),
                            data_bytes_per_row,
                        );
                    }
                }
                // SAFETY: Every byte in `0..total_validity_bytes` was initialized above.
                unsafe {
                    val_out.set_len(total_validity_bytes);
                }
                LanceBuffer::from(val_out)
            } else {
                let mut val_out = Vec::<u8>::with_capacity(total_validity_bits.div_ceil(8));
                let mask = (1u64 << bits_per_row) - 1;
                let mut acc = 0u64;
                let mut acc_bits = 0usize;
                for row in 0..num_rows {
                    let row_off = row * row_stride;
                    let raw = if row_off + 8 <= total_size_bytes {
                        // SAFETY: `row_off + 8 <= total_size_bytes == src.len()`.
                        u64::from_le_bytes(unsafe { *(src_ptr.add(row_off) as *const [u8; 8]) })
                    } else {
                        let mut tail = [0u8; 8];
                        tail[..bytes_per_row]
                            .copy_from_slice(&src[row_off..row_off + bytes_per_row]);
                        u64::from_le_bytes(tail)
                    };
                    let bits = raw & mask;
                    acc |= bits << acc_bits;
                    acc_bits += bits_per_row;
                    if acc_bits >= 64 {
                        val_out.extend_from_slice(&acc.to_le_bytes());
                        acc_bits -= 64;
                        acc = if acc_bits > 0 {
                            bits >> (bits_per_row - acc_bits)
                        } else {
                            0
                        };
                    }
                    // SAFETY: `row_off + bytes_per_row + data_bytes_per_row <= src.len()`, and
                    // `data_buffer` has capacity `num_rows * data_bytes_per_row`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_ptr.add(row_off + bytes_per_row),
                            out_data_ptr.add(row * data_bytes_per_row),
                            data_bytes_per_row,
                        );
                    }
                }
                if acc_bits > 0 {
                    val_out.extend_from_slice(&acc.to_le_bytes()[..acc_bits.div_ceil(8)]);
                }
                LanceBuffer::from(val_out)
            };
            // SAFETY: Every byte in `0..data_size` was initialized above.
            unsafe {
                data_buffer.set_len(data_size);
            }
            vec![validity_buf]
        } else {
            let mut buffer_builders = Vec::with_capacity(validity_layers.len());
            for &(bits_per_row, bytes_per_row) in &validity_layers {
                buffer_builders.push(FslDecompressorValidityBuilder {
                    buffer: BooleanBufferBuilder::new(bits_per_row * num_rows),
                    bits_per_row,
                    bytes_per_row,
                });
            }
            let mut data_offset = 0;
            while data_offset < total_size_bytes {
                for builder in buffer_builders.iter_mut() {
                    let start = data_offset * 8;
                    let end = start + builder.bits_per_row;
                    builder.buffer.append_packed_range(start..end, &data.data);
                    data_offset += builder.bytes_per_row;
                }
                let end = data_offset + data_bytes_per_row;
                data_buffer.extend_from_slice(&data.data[data_offset..end]);
                data_offset += data_bytes_per_row;
            }
            buffer_builders
                .into_iter()
                .rev()
                .map(|mut b| LanceBuffer::from(b.buffer.finish().into_inner()))
                .collect()
        };

        // Finally, restore the structure
        //
        // bits_per_item=0 means the terminal encoding is constant-null (all inner values
        // are null and only validity bits were stored).  Use AllNull so that into_arrow
        // produces a properly typed all-null array without a zero-width data buffer.
        let mut block = if self.bits_per_item == 0 {
            debug_assert!(data_buffer.is_empty());
            DataBlock::AllNull(AllNullDataBlock {
                num_values: num_items as u64,
            })
        } else {
            DataBlock::FixedWidth(FixedWidthDataBlock {
                bits_per_value: self.bits_per_item,
                num_values: num_items as u64,
                data: LanceBuffer::from(data_buffer),
                block_info: BlockInfo::new(),
            })
        };

        let mut validity_bufs = validity_bufs_vec.into_iter();
        for layer in self.shape.layers.iter().rev() {
            if layer.has_validity {
                let nullable = NullableDataBlock {
                    data: Box::new(block),
                    nulls: validity_bufs.next().unwrap(),
                    block_info: BlockInfo::new(),
                };
                block = DataBlock::Nullable(nullable);
            }
            block = DataBlock::FixedSizeList(FixedSizeListBlock {
                child: Box::new(block),
                dimension: layer.dimension,
            });
        }

        assert_eq!(num_rows, block.num_values() as usize);

        block
    }
}

impl FixedPerValueDecompressor for ValueDecompressor {
    fn decoded_size_bound(&self, num_values: u64) -> Option<u64> {
        // Row-local FSL validity is at least as large as the reconstructed
        // packed bitmaps. Its stored row width also includes every leaf slot.
        num_values
            .checked_mul(self.bits_per_value)
            .map(|bits| bits.div_ceil(8))
    }

    fn decompress(&self, data: FixedWidthDataBlock, num_rows: u64) -> Result<DataBlock> {
        if self.has_validity() {
            Ok(self.unzip_decompress(data, num_rows as usize))
        } else {
            Ok(self.simple_decompress(data, num_rows))
        }
    }

    fn bits_per_value(&self) -> u64 {
        self.bits_per_value
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        if self.has_validity() {
            return None;
        }
        num_values
            .checked_mul(self.bits_per_value)
            .map(|bits| bits.div_ceil(8))
    }
}

impl PerValueCompressor for ValueEncoder {
    fn compress(&self, data: DataBlock) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let (data, encoding) = match data {
            DataBlock::FixedWidth(fixed_width) => {
                let encoding = EncodingUtils::flat(fixed_width.bits_per_value);
                (PerValueDataBlock::Fixed(fixed_width), encoding)
            }
            DataBlock::FixedSizeList(fixed_size_list) => Self::per_value_fsl(fixed_size_list),
            _ => unimplemented!(
                "Cannot compress block of type {} with ValueEncoder",
                data.name()
            ),
        };
        Ok((data, encoding))
    }
}

// public tests module because we share the PRIMITIVE_TYPES constant with fixed_size_list
#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use arrow_array::{
        Array, ArrayRef, Decimal128Array, FixedSizeListArray, Float32Array, Int32Array, ListArray,
        NullArray, UInt8Array, make_array, new_null_array, types::UInt32Type,
    };
    use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
    use arrow_schema::{DataType, Field, TimeUnit};
    use lance_datagen::{ArrayGeneratorExt, Dimension, RowCount, Seed, array, gen_batch};

    use crate::{
        compression::{
            DecompressionStrategy, DefaultDecompressionStrategy, FixedPerValueDecompressor,
            MiniBlockDecompressor, try_fixed_size_list_block,
        },
        compression_config::CompressionFieldParams,
        data::DataBlock,
        encodings::{
            logical::primitive::{
                fullzip::{PerValueCompressor, PerValueDataBlock},
                miniblock::{MiniBlockCompressionContext, MiniBlockCompressor},
            },
            physical::value::ValueDecompressor,
        },
        format::metadata::compressive_encoding::Compression,
        testing::{
            TestCases, TestEncoding, check_round_trip_encoding_of_data, check_specific_random,
        },
    };

    use super::ValueEncoder;

    #[rstest::rstest]
    #[case::raw("none", false)]
    #[case::lz4("lz4", false)]
    #[case::zstd("zstd", false)]
    #[case::all_null_children("lz4", true)]
    #[test]
    fn test_vector_dictionary_block_lengths(#[case] compression: &str, #[case] all_null: bool) {
        let array = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            3,
            Arc::new(if all_null {
                Int32Array::new_null(6)
            } else {
                Int32Array::from(vec![Some(1), None, Some(3), Some(4), Some(5), None])
            }),
            None,
        );
        let data_type = array.data_type().clone();
        let data = DataBlock::from_array(array.clone());
        let params = CompressionFieldParams {
            compression: Some(compression.to_string()),
            ..Default::default()
        };
        let encoder = try_fixed_size_list_block(&data, &params).unwrap().unwrap();
        let (payload, encoding) = encoder.compress(data).unwrap();
        let decoder = DefaultDecompressionStrategy::default()
            .create_block_decompressor(&encoding)
            .unwrap();
        let decoded = decoder.decompress(payload.clone(), 2).unwrap();
        assert_eq!(
            decoded.into_arrow(data_type, true).unwrap(),
            array.to_data()
        );
        assert!(decoder.decompress(payload.clone(), 1).is_err());
        assert!(decoder.decompress(payload.clone(), 3).is_err());
        let payload = payload.unwrap();
        assert!(
            decoder
                .decompress(Some(payload.slice_with_length(0, payload.len() - 1)), 2)
                .is_err()
        );
    }

    #[rstest::rstest]
    #[case::raw("none")]
    #[case::lz4("lz4")]
    #[test]
    fn test_vector_dictionary_items_decoded_with_all_null_children(#[case] compression: &str) {
        // Vector dictionaries decode their items from zipped rows before storing
        // them, so an all-null child arrives as a nullable all-null block.
        let array = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            4,
            Arc::new(Float32Array::new_null(8)),
            None,
        );
        let data_type = array.data_type().clone();
        let (PerValueDataBlock::Fixed(rows), encoding) = PerValueCompressor::compress(
            &ValueEncoder::default(),
            DataBlock::from_array(array.clone()),
        )
        .unwrap() else {
            panic!("fixed-size-list rows should have a fixed width");
        };
        let Some(Compression::FixedSizeList(description)) = encoding.compression else {
            panic!("expected a fixed-size-list encoding");
        };
        let items = FixedPerValueDecompressor::decompress(
            &ValueDecompressor::from_fsl(&description).unwrap(),
            rows,
            2,
        )
        .unwrap();
        let DataBlock::FixedSizeList(fsl) = &items else {
            panic!("expected fixed-size-list items");
        };
        assert!(matches!(fsl.child.as_ref(), DataBlock::Nullable(_)));

        let params = CompressionFieldParams {
            compression: Some(compression.to_string()),
            ..Default::default()
        };
        let encoder = try_fixed_size_list_block(&items, &params).unwrap().unwrap();
        let (payload, encoding) = encoder.compress(items).unwrap();
        let decoder = DefaultDecompressionStrategy::default()
            .create_block_decompressor(&encoding)
            .unwrap();
        let decoded = decoder.decompress(payload, 2).unwrap();
        assert_eq!(
            decoded.into_arrow(data_type, true).unwrap(),
            array.to_data()
        );
    }

    fn miniblock_context() -> MiniBlockCompressionContext {
        MiniBlockCompressionContext::new(0, true, true)
    }

    const PRIMITIVE_TYPES: &[DataType] = &[
        DataType::Null,
        DataType::FixedSizeBinary(2),
        DataType::Date32,
        DataType::Date64,
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt8,
        DataType::UInt16,
        DataType::UInt32,
        DataType::UInt64,
        DataType::Float16,
        DataType::Float32,
        DataType::Float64,
        DataType::Decimal128(10, 10),
        DataType::Decimal256(10, 10),
        DataType::Timestamp(TimeUnit::Nanosecond, None),
        DataType::Time32(TimeUnit::Second),
        DataType::Time64(TimeUnit::Nanosecond),
        DataType::Duration(TimeUnit::Second),
        // The Interval type is supported by the reader but the writer works with Lance schema
        // at the moment and Lance schema can't parse interval
        // DataType::Interval(IntervalUnit::DayTime),
    ];

    #[test_log::test(tokio::test)]
    async fn test_simple_value() {
        let items = Arc::new(Int32Array::from(vec![
            Some(0),
            None,
            Some(2),
            Some(3),
            Some(4),
            Some(5),
        ]));

        let test_cases = TestCases::default()
            .with_range(0..3)
            .with_range(0..2)
            .with_range(1..3)
            .with_indices(vec![0, 1, 2])
            .with_indices(vec![1])
            .with_indices(vec![2])
            .with_structural_encodings();

        check_round_trip_encoding_of_data(vec![items], &test_cases, HashMap::default()).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_simple_range() {
        let items = Arc::new(Int32Array::from_iter(
            (0..5000).map(|i| if i % 2 == 0 { Some(i) } else { None }),
        ));

        let test_cases = TestCases::default().with_structural_encodings();

        check_round_trip_encoding_of_data(vec![items], &test_cases, HashMap::default()).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_value_primitive() {
        const NUM_ROWS: u32 = 1025;

        let test_cases = TestCases::default()
            .with_batch_size(NUM_ROWS)
            .with_page_sizes(vec![4096])
            .with_expected_encoding("flat");
        let value_metadata =
            HashMap::from([("lance-encoding:compression".to_string(), "none".to_string())]);

        for (seed, data_type) in PRIMITIVE_TYPES.iter().enumerate() {
            log::info!("Testing encoding for {:?}", data_type);
            let data = gen_batch()
                .with_seed(Seed::from(seed as u64))
                .anon_col(array::rand_type(data_type))
                .into_batch_rows(RowCount::from(NUM_ROWS as u64))
                .unwrap()
                .column(0)
                .clone();

            check_round_trip_encoding_of_data(vec![data], &test_cases, value_metadata.clone())
                .await;
        }
    }

    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_large_primitive(
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
        #[values(4096, 1024 * 1024)] page_size: u64,
        #[values(false, true)] use_slicing: bool,
    ) {
        let data_type =
            DataType::FixedSizeList(Arc::new(Field::new("", DataType::Int32, false)), 128);
        let field = Field::new("", data_type, false);
        // Full-zip selection depends on the 512-byte value width, not the row
        // count. 5,000 rows split into separate batches still fill more than one
        // 1 MiB page, so a sparse page can start past the first buffered batch. A
        // single ingested array always encodes to one page, so only the largest run
        // is checked.
        let max_pages = Arc::new(AtomicUsize::new(0));
        let max_pages_seen = max_pages.clone();
        let test_cases = TestCases::default()
            .with_num_rows(5000)
            .with_range(0..50)
            .with_range(1000..1300)
            .with_indices(vec![0])
            .with_indices(vec![4999])
            .with_indices(vec![10, 1210, 2400])
            .with_indices((100..500).map(|i| i * 3).collect())
            .with_encoding(encoding)
            .with_page_sizes(vec![page_size])
            .with_slicing_modes([use_slicing])
            .with_verify_column_pages(Arc::new(move |columns| {
                max_pages_seen.fetch_max(columns[0].page_infos.len(), Ordering::Relaxed);
            }));
        check_specific_random(field, test_cases).await;
        assert!(max_pages.load(Ordering::Relaxed) > 1);
    }

    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_decimal128_dictionary_encoding(
        #[values(
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        let test_cases = TestCases::default()
            .with_encoding(encoding)
            .with_expected_encoding("dictionary");
        let decimals: Vec<i32> = (0..100).collect();
        let repeated_strings: Vec<_> = decimals
            .iter()
            .cycle()
            .take(decimals.len() * 1000)
            .map(|&v| Some(v as i128))
            .collect();
        let decimal_array = Arc::new(Decimal128Array::from(repeated_strings)) as ArrayRef;
        check_round_trip_encoding_of_data(vec![decimal_array], &test_cases, HashMap::new()).await;
    }

    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_miniblock_stress(
        #[values(false, true)] mixed_validity: bool,
        #[values(10, 100, 1500, 15000)] batch_size: u32,
        #[values(1000, 2000, 3000, 60000)] page_size: u64,
        #[values(
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        // Tests for strange page sizes and batch sizes and validity scenarios for miniblock

        // 10K integers, 100 per array, either all valid or mixed validity.
        let data = (0..100)
            .map(|_| {
                if mixed_validity {
                    Arc::new(Int32Array::from_iter(
                        (0..100).map(|i| if i % 2 == 0 { Some(i) } else { None }),
                    )) as Arc<dyn Array>
                } else {
                    Arc::new(Int32Array::from_iter_values(0..100)) as Arc<dyn Array>
                }
            })
            .collect::<Vec<_>>();

        let test_cases = TestCases::default()
            .with_page_sizes(vec![page_size])
            .with_batch_size(batch_size)
            .with_encoding(encoding);

        check_round_trip_encoding_of_data(data, &test_cases, HashMap::new()).await;
    }

    fn create_simple_fsl() -> FixedSizeListArray {
        // [[0, 1], NULL], [NULL, NULL], [[8, 9], [NULL, 11]]
        let items = Arc::new(Int32Array::from(vec![
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            None,
            None,
            None,
            None,
            Some(8),
            Some(9),
            None,
            Some(11),
        ]));
        let items_field = Arc::new(Field::new("item", DataType::Int32, true));
        let inner_list_nulls = BooleanBuffer::from(vec![true, false, false, false, true, true]);
        let inner_list = Arc::new(FixedSizeListArray::new(
            items_field.clone(),
            2,
            items,
            Some(NullBuffer::new(inner_list_nulls)),
        ));
        let inner_list_field = Arc::new(Field::new(
            "item",
            DataType::FixedSizeList(items_field, 2),
            true,
        ));
        FixedSizeListArray::new(inner_list_field, 2, inner_list, None)
    }

    #[test]
    fn test_fsl_value_compression_miniblock() {
        let sample_list = create_simple_fsl();

        let starting_data = DataBlock::from_array(sample_list.clone());

        let encoder = ValueEncoder::default();
        let (data, compression) =
            MiniBlockCompressor::compress(&encoder, miniblock_context(), starting_data).unwrap();

        assert_eq!(data.num_values, 3);
        assert_eq!(data.data.len(), 3);
        assert_eq!(data.chunks.len(), 1);
        assert_eq!(data.chunks[0].buffer_sizes.as_slice(), &[1, 2, 48]);
        assert_eq!(data.chunks[0].log_num_values, 0);

        let Compression::FixedSizeList(fsl) = compression.compression.unwrap() else {
            panic!()
        };

        let decompressor = ValueDecompressor::from_fsl(fsl.as_ref()).unwrap();

        let decompressed =
            MiniBlockDecompressor::decompress(&decompressor, data.data, data.num_values).unwrap();

        let decompressed = make_array(
            decompressed
                .into_arrow(sample_list.data_type().clone(), true)
                .unwrap(),
        );

        assert_eq!(decompressed.as_ref(), &sample_list);
    }

    fn wide_fixed_size_binary() -> ArrayRef {
        let wide_value = vec![0xABu8; 5000];
        Arc::new(
            arrow_array::FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                std::iter::repeat_n(Some(wide_value.as_slice()), 4),
                5000,
            )
            .unwrap(),
        )
    }

    fn wide_fixed_size_list_bool() -> ArrayRef {
        // A wide FSL<Boolean> is sub-byte, so it chunks eight values per word and the
        // smallest unit is 16 values rather than 2.
        let dimension = 4095;
        let values = arrow_array::BooleanArray::from(vec![false; dimension * 2]);
        let field = Arc::new(Field::new("item", DataType::Boolean, true));
        Arc::new(FixedSizeListArray::new(
            field,
            dimension as i32,
            Arc::new(values),
            None,
        ))
    }

    #[rstest::rstest]
    #[case::fixed_size_binary(wide_fixed_size_binary(), 2)]
    #[case::fixed_size_list_bool(wide_fixed_size_list_bool(), 16)]
    fn test_wide_value_miniblock_returns_error(
        #[case] array: ArrayRef,
        #[case] expected_min_values: u64,
    ) {
        let starting_data = DataBlock::from_array(array);

        let encoder = ValueEncoder::default();
        let result = MiniBlockCompressor::compress(&encoder, miniblock_context(), starting_data);

        let err = result.expect_err("wide values should not be encodable as miniblock");
        assert!(
            matches!(err, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("too wide for miniblock encoding"),
            "unexpected error message: {msg}"
        );
        assert!(
            msg.contains(&format!("{expected_min_values} values require")),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn test_fsl_value_compression_per_value() {
        let sample_list = create_simple_fsl();

        let starting_data = DataBlock::from_array(sample_list.clone());

        let encoder = ValueEncoder::default();
        let (data, compression) = PerValueCompressor::compress(&encoder, starting_data).unwrap();

        let PerValueDataBlock::Fixed(data) = data else {
            panic!()
        };

        assert_eq!(data.bits_per_value, 144);
        assert_eq!(data.num_values, 3);
        assert_eq!(data.data.len(), 18 * 3);

        let Compression::FixedSizeList(fsl) = compression.compression.unwrap() else {
            panic!()
        };

        let decompressor = ValueDecompressor::from_fsl(fsl.as_ref()).unwrap();

        let num_values = data.num_values;
        assert_eq!(
            FixedPerValueDecompressor::decoded_size_bytes(&decompressor, num_values),
            None,
            "nullable FSL output uses multiple buffers and requires the fallback estimate"
        );
        let decompressed =
            FixedPerValueDecompressor::decompress(&decompressor, data, num_values).unwrap();

        let decompressed = make_array(
            decompressed
                .into_arrow(sample_list.data_type().clone(), true)
                .unwrap(),
        );

        assert_eq!(decompressed.as_ref(), &sample_list);
    }

    /// A null-free nested FSL is flattened by `simple_per_value_fsl`; each value
    /// spans `outer * inner` leaves.
    #[rstest::rstest]
    #[case::outer_wider(22, 3)]
    #[case::inner_wider(3, 22)]
    fn test_nested_fsl_simple_per_value(#[case] outer_dim: i32, #[case] inner_dim: i32) {
        let num_rows = 3;
        let inner_field = Arc::new(Field::new("item", DataType::Int32, false));
        let leaf = Arc::new(Int32Array::from_iter_values(
            0..num_rows * outer_dim * inner_dim,
        )) as ArrayRef;
        let inner = Arc::new(FixedSizeListArray::new(
            inner_field.clone(),
            inner_dim,
            leaf,
            None,
        )) as ArrayRef;
        let outer = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new(
                "item",
                DataType::FixedSizeList(inner_field, inner_dim),
                false,
            )),
            outer_dim,
            inner,
            None,
        )) as ArrayRef;

        let encoder = ValueEncoder::default();
        let (data, compression) =
            PerValueCompressor::compress(&encoder, DataBlock::from_array(outer.clone())).unwrap();
        let PerValueDataBlock::Fixed(data) = data else {
            panic!()
        };
        assert_eq!(data.num_values, num_rows as u64);
        assert_eq!(data.bits_per_value, 32 * (outer_dim * inner_dim) as u64);

        let Compression::FixedSizeList(fsl) = compression.compression.unwrap() else {
            panic!()
        };
        let decompressor = ValueDecompressor::from_fsl(fsl.as_ref()).unwrap();
        let num_values = data.num_values;
        let decompressed =
            FixedPerValueDecompressor::decompress(&decompressor, data, num_values).unwrap();
        let decompressed = make_array(
            decompressed
                .into_arrow(outer.data_type().clone(), true)
                .unwrap(),
        );
        assert_eq!(decompressed.as_ref(), outer.as_ref());
    }

    #[test_log::test(tokio::test)]
    async fn test_fsl_all_null() {
        let items = new_null_array(&DataType::Int32, 12);
        let items_field = Arc::new(Field::new("item", DataType::Int32, true));
        let list_nulls = BooleanBuffer::from(vec![true, false, false, false, true, true]);
        let list_array =
            FixedSizeListArray::new(items_field, 2, items, Some(NullBuffer::new(list_nulls)));

        let test_cases = TestCases::default().with_structural_encodings();

        check_round_trip_encoding_of_data(vec![Arc::new(list_array)], &test_cases, HashMap::new())
            .await;
    }

    // A FixedSizeList of the Null type wrote fine but failed to read back, because the
    // decoder gave the Null child a validity buffer, which arrow-rs rejects.
    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_fsl_of_null_type(#[values(false, true)] has_outer_nulls: bool) {
        let items_field = Arc::new(Field::new("item", DataType::Null, true));
        let outer_nulls = has_outer_nulls.then(|| NullBuffer::from(vec![true, false, true]));
        let list_array =
            FixedSizeListArray::new(items_field, 2, Arc::new(NullArray::new(6)), outer_nulls);

        let test_cases = TestCases::default().with_structural_encodings();

        check_round_trip_encoding_of_data(vec![Arc::new(list_array)], &test_cases, HashMap::new())
            .await;
    }

    // Regression: nullable_per_value_fsl wrote bits_per_value=0 when the child block was
    // AllNull but the FSL had no outer null buffer (no ctrl-word bytes), making
    // total_bytes_per_value=0 and crashing the reader with "per-row byte width must be > 0".
    #[test_log::test(tokio::test)]
    async fn test_fsl_nullable_child_all_null_no_outer_nulls() {
        // FSL<nullable Float32, dim=4>, 2 outer rows, no outer null buffer, all 8 child
        // Float32 values are null.  DataBlock::from_arrays returns AllNull for the child,
        // which routes into nullable_per_value_fsl.  Without this fix the encoder writes
        // bits_per_value=0 and the decoder errors on read.
        let items = new_null_array(&DataType::Float32, 8);
        let items_field = Arc::new(Field::new("item", DataType::Float32, true));
        let fsl = FixedSizeListArray::new(items_field, 4, items, None);

        let test_cases = TestCases::default().with_structural_encodings();
        check_round_trip_encoding_of_data(vec![Arc::new(fsl)], &test_cases, HashMap::new()).await;
    }

    #[test_log::test(tokio::test)]
    async fn regress_list_fsl() {
        // This regresses a case where rows are large lists that span multiple
        // mini-block chunks which gives us some all-premable mini-block chunks.
        let offsets = ScalarBuffer::<i32>::from(vec![0, 393, 755, 1156, 1536]);
        let data = UInt8Array::from(vec![0; 1536 * 16]);
        let fsl_field = Arc::new(Field::new("item", DataType::UInt8, true));
        let fsl = FixedSizeListArray::new(fsl_field, 16, Arc::new(data), None);
        let list_field = Arc::new(Field::new("item", fsl.data_type().clone(), false));
        let list_arr = ListArray::new(list_field, OffsetBuffer::new(offsets), Arc::new(fsl), None);

        let test_cases = TestCases::default()
            .with_structural_encodings()
            .with_batch_size(1);

        check_round_trip_encoding_of_data(vec![Arc::new(list_arr)], &test_cases, HashMap::new())
            .await;
    }

    fn create_random_fsl() -> Arc<dyn Array> {
        // Several levels of def and multiple pages
        let inner = array::rand_type(&DataType::Int32).with_random_nulls(0.1);
        let list_one = array::cycle_vec(inner, Dimension::from(4)).with_random_nulls(0.1);
        let list_two = array::cycle_vec(list_one, Dimension::from(4)).with_random_nulls(0.1);
        let list_three = array::cycle_vec(list_two, Dimension::from(2));

        // Should be 256Ki rows ~ 1MiB of data
        let batch = gen_batch()
            .anon_col(list_three)
            .into_batch_rows(RowCount::from(8 * 1024))
            .unwrap();
        batch.column(0).clone()
    }

    #[test]
    fn fsl_value_miniblock_stress() {
        let sample_array = create_random_fsl();

        let starting_data = DataBlock::from_arrays(
            std::slice::from_ref(&sample_array),
            sample_array.len() as u64,
        );

        let encoder = ValueEncoder::default();
        let (data, compression) =
            MiniBlockCompressor::compress(&encoder, miniblock_context(), starting_data).unwrap();

        let Compression::FixedSizeList(fsl) = compression.compression.unwrap() else {
            panic!()
        };

        let decompressor = ValueDecompressor::from_fsl(fsl.as_ref()).unwrap();

        let decompressed =
            MiniBlockDecompressor::decompress(&decompressor, data.data, data.num_values).unwrap();

        let decompressed = make_array(
            decompressed
                .into_arrow(sample_array.data_type().clone(), true)
                .unwrap(),
        );

        assert_eq!(decompressed.as_ref(), sample_array.as_ref());
    }

    #[test]
    fn fsl_value_per_value_stress() {
        let sample_array = create_random_fsl();

        let starting_data = DataBlock::from_arrays(
            std::slice::from_ref(&sample_array),
            sample_array.len() as u64,
        );

        let encoder = ValueEncoder::default();
        let (data, compression) = PerValueCompressor::compress(&encoder, starting_data).unwrap();

        let Compression::FixedSizeList(fsl) = compression.compression.unwrap() else {
            panic!()
        };

        let decompressor = ValueDecompressor::from_fsl(fsl.as_ref()).unwrap();

        let PerValueDataBlock::Fixed(data) = data else {
            panic!()
        };

        let num_values = data.num_values;
        let decompressed =
            FixedPerValueDecompressor::decompress(&decompressor, data, num_values).unwrap();

        let decompressed = make_array(
            decompressed
                .into_arrow(sample_array.data_type().clone(), true)
                .unwrap(),
        );

        assert_eq!(decompressed.as_ref(), sample_array.as_ref());
    }

    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_fsl_nullable_items(
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        let mut generator =
            gen_batch()
                .with_seed(Seed::from(0))
                .anon_col(array::rand_vec_nullable::<UInt32Type>(
                    Dimension::from(128),
                    0.5,
                ));
        generator.with_random_nulls(0.2);
        let source = generator
            .into_batch_rows(RowCount::from(1026))
            .unwrap()
            .column(0)
            .clone();
        let test_cases = TestCases::default()
            .with_page_sizes(vec![4096])
            .with_encoding(encoding)
            .with_batch_size(257)
            .with_range(510..515)
            .with_indices(vec![0, 511, 512, 1024]);

        check_round_trip_encoding_of_data(
            vec![source.slice(1, 512), source.slice(513, 513)],
            &test_cases,
            HashMap::new(),
        )
        .await;
    }

    #[test_log::test(tokio::test)]
    async fn test_value_encoding_verification() {
        use std::collections::HashMap;

        let test_cases = TestCases::default()
            .with_expected_encoding("flat")
            .with_structural_encodings();

        // Test both explicit configuration and automatic fallback scenarios
        // 1. Test explicit "none" compression to force flat encoding
        // Also explicitly disable BSS to ensure value encoding is tested
        let mut metadata_explicit = HashMap::new();
        metadata_explicit.insert("lance-encoding:compression".to_string(), "none".to_string());
        metadata_explicit.insert("lance-encoding:bss".to_string(), "off".to_string());

        let arr_explicit =
            Arc::new(Int32Array::from((0..1000).collect::<Vec<i32>>())) as Arc<dyn Array>;
        check_round_trip_encoding_of_data(vec![arr_explicit], &test_cases, metadata_explicit).await;

        // 2. Test automatic fallback to flat encoding when bitpacking conditions aren't met
        // Use unique values to avoid RLE encoding
        // Explicitly disable BSS to ensure value encoding is tested
        let mut metadata = HashMap::new();
        metadata.insert("lance-encoding:bss".to_string(), "off".to_string());

        let arr_fallback = Arc::new(Int32Array::from(
            (0..100).map(|i| i * 73 + 19).collect::<Vec<i32>>(),
        )) as Arc<dyn Array>;
        check_round_trip_encoding_of_data(vec![arr_fallback], &test_cases, metadata).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_mixed_page_validity() {
        let no_nulls = Arc::new(Int32Array::from_iter_values([1, 2]));
        let has_nulls = Arc::new(Int32Array::from_iter([Some(3), None, Some(5)]));

        let test_cases = TestCases::default().with_page_sizes(vec![1]);
        check_round_trip_encoding_of_data(vec![no_nulls, has_nulls], &test_cases, HashMap::new())
            .await;
    }

    #[rstest::rstest]
    #[case::unaligned_dim_7(7)]
    #[case::byte_aligned_dim_8(8)]
    #[case::unaligned_dim_56(56)]
    #[case::wide_unaligned_dim_57(57)]
    #[test_log::test(tokio::test)]
    async fn test_fsl_unzip_decompress_single_validity_layer(#[case] dim: i32) {
        let num_rows = 37usize;
        let values: Vec<Option<i32>> = (0..(num_rows * dim as usize))
            .map(|i| {
                if i % 5 == 2 {
                    None
                } else {
                    Some(i as i32 * 3 - 7)
                }
            })
            .collect();
        let item_field = Arc::new(arrow_schema::Field::new("item", DataType::Int32, true));
        let fsl = Arc::new(
            arrow_array::FixedSizeListArray::try_new(
                item_field,
                dim,
                Arc::new(Int32Array::from(values)),
                None,
            )
            .unwrap(),
        ) as Arc<dyn Array>;
        let mut metadata = HashMap::new();
        metadata.insert("lance-encoding:compression".to_string(), "lz4".to_string());
        let test_cases = TestCases::default()
            .with_encoding(TestEncoding::StructuralSparse)
            .with_page_sizes(vec![4096]);
        check_round_trip_encoding_of_data(vec![fsl], &test_cases, metadata).await;
    }

    #[test]
    fn test_flat_decompress_single_u16_validates_full_buffer_length() {
        use crate::compression::BlockDecompressor;
        use lance_core::Error;

        let decompressor =
            ValueDecompressor::from_flat(&crate::format::metadata::Flat { bits_per_value: 16 });
        let valid: Vec<u8> = [10u16, 20, 30, 40]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(
            BlockDecompressor::decompress_single_u16(&decompressor, &valid, 4, 1)
                .unwrap()
                .unwrap(),
            20
        );

        // Truncated buffer where index 0 is still in-bounds must be rejected.
        let truncated = &valid[..6];
        let err = BlockDecompressor::decompress_single_u16(&decompressor, truncated, 4, 0)
            .unwrap()
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");

        // Oversized buffer where index 0 is in-bounds must also be rejected.
        let mut oversized = valid.clone();
        oversized.extend_from_slice(&[0u8, 0u8]);
        let err = BlockDecompressor::decompress_single_u16(&decompressor, &oversized, 4, 0)
            .unwrap()
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");

        // Overflowing num_values must error cleanly instead of overflowing index * 2.
        let err = BlockDecompressor::decompress_single_u16(&decompressor, &valid, u64::MAX, 0)
            .unwrap()
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
    }
}
