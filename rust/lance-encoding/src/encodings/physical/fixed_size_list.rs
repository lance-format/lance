// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;

use arrow_buffer::BooleanBufferBuilder;
use arrow_schema::DataType;
use lance_core::{Error, Result};

#[cfg(feature = "bitpacking")]
use super::bitpacking::InlineBitpacking;
use super::bitpacking::OutOfLineBitpacking;
use super::block::CompressionConfig;
use super::general::GeneralMiniBlockDecompressor;
#[cfg(feature = "bitpacking")]
use super::shifted_bitpacking::ShiftedBitpacking;
use super::value::{ValueDecompressor, validate_fixed_buffer};
use crate::buffer::LanceBuffer;
use crate::compression::{
    BlockDecompressor, DecompressionStrategy, FixedPerValueDecompressor, MiniBlockDecompressor,
    compression_name,
};
use crate::data::{
    AllNullDataBlock, BlockInfo, DataBlock, DataBlockBuilder, FixedSizeListBlock,
    FixedWidthDataBlock, NullableDataBlock,
};
use crate::encodings::logical::primitive::miniblock::MiniBlockChunk;
use crate::format::{EncodingUtils, metadata, metadata::compressive_encoding::Compression};

#[cfg(feature = "bitpacking")]
pub mod bitpacking;
pub mod miniblock;
#[cfg(feature = "bitpacking")]
mod shifted;

#[derive(Debug)]
pub(super) struct FixedSizeListLayer {
    pub(super) dimension: u64,
    pub(super) cumulative_dimension: u64,
    pub(super) has_validity: bool,
}

#[derive(Debug, Default)]
pub struct FixedSizeListShape {
    pub(super) layers: Vec<FixedSizeListLayer>,
}

impl FixedSizeListShape {
    pub(super) fn parse(mut description: &metadata::FixedSizeList) -> Result<(Self, &Compression)> {
        let mut layers = Vec::new();
        let mut cumulative_dimension = 1_u64;
        loop {
            let dimension = description.items_per_value;
            if dimension == 0 {
                return Err(Error::invalid_input("FSL dimension must be positive"));
            }
            cumulative_dimension = cumulative_dimension
                .checked_mul(dimension)
                .ok_or_else(|| Error::invalid_input("FSL dimension product overflows"))?;
            layers.push(FixedSizeListLayer {
                dimension,
                cumulative_dimension,
                has_validity: description.has_validity,
            });
            let leaf = description
                .values
                .as_deref()
                .and_then(|values| values.compression.as_ref())
                .ok_or_else(|| {
                    Error::invalid_input("FSL encoding missing inner compression field")
                })?;
            match leaf {
                Compression::FixedSizeList(inner) => description = inner,
                _ => return Ok((Self { layers }, leaf)),
            }
        }
    }

    /// Whether the innermost leaf of `description` is shifted bitpacking, which
    /// must not be wrapped in an outer `General` row frame.
    pub(crate) fn has_shifted_bitpacking_leaf(description: &metadata::FixedSizeList) -> bool {
        Self::parse(description)
            .is_ok_and(|(_, leaf)| matches!(leaf, Compression::ShiftedBitpacking(_)))
    }

    pub(super) fn dimension(&self) -> u64 {
        self.layers
            .last()
            .map_or(1, |layer| layer.cumulative_dimension)
    }

    pub(super) fn validity_layers(&self) -> impl DoubleEndedIterator<Item = &FixedSizeListLayer> {
        self.layers.iter().filter(|layer| layer.has_validity)
    }

    pub(super) fn row_validity_bytes(&self) -> Result<u64> {
        self.validity_layers().try_fold(0_u64, |bytes, layer| {
            bytes
                .checked_add(layer.cumulative_dimension.div_ceil(8))
                .ok_or_else(|| Error::invalid_input("FSL validity size overflows"))
        })
    }

    fn leaf_items(&self, num_rows: u64) -> Result<u64> {
        num_rows
            .checked_mul(self.dimension())
            .ok_or_else(|| Error::invalid_input("FSL child value count overflows"))
    }

    fn wrap(&self, mut block: DataBlock, validity: Vec<LanceBuffer>) -> Result<DataBlock> {
        let mut validity = validity.into_iter().rev();
        for layer in self.layers.iter().rev() {
            if layer.has_validity {
                block = DataBlock::Nullable(NullableDataBlock {
                    data: Box::new(block),
                    nulls: validity
                        .next()
                        .ok_or_else(|| Error::internal("Missing decoded FSL validity buffer"))?,
                    block_info: BlockInfo::new(),
                });
            }
            block = DataBlock::FixedSizeList(FixedSizeListBlock {
                child: Box::new(block),
                dimension: layer.dimension,
            });
        }
        Ok(block)
    }
}

/// The physical leaf and the outer-to-inner validity buffers of a list page.
pub struct FixedSizeListValues<'a> {
    shape: FixedSizeListShape,
    validity: Vec<&'a LanceBuffer>,
    leaf: FixedWidthDataBlock,
    num_rows: u64,
    /// Whether every masked leaf item has been cleared to zero for bitpacking.
    #[cfg(feature = "bitpacking")]
    is_normalized: bool,
}

impl<'a> FixedSizeListValues<'a> {
    pub(crate) fn try_new(data: &'a DataBlock) -> Result<Option<Self>> {
        let mut shape = FixedSizeListShape::default();
        let mut validity = Vec::new();
        let mut child = data;
        let mut dimension = 1_u64;
        while let DataBlock::FixedSizeList(list) = child {
            if list.dimension == 0 {
                return Ok(None);
            }
            dimension = dimension
                .checked_mul(list.dimension)
                .ok_or_else(|| Error::invalid_input("FSL dimension product overflows"))?;
            child = list.child.as_ref();
            let has_validity = if let DataBlock::Nullable(nullable) = child {
                validity.push(&nullable.nulls);
                child = nullable.data.as_ref();
                true
            } else {
                false
            };
            shape.layers.push(FixedSizeListLayer {
                dimension: list.dimension,
                cumulative_dimension: dimension,
                has_validity,
            });
        }
        // The regular value encoder handles bools, wide words, and all-null children.
        let DataBlock::FixedWidth(leaf) = child else {
            return Ok(None);
        };
        if shape.layers.is_empty() || !matches!(leaf.bits_per_value, 8 | 16 | 32 | 64) {
            return Ok(None);
        }
        let num_rows = leaf.num_values / dimension;
        if num_rows == 0 {
            return Ok(None);
        }
        if !leaf.num_values.is_multiple_of(dimension) {
            return Err(Error::internal(format!(
                "FSL leaf count {} does not match row dimension {dimension}",
                leaf.num_values,
            )));
        }
        Ok(Some(Self {
            shape,
            validity,
            leaf: leaf.clone(),
            num_rows,
            #[cfg(feature = "bitpacking")]
            is_normalized: false,
        }))
    }

    pub(crate) fn leaf_block(&self) -> FixedWidthDataBlock {
        self.leaf.clone()
    }

    pub(crate) fn leaf_data_len(&self) -> usize {
        self.leaf.data.len()
    }

    fn encoding(&self, leaf: metadata::CompressiveEncoding) -> metadata::CompressiveEncoding {
        self.shape
            .layers
            .iter()
            .rev()
            .fold(leaf, |encoding, layer| {
                EncodingUtils::fsl(layer.dimension, layer.has_validity, encoding)
            })
    }

    fn validity_bytes(&self, rows: u64) -> impl Iterator<Item = u64> + '_ {
        self.shape
            .validity_layers()
            .map(move |layer| rows.saturating_mul(layer.cumulative_dimension).div_ceil(8))
    }

    fn compress_validity(&self, chunks: &[MiniBlockChunk]) -> Vec<LanceBuffer> {
        if self.validity.is_empty() {
            return Vec::new();
        }
        let mut validity: Vec<_> = self
            .validity
            .iter()
            .map(|bitmap| Vec::with_capacity(bitmap.len()))
            .collect();
        let mut row_offset = 0;
        for chunk in chunks {
            let rows = chunk.num_values(row_offset, self.num_rows);
            for ((layer, bitmap), output) in self
                .shape
                .validity_layers()
                .zip(&self.validity)
                .zip(&mut validity)
            {
                let dimension = layer.cumulative_dimension;
                let bitmap = bitmap.bit_slice_le_with_length(
                    (row_offset * dimension) as usize,
                    (rows * dimension) as usize,
                );
                output.extend_from_slice(&bitmap);
            }
            row_offset += rows;
        }
        validity.into_iter().map(LanceBuffer::from).collect()
    }
}

/// Check a planar list descriptor against the type of its terminal field.
pub fn validate_fixed_size_list_type(
    encoding: &metadata::CompressiveEncoding,
    mut data_type: &DataType,
) -> Result<()> {
    fn root_list(encoding: &metadata::CompressiveEncoding) -> Option<&metadata::FixedSizeList> {
        match encoding.compression.as_ref()? {
            Compression::FixedSizeList(list) => Some(list),
            Compression::General(general) => root_list(general.values.as_deref()?),
            Compression::Pcodec(pcodec) => root_list(pcodec.values.as_deref()?),
            Compression::AxisDelta(delta) => root_list(delta.values.as_deref()?),
            _ => None,
        }
    }

    let Some(list) = root_list(encoding) else {
        return Ok(());
    };
    let (shape, leaf) = FixedSizeListShape::parse(list)?;
    for layer in shape.layers {
        let DataType::FixedSizeList(child, dimension) = data_type else {
            return Err(Error::invalid_input(format!(
                "FSL descriptor requires a fixed-size list of dimension {}, found {data_type}",
                layer.dimension
            )));
        };
        if u64::try_from(*dimension).ok() != Some(layer.dimension) {
            return Err(Error::invalid_input(format!(
                "FSL descriptor dimension {} does not match field dimension {dimension}",
                layer.dimension
            )));
        }
        data_type = child.data_type();
    }
    fn leaf_width(leaf: &Compression) -> Option<u64> {
        let values = match leaf {
            Compression::Flat(flat) => return Some(flat.bits_per_value),
            Compression::InlineBitpacking(bitpacking) => {
                return Some(bitpacking.uncompressed_bits_per_value);
            }
            Compression::OutOfLineBitpacking(bitpacking) => {
                return Some(bitpacking.uncompressed_bits_per_value);
            }
            Compression::Alp(alp) => return Some(alp.bits_per_value.into()),
            Compression::ByteStreamSplit(bss) => return Some(bss.bits_per_value),
            Compression::ShiftedBitpacking(bitpacking) => {
                return Some(bitpacking.uncompressed_bits_per_value);
            }
            Compression::Rle(rle) => &rle.values,
            Compression::General(general) => &general.values,
            _ => return None,
        };
        leaf_width(values.as_deref()?.compression.as_ref()?)
    }

    // Null Constant can describe an entire child subtree.
    if matches!(leaf, Compression::Constant(constant) if constant.value.is_none()) {
        return Ok(());
    }
    let actual = leaf_width(leaf);
    let width_matches = match data_type {
        DataType::Boolean => matches!(actual, Some(1 | 8)),
        DataType::FixedSizeBinary(bytes) => u64::try_from(*bytes)
            .ok()
            .is_some_and(|bytes| actual == Some(bytes * 8)),
        _ => data_type
            .primitive_width()
            .is_some_and(|bytes| actual == Some(bytes as u64 * 8)),
    };
    if width_matches {
        return Ok(());
    }
    Err(Error::invalid_input(format!(
        "FSL leaf width {actual:?} does not match field type {data_type}"
    )))
}

/// The leaf part of a planar FSL mini-block. Scalar codecs keep their existing
/// buffer contracts. Bitpacking's chunk-local framing is specific to this position.
#[derive(Debug)]
enum MiniBlockLeaf {
    Null,
    Codec(Box<dyn MiniBlockDecompressor>),
    OutOfLine(OutOfLineBitpacking),
    #[cfg(feature = "bitpacking")]
    Inline(InlineBitpacking, u64),
    /// Valid only directly inside the FSL layers, never inside `General`.
    #[cfg(feature = "bitpacking")]
    Shifted(ShiftedBitpacking),
}

impl MiniBlockLeaf {
    fn try_new(leaf: &Compression, strategy: &dyn DecompressionStrategy) -> Result<Self> {
        match leaf {
            Compression::Constant(constant) if constant.value.is_none() => Ok(Self::Null),
            Compression::OutOfLineBitpacking(description) => {
                Ok(Self::OutOfLine(OutOfLineBitpacking::from_fsl(description)?))
            }
            #[cfg(feature = "bitpacking")]
            Compression::InlineBitpacking(description) => {
                let width = description.uncompressed_bits_per_value;
                if !matches!(width, 8 | 16 | 32 | 64) || description.values.is_some() {
                    return Err(Error::invalid_input(
                        "FSL inline bitpacking requires an 8, 16, 32, or 64-bit width and no child encoding",
                    ));
                }
                Ok(Self::Inline(
                    InlineBitpacking::from_description(description),
                    width,
                ))
            }
            #[cfg(not(feature = "bitpacking"))]
            Compression::InlineBitpacking(_) => Err(Error::not_supported_source(
                "this runtime was not built with bitpacking support".into(),
            )),
            #[cfg(feature = "bitpacking")]
            Compression::ShiftedBitpacking(description) => Ok(Self::Shifted(
                ShiftedBitpacking::from_description(description)?,
            )),
            #[cfg(not(feature = "bitpacking"))]
            Compression::ShiftedBitpacking(_) => Err(Error::not_supported_source(
                "this runtime was not built with bitpacking support".into(),
            )),
            Compression::Flat(_)
            | Compression::Rle(_)
            | Compression::ByteStreamSplit(_)
            | Compression::Alp(_) => {
                let encoding = metadata::CompressiveEncoding {
                    compression: Some(leaf.clone()),
                };
                Ok(Self::Codec(
                    strategy.create_miniblock_decompressor(&encoding, strategy)?,
                ))
            }
            other => Err(Error::invalid_input(format!(
                "Unsupported FSL mini-block leaf encoding: {}",
                compression_name(other)
            ))),
        }
    }
}

impl MiniBlockLeaf {
    fn decompress_and_slice(
        &self,
        buffers: Vec<LanceBuffer>,
        num_items: u64,
        range: Range<u64>,
    ) -> Result<DataBlock> {
        let selected = range.end - range.start;
        let leaf = self.decompress(buffers, num_items)?;
        let mut builder = DataBlockBuilder::with_capacity_estimate(
            self.decoded_size_bytes(selected).unwrap_or(64),
        );
        builder.append(&leaf, range)?;
        Ok(builder.finish())
    }
}

impl MiniBlockDecompressor for MiniBlockLeaf {
    fn num_buffers(&self) -> usize {
        match self {
            Self::Null => 0,
            Self::Codec(codec) => codec.num_buffers(),
            _ => 1,
        }
    }

    fn allocates_output(&self) -> bool {
        match self {
            Self::Codec(codec) => codec.allocates_output(),
            _ => true,
        }
    }

    fn decoded_size_bytes(&self, num_items: u64) -> Option<u64> {
        match self {
            Self::Null => Some(0),
            Self::Codec(codec) => codec.decoded_size_bytes(num_items),
            Self::OutOfLine(codec) => num_items.checked_mul(codec.decoded_bits_per_item() / 8),
            #[cfg(feature = "bitpacking")]
            Self::Inline(_, width) => num_items.checked_mul(width / 8),
            #[cfg(feature = "bitpacking")]
            Self::Shifted(codec) => num_items.checked_mul(codec.bits_per_value() / 8),
        }
    }

    fn decompress(&self, buffers: Vec<LanceBuffer>, num_items: u64) -> Result<DataBlock> {
        match self {
            Self::Null => Ok(DataBlock::AllNull(AllNullDataBlock {
                num_values: num_items,
            })),
            Self::Codec(codec) => codec.decompress(buffers, num_items),
            Self::OutOfLine(codec) => codec.decompress(buffers.into_iter().next(), num_items),
            #[cfg(feature = "bitpacking")]
            Self::Inline(_, _) => self.decompress_range(buffers, num_items, 0..num_items),
            #[cfg(feature = "bitpacking")]
            Self::Shifted(codec) => {
                let [packed] = buffers.as_slice() else {
                    return Err(Error::corrupt_file_named(
                        "mini-block",
                        format!(
                            "FSL shifted bitpacking leaf has {} buffers, expected 1",
                            buffers.len()
                        ),
                    ));
                };
                codec
                    .decompress(packed, num_items)
                    .map(DataBlock::FixedWidth)
            }
        }
    }

    fn decompress_range(
        &self,
        buffers: Vec<LanceBuffer>,
        num_items: u64,
        range: Range<u64>,
    ) -> Result<DataBlock> {
        let selected = range.end - range.start;
        match self {
            Self::Null => Ok(DataBlock::AllNull(AllNullDataBlock {
                num_values: selected,
            })),
            Self::Codec(codec) => codec.decompress_range(buffers, num_items, range),
            // Neither format can locate an item without unpacking its block.
            #[cfg(feature = "bitpacking")]
            Self::Shifted(_) => self.decompress_and_slice(buffers, num_items, range),
            Self::OutOfLine(_) => self.decompress_and_slice(buffers, num_items, range),
            #[cfg(feature = "bitpacking")]
            Self::Inline(codec, _) => codec.decompress_fsl_leaf_range(
                buffers.into_iter().next().ok_or_else(|| {
                    Error::invalid_input("FSL inline bitpacking requires a leaf buffer")
                })?,
                num_items,
                range,
            ),
        }
    }
}

/// Chunked planar values store validity separately from the leaf codec's buffers.
#[derive(Debug)]
pub struct FixedSizeListMiniBlockDecompressor {
    shape: FixedSizeListShape,
    leaf: MiniBlockLeaf,
    num_validity_buffers: usize,
}

impl FixedSizeListMiniBlockDecompressor {
    pub fn try_new(
        description: &metadata::FixedSizeList,
        strategy: &dyn DecompressionStrategy,
    ) -> Result<Self> {
        let (shape, leaf) = FixedSizeListShape::parse(description)?;
        let leaf = if let Compression::General(general) = leaf {
            let values = general
                .values
                .as_deref()
                .and_then(|values| values.compression.as_ref())
                .ok_or_else(|| {
                    Error::invalid_input("General FSL mini-block leaf is missing its values codec")
                })?;
            if matches!(values, Compression::ShiftedBitpacking(_)) {
                return Err(Error::invalid_input(
                    "Shifted bitpacking cannot be wrapped in General compression",
                ));
            }
            let inner = MiniBlockLeaf::try_new(values, strategy)?;
            if inner.num_buffers() == 0 {
                return Err(Error::invalid_input(
                    "General FSL mini-block leaf requires a payload",
                ));
            }
            let compression = general.compression.as_ref().ok_or_else(|| {
                Error::invalid_input(
                    "General FSL mini-block leaf is missing its compression config",
                )
            })?;
            let config =
                CompressionConfig::new(compression.scheme().try_into()?, compression.level);
            MiniBlockLeaf::Codec(Box::new(GeneralMiniBlockDecompressor::new(
                Box::new(inner),
                config,
            )))
        } else {
            MiniBlockLeaf::try_new(leaf, strategy)?
        };
        let num_validity_buffers = shape.validity_layers().count();
        Ok(Self {
            shape,
            leaf,
            num_validity_buffers,
        })
    }

    fn validate_buffer_count(&self, buffers: &[LanceBuffer]) -> Result<()> {
        if buffers.len() != self.num_buffers() {
            return Err(Error::corrupt_file_named(
                "mini-block",
                format!(
                    "FSL chunk has {} value buffers, expected {}",
                    buffers.len(),
                    self.num_buffers()
                ),
            ));
        }
        Ok(())
    }

    fn wrap_leaf(
        &self,
        leaf: DataBlock,
        num_items: u64,
        validity: Vec<LanceBuffer>,
    ) -> Result<DataBlock> {
        match &leaf {
            DataBlock::FixedWidth(values)
                if values.num_values == num_items && values.bits_per_value > 0 =>
            {
                validate_fixed_buffer(&values.data, num_items, values.bits_per_value)?;
            }
            DataBlock::AllNull(_) if matches!(self.leaf, MiniBlockLeaf::Null) => {}
            other => {
                return Err(Error::corrupt_file_named(
                    "mini-block",
                    format!(
                        "FSL leaf must decode {num_items} fixed-width items, got {} {} items",
                        other.num_values(),
                        other.name()
                    ),
                ));
            }
        }
        self.shape.wrap(leaf, validity)
    }
}

impl MiniBlockDecompressor for FixedSizeListMiniBlockDecompressor {
    fn num_buffers(&self) -> usize {
        self.num_validity_buffers + self.leaf.num_buffers()
    }

    fn allocates_output(&self) -> bool {
        self.num_validity_buffers == 0 && self.leaf.allocates_output()
    }

    fn decoded_size_bytes(&self, num_rows: u64) -> Option<u64> {
        if self.num_validity_buffers != 0 {
            return None;
        }
        self.leaf
            .decoded_size_bytes(self.shape.leaf_items(num_rows).ok()?)
    }

    fn decompress(&self, mut buffers: Vec<LanceBuffer>, num_rows: u64) -> Result<DataBlock> {
        self.validate_buffer_count(&buffers)?;
        let num_items = self.shape.leaf_items(num_rows)?;
        for (buffer, layer) in buffers.iter().zip(self.shape.validity_layers()) {
            // The final leaf count was checked above and bounds every layer's count.
            validate_fixed_buffer(buffer, num_rows * layer.cumulative_dimension, 1)?;
        }
        let leaf_buffers = buffers.split_off(self.num_validity_buffers);
        let leaf = self.leaf.decompress(leaf_buffers, num_items)?;
        self.wrap_leaf(leaf, num_items, buffers)
    }

    fn decompress_range(
        &self,
        buffers: Vec<LanceBuffer>,
        num_rows: u64,
        range: Range<u64>,
    ) -> Result<DataBlock> {
        if range.start > range.end || range.end > num_rows {
            return Err(Error::corrupt_file_named(
                "mini-block",
                format!("FSL mini-block selection {range:?} exceeds {num_rows} rows"),
            ));
        }
        if range == (0..num_rows) {
            return self.decompress(buffers, num_rows);
        }
        if self.num_validity_buffers != 0 {
            let block = self.decompress(buffers, num_rows)?;
            let mut builder = DataBlockBuilder::with_capacity_estimate(64);
            builder.append(&block, range)?;
            return Ok(builder.finish());
        }

        self.validate_buffer_count(&buffers)?;
        let num_items = self.shape.leaf_items(num_rows)?;
        // Both ends are bounded by the checked count of items in the chunk.
        let items = range.start * self.shape.dimension()..range.end * self.shape.dimension();
        let selected = items.end - items.start;
        let leaf = self.leaf.decompress_range(buffers, num_items, items)?;
        self.wrap_leaf(leaf, selected, Vec::new())
    }
}

/// A leaf codec that packs each fixed zipped row as an independent sequence.
#[derive(Debug)]
enum ZippedLeaf {
    OutOfLine(OutOfLineBitpacking),
    #[cfg(feature = "bitpacking")]
    Shifted(ShiftedBitpacking),
}

impl ZippedLeaf {
    fn packed_row_bytes(&self, items_per_row: u64) -> Result<u64> {
        match self {
            Self::OutOfLine(leaf) => leaf.packed_row_bytes(items_per_row),
            #[cfg(feature = "bitpacking")]
            Self::Shifted(leaf) => leaf.packed_bytes(items_per_row),
        }
    }

    fn decoded_bits_per_item(&self) -> u64 {
        match self {
            Self::OutOfLine(leaf) => leaf.decoded_bits_per_item(),
            #[cfg(feature = "bitpacking")]
            Self::Shifted(leaf) => leaf.bits_per_value(),
        }
    }

    fn decompress_rows<'a>(
        &self,
        rows: impl ExactSizeIterator<Item = &'a [u8]>,
        items_per_row: u64,
    ) -> Result<FixedWidthDataBlock> {
        match self {
            Self::OutOfLine(leaf) => leaf.decompress_rows(rows, items_per_row),
            #[cfg(feature = "bitpacking")]
            Self::Shifted(leaf) => leaf.decompress_rows(rows, items_per_row),
        }
    }
}

/// Fixed zipped rows pack the leaf items of each row independently.
#[derive(Debug)]
struct BitpackedFixedSizeListDecompressor {
    shape: FixedSizeListShape,
    leaf: ZippedLeaf,
    validity_bytes_per_row: u64,
    bits_per_row: u64,
}

pub fn create_fixed_size_list_per_value_decompressor(
    description: &metadata::FixedSizeList,
) -> Result<Box<dyn FixedPerValueDecompressor>> {
    let (shape, encoding) = FixedSizeListShape::parse(description)?;
    let leaf = match encoding {
        Compression::OutOfLineBitpacking(description) => {
            ZippedLeaf::OutOfLine(OutOfLineBitpacking::from_fsl(description)?)
        }
        #[cfg(feature = "bitpacking")]
        Compression::ShiftedBitpacking(description) => {
            ZippedLeaf::Shifted(ShiftedBitpacking::from_description(description)?)
        }
        #[cfg(not(feature = "bitpacking"))]
        Compression::ShiftedBitpacking(_) => {
            return Err(Error::not_supported_source(
                "this runtime was not built with bitpacking support".into(),
            ));
        }
        _ => {
            return Ok(Box::new(ValueDecompressor::from_fsl_shape(
                shape, encoding,
            )?));
        }
    };
    let validity_bytes_per_row = shape.row_validity_bytes()?;
    let bits_per_row = leaf
        .packed_row_bytes(shape.dimension())?
        .checked_add(validity_bytes_per_row)
        .and_then(|bytes| bytes.checked_mul(8))
        .filter(|bits| *bits > 0)
        .ok_or_else(|| {
            Error::invalid_input("FSL fixed zipped row width must be positive and fit in u64")
        })?;
    Ok(Box::new(BitpackedFixedSizeListDecompressor {
        shape,
        leaf,
        validity_bytes_per_row,
        bits_per_row,
    }))
}

impl FixedPerValueDecompressor for BitpackedFixedSizeListDecompressor {
    fn decoded_size_bound(&self, num_rows: u64) -> Option<u64> {
        self.shape
            .leaf_items(num_rows)
            .ok()?
            .checked_mul(self.leaf.decoded_bits_per_item() / 8)?
            .checked_add(num_rows.checked_mul(self.validity_bytes_per_row)?)
    }

    fn bits_per_value(&self) -> u64 {
        self.bits_per_row
    }

    fn decoded_size_bytes(&self, num_rows: u64) -> Option<u64> {
        if self.validity_bytes_per_row != 0 {
            return None;
        }
        self.shape
            .leaf_items(num_rows)
            .ok()?
            .checked_mul(self.leaf.decoded_bits_per_item() / 8)
    }

    fn decompress(&self, data: FixedWidthDataBlock, num_rows: u64) -> Result<DataBlock> {
        let num_items = self.shape.leaf_items(num_rows)?;
        if data.bits_per_value != self.bits_per_row || data.num_values != num_rows {
            return Err(Error::corrupt_file_named(
                "full_zip_layout",
                format!(
                    "FSL payload describes {} rows of {} bits, expected {num_rows} rows of {} bits",
                    data.num_values, data.bits_per_value, self.bits_per_row
                ),
            ));
        }
        validate_fixed_buffer(&data.data, num_rows, self.bits_per_row)?;
        let row_bytes = usize::try_from(self.bits_per_row / 8)
            .map_err(|_| Error::invalid_input("FSL row width exceeds usize"))?;
        let validity_bytes = usize::try_from(self.validity_bytes_per_row)
            .map_err(|_| Error::invalid_input("FSL row validity width exceeds usize"))?;
        let rows = data.data.chunks_exact(row_bytes);
        let values = self.leaf.decompress_rows(
            rows.clone().map(|row| &row[validity_bytes..]),
            self.shape.dimension(),
        )?;
        validate_fixed_buffer(&values.data, num_items, values.bits_per_value)?;

        let mut validity = Vec::new();
        let mut layer_offset = 0;
        for layer in self.shape.validity_layers() {
            let count = usize::try_from(num_rows * layer.cumulative_dimension)
                .map_err(|_| Error::invalid_input("FSL validity count exceeds usize"))?;
            let bits_per_row = usize::try_from(layer.cumulative_dimension)
                .map_err(|_| Error::invalid_input("FSL validity width exceeds usize"))?;
            let next_offset = layer_offset + bits_per_row.div_ceil(8);
            let mut builder = BooleanBufferBuilder::new(count);
            for row in rows.clone() {
                builder.append_packed_range(0..bits_per_row, &row[layer_offset..next_offset]);
            }
            validity.push(LanceBuffer::from(builder.finish().into_inner()));
            layer_offset = next_offset;
        }
        self.shape.wrap(DataBlock::FixedWidth(values), validity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compression::{DefaultDecompressionStrategy, PlanarDecompressionStrategy};
    use arrow_array::make_array;
    use arrow_schema::Field;
    use rstest::rstest;
    use std::sync::Arc;

    #[derive(Debug)]
    struct RangeCheckingLeaf {
        flat: ValueDecompressor,
        num_items: u64,
        expected_range: Option<Range<u64>>,
    }

    impl MiniBlockDecompressor for RangeCheckingLeaf {
        fn decompress(&self, data: Vec<LanceBuffer>, num_items: u64) -> Result<DataBlock> {
            assert!(self.expected_range.is_none());
            assert_eq!(num_items, self.num_items);
            MiniBlockDecompressor::decompress(&self.flat, data, num_items)
        }

        fn decompress_range(
            &self,
            data: Vec<LanceBuffer>,
            num_items: u64,
            range: Range<u64>,
        ) -> Result<DataBlock> {
            assert_eq!(self.expected_range.as_ref(), Some(&range));
            assert_eq!(num_items, self.num_items);
            self.flat.decompress_range(data, num_items, range)
        }
    }

    #[rstest]
    #[case::single(&[3], false)]
    #[case::nested(&[3, 5], false)]
    #[case::child_validity(&[3, 5], true)]
    fn fsl_miniblock_range_matches_full_slice(
        #[case] dimensions: &[i32],
        #[case] has_validity: bool,
    ) {
        let rows = 11;
        let dimension = dimensions.iter().map(|&dim| dim as u64).product::<u64>();
        let num_items = rows * dimension;
        let mut encoding = EncodingUtils::flat(32, None);
        let mut data_type = DataType::UInt32;
        for (index, &dimension) in dimensions.iter().enumerate().rev() {
            let nullable_child = has_validity && index + 1 == dimensions.len();
            encoding = EncodingUtils::fsl(dimension as u64, nullable_child, encoding);
            data_type = DataType::FixedSizeList(
                Arc::new(Field::new("item", data_type, nullable_child)),
                dimension,
            );
        }
        let Some(Compression::FixedSizeList(description)) = &encoding.compression else {
            panic!("expected FSL descriptor");
        };
        let mut buffers = Vec::new();
        if has_validity {
            buffers.push(LanceBuffer::from(vec![
                0b1011_0101;
                num_items.div_ceil(8) as usize
            ]));
        }
        buffers.push(LanceBuffer::reinterpret_vec(
            (0..num_items as u32).collect(),
        ));
        let strategy = DefaultDecompressionStrategy::default();
        let planar = PlanarDecompressionStrategy::new(&strategy);
        let mut decoder =
            FixedSizeListMiniBlockDecompressor::try_new(description, &planar).unwrap();
        let full = decoder.decompress(buffers.clone(), rows).unwrap();
        let expected = make_array(full.into_arrow(data_type.clone(), true).unwrap());
        let selected = 5..8;
        decoder.leaf = MiniBlockLeaf::Codec(Box::new(RangeCheckingLeaf {
            flat: ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 32,
                data: None,
            }),
            num_items,
            expected_range: (!has_validity)
                .then_some(selected.start * dimension..selected.end * dimension),
        }));
        let range = decoder.decompress_range(buffers, rows, selected).unwrap();
        let range = make_array(range.into_arrow(data_type, true).unwrap());
        assert_eq!(range.to_data(), expected.slice(5, 3).to_data());
    }
}
