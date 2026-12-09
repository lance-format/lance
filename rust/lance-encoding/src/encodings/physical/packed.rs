// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Packed encoding
//!
//! These encodings take struct data and compress it in a way that all fields are collected
//! together.
//!
//! This encoding can be transparent or opaque.  In order to be transparent we must use transparent
//! compression on all children.  Then we can zip together the compressed children.

use std::{convert::TryInto, sync::Arc};

use arrow_array::types::UInt64Type;
use lance_core::{Error, Result, datatypes::Field};

use crate::{
    buffer::LanceBuffer,
    compression::{
        CompressionStrategy, FixedPerValueDecompressor, MiniBlockDecompressor,
        VariablePerValueDecompressor,
    },
    data::{
        AllNullDataBlock, BlockInfo, DataBlock, DataBlockBuilder, FixedWidthDataBlock,
        StructDataBlock, VariableWidthBlock,
    },
    encodings::logical::primitive::{
        fullzip::{PerValueCompressor, PerValueDataBlock},
        miniblock::{MiniBlockCompressed, MiniBlockCompressionContext, MiniBlockCompressor},
    },
    format::{
        EncodingUtils,
        metadata::{CompressiveEncoding, PackedStruct, compressive_encoding::Compression},
    },
    statistics::{GetStat, Stat},
};

use super::value::{ValueDecompressor, ValueEncoder};

// Transforms a `StructDataBlock` into a row major `FixedWidthDataBlock`.
// Only fields with fixed-width fields are supported for now, and the
// assumption that all fields has `bits_per_value % 8 == 0` is made.
fn struct_data_block_to_fixed_width_data_block(
    struct_data_block: StructDataBlock,
    bits_per_values: &[u64],
) -> DataBlock {
    let data_size = struct_data_block.expect_single_stat::<UInt64Type>(Stat::DataSize);
    let mut output = Vec::with_capacity(data_size as usize);
    let num_values = struct_data_block.children[0].num_values();

    // Borrow each child's bytes once rather than slicing a buffer per value
    let children = struct_data_block
        .children
        .iter()
        .zip(bits_per_values)
        .map(|(child, bits)| {
            (
                child.as_fixed_width_ref().unwrap().data.as_ref(),
                (bits / 8) as usize,
            )
        })
        .collect::<Vec<_>>();
    for i in 0..num_values as usize {
        for &(data, bytes_per_value) in &children {
            let start = bytes_per_value * i;
            output.extend_from_slice(&data[start..start + bytes_per_value]);
        }
    }

    DataBlock::FixedWidth(FixedWidthDataBlock {
        bits_per_value: bits_per_values.iter().copied().sum(),
        data: LanceBuffer::from(output),
        num_values,
        block_info: BlockInfo::default(),
    })
}

#[derive(Debug, Default)]
pub struct PackedStructFixedWidthMiniBlockEncoder {}

impl MiniBlockCompressor for PackedStructFixedWidthMiniBlockEncoder {
    fn compress(
        &self,
        context: MiniBlockCompressionContext,
        data: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        match data {
            DataBlock::Struct(struct_data_block) => {
                let bits_per_values = struct_data_block.children.iter().map(|data_block| data_block.as_fixed_width_ref().unwrap().bits_per_value).collect::<Vec<_>>();

                // transform struct datablock to fixed-width data block.
                let data_block = struct_data_block_to_fixed_width_data_block(struct_data_block, &bits_per_values);

                // store and transformed fixed-width data block.
                let value_miniblock_compressor = Box::new(ValueEncoder::default()) as Box<dyn MiniBlockCompressor>;
                let (value_miniblock_compressed, value_array_encoding) =
                value_miniblock_compressor.compress(context, data_block)?;

                Ok((
                    value_miniblock_compressed,
                    EncodingUtils::packed_struct(value_array_encoding, bits_per_values),
                ))
            }
            _ => Err(Error::invalid_input_source(format!(
                "Cannot compress a data block of type {} with PackedStructFixedWidthBlockEncoder",
                data.name()
            )
            .into())),
        }
    }
}

#[derive(Debug)]
pub struct PackedStructFixedWidthMiniBlockDecompressor {
    bits_per_values: Vec<u64>,
    array_encoding: Box<dyn MiniBlockDecompressor>,
}

impl PackedStructFixedWidthMiniBlockDecompressor {
    /// Validates a fixed-width packed descriptor before constructing its decoder.
    pub(crate) fn try_new(description: &PackedStruct) -> Result<Self> {
        let Some(Compression::Flat(flat)) = description
            .values
            .as_deref()
            .and_then(|v| v.compression.as_ref())
        else {
            return Err(Error::invalid_input("PackedStruct requires Flat values"));
        };
        let bits = description
            .bits_per_value
            .iter()
            .try_fold(0_u64, |sum, &width| {
                if width == 0 || !width.is_multiple_of(8) {
                    return Err(Error::invalid_input(
                        "PackedStruct field widths must be positive byte widths",
                    ));
                }
                sum.checked_add(width)
                    .ok_or_else(|| Error::invalid_input("PackedStruct bit width sum overflows"))
            })?;
        if bits == 0 || bits != flat.bits_per_value || flat.data.is_some() {
            return Err(Error::invalid_input(
                "PackedStruct field widths must match its plain Flat values",
            ));
        }
        Ok(Self {
            bits_per_values: description.bits_per_value.clone(),
            array_encoding: Box::new(ValueDecompressor::from_flat(flat)),
        })
    }

    pub fn new(description: &PackedStruct) -> Self {
        let array_encoding: Box<dyn MiniBlockDecompressor> = match description
            .values
            .as_ref()
            .unwrap()
            .compression
            .as_ref()
            .unwrap()
        {
            Compression::Flat(flat) => Box::new(ValueDecompressor::from_flat(flat)),
            _ => panic!(
                "Currently only `ArrayEncoding::Flat` is supported in packed struct encoding in Lance 2.1."
            ),
        };
        Self {
            bits_per_values: description.bits_per_value.clone(),
            array_encoding,
        }
    }
}

impl MiniBlockDecompressor for PackedStructFixedWidthMiniBlockDecompressor {
    fn decoded_bytes_from_chunk(
        &self,
        _chunk_buffers: &[LanceBuffer],
        _offset_in_chunk: u64,
        num_rows: u64,
    ) -> Option<u64> {
        // Packed child widths are byte-aligned. Convert before multiplying so a
        // representable byte count is not rejected due to an intermediate bit count.
        let bytes_per_row = self
            .bits_per_values
            .iter()
            .try_fold(0_u64, |bytes, bits| bytes.checked_add(bits / 8))?;
        bytes_per_row.checked_mul(num_rows)
    }

    fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let encoded_data_block = self.array_encoding.decompress(data, num_values)?;
        let DataBlock::FixedWidth(encoded_data_block) = encoded_data_block else {
            panic!("ValueDecompressor should output FixedWidth DataBlock")
        };

        let bytes_per_values = self
            .bits_per_values
            .iter()
            .map(|bits_per_value| *bits_per_value as usize / 8)
            .collect::<Vec<_>>();

        assert!(encoded_data_block.bits_per_value % 8 == 0);
        let encoded_bytes_per_row = (encoded_data_block.bits_per_value / 8) as usize;

        // use a prefix_sum vector as a helper to reconstruct to `StructDataBlock`.
        let mut prefix_sum = vec![0; self.bits_per_values.len()];
        for i in 0..(self.bits_per_values.len() - 1) {
            prefix_sum[i + 1] = prefix_sum[i] + bytes_per_values[i];
        }

        let bytes = encoded_data_block.data.as_ref();
        let mut children_data_block = vec![];
        for i in 0..self.bits_per_values.len() {
            let child_buf_size = bytes_per_values[i] * num_values as usize;
            let mut child_buf: Vec<u8> = Vec::with_capacity(child_buf_size);

            for j in 0..num_values as usize {
                // the start of the data at this row is `j * encoded_bytes_per_row`, and the offset for this field is `prefix_sum[i]`, this field has length `bytes_per_values[i]`.
                let start = prefix_sum[i] + (j * encoded_bytes_per_row);
                child_buf.extend_from_slice(&bytes[start..start + bytes_per_values[i]]);
            }

            let child = DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::from(child_buf),
                bits_per_value: self.bits_per_values[i],
                num_values,
                block_info: BlockInfo::default(),
            });
            children_data_block.push(child);
        }
        Ok(DataBlock::Struct(StructDataBlock {
            children: children_data_block,
            block_info: BlockInfo::default(),
            validity: None,
        }))
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(
                self.bits_per_values
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u64>()),
            )
            .saturating_add(self.array_encoding.estimated_size_bytes())
    }
}

#[derive(Debug)]
struct FixedPackedFieldData {
    block: FixedWidthDataBlock,
}

impl FixedPackedFieldData {
    fn append_row_bytes(&self, row_idx: usize, output: &mut Vec<u8>) -> Result<()> {
        let bits_per_value = self.block.bits_per_value;
        if !bits_per_value.is_multiple_of(8) {
            return Err(Error::invalid_input(
                "Packed struct encoding requires byte-aligned fixed-width children",
            ));
        }
        let bytes_per_value = (bits_per_value / 8) as usize;
        let start = row_idx
            .checked_mul(bytes_per_value)
            .ok_or_else(|| Error::invalid_input("Packed struct row size overflow"))?;
        let end = start.checked_add(bytes_per_value).ok_or_else(|| {
            Error::invalid_input(format!(
                "Packed struct fixed child range overflow: row_idx={row_idx}, \
                 bytes_per_value={bytes_per_value}"
            ))
        })?;
        let data = self.block.data.as_ref();
        if end > data.len() {
            return Err(Error::invalid_input(
                "Packed struct fixed child out of bounds",
            ));
        }
        output.extend_from_slice(&data[start..end]);
        Ok(())
    }
}

#[derive(Debug)]
enum VariablePackedFieldData {
    Fixed(FixedPackedFieldData),
    Variable {
        block: VariableWidthBlock,
        bits_per_length: u64,
    },
}

impl VariablePackedFieldData {
    fn append_row_bytes(&self, row_idx: usize, output: &mut Vec<u8>) -> Result<()> {
        match self {
            Self::Fixed(fixed_data) => fixed_data.append_row_bytes(row_idx, output),
            Self::Variable {
                block,
                bits_per_length,
            } => {
                if !bits_per_length.is_multiple_of(8) {
                    return Err(Error::invalid_input(
                        "Packed struct variable children must have byte-aligned length prefixes",
                    ));
                }
                let prefix_bytes = (*bits_per_length / 8) as usize;
                if !(prefix_bytes == 4 || prefix_bytes == 8) {
                    return Err(Error::invalid_input(
                        "Packed struct variable children must use 32 or 64-bit length prefixes",
                    ));
                }
                match block.bits_per_offset {
                    32 => {
                        let offsets = block.offsets.borrow_to_typed_slice::<u32>();
                        let start = offsets[row_idx] as usize;
                        let end = offsets[row_idx + 1] as usize;
                        if end > block.data.len() {
                            return Err(Error::invalid_input(
                                "Packed struct variable child offsets out of bounds",
                            ));
                        }
                        let len = (end - start) as u32;
                        if prefix_bytes != std::mem::size_of::<u32>() {
                            return Err(Error::invalid_input(
                                "Packed struct variable child length prefix mismatch",
                            ));
                        }
                        output.extend_from_slice(&len.to_le_bytes());
                        output.extend_from_slice(&block.data[start..end]);
                        Ok(())
                    }
                    64 => {
                        let offsets = block.offsets.borrow_to_typed_slice::<u64>();
                        let start = offsets[row_idx] as usize;
                        let end = offsets[row_idx + 1] as usize;
                        if end > block.data.len() {
                            return Err(Error::invalid_input(
                                "Packed struct variable child offsets out of bounds",
                            ));
                        }
                        let len = (end - start) as u64;
                        if prefix_bytes != std::mem::size_of::<u64>() {
                            return Err(Error::invalid_input(
                                "Packed struct variable child length prefix mismatch",
                            ));
                        }
                        output.extend_from_slice(&len.to_le_bytes());
                        output.extend_from_slice(&block.data[start..end]);
                        Ok(())
                    }
                    _ => Err(Error::invalid_input(
                        "Packed struct variable child must use 32 or 64-bit offsets",
                    )),
                }
            }
        }
    }
}

fn check_struct_validity(data: DataBlock, field_length: usize) -> Result<StructDataBlock> {
    let DataBlock::Struct(struct_block) = data else {
        return Err(Error::invalid_input(
            "Packed struct encoder requires Struct data block",
        ));
    };

    if struct_block.children.is_empty() {
        return Err(Error::invalid_input(
            "Packed struct encoder requires at least one child field",
        ));
    }
    if struct_block.children.len() != field_length {
        return Err(Error::invalid_input(
            "Struct field metadata does not match number of children",
        ));
    }

    let num_values = struct_block.children[0].num_values();
    for child in struct_block.children.iter() {
        if child.num_values() != num_values {
            return Err(Error::invalid_input(
                "Packed struct children must have matching value counts",
            ));
        }
    }
    Ok(struct_block)
}

#[derive(Debug)]
pub struct PackedStructVariablePerValueEncoder {
    strategy: Arc<dyn CompressionStrategy>,
    fields: Vec<Field>,
}

impl PackedStructVariablePerValueEncoder {
    pub fn new(strategy: Arc<dyn CompressionStrategy>, fields: Vec<Field>) -> Self {
        Self { strategy, fields }
    }
}

impl PerValueCompressor for PackedStructVariablePerValueEncoder {
    fn compress(&self, data: DataBlock) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let struct_block = check_struct_validity(data, self.fields.len())?;
        let num_values = struct_block.children[0].num_values();
        let mut field_data = Vec::with_capacity(self.fields.len());
        let mut field_metadata = Vec::with_capacity(self.fields.len());

        for (field, child_block) in self.fields.iter().zip(struct_block.children) {
            let compressor = self.strategy.create_per_value(field, &child_block)?;
            let (compressed, encoding) = compressor.compress(child_block)?;
            match compressed {
                PerValueDataBlock::Fixed(block) => {
                    field_metadata.push(EncodingUtils::packed_struct_field_fixed(
                        encoding,
                        block.bits_per_value,
                    ));
                    let block = FixedPackedFieldData { block };
                    field_data.push(VariablePackedFieldData::Fixed(block));
                }
                PerValueDataBlock::Variable(block) => {
                    let bits_per_length = block.bits_per_offset as u64;
                    field_metadata.push(EncodingUtils::packed_struct_field_variable(
                        encoding,
                        bits_per_length,
                    ));
                    field_data.push(VariablePackedFieldData::Variable {
                        block,
                        bits_per_length,
                    });
                }
            }
        }

        let mut row_data: Vec<u8> = Vec::new();
        let mut row_offsets: Vec<u64> = Vec::with_capacity(num_values as usize + 1);
        row_offsets.push(0);
        let mut total_bytes: usize = 0;
        let mut max_row_len: usize = 0;
        for row in 0..num_values as usize {
            let start = row_data.len();
            for field in &field_data {
                field.append_row_bytes(row, &mut row_data)?;
            }
            let end = row_data.len();
            let row_len = end - start;
            max_row_len = max_row_len.max(row_len);
            total_bytes = total_bytes
                .checked_add(row_len)
                .ok_or_else(|| Error::invalid_input("Packed struct row data size overflow"))?;
            row_offsets.push(end as u64);
        }
        debug_assert_eq!(total_bytes, row_data.len());

        let use_u32_offsets = total_bytes <= u32::MAX as usize && max_row_len <= u32::MAX as usize;
        let bits_per_offset = if use_u32_offsets { 32 } else { 64 };
        let offsets_buffer = if use_u32_offsets {
            let offsets_u32 = row_offsets
                .iter()
                .map(|&offset| offset as u32)
                .collect::<Vec<_>>();
            LanceBuffer::reinterpret_vec(offsets_u32)
        } else {
            LanceBuffer::reinterpret_vec(row_offsets)
        };

        let data_block = VariableWidthBlock {
            data: LanceBuffer::from(row_data),
            bits_per_offset,
            offsets: offsets_buffer,
            num_values,
            block_info: BlockInfo::new(),
        };

        Ok((
            PerValueDataBlock::Variable(data_block),
            EncodingUtils::packed_struct_variable(field_metadata),
        ))
    }
}

#[derive(Debug)]
pub(crate) struct PackedStructFixedPerValueEncoder {
    field_len: usize,
}

impl PackedStructFixedPerValueEncoder {
    pub(crate) fn new(fields: Vec<Field>) -> Self {
        Self {
            field_len: fields.len(),
        }
    }
}

impl PerValueCompressor for PackedStructFixedPerValueEncoder {
    fn compress(&self, data: DataBlock) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let struct_block = check_struct_validity(data, self.field_len)?;

        if struct_block.has_variable_width_child() {
            return Err(Error::invalid_input(
                "Packed struct fixed encoding requires all children to be fixed-width",
            ));
        }

        let num_values = struct_block.children[0].num_values();
        // Fixed length - supporting only flat encoding
        let compressor = Box::new(ValueEncoder::default()) as Box<dyn PerValueCompressor>;
        let mut field_data = Vec::with_capacity(self.field_len);
        let mut field_bits_per_value = Vec::with_capacity(self.field_len);
        let mut bits_per_row: u64 = 0;

        for child_block in struct_block.children.into_iter() {
            let (compressed, ..) = compressor.compress(child_block)?;
            match compressed {
                PerValueDataBlock::Fixed(block) => {
                    bits_per_row = bits_per_row
                        .checked_add(block.bits_per_value)
                        .ok_or_else(|| Error::invalid_input("Packed struct row width overflow"))?;
                    field_bits_per_value.push(block.bits_per_value);
                    field_data.push(FixedPackedFieldData { block });
                }
                _ => {
                    return Err(Error::invalid_input(
                        "Packed struct fixed encoding requires all children to be fixed-width",
                    ));
                }
            }
        }

        // Children are validated byte-aligned in `append_row_bytes`, so the row width
        // is an exact number of bytes.
        let bytes_per_row = (bits_per_row / 8) as usize;
        let mut row_data: Vec<u8> =
            Vec::with_capacity(bytes_per_row.saturating_mul(num_values as usize));
        for row in 0..num_values as usize {
            for field in &field_data {
                field.append_row_bytes(row, &mut row_data)?;
            }
            debug_assert_eq!(row_data.len(), bytes_per_row * (row + 1));
        }

        let data_block = FixedWidthDataBlock {
            data: LanceBuffer::from(row_data),
            bits_per_value: bits_per_row,
            num_values,
            block_info: BlockInfo::new(),
        };

        Ok((
            PerValueDataBlock::Fixed(data_block),
            EncodingUtils::packed_struct(
                EncodingUtils::flat(bits_per_row, None),
                field_bits_per_value,
            ),
        ))
    }
}

#[derive(Debug)]
pub(crate) enum VariablePackedStructFieldKind {
    Fixed {
        bits_per_value: u64,
        decompressor: Arc<dyn FixedPerValueDecompressor>,
    },
    Variable {
        bits_per_length: u64,
        decompressor: Arc<dyn VariablePerValueDecompressor>,
    },
}

#[derive(Debug)]
pub(crate) struct VariablePackedStructFieldDecoder {
    pub(crate) kind: VariablePackedStructFieldKind,
}

#[derive(Debug)]
pub struct PackedStructVariablePerValueDecompressor {
    fields: Vec<VariablePackedStructFieldDecoder>,
}

impl PackedStructVariablePerValueDecompressor {
    pub(crate) fn new(fields: Vec<VariablePackedStructFieldDecoder>) -> Self {
        Self { fields }
    }
}

#[derive(Debug)]
struct FixedFieldAccumulator {
    builder: DataBlockBuilder,
    bits_per_value: u64,
    empty_value: DataBlock,
}

impl FixedFieldAccumulator {
    fn append_empty(&mut self) -> Result<()> {
        self.builder.append(&self.empty_value, 0..1)
    }

    fn new(bits_per_value: u64, num_values: u64) -> Result<Self> {
        if !bits_per_value.is_multiple_of(8) {
            return Err(Error::invalid_input(
                "Packed struct fixed child must be byte-aligned",
            ));
        }

        let bytes_per_value = bits_per_value.checked_div(8).ok_or_else(|| {
            Error::invalid_input("Invalid bits per value for packed struct field")
        })?;

        let estimate = bytes_per_value
            .checked_mul(num_values)
            .ok_or_else(|| Error::invalid_input("Packed struct fixed child allocation overflow"))?;

        let empty_value = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::from(vec![0_u8; bytes_per_value as usize]),
            bits_per_value,
            num_values: 1,
            block_info: BlockInfo::new(),
        });

        Ok(Self {
            builder: DataBlockBuilder::with_capacity_estimate(estimate),
            bits_per_value,
            empty_value,
        })
    }

    fn finish(self) -> Result<FixedWidthDataBlock> {
        let DataBlock::FixedWidth(block) = self.builder.finish() else {
            return Err(Error::invalid_input(
                "Expected fixed-width datablock from builder",
            ));
        };
        Ok(block)
    }
}

enum FieldAccumulator {
    ZeroWidth,
    Fixed(FixedFieldAccumulator),
    Variable32 {
        builder: DataBlockBuilder,
        empty_value: DataBlock,
    },
    Variable64 {
        builder: DataBlockBuilder,
        empty_value: DataBlock,
    },
}

impl FieldAccumulator {
    // In full-zip variable packed decoding, rep/def may produce a visible row
    // with an empty payload (e.g. null/invalid item). We still need to append
    // one placeholder per child so child row counts remain aligned.
    fn append_empty(&mut self) -> Result<()> {
        match self {
            Self::ZeroWidth => Ok(()),
            Self::Fixed(fixed_field_accumulator) => fixed_field_accumulator.append_empty(),
            Self::Variable32 {
                builder,
                empty_value,
            } => builder.append(empty_value, 0..1),
            Self::Variable64 {
                builder,
                empty_value,
            } => builder.append(empty_value, 0..1),
        }
    }
}

impl VariablePerValueDecompressor for PackedStructVariablePerValueDecompressor {
    fn decompressed_size(&self, data: &[u8], offsets: &[u8], bits_per_offset: u8) -> Option<u64> {
        let width = match bits_per_offset {
            32 => 4,
            64 => 8,
            _ => return None,
        };
        if !offsets.len().is_multiple_of(width) {
            return None;
        }
        let offsets = u64::try_from(offsets.len() / width).ok()?;
        let rows = offsets.checked_sub(1)?;
        if rows == 0 {
            return Some(0);
        }
        let packed = u64::try_from(data.len()).ok()?;
        self.fields.iter().try_fold(0u64, |sum, field| {
            let bytes = match &field.kind {
                VariablePackedStructFieldKind::Fixed {
                    bits_per_value,
                    decompressor,
                } if bits_per_value.is_multiple_of(8) => {
                    // The accumulator inserts a placeholder even for an empty packed row.
                    let stored = rows.checked_mul(bits_per_value / 8)?;
                    stored.checked_add(decompressor.decoded_size_bytes(rows)?)?
                }
                VariablePackedStructFieldKind::Variable {
                    bits_per_length,
                    decompressor,
                } if matches!(bits_per_length, 32 | 64) => {
                    // Each variable accumulator reserves the entire packed input.
                    // Bound its output before individual child frames are available.
                    let values = decompressor.decoded_size_upper_bound(packed)?;
                    packed
                        .checked_add(values)?
                        .checked_add(offsets.checked_mul(bits_per_length / 8)?)?
                }
                _ => return None,
            };
            sum.checked_add(bytes)
        })
    }

    fn decompress(&self, data: VariableWidthBlock) -> Result<DataBlock> {
        let num_values = data.num_values;
        let offsets_u64 = match data.bits_per_offset {
            32 => data
                .offsets
                .borrow_to_typed_slice::<u32>()
                .iter()
                .map(|v| *v as u64)
                .collect::<Vec<_>>(),
            64 => data
                .offsets
                .borrow_to_typed_slice::<u64>()
                .as_ref()
                .to_vec(),
            _ => {
                return Err(Error::invalid_input(
                    "Packed struct row offsets must be 32 or 64 bits",
                ));
            }
        };

        if offsets_u64.len() != num_values as usize + 1 {
            return Err(Error::invalid_input(
                "Packed struct row offsets length mismatch",
            ));
        }

        // Empty/null list batches contain no visible struct values. The generic
        // empty block materializes the requested Arrow type without initializing
        // child builders or inventing placeholder rows.
        if num_values == 0 {
            return Ok(DataBlock::AllNull(AllNullDataBlock { num_values: 0 }));
        }

        let mut accumulators = Vec::with_capacity(self.fields.len());
        for field in &self.fields {
            match &field.kind {
                VariablePackedStructFieldKind::Fixed { bits_per_value, .. } => {
                    if *bits_per_value == 0 {
                        accumulators.push(FieldAccumulator::ZeroWidth);
                    } else {
                        let accumulator = FixedFieldAccumulator::new(*bits_per_value, num_values)?;
                        accumulators.push(FieldAccumulator::Fixed(accumulator));
                    }
                }
                VariablePackedStructFieldKind::Variable {
                    bits_per_length, ..
                } => match bits_per_length {
                    32 => accumulators.push(FieldAccumulator::Variable32 {
                        builder: DataBlockBuilder::with_capacity_estimate(data.data.len() as u64),
                        empty_value: DataBlock::VariableWidth(VariableWidthBlock {
                            data: LanceBuffer::empty(),
                            bits_per_offset: 32,
                            offsets: LanceBuffer::reinterpret_vec(vec![0_u32, 0_u32]),
                            num_values: 1,
                            block_info: BlockInfo::new(),
                        }),
                    }),
                    64 => accumulators.push(FieldAccumulator::Variable64 {
                        builder: DataBlockBuilder::with_capacity_estimate(data.data.len() as u64),
                        empty_value: DataBlock::VariableWidth(VariableWidthBlock {
                            data: LanceBuffer::empty(),
                            bits_per_offset: 64,
                            offsets: LanceBuffer::reinterpret_vec(vec![0_u64, 0_u64]),
                            num_values: 1,
                            block_info: BlockInfo::new(),
                        }),
                    }),
                    _ => {
                        return Err(Error::invalid_input(
                            "Packed struct variable child must use 32 or 64-bit length prefixes",
                        ));
                    }
                },
            }
        }

        for row_idx in 0..num_values as usize {
            let row_start = offsets_u64[row_idx] as usize;
            let row_end = offsets_u64[row_idx + 1] as usize;
            if row_end > data.data.len() || row_start > row_end {
                return Err(Error::invalid_input(
                    "Packed struct row bounds exceed buffer",
                ));
            }
            if row_start == row_end {
                for accumulator in accumulators.iter_mut() {
                    accumulator.append_empty()?;
                }
                continue;
            }
            let mut cursor = row_start;
            for (field, accumulator) in self.fields.iter().zip(accumulators.iter_mut()) {
                match (&field.kind, accumulator) {
                    (
                        VariablePackedStructFieldKind::Fixed {
                            bits_per_value: 0, ..
                        },
                        FieldAccumulator::ZeroWidth,
                    ) => {}
                    (
                        VariablePackedStructFieldKind::Fixed { bits_per_value, .. },
                        FieldAccumulator::Fixed(fixed_accumulator),
                    ) => {
                        debug_assert_eq!(*bits_per_value, fixed_accumulator.bits_per_value);
                        let bytes_per_value = (*bits_per_value / 8) as usize;
                        let end = cursor + bytes_per_value;
                        if end > row_end {
                            return Err(Error::invalid_input(
                                "Packed struct fixed child exceeds row bounds",
                            ));
                        }
                        let value_block = DataBlock::FixedWidth(FixedWidthDataBlock {
                            data: LanceBuffer::from(data.data[cursor..end].to_vec()),
                            bits_per_value: *bits_per_value,
                            num_values: 1,
                            block_info: BlockInfo::new(),
                        });
                        fixed_accumulator.builder.append(&value_block, 0..1)?;
                        cursor = end;
                    }
                    (
                        VariablePackedStructFieldKind::Variable {
                            bits_per_length, ..
                        },
                        FieldAccumulator::Variable32 { builder, .. },
                    ) => {
                        if *bits_per_length != 32 {
                            return Err(Error::invalid_input(
                                "Packed struct length prefix size mismatch",
                            ));
                        }
                        let end = cursor + std::mem::size_of::<u32>();
                        if end > row_end {
                            return Err(Error::invalid_input(
                                "Packed struct variable child length prefix out of bounds",
                            ));
                        }
                        let len = u32::from_le_bytes(
                            data.data[cursor..end]
                                .try_into()
                                .expect("slice has exact length"),
                        ) as usize;
                        cursor = end;
                        let value_end = cursor + len;
                        if value_end > row_end {
                            return Err(Error::invalid_input(
                                "Packed struct variable child exceeds row bounds",
                            ));
                        }
                        let value_block = DataBlock::VariableWidth(VariableWidthBlock {
                            data: LanceBuffer::from(data.data[cursor..value_end].to_vec()),
                            bits_per_offset: 32,
                            offsets: LanceBuffer::reinterpret_vec(vec![0_u32, len as u32]),
                            num_values: 1,
                            block_info: BlockInfo::new(),
                        });
                        builder.append(&value_block, 0..1)?;
                        cursor = value_end;
                    }
                    (
                        VariablePackedStructFieldKind::Variable {
                            bits_per_length, ..
                        },
                        FieldAccumulator::Variable64 { builder, .. },
                    ) => {
                        if *bits_per_length != 64 {
                            return Err(Error::invalid_input(
                                "Packed struct length prefix size mismatch",
                            ));
                        }
                        let end = cursor + std::mem::size_of::<u64>();
                        if end > row_end {
                            return Err(Error::invalid_input(
                                "Packed struct variable child length prefix out of bounds",
                            ));
                        }
                        let len = u64::from_le_bytes(
                            data.data[cursor..end]
                                .try_into()
                                .expect("slice has exact length"),
                        ) as usize;
                        cursor = end;
                        let value_end = cursor + len;
                        if value_end > row_end {
                            return Err(Error::invalid_input(
                                "Packed struct variable child exceeds row bounds",
                            ));
                        }
                        let value_block = DataBlock::VariableWidth(VariableWidthBlock {
                            data: LanceBuffer::from(data.data[cursor..value_end].to_vec()),
                            bits_per_offset: 64,
                            offsets: LanceBuffer::reinterpret_vec(vec![0_u64, len as u64]),
                            num_values: 1,
                            block_info: BlockInfo::new(),
                        });
                        builder.append(&value_block, 0..1)?;
                        cursor = value_end;
                    }
                    _ => {
                        return Err(Error::invalid_input(
                            "Packed struct accumulator kind mismatch",
                        ));
                    }
                }
            }
            if cursor != row_end {
                return Err(Error::invalid_input(
                    "Packed struct row parsing did not consume full row",
                ));
            }
        }

        let mut children = Vec::with_capacity(self.fields.len());
        for (field, accumulator) in self.fields.iter().zip(accumulators) {
            match (field, accumulator) {
                (
                    VariablePackedStructFieldDecoder {
                        kind:
                            VariablePackedStructFieldKind::Fixed {
                                bits_per_value: 0,
                                decompressor,
                            },
                    },
                    FieldAccumulator::ZeroWidth,
                ) => {
                    let empty_input = FixedWidthDataBlock {
                        data: LanceBuffer::empty(),
                        bits_per_value: 0,
                        num_values,
                        block_info: BlockInfo::new(),
                    };
                    children.push(decompressor.decompress(empty_input, num_values)?);
                }
                (
                    VariablePackedStructFieldDecoder {
                        kind: VariablePackedStructFieldKind::Fixed { decompressor, .. },
                    },
                    FieldAccumulator::Fixed(fixed_accumulator),
                ) => {
                    let finished_accumulator = fixed_accumulator.finish()?;
                    let decoded = decompressor.decompress(finished_accumulator, num_values)?;
                    children.push(decoded);
                }
                (
                    VariablePackedStructFieldDecoder {
                        kind:
                            VariablePackedStructFieldKind::Variable {
                                bits_per_length,
                                decompressor,
                            },
                    },
                    FieldAccumulator::Variable32 { builder, .. },
                ) => {
                    let DataBlock::VariableWidth(mut block) = builder.finish() else {
                        panic!("Expected variable-width datablock from builder");
                    };
                    debug_assert_eq!(block.bits_per_offset, 32);
                    block.bits_per_offset = (*bits_per_length) as u8;
                    let decoded = decompressor.decompress(block)?;
                    children.push(decoded);
                }
                (
                    VariablePackedStructFieldDecoder {
                        kind:
                            VariablePackedStructFieldKind::Variable {
                                bits_per_length,
                                decompressor,
                            },
                    },
                    FieldAccumulator::Variable64 { builder, .. },
                ) => {
                    let DataBlock::VariableWidth(mut block) = builder.finish() else {
                        panic!("Expected variable-width datablock from builder");
                    };
                    debug_assert_eq!(block.bits_per_offset, 64);
                    block.bits_per_offset = (*bits_per_length) as u8;
                    let decoded = decompressor.decompress(block)?;
                    children.push(decoded);
                }
                _ => {
                    return Err(Error::invalid_input(
                        "Packed struct accumulator mismatch during finalize",
                    ));
                }
            }
        }

        Ok(DataBlock::Struct(StructDataBlock {
            children,
            block_info: BlockInfo::new(),
            validity: None,
        }))
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(
                self.fields
                    .capacity()
                    .saturating_mul(std::mem::size_of::<VariablePackedStructFieldDecoder>()),
            )
            .saturating_add(
                self.fields
                    .iter()
                    .map(|field| match &field.kind {
                        VariablePackedStructFieldKind::Fixed { decompressor, .. } => {
                            decompressor.estimated_size_bytes()
                        }
                        VariablePackedStructFieldKind::Variable { decompressor, .. } => {
                            decompressor.estimated_size_bytes()
                        }
                    })
                    .fold(0usize, usize::saturating_add),
            )
    }
}

#[derive(Debug)]
pub(crate) struct FixedVariablePackedFieldDecoder {
    pub(crate) bits_per_value: u64,
    pub(crate) decompressor: Box<dyn FixedPerValueDecompressor>,
}

/// Lance 2.3 fixed-width per-value decompressor for `VariablePackedStruct` when every child uses
/// fixed `BitsPerValue` layout (including `0`-bit `Constant` children and fixed-length `Variable(Range)`).
#[derive(Debug)]
pub(crate) struct PackedStructVariableFixedPerValueDecompressor {
    fields: Vec<FixedVariablePackedFieldDecoder>,
    total_bits_per_value: u64,
}

impl PackedStructVariableFixedPerValueDecompressor {
    pub(crate) fn try_new(fields: Vec<FixedVariablePackedFieldDecoder>) -> Result<Self> {
        if fields.is_empty() {
            return Err(Error::invalid_input(
                "Fixed-width VariablePackedStruct must contain at least one field",
            ));
        }
        let mut total_bits: u32 = 0;
        for field in &fields {
            if !field.bits_per_value.is_multiple_of(8) {
                return Err(Error::invalid_input(format!(
                    "Fixed-width VariablePackedStruct child width {} must be byte-aligned",
                    field.bits_per_value
                )));
            }
            let expected = field.decompressor.bits_per_value();
            if expected != field.bits_per_value {
                return Err(Error::invalid_input(format!(
                    "Fixed-width VariablePackedStruct child declares {} bits, but its codec requires {expected} bits",
                    field.bits_per_value
                )));
            }
            let child_bits = u32::try_from(field.bits_per_value).map_err(|_| {
                Error::invalid_input(
                    "Fixed-width VariablePackedStruct child bit width overflows u32",
                )
            })?;
            total_bits = total_bits.checked_add(child_bits).ok_or_else(|| {
                Error::invalid_input("Fixed-width VariablePackedStruct row bit width overflows u32")
            })?;
        }
        Ok(Self {
            fields,
            total_bits_per_value: u64::from(total_bits),
        })
    }
}

impl FixedPerValueDecompressor for PackedStructVariableFixedPerValueDecompressor {
    fn decompress(&self, data: FixedWidthDataBlock, num_values: u64) -> Result<DataBlock> {
        if data.bits_per_value != self.total_bits_per_value || data.num_values != num_values {
            return Err(Error::corrupt_file_named(
                "variable_packed_struct",
                format!(
                    "Fixed-width VariablePackedStruct block mismatch: got {} bits x {} values, expected {} bits x {} values",
                    data.bits_per_value, data.num_values, self.total_bits_per_value, num_values
                ),
            ));
        }
        let bytes_per_row = (self.total_bits_per_value / 8) as usize;
        let expected_bytes = num_values
            .checked_mul(bytes_per_row as u64)
            .and_then(|b| usize::try_from(b).ok())
            .ok_or_else(|| {
                Error::corrupt_file_named(
                    "variable_packed_struct",
                    "Fixed-width VariablePackedStruct byte count overflows usize",
                )
            })?;
        if data.data.len() != expected_bytes {
            return Err(Error::corrupt_file_named(
                "variable_packed_struct",
                format!(
                    "Fixed-width VariablePackedStruct buffer holds {} bytes, expected {expected_bytes}",
                    data.data.len()
                ),
            ));
        }

        let bytes = data.data.as_ref();
        let count = usize::try_from(num_values).map_err(|_| {
            Error::corrupt_file_named(
                "variable_packed_struct",
                "Fixed-width VariablePackedStruct row count overflows usize",
            )
        })?;
        let mut children = Vec::with_capacity(self.fields.len());
        let mut field_offset = 0usize;
        for field in &self.fields {
            let field_bytes = (field.bits_per_value / 8) as usize;
            let child_block = if field_bytes == 0 {
                FixedWidthDataBlock {
                    data: LanceBuffer::empty(),
                    bits_per_value: 0,
                    num_values,
                    block_info: BlockInfo::new(),
                }
            } else if field_bytes == bytes_per_row {
                FixedWidthDataBlock {
                    data: data.data.clone(),
                    bits_per_value: field.bits_per_value,
                    num_values,
                    block_info: BlockInfo::new(),
                }
            } else {
                let child_len = count.checked_mul(field_bytes).ok_or_else(|| {
                    Error::corrupt_file_named(
                        "variable_packed_struct",
                        "Fixed-width VariablePackedStruct child byte count overflows usize",
                    )
                })?;
                let mut child_buf = Vec::with_capacity(child_len);
                for row_idx in 0..count {
                    let start = row_idx * bytes_per_row + field_offset;
                    child_buf.extend_from_slice(&bytes[start..start + field_bytes]);
                }
                FixedWidthDataBlock {
                    data: LanceBuffer::from(child_buf),
                    bits_per_value: field.bits_per_value,
                    num_values,
                    block_info: BlockInfo::new(),
                }
            };
            children.push(field.decompressor.decompress(child_block, num_values)?);
            field_offset += field_bytes;
        }
        debug_assert_eq!(field_offset, bytes_per_row);

        Ok(DataBlock::Struct(StructDataBlock {
            children,
            block_info: BlockInfo::new(),
            validity: None,
        }))
    }

    fn bits_per_value(&self) -> u64 {
        self.total_bits_per_value
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        self.fields.iter().try_fold(0_u64, |sum, field| {
            sum.checked_add(field.decompressor.decoded_size_bytes(num_values)?)
        })
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(
                self.fields
                    .capacity()
                    .saturating_mul(std::mem::size_of::<FixedVariablePackedFieldDecoder>()),
            )
            .saturating_add(
                self.fields
                    .iter()
                    .map(|f| f.decompressor.estimated_size_bytes())
                    .sum::<usize>(),
            )
    }
}

#[derive(Debug)]
struct PackedStructFixedFieldDecoder {
    bits_per_value: u64,
    decompressor: Box<dyn FixedPerValueDecompressor>,
}

#[derive(Debug)]
pub(crate) struct PackedStructFixedPerValueDecompressor {
    decoders: Vec<PackedStructFixedFieldDecoder>,
}

impl PackedStructFixedPerValueDecompressor {
    pub(crate) fn new(description: &PackedStruct) -> Result<Self> {
        let compression = description
            .values
            .as_ref()
            .ok_or_else(|| Error::invalid_input("PackedStruct missing values encoding"))?
            .compression
            .as_ref()
            .ok_or_else(|| {
                Error::invalid_input("PackedStruct values missing compression encoding")
            })?;

        // The encoder always flat-encodes each child, so that is the only layout we can decode.
        if !matches!(compression, Compression::Flat(..)) {
            return Err(Error::invalid_input(
                "PackedStruct fixed encoding currently requires flat compression",
            ));
        }

        let decoders = description
            .bits_per_value
            .iter()
            .map(|&bits_per_value| {
                let flat = crate::format::metadata::Flat {
                    bits_per_value,
                    data: None,
                };
                PackedStructFixedFieldDecoder {
                    bits_per_value,
                    decompressor: Box::new(ValueDecompressor::from_flat(&flat)),
                }
            })
            .collect();
        Ok(Self { decoders })
    }
}

impl FixedPerValueDecompressor for PackedStructFixedPerValueDecompressor {
    fn decompress(&self, data: FixedWidthDataBlock, num_values: u64) -> Result<DataBlock> {
        if !data.bits_per_value.is_multiple_of(8) {
            return Err(Error::invalid_input(
                "Packed struct fixed encoding requires byte-aligned children",
            ));
        }
        let bytes_per_row = (data.bits_per_value / 8) as usize;

        // Byte offset of each child within a packed row (a running prefix sum of the
        // child widths). The final offset must equal the packed row width.
        let mut child_bytes = Vec::with_capacity(self.decoders.len());
        for decoder in &self.decoders {
            if !decoder.bits_per_value.is_multiple_of(8) {
                return Err(Error::invalid_input(
                    "Packed struct fixed child must be byte-aligned",
                ));
            }
            child_bytes.push((decoder.bits_per_value / 8) as usize);
        }
        if child_bytes.iter().sum::<usize>() != bytes_per_row {
            return Err(Error::invalid_input(
                "Packed struct child widths do not sum to the packed row width",
            ));
        }
        if bytes_per_row.saturating_mul(num_values as usize) > data.data.len() {
            return Err(Error::invalid_input(
                "Packed struct row bounds exceed buffer",
            ));
        }

        // Un-zip the row-major buffer one child at a time by gathering that child's
        // slice out of every row, then hand the column to the child decompressor.
        let bytes = data.data.as_ref();
        let mut children = Vec::with_capacity(self.decoders.len());
        let mut field_offset = 0;
        for (decoder, &field_bytes) in self.decoders.iter().zip(child_bytes.iter()) {
            let mut child_buf = Vec::with_capacity(field_bytes * num_values as usize);
            for row_idx in 0..num_values as usize {
                let start = row_idx * bytes_per_row + field_offset;
                child_buf.extend_from_slice(&bytes[start..start + field_bytes]);
            }
            let child_block = FixedWidthDataBlock {
                data: LanceBuffer::from(child_buf),
                bits_per_value: decoder.bits_per_value,
                num_values,
                block_info: BlockInfo::new(),
            };
            children.push(decoder.decompressor.decompress(child_block, num_values)?);
            field_offset += field_bytes;
        }

        Ok(DataBlock::Struct(StructDataBlock {
            children,
            block_info: BlockInfo::new(),
            validity: None,
        }))
    }

    fn bits_per_value(&self) -> u64 {
        self.decoders
            .iter()
            .map(|decoder| decoder.bits_per_value)
            .sum()
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(
                self.decoders
                    .capacity()
                    .saturating_mul(std::mem::size_of::<PackedStructFixedFieldDecoder>()),
            )
            .saturating_add(
                self.decoders
                    .iter()
                    .map(|decoder| decoder.decompressor.estimated_size_bytes())
                    .fold(0usize, usize::saturating_add),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        compression::CompressionStrategy,
        compression::DefaultDecompressionStrategy,
        compression_config::CompressionParams,
        constants::{
            PACKED_STRUCT_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
        },
        statistics::ComputeStat,
        testing::{
            TestCases, TestEncoding, check_round_trip_encoding_of_data, test_compression_strategy,
        },
    };
    use arrow_array::{
        Array, ArrayRef, BinaryArray, Int32Array, Int64Array, LargeListArray, LargeStringArray,
        ListArray, StringArray, StructArray, UInt32Array,
    };
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use arrow_schema::{DataType, Field as ArrowField, Fields};
    use std::collections::HashMap;
    use std::ops::Range;
    use std::sync::Arc;

    fn fixed_block_from_array(array: Int64Array) -> FixedWidthDataBlock {
        let num_values = array.len() as u64;
        let block = DataBlock::from_arrays(&[Arc::new(array) as ArrayRef], num_values);
        match block {
            DataBlock::FixedWidth(block) => block,
            _ => panic!("Expected fixed-width data block"),
        }
    }

    fn fixed_i32_block_from_array(array: Int32Array) -> FixedWidthDataBlock {
        let num_values = array.len() as u64;
        let block = DataBlock::from_arrays(&[Arc::new(array) as ArrayRef], num_values);
        match block {
            DataBlock::FixedWidth(block) => block,
            _ => panic!("Expected fixed-width data block"),
        }
    }

    fn variable_block_from_string_array(array: StringArray) -> VariableWidthBlock {
        let num_values = array.len() as u64;
        let block = DataBlock::from_arrays(&[Arc::new(array) as ArrayRef], num_values);
        match block {
            DataBlock::VariableWidth(block) => block,
            _ => panic!("Expected variable-width block"),
        }
    }

    fn variable_block_from_large_string_array(array: LargeStringArray) -> VariableWidthBlock {
        let num_values = array.len() as u64;
        let block = DataBlock::from_arrays(&[Arc::new(array) as ArrayRef], num_values);
        match block {
            DataBlock::VariableWidth(block) => block,
            _ => panic!("Expected variable-width block"),
        }
    }

    fn variable_block_from_binary_array(array: BinaryArray) -> VariableWidthBlock {
        let num_values = array.len() as u64;
        let block = DataBlock::from_arrays(&[Arc::new(array) as ArrayRef], num_values);
        match block {
            DataBlock::VariableWidth(block) => block,
            _ => panic!("Expected variable-width block"),
        }
    }

    #[test]
    fn variable_packed_struct_round_trip() -> Result<()> {
        let arrow_fields: Fields = vec![
            ArrowField::new("id", DataType::UInt32, false),
            ArrowField::new("name", DataType::Utf8, true),
        ]
        .into();
        let arrow_struct = ArrowField::new("item", DataType::Struct(arrow_fields), false);
        let struct_field = Field::try_from(&arrow_struct)?;

        let ids = vec![1_u32, 2, 42];
        let id_bytes = ids
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let mut id_block = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(ids),
            bits_per_value: 32,
            num_values: 3,
            block_info: BlockInfo::new(),
        };
        id_block.compute_stat();
        let id_block = DataBlock::FixedWidth(id_block);

        let name_offsets = vec![0_i32, 1, 4, 4];
        let name_bytes = b"abcz".to_vec();
        let mut name_block = VariableWidthBlock {
            data: LanceBuffer::from(name_bytes.clone()),
            bits_per_offset: 32,
            offsets: LanceBuffer::reinterpret_vec(name_offsets.clone()),
            num_values: 3,
            block_info: BlockInfo::new(),
        };
        name_block.compute_stat();
        let name_block = DataBlock::VariableWidth(name_block);

        let struct_block = StructDataBlock {
            children: vec![id_block, name_block],
            block_info: BlockInfo::new(),
            validity: None,
        };

        let data_block = DataBlock::Struct(struct_block);

        let compression_strategy =
            test_compression_strategy(TestEncoding::StructuralU32, CompressionParams::default());
        let compressor = crate::compression::CompressionStrategy::create_per_value(
            compression_strategy.as_ref(),
            &struct_field,
            &data_block,
        )?;
        let (compressed, encoding) = compressor.compress(data_block)?;

        let PerValueDataBlock::Variable(zipped) = compressed else {
            panic!("expected variable-width packed struct output");
        };

        let decompression_strategy = DefaultDecompressionStrategy::default();
        let decompressor =
            crate::compression::DecompressionStrategy::create_variable_per_value_decompressor(
                &decompression_strategy,
                &encoding,
            )?;
        let decoded = decompressor.decompress(zipped)?;

        let DataBlock::Struct(decoded_struct) = decoded else {
            panic!("expected struct datablock after decode");
        };
        assert_eq!(decoded_struct.children.len(), 2);

        let decoded_id = decoded_struct.children[0].as_fixed_width_ref().unwrap();
        assert_eq!(decoded_id.bits_per_value, 32);
        assert_eq!(decoded_id.data.as_ref(), id_bytes.as_slice());

        let decoded_name = decoded_struct.children[1].as_variable_width_ref().unwrap();
        assert_eq!(decoded_name.bits_per_offset, 32);
        let decoded_offsets = decoded_name.offsets.borrow_to_typed_slice::<i32>();
        assert_eq!(decoded_offsets.as_ref(), name_offsets.as_slice());
        assert_eq!(decoded_name.data.as_ref(), name_bytes.as_slice());

        Ok(())
    }

    #[test]
    fn variable_packed_struct_large_utf8_round_trip() -> Result<()> {
        let arrow_fields: Fields = vec![
            ArrowField::new("value", DataType::Int64, false),
            ArrowField::new("text", DataType::LargeUtf8, false),
        ]
        .into();
        let arrow_struct = ArrowField::new("item", DataType::Struct(arrow_fields), false);
        let struct_field = Field::try_from(&arrow_struct)?;

        let id_block = fixed_block_from_array(Int64Array::from(vec![10, 20, 30, 40]));
        let payload_array = LargeStringArray::from(vec![
            "alpha",
            "a considerably longer payload for testing",
            "mid",
            "z",
        ]);
        let payload_block = variable_block_from_large_string_array(payload_array);

        let struct_block = StructDataBlock {
            children: vec![
                DataBlock::FixedWidth(id_block.clone()),
                DataBlock::VariableWidth(payload_block.clone()),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        };

        let data_block = DataBlock::Struct(struct_block);

        let compression_strategy =
            test_compression_strategy(TestEncoding::StructuralU32, CompressionParams::default());
        let compressor = crate::compression::CompressionStrategy::create_per_value(
            compression_strategy.as_ref(),
            &struct_field,
            &data_block,
        )?;
        let (compressed, encoding) = compressor.compress(data_block)?;

        let PerValueDataBlock::Variable(zipped) = compressed else {
            panic!("expected variable-width packed struct output");
        };

        let decompression_strategy = DefaultDecompressionStrategy::default();
        let decompressor =
            crate::compression::DecompressionStrategy::create_variable_per_value_decompressor(
                &decompression_strategy,
                &encoding,
            )?;
        let decoded = decompressor.decompress(zipped)?;

        let DataBlock::Struct(decoded_struct) = decoded else {
            panic!("expected struct datablock after decode");
        };

        let decoded_id = decoded_struct.children[0].as_fixed_width_ref().unwrap();
        assert_eq!(decoded_id.bits_per_value, 64);
        assert_eq!(decoded_id.data.as_ref(), id_block.data.as_ref());

        let decoded_payload = decoded_struct.children[1].as_variable_width_ref().unwrap();
        assert_eq!(decoded_payload.bits_per_offset, 64);
        assert_eq!(
            decoded_payload
                .offsets
                .borrow_to_typed_slice::<i64>()
                .as_ref(),
            payload_block
                .offsets
                .borrow_to_typed_slice::<i64>()
                .as_ref()
        );
        assert_eq!(decoded_payload.data.as_ref(), payload_block.data.as_ref());

        Ok(())
    }

    #[tokio::test]
    async fn variable_packed_struct_utf8_round_trip() {
        // schema: Struct<id: UInt32, uri: Utf8, long_text: LargeUtf8>
        let fields = Fields::from(vec![
            Arc::new(ArrowField::new("id", DataType::UInt32, false)),
            Arc::new(ArrowField::new("uri", DataType::Utf8, false)),
            Arc::new(ArrowField::new("long_text", DataType::LargeUtf8, false)),
        ]);

        // mark struct as packed
        let mut meta = HashMap::new();
        meta.insert(PACKED_STRUCT_META_KEY.to_string(), "true".to_string());

        let array = Arc::new(StructArray::from(vec![
            (
                fields[0].clone(),
                Arc::new(UInt32Array::from(vec![1, 2, 3])) as ArrayRef,
            ),
            (
                fields[1].clone(),
                Arc::new(StringArray::from(vec![
                    Some("a"),
                    Some("b"),
                    Some("/tmp/x"),
                ])) as ArrayRef,
            ),
            (
                fields[2].clone(),
                Arc::new(LargeStringArray::from(vec![
                    Some("alpha"),
                    Some("a considerably longer payload for testing"),
                    Some("mid"),
                ])) as ArrayRef,
            ),
        ]));

        let test_cases = TestCases::default()
            .with_u32_structural_encodings()
            .with_expected_encoding("variable_packed_struct");

        check_round_trip_encoding_of_data(vec![array], &test_cases, meta).await;
    }

    #[rstest::rstest]
    #[case::list(false)]
    #[case::large_list(true)]
    #[tokio::test]
    async fn variable_packed_struct_empty_lists(#[case] large: bool) {
        let values = Arc::new(StructArray::from(vec![
            (
                Arc::new(ArrowField::new("id", DataType::UInt32, false)),
                Arc::new(UInt32Array::from(vec![1, 2])) as ArrayRef,
            ),
            (
                Arc::new(ArrowField::new("text", DataType::Utf8, false)),
                Arc::new(StringArray::from(vec!["first", "last"])) as ArrayRef,
            ),
            (
                Arc::new(ArrowField::new("large_text", DataType::LargeUtf8, false)),
                Arc::new(LargeStringArray::from(vec!["first", "last"])) as ArrayRef,
            ),
        ]));
        let item = Arc::new(
            ArrowField::new("item", values.data_type().clone(), false).with_metadata(
                HashMap::from([(PACKED_STRUCT_META_KEY.to_string(), "true".to_string())]),
            ),
        );
        let validity = Some(NullBuffer::from(vec![true, true, false, true]));
        let array: ArrayRef = if large {
            Arc::new(LargeListArray::new(
                item,
                OffsetBuffer::new(vec![0i64, 1, 1, 1, 2].into()),
                values,
                validity,
            ))
        } else {
            Arc::new(ListArray::new(
                item,
                OffsetBuffer::new(vec![0i32, 1, 1, 1, 2].into()),
                values,
                validity,
            ))
        };
        let test_cases = TestCases::default()
            .with_u32_structural_encodings()
            .with_batch_size(1)
            .with_range(1..3)
            .with_expected_encoding("variable_packed_struct");
        check_round_trip_encoding_of_data(vec![array], &test_cases, HashMap::new()).await;
    }

    #[test]
    fn variable_packed_struct_multi_variable_round_trip() -> Result<()> {
        let arrow_fields: Fields = vec![
            ArrowField::new("category", DataType::Utf8, false),
            ArrowField::new("payload", DataType::Binary, false),
            ArrowField::new("count", DataType::Int32, false),
        ]
        .into();
        let arrow_struct = ArrowField::new("item", DataType::Struct(arrow_fields), false);
        let struct_field = Field::try_from(&arrow_struct)?;

        let category_array = StringArray::from(vec!["red", "blue", "green", "red"]);
        let category_block = variable_block_from_string_array(category_array);
        let payload_values: Vec<Vec<u8>> =
            vec![vec![0x01, 0x02], vec![], vec![0x05, 0x06, 0x07], vec![0xff]];
        let payload_array =
            BinaryArray::from_iter_values(payload_values.iter().map(|v| v.as_slice()));
        let payload_block = variable_block_from_binary_array(payload_array);
        let count_block = fixed_i32_block_from_array(Int32Array::from(vec![1, 2, 3, 4]));

        let struct_block = StructDataBlock {
            children: vec![
                DataBlock::VariableWidth(category_block.clone()),
                DataBlock::VariableWidth(payload_block.clone()),
                DataBlock::FixedWidth(count_block.clone()),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        };

        let data_block = DataBlock::Struct(struct_block);

        let compression_strategy =
            test_compression_strategy(TestEncoding::StructuralU32, CompressionParams::default());
        let compressor = crate::compression::CompressionStrategy::create_per_value(
            compression_strategy.as_ref(),
            &struct_field,
            &data_block,
        )?;
        let (compressed, encoding) = compressor.compress(data_block)?;

        let PerValueDataBlock::Variable(zipped) = compressed else {
            panic!("expected variable-width packed struct output");
        };

        let decompression_strategy = DefaultDecompressionStrategy::default();
        let decompressor =
            crate::compression::DecompressionStrategy::create_variable_per_value_decompressor(
                &decompression_strategy,
                &encoding,
            )?;
        let decoded = decompressor.decompress(zipped)?;

        let DataBlock::Struct(decoded_struct) = decoded else {
            panic!("expected struct datablock after decode");
        };

        let decoded_category = decoded_struct.children[0].as_variable_width_ref().unwrap();
        assert_eq!(decoded_category.bits_per_offset, 32);
        assert_eq!(
            decoded_category
                .offsets
                .borrow_to_typed_slice::<i32>()
                .as_ref(),
            category_block
                .offsets
                .borrow_to_typed_slice::<i32>()
                .as_ref()
        );
        assert_eq!(decoded_category.data.as_ref(), category_block.data.as_ref());

        let decoded_payload = decoded_struct.children[1].as_variable_width_ref().unwrap();
        assert_eq!(decoded_payload.bits_per_offset, 32);
        assert_eq!(
            decoded_payload
                .offsets
                .borrow_to_typed_slice::<i32>()
                .as_ref(),
            payload_block
                .offsets
                .borrow_to_typed_slice::<i32>()
                .as_ref()
        );
        assert_eq!(decoded_payload.data.as_ref(), payload_block.data.as_ref());

        let decoded_count = decoded_struct.children[2].as_fixed_width_ref().unwrap();
        assert_eq!(decoded_count.bits_per_value, 32);
        assert_eq!(decoded_count.data.as_ref(), count_block.data.as_ref());

        Ok(())
    }

    #[test]
    fn variable_packed_struct_requires_v22() {
        let arrow_fields: Fields = vec![
            ArrowField::new("value", DataType::Int64, false),
            ArrowField::new("text", DataType::Utf8, false),
        ]
        .into();
        let arrow_struct = ArrowField::new("item", DataType::Struct(arrow_fields), false);
        let struct_field = Field::try_from(&arrow_struct).unwrap();

        let value_block = fixed_block_from_array(Int64Array::from(vec![1, 2, 3]));
        let text_block =
            variable_block_from_string_array(StringArray::from(vec!["a", "bb", "ccc"]));

        let struct_block = StructDataBlock {
            children: vec![
                DataBlock::FixedWidth(value_block),
                DataBlock::VariableWidth(text_block),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        };

        let compression_strategy =
            test_compression_strategy(TestEncoding::StructuralU16, CompressionParams::default());
        let result =
            compression_strategy.create_per_value(&struct_field, &DataBlock::Struct(struct_block));

        assert!(matches!(result, Err(Error::NotSupported { .. })));
    }

    #[test]
    fn variable_packed_struct_decompress_empty_row() -> Result<()> {
        let strategy = DefaultDecompressionStrategy::default();
        let fixed_decompressor = Arc::from(
            crate::compression::DecompressionStrategy::create_fixed_per_value_decompressor(
                &strategy,
                &EncodingUtils::flat(32, None),
            )?,
        );
        let variable_decompressor = Arc::from(
            crate::compression::DecompressionStrategy::create_variable_per_value_decompressor(
                &strategy,
                &EncodingUtils::variable(EncodingUtils::flat(32, None), None),
            )?,
        );

        let decompressor = PackedStructVariablePerValueDecompressor::new(vec![
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Fixed {
                    bits_per_value: 32,
                    decompressor: fixed_decompressor,
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Variable {
                    bits_per_length: 32,
                    decompressor: variable_decompressor,
                },
            },
        ]);

        let mut row_data = Vec::new();
        row_data.extend_from_slice(&1_u32.to_le_bytes());
        row_data.extend_from_slice(&1_u32.to_le_bytes());
        row_data.extend_from_slice(b"a");
        row_data.extend_from_slice(&2_u32.to_le_bytes());
        row_data.extend_from_slice(&0_u32.to_le_bytes());

        let input = VariableWidthBlock {
            data: LanceBuffer::from(row_data),
            bits_per_offset: 32,
            offsets: LanceBuffer::reinterpret_vec(vec![0_u32, 9_u32, 9_u32, 17_u32]),
            num_values: 3,
            block_info: BlockInfo::new(),
        };

        let decoded = decompressor.decompress(input)?;
        let DataBlock::Struct(decoded_struct) = decoded else {
            panic!("expected struct output");
        };

        let fixed = decoded_struct.children[0].as_fixed_width_ref().unwrap();
        assert_eq!(fixed.bits_per_value, 32);
        assert_eq!(
            fixed.data.borrow_to_typed_slice::<u32>().as_ref(),
            &[1, 0, 2]
        );

        let variable = decoded_struct.children[1].as_variable_width_ref().unwrap();
        assert_eq!(variable.bits_per_offset, 32);
        assert_eq!(
            variable.offsets.borrow_to_typed_slice::<u32>().as_ref(),
            &[0_u32, 1_u32, 1_u32, 1_u32]
        );
        assert_eq!(variable.data.as_ref(), b"a");

        let empty = decompressor.decompress(VariableWidthBlock {
            data: LanceBuffer::empty(),
            bits_per_offset: 32,
            offsets: LanceBuffer::reinterpret_vec(vec![0_u32]),
            num_values: 0,
            block_info: BlockInfo::new(),
        })?;
        let data_type = DataType::Struct(
            vec![
                ArrowField::new("value", DataType::UInt32, false),
                ArrowField::new("text", DataType::Utf8, false),
            ]
            .into(),
        );
        let empty = empty.into_arrow(data_type.clone(), true)?;
        assert_eq!(empty, arrow_array::new_empty_array(&data_type).to_data());

        Ok(())
    }

    #[test]
    fn fixed_packed_struct_round_trip() -> Result<()> {
        let arrow_fields: Fields = vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("value", DataType::Int64, false),
        ]
        .into();
        let arrow_struct = ArrowField::new("item", DataType::Struct(arrow_fields), false);
        let struct_field = Field::try_from(&arrow_struct)?;

        let id_block = fixed_i32_block_from_array(Int32Array::from(vec![1, 2, 3, 4]));
        let value_block = fixed_block_from_array(Int64Array::from(vec![10, 20, 30, 40]));

        let struct_block = StructDataBlock {
            children: vec![
                DataBlock::FixedWidth(id_block.clone()),
                DataBlock::FixedWidth(value_block.clone()),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        };

        let data_block = DataBlock::Struct(struct_block);

        let compression_strategy =
            test_compression_strategy(TestEncoding::StructuralU32, CompressionParams::default());
        let compressor = CompressionStrategy::create_per_value(
            compression_strategy.as_ref(),
            &struct_field,
            &data_block,
        )?;
        let (compressed, encoding) = compressor.compress(data_block)?;

        let PerValueDataBlock::Fixed(zipped) = compressed else {
            panic!("expected fixed-width packed struct output");
        };

        let decompression_strategy = DefaultDecompressionStrategy::default();
        let decompressor =
            crate::compression::DecompressionStrategy::create_fixed_per_value_decompressor(
                &decompression_strategy,
                &encoding,
            )?;
        let decoded = decompressor.decompress(zipped, 4)?;

        let DataBlock::Struct(decoded_struct) = decoded else {
            panic!("expected struct datablock after decode");
        };

        let decoded_id = decoded_struct.children[0].as_fixed_width_ref().unwrap();
        assert_eq!(decoded_id.bits_per_value, 32);
        assert_eq!(decoded_id.data.as_ref(), id_block.data.as_ref());

        let decoded_value = decoded_struct.children[1].as_fixed_width_ref().unwrap();
        assert_eq!(decoded_value.bits_per_value, 64);
        assert_eq!(decoded_value.data.as_ref(), value_block.data.as_ref());

        Ok(())
    }

    #[rstest::rstest]
    #[case::empty(0..0)]
    #[case::first(0..1)]
    #[case::middle(1..2)]
    #[case::suffix(1..3)]
    #[case::full(0..3)]
    fn fixed_packed_struct_miniblock_round_trip(#[case] range: Range<u64>) -> Result<()> {
        let id_block = fixed_i32_block_from_array(Int32Array::from(vec![1, 2, 3]));
        let value_block = fixed_block_from_array(Int64Array::from(vec![10, 20, 30]));

        let mut struct_block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::FixedWidth(id_block.clone()),
                DataBlock::FixedWidth(value_block.clone()),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        });
        struct_block.compute_stat();

        let compressor = PackedStructFixedWidthMiniBlockEncoder::default();
        let (compressed, encoding) = compressor.compress(
            MiniBlockCompressionContext::new(0, false, true),
            struct_block,
        )?;

        let Compression::PackedStruct(packed) = encoding.compression.as_ref().unwrap() else {
            panic!("expected packed struct mini-block encoding");
        };
        assert_eq!(packed.bits_per_value, vec![32, 64]);

        let mut expected = Vec::new();
        for row in 0..3 {
            let id_start = row * 4;
            expected.extend_from_slice(&id_block.data.as_ref()[id_start..id_start + 4]);
            let value_start = row * 8;
            expected.extend_from_slice(&value_block.data.as_ref()[value_start..value_start + 8]);
        }
        assert_eq!(compressed.data.len(), 1);
        assert_eq!(compressed.data[0].as_ref(), expected.as_slice());

        let decompressor = PackedStructFixedWidthMiniBlockDecompressor::try_new(packed)?;
        let planned = decompressor.decoded_bytes_from_chunk(
            &compressed.data,
            range.start,
            range.end - range.start,
        );
        let decoded = MiniBlockDecompressor::decompress_range(
            &decompressor,
            compressed.data,
            compressed.num_values,
            range.clone(),
        )?;
        assert_eq!(planned, Some(decoded.data_size()));
        let DataBlock::Struct(decoded_struct) = decoded else {
            panic!("expected struct datablock after decode");
        };

        let start = range.start as usize;
        let end = range.end as usize;
        let decoded_id = decoded_struct.children[0].as_fixed_width_ref().unwrap();
        assert_eq!(decoded_id.bits_per_value, 32);
        assert_eq!(decoded_id.data.as_ref(), &id_block.data[start * 4..end * 4]);

        let decoded_value = decoded_struct.children[1].as_fixed_width_ref().unwrap();
        assert_eq!(decoded_value.bits_per_value, 64);
        assert_eq!(
            decoded_value.data.as_ref(),
            &value_block.data[start * 8..end * 8]
        );

        Ok(())
    }

    #[rstest::rstest]
    #[case::last_fitting_count(vec![32, 64], u64::MAX / 12, Some(u64::MAX / 12 * 12))]
    #[case::row_count_overflow(vec![32, 64], u64::MAX / 12 + 1, None)]
    #[case::wide_value_fits_bytes(vec![u64::MAX - 7], 8, Some(u64::MAX - 7))]
    #[case::wide_value_overflow(vec![u64::MAX - 7], 9, None)]
    fn fixed_packed_struct_miniblock_planned_bytes_overflow(
        #[case] bits_per_values: Vec<u64>,
        #[case] num_rows: u64,
        #[case] expected: Option<u64>,
    ) {
        let description = PackedStruct {
            values: Some(Box::new(EncodingUtils::flat(
                bits_per_values.iter().sum(),
                None,
            ))),
            bits_per_value: bits_per_values,
        };
        let decompressor =
            PackedStructFixedWidthMiniBlockDecompressor::try_new(&description).unwrap();
        assert_eq!(
            decompressor.decoded_bytes_from_chunk(&[], 0, num_rows),
            expected
        );
    }

    // End-to-end round trip through the file writer. Requesting full-zip on an
    // all-fixed-width struct routes to `PackedStructFixedPerValueEncoder` (mini-block
    // is only chosen for narrow structs), exercising the writer/reader wiring rather
    // than just the block-level compress/decompress above.
    #[tokio::test]
    async fn fixed_packed_struct_full_zip_round_trip() {
        let fields = Fields::from(vec![
            Arc::new(ArrowField::new("id", DataType::Int32, false)),
            Arc::new(ArrowField::new("value", DataType::Int64, false)),
        ]);

        let mut meta = HashMap::new();
        meta.insert(PACKED_STRUCT_META_KEY.to_string(), "true".to_string());
        meta.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_FULLZIP.to_string(),
        );

        let array = Arc::new(StructArray::from(vec![
            (
                fields[0].clone(),
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])) as ArrayRef,
            ),
            (
                fields[1].clone(),
                Arc::new(Int64Array::from(vec![10, 20, 30, 40])) as ArrayRef,
            ),
        ]));

        let test_cases = TestCases::default()
            .with_u32_structural_encodings()
            .with_expected_encoding("packed_struct");

        check_round_trip_encoding_of_data(vec![array], &test_cases, meta).await;
    }

    #[test]
    fn fixed_packed_struct_rejects_variable_child() -> Result<()> {
        let arrow_fields: Fields = vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("name", DataType::Utf8, false),
        ]
        .into();
        let arrow_struct = ArrowField::new("item", DataType::Struct(arrow_fields), false);
        let struct_field = Field::try_from(&arrow_struct)?;

        let struct_block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::FixedWidth(fixed_i32_block_from_array(Int32Array::from(vec![1, 2]))),
                DataBlock::VariableWidth(variable_block_from_string_array(StringArray::from(
                    vec!["a", "bb"],
                ))),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        });

        let encoder = PackedStructFixedPerValueEncoder::new(struct_field.children);
        let err = encoder.compress(struct_block).unwrap_err();
        assert!(matches!(&err, Error::InvalidInput { .. }));
        assert!(
            err.to_string().contains("fixed-width"),
            "unexpected error: {err}"
        );

        Ok(())
    }

    #[test]
    fn packed_struct_variable_decompressor_estimated_size_includes_fsst_child() -> Result<()> {
        use crate::encodings::physical::binary::VariableDecoder;
        use crate::encodings::physical::fsst::FsstPerValueDecompressor;

        let mut symbol_table = vec![0_u8; fsst::fsst::FSST_SYMBOL_TABLE_SIZE];
        let sample = b"hello world hello world hello world";
        let _ = fsst::fsst::compress_into(&mut symbol_table, sample, &[0i32, sample.len() as i32])?;
        let fsst_child: Arc<dyn VariablePerValueDecompressor> =
            Arc::new(FsstPerValueDecompressor::new(
                LanceBuffer::from(symbol_table),
                Box::new(VariableDecoder {}),
            ));
        let fsst_table_size = std::mem::size_of::<fsst::fsst::FsstDecompressor>();
        let child_est = fsst_child.estimated_size_bytes();
        assert!(
            child_est >= fsst_table_size,
            "expected FSST child size ({child_est}) >= FsstDecompressor ({fsst_table_size})"
        );

        let fixed_child: Arc<dyn FixedPerValueDecompressor> = Arc::new(
            ValueDecompressor::from_flat(&crate::format::metadata::Flat {
                bits_per_value: 32,
                data: None,
            }),
        );
        let decompressor = PackedStructVariablePerValueDecompressor::new(vec![
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Fixed {
                    bits_per_value: 32,
                    decompressor: fixed_child.clone(),
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Variable {
                    bits_per_length: 32,
                    decompressor: fsst_child,
                },
            },
        ]);

        // FullZip passes offsets sliced from the page. A zero-length (null)
        // packed row still needs a fixed child placeholder and a string offset.
        let offsets = [12u32, 12, 20].map(u32::to_le_bytes).concat();
        let size = decompressor
            .decompressed_size(&[0; 8], &offsets, 32)
            .unwrap();
        assert!(size >= 2 * 4 + 3 * 4 + 8 * 8);
        assert_eq!(decompressor.decompressed_size(&[], &offsets[..1], 32), None);
        assert_eq!(decompressor.decompressed_size(&[], &offsets, 16), None);
        assert_eq!(decompressor.decompressed_size(&[], &[0; 8], 64), Some(0));
        let est = decompressor.estimated_size_bytes();
        let min_expected = std::mem::size_of::<PackedStructVariablePerValueDecompressor>()
            + 2 * std::mem::size_of::<VariablePackedStructFieldDecoder>()
            + fixed_child.estimated_size_bytes()
            + child_est;
        assert!(
            est >= min_expected,
            "packed struct estimated_size_bytes ({est}) must include field vec and FSST child ({min_expected})"
        );
        Ok(())
    }

    #[test]
    fn planar_variable_packed_struct_fixed_promotion_constant_and_range() -> Result<()> {
        use crate::compression::{DecompressionStrategy, PlanarDecompressionStrategy};
        use arrow_array::{
            Array, BooleanArray, LargeBinaryArray, LargeStringArray, StringArray, StructArray,
            UInt8Array, UInt32Array, UInt64Array, make_array,
        };
        use arrow_schema::{DataType, Field as ArrowField, Fields};

        let base = DefaultDecompressionStrategy::default();

        // 1. All-constant (B == 0) VariablePackedStruct across scalar, Boolean, empty Utf8,
        // non-empty Utf8, Binary, and LargeBinary.
        let const_fields: Fields = vec![
            ArrowField::new("kind", DataType::UInt8, false),
            ArrowField::new("flag", DataType::Boolean, false),
            ArrowField::new("empty_uri", DataType::Utf8, false),
            ArrowField::new("pack_uri", DataType::Utf8, false),
            ArrowField::new("tag", DataType::Binary, false),
            ArrowField::new("large_tag", DataType::LargeBinary, false),
        ]
        .into();
        let const_struct_field = Field::try_from(&ArrowField::new(
            "s",
            DataType::Struct(const_fields.clone()),
            false,
        ))?;
        let const_encoding = EncodingUtils::packed_struct_variable(vec![
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(vec![4_u8].into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(vec![1_u8].into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(b"".to_vec().into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(b"pack_001.blob".to_vec().into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(b"\x01\x02".to_vec().into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(b"xyz".to_vec().into())),
                0,
            ),
        ]);
        let planar = PlanarDecompressionStrategy::with_field(&base, &const_struct_field);
        planar.validate_fixed_zip_width(&const_encoding, 0)?;
        let decoder = planar.create_fixed_per_value_decompressor(&const_encoding)?;
        assert_eq!(decoder.bits_per_value(), 0);

        for num_rows in [0_u64, 5_u64] {
            let block = decoder.decompress(
                FixedWidthDataBlock {
                    data: LanceBuffer::empty(),
                    bits_per_value: 0,
                    num_values: num_rows,
                    block_info: BlockInfo::new(),
                },
                num_rows,
            )?;
            let arr = make_array(block.into_arrow(DataType::Struct(const_fields.clone()), true)?);
            let sa = arr.as_any().downcast_ref::<StructArray>().unwrap();
            assert_eq!(sa.len(), num_rows as usize);
            assert_eq!(
                sa.column(0).as_any().downcast_ref::<UInt8Array>().unwrap(),
                &UInt8Array::from(vec![4_u8; num_rows as usize])
            );
            assert_eq!(
                sa.column(1)
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .unwrap(),
                &BooleanArray::from(vec![true; num_rows as usize])
            );
            assert_eq!(
                sa.column(2).as_any().downcast_ref::<StringArray>().unwrap(),
                &StringArray::from(vec![""; num_rows as usize])
            );
            assert_eq!(
                sa.column(3).as_any().downcast_ref::<StringArray>().unwrap(),
                &StringArray::from(vec!["pack_001.blob"; num_rows as usize])
            );
            assert_eq!(
                sa.column(5)
                    .as_any()
                    .downcast_ref::<LargeBinaryArray>()
                    .unwrap(),
                &LargeBinaryArray::from(vec![b"xyz".as_slice(); num_rows as usize])
            );
        }

        // 2. Fixed-width promoted VariablePackedStruct (56 B/row = 448 bits:
        //    Constant(u8) + Constant(u64) + Flat(u64) + Constant(u32) + Variable(Range(0, 48))).
        let blob_fields: Fields = vec![
            ArrowField::new("kind", DataType::UInt8, false),
            ArrowField::new("position", DataType::UInt64, false),
            ArrowField::new("size", DataType::UInt64, false),
            ArrowField::new("blob_id", DataType::UInt32, false),
            ArrowField::new("blob_uri", DataType::Utf8, false),
        ]
        .into();
        let blob_struct_field = Field::try_from(&ArrowField::new(
            "blob",
            DataType::Struct(blob_fields.clone()),
            false,
        ))?;
        let blob_encoding = EncodingUtils::packed_struct_variable(vec![
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(vec![4_u8].into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(0_u64.to_le_bytes().to_vec().into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::flat(64, None), 64),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(0_u32.to_le_bytes().to_vec().into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::variable(EncodingUtils::range(32, 0, 48), None),
                384,
            ),
        ]);
        let planar_blob = PlanarDecompressionStrategy::with_field(&base, &blob_struct_field);
        planar_blob.validate_fixed_zip_width(&blob_encoding, 448)?;
        let blob_decoder = planar_blob.create_fixed_per_value_decompressor(&blob_encoding)?;
        let uri0 = "_blobs/00000000-0000-0000-0000-000000000001.blob";
        let uri1 = "_blobs/00000000-0000-0000-0000-000000000002.blob";
        assert_eq!(uri0.len(), 48);
        let mut golden = Vec::with_capacity(112);
        golden.extend_from_slice(&1024_u64.to_le_bytes());
        golden.extend_from_slice(uri0.as_bytes());
        golden.extend_from_slice(&0_u64.to_le_bytes()); // External-style size=0 round-trip
        golden.extend_from_slice(uri1.as_bytes());

        let decoded = blob_decoder.decompress(
            FixedWidthDataBlock {
                data: LanceBuffer::from(golden),
                bits_per_value: 448,
                num_values: 2,
                block_info: BlockInfo::new(),
            },
            2,
        )?;
        let arr = make_array(decoded.into_arrow(DataType::Struct(blob_fields), true)?);
        let sa = arr.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(
            sa.column(0).as_any().downcast_ref::<UInt8Array>().unwrap(),
            &UInt8Array::from(vec![4_u8, 4_u8])
        );
        assert_eq!(
            sa.column(2).as_any().downcast_ref::<UInt64Array>().unwrap(),
            &UInt64Array::from(vec![1024_u64, 0_u64])
        );
        assert_eq!(
            sa.column(3).as_any().downcast_ref::<UInt32Array>().unwrap(),
            &UInt32Array::from(vec![0_u32, 0_u32])
        );
        assert_eq!(
            sa.column(4).as_any().downcast_ref::<StringArray>().unwrap(),
            &StringArray::from(vec![uri0, uri1])
        );

        // 3. Single non-zero child (LargeUtf8 Range(64, 0, 4)) + Constant child (zero-copy fast path).
        let large_fields: Fields = vec![
            ArrowField::new("kind", DataType::UInt8, false),
            ArrowField::new("text", DataType::LargeUtf8, false),
        ]
        .into();
        let large_field = Field::try_from(&ArrowField::new(
            "l",
            DataType::Struct(large_fields.clone()),
            false,
        ))?;
        let large_enc = EncodingUtils::packed_struct_variable(vec![
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(vec![3_u8].into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::variable(EncodingUtils::range(64, 0, 4), None),
                32,
            ),
        ]);
        let large_dec = PlanarDecompressionStrategy::with_field(&base, &large_field)
            .create_fixed_per_value_decompressor(&large_enc)?;
        let large_block = large_dec.decompress(
            FixedWidthDataBlock {
                data: LanceBuffer::from(b"abcdwxyz".to_vec()),
                bits_per_value: 32,
                num_values: 2,
                block_info: BlockInfo::new(),
            },
            2,
        )?;
        let large_arr = make_array(large_block.into_arrow(DataType::Struct(large_fields), true)?);
        let large_sa = large_arr.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(
            large_sa
                .column(1)
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .unwrap(),
            &LargeStringArray::from(vec!["abcd", "wxyz"])
        );

        // 4. Variable-width outer VariablePackedStruct with 0-bit Constant child (must not divide by zero,
        //    including empty placeholder row).
        let var_fields: Fields = vec![
            ArrowField::new("kind", DataType::UInt8, false),
            ArrowField::new("uri", DataType::Utf8, false),
        ]
        .into();
        let var_field = Field::try_from(&ArrowField::new(
            "v",
            DataType::Struct(var_fields.clone()),
            false,
        ))?;
        let var_enc = EncodingUtils::packed_struct_variable(vec![
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(vec![3_u8].into())),
                0,
            ),
            EncodingUtils::packed_struct_field_variable(
                EncodingUtils::variable(EncodingUtils::flat(32, None), None),
                32,
            ),
        ]);
        let var_dec = PlanarDecompressionStrategy::with_field(&base, &var_field)
            .create_variable_per_value_decompressor(&var_enc)?;
        let mut row0 = Vec::new();
        row0.extend_from_slice(&3_u32.to_le_bytes());
        row0.extend_from_slice(b"foo");
        let mut row2 = Vec::new();
        row2.extend_from_slice(&5_u32.to_le_bytes());
        row2.extend_from_slice(b"hello");
        let mut packed_rows = Vec::new();
        packed_rows.extend_from_slice(&row0);
        // row 1 is an empty visible placeholder (row_start == row_end)
        packed_rows.extend_from_slice(&row2);
        let var_decoded = var_dec.decompress(VariableWidthBlock {
            data: LanceBuffer::from(packed_rows),
            bits_per_offset: 32,
            offsets: LanceBuffer::reinterpret_vec(vec![0_u32, 7, 7, 16]),
            num_values: 3,
            block_info: BlockInfo::new(),
        })?;
        let var_arr = make_array(var_decoded.into_arrow(DataType::Struct(var_fields), true)?);
        let var_sa = var_arr.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(
            var_sa
                .column(0)
                .as_any()
                .downcast_ref::<UInt8Array>()
                .unwrap(),
            &UInt8Array::from(vec![3_u8, 3_u8, 3_u8])
        );
        assert_eq!(
            var_sa
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap(),
            &StringArray::from(vec!["foo", "", "hello"])
        );

        // 5. Legacy 2.2 DefaultDecompressionStrategy Constant(None) still yields AllNullDataBlock.
        let legacy_const =
            base.create_fixed_per_value_decompressor(&EncodingUtils::constant(None))?;
        let legacy_block = legacy_const.decompress(
            FixedWidthDataBlock {
                data: LanceBuffer::empty(),
                bits_per_value: 0,
                num_values: 3,
                block_info: BlockInfo::new(),
            },
            3,
        )?;
        assert!(matches!(
            legacy_block,
            DataBlock::AllNull(AllNullDataBlock { num_values: 3 })
        ));

        // 6. ConstantDataBlock::into_arrow no longer panics with todo!().
        let cblock = DataBlock::Constant(crate::data::ConstantDataBlock {
            data: LanceBuffer::from(b"ok".to_vec()),
            num_values: 2,
        });
        let carr = make_array(cblock.into_arrow(DataType::Utf8, true)?);
        assert_eq!(
            carr.as_any().downcast_ref::<StringArray>().unwrap(),
            &StringArray::from(vec!["ok", "ok"])
        );

        Ok(())
    }

    #[test]
    fn planar_per_value_rejects_malformed_constant_and_range_inputs() -> Result<()> {
        use crate::compression::{DecompressionStrategy, PlanarDecompressionStrategy};
        use crate::encodings::physical::{
            binary::FixedLengthVariablePerValueDecompressor,
            constant::TypedConstantPerValueDecompressor,
        };
        use arrow_schema::{DataType, Field as ArrowField};

        let base = DefaultDecompressionStrategy::default();

        // Constant(None) rejected in 2.3 Planar.
        let u32_field = Field::try_from(&ArrowField::new("x", DataType::UInt32, false))?;
        let planar_u32 = PlanarDecompressionStrategy::with_field(&base, &u32_field);
        assert!(
            planar_u32
                .create_fixed_per_value_decompressor(&EncodingUtils::constant(None))
                .is_err()
        );
        // Wrong fixed byte width rejected.
        assert!(
            planar_u32
                .create_fixed_per_value_decompressor(&EncodingUtils::constant(Some(
                    vec![1_u8, 2, 3].into()
                )))
                .is_err()
        );

        // Invalid UTF-8 in Constant rejected.
        let utf8_field = Field::try_from(&ArrowField::new("s", DataType::Utf8, false))?;
        let planar_utf8 = PlanarDecompressionStrategy::with_field(&base, &utf8_field);
        assert!(
            planar_utf8
                .create_fixed_per_value_decompressor(&EncodingUtils::constant(Some(
                    vec![0xFF_u8, 0xFE].into()
                )))
                .is_err()
        );

        // Signed i32::MAX overflow rejected BEFORE allocation for Constant.
        let const_dec = TypedConstantPerValueDecompressor::try_new(
            Some(&DataType::Utf8),
            LanceBuffer::from(vec![b'a'; 16]),
        )?;
        let overflow_rows = (i32::MAX as u64 / 16) + 1;
        let err = const_dec.materialize(overflow_rows).unwrap_err();
        assert!(
            err.to_string().contains("signed Arrow offset limit"),
            "{err}"
        );

        // Variable(Range) offset width mismatch with Arrow type rejected.
        assert!(
            planar_utf8
                .create_fixed_per_value_decompressor(&EncodingUtils::variable(
                    EncodingUtils::range(64, 0, 4),
                    None
                ))
                .is_err()
        );
        assert!(
            planar_u32
                .create_fixed_per_value_decompressor(&EncodingUtils::variable(
                    EncodingUtils::range(32, 0, 4),
                    None
                ))
                .is_err()
        );

        // Variable(Range) signed i32::MAX overflow rejected BEFORE allocation.
        let var_meta = crate::format::metadata::Variable {
            offsets: Some(Box::new(EncodingUtils::range(32, 0, 16))),
            values: None,
        };
        let range_dec =
            FixedLengthVariablePerValueDecompressor::try_new(&var_meta, Some(&DataType::Utf8))?;
        let err = range_dec
            .decompress(
                FixedWidthDataBlock {
                    data: LanceBuffer::empty(),
                    bits_per_value: 128,
                    num_values: overflow_rows,
                    block_info: BlockInfo::new(),
                },
                overflow_rows,
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("signed Arrow offset limit"),
            "{err}"
        );

        // Multi-byte UTF-8 valid as a whole buffer ("aéa" = [0x61, 0xC3, 0xA9, 0x61]) but split across
        // 2-byte slice boundary must be rejected!
        let split_utf8_bytes = b"a\xC3\xA9a".to_vec();
        assert!(std::str::from_utf8(&split_utf8_bytes).is_ok());
        let var2 = crate::format::metadata::Variable {
            offsets: Some(Box::new(EncodingUtils::range(32, 0, 2))),
            values: None,
        };
        let range2_dec =
            FixedLengthVariablePerValueDecompressor::try_new(&var2, Some(&DataType::Utf8))?;
        let err = range2_dec
            .decompress(
                FixedWidthDataBlock {
                    data: LanceBuffer::from(split_utf8_bytes),
                    bits_per_value: 16,
                    num_values: 2,
                    block_info: BlockInfo::new(),
                },
                2,
            )
            .unwrap_err();
        assert!(err.to_string().contains("Invalid UTF-8"), "{err}");

        Ok(())
    }
}
