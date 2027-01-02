// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Packed encoding
//!
//! These encodings take struct data and compress it in a way that all fields are collected
//! together.
//!
//! This encoding can be transparent or opaque.  In order to be transparent we must use transparent
//! compression on all children.  Then we can zip together the compressed children.

use std::{borrow::Cow, convert::TryInto, sync::Arc};

use arrow_array::types::UInt64Type;
use arrow_buffer::{BooleanBuffer, bit_util};
use arrow_schema::DataType;
use bytes::Bytes;
use lance_arrow::DataTypeExt;
use lance_core::{Error, Result, datatypes::Field};

use crate::{
    buffer::LanceBuffer,
    compression::{
        CompressionStrategy, FixedPerValueDecompressor, MiniBlockDecompressor,
        VariablePerValueDecompressor,
    },
    data::{
        AllNullDataBlock, BlockInfo, DataBlock, FixedWidthDataBlock, StructDataBlock,
        VariableWidthBlock,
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
        if bits == 0 || bits != flat.bits_per_value {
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
    fn allocates_output(&self) -> bool {
        true
    }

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
                "packed-struct mini-block",
                format!(
                    "selection {:?} exceeds {} values in packed-struct mini-block chunk",
                    range, num_values
                ),
            ));
        }
        let selected_values = range.end - range.start;
        let selected_usize = usize::try_from(selected_values).map_err(|_| {
            Error::corrupt_file_named(
                "packed-struct mini-block",
                format!("packed-struct selection count {selected_values} overflows usize"),
            )
        })?;

        let encoded_data_block = self
            .array_encoding
            .decompress_range(data, num_values, range)?;
        let DataBlock::FixedWidth(encoded_data_block) = encoded_data_block else {
            return Err(Error::corrupt_file_named(
                "packed-struct mini-block",
                "packed-struct inner mini-block decompressor must output FixedWidth DataBlock",
            ));
        };

        if !encoded_data_block.bits_per_value.is_multiple_of(8) {
            return Err(Error::corrupt_file_named(
                "packed-struct mini-block",
                format!(
                    "packed-struct row width {} is not byte-aligned",
                    encoded_data_block.bits_per_value
                ),
            ));
        }
        let encoded_bytes_per_row = usize::try_from(encoded_data_block.bits_per_value / 8)
            .map_err(|_| {
                Error::corrupt_file_named(
                    "packed-struct mini-block",
                    "packed-struct row width overflows usize",
                )
            })?;

        let mut total_child_bytes = 0usize;
        for &bits_per_value in &self.bits_per_values {
            if !bits_per_value.is_multiple_of(8) {
                return Err(Error::corrupt_file_named(
                    "packed-struct mini-block",
                    format!("packed-struct child width {bits_per_value} is not byte-aligned"),
                ));
            }
            let width = usize::try_from(bits_per_value / 8).map_err(|_| {
                Error::corrupt_file_named(
                    "packed-struct mini-block",
                    "packed-struct child width overflows usize",
                )
            })?;
            total_child_bytes = total_child_bytes.checked_add(width).ok_or_else(|| {
                Error::corrupt_file_named(
                    "packed-struct mini-block",
                    "packed-struct child widths overflow usize",
                )
            })?;
        }
        if total_child_bytes > encoded_bytes_per_row {
            return Err(Error::corrupt_file_named(
                "packed-struct mini-block",
                format!(
                    "packed-struct child widths ({total_child_bytes}B) exceed row width ({encoded_bytes_per_row}B)"
                ),
            ));
        }

        let bytes = encoded_data_block.data.as_ref();
        let required_bytes = selected_usize
            .checked_mul(encoded_bytes_per_row)
            .ok_or_else(|| {
                Error::corrupt_file_named(
                    "packed-struct mini-block",
                    "packed-struct byte length overflows usize",
                )
            })?;
        if bytes.len() < required_bytes {
            return Err(Error::corrupt_file_named(
                "packed-struct mini-block",
                format!(
                    "packed-struct inner buffer has {} bytes, expected at least {required_bytes}",
                    bytes.len()
                ),
            ));
        }

        let mut children_data_block = Vec::with_capacity(self.bits_per_values.len());
        let mut field_offset = 0usize;
        for &bits_per_value in &self.bits_per_values {
            let width = (bits_per_value / 8) as usize;
            let mut child_buf: Vec<u8> = Vec::with_capacity(width * selected_usize);

            for j in 0..selected_usize {
                let start = field_offset + (j * encoded_bytes_per_row);
                child_buf.extend_from_slice(&bytes[start..start + width]);
            }
            field_offset += width;

            let child = DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::from(child_buf),
                bits_per_value,
                num_values: selected_values,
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
enum VariablePackedFieldData {
    ZeroWidth,
    Fixed(FixedWidthDataBlock),
    Variable {
        block: VariableWidthBlock,
        bits_per_length: u64,
    },
}

enum PreparedVariableField<'a> {
    Fixed {
        data: &'a [u8],
        width: usize,
    },
    Var32 {
        data: &'a [u8],
        offsets: Cow<'a, [u32]>,
    },
    Var64 {
        data: &'a [u8],
        offsets: Cow<'a, [u64]>,
    },
}

trait RowOffsetOut: arrow_buffer::ArrowNativeType + Copy {
    fn from_usize_unchecked(offset: usize) -> Self;
}

impl RowOffsetOut for u32 {
    #[inline(always)]
    fn from_usize_unchecked(offset: usize) -> Self {
        offset as Self
    }
}

impl RowOffsetOut for u64 {
    #[inline(always)]
    fn from_usize_unchecked(offset: usize) -> Self {
        offset as Self
    }
}

fn prepare_variable_packed_fields<'a>(
    num_values: usize,
    field_data: &'a [VariablePackedFieldData],
) -> Result<(Vec<PreparedVariableField<'a>>, usize)> {
    let expected_offsets = num_values
        .checked_add(1)
        .ok_or_else(|| Error::invalid_input("Packed struct row count overflow"))?;
    let mut prepared = Vec::with_capacity(field_data.len());
    let mut total_bytes = 0usize;

    for field in field_data {
        match field {
            VariablePackedFieldData::ZeroWidth => {}
            VariablePackedFieldData::Fixed(block) => {
                if !block.bits_per_value.is_multiple_of(8) {
                    return Err(Error::invalid_input(
                        "Packed struct encoding requires byte-aligned fixed-width children",
                    ));
                }
                let width = usize::try_from(block.bits_per_value / 8)
                    .map_err(|_| Error::invalid_input("Packed struct row size overflow"))?;
                let field_bytes = num_values
                    .checked_mul(width)
                    .ok_or_else(|| Error::invalid_input("Packed struct row size overflow"))?;
                let data = block.data.as_ref();
                if field_bytes > data.len() {
                    return Err(Error::invalid_input(
                        "Packed struct fixed child out of bounds",
                    ));
                }
                total_bytes = total_bytes
                    .checked_add(field_bytes)
                    .ok_or_else(|| Error::invalid_input("Packed struct row data size overflow"))?;
                if width > 0 {
                    prepared.push(PreparedVariableField::Fixed {
                        data: &data[..field_bytes],
                        width,
                    });
                }
            }
            VariablePackedFieldData::Variable {
                block,
                bits_per_length,
            } => {
                if !bits_per_length.is_multiple_of(8) {
                    return Err(Error::invalid_input(
                        "Packed struct variable children must have byte-aligned length prefixes",
                    ));
                }
                let prefix_bytes = usize::try_from(*bits_per_length / 8).map_err(|_| {
                    Error::invalid_input(
                        "Packed struct variable children must use 32 or 64-bit length prefixes",
                    )
                })?;
                if !(prefix_bytes == 4 || prefix_bytes == 8) {
                    return Err(Error::invalid_input(
                        "Packed struct variable children must use 32 or 64-bit length prefixes",
                    ));
                }
                let data = block.data.as_ref();
                match block.bits_per_offset {
                    32 => {
                        if prefix_bytes != std::mem::size_of::<u32>() {
                            return Err(Error::invalid_input(
                                "Packed struct variable child length prefix mismatch",
                            ));
                        }
                        let min_offset_bytes = expected_offsets
                            .checked_mul(std::mem::size_of::<u32>())
                            .ok_or_else(|| {
                                Error::invalid_input(
                                    "Packed struct variable child offsets out of bounds",
                                )
                            })?;
                        if block.offsets.len() < min_offset_bytes
                            || !block
                                .offsets
                                .len()
                                .is_multiple_of(std::mem::size_of::<u32>())
                        {
                            return Err(Error::invalid_input(
                                "Packed struct variable child offsets out of bounds",
                            ));
                        }
                        let offsets = block.offsets.borrow_to_typed_view::<u32>();
                        let mut field_bytes = num_values
                            .checked_mul(std::mem::size_of::<u32>())
                            .ok_or_else(|| {
                                Error::invalid_input("Packed struct row data size overflow")
                            })?;
                        for pair in offsets[..expected_offsets].windows(2) {
                            let start = pair[0] as usize;
                            let end = pair[1] as usize;
                            if end > data.len() || end < start {
                                return Err(Error::invalid_input(
                                    "Packed struct variable child offsets out of bounds",
                                ));
                            }
                            field_bytes =
                                field_bytes.checked_add(end - start).ok_or_else(|| {
                                    Error::invalid_input("Packed struct row data size overflow")
                                })?;
                        }
                        total_bytes = total_bytes.checked_add(field_bytes).ok_or_else(|| {
                            Error::invalid_input("Packed struct row data size overflow")
                        })?;
                        prepared.push(PreparedVariableField::Var32 { data, offsets });
                    }
                    64 => {
                        if prefix_bytes != std::mem::size_of::<u64>() {
                            return Err(Error::invalid_input(
                                "Packed struct variable child length prefix mismatch",
                            ));
                        }
                        let min_offset_bytes = expected_offsets
                            .checked_mul(std::mem::size_of::<u64>())
                            .ok_or_else(|| {
                                Error::invalid_input(
                                    "Packed struct variable child offsets out of bounds",
                                )
                            })?;
                        if block.offsets.len() < min_offset_bytes
                            || !block
                                .offsets
                                .len()
                                .is_multiple_of(std::mem::size_of::<u64>())
                        {
                            return Err(Error::invalid_input(
                                "Packed struct variable child offsets out of bounds",
                            ));
                        }
                        let offsets = block.offsets.borrow_to_typed_view::<u64>();
                        let mut field_bytes = num_values
                            .checked_mul(std::mem::size_of::<u64>())
                            .ok_or_else(|| {
                                Error::invalid_input("Packed struct row data size overflow")
                            })?;
                        for pair in offsets[..expected_offsets].windows(2) {
                            let start = usize::try_from(pair[0]).map_err(|_| {
                                Error::invalid_input(
                                    "Packed struct variable child offsets out of bounds",
                                )
                            })?;
                            let end = usize::try_from(pair[1]).map_err(|_| {
                                Error::invalid_input(
                                    "Packed struct variable child offsets out of bounds",
                                )
                            })?;
                            if end > data.len() || end < start {
                                return Err(Error::invalid_input(
                                    "Packed struct variable child offsets out of bounds",
                                ));
                            }
                            field_bytes =
                                field_bytes.checked_add(end - start).ok_or_else(|| {
                                    Error::invalid_input("Packed struct row data size overflow")
                                })?;
                        }
                        total_bytes = total_bytes.checked_add(field_bytes).ok_or_else(|| {
                            Error::invalid_input("Packed struct row data size overflow")
                        })?;
                        prepared.push(PreparedVariableField::Var64 { data, offsets });
                    }
                    _ => {
                        return Err(Error::invalid_input(
                            "Packed struct variable child must use 32 or 64-bit offsets",
                        ));
                    }
                }
            }
        }
    }

    Ok((prepared, total_bytes))
}

fn zip_prepared_variable_rows<O: RowOffsetOut>(
    num_values: usize,
    total_bytes: usize,
    fields: &[PreparedVariableField<'_>],
) -> (Vec<u8>, Vec<O>) {
    let mut row_data: Vec<u8> = Vec::with_capacity(total_bytes);
    let mut row_offsets: Vec<O> = Vec::with_capacity(num_values + 1);
    row_offsets.push(O::from_usize_unchecked(0));

    // SAFETY:
    // - `row_data` is freshly allocated with capacity `total_bytes`, disjoint from all inputs.
    // - `prepare_variable_packed_fields` verified for every `row in 0..num_values` that each
    //   `Fixed` slice covers `(row + 1) * width` bytes, each `Var32`/`Var64` offset pair has
    //   `start <= end <= data.len()` with `offsets.len() > num_values`, and the exact sum of
    //   written bytes across all rows equals `total_bytes`.
    unsafe {
        let base = row_data.as_mut_ptr();
        let mut dst = base;
        for row in 0..num_values {
            for field in fields {
                match field {
                    PreparedVariableField::Fixed { data, width } => {
                        let w = *width;
                        copy_fixed_width(data.as_ptr().add(row * w), dst, w);
                        dst = dst.add(w);
                    }
                    PreparedVariableField::Var32 { data, offsets } => {
                        let start = *offsets.get_unchecked(row) as usize;
                        let end = *offsets.get_unchecked(row + 1) as usize;
                        let len = end - start;
                        (dst as *mut u32).write_unaligned((len as u32).to_le());
                        dst = dst.add(std::mem::size_of::<u32>());
                        if len > 0 {
                            std::ptr::copy_nonoverlapping(data.as_ptr().add(start), dst, len);
                            dst = dst.add(len);
                        }
                    }
                    PreparedVariableField::Var64 { data, offsets } => {
                        let start = *offsets.get_unchecked(row) as usize;
                        let end = *offsets.get_unchecked(row + 1) as usize;
                        let len = end - start;
                        (dst as *mut u64).write_unaligned((len as u64).to_le());
                        dst = dst.add(std::mem::size_of::<u64>());
                        if len > 0 {
                            std::ptr::copy_nonoverlapping(data.as_ptr().add(start), dst, len);
                            dst = dst.add(len);
                        }
                    }
                }
            }
            row_offsets.push(O::from_usize_unchecked(dst.offset_from(base) as usize));
        }
        debug_assert_eq!(dst.offset_from(base) as usize, total_bytes);
        row_data.set_len(total_bytes);
    }

    (row_data, row_offsets)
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

/// Maximum byte length for encoding a constant variable-width child inline as a Lance 2.3
/// per-value `Constant`. Bounds per-page `ColumnMetadata` growth while covering 48-byte Managed
/// Blob v2 URIs and common relative external paths. Fixed-width scalars always use `Constant`
/// when all valid values are equal.
pub(crate) const MAX_INLINE_CONSTANT_BYTES: usize = 256;

/// Maximum byte length `L` for encoding an equal-length variable-width child as fixed-width
/// `Variable { offsets: Range(0, L) }` when doing so promotes the entire packed
/// struct row to fixed-width `ZippedValues` (eliminating `rep_index`).
///
/// Chosen from Local NVMe and AWS S3 ablation benchmarks: `64 B` covers 48-byte Managed Blob v2
/// `_blobs/<uuid>.blob` URIs and short relative external URIs while avoiding the `L >= 96 B`
/// storage amplification and `L >= 160 B` full-scan regression against FSST.
pub(crate) const MAX_FIXED_RANGE_BYTES: usize = 64;

enum AdaptiveChildPlan {
    Constant(Bytes),
    FixedRangeCandidate {
        len: usize,
        bits_per_offset: u8,
        /// Starting byte offset in `VariableWidthBlock::data` when `validity` is `None` and every
        /// row `i` occupies `base + i * len..base + (i + 1) * len` contiguously.
        contiguous_base: Option<usize>,
    },
    Default,
}

trait OffsetScalar: arrow_buffer::ArrowNativeType + Copy {
    fn into_usize(self) -> Option<usize>;
}

impl OffsetScalar for u32 {
    #[inline]
    fn into_usize(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

impl OffsetScalar for u64 {
    #[inline]
    fn into_usize(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

fn inspect_boolean_constant(
    block: &FixedWidthDataBlock,
    num_values: usize,
    validity: Option<&BooleanBuffer>,
) -> Option<Bytes> {
    let bytes = block.data.as_ref();
    let val = match block.bits_per_value {
        1 => {
            if bytes.len() < num_values.div_ceil(8) {
                return None;
            }
            match validity {
                None => {
                    let first = bit_util::get_bit(bytes, 0);
                    let full_bytes = num_values / 8;
                    let expected_byte = if first { u8::MAX } else { 0_u8 };
                    if !bytes[..full_bytes].iter().all(|&b| b == expected_byte) {
                        return None;
                    }
                    for row in (full_bytes * 8)..num_values {
                        if bit_util::get_bit(bytes, row) != first {
                            return None;
                        }
                    }
                    first
                }
                Some(valid) => {
                    let mut valid_indices = valid.set_indices();
                    let first_row = valid_indices.next()?;
                    let first = bit_util::get_bit(bytes, first_row);
                    if !valid_indices.all(|row| bit_util::get_bit(bytes, row) == first) {
                        return None;
                    }
                    first
                }
            }
        }
        8 => {
            if bytes.len() < num_values {
                return None;
            }
            match validity {
                None => {
                    let first = bytes[0] != 0;
                    if !bytes[1..num_values].iter().all(|&b| (b != 0) == first) {
                        return None;
                    }
                    first
                }
                Some(valid) => {
                    let mut valid_indices = valid.set_indices();
                    let first_row = valid_indices.next()?;
                    let first = bytes[first_row] != 0;
                    if !valid_indices.all(|row| (bytes[row] != 0) == first) {
                        return None;
                    }
                    first
                }
            }
        }
        _ => return None,
    };
    Some(Bytes::from_static(if val { &[1] } else { &[0] }))
}

fn inspect_fixed_constant(
    field: &Field,
    block: &FixedWidthDataBlock,
    validity: Option<&BooleanBuffer>,
) -> Option<Bytes> {
    let num_values = usize::try_from(block.num_values).ok()?;
    if num_values == 0 {
        return None;
    }
    let data_type = field.data_type();
    if data_type == DataType::Boolean {
        return inspect_boolean_constant(block, num_values, validity);
    }
    if matches!(
        data_type,
        DataType::FixedSizeList(_, _) | DataType::Struct(_)
    ) {
        return None;
    }
    let width = data_type.byte_width_opt()?;
    if width == 0 {
        return None;
    }
    let expected_bits = (width as u64).checked_mul(8)?;
    if block.bits_per_value != expected_bits {
        return None;
    }
    let total_bytes = num_values.checked_mul(width)?;
    let bytes = block.data.as_ref();
    if bytes.len() < total_bytes {
        return None;
    }
    let bytes = &bytes[..total_bytes];

    match validity {
        None => {
            let first = &bytes[..width];
            let all_equal = match width {
                1 => {
                    let first_byte = bytes[0];
                    bytes[1..].iter().all(|&b| b == first_byte)
                }
                2 => {
                    let first_arr: [u8; 2] = first.try_into().ok()?;
                    bytes[2..]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .all(|c| *c == first_arr)
                }
                4 => {
                    let first_arr: [u8; 4] = first.try_into().ok()?;
                    bytes[4..]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|c| *c == first_arr)
                }
                8 => {
                    let first_arr: [u8; 8] = first.try_into().ok()?;
                    bytes[8..]
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .all(|c| *c == first_arr)
                }
                _ => bytes[width..].chunks_exact(width).all(|c| c == first),
            };
            all_equal.then(|| Bytes::copy_from_slice(first))
        }
        Some(valid) => {
            let mut valid_indices = valid.set_indices();
            let first_row = valid_indices.next()?;
            let first = &bytes[first_row * width..(first_row + 1) * width];
            for row in valid_indices {
                if &bytes[row * width..(row + 1) * width] != first {
                    return None;
                }
            }
            Some(Bytes::copy_from_slice(first))
        }
    }
}

fn inspect_variable_offsets<T: OffsetScalar>(
    offs: &[T],
    data: &[u8],
    num_values: usize,
    bits_per_offset: u8,
    validate_utf8: bool,
    max_signed_offset: u64,
    validity: Option<&BooleanBuffer>,
) -> AdaptiveChildPlan {
    if offs.len() != num_values + 1 {
        return AdaptiveChildPlan::Default;
    }
    let total_fits_signed = |len: usize| {
        (num_values as u64)
            .checked_mul(len as u64)
            .is_some_and(|total| total <= max_signed_offset)
    };

    match validity {
        None => {
            let (Some(first_start), Some(last_end)) =
                (offs[0].into_usize(), offs[num_values].into_usize())
            else {
                return AdaptiveChildPlan::Default;
            };
            if first_start > data.len() || last_end > data.len() {
                return AdaptiveChildPlan::Default;
            }
            // Fast path for all-empty values (e.g. Inline Blob v2 `blob_uri == ""`):
            // check offsets without touching `data`.
            if first_start == last_end {
                let first_raw = offs[0];
                if offs[1..].iter().all(|&o| o == first_raw) {
                    return AdaptiveChildPlan::Constant(Bytes::new());
                }
                return AdaptiveChildPlan::Default;
            }

            let Some(first_end) = offs[1].into_usize() else {
                return AdaptiveChildPlan::Default;
            };
            if first_end < first_start || first_end > data.len() {
                return AdaptiveChildPlan::Default;
            }
            let common_len = first_end - first_start;
            if common_len > MAX_INLINE_CONSTANT_BYTES {
                return AdaptiveChildPlan::Default;
            }
            // Necessary condition for every row to have length `common_len`:
            // telescoping sum of `offs[i + 1] - offs[i]` must equal `num_values * common_len`.
            if last_end.checked_sub(first_start) != num_values.checked_mul(common_len) {
                return AdaptiveChildPlan::Default;
            }

            let first_slice = &data[first_start..first_end];
            let mut all_equal = true;
            let mut prev = first_end;
            for &raw_end in &offs[2..] {
                let Some(end) = raw_end.into_usize() else {
                    return AdaptiveChildPlan::Default;
                };
                if end < prev || end > data.len() || end - prev != common_len {
                    return AdaptiveChildPlan::Default;
                }
                if all_equal && &data[prev..end] != first_slice {
                    all_equal = false;
                    if common_len == 0 || common_len > MAX_FIXED_RANGE_BYTES {
                        return AdaptiveChildPlan::Default;
                    }
                }
                prev = end;
            }

            if all_equal {
                if !total_fits_signed(common_len) {
                    return AdaptiveChildPlan::Default;
                }
                if validate_utf8 && std::str::from_utf8(first_slice).is_err() {
                    return AdaptiveChildPlan::Default;
                }
                AdaptiveChildPlan::Constant(Bytes::copy_from_slice(first_slice))
            } else if common_len > 0
                && common_len <= MAX_FIXED_RANGE_BYTES
                && total_fits_signed(common_len)
            {
                AdaptiveChildPlan::FixedRangeCandidate {
                    len: common_len,
                    bits_per_offset,
                    contiguous_base: Some(first_start),
                }
            } else {
                AdaptiveChildPlan::Default
            }
        }
        Some(valid) => {
            let mut valid_indices = valid.set_indices();
            let Some(first_row) = valid_indices.next() else {
                return AdaptiveChildPlan::Default;
            };
            let (Some(first_start), Some(first_end)) = (
                offs[first_row].into_usize(),
                offs[first_row + 1].into_usize(),
            ) else {
                return AdaptiveChildPlan::Default;
            };
            if first_end < first_start || first_end > data.len() {
                return AdaptiveChildPlan::Default;
            }
            let common_len = first_end - first_start;
            if common_len > MAX_INLINE_CONSTANT_BYTES {
                return AdaptiveChildPlan::Default;
            }
            let first_slice = &data[first_start..first_end];
            let mut all_equal = true;

            for row in valid_indices {
                let (Some(start), Some(end)) = (offs[row].into_usize(), offs[row + 1].into_usize())
                else {
                    return AdaptiveChildPlan::Default;
                };
                if end < start || end > data.len() || end - start != common_len {
                    return AdaptiveChildPlan::Default;
                }
                if all_equal && &data[start..end] != first_slice {
                    all_equal = false;
                    if common_len == 0 || common_len > MAX_FIXED_RANGE_BYTES {
                        return AdaptiveChildPlan::Default;
                    }
                }
            }

            if all_equal {
                if !total_fits_signed(common_len) {
                    return AdaptiveChildPlan::Default;
                }
                if validate_utf8 && std::str::from_utf8(first_slice).is_err() {
                    return AdaptiveChildPlan::Default;
                }
                AdaptiveChildPlan::Constant(Bytes::copy_from_slice(first_slice))
            } else if common_len > 0
                && common_len <= MAX_FIXED_RANGE_BYTES
                && total_fits_signed(common_len)
            {
                AdaptiveChildPlan::FixedRangeCandidate {
                    len: common_len,
                    bits_per_offset,
                    contiguous_base: None,
                }
            } else {
                AdaptiveChildPlan::Default
            }
        }
    }
}

fn inspect_variable_child(
    field: &Field,
    block: &VariableWidthBlock,
    validity: Option<&BooleanBuffer>,
) -> AdaptiveChildPlan {
    let Ok(num_values) = usize::try_from(block.num_values) else {
        return AdaptiveChildPlan::Default;
    };
    if num_values == 0 {
        return AdaptiveChildPlan::Default;
    }
    let (validate_utf8, max_signed_offset) = match (field.data_type(), block.bits_per_offset) {
        (DataType::Utf8, 32) => (true, i32::MAX as u64),
        (DataType::Binary, 32) => (false, i32::MAX as u64),
        (DataType::LargeUtf8, 64) => (true, i64::MAX as u64),
        (DataType::LargeBinary, 64) => (false, i64::MAX as u64),
        _ => return AdaptiveChildPlan::Default,
    };

    let Some(expected_offsets_len) = num_values.checked_add(1) else {
        return AdaptiveChildPlan::Default;
    };
    if block.bits_per_offset == 32 {
        if block.offsets.len() != expected_offsets_len * std::mem::size_of::<u32>() {
            return AdaptiveChildPlan::Default;
        }
        let offs = block.offsets.borrow_to_typed_slice::<u32>();
        inspect_variable_offsets(
            offs.as_ref(),
            block.data.as_ref(),
            num_values,
            32,
            validate_utf8,
            max_signed_offset,
            validity,
        )
    } else {
        if block.offsets.len() != expected_offsets_len * std::mem::size_of::<u64>() {
            return AdaptiveChildPlan::Default;
        }
        let offs = block.offsets.borrow_to_typed_slice::<u64>();
        inspect_variable_offsets(
            offs.as_ref(),
            block.data.as_ref(),
            num_values,
            64,
            validate_utf8,
            max_signed_offset,
            validity,
        )
    }
}

enum FixedRowChildSource {
    Contiguous {
        data: LanceBuffer,
        base: usize,
        width: usize,
    },
    IndexedRange {
        block: VariableWidthBlock,
        width: usize,
    },
}

fn copy_indexed_range_single(
    block: &VariableWidthBlock,
    width: usize,
    num_values: usize,
    validity: Option<&BooleanBuffer>,
) -> Result<LanceBuffer> {
    let total_bytes = num_values
        .checked_mul(width)
        .ok_or_else(|| Error::invalid_input("Packed struct fixed row buffer overflow"))?;
    let mut out = vec![0_u8; total_bytes];
    let src = block.data.as_ref();
    match (block.bits_per_offset, validity) {
        (32, Some(valid)) => {
            let offs = block.offsets.borrow_to_typed_slice::<u32>();
            let offs = offs.as_ref();
            for row in valid.set_indices() {
                let start = offs[row] as usize;
                let end = offs[row + 1] as usize;
                out[row * width..(row + 1) * width].copy_from_slice(&src[start..end]);
            }
        }
        (64, Some(valid)) => {
            let offs = block.offsets.borrow_to_typed_slice::<u64>();
            let offs = offs.as_ref();
            for row in valid.set_indices() {
                let start = offs[row] as usize;
                let end = offs[row + 1] as usize;
                out[row * width..(row + 1) * width].copy_from_slice(&src[start..end]);
            }
        }
        (32, None) => {
            let offs = block.offsets.borrow_to_typed_slice::<u32>();
            let offs = offs.as_ref();
            for row in 0..num_values {
                let start = offs[row] as usize;
                let end = offs[row + 1] as usize;
                out[row * width..(row + 1) * width].copy_from_slice(&src[start..end]);
            }
        }
        (64, None) => {
            let offs = block.offsets.borrow_to_typed_slice::<u64>();
            let offs = offs.as_ref();
            for row in 0..num_values {
                let start = offs[row] as usize;
                let end = offs[row + 1] as usize;
                out[row * width..(row + 1) * width].copy_from_slice(&src[start..end]);
            }
        }
        (other, _) => {
            return Err(Error::invalid_input(format!(
                "Packed struct fixed-range child must use 32 or 64-bit offsets, got {other}"
            )));
        }
    }
    Ok(LanceBuffer::from(out))
}

/// Copy `width` non-overlapping bytes from `src` to `dst`, avoiding dynamic `memcpy`
/// dispatch for common fixed-width scalar sizes.
///
/// # Safety
/// - `src` must be valid for reads of `width` bytes.
/// - `dst` must be valid for writes of `width` bytes.
/// - The memory regions `[src, src + width)` and `[dst, dst + width)` must not overlap.
#[inline(always)]
unsafe fn copy_fixed_width(src: *const u8, dst: *mut u8, width: usize) {
    match width {
        0 => {}
        1 => *dst = *src,
        2 => (dst as *mut u16).write_unaligned((src as *const u16).read_unaligned()),
        4 => (dst as *mut u32).write_unaligned((src as *const u32).read_unaligned()),
        8 => (dst as *mut u64).write_unaligned((src as *const u64).read_unaligned()),
        16 => (dst as *mut u128).write_unaligned((src as *const u128).read_unaligned()),
        _ => std::ptr::copy_nonoverlapping(src, dst, width),
    }
}

fn pack_fixed_rows(
    sources: Vec<FixedRowChildSource>,
    num_values: u64,
    total_fixed_bits: u64,
    validity: Option<&BooleanBuffer>,
) -> Result<FixedWidthDataBlock> {
    if total_fixed_bits == 0 || num_values == 0 {
        return Ok(FixedWidthDataBlock {
            data: LanceBuffer::empty(),
            bits_per_value: total_fixed_bits,
            num_values,
            block_info: BlockInfo::new(),
        });
    }

    let n = usize::try_from(num_values)
        .map_err(|_| Error::invalid_input("Packed struct row count overflows usize"))?;
    let row_bytes = (total_fixed_bits / 8) as usize;
    let total_bytes = n
        .checked_mul(row_bytes)
        .ok_or_else(|| Error::invalid_input("Packed struct fixed row buffer overflow"))?;

    // Single non-zero child fast path: zero-copy when contiguous, single scatter when nullable range.
    if sources.len() == 1 {
        let data = match sources.into_iter().next().expect("checked len == 1") {
            FixedRowChildSource::Contiguous { data, base, width } => {
                debug_assert_eq!(width, row_bytes);
                let end = base.checked_add(total_bytes).ok_or_else(|| {
                    Error::invalid_input("Packed struct contiguous child range overflow")
                })?;
                if end > data.len() {
                    return Err(Error::invalid_input(
                        "Packed struct fixed child out of bounds",
                    ));
                }
                data.slice_with_length(base, total_bytes)
            }
            FixedRowChildSource::IndexedRange { block, width } => {
                debug_assert_eq!(width, row_bytes);
                copy_indexed_range_single(&block, width, n, validity)?
            }
        };
        return Ok(FixedWidthDataBlock {
            data,
            bits_per_value: total_fixed_bits,
            num_values,
            block_info: BlockInfo::new(),
        });
    }

    let all_contiguous = sources
        .iter()
        .all(|s| matches!(s, FixedRowChildSource::Contiguous { .. }));

    if all_contiguous {
        let mut slices = Vec::with_capacity(sources.len());
        let mut width_sum = 0_usize;
        for source in &sources {
            let FixedRowChildSource::Contiguous { data, base, width } = source else {
                unreachable!("checked all_contiguous");
            };
            let child_bytes = n
                .checked_mul(*width)
                .ok_or_else(|| Error::invalid_input("Packed struct fixed child size overflow"))?;
            let end = base
                .checked_add(child_bytes)
                .ok_or_else(|| Error::invalid_input("Packed struct fixed child range overflow"))?;
            let raw = data.as_ref();
            if end > raw.len() {
                return Err(Error::invalid_input(
                    "Packed struct fixed child out of bounds",
                ));
            }
            width_sum = width_sum
                .checked_add(*width)
                .ok_or_else(|| Error::invalid_input("Packed struct row width overflow"))?;
            slices.push((&raw[*base..end], *width));
        }
        if width_sum != row_bytes {
            return Err(Error::invalid_input(
                "Packed struct fixed child widths do not match row size",
            ));
        }

        let mut row_data = Vec::with_capacity(total_bytes);
        // SAFETY:
        // - `row_data` is freshly allocated with capacity `total_bytes == n * row_bytes`,
        //   so it cannot overlap with any borrowed input slice in `slices`.
        // - Each input slice `(d, w)` has verified length `n * w`.
        // - `width_sum == row_bytes` was verified above, so each iteration advances `dst` by
        //   exactly `row_bytes` and advances each `src` by exactly `w`.
        // - After `n` iterations, exactly `n * row_bytes == total_bytes` bytes have been
        //   initialized in `row_data[..total_bytes]`.
        unsafe {
            let mut dst: *mut u8 = row_data.as_mut_ptr();
            // Specialize the common 2-child fixed layout (e.g. Blob v2 inline / single-pack /
            // dedicated 48B) so the tight loop avoids inner slice iteration overhead.
            if let &[(d0, w0), (d1, w1)] = slices.as_slice() {
                let mut s0 = d0.as_ptr();
                let mut s1 = d1.as_ptr();
                for _ in 0..n {
                    copy_fixed_width(s0, dst, w0);
                    dst = dst.add(w0);
                    s0 = s0.add(w0);
                    copy_fixed_width(s1, dst, w1);
                    dst = dst.add(w1);
                    s1 = s1.add(w1);
                }
            } else {
                let mut ptrs: Vec<(*const u8, usize)> =
                    slices.iter().map(|&(d, w)| (d.as_ptr(), w)).collect();
                for _ in 0..n {
                    for (src, width) in &mut ptrs {
                        let w = *width;
                        copy_fixed_width(*src, dst, w);
                        dst = dst.add(w);
                        *src = src.add(w);
                    }
                }
            }
            row_data.set_len(total_bytes);
        }
        debug_assert_eq!(row_data.len(), total_bytes);
        return Ok(FixedWidthDataBlock {
            data: LanceBuffer::from(row_data),
            bits_per_value: total_fixed_bits,
            num_values,
            block_info: BlockInfo::new(),
        });
    }

    // Mixed contiguous + indexed-range children (nullable fixed-range rows):
    // pre-zero the output so invalid fixed-range slots automatically hold valid UTF-8 `0x00` bytes.
    let mut row_data = vec![0_u8; total_bytes];
    let mut col_offset = 0_usize;
    for source in &sources {
        match source {
            FixedRowChildSource::Contiguous { data, base, width } => {
                let child_bytes = n.checked_mul(*width).ok_or_else(|| {
                    Error::invalid_input("Packed struct fixed child size overflow")
                })?;
                let end = base.checked_add(child_bytes).ok_or_else(|| {
                    Error::invalid_input("Packed struct fixed child range overflow")
                })?;
                let raw = data.as_ref();
                if end > raw.len() {
                    return Err(Error::invalid_input(
                        "Packed struct fixed child out of bounds",
                    ));
                }
                let src = &raw[*base..end];
                let width = *width;
                for (row, dst_row) in row_data.chunks_exact_mut(row_bytes).enumerate() {
                    dst_row[col_offset..col_offset + width]
                        .copy_from_slice(&src[row * width..(row + 1) * width]);
                }
                col_offset += width;
            }
            FixedRowChildSource::IndexedRange { block, width } => {
                let src = block.data.as_ref();
                let width = *width;
                match (block.bits_per_offset, validity) {
                    (32, Some(valid)) => {
                        let offs = block.offsets.borrow_to_typed_slice::<u32>();
                        let offs = offs.as_ref();
                        for row in valid.set_indices() {
                            let start = offs[row] as usize;
                            let end = offs[row + 1] as usize;
                            let dst = row * row_bytes + col_offset;
                            row_data[dst..dst + width].copy_from_slice(&src[start..end]);
                        }
                    }
                    (64, Some(valid)) => {
                        let offs = block.offsets.borrow_to_typed_slice::<u64>();
                        let offs = offs.as_ref();
                        for row in valid.set_indices() {
                            let start = offs[row] as usize;
                            let end = offs[row + 1] as usize;
                            let dst = row * row_bytes + col_offset;
                            row_data[dst..dst + width].copy_from_slice(&src[start..end]);
                        }
                    }
                    (32, None) => {
                        let offs = block.offsets.borrow_to_typed_slice::<u32>();
                        let offs = offs.as_ref();
                        for (row, dst_row) in row_data.chunks_exact_mut(row_bytes).enumerate() {
                            let start = offs[row] as usize;
                            let end = offs[row + 1] as usize;
                            dst_row[col_offset..col_offset + width]
                                .copy_from_slice(&src[start..end]);
                        }
                    }
                    (64, None) => {
                        let offs = block.offsets.borrow_to_typed_slice::<u64>();
                        let offs = offs.as_ref();
                        for (row, dst_row) in row_data.chunks_exact_mut(row_bytes).enumerate() {
                            let start = offs[row] as usize;
                            let end = offs[row + 1] as usize;
                            dst_row[col_offset..col_offset + width]
                                .copy_from_slice(&src[start..end]);
                        }
                    }
                    (other, _) => {
                        return Err(Error::invalid_input(format!(
                            "Packed struct fixed-range child must use 32 or 64-bit offsets, got {other}"
                        )));
                    }
                }
                col_offset += width;
            }
        }
    }
    debug_assert_eq!(col_offset, row_bytes);

    Ok(FixedWidthDataBlock {
        data: LanceBuffer::from(row_data),
        bits_per_value: total_fixed_bits,
        num_values,
        block_info: BlockInfo::new(),
    })
}

fn validate_packed_fixed_child(
    field: &Field,
    bits_per_value: u64,
    encoding: &CompressiveEncoding,
) -> Result<()> {
    if !bits_per_value.is_multiple_of(8) {
        return Err(Error::invalid_input(format!(
            "Packed struct encoding requires byte-aligned fixed-width children, got {} bits for '{}'",
            bits_per_value, field.name
        )));
    }
    if bits_per_value == 0
        && !matches!(
            encoding.compression.as_ref(),
            Some(Compression::Constant(_) | Compression::VariablePackedStruct(_))
        )
    {
        return Err(Error::invalid_input(format!(
            "Packed struct zero-bit child '{}' requires Constant or VariablePackedStruct encoding",
            field.name
        )));
    }
    Ok(())
}

enum PreparedAdaptiveChild {
    Constant(Bytes),
    FixedRangeCandidate {
        block: VariableWidthBlock,
        len: usize,
        bits_per_offset: u8,
        contiguous_base: Option<usize>,
    },
    NestedAdaptive(PreparedAdaptiveStruct),
    Compressed {
        data: PerValueDataBlock,
        encoding: CompressiveEncoding,
    },
}

struct PreparedAdaptiveStruct {
    children: Vec<PreparedAdaptiveChild>,
    num_values: u64,
    can_promote_fixed: bool,
    has_fixed_range_candidate: bool,
    total_fixed_bits: u32,
}

#[derive(Debug)]
pub struct PackedStructVariablePerValueEncoder {
    strategy: Arc<dyn CompressionStrategy>,
    fields: Vec<Field>,
    is_adaptive: bool,
}

impl PackedStructVariablePerValueEncoder {
    pub fn new(strategy: Arc<dyn CompressionStrategy>, fields: Vec<Field>) -> Self {
        Self {
            strategy,
            fields,
            is_adaptive: false,
        }
    }

    /// Enable Lance 2.3 adaptive per-value child selection (`Constant`, fixed-length
    /// `Variable(Range)`, and fixed-width `ZippedValues` promotion).
    pub fn with_adaptive_encoding(mut self, is_adaptive: bool) -> Self {
        self.is_adaptive = is_adaptive;
        self
    }

    fn prepare_adaptive_struct(
        strategy: &Arc<dyn CompressionStrategy>,
        fields: &[Field],
        struct_block: StructDataBlock,
        validity: Option<&BooleanBuffer>,
    ) -> Result<PreparedAdaptiveStruct> {
        let num_values = struct_block.children[0].num_values();
        let num_fields = fields.len();

        let plans: Vec<AdaptiveChildPlan> = fields
            .iter()
            .zip(&struct_block.children)
            .map(|(field, child)| match child {
                DataBlock::FixedWidth(fixed) => {
                    if let Some(bytes) = inspect_fixed_constant(field, fixed, validity) {
                        AdaptiveChildPlan::Constant(bytes)
                    } else {
                        AdaptiveChildPlan::Default
                    }
                }
                DataBlock::VariableWidth(var) => inspect_variable_child(field, var, validity),
                _ => AdaptiveChildPlan::Default,
            })
            .collect();

        let mut prepared = Vec::with_capacity(num_fields);
        let mut can_promote_fixed = true;
        let mut has_fixed_range_candidate = false;
        let mut total_fixed_bits: u32 = 0;

        for ((field, child_block), plan) in fields.iter().zip(struct_block.children).zip(plans) {
            match plan {
                AdaptiveChildPlan::Constant(bytes) => {
                    prepared.push(PreparedAdaptiveChild::Constant(bytes));
                }
                AdaptiveChildPlan::FixedRangeCandidate {
                    len,
                    bits_per_offset,
                    contiguous_base,
                } => {
                    let DataBlock::VariableWidth(block) = child_block else {
                        return Err(Error::internal(
                            "FixedRangeCandidate requires VariableWidthBlock".to_string(),
                        ));
                    };
                    has_fixed_range_candidate = true;
                    match (len as u64)
                        .checked_mul(8)
                        .and_then(|bits| u32::try_from(bits).ok())
                        .and_then(|bits| total_fixed_bits.checked_add(bits))
                    {
                        Some(updated) => total_fixed_bits = updated,
                        None => can_promote_fixed = false,
                    }
                    prepared.push(PreparedAdaptiveChild::FixedRangeCandidate {
                        block,
                        len,
                        bits_per_offset,
                        contiguous_base,
                    });
                }
                AdaptiveChildPlan::Default => {
                    // Defer nested variable packed structs' Range decision until the outermost
                    // struct knows whether the entire row can promote to fixed-width ZippedValues.
                    if let DataBlock::Struct(nested_block) = child_block {
                        if nested_block.has_variable_width_child()
                            && !nested_block.children.is_empty()
                            && nested_block.children.len() == field.children.len()
                            && nested_block
                                .children
                                .iter()
                                .all(|c| c.num_values() == num_values)
                        {
                            let nested = Self::prepare_adaptive_struct(
                                strategy,
                                &field.children,
                                nested_block,
                                validity,
                            )?;
                            has_fixed_range_candidate |= nested.has_fixed_range_candidate;
                            if !nested.can_promote_fixed {
                                can_promote_fixed = false;
                            } else {
                                match total_fixed_bits.checked_add(nested.total_fixed_bits) {
                                    Some(updated) => total_fixed_bits = updated,
                                    None => can_promote_fixed = false,
                                }
                            }
                            prepared.push(PreparedAdaptiveChild::NestedAdaptive(nested));
                            continue;
                        }
                        let restored = DataBlock::Struct(nested_block);
                        let compressor = strategy.create_per_value(field, &restored)?;
                        let (compressed, encoding) =
                            compressor.compress_with_validity(restored, validity)?;
                        match &compressed {
                            PerValueDataBlock::Fixed(block) => {
                                validate_packed_fixed_child(
                                    field,
                                    block.bits_per_value,
                                    &encoding,
                                )?;
                                match u32::try_from(block.bits_per_value)
                                    .ok()
                                    .and_then(|bits| total_fixed_bits.checked_add(bits))
                                {
                                    Some(updated) => total_fixed_bits = updated,
                                    None => can_promote_fixed = false,
                                }
                            }
                            PerValueDataBlock::Variable(_) => {
                                can_promote_fixed = false;
                            }
                        }
                        prepared.push(PreparedAdaptiveChild::Compressed {
                            data: compressed,
                            encoding,
                        });
                        continue;
                    }

                    let compressor = strategy.create_per_value(field, &child_block)?;
                    let (compressed, encoding) =
                        compressor.compress_with_validity(child_block, validity)?;
                    match &compressed {
                        PerValueDataBlock::Fixed(block) => {
                            validate_packed_fixed_child(field, block.bits_per_value, &encoding)?;
                            match u32::try_from(block.bits_per_value)
                                .ok()
                                .and_then(|bits| total_fixed_bits.checked_add(bits))
                            {
                                Some(updated) => total_fixed_bits = updated,
                                None => can_promote_fixed = false,
                            }
                        }
                        PerValueDataBlock::Variable(_) => {
                            can_promote_fixed = false;
                        }
                    }
                    prepared.push(PreparedAdaptiveChild::Compressed {
                        data: compressed,
                        encoding,
                    });
                }
            }
        }

        Ok(PreparedAdaptiveStruct {
            children: prepared,
            num_values,
            can_promote_fixed,
            has_fixed_range_candidate,
            total_fixed_bits,
        })
    }

    fn finalize_adaptive_struct(
        strategy: &Arc<dyn CompressionStrategy>,
        fields: &[Field],
        prepared: PreparedAdaptiveStruct,
        validity: Option<&BooleanBuffer>,
        allow_fixed_range: bool,
    ) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let num_values = prepared.num_values;
        let num_fields = fields.len();
        let promote_fixed = prepared.can_promote_fixed
            && (allow_fixed_range || !prepared.has_fixed_range_candidate);

        if promote_fixed {
            let mut field_metadata = Vec::with_capacity(num_fields);
            let mut fixed_sources = Vec::with_capacity(num_fields);

            for (field, child) in fields.iter().zip(prepared.children) {
                match child {
                    PreparedAdaptiveChild::Constant(bytes) => {
                        field_metadata.push(EncodingUtils::packed_struct_field_fixed(
                            EncodingUtils::constant(Some(bytes)),
                            0,
                        ));
                    }
                    PreparedAdaptiveChild::FixedRangeCandidate {
                        block,
                        len,
                        bits_per_offset,
                        contiguous_base,
                    } => {
                        debug_assert!(allow_fixed_range);
                        let bits = (len as u64) * 8;
                        let range_encoding = EncodingUtils::variable(EncodingUtils::range(
                            bits_per_offset as u64,
                            0,
                            len as u64,
                        ));
                        field_metadata.push(EncodingUtils::packed_struct_field_fixed(
                            range_encoding,
                            bits,
                        ));
                        if let Some(base) = contiguous_base {
                            fixed_sources.push(FixedRowChildSource::Contiguous {
                                data: block.data,
                                base,
                                width: len,
                            });
                        } else {
                            fixed_sources
                                .push(FixedRowChildSource::IndexedRange { block, width: len });
                        }
                    }
                    PreparedAdaptiveChild::NestedAdaptive(nested) => {
                        let (data, encoding) = Self::finalize_adaptive_struct(
                            strategy,
                            &field.children,
                            nested,
                            validity,
                            allow_fixed_range,
                        )?;
                        let PerValueDataBlock::Fixed(block) = data else {
                            unreachable!("promote_fixed guarantees nested struct is fixed");
                        };
                        let bits = block.bits_per_value;
                        field_metadata
                            .push(EncodingUtils::packed_struct_field_fixed(encoding, bits));
                        if bits > 0 {
                            fixed_sources.push(FixedRowChildSource::Contiguous {
                                data: block.data,
                                base: 0,
                                width: (bits / 8) as usize,
                            });
                        }
                    }
                    PreparedAdaptiveChild::Compressed {
                        data: PerValueDataBlock::Fixed(block),
                        encoding,
                    } => {
                        let bits = block.bits_per_value;
                        field_metadata
                            .push(EncodingUtils::packed_struct_field_fixed(encoding, bits));
                        if bits > 0 {
                            fixed_sources.push(FixedRowChildSource::Contiguous {
                                data: block.data,
                                base: 0,
                                width: (bits / 8) as usize,
                            });
                        }
                    }
                    PreparedAdaptiveChild::Compressed {
                        data: PerValueDataBlock::Variable(_),
                        ..
                    } => {
                        unreachable!("promote_fixed excludes variable children");
                    }
                }
            }

            let packed_block = pack_fixed_rows(
                fixed_sources,
                num_values,
                u64::from(prepared.total_fixed_bits),
                validity,
            )?;
            return Ok((
                PerValueDataBlock::Fixed(packed_block),
                EncodingUtils::packed_struct_variable(field_metadata),
            ));
        }

        // Outer row stays variable-width: keep zero-width `Constant` children, but demote any
        // `FixedRangeCandidate` children (both direct and nested) back to the default variable
        // per-value strategy (e.g. FSST).
        let mut field_data = Vec::with_capacity(num_fields);
        let mut field_metadata = Vec::with_capacity(num_fields);

        for (field, child) in fields.iter().zip(prepared.children) {
            match child {
                PreparedAdaptiveChild::Constant(bytes) => {
                    field_metadata.push(EncodingUtils::packed_struct_field_fixed(
                        EncodingUtils::constant(Some(bytes)),
                        0,
                    ));
                    field_data.push(VariablePackedFieldData::ZeroWidth);
                }
                PreparedAdaptiveChild::FixedRangeCandidate { block, .. } => {
                    let child_block = DataBlock::VariableWidth(block);
                    let compressor = strategy.create_per_value(field, &child_block)?;
                    let (compressed, encoding) =
                        compressor.compress_with_validity(child_block, validity)?;
                    if let PerValueDataBlock::Fixed(ref fixed) = compressed {
                        validate_packed_fixed_child(field, fixed.bits_per_value, &encoding)?;
                    }
                    Self::push_variable_outer_child(
                        compressed,
                        encoding,
                        &mut field_metadata,
                        &mut field_data,
                    );
                }
                PreparedAdaptiveChild::NestedAdaptive(nested) => {
                    let (data, encoding) = Self::finalize_adaptive_struct(
                        strategy,
                        &field.children,
                        nested,
                        validity,
                        false,
                    )?;
                    Self::push_variable_outer_child(
                        data,
                        encoding,
                        &mut field_metadata,
                        &mut field_data,
                    );
                }
                PreparedAdaptiveChild::Compressed { data, encoding } => {
                    Self::push_variable_outer_child(
                        data,
                        encoding,
                        &mut field_metadata,
                        &mut field_data,
                    );
                }
            }
        }

        Self::zip_variable_outer_rows(num_values, &field_data, field_metadata)
    }

    fn compress_adaptive(
        &self,
        struct_block: StructDataBlock,
        validity: Option<&BooleanBuffer>,
    ) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let prepared =
            Self::prepare_adaptive_struct(&self.strategy, &self.fields, struct_block, validity)?;
        let allow_fixed_range = prepared.can_promote_fixed;
        Self::finalize_adaptive_struct(
            &self.strategy,
            &self.fields,
            prepared,
            validity,
            allow_fixed_range,
        )
    }

    fn push_variable_outer_child(
        compressed: PerValueDataBlock,
        encoding: CompressiveEncoding,
        field_metadata: &mut Vec<crate::format::metadata::variable_packed_struct::FieldEncoding>,
        field_data: &mut Vec<VariablePackedFieldData>,
    ) {
        match compressed {
            PerValueDataBlock::Fixed(block) => {
                let bits = block.bits_per_value;
                field_metadata.push(EncodingUtils::packed_struct_field_fixed(encoding, bits));
                if bits == 0 {
                    field_data.push(VariablePackedFieldData::ZeroWidth);
                } else {
                    field_data.push(VariablePackedFieldData::Fixed(block));
                }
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

    fn zip_variable_outer_rows(
        num_values: u64,
        field_data: &[VariablePackedFieldData],
        field_metadata: Vec<crate::format::metadata::variable_packed_struct::FieldEncoding>,
    ) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        if num_values == 0 {
            let data_block = VariableWidthBlock {
                data: LanceBuffer::empty(),
                bits_per_offset: 32,
                offsets: LanceBuffer::reinterpret_vec(vec![0_u32]),
                num_values: 0,
                block_info: BlockInfo::new(),
            };
            return Ok((
                PerValueDataBlock::Variable(data_block),
                EncodingUtils::packed_struct_variable(field_metadata),
            ));
        }

        let num_values_usize = usize::try_from(num_values)
            .map_err(|_| Error::invalid_input("Packed struct row count overflow"))?;
        let (prepared_fields, total_bytes) =
            prepare_variable_packed_fields(num_values_usize, field_data)?;

        let (data, bits_per_offset, offsets_buffer) = if total_bytes == 0 {
            (
                LanceBuffer::empty(),
                32,
                LanceBuffer::reinterpret_vec(vec![0_u32; num_values_usize + 1]),
            )
        } else if total_bytes <= u32::MAX as usize {
            let (row_data, row_offsets) =
                zip_prepared_variable_rows::<u32>(num_values_usize, total_bytes, &prepared_fields);
            (
                LanceBuffer::from(row_data),
                32,
                LanceBuffer::reinterpret_vec(row_offsets),
            )
        } else {
            let (row_data, row_offsets) =
                zip_prepared_variable_rows::<u64>(num_values_usize, total_bytes, &prepared_fields);
            (
                LanceBuffer::from(row_data),
                64,
                LanceBuffer::reinterpret_vec(row_offsets),
            )
        };

        let data_block = VariableWidthBlock {
            data,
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

impl PerValueCompressor for PackedStructVariablePerValueEncoder {
    fn needs_row_validity(&self) -> bool {
        self.is_adaptive
    }

    fn compress(&self, data: DataBlock) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        self.compress_with_validity(data, None)
    }

    fn compress_with_validity(
        &self,
        data: DataBlock,
        validity: Option<&BooleanBuffer>,
    ) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let struct_block = check_struct_validity(data, self.fields.len())?;
        let num_values = struct_block.children[0].num_values();
        if let Some(valid) = validity
            && valid.len() as u64 != num_values
        {
            return Err(Error::invalid_input(format!(
                "Packed struct row validity length {} does not match {} values",
                valid.len(),
                num_values
            )));
        }

        if self.is_adaptive && num_values > 0 {
            return self.compress_adaptive(struct_block, validity);
        }

        let mut field_data = Vec::with_capacity(self.fields.len());
        let mut field_metadata = Vec::with_capacity(self.fields.len());

        for (field, child_block) in self.fields.iter().zip(struct_block.children) {
            let compressor = self.strategy.create_per_value(field, &child_block)?;
            let (compressed, encoding) = compressor.compress(child_block)?;
            Self::push_variable_outer_child(
                compressed,
                encoding,
                &mut field_metadata,
                &mut field_data,
            );
        }

        Self::zip_variable_outer_rows(num_values, &field_data, field_metadata)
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
        let compressor = ValueEncoder::default();
        let mut sources = Vec::with_capacity(self.field_len);
        let mut field_bits_per_value = Vec::with_capacity(self.field_len);
        let mut bits_per_row: u64 = 0;

        for child_block in struct_block.children.into_iter() {
            let (compressed, ..) = PerValueCompressor::compress(&compressor, child_block)?;
            match compressed {
                PerValueDataBlock::Fixed(block) => {
                    if !block.bits_per_value.is_multiple_of(8) {
                        return Err(Error::invalid_input(
                            "Packed struct encoding requires byte-aligned fixed-width children",
                        ));
                    }
                    let width = usize::try_from(block.bits_per_value / 8)
                        .map_err(|_| Error::invalid_input("Packed struct row size overflow"))?;
                    bits_per_row = bits_per_row
                        .checked_add(block.bits_per_value)
                        .ok_or_else(|| Error::invalid_input("Packed struct row width overflow"))?;
                    field_bits_per_value.push(block.bits_per_value);
                    if width > 0 {
                        sources.push(FixedRowChildSource::Contiguous {
                            data: block.data,
                            base: 0,
                            width,
                        });
                    }
                }
                _ => {
                    return Err(Error::invalid_input(
                        "Packed struct fixed encoding requires all children to be fixed-width",
                    ));
                }
            }
        }

        let data_block = pack_fixed_rows(sources, num_values, bits_per_row, None)?;

        Ok((
            PerValueDataBlock::Fixed(data_block),
            EncodingUtils::packed_struct(EncodingUtils::flat(bits_per_row), field_bits_per_value),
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

#[inline(always)]
fn copy_fixed_into_vec(dst: &mut Vec<u8>, src: &[u8]) {
    let len = dst.len();
    let width = src.len();
    if width <= dst.capacity() - len {
        // SAFETY: `width <= dst.capacity() - len` and `src` is a separate slice from `dst`.
        unsafe {
            copy_fixed_width(src.as_ptr(), dst.as_mut_ptr().add(len), width);
            dst.set_len(len + width);
        }
    } else {
        dst.extend_from_slice(src);
    }
}

#[inline]
fn extend_variable_bytes(buf: &mut Vec<u8>, src: &[u8], max_cap: usize) {
    if src.is_empty() {
        return;
    }
    let remaining = buf.capacity() - buf.len();
    if src.len() > remaining {
        let needed = buf.len().saturating_add(src.len());
        let grown = buf.capacity().saturating_mul(2).max(needed);
        let target = grown.min(max_cap.max(needed));
        buf.reserve_exact(target - buf.len());
    }
    buf.extend_from_slice(src);
}

enum FieldAccumulator {
    ZeroWidth,
    Fixed {
        bits_per_value: u64,
        bytes_per_value: usize,
        values: Vec<u8>,
    },
    Variable32 {
        data: Vec<u8>,
        offsets: Vec<i32>,
        max_cap: usize,
    },
    Variable64 {
        data: Vec<u8>,
        offsets: Vec<i64>,
        max_cap: usize,
    },
}

impl FieldAccumulator {
    // In full-zip variable packed decoding, rep/def may produce a visible row
    // with an empty payload (e.g. null/invalid item). We still need to append
    // one placeholder per child so child row counts remain aligned.
    #[inline]
    fn append_empty(&mut self) {
        match self {
            Self::ZeroWidth => {}
            Self::Fixed {
                bytes_per_value,
                values,
                ..
            } => {
                values.resize(values.len() + *bytes_per_value, 0);
            }
            Self::Variable32 { offsets, .. } => {
                let last = *offsets.last().unwrap_or(&0);
                offsets.push(last);
            }
            Self::Variable64 { offsets, .. } => {
                let last = *offsets.last().unwrap_or(&0);
                offsets.push(last);
            }
        }
    }
}

impl PackedStructVariablePerValueDecompressor {
    fn decompress_with_offsets<O: OffsetScalar>(
        &self,
        packed_bytes: &[u8],
        row_offsets: &[O],
        num_values: u64,
    ) -> Result<DataBlock> {
        let num_values_usize = usize::try_from(num_values)
            .map_err(|_| Error::invalid_input("Packed struct row count overflows usize"))?;
        let expected_offsets = num_values_usize
            .checked_add(1)
            .ok_or_else(|| Error::invalid_input("Packed struct row offsets length mismatch"))?;

        enum ValidatedFieldLayout {
            ZeroWidth,
            Fixed {
                bits_per_value: u64,
                bytes_per_value: usize,
                alloc_bytes: usize,
            },
            Variable32,
            Variable64,
        }

        // Validate field layouts and fixed-width allocation bounds before scanning rows or
        // allocating output buffers.
        let mut fixed_row_bytes = 0usize;
        let mut var_prefix_bytes = 0usize;
        let mut num_var_fields = 0usize;
        let mut layouts = Vec::with_capacity(self.fields.len());
        for field in &self.fields {
            match &field.kind {
                VariablePackedStructFieldKind::Fixed { bits_per_value, .. } => {
                    if *bits_per_value == 0 {
                        layouts.push(ValidatedFieldLayout::ZeroWidth);
                    } else {
                        if !bits_per_value.is_multiple_of(8) {
                            return Err(Error::invalid_input(
                                "Packed struct fixed child must be byte-aligned",
                            ));
                        }
                        let bytes_per_value =
                            usize::try_from(*bits_per_value / 8).map_err(|_| {
                                Error::invalid_input(
                                    "Packed struct fixed child allocation overflow",
                                )
                            })?;
                        let alloc_bytes = num_values_usize
                            .checked_mul(bytes_per_value)
                            .ok_or_else(|| {
                                Error::invalid_input(
                                    "Packed struct fixed child allocation overflow",
                                )
                            })?;
                        fixed_row_bytes = fixed_row_bytes.saturating_add(bytes_per_value);
                        layouts.push(ValidatedFieldLayout::Fixed {
                            bits_per_value: *bits_per_value,
                            bytes_per_value,
                            alloc_bytes,
                        });
                    }
                }
                VariablePackedStructFieldKind::Variable {
                    bits_per_length, ..
                } => match bits_per_length {
                    32 => {
                        var_prefix_bytes = var_prefix_bytes.saturating_add(4);
                        num_var_fields += 1;
                        layouts.push(ValidatedFieldLayout::Variable32);
                    }
                    64 => {
                        var_prefix_bytes = var_prefix_bytes.saturating_add(8);
                        num_var_fields += 1;
                        layouts.push(ValidatedFieldLayout::Variable64);
                    }
                    _ => {
                        return Err(Error::invalid_input(
                            "Packed struct variable child must use 32 or 64-bit length prefixes",
                        ));
                    }
                },
            }
        }

        // Validate outer row intervals and compute exact aggregate variable payload bytes before
        // allocating per-child buffers.
        let mut total_row_bytes = 0usize;
        let mut non_empty_rows = 0usize;
        for pair in row_offsets[..expected_offsets].windows(2) {
            let row_start = pair[0]
                .into_usize()
                .ok_or_else(|| Error::invalid_input("Packed struct row bounds exceed buffer"))?;
            let row_end = pair[1]
                .into_usize()
                .ok_or_else(|| Error::invalid_input("Packed struct row bounds exceed buffer"))?;
            if row_end > packed_bytes.len() || row_start > row_end {
                return Err(Error::invalid_input(
                    "Packed struct row bounds exceed buffer",
                ));
            }
            if row_start < row_end {
                total_row_bytes = total_row_bytes.saturating_add(row_end - row_start);
                non_empty_rows += 1;
            }
        }

        let min_row_overhead = fixed_row_bytes.saturating_add(var_prefix_bytes);
        let estimated_var_total =
            total_row_bytes.saturating_sub(non_empty_rows.saturating_mul(min_row_overhead));
        let var_initial_cap = if num_var_fields <= 1 {
            estimated_var_total
        } else {
            estimated_var_total.div_ceil(num_var_fields)
        };

        let mut accumulators = Vec::with_capacity(layouts.len());
        for layout in layouts {
            match layout {
                ValidatedFieldLayout::ZeroWidth => {
                    accumulators.push(FieldAccumulator::ZeroWidth);
                }
                ValidatedFieldLayout::Fixed {
                    bits_per_value,
                    bytes_per_value,
                    alloc_bytes,
                } => {
                    accumulators.push(FieldAccumulator::Fixed {
                        bits_per_value,
                        bytes_per_value,
                        values: Vec::with_capacity(alloc_bytes),
                    });
                }
                ValidatedFieldLayout::Variable32 => {
                    let mut offsets = Vec::with_capacity(expected_offsets);
                    offsets.push(0_i32);
                    accumulators.push(FieldAccumulator::Variable32 {
                        data: Vec::with_capacity(var_initial_cap),
                        offsets,
                        max_cap: estimated_var_total,
                    });
                }
                ValidatedFieldLayout::Variable64 => {
                    let mut offsets = Vec::with_capacity(expected_offsets);
                    offsets.push(0_i64);
                    accumulators.push(FieldAccumulator::Variable64 {
                        data: Vec::with_capacity(var_initial_cap),
                        offsets,
                        max_cap: estimated_var_total,
                    });
                }
            }
        }

        for pair in row_offsets[..expected_offsets].windows(2) {
            let row_start = pair[0].into_usize().unwrap_or(usize::MAX);
            let row_end = pair[1].into_usize().unwrap_or(usize::MAX);
            if row_start == row_end {
                for accumulator in &mut accumulators {
                    accumulator.append_empty();
                }
                continue;
            }
            let mut cursor = row_start;
            for accumulator in &mut accumulators {
                match accumulator {
                    FieldAccumulator::ZeroWidth => {}
                    FieldAccumulator::Fixed {
                        bytes_per_value,
                        values,
                        ..
                    } => {
                        let end = cursor.checked_add(*bytes_per_value).ok_or_else(|| {
                            Error::invalid_input("Packed struct fixed child exceeds row bounds")
                        })?;
                        if end > row_end {
                            return Err(Error::invalid_input(
                                "Packed struct fixed child exceeds row bounds",
                            ));
                        }
                        copy_fixed_into_vec(values, &packed_bytes[cursor..end]);
                        cursor = end;
                    }
                    FieldAccumulator::Variable32 {
                        data,
                        offsets,
                        max_cap,
                    } => {
                        let end =
                            cursor
                                .checked_add(std::mem::size_of::<u32>())
                                .ok_or_else(|| {
                                    Error::invalid_input(
                                        "Packed struct variable child length prefix out of bounds",
                                    )
                                })?;
                        if end > row_end {
                            return Err(Error::invalid_input(
                                "Packed struct variable child length prefix out of bounds",
                            ));
                        }
                        let len = u32::from_le_bytes([
                            packed_bytes[cursor],
                            packed_bytes[cursor + 1],
                            packed_bytes[cursor + 2],
                            packed_bytes[cursor + 3],
                        ]) as usize;
                        cursor = end;
                        let value_end = cursor.checked_add(len).ok_or_else(|| {
                            Error::invalid_input("Packed struct variable child exceeds row bounds")
                        })?;
                        if value_end > row_end {
                            return Err(Error::invalid_input(
                                "Packed struct variable child exceeds row bounds",
                            ));
                        }
                        let new_len = data.len().checked_add(len).ok_or_else(|| {
                            Error::not_supported_source(
                                "appending variable-width data would overflow usize".into(),
                            )
                        })?;
                        let new_offset = i32::try_from(new_len).map_err(|_| {
                            Error::not_supported_source(
                                format!(
                                    "appending variable-width data would require {new_len} bytes, \
                                     which exceeds the capacity of 32-bit offsets"
                                )
                                .into(),
                            )
                        })?;
                        extend_variable_bytes(data, &packed_bytes[cursor..value_end], *max_cap);
                        offsets.push(new_offset);
                        cursor = value_end;
                    }
                    FieldAccumulator::Variable64 {
                        data,
                        offsets,
                        max_cap,
                    } => {
                        let end =
                            cursor
                                .checked_add(std::mem::size_of::<u64>())
                                .ok_or_else(|| {
                                    Error::invalid_input(
                                        "Packed struct variable child length prefix out of bounds",
                                    )
                                })?;
                        if end > row_end {
                            return Err(Error::invalid_input(
                                "Packed struct variable child length prefix out of bounds",
                            ));
                        }
                        let len_u64 = u64::from_le_bytes([
                            packed_bytes[cursor],
                            packed_bytes[cursor + 1],
                            packed_bytes[cursor + 2],
                            packed_bytes[cursor + 3],
                            packed_bytes[cursor + 4],
                            packed_bytes[cursor + 5],
                            packed_bytes[cursor + 6],
                            packed_bytes[cursor + 7],
                        ]);
                        let len = usize::try_from(len_u64).map_err(|_| {
                            Error::invalid_input("Packed struct variable child exceeds row bounds")
                        })?;
                        cursor = end;
                        let value_end = cursor.checked_add(len).ok_or_else(|| {
                            Error::invalid_input("Packed struct variable child exceeds row bounds")
                        })?;
                        if value_end > row_end {
                            return Err(Error::invalid_input(
                                "Packed struct variable child exceeds row bounds",
                            ));
                        }
                        let new_len = data.len().checked_add(len).ok_or_else(|| {
                            Error::not_supported_source(
                                "appending variable-width data would overflow usize".into(),
                            )
                        })?;
                        let new_offset = i64::try_from(new_len).map_err(|_| {
                            Error::not_supported_source(
                                format!(
                                    "appending variable-width data would require {new_len} bytes, \
                                     which exceeds the capacity of 64-bit offsets"
                                )
                                .into(),
                            )
                        })?;
                        extend_variable_bytes(data, &packed_bytes[cursor..value_end], *max_cap);
                        offsets.push(new_offset);
                        cursor = value_end;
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
                    FieldAccumulator::Fixed {
                        bits_per_value,
                        values,
                        ..
                    },
                ) => {
                    let block = FixedWidthDataBlock {
                        data: LanceBuffer::from(values),
                        bits_per_value,
                        num_values,
                        block_info: BlockInfo::new(),
                    };
                    children.push(decompressor.decompress(block, num_values)?);
                }
                (
                    VariablePackedStructFieldDecoder {
                        kind:
                            VariablePackedStructFieldKind::Variable {
                                bits_per_length,
                                decompressor,
                            },
                    },
                    FieldAccumulator::Variable32 { data, offsets, .. },
                ) => {
                    debug_assert_eq!(*bits_per_length, 32);
                    let block = VariableWidthBlock {
                        data: LanceBuffer::from(data),
                        bits_per_offset: 32,
                        offsets: LanceBuffer::reinterpret_vec(offsets),
                        num_values,
                        block_info: BlockInfo::new(),
                    };
                    children.push(decompressor.decompress(block)?);
                }
                (
                    VariablePackedStructFieldDecoder {
                        kind:
                            VariablePackedStructFieldKind::Variable {
                                bits_per_length,
                                decompressor,
                            },
                    },
                    FieldAccumulator::Variable64 { data, offsets, .. },
                ) => {
                    debug_assert_eq!(*bits_per_length, 64);
                    let block = VariableWidthBlock {
                        data: LanceBuffer::from(data),
                        bits_per_offset: 64,
                        offsets: LanceBuffer::reinterpret_vec(offsets),
                        num_values,
                        block_info: BlockInfo::new(),
                    };
                    children.push(decompressor.decompress(block)?);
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
}

impl VariablePerValueDecompressor for PackedStructVariablePerValueDecompressor {
    fn decompressed_size(&self, data: &[u8], offsets: &[u8], bits_per_offset: u8) -> Option<u64> {
        fn read_offset(bytes: &[u8]) -> Option<u64> {
            match bytes.len() {
                4 => Some(u32::from_le_bytes(bytes.try_into().ok()?) as u64),
                8 => Some(u64::from_le_bytes(bytes.try_into().ok()?)),
                _ => None,
            }
        }
        let width = match bits_per_offset {
            32 => 4,
            64 => 8,
            _ => return None,
        };
        if offsets.len() < width || !offsets.len().is_multiple_of(width) {
            return None;
        }
        let num_values = (offsets.len() / width - 1) as u64;
        let base = read_offset(&offsets[..width])?;
        let mut bytes = 0_u64;
        for field in &self.fields {
            let child_bytes = match &field.kind {
                VariablePackedStructFieldKind::Fixed {
                    bits_per_value,
                    decompressor,
                } => {
                    if !bits_per_value.is_multiple_of(8) {
                        return None;
                    }
                    decompressor
                        .decoded_size_bound(num_values)?
                        .checked_add(num_values.checked_mul(*bits_per_value / 8)?)?
                }
                VariablePackedStructFieldKind::Variable {
                    bits_per_length, ..
                } => {
                    if !matches!(bits_per_length, 32 | 64) {
                        return None;
                    }
                    // Each variable child builder reserves the full packed input
                    // and owns an offsets buffer, independently of other fields.
                    (data.len() as u64).checked_add(
                        num_values
                            .checked_add(1)?
                            .checked_mul(*bits_per_length / 8)?
                            .checked_mul(2)?,
                    )?
                }
            };
            bytes = bytes.checked_add(child_bytes)?.checked_add(64)?;
        }
        for pair in offsets.windows(width * 2).step_by(width) {
            let start = usize::try_from(read_offset(&pair[..width])?.checked_sub(base)?).ok()?;
            let end = usize::try_from(read_offset(&pair[width..])?.checked_sub(base)?).ok()?;
            let row = data.get(start..end)?;
            let mut cursor = 0_usize;
            for field in &self.fields {
                match &field.kind {
                    VariablePackedStructFieldKind::Fixed { bits_per_value, .. } => {
                        if !row.is_empty() {
                            cursor =
                                cursor.checked_add(usize::try_from(*bits_per_value / 8).ok()?)?;
                            row.get(..cursor)?;
                        }
                    }
                    VariablePackedStructFieldKind::Variable {
                        bits_per_length,
                        decompressor,
                    } => {
                        let child_width = usize::try_from(*bits_per_length / 8).ok()?;
                        let value = if row.is_empty() {
                            &[][..]
                        } else {
                            let prefix_end = cursor.checked_add(child_width)?;
                            let len =
                                usize::try_from(read_offset(row.get(cursor..prefix_end)?)?).ok()?;
                            cursor = prefix_end.checked_add(len)?;
                            row.get(prefix_end..cursor)?
                        };
                        let mut child_offsets = [0_u8; 16];
                        child_offsets[child_width..child_width * 2]
                            .copy_from_slice(&(value.len() as u64).to_le_bytes()[..child_width]);
                        let child = decompressor.decompressed_size(
                            value,
                            &child_offsets[..child_width * 2],
                            *bits_per_length as u8,
                        )?;
                        bytes = bytes.checked_add(child.checked_mul(2)?)?;
                    }
                }
            }
            if cursor != row.len() {
                return None;
            }
        }
        Some(bytes)
    }

    fn decompress(&self, data: VariableWidthBlock) -> Result<DataBlock> {
        let num_values = data.num_values;
        let num_values_usize = usize::try_from(num_values)
            .map_err(|_| Error::invalid_input("Packed struct row count overflows usize"))?;
        let expected_offsets = num_values_usize
            .checked_add(1)
            .ok_or_else(|| Error::invalid_input("Packed struct row offsets length mismatch"))?;

        match data.bits_per_offset {
            32 => {
                let expected_bytes = expected_offsets
                    .checked_mul(std::mem::size_of::<u32>())
                    .ok_or_else(|| {
                        Error::invalid_input("Packed struct row offsets length mismatch")
                    })?;
                if data.offsets.len() != expected_bytes {
                    return Err(Error::invalid_input(
                        "Packed struct row offsets length mismatch",
                    ));
                }
                if num_values == 0 {
                    return Ok(DataBlock::AllNull(AllNullDataBlock { num_values: 0 }));
                }
                let offsets = data.offsets.borrow_to_typed_view::<u32>();
                self.decompress_with_offsets(data.data.as_ref(), offsets.as_ref(), num_values)
            }
            64 => {
                let expected_bytes = expected_offsets
                    .checked_mul(std::mem::size_of::<u64>())
                    .ok_or_else(|| {
                        Error::invalid_input("Packed struct row offsets length mismatch")
                    })?;
                if data.offsets.len() != expected_bytes {
                    return Err(Error::invalid_input(
                        "Packed struct row offsets length mismatch",
                    ));
                }
                if num_values == 0 {
                    return Ok(DataBlock::AllNull(AllNullDataBlock { num_values: 0 }));
                }
                let offsets = data.offsets.borrow_to_typed_view::<u64>();
                self.decompress_with_offsets(data.data.as_ref(), offsets.as_ref(), num_values)
            }
            _ => Err(Error::invalid_input(
                "Packed struct row offsets must be 32 or 64 bits",
            )),
        }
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
    fn decoded_size_bound(&self, num_values: u64) -> Option<u64> {
        self.fields.iter().try_fold(0_u64, |sum, field| {
            sum.checked_add(field.decompressor.decoded_size_bound(num_values)?)
        })
    }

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
                let flat = crate::format::metadata::Flat { bits_per_value };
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
    fn decoded_size_bound(&self, num_values: u64) -> Option<u64> {
        self.decoders.iter().try_fold(0_u64, |sum, field| {
            sum.checked_add(field.decompressor.decoded_size_bound(num_values)?)
        })
    }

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
    use crate::encodings::physical::binary::VariableDecoder;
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

    #[rstest::rstest]
    fn test_plan_decoded_bytes_variable_packed_reservations(
        #[values(32_u64, 64)] width: u64,
        #[values(1_usize, 100, 1024)] rows: usize,
        #[values(0_usize, 7)] value_len: usize,
    ) {
        let decoder =
            PackedStructVariablePerValueDecompressor::new(vec![VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Variable {
                    bits_per_length: width,
                    decompressor: Arc::new(VariableDecoder {}),
                },
            }]);
        let mut data = Vec::new();
        let mut offsets = vec![0_u64];
        for _ in 0..rows {
            data.extend_from_slice(&(value_len as u64).to_le_bytes()[..width as usize / 8]);
            data.extend(std::iter::repeat_n(b'x', value_len));
            offsets.push(data.len() as u64);
        }
        let offsets = LanceBuffer::reinterpret_vec(offsets);
        let bound = decoder.decompressed_size(&data, &offsets, 64).unwrap();
        let decoded = decoder
            .decompress(VariableWidthBlock {
                data: LanceBuffer::from(data.clone()),
                offsets: offsets.clone(),
                bits_per_offset: 64,
                num_values: rows as u64,
                block_info: BlockInfo::new(),
            })
            .unwrap();
        let data_type = DataType::Struct(
            vec![ArrowField::new(
                "value",
                if width == 32 {
                    DataType::Binary
                } else {
                    DataType::LargeBinary
                },
                false,
            )]
            .into(),
        );
        let array = arrow_array::make_array(decoded.into_arrow(data_type, true).unwrap());
        assert!(
            bound >= array.get_buffer_memory_size() as u64,
            "planned {bound}, retained {}",
            array.get_buffer_memory_size()
        );
        assert!(
            decoder
                .decompressed_size(&data[..data.len() - 1], &offsets, 64)
                .is_none()
        );
        assert!(decoder.decompressed_size(&data, &[0; 7], 64).is_none());
        assert!(decoder.decompressed_size(&data, &offsets, 16).is_none());
    }

    #[test]
    fn packed_size_bound_does_not_claim_an_exact_reservation() {
        #[derive(Debug)]
        struct BoundedChild;
        impl FixedPerValueDecompressor for BoundedChild {
            fn bits_per_value(&self) -> u64 {
                8
            }
            fn decoded_size_bound(&self, rows: u64) -> Option<u64> {
                rows.checked_mul(2)
            }
            fn decompress(&self, _: FixedWidthDataBlock, _: u64) -> Result<DataBlock> {
                panic!("size planning must not decode values")
            }
        }
        let decoder = PackedStructVariableFixedPerValueDecompressor::try_new(vec![
            FixedVariablePackedFieldDecoder {
                bits_per_value: 8,
                decompressor: Box::new(BoundedChild),
            },
        ])
        .unwrap();
        assert_eq!(decoder.decoded_size_bound(3), Some(6));
        assert_eq!(decoder.decoded_size_bytes(3), None);
        assert_eq!(decoder.decoded_size_bound(u64::MAX), None);
    }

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

    #[rstest::rstest]
    #[case::plain("none")]
    #[case::fsst("fsst")]
    #[cfg_attr(feature = "lz4", case::lz4("lz4"))]
    #[cfg_attr(feature = "zstd", case::zstd("zstd"))]
    fn variable_packed_struct_round_trip(#[case] codec: &str) -> Result<()> {
        let arrow_fields: Fields = vec![
            ArrowField::new("id", DataType::UInt32, false),
            ArrowField::new("name", DataType::Utf8, true).with_metadata(HashMap::from([(
                crate::constants::COMPRESSION_META_KEY.to_owned(),
                codec.to_owned(),
            )])),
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
        let bound = decompressor
            .decompressed_size(&zipped.data, &zipped.offsets, zipped.bits_per_offset)
            .unwrap();
        let decoded = decompressor.decompress(zipped)?;
        assert!(bound >= decoded.data_size());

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
                &EncodingUtils::flat(32),
            )?,
        );
        let variable_decompressor = Arc::from(
            crate::compression::DecompressionStrategy::create_variable_per_value_decompressor(
                &strategy,
                &EncodingUtils::variable(EncodingUtils::flat(32)),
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
            values: Some(Box::new(EncodingUtils::flat(bits_per_values.iter().sum()))),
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
            ValueDecompressor::from_flat(&crate::format::metadata::Flat { bits_per_value: 32 }),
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
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::flat(64), 64),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(0_u32.to_le_bytes().to_vec().into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::variable(EncodingUtils::range(32, 0, 48)),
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
                EncodingUtils::variable(EncodingUtils::range(64, 0, 4)),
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
                EncodingUtils::variable(EncodingUtils::flat(32)),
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
                    EncodingUtils::range(64, 0, 4)
                ))
                .is_err()
        );
        assert!(
            planar_u32
                .create_fixed_per_value_decompressor(&EncodingUtils::variable(
                    EncodingUtils::range(32, 0, 4)
                ))
                .is_err()
        );

        // Variable(Range) signed i32::MAX overflow rejected BEFORE allocation.
        let var_meta = crate::format::metadata::Variable {
            offsets: Some(Box::new(EncodingUtils::range(32, 0, 16))),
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

    #[rstest::rstest]
    #[case::empty_constant(0, true, true, 0)]
    #[case::range_at_max_64(64, false, true, 64 * 8)]
    #[case::range_over_max_65(65, false, false, 0)]
    #[case::constant_at_max_256(256, true, true, 0)]
    #[case::constant_over_max_257(257, true, false, 0)]
    fn adaptive_writer_length_boundaries(
        #[case] str_len: usize,
        #[case] all_equal: bool,
        #[case] expect_fixed_promoted: bool,
        #[case] expect_bits_per_value: u64,
    ) -> Result<()> {
        use crate::compression::{DecompressionStrategy, PlanarDecompressionStrategy};
        use crate::format::metadata::variable_packed_struct::field_encoding::Layout as PackedFieldLayout;
        use arrow_array::{UInt8Array, make_array};

        let arrow_fields: Fields = vec![
            ArrowField::new("kind", DataType::UInt8, false),
            ArrowField::new("uri", DataType::Utf8, false),
        ]
        .into();
        let struct_field = Field::try_from(&ArrowField::new(
            "s",
            DataType::Struct(arrow_fields.clone()),
            false,
        ))?;

        let values: Vec<String> = (0..4)
            .map(|i| {
                if str_len == 0 {
                    String::new()
                } else if all_equal {
                    "a".repeat(str_len)
                } else {
                    let prefix = "x".repeat(str_len - 1);
                    format!("{prefix}{i}")
                }
            })
            .collect();
        let uri_arr = StringArray::from(values);
        let kind_arr = UInt8Array::from(vec![4_u8; 4]);
        let struct_block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::from_arrays(&[Arc::new(kind_arr) as ArrayRef], 4),
                DataBlock::from_arrays(&[Arc::new(uri_arr.clone()) as ArrayRef], 4),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        });

        let strategy =
            test_compression_strategy(TestEncoding::StructuralSparse, CompressionParams::default());
        let encoder =
            PackedStructVariablePerValueEncoder::new(strategy, struct_field.children.clone())
                .with_adaptive_encoding(true);
        assert!(encoder.needs_row_validity());
        let (compressed, encoding) = encoder.compress(struct_block)?;

        let Some(Compression::VariablePackedStruct(packed_meta)) = encoding.compression.as_ref()
        else {
            panic!("expected VariablePackedStruct metadata");
        };
        assert_eq!(packed_meta.fields.len(), 2);
        assert!(matches!(
            packed_meta.fields[0].layout,
            Some(PackedFieldLayout::BitsPerValue(0))
        ));

        let base = DefaultDecompressionStrategy::default();
        let planar = PlanarDecompressionStrategy::with_field(&base, &struct_field);

        if expect_fixed_promoted {
            let PerValueDataBlock::Fixed(fixed) = compressed else {
                panic!(
                    "expected fixed-width promotion for str_len={str_len} all_equal={all_equal}"
                );
            };
            assert_eq!(fixed.bits_per_value, expect_bits_per_value);
            if expect_bits_per_value == 0 {
                assert!(fixed.data.is_empty());
                assert!(matches!(
                    packed_meta.fields[1]
                        .value
                        .as_ref()
                        .and_then(|v| v.compression.as_ref()),
                    Some(Compression::Constant(_))
                ));
            } else {
                assert!(matches!(
                    packed_meta.fields[1]
                        .value
                        .as_ref()
                        .and_then(|v| v.compression.as_ref()),
                    Some(Compression::Variable(_))
                ));
            }
            let dec = planar.create_fixed_per_value_decompressor(&encoding)?;
            let decoded = dec.decompress(fixed, 4)?;
            let arr = make_array(decoded.into_arrow(DataType::Struct(arrow_fields), true)?);
            let sa = arr.as_any().downcast_ref::<StructArray>().unwrap();
            assert_eq!(
                sa.column(1).as_any().downcast_ref::<StringArray>().unwrap(),
                &uri_arr
            );
        } else {
            let PerValueDataBlock::Variable(var) = compressed else {
                panic!(
                    "expected variable-width fallback for str_len={str_len} all_equal={all_equal}"
                );
            };
            assert!(matches!(
                packed_meta.fields[1].layout,
                Some(PackedFieldLayout::BitsPerLength(32))
            ));
            let dec = planar.create_variable_per_value_decompressor(&encoding)?;
            let decoded = dec.decompress(var)?;
            let arr = make_array(decoded.into_arrow(DataType::Struct(arrow_fields), true)?);
            let sa = arr.as_any().downcast_ref::<StructArray>().unwrap();
            assert_eq!(
                sa.column(1).as_any().downcast_ref::<StringArray>().unwrap(),
                &uri_arr
            );
        }
        Ok(())
    }

    #[test]
    fn adaptive_writer_validity_demotion_and_types() -> Result<()> {
        use crate::compression::{DecompressionStrategy, PlanarDecompressionStrategy};
        use crate::format::metadata::variable_packed_struct::field_encoding::Layout as PackedFieldLayout;
        use arrow_array::{BooleanArray, LargeBinaryArray, UInt8Array, UInt64Array, make_array};

        let strategy =
            test_compression_strategy(TestEncoding::StructuralSparse, CompressionParams::default());
        let base = DefaultDecompressionStrategy::default();

        // 1. All-constant B == 0 across scalar, Boolean, Utf8, LargeUtf8, Binary, LargeBinary
        //    with invalid rows carrying conflicting placeholder values.
        let const_fields: Fields = vec![
            ArrowField::new("kind", DataType::UInt8, false),
            ArrowField::new("flag", DataType::Boolean, false),
            ArrowField::new("uri", DataType::Utf8, false),
            ArrowField::new("large_uri", DataType::LargeUtf8, false),
            ArrowField::new("bin", DataType::Binary, false),
            ArrowField::new("large_bin", DataType::LargeBinary, false),
        ]
        .into();
        let const_field = Field::try_from(&ArrowField::new(
            "c",
            DataType::Struct(const_fields.clone()),
            true,
        ))?;
        let validity = BooleanBuffer::from(vec![true, false, true, false]);
        let const_block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::from_arrays(
                    &[Arc::new(UInt8Array::from(vec![4_u8, 0, 4, 9])) as ArrayRef],
                    4,
                ),
                DataBlock::from_arrays(
                    &[Arc::new(BooleanArray::from(vec![true, false, true, false])) as ArrayRef],
                    4,
                ),
                DataBlock::from_arrays(
                    &[Arc::new(StringArray::from(vec![
                        "pack.blob",
                        "",
                        "pack.blob",
                        "other",
                    ])) as ArrayRef],
                    4,
                ),
                DataBlock::from_arrays(
                    &[Arc::new(LargeStringArray::from(vec!["lg", "x", "lg", ""])) as ArrayRef],
                    4,
                ),
                DataBlock::from_arrays(
                    &[
                        Arc::new(BinaryArray::from(vec![b"ab".as_slice(), b"z", b"ab", b""]))
                            as ArrayRef,
                    ],
                    4,
                ),
                DataBlock::from_arrays(
                    &[Arc::new(LargeBinaryArray::from(vec![
                        b"123".as_slice(),
                        b"",
                        b"123",
                        b"9",
                    ])) as ArrayRef],
                    4,
                ),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        });
        let encoder = PackedStructVariablePerValueEncoder::new(
            strategy.clone(),
            const_field.children.clone(),
        )
        .with_adaptive_encoding(true);
        let (compressed, encoding) =
            encoder.compress_with_validity(const_block, Some(&validity))?;
        let PerValueDataBlock::Fixed(fixed) = compressed else {
            panic!("expected all-constant B == 0 fixed-width promotion");
        };
        assert_eq!(fixed.bits_per_value, 0);
        assert!(fixed.data.is_empty());
        let dec = PlanarDecompressionStrategy::with_field(&base, &const_field)
            .create_fixed_per_value_decompressor(&encoding)?;
        let decoded = dec.decompress(fixed, 4)?;
        let arr = make_array(decoded.into_arrow(DataType::Struct(const_fields), true)?);
        let sa = arr.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(
            sa.column(0)
                .as_any()
                .downcast_ref::<UInt8Array>()
                .unwrap()
                .value(0),
            4
        );
        assert!(
            sa.column(1)
                .as_any()
                .downcast_ref::<BooleanArray>()
                .unwrap()
                .value(2)
        );
        assert_eq!(
            sa.column(2)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            "pack.blob"
        );
        assert_eq!(
            sa.column(3)
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .unwrap()
                .value(2),
            "lg"
        );
        assert_eq!(
            sa.column(4)
                .as_any()
                .downcast_ref::<BinaryArray>()
                .unwrap()
                .value(0),
            b"ab"
        );
        assert_eq!(
            sa.column(5)
                .as_any()
                .downcast_ref::<LargeBinaryArray>()
                .unwrap()
                .value(2),
            b"123"
        );

        // 2. Nullable multi-child FixedRange writes 0x00 bytes in invalid slots (valid UTF-8)
        //    and ignores conflicting lengths/values in invalid slots.
        let nullable_fields: Fields = vec![
            ArrowField::new("kind", DataType::UInt8, false),
            ArrowField::new("size", DataType::UInt64, false),
            ArrowField::new("uri", DataType::Utf8, false),
            ArrowField::new("large_bin", DataType::LargeBinary, false),
        ]
        .into();
        let nullable_field = Field::try_from(&ArrowField::new(
            "n",
            DataType::Struct(nullable_fields.clone()),
            true,
        ))?;
        let nullable_block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::from_arrays(
                    &[Arc::new(UInt8Array::from(vec![4_u8, 0, 4, 0])) as ArrayRef],
                    4,
                ),
                DataBlock::from_arrays(
                    &[Arc::new(UInt64Array::from(vec![10_u64, 0, 20, 0])) as ArrayRef],
                    4,
                ),
                DataBlock::from_arrays(
                    &[
                        Arc::new(StringArray::from(vec!["abcd", "", "wxyz", "different_len"]))
                            as ArrayRef,
                    ],
                    4,
                ),
                DataBlock::from_arrays(
                    &[Arc::new(LargeBinaryArray::from(vec![
                        b"12".as_slice(),
                        b"",
                        b"34",
                        b"5678",
                    ])) as ArrayRef],
                    4,
                ),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        });
        let enc_nullable = PackedStructVariablePerValueEncoder::new(
            strategy.clone(),
            nullable_field.children.clone(),
        )
        .with_adaptive_encoding(true);
        let (compressed, encoding) =
            enc_nullable.compress_with_validity(nullable_block, Some(&validity))?;
        let PerValueDataBlock::Fixed(fixed) = compressed else {
            panic!("expected fixed-width promotion with nullable validity filtering");
        };
        assert_eq!(fixed.bits_per_value, (8 + 4 + 2) * 8);
        let dec = PlanarDecompressionStrategy::with_field(&base, &nullable_field)
            .create_fixed_per_value_decompressor(&encoding)?;
        let decoded = dec.decompress(fixed, 4)?;
        let arr = make_array(decoded.into_arrow(DataType::Struct(nullable_fields), true)?);
        let sa = arr.as_any().downcast_ref::<StructArray>().unwrap();
        let uris = sa.column(2).as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(uris.value(0), "abcd");
        assert_eq!(uris.value(1), "\0\0\0\0");
        assert_eq!(uris.value(2), "wxyz");
        assert_eq!(uris.value(3), "\0\0\0\0");
        let bins = sa
            .column(3)
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .unwrap();
        assert_eq!(bins.value(0), b"12");
        assert_eq!(bins.value(1), b"\0\0");
        assert_eq!(bins.value(2), b"34");
        assert_eq!(bins.value(3), b"\0\0");

        // 3. Mixed struct: one Constant child + one equal-length candidate (L=4) + one variable child.
        //    Outer stays Variable, Constant stays 0-bit, and the L=4 candidate MUST be demoted back
        //    to variable encoding (not Range) because rep_index cannot be eliminated.
        let mixed_fields: Fields = vec![
            ArrowField::new("kind", DataType::UInt8, false),
            ArrowField::new("fixed_len_str", DataType::Utf8, false),
            ArrowField::new("var_str", DataType::Utf8, false),
        ]
        .into();
        let mixed_field = Field::try_from(&ArrowField::new(
            "m",
            DataType::Struct(mixed_fields.clone()),
            false,
        ))?;
        let mixed_block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::from_arrays(
                    &[Arc::new(UInt8Array::from(vec![3_u8, 3, 3])) as ArrayRef],
                    3,
                ),
                DataBlock::from_arrays(
                    &[Arc::new(StringArray::from(vec!["aaaa", "bbbb", "cccc"])) as ArrayRef],
                    3,
                ),
                DataBlock::from_arrays(
                    &[
                        Arc::new(StringArray::from(vec!["short", "much longer uri", "z"]))
                            as ArrayRef,
                    ],
                    3,
                ),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        });
        let enc_mixed = PackedStructVariablePerValueEncoder::new(
            strategy.clone(),
            mixed_field.children.clone(),
        )
        .with_adaptive_encoding(true);
        let (compressed, encoding) = enc_mixed.compress(mixed_block)?;
        let PerValueDataBlock::Variable(var) = compressed else {
            panic!("expected variable-width outer block when a child is variable");
        };
        let Some(Compression::VariablePackedStruct(packed_meta)) = encoding.compression.as_ref()
        else {
            panic!("expected VariablePackedStruct metadata");
        };
        assert!(matches!(
            packed_meta.fields[0].layout,
            Some(PackedFieldLayout::BitsPerValue(0))
        ));
        assert!(matches!(
            packed_meta.fields[1].layout,
            Some(PackedFieldLayout::BitsPerLength(32))
        ));
        assert!(matches!(
            packed_meta.fields[2].layout,
            Some(PackedFieldLayout::BitsPerLength(32))
        ));
        let dec = PlanarDecompressionStrategy::with_field(&base, &mixed_field)
            .create_variable_per_value_decompressor(&encoding)?;
        let decoded = dec.decompress(var)?;
        let arr = make_array(decoded.into_arrow(DataType::Struct(mixed_fields), true)?);
        let sa = arr.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(
            sa.column(0).as_any().downcast_ref::<UInt8Array>().unwrap(),
            &UInt8Array::from(vec![3_u8, 3, 3])
        );
        assert_eq!(
            sa.column(1).as_any().downcast_ref::<StringArray>().unwrap(),
            &StringArray::from(vec!["aaaa", "bbbb", "cccc"])
        );
        assert_eq!(
            sa.column(2).as_any().downcast_ref::<StringArray>().unwrap(),
            &StringArray::from(vec!["short", "much longer uri", "z"])
        );

        // 4. All-invalid validity falls back cleanly without inventing constants;
        //    mismatched validity length returns InvalidInput.
        let all_false = BooleanBuffer::from(vec![false, false, false]);
        let fallback_block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::from_arrays(
                    &[Arc::new(UInt8Array::from(vec![0_u8, 0, 0])) as ArrayRef],
                    3,
                ),
                DataBlock::from_arrays(
                    &[Arc::new(StringArray::from(vec!["", "", ""])) as ArrayRef],
                    3,
                ),
                DataBlock::from_arrays(
                    &[Arc::new(StringArray::from(vec!["", "", ""])) as ArrayRef],
                    3,
                ),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        });
        let (compressed, _) = enc_mixed.compress_with_validity(fallback_block, Some(&all_false))?;
        assert!(matches!(compressed, PerValueDataBlock::Variable(_)));

        let bad_validity = BooleanBuffer::from(vec![true, false]);
        let bad_block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::from_arrays(
                    &[Arc::new(UInt8Array::from(vec![0_u8, 0, 0])) as ArrayRef],
                    3,
                ),
                DataBlock::from_arrays(
                    &[Arc::new(StringArray::from(vec!["a", "b", "c"])) as ArrayRef],
                    3,
                ),
                DataBlock::from_arrays(
                    &[Arc::new(StringArray::from(vec!["a", "b", "c"])) as ArrayRef],
                    3,
                ),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        });
        let err = enc_mixed
            .compress_with_validity(bad_block, Some(&bad_validity))
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("validity length"), "{err}");

        // 5. Reject zero-width Flat(0) child (FixedSizeBinary(0)) instead of emitting an unreadable
        //    page that Step 1's reader rejects.
        let fsb0_fields: Fields = vec![
            ArrowField::new("empty", DataType::FixedSizeBinary(0), false),
            ArrowField::new("uri", DataType::Utf8, false),
        ]
        .into();
        let fsb0_field = Field::try_from(&ArrowField::new(
            "fsb0",
            DataType::Struct(fsb0_fields),
            false,
        ))?;
        let fsb0_block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::empty(),
                    bits_per_value: 0,
                    num_values: 2,
                    block_info: BlockInfo::new(),
                }),
                DataBlock::from_arrays(
                    &[Arc::new(StringArray::from(vec!["same", "same"])) as ArrayRef],
                    2,
                ),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        });
        let enc_fsb0 =
            PackedStructVariablePerValueEncoder::new(strategy.clone(), fsb0_field.children)
                .with_adaptive_encoding(true);
        let err = enc_fsb0.compress(fsb0_block).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("zero-bit child"), "{err}");

        // 6. Nested struct Range demotion: Struct<inner: Struct<uri: 48B distinct>, note: varying>.
        //    Outer remains variable-width, so `inner.uri` must be demoted to variable encoding
        //    (not Range) because outer `rep_index` cannot be eliminated.
        let inner_fields: Fields = vec![ArrowField::new("uri", DataType::Utf8, false)].into();
        let outer_nested_fields: Fields = vec![
            ArrowField::new("inner", DataType::Struct(inner_fields), false),
            ArrowField::new("note", DataType::Utf8, false),
        ]
        .into();
        let outer_nested_field = Field::try_from(&ArrowField::new(
            "outer_nested",
            DataType::Struct(outer_nested_fields.clone()),
            false,
        ))?;
        let uri_vals = vec![
            "_blobs/00000000-0000-0000-0000-000000000001.blob",
            "_blobs/00000000-0000-0000-0000-000000000002.blob",
            "_blobs/00000000-0000-0000-0000-000000000003.blob",
        ];
        let nested_struct_block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::Struct(StructDataBlock {
                    children: vec![DataBlock::from_arrays(
                        &[Arc::new(StringArray::from(uri_vals.clone())) as ArrayRef],
                        3,
                    )],
                    block_info: BlockInfo::new(),
                    validity: None,
                }),
                DataBlock::from_arrays(
                    &[
                        Arc::new(StringArray::from(vec!["a", "much longer note", "zz"]))
                            as ArrayRef,
                    ],
                    3,
                ),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        });
        let enc_nested = PackedStructVariablePerValueEncoder::new(
            strategy.clone(),
            outer_nested_field.children.clone(),
        )
        .with_adaptive_encoding(true);
        let (nested_compressed, nested_encoding) = enc_nested.compress(nested_struct_block)?;
        let PerValueDataBlock::Variable(nested_var) = nested_compressed else {
            panic!("expected variable-width outer block for nested struct with variable sibling");
        };
        let Some(Compression::VariablePackedStruct(outer_meta)) =
            nested_encoding.compression.as_ref()
        else {
            panic!("expected outer VariablePackedStruct");
        };
        assert!(matches!(
            outer_meta.fields[0].layout,
            Some(PackedFieldLayout::BitsPerLength(32))
        ));
        let Some(Compression::VariablePackedStruct(inner_meta)) = outer_meta.fields[0]
            .value
            .as_ref()
            .and_then(|v| v.compression.as_ref())
        else {
            panic!("expected inner VariablePackedStruct");
        };
        assert!(
            matches!(
                inner_meta.fields[0].layout,
                Some(PackedFieldLayout::BitsPerLength(32))
            ),
            "nested Range candidate must be demoted to variable when outer row stays variable"
        );
        let nested_dec = PlanarDecompressionStrategy::with_field(&base, &outer_nested_field)
            .create_variable_per_value_decompressor(&nested_encoding)?;
        let nested_decoded = nested_dec.decompress(nested_var)?;
        let nested_arr =
            make_array(nested_decoded.into_arrow(DataType::Struct(outer_nested_fields), true)?);
        let nested_sa = nested_arr.as_any().downcast_ref::<StructArray>().unwrap();
        let inner_sa = nested_sa
            .column(0)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert_eq!(
            inner_sa
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap(),
            &StringArray::from(uri_vals)
        );

        // 7. Constant 257-byte FixedSizeBinary uses Constant (fixed-width scalars are uncapped),
        //    whereas constant 257-byte Binary exceeds MAX_INLINE_CONSTANT_BYTES (256) and stays variable.
        let wide_fields: Fields = vec![
            ArrowField::new("fixed257", DataType::FixedSizeBinary(257), false),
            ArrowField::new("var257", DataType::Binary, false),
        ]
        .into();
        let wide_field = Field::try_from(&ArrowField::new(
            "wide",
            DataType::Struct(wide_fields.clone()),
            false,
        ))?;
        let payload257 = vec![0x5A_u8; 257];
        let fixed257_arr = arrow_array::FixedSizeBinaryArray::try_from_iter(std::iter::repeat_n(
            payload257.as_slice(),
            3,
        ))?;
        let var257_arr = BinaryArray::from(vec![payload257.as_slice(); 3]);
        let wide_block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::from_arrays(&[Arc::new(fixed257_arr) as ArrayRef], 3),
                DataBlock::from_arrays(&[Arc::new(var257_arr.clone()) as ArrayRef], 3),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        });
        let enc_wide =
            PackedStructVariablePerValueEncoder::new(strategy, wide_field.children.clone())
                .with_adaptive_encoding(true);
        let (wide_compressed, wide_encoding) = enc_wide.compress(wide_block)?;
        let PerValueDataBlock::Variable(wide_var) = wide_compressed else {
            panic!("expected outer Variable because 257-byte Binary exceeds 256-byte cap");
        };
        let Some(Compression::VariablePackedStruct(wide_meta)) = wide_encoding.compression.as_ref()
        else {
            panic!("expected VariablePackedStruct");
        };
        assert!(
            matches!(
                wide_meta.fields[0].layout,
                Some(PackedFieldLayout::BitsPerValue(0))
            ),
            "constant FixedSizeBinary(257) must use Constant"
        );
        assert!(
            matches!(
                wide_meta.fields[1].layout,
                Some(PackedFieldLayout::BitsPerLength(32))
            ),
            "constant 257-byte Binary must exceed MAX_INLINE_CONSTANT_BYTES and stay variable"
        );
        let wide_dec = PlanarDecompressionStrategy::with_field(&base, &wide_field)
            .create_variable_per_value_decompressor(&wide_encoding)?;
        // The bound includes both decoded children and retained builder capacity.
        let planned_bytes = wide_dec
            .decompressed_size(
                wide_var.data.as_ref(),
                wide_var.offsets.as_ref(),
                wide_var.bits_per_offset,
            )
            .expect("packed struct with bound constant child must report decompressed_size");
        // Isolate constant expansion so unrelated builder reservations cannot mask it.
        let constant_dec = PackedStructVariablePerValueDecompressor::new(vec![
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Fixed {
                    bits_per_value: 0,
                    decompressor: Arc::new(
                        crate::encodings::physical::constant::TypedConstantPerValueDecompressor::try_new(
                            Some(&DataType::FixedSizeBinary(257)),
                            LanceBuffer::from(payload257.clone()),
                        )?,
                    ),
                },
            },
        ]);
        let empty_offsets = [0_u32, 0, 0, 0];
        let empty_offsets_bytes: &[u8] = bytemuck::cast_slice(&empty_offsets);
        assert!(
            constant_dec
                .decompressed_size(&[], empty_offsets_bytes, 32)
                .unwrap()
                >= 3 * 257
        );
        // Unbound zero-bit constant child must return None rather than 0.
        let unbound_dec = PackedStructVariablePerValueDecompressor::new(vec![
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Fixed {
                    bits_per_value: 0,
                    decompressor: Arc::new(
                        crate::encodings::physical::constant::TypedConstantPerValueDecompressor::try_new(
                            None,
                            LanceBuffer::from(vec![0xAB; 257]),
                        )?,
                    ),
                },
            },
        ]);
        assert_eq!(
            unbound_dec.decompressed_size(&[], empty_offsets_bytes, 32),
            None
        );
        let wide_decoded = wide_dec.decompress(wide_var)?;
        let wide_arr = make_array(wide_decoded.into_arrow(DataType::Struct(wide_fields), true)?);
        assert!(planned_bytes >= wide_arr.get_buffer_memory_size() as u64);
        let wide_sa = wide_arr.as_any().downcast_ref::<StructArray>().unwrap();
        let decoded_fsb = wide_sa
            .column(0)
            .as_any()
            .downcast_ref::<arrow_array::FixedSizeBinaryArray>()
            .unwrap();
        for row in 0..3 {
            assert_eq!(decoded_fsb.value(row), payload257.as_slice());
        }
        assert_eq!(
            wide_sa
                .column(1)
                .as_any()
                .downcast_ref::<BinaryArray>()
                .unwrap(),
            &var257_arr
        );

        Ok(())
    }

    #[test]
    fn test_packed_struct_miniblock_decompress_range_and_allocates_output() -> Result<()> {
        let num_values = 64u64;
        let col0: Vec<u8> = (0..num_values as u8).map(|i| i.wrapping_mul(3)).collect();
        let col1: Vec<u32> = (0..num_values as u32).map(|i| i * 1000 + 7).collect();
        let col2: Vec<u64> = (0..num_values).map(|i| i * 1_000_000 + 99).collect();

        let mut struct_block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::from(col0.clone()),
                    bits_per_value: 8,
                    num_values,
                    block_info: BlockInfo::default(),
                }),
                DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::reinterpret_vec(col1.clone()),
                    bits_per_value: 32,
                    num_values,
                    block_info: BlockInfo::default(),
                }),
                DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::reinterpret_vec(col2.clone()),
                    bits_per_value: 64,
                    num_values,
                    block_info: BlockInfo::default(),
                }),
            ],
            block_info: BlockInfo::default(),
            validity: None,
        });
        if let DataBlock::Struct(ref mut sb) = struct_block {
            for child in &mut sb.children {
                child.compute_stat();
            }
        }
        struct_block.compute_stat();
        let encoder = PackedStructFixedWidthMiniBlockEncoder::default();
        let (compressed, encoding) = encoder.compress(
            MiniBlockCompressionContext::new(0, true, true),
            struct_block,
        )?;
        let Compression::PackedStruct(packed_meta) = encoding.compression.unwrap() else {
            panic!("expected PackedStruct encoding");
        };
        let decompressor = PackedStructFixedWidthMiniBlockDecompressor::new(&packed_meta);
        assert!(decompressor.allocates_output());

        let chunk = &compressed.chunks[0];
        let chunk_values = chunk.num_values(0, compressed.num_values);
        assert_eq!(chunk_values, num_values);
        let chunk_buf = compressed.data[0].slice_with_length(0, chunk.buffer_sizes[0] as usize);
        let input_start = chunk_buf.as_ptr() as usize;
        let input_end = input_start + chunk_buf.len();

        let ranges = [
            0..0,
            13..13,
            num_values..num_values,
            0..1,
            27..28,
            (num_values - 1)..num_values,
            5..21,
            0..num_values,
        ];
        for r in ranges {
            let decoded =
                decompressor.decompress_range(vec![chunk_buf.clone()], num_values, r.clone())?;
            let DataBlock::Struct(sb) = decoded else {
                panic!("expected StructDataBlock");
            };
            assert_eq!(sb.children.len(), 3);
            let s = r.start as usize;
            let e = r.end as usize;

            let expected_slices: [&[u8]; 3] = [
                &col0[s..e],
                bytemuck::cast_slice(&col1[s..e]),
                bytemuck::cast_slice(&col2[s..e]),
            ];
            let expected_bits = [8u64, 32, 64];
            for (idx, child) in sb.children.into_iter().enumerate() {
                let DataBlock::FixedWidth(fw) = child else {
                    panic!("expected FixedWidth child");
                };
                assert_eq!(fw.bits_per_value, expected_bits[idx]);
                assert_eq!(fw.num_values, r.end - r.start);
                assert_eq!(fw.data.as_ref(), expected_slices[idx]);
                let arrow_buf = fw.data.into_buffer();
                assert_eq!(arrow_buf.capacity(), arrow_buf.len());
                if !arrow_buf.is_empty() {
                    let ptr = arrow_buf.as_ptr() as usize;
                    assert!(ptr < input_start || ptr >= input_end);
                }
            }
        }

        for bad in [
            num_values..(num_values + 1),
            std::ops::Range { start: 10, end: 4 },
            0..(num_values + 1),
        ] {
            let err = decompressor
                .decompress_range(vec![chunk_buf.clone()], num_values, bad)
                .unwrap_err();
            assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        }

        Ok(())
    }

    #[test]
    fn test_pack_fixed_rows_contiguous_parity() {
        let reference = |slices: &[(&[u8], usize)], n: usize, row_bytes: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * row_bytes);
            for row in 0..n {
                for &(data, width) in slices {
                    out.extend_from_slice(&data[row * width..(row + 1) * width]);
                }
            }
            out
        };

        let layouts: &[&[usize]] = &[
            &[8, 8],
            &[16, 8],
            &[16, 32],
            &[4, 4, 8, 8],
            &[4, 8, 16, 4, 8, 8],
            &[4, 4, 4, 4, 4, 4, 4, 4],
            &[1, 2, 3, 5, 7],
            &[0, 8, 4],
        ];

        for widths in layouts {
            let row_bytes: usize = widths.iter().sum();
            let total_bits = (row_bytes * 8) as u64;
            for &n in &[0_usize, 1, 7, 13, 64] {
                let mut sources = Vec::with_capacity(widths.len());
                let mut owned = Vec::with_capacity(widths.len());
                let mut bases = Vec::with_capacity(widths.len());
                for (i, &w) in widths.iter().enumerate() {
                    let base = if n > 0 && w > 0 { i % 3 + 1 } else { 0 };
                    let tail = if n > 0 && w > 0 { 2 } else { 0 };
                    let raw: Vec<u8> = (0..(base + n * w + tail))
                        .map(|j| ((j.wrapping_mul(37) + i * 19 + 5) & 0xff) as u8)
                        .collect();
                    sources.push(FixedRowChildSource::Contiguous {
                        data: LanceBuffer::from(raw.clone()),
                        base,
                        width: w,
                    });
                    bases.push(base);
                    owned.push(raw);
                }

                let expected_slices: Vec<(&[u8], usize)> = owned
                    .iter()
                    .zip(bases.iter())
                    .zip(widths.iter())
                    .map(|((buf, &base), &w)| (&buf[base..base + n * w], w))
                    .collect();
                let expected = reference(&expected_slices, n, row_bytes);

                let packed = pack_fixed_rows(sources, n as u64, total_bits, None).unwrap();
                assert_eq!(packed.num_values, n as u64);
                assert_eq!(packed.bits_per_value, total_bits);
                assert_eq!(
                    packed.data.as_ref(),
                    expected.as_slice(),
                    "parity mismatch for widths={widths:?} n={n}"
                );
            }
        }
    }

    #[test]
    fn test_pack_fixed_rows_width_mismatch_rejected() {
        let sources = vec![
            FixedRowChildSource::Contiguous {
                data: LanceBuffer::from(vec![1_u8; 8]),
                base: 0,
                width: 4,
            },
            FixedRowChildSource::Contiguous {
                data: LanceBuffer::from(vec![2_u8; 8]),
                base: 0,
                width: 4,
            },
        ];
        // Declared row width is 12 bytes (96 bits), but child widths sum to 8 bytes.
        let err = pack_fixed_rows(sources, 2, 96, None).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }

    fn make_unaligned_lance_buffer(bytes: &[u8]) -> LanceBuffer {
        let mut padded = Vec::with_capacity(bytes.len() + 1);
        padded.push(0xAA);
        padded.extend_from_slice(bytes);
        let sliced = LanceBuffer::from(padded).slice_with_length(1, bytes.len());
        assert_ne!(sliced.as_ptr() as usize % 4, 0);
        sliced
    }

    #[rstest::rstest]
    #[case::empty(0)]
    #[case::single_row(1)]
    #[case::odd_small(17)]
    #[case::multi_page(513)]
    fn variable_packed_struct_zip_and_decompress_match_reference_oracle(
        #[case] num_rows: usize,
    ) -> Result<()> {
        let u8_vals: Vec<u8> = (0..num_rows).map(|i| (i * 7 + 3) as u8).collect();
        let i32_vals: Vec<i32> = (0..num_rows).map(|i| (i as i32) * 101 - 50).collect();
        let i64_vals: Vec<i64> = (0..num_rows).map(|i| (i as i64) * 1_000_003 - 99).collect();
        let fsb16_raw: Vec<u8> = (0..num_rows * 16)
            .map(|i| ((i * 29 + 11) & 0xff) as u8)
            .collect();

        let utf8_vals: Vec<String> = (0..num_rows)
            .map(|i| match i % 4 {
                0 => String::new(),
                1 => format!("row-{i}"),
                2 => format!("café-日本語-{i}"),
                _ => "x".repeat((i % 37) + 1),
            })
            .collect();
        // Skewed second variable child so one variable buffer grows past equal-share capacity.
        let bin_vals: Vec<Vec<u8>> = (0..num_rows)
            .map(|i| vec![(i & 0xff) as u8; (i % 13) * 16 + 32])
            .collect();
        let large_utf8_vals: Vec<String> = (0..num_rows)
            .map(|i| {
                if i % 5 == 0 {
                    String::new()
                } else {
                    format!("large-payload-{i:04}")
                }
            })
            .collect();

        let mut utf8_bytes = Vec::new();
        let mut utf8_offsets = vec![0_u32];
        for s in &utf8_vals {
            utf8_bytes.extend_from_slice(s.as_bytes());
            utf8_offsets.push(utf8_bytes.len() as u32);
        }

        let mut bin_bytes = Vec::new();
        let mut bin_offsets = vec![0_u32];
        for b in &bin_vals {
            bin_bytes.extend_from_slice(b);
            bin_offsets.push(bin_bytes.len() as u32);
        }

        let mut large_bytes = Vec::new();
        let mut large_offsets = vec![0_u64];
        for s in &large_utf8_vals {
            large_bytes.extend_from_slice(s.as_bytes());
            large_offsets.push(large_bytes.len() as u64);
        }

        // Independent reference encoding for byte-exact oracle comparison.
        let mut oracle_row_data = Vec::new();
        let mut oracle_row_offsets = vec![0_u32];
        for row in 0..num_rows {
            oracle_row_data.push(u8_vals[row]);
            oracle_row_data.extend_from_slice(&i32_vals[row].to_le_bytes());
            oracle_row_data.extend_from_slice(&i64_vals[row].to_le_bytes());
            oracle_row_data.extend_from_slice(&fsb16_raw[row * 16..(row + 1) * 16]);
            let s = utf8_vals[row].as_bytes();
            oracle_row_data.extend_from_slice(&(s.len() as u32).to_le_bytes());
            oracle_row_data.extend_from_slice(s);
            let b = &bin_vals[row];
            oracle_row_data.extend_from_slice(&(b.len() as u32).to_le_bytes());
            oracle_row_data.extend_from_slice(b);
            let ls = large_utf8_vals[row].as_bytes();
            oracle_row_data.extend_from_slice(&(ls.len() as u64).to_le_bytes());
            oracle_row_data.extend_from_slice(ls);
            oracle_row_offsets.push(oracle_row_data.len() as u32);
        }

        let u8_block = FixedWidthDataBlock {
            data: LanceBuffer::from(u8_vals.clone()),
            bits_per_value: 8,
            num_values: num_rows as u64,
            block_info: BlockInfo::new(),
        };
        let i32_block = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(i32_vals.clone()),
            bits_per_value: 32,
            num_values: num_rows as u64,
            block_info: BlockInfo::new(),
        };
        let i64_block = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(i64_vals.clone()),
            bits_per_value: 64,
            num_values: num_rows as u64,
            block_info: BlockInfo::new(),
        };
        let fsb16_block = FixedWidthDataBlock {
            data: LanceBuffer::from(fsb16_raw.clone()),
            bits_per_value: 128,
            num_values: num_rows as u64,
            block_info: BlockInfo::new(),
        };
        let utf8_block = VariableWidthBlock {
            data: LanceBuffer::from(utf8_bytes.clone()),
            bits_per_offset: 32,
            offsets: LanceBuffer::reinterpret_vec(utf8_offsets.clone()),
            num_values: num_rows as u64,
            block_info: BlockInfo::new(),
        };
        let bin_block = VariableWidthBlock {
            data: LanceBuffer::from(bin_bytes.clone()),
            bits_per_offset: 32,
            offsets: LanceBuffer::reinterpret_vec(bin_offsets.clone()),
            num_values: num_rows as u64,
            block_info: BlockInfo::new(),
        };
        let large_block = VariableWidthBlock {
            data: LanceBuffer::from(large_bytes.clone()),
            bits_per_offset: 64,
            offsets: LanceBuffer::reinterpret_vec(large_offsets.clone()),
            num_values: num_rows as u64,
            block_info: BlockInfo::new(),
        };

        let field_data = vec![
            VariablePackedFieldData::ZeroWidth,
            VariablePackedFieldData::Fixed(u8_block),
            VariablePackedFieldData::Fixed(i32_block),
            VariablePackedFieldData::Fixed(i64_block),
            VariablePackedFieldData::Fixed(fsb16_block),
            VariablePackedFieldData::Variable {
                block: utf8_block,
                bits_per_length: 32,
            },
            VariablePackedFieldData::Variable {
                block: bin_block,
                bits_per_length: 32,
            },
            VariablePackedFieldData::Variable {
                block: large_block,
                bits_per_length: 64,
            },
        ];
        let field_metadata = vec![
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(vec![9_u8].into())),
                0,
            ),
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::flat(8), 8),
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::flat(32), 32),
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::flat(64), 64),
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::flat(128), 128),
            EncodingUtils::packed_struct_field_variable(
                EncodingUtils::variable(EncodingUtils::flat(32)),
                32,
            ),
            EncodingUtils::packed_struct_field_variable(
                EncodingUtils::variable(EncodingUtils::flat(32)),
                32,
            ),
            EncodingUtils::packed_struct_field_variable(
                EncodingUtils::variable(EncodingUtils::flat(64)),
                64,
            ),
        ];

        let (compressed, _) = PackedStructVariablePerValueEncoder::zip_variable_outer_rows(
            num_rows as u64,
            &field_data,
            field_metadata,
        )?;
        let PerValueDataBlock::Variable(zipped) = compressed else {
            panic!("expected variable packed output");
        };

        assert_eq!(zipped.num_values, num_rows as u64);
        assert_eq!(zipped.bits_per_offset, 32);
        assert_eq!(zipped.data.as_ref(), oracle_row_data.as_slice());
        assert_eq!(
            zipped.offsets.borrow_to_typed_slice::<u32>().as_ref(),
            oracle_row_offsets.as_slice()
        );

        let decompressor = PackedStructVariablePerValueDecompressor::new(vec![
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Fixed {
                    bits_per_value: 0,
                    decompressor: Arc::new(
                        crate::encodings::physical::constant::TypedConstantPerValueDecompressor::try_new(
                            Some(&DataType::UInt8),
                            LanceBuffer::from(vec![9_u8]),
                        )?,
                    ),
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Fixed {
                    bits_per_value: 8,
                    decompressor: Arc::new(ValueDecompressor::from_flat(
                        &crate::format::metadata::Flat { bits_per_value: 8 },
                    )),
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Fixed {
                    bits_per_value: 32,
                    decompressor: Arc::new(ValueDecompressor::from_flat(
                        &crate::format::metadata::Flat { bits_per_value: 32 },
                    )),
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Fixed {
                    bits_per_value: 64,
                    decompressor: Arc::new(ValueDecompressor::from_flat(
                        &crate::format::metadata::Flat { bits_per_value: 64 },
                    )),
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Fixed {
                    bits_per_value: 128,
                    decompressor: Arc::new(ValueDecompressor::from_flat(
                        &crate::format::metadata::Flat {
                            bits_per_value: 128,
                        },
                    )),
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Variable {
                    bits_per_length: 32,
                    decompressor: Arc::new(VariableDecoder {}),
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Variable {
                    bits_per_length: 32,
                    decompressor: Arc::new(VariableDecoder {}),
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Variable {
                    bits_per_length: 64,
                    decompressor: Arc::new(VariableDecoder {}),
                },
            },
        ]);

        let bound = decompressor
            .decompressed_size(
                zipped.data.as_ref(),
                zipped.offsets.as_ref(),
                zipped.bits_per_offset,
            )
            .expect("decompressed_size should succeed");
        let decoded = decompressor.decompress(zipped)?;

        if num_rows == 0 {
            assert!(matches!(
                decoded,
                DataBlock::AllNull(AllNullDataBlock { num_values: 0 })
            ));
            return Ok(());
        }

        let DataBlock::Struct(decoded_struct) = decoded else {
            panic!("expected struct datablock");
        };
        assert_eq!(decoded_struct.children.len(), 8);
        assert!(bound >= decoded_struct.data_size());

        let c0 = decoded_struct.children[0].as_fixed_width_ref().unwrap();
        assert_eq!(c0.data.as_ref(), vec![9_u8; num_rows].as_slice());

        let c1 = decoded_struct.children[1].as_fixed_width_ref().unwrap();
        assert_eq!(c1.data.as_ref(), u8_vals.as_slice());

        let c2 = decoded_struct.children[2].as_fixed_width_ref().unwrap();
        assert_eq!(
            c2.data.borrow_to_typed_slice::<i32>().as_ref(),
            i32_vals.as_slice()
        );

        let c3 = decoded_struct.children[3].as_fixed_width_ref().unwrap();
        assert_eq!(
            c3.data.borrow_to_typed_slice::<i64>().as_ref(),
            i64_vals.as_slice()
        );

        let c4 = decoded_struct.children[4].as_fixed_width_ref().unwrap();
        assert_eq!(c4.data.as_ref(), fsb16_raw.as_slice());

        let c5 = decoded_struct.children[5].as_variable_width_ref().unwrap();
        assert_eq!(c5.bits_per_offset, 32);
        assert_eq!(c5.data.as_ref(), utf8_bytes.as_slice());
        assert_eq!(
            c5.offsets.borrow_to_typed_slice::<u32>().as_ref(),
            utf8_offsets.as_slice()
        );

        let c6 = decoded_struct.children[6].as_variable_width_ref().unwrap();
        assert_eq!(c6.bits_per_offset, 32);
        assert_eq!(c6.data.as_ref(), bin_bytes.as_slice());
        assert_eq!(
            c6.offsets.borrow_to_typed_slice::<u32>().as_ref(),
            bin_offsets.as_slice()
        );

        let c7 = decoded_struct.children[7].as_variable_width_ref().unwrap();
        assert_eq!(c7.bits_per_offset, 64);
        assert_eq!(c7.data.as_ref(), large_bytes.as_slice());
        assert_eq!(
            c7.offsets.borrow_to_typed_slice::<u64>().as_ref(),
            large_offsets.as_slice()
        );

        Ok(())
    }

    #[rstest::rstest]
    #[case::u32_offsets(32)]
    #[case::u64_offsets(64)]
    fn variable_packed_struct_handles_unaligned_offsets_and_empty_rows(
        #[case] outer_bits: u8,
    ) -> Result<()> {
        // Encode with unaligned 32-bit and 64-bit child offsets buffers.
        let id_block = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(vec![10_u32, 20, 30]),
            bits_per_value: 32,
            num_values: 3,
            block_info: BlockInfo::new(),
        };
        let u32_offs_raw: Vec<u8> = [0_u32, 2, 2, 5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u64_offs_raw: Vec<u8> = [0_u64, 1, 4, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let field_data = vec![
            VariablePackedFieldData::Fixed(id_block),
            VariablePackedFieldData::Variable {
                block: VariableWidthBlock {
                    data: LanceBuffer::from(b"hiabc".to_vec()),
                    bits_per_offset: 32,
                    offsets: make_unaligned_lance_buffer(&u32_offs_raw),
                    num_values: 3,
                    block_info: BlockInfo::new(),
                },
                bits_per_length: 32,
            },
            VariablePackedFieldData::Variable {
                block: VariableWidthBlock {
                    data: LanceBuffer::from(b"z123".to_vec()),
                    bits_per_offset: 64,
                    offsets: make_unaligned_lance_buffer(&u64_offs_raw),
                    num_values: 3,
                    block_info: BlockInfo::new(),
                },
                bits_per_length: 64,
            },
        ];
        let meta = vec![
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::flat(32), 32),
            EncodingUtils::packed_struct_field_variable(
                EncodingUtils::variable(EncodingUtils::flat(32)),
                32,
            ),
            EncodingUtils::packed_struct_field_variable(
                EncodingUtils::variable(EncodingUtils::flat(64)),
                64,
            ),
        ];

        let (compressed, _) =
            PackedStructVariablePerValueEncoder::zip_variable_outer_rows(3, &field_data, meta)?;
        let PerValueDataBlock::Variable(zipped) = compressed else {
            panic!("expected variable output");
        };

        // Insert a leading prefix, an empty visible row between row 0 and row 1, and a trailing empty row,
        // backed by an unaligned outer offsets buffer.
        let zipped_offs = zipped.offsets.borrow_to_typed_slice::<u32>();
        let r0 = &zipped.data[zipped_offs[0] as usize..zipped_offs[1] as usize];
        let r1 = &zipped.data[zipped_offs[1] as usize..zipped_offs[2] as usize];
        let r2 = &zipped.data[zipped_offs[2] as usize..zipped_offs[3] as usize];

        let mut packed = vec![0xFF_u8; 3]; // leading unused bytes
        let o0 = packed.len();
        packed.extend_from_slice(r0);
        let o1 = packed.len();
        // empty row between r0 and r1
        let o2 = o1;
        packed.extend_from_slice(r1);
        let o3 = packed.len();
        packed.extend_from_slice(r2);
        let o4 = packed.len();
        // trailing empty row
        let o5 = o4;

        let raw_outer_offsets: Vec<u8> = if outer_bits == 32 {
            [o0, o1, o2, o3, o4, o5]
                .iter()
                .flat_map(|&v| (v as u32).to_le_bytes())
                .collect()
        } else {
            [o0, o1, o2, o3, o4, o5]
                .iter()
                .flat_map(|&v| (v as u64).to_le_bytes())
                .collect()
        };

        let decompressor = PackedStructVariablePerValueDecompressor::new(vec![
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Fixed {
                    bits_per_value: 32,
                    decompressor: Arc::new(ValueDecompressor::from_flat(
                        &crate::format::metadata::Flat { bits_per_value: 32 },
                    )),
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Variable {
                    bits_per_length: 32,
                    decompressor: Arc::new(VariableDecoder {}),
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Variable {
                    bits_per_length: 64,
                    decompressor: Arc::new(VariableDecoder {}),
                },
            },
        ]);

        let decoded = decompressor.decompress(VariableWidthBlock {
            data: LanceBuffer::from(packed),
            bits_per_offset: outer_bits,
            offsets: make_unaligned_lance_buffer(&raw_outer_offsets),
            num_values: 5,
            block_info: BlockInfo::new(),
        })?;
        let DataBlock::Struct(decoded_struct) = decoded else {
            panic!("expected struct");
        };

        assert_eq!(
            decoded_struct.children[0]
                .as_fixed_width_ref()
                .unwrap()
                .data
                .borrow_to_typed_slice::<u32>()
                .as_ref(),
            &[10_u32, 0, 20, 30, 0]
        );
        let c1 = decoded_struct.children[1].as_variable_width_ref().unwrap();
        assert_eq!(c1.data.as_ref(), b"hiabc");
        assert_eq!(
            c1.offsets.borrow_to_typed_slice::<i32>().as_ref(),
            &[0_i32, 2, 2, 2, 5, 5]
        );
        let c2 = decoded_struct.children[2].as_variable_width_ref().unwrap();
        assert_eq!(c2.data.as_ref(), b"z123");
        assert_eq!(
            c2.offsets.borrow_to_typed_slice::<i64>().as_ref(),
            &[0_i64, 1, 1, 4, 4, 4]
        );

        // All-ZeroWidth encode produces empty data buffer and all-zero offsets.
        let (zero_compressed, _) = PackedStructVariablePerValueEncoder::zip_variable_outer_rows(
            3,
            &[VariablePackedFieldData::ZeroWidth],
            vec![EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::constant(Some(vec![1_u8].into())),
                0,
            )],
        )?;
        let PerValueDataBlock::Variable(zero_zipped) = zero_compressed else {
            panic!("expected variable output");
        };
        assert!(zero_zipped.data.is_empty());
        assert_eq!(
            zero_zipped.offsets.borrow_to_typed_slice::<u32>().as_ref(),
            &[0_u32, 0, 0, 0]
        );

        Ok(())
    }

    #[test]
    fn variable_packed_struct_rejects_malformed_inputs_without_panicking() {
        let var32_meta = vec![EncodingUtils::packed_struct_field_variable(
            EncodingUtils::variable(EncodingUtils::flat(32)),
            32,
        )];

        // 1. Encode rejects child offsets buffer whose byte length is not divisible by offset width
        //    (previously panicked inside borrow_to_typed_slice).
        let err = PackedStructVariablePerValueEncoder::zip_variable_outer_rows(
            1,
            &[VariablePackedFieldData::Variable {
                block: VariableWidthBlock {
                    data: LanceBuffer::from(b"abc".to_vec()),
                    bits_per_offset: 32,
                    offsets: LanceBuffer::from(vec![0_u8; 5]),
                    num_values: 1,
                    block_info: BlockInfo::new(),
                },
                bits_per_length: 32,
            }],
            var32_meta.clone(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");

        // 2. Encode rejects decreasing variable child offsets without subtraction underflow panic.
        let err = PackedStructVariablePerValueEncoder::zip_variable_outer_rows(
            2,
            &[VariablePackedFieldData::Variable {
                block: VariableWidthBlock {
                    data: LanceBuffer::from(b"hello".to_vec()),
                    bits_per_offset: 32,
                    offsets: LanceBuffer::reinterpret_vec(vec![0_u32, 5, 2]),
                    num_values: 2,
                    block_info: BlockInfo::new(),
                },
                bits_per_length: 32,
            }],
            var32_meta.clone(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");

        // 3. Encode rejects length prefix width mismatch.
        let err = PackedStructVariablePerValueEncoder::zip_variable_outer_rows(
            1,
            &[VariablePackedFieldData::Variable {
                block: VariableWidthBlock {
                    data: LanceBuffer::from(b"ab".to_vec()),
                    bits_per_offset: 32,
                    offsets: LanceBuffer::reinterpret_vec(vec![0_u32, 2]),
                    num_values: 1,
                    block_info: BlockInfo::new(),
                },
                bits_per_length: 64,
            }],
            var32_meta,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");

        let dec64 =
            PackedStructVariablePerValueDecompressor::new(vec![VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Variable {
                    bits_per_length: 64,
                    decompressor: Arc::new(VariableDecoder {}),
                },
            }]);

        // 4. Decode rejects outer offsets buffer whose byte length is not divisible by 4/8
        //    (previously panicked inside borrow_to_typed_slice).
        let err = dec64
            .decompress(VariableWidthBlock {
                data: LanceBuffer::empty(),
                bits_per_offset: 32,
                offsets: LanceBuffer::from(vec![0_u8; 5]),
                num_values: 1,
                block_info: BlockInfo::new(),
            })
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");

        // 5. Decode rejects corrupt u64::MAX variable length prefix without cursor addition overflow.
        let mut corrupt_row = vec![0_u8; 1]; // non-zero starting offset so cursor > 0
        corrupt_row.extend_from_slice(&u64::MAX.to_le_bytes());
        let err = dec64
            .decompress(VariableWidthBlock {
                data: LanceBuffer::from(corrupt_row),
                bits_per_offset: 32,
                offsets: LanceBuffer::reinterpret_vec(vec![1_u32, 9_u32]),
                num_values: 1,
                block_info: BlockInfo::new(),
            })
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("exceeds row bounds"), "{err}");

        // 6. Decode rejects trailing unconsumed bytes in a row.
        let mut trailing_row = Vec::new();
        trailing_row.extend_from_slice(&2_u64.to_le_bytes());
        trailing_row.extend_from_slice(b"ok!");
        let err = dec64
            .decompress(VariableWidthBlock {
                data: LanceBuffer::from(trailing_row),
                bits_per_offset: 32,
                offsets: LanceBuffer::reinterpret_vec(vec![0_u32, 11_u32]),
                num_values: 1,
                block_info: BlockInfo::new(),
            })
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(
            err.to_string().contains("did not consume full row"),
            "{err}"
        );
    }

    #[test]
    fn variable_packed_struct_decompress_avoids_over_allocating_variable_child_buffers()
    -> Result<()> {
        let num_rows = 256usize;
        let payload = vec![b'a'; 32];

        // 1. Single variable child with two 8-byte fixed siblings: variable child buffer capacity
        //    must match exact payload bytes (excluding fixed fields and length prefixes).
        let mut single_var_data = Vec::new();
        let mut single_var_offsets = vec![0_u32];
        for row in 0..num_rows {
            single_var_data.extend_from_slice(&(row as u64).to_le_bytes());
            single_var_data.extend_from_slice(&((row * 2) as u64).to_le_bytes());
            single_var_data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            single_var_data.extend_from_slice(&payload);
            single_var_offsets.push(single_var_data.len() as u32);
        }
        let packed_len_single = single_var_data.len();
        let single_dec = PackedStructVariablePerValueDecompressor::new(vec![
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Fixed {
                    bits_per_value: 64,
                    decompressor: Arc::new(ValueDecompressor::from_flat(
                        &crate::format::metadata::Flat { bits_per_value: 64 },
                    )),
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Fixed {
                    bits_per_value: 64,
                    decompressor: Arc::new(ValueDecompressor::from_flat(
                        &crate::format::metadata::Flat { bits_per_value: 64 },
                    )),
                },
            },
            VariablePackedStructFieldDecoder {
                kind: VariablePackedStructFieldKind::Variable {
                    bits_per_length: 32,
                    decompressor: Arc::new(VariableDecoder {}),
                },
            },
        ]);
        let decoded = single_dec.decompress(VariableWidthBlock {
            data: LanceBuffer::from(single_var_data),
            bits_per_offset: 32,
            offsets: LanceBuffer::reinterpret_vec(single_var_offsets),
            num_values: num_rows as u64,
            block_info: BlockInfo::new(),
        })?;
        let DataBlock::Struct(decoded_struct) = decoded else {
            panic!("expected struct");
        };
        let var_child = decoded_struct.children[2].as_variable_width_ref().unwrap();
        let expected_payload_len = num_rows * payload.len();
        let retained_cap = var_child.data.clone().into_buffer().capacity();
        assert_eq!(var_child.data.len(), expected_payload_len);
        assert!(
            retained_cap < packed_len_single,
            "single variable child retained {retained_cap} bytes (packed input was {packed_len_single}, exact payload {expected_payload_len})"
        );
        assert_eq!(retained_cap, expected_payload_len);

        // 2. Four equal-sized variable children: total retained child data capacity must stay near
        //    1x total payload rather than 4x packed input size.
        let mut multi_var_data = Vec::new();
        let mut multi_var_offsets = vec![0_u32];
        for _ in 0..num_rows {
            for _ in 0..4 {
                multi_var_data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                multi_var_data.extend_from_slice(&payload);
            }
            multi_var_offsets.push(multi_var_data.len() as u32);
        }
        let packed_len_multi = multi_var_data.len();
        let multi_dec = PackedStructVariablePerValueDecompressor::new(
            (0..4)
                .map(|_| VariablePackedStructFieldDecoder {
                    kind: VariablePackedStructFieldKind::Variable {
                        bits_per_length: 32,
                        decompressor: Arc::new(VariableDecoder {}),
                    },
                })
                .collect(),
        );
        let decoded = multi_dec.decompress(VariableWidthBlock {
            data: LanceBuffer::from(multi_var_data),
            bits_per_offset: 32,
            offsets: LanceBuffer::reinterpret_vec(multi_var_offsets),
            num_values: num_rows as u64,
            block_info: BlockInfo::new(),
        })?;
        let DataBlock::Struct(decoded_struct) = decoded else {
            panic!("expected struct");
        };
        let total_retained_cap: usize = decoded_struct
            .children
            .iter()
            .map(|c| {
                c.as_variable_width_ref()
                    .unwrap()
                    .data
                    .clone()
                    .into_buffer()
                    .capacity()
            })
            .sum();
        assert!(
            total_retained_cap <= packed_len_multi,
            "4 variable children retained {total_retained_cap} bytes, exceeding packed input {packed_len_multi}"
        );

        Ok(())
    }

    #[rstest::rstest]
    #[case::empty(0)]
    #[case::single(1)]
    #[case::seventeen(17)]
    fn fixed_packed_struct_per_value_single_and_multi_field_parity(
        #[case] num_rows: usize,
    ) -> Result<()> {
        let col0: Vec<i32> = (0..num_rows).map(|i| (i as i32) * 11 - 3).collect();
        let col1: Vec<i64> = (0..num_rows).map(|i| (i as i64) * 97 + 5).collect();
        let col2: Vec<u8> = (0..num_rows).map(|i| (i * 5 + 1) as u8).collect();

        let col0_block = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(col0.clone()),
            bits_per_value: 32,
            num_values: num_rows as u64,
            block_info: BlockInfo::new(),
        };
        let col1_block = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(col1.clone()),
            bits_per_value: 64,
            num_values: num_rows as u64,
            block_info: BlockInfo::new(),
        };

        // Single-field zero-copy path through pack_fixed_rows.
        let single_field = Field::try_from(&ArrowField::new(
            "s1",
            DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
            false,
        ))?;
        let single_enc = PackedStructFixedPerValueEncoder::new(single_field.children);
        let (compressed, _) = single_enc.compress(DataBlock::Struct(StructDataBlock {
            children: vec![DataBlock::FixedWidth(col0_block.clone())],
            block_info: BlockInfo::new(),
            validity: None,
        }))?;
        let PerValueDataBlock::Fixed(single_fixed) = compressed else {
            panic!("expected fixed output");
        };
        let expected_single: Vec<u8> = col0.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(single_fixed.bits_per_value, 32);
        assert_eq!(single_fixed.num_values, num_rows as u64);
        assert_eq!(single_fixed.data.as_ref(), expected_single.as_slice());

        // Three-field path through pack_fixed_rows.
        let multi_field = Field::try_from(&ArrowField::new(
            "s3",
            DataType::Struct(
                vec![
                    ArrowField::new("a", DataType::Int32, false),
                    ArrowField::new("b", DataType::Int64, false),
                    ArrowField::new("c", DataType::UInt8, false),
                ]
                .into(),
            ),
            false,
        ))?;
        let multi_enc = PackedStructFixedPerValueEncoder::new(multi_field.children);
        let (compressed, _) = multi_enc.compress(DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::FixedWidth(col0_block),
                DataBlock::FixedWidth(col1_block),
                DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::from(col2.clone()),
                    bits_per_value: 8,
                    num_values: num_rows as u64,
                    block_info: BlockInfo::new(),
                }),
            ],
            block_info: BlockInfo::new(),
            validity: None,
        }))?;
        let PerValueDataBlock::Fixed(multi_fixed) = compressed else {
            panic!("expected fixed output");
        };
        let mut expected_multi = Vec::with_capacity(num_rows * 13);
        for row in 0..num_rows {
            expected_multi.extend_from_slice(&col0[row].to_le_bytes());
            expected_multi.extend_from_slice(&col1[row].to_le_bytes());
            expected_multi.push(col2[row]);
        }
        assert_eq!(multi_fixed.bits_per_value, 104);
        assert_eq!(multi_fixed.num_values, num_rows as u64);
        assert_eq!(multi_fixed.data.as_ref(), expected_multi.as_slice());

        Ok(())
    }
}
