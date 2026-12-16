// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Routines for compressing and decompressing constant-encoded data

use crate::{
    buffer::LanceBuffer,
    compression::{
        BlockCompressor, BlockDecompressor, FixedPerValueDecompressor, require_no_block_payload,
    },
    data::{
        AllNullDataBlock, BlockInfo, ConstantDataBlock, DataBlock, FixedWidthDataBlock,
        VariableWidthBlock,
    },
    encodings::physical::{checked_fixed_values, try_vec_with_capacity},
    format::{EncodingUtils, metadata::CompressiveEncoding},
};

use arrow_schema::DataType;
use lance_arrow::DataTypeExt;
use lance_core::{Error, Result};

/// Metadata-only compressor for a repeated unsigned `u32` or `u64` value.
#[derive(Debug)]
pub struct ConstantEncoder {
    bits_per_value: u64,
    value: u64,
}

impl ConstantEncoder {
    pub fn new(bits_per_value: u64, value: u64) -> Self {
        Self {
            bits_per_value,
            value,
        }
    }

    /// Describes a known constant sequence without materializing its values.
    /// Zero values have no scalar; non-empty sequences store one typed scalar.
    pub(crate) fn encoding(&self, num_values: u64) -> Result<CompressiveEncoding> {
        if !matches!(self.bits_per_value, 32 | 64) {
            return Err(Error::invalid_input(format!(
                "Constant block compression only supports 32 or 64-bit values, got {}",
                self.bits_per_value
            )));
        }
        if num_values == 0 {
            return Ok(EncodingUtils::constant(None));
        }
        let scalar = if self.bits_per_value == 32 {
            let value = u32::try_from(self.value).map_err(|_| {
                Error::invalid_input(format!("Constant value {} exceeds u32::MAX", self.value))
            })?;
            bytes::Bytes::copy_from_slice(&value.to_le_bytes())
        } else {
            bytes::Bytes::copy_from_slice(&self.value.to_le_bytes())
        };
        Ok(EncodingUtils::constant(Some(scalar)))
    }
}

impl BlockCompressor for ConstantEncoder {
    fn compress(&self, data: DataBlock) -> Result<(Option<LanceBuffer>, CompressiveEncoding)> {
        let DataBlock::FixedWidth(data) = data else {
            return Err(Error::invalid_input(
                "Constant block compression requires fixed-width data",
            ));
        };
        if data.bits_per_value != self.bits_per_value {
            return Err(Error::invalid_input(format!(
                "Constant codec expects {}-bit values, got {}",
                self.bits_per_value, data.bits_per_value
            )));
        }
        let encoding = self.encoding(data.num_values)?;
        match self.bits_per_value {
            32 => {
                if checked_fixed_values::<u32>(&data, "Constant input")?
                    .iter()
                    .any(|candidate| u64::from(*candidate) != self.value)
                {
                    return Err(Error::invalid_input(
                        "Constant input contains a different value",
                    ));
                }
            }
            64 => {
                if checked_fixed_values::<u64>(&data, "Constant input")?
                    .iter()
                    .any(|candidate| *candidate != self.value)
                {
                    return Err(Error::invalid_input(
                        "Constant input contains a different value",
                    ));
                }
            }
            _ => unreachable!("constant width was validated above"),
        };
        Ok((None, encoding))
    }
}

/// Materializes a metadata-only constant as a typed fixed-width block.
#[derive(Debug)]
pub(crate) struct ConstantBlockDecompressor {
    bits_per_value: u64,
    value: Option<u64>,
}

impl ConstantBlockDecompressor {
    pub(crate) fn new(bits_per_value: u64, value: Option<u64>) -> Self {
        Self {
            bits_per_value,
            value,
        }
    }
}

impl BlockDecompressor for ConstantBlockDecompressor {
    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        require_no_block_payload(data, "Constant")?;
        if self.value.is_none() != (num_values == 0) {
            return Err(Error::invalid_input(
                "Constant scalar must be absent exactly when cardinality is zero",
            ));
        }
        let value = self.value.unwrap_or(0);
        let output_len = usize::try_from(num_values)
            .map_err(|_| Error::invalid_input("Constant output cardinality does not fit usize"))?;
        let data = match self.bits_per_value {
            32 => {
                let value = u32::try_from(value).map_err(|_| {
                    Error::invalid_input(format!("Constant value {value} exceeds u32::MAX"))
                })?;
                let mut values = try_vec_with_capacity::<u32>(num_values, "Constant output")?;
                values.resize(output_len, value);
                LanceBuffer::reinterpret_vec(values)
            }
            64 => {
                let mut values = try_vec_with_capacity::<u64>(num_values, "Constant output")?;
                values.resize(output_len, value);
                LanceBuffer::reinterpret_vec(values)
            }
            bits_per_value => {
                return Err(Error::invalid_input(format!(
                    "Constant block decompression only supports 32 or 64-bit values, got {bits_per_value}"
                )));
            }
        };
        Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            bits_per_value: self.bits_per_value,
            data,
            num_values,
            block_info: Default::default(),
        }))
    }

    fn requires_payload(&self) -> bool {
        false
    }
}

/// A decompressor for constant-encoded data
#[derive(Debug)]
pub struct ConstantDecompressor {
    scalar: Option<LanceBuffer>,
}

impl ConstantDecompressor {
    pub fn new(scalar: Option<LanceBuffer>) -> Self {
        Self { scalar }
    }
}

impl BlockDecompressor for ConstantDecompressor {
    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        require_no_block_payload(data, "Constant")?;
        if let Some(scalar) = self.scalar.clone() {
            Ok(DataBlock::Constant(ConstantDataBlock {
                data: scalar,
                num_values,
            }))
        } else {
            Ok(DataBlock::AllNull(AllNullDataBlock { num_values }))
        }
    }

    fn requires_payload(&self) -> bool {
        false
    }
}

impl FixedPerValueDecompressor for ConstantDecompressor {
    fn is_all_null(&self) -> bool {
        self.scalar.is_none()
    }

    fn decoded_size_bound(&self, num_values: u64) -> Option<u64> {
        match &self.scalar {
            None => Some(0),
            Some(scalar) => num_values.checked_mul(scalar.len() as u64),
        }
    }

    fn decompress(&self, _data: FixedWidthDataBlock, num_values: u64) -> Result<DataBlock> {
        if let Some(scalar) = self.scalar.clone() {
            Ok(DataBlock::Constant(ConstantDataBlock {
                data: scalar,
                num_values,
            }))
        } else {
            Ok(DataBlock::AllNull(AllNullDataBlock { num_values }))
        }
    }

    fn bits_per_value(&self) -> u64 {
        self.scalar
            .as_ref()
            .map(|s| s.len() as u64 * 8)
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
enum TypedConstantKind {
    Boolean(bool),
    FixedWidth {
        bits_per_value: u64,
        bytes: LanceBuffer,
    },
    VariableWidth {
        bits_per_offset: u8,
        bytes: LanceBuffer,
    },
    /// Used during schema-free metadata validation when the Arrow field type is not available yet.
    Unbound,
}

pub(crate) fn validate_and_materialize_constant_scalar(
    data_type: &DataType,
    scalar: &[u8],
    num_values: u64,
) -> Result<DataBlock> {
    let decoder = TypedConstantPerValueDecompressor::try_new(
        Some(data_type),
        LanceBuffer::from(scalar.to_vec()),
    )?;
    decoder.materialize(num_values)
}

/// Typed Lance 2.3 per-value constant decompressor (`bits_per_value = 0` in the zipped buffer).
///
/// Materializes ordinary `FixedWidthDataBlock` or `VariableWidthBlock` directly from explicit
/// row cardinality so downstream builders and Arrow conversion never encounter `DataBlock::Constant`.
#[derive(Debug, Clone)]
pub(crate) struct TypedConstantPerValueDecompressor {
    kind: TypedConstantKind,
}

impl TypedConstantPerValueDecompressor {
    pub(crate) fn try_new(data_type: Option<&DataType>, scalar: LanceBuffer) -> Result<Self> {
        let Some(data_type) = data_type else {
            return Ok(Self {
                kind: TypedConstantKind::Unbound,
            });
        };

        let kind = match data_type {
            DataType::Boolean => {
                if scalar.len() != 1 {
                    return Err(Error::invalid_input(format!(
                        "Per-value Constant for Boolean requires 1 byte, got {}",
                        scalar.len()
                    )));
                }
                TypedConstantKind::Boolean(scalar.as_ref()[0] != 0)
            }
            DataType::Utf8 | DataType::LargeUtf8 => {
                std::str::from_utf8(scalar.as_ref()).map_err(|err| {
                    Error::corrupt_file_named(
                        "constant",
                        format!("Per-value Constant UTF-8 scalar is invalid: {err}"),
                    )
                })?;
                let bits_per_offset = if matches!(data_type, DataType::Utf8) {
                    32
                } else {
                    64
                };
                TypedConstantKind::VariableWidth {
                    bits_per_offset,
                    bytes: scalar,
                }
            }
            DataType::Binary | DataType::LargeBinary => {
                let bits_per_offset = if matches!(data_type, DataType::Binary) {
                    32
                } else {
                    64
                };
                TypedConstantKind::VariableWidth {
                    bits_per_offset,
                    bytes: scalar,
                }
            }
            other
                if !matches!(other, DataType::FixedSizeList(_, _) | DataType::Struct(_))
                    && other.byte_width_opt().is_some() =>
            {
                let expected_width = other.byte_width_opt().unwrap();
                if expected_width == 0 || scalar.len() != expected_width {
                    return Err(Error::invalid_input(format!(
                        "Per-value Constant for {other} requires {expected_width} byte(s), got {}",
                        scalar.len()
                    )));
                }
                let bits_per_value = (expected_width as u64).checked_mul(8).ok_or_else(|| {
                    Error::invalid_input("Per-value Constant bit width overflows u64")
                })?;
                TypedConstantKind::FixedWidth {
                    bits_per_value,
                    bytes: scalar,
                }
            }
            other => {
                return Err(Error::invalid_input(format!(
                    "Per-value Constant does not support data type {other}"
                )));
            }
        };

        Ok(Self { kind })
    }

    pub(crate) fn materialize(&self, num_values: u64) -> Result<DataBlock> {
        let count = usize::try_from(num_values)
            .map_err(|_| Error::invalid_input("Per-value Constant row count does not fit usize"))?;
        match &self.kind {
            TypedConstantKind::Boolean(val) => {
                let byte_len = count.div_ceil(8);
                let fill = if *val { u8::MAX } else { 0 };
                let mut data = try_vec_with_capacity::<u8>(byte_len as u64, "Constant boolean")?;
                data.resize(byte_len, fill);
                Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::from(data),
                    bits_per_value: 1,
                    num_values,
                    block_info: BlockInfo::new(),
                }))
            }
            TypedConstantKind::FixedWidth {
                bits_per_value,
                bytes,
            } => {
                let width = bytes.len();
                let total_bytes = num_values.checked_mul(width as u64).ok_or_else(|| {
                    Error::invalid_input("Per-value Constant fixed-width output size overflows u64")
                })?;
                let total_usize = usize::try_from(total_bytes).map_err(|_| {
                    Error::invalid_input(
                        "Per-value Constant fixed-width output size does not fit usize",
                    )
                })?;
                let mut out = try_vec_with_capacity::<u8>(total_bytes, "Constant fixed-width")?;
                let src = bytes.as_ref();
                for _ in 0..count {
                    out.extend_from_slice(src);
                }
                debug_assert_eq!(out.len(), total_usize);
                Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::from(out),
                    bits_per_value: *bits_per_value,
                    num_values,
                    block_info: BlockInfo::new(),
                }))
            }
            TypedConstantKind::VariableWidth {
                bits_per_offset,
                bytes,
            } => {
                let step = bytes.len() as u64;
                let total_bytes = num_values.checked_mul(step).ok_or_else(|| {
                    Error::invalid_input("Per-value Constant variable-width byte count overflows")
                })?;
                let max_signed_offset = if *bits_per_offset == 32 {
                    i32::MAX as u64
                } else {
                    i64::MAX as u64
                };
                if total_bytes > max_signed_offset {
                    return Err(Error::invalid_input(format!(
                        "Per-value Constant variable-width output ({total_bytes} bytes) exceeds {bits_per_offset}-bit signed Arrow offset limit"
                    )));
                }
                let offset_count = num_values.checked_add(1).ok_or_else(|| {
                    Error::invalid_input("Per-value Constant offset count overflows u64")
                })?;
                let _ = usize::try_from(offset_count).map_err(|_| {
                    Error::invalid_input("Per-value Constant offset count does not fit usize")
                })?;
                let _ = usize::try_from(total_bytes).map_err(|_| {
                    Error::invalid_input("Per-value Constant byte length does not fit usize")
                })?;

                let mut out_bytes =
                    try_vec_with_capacity::<u8>(total_bytes, "Constant variable data")?;
                let src = bytes.as_ref();
                if !src.is_empty() {
                    for _ in 0..count {
                        out_bytes.extend_from_slice(src);
                    }
                }

                let offsets = if *bits_per_offset == 32 {
                    let mut offs =
                        try_vec_with_capacity::<u32>(offset_count, "Constant variable offsets")?;
                    let step_u32 = step as u32;
                    let mut acc = 0_u32;
                    offs.push(0);
                    for _ in 0..count {
                        acc += step_u32;
                        offs.push(acc);
                    }
                    LanceBuffer::reinterpret_vec(offs)
                } else {
                    let mut offs =
                        try_vec_with_capacity::<u64>(offset_count, "Constant variable offsets")?;
                    let mut acc = 0_u64;
                    offs.push(0);
                    for _ in 0..count {
                        acc += step;
                        offs.push(acc);
                    }
                    LanceBuffer::reinterpret_vec(offs)
                };

                Ok(DataBlock::VariableWidth(VariableWidthBlock {
                    data: LanceBuffer::from(out_bytes),
                    bits_per_offset: *bits_per_offset,
                    offsets,
                    num_values,
                    block_info: BlockInfo::new(),
                }))
            }
            TypedConstantKind::Unbound => Err(Error::internal(
                "TypedConstantPerValueDecompressor cannot decompress without a bound Arrow DataType",
            )),
        }
    }
}

impl FixedPerValueDecompressor for TypedConstantPerValueDecompressor {
    fn decompress(&self, data: FixedWidthDataBlock, num_values: u64) -> Result<DataBlock> {
        if data.bits_per_value != 0 || !data.data.is_empty() {
            return Err(Error::corrupt_file_named(
                "constant",
                format!(
                    "Per-value Constant expects 0-bit empty input, got {} bits and {} bytes",
                    data.bits_per_value,
                    data.data.len()
                ),
            ));
        }
        self.materialize(num_values)
    }

    fn bits_per_value(&self) -> u64 {
        0
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        match &self.kind {
            TypedConstantKind::Boolean(_) => Some(num_values.div_ceil(8)),
            TypedConstantKind::FixedWidth { bytes, .. } => {
                num_values.checked_mul(bytes.len() as u64)
            }
            TypedConstantKind::VariableWidth {
                bits_per_offset,
                bytes,
            } => {
                let data_bytes = num_values.checked_mul(bytes.len() as u64)?;
                let offset_bytes = num_values
                    .checked_add(1)?
                    .checked_mul((*bits_per_offset / 8) as u64)?;
                data_bytes.checked_add(offset_bytes)
            }
            TypedConstantKind::Unbound => None,
        }
    }

    fn estimated_size_bytes(&self) -> usize {
        let payload = match &self.kind {
            TypedConstantKind::FixedWidth { bytes, .. }
            | TypedConstantKind::VariableWidth { bytes, .. } => bytes.len(),
            TypedConstantKind::Boolean(_) | TypedConstantKind::Unbound => 0,
        };
        std::mem::size_of::<Self>().saturating_add(payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[rstest::rstest]
    #[case(32)]
    #[case(64)]
    fn constant_metadata_round_trip(#[case] bits: u64) {
        let encoder = ConstantEncoder::new(bits, 7);
        for count in [0, 3] {
            let expected = if bits == 32 {
                LanceBuffer::reinterpret_vec(vec![7_u32; count as usize])
            } else {
                LanceBuffer::reinterpret_vec(vec![7_u64; count as usize])
            };
            let (payload, encoding) = encoder
                .compress(DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: expected.clone(),
                    bits_per_value: bits,
                    num_values: count,
                    block_info: Default::default(),
                }))
                .unwrap();
            assert!(payload.is_none());
            let decoder = crate::encodings::physical::sequence::SequenceDecoder::try_new(
                &encoding, bits, count,
            )
            .unwrap();
            let decoded = decoder.decode(payload).unwrap().as_fixed_width().unwrap();
            assert_eq!(decoded.num_values, count);
            assert_eq!(decoded.data.as_ref(), expected.as_ref());
        }
        assert_eq!(
            encoder.encoding(u64::MAX).unwrap(),
            encoder.encoding(1).unwrap()
        );
    }

    #[test]
    fn constant_metadata_validates_width_and_scalar() {
        for encoder in [
            ConstantEncoder::new(16, 1),
            ConstantEncoder::new(32, u64::MAX),
        ] {
            let error = encoder.encoding(1).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("Constant"));
        }
    }

    #[test]
    fn block_constant_requires_no_payload() {
        let decompressor = ConstantDecompressor::new(None);

        assert!(!decompressor.requires_payload());
        assert!(matches!(
            BlockDecompressor::decompress(&decompressor, None, 3).unwrap(),
            DataBlock::AllNull(AllNullDataBlock { num_values: 3 })
        ));
        assert!(
            BlockDecompressor::decompress(&decompressor, Some(LanceBuffer::empty()), 3).is_err()
        );
    }
}
