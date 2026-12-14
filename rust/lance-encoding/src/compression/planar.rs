// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_schema::DataType;
use lance_core::{Error, Result, datatypes::Field};

use super::{
    BlockDecompressor, DecompressionStrategy, FixedPerValueDecompressor, MiniBlockDecompressor,
    VariablePerValueDecompressor,
};
use crate::buffer::LanceBuffer;
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::bitpacking::out_of_line_payload_byte_lengths;
use crate::encodings::physical::{
    binary::FixedLengthVariablePerValueDecompressor,
    block::CompressionConfig,
    constant::TypedConstantPerValueDecompressor,
    fixed_size_list::{
        FixedSizeListMiniBlockDecompressor, FixedSizeListShape,
        create_fixed_size_list_per_value_decompressor,
    },
    fsst::FsstBlockDecompressor,
    general::FixedWidthGeneralPerValueDecompressor,
    packed::{
        FixedVariablePackedFieldDecoder, PackedStructVariableFixedPerValueDecompressor,
        PackedStructVariablePerValueDecompressor, VariablePackedStructFieldDecoder,
        VariablePackedStructFieldKind,
    },
};
use crate::format::metadata::{
    CompressiveEncoding, compressive_encoding::Compression,
    variable_packed_struct::field_encoding::Layout as PackedFieldLayout,
};

/// Extends a value decompression strategy with the unstable Lance 2.3 planar grammar.
/// Construct this at the Planar page boundary so stable pages keep their own dispatch.
#[derive(Debug)]
pub struct PlanarDecompressionStrategy<'a> {
    base: &'a dyn DecompressionStrategy,
    data_type: Option<DataType>,
}

impl<'a> PlanarDecompressionStrategy<'a> {
    /// Reuse the base codecs for their existing positions in a planar page without a bound field.
    pub fn new(base: &'a dyn DecompressionStrategy) -> Self {
        Self {
            base,
            data_type: None,
        }
    }

    /// Reuse the base codecs for a planar page with the physical leaf field bound for typed
    /// Lance 2.3 `PerValue` codecs (`Constant`, fixed-length `Variable(Range)`, `VariablePackedStruct`).
    pub fn with_field(base: &'a dyn DecompressionStrategy, field: &Field) -> Self {
        Self {
            base,
            data_type: Some(field.data_type()),
        }
    }

    /// Verify that a fixed zipped page's addressing matches its on-disk row width.
    pub fn validate_fixed_zip_width(
        &self,
        description: &CompressiveEncoding,
        bits_per_value: u64,
    ) -> Result<()> {
        self.create_fixed_zip_decompressor(description, bits_per_value, self.data_type.as_ref())
            .map(|_| ())
    }

    fn create_fixed_zip_decompressor(
        &self,
        description: &CompressiveEncoding,
        bits_per_value: u64,
        data_type: Option<&DataType>,
    ) -> Result<Box<dyn FixedPerValueDecompressor>> {
        let allows_zero = matches!(
            description.compression.as_ref(),
            Some(Compression::Constant(_) | Compression::VariablePackedStruct(_))
        );
        if (!allows_zero && bits_per_value == 0) || !bits_per_value.is_multiple_of(8) {
            let requirement = if allows_zero {
                "byte-aligned"
            } else {
                "positive and byte-aligned"
            };
            return Err(Error::invalid_input(format!(
                "Planar fixed zipped width {bits_per_value} must be {requirement}"
            )));
        }
        let decompressor = self.create_fixed_per_value_for_type(description, data_type)?;
        let expected = decompressor.bits_per_value();
        if expected != bits_per_value {
            return Err(Error::invalid_input(format!(
                "Planar fixed zipped width is {bits_per_value} bits, but its codec requires {expected} bits"
            )));
        }
        Ok(decompressor)
    }

    fn struct_child_types(
        data_type: Option<&DataType>,
        expected_len: usize,
    ) -> Result<Vec<Option<&DataType>>> {
        match data_type {
            Some(DataType::Struct(fields)) => {
                if fields.len() != expected_len {
                    return Err(Error::invalid_input(format!(
                        "VariablePackedStruct declares {expected_len} fields, but Arrow Struct has {} fields",
                        fields.len()
                    )));
                }
                Ok(fields.iter().map(|f| Some(f.data_type())).collect())
            }
            Some(other) => Err(Error::invalid_input(format!(
                "VariablePackedStruct requires a Struct field type, got {other}"
            ))),
            None => Ok(vec![None; expected_len]),
        }
    }

    fn create_fixed_per_value_for_type(
        &self,
        description: &CompressiveEncoding,
        data_type: Option<&DataType>,
    ) -> Result<Box<dyn FixedPerValueDecompressor>> {
        let compression = description.compression.as_ref().ok_or_else(|| {
            Error::invalid_input("Fixed per-value encoding is missing its compression variant")
        })?;
        match compression {
            Compression::Flat(flat) => {
                if flat.bits_per_value == 0 || !flat.bits_per_value.is_multiple_of(8) {
                    return Err(Error::invalid_input(format!(
                        "Planar fixed zipped Flat width {} must be positive and byte-aligned",
                        flat.bits_per_value
                    )));
                }
                self.base.create_fixed_per_value_decompressor(description)
            }
            Compression::Constant(constant) => {
                let bytes = constant.value.as_ref().ok_or_else(|| {
                    Error::invalid_input("Planar per-value Constant must provide a scalar value")
                })?;
                Ok(Box::new(TypedConstantPerValueDecompressor::try_new(
                    data_type,
                    LanceBuffer::from_bytes(bytes.clone(), 1),
                )?))
            }
            Compression::Variable(variable) => Ok(Box::new(
                FixedLengthVariablePerValueDecompressor::try_new(variable, data_type)?,
            )),
            Compression::VariablePackedStruct(packed) => {
                if packed.fields.is_empty() {
                    return Err(Error::invalid_input(
                        "VariablePackedStruct must contain at least one field",
                    ));
                }
                let child_types = Self::struct_child_types(data_type, packed.fields.len())?;
                let mut fields = Vec::with_capacity(packed.fields.len());
                for (field, child_type) in packed.fields.iter().zip(child_types) {
                    let value_encoding = field.value.as_ref().ok_or_else(|| {
                        Error::invalid_input("VariablePackedStruct field is missing value encoding")
                    })?;
                    let bits_per_value = match field.layout.as_ref().ok_or_else(|| {
                        Error::invalid_input("VariablePackedStruct field is missing layout details")
                    })? {
                        PackedFieldLayout::BitsPerValue(bits) => *bits,
                        PackedFieldLayout::BitsPerLength(_) => {
                            return Err(Error::invalid_input(
                                "Fixed-width VariablePackedStruct requires BitsPerValue layout for all fields",
                            ));
                        }
                    };
                    let decompressor = self.create_fixed_zip_decompressor(
                        value_encoding,
                        bits_per_value,
                        child_type,
                    )?;
                    fields.push(FixedVariablePackedFieldDecoder {
                        bits_per_value,
                        decompressor,
                    });
                }
                Ok(Box::new(
                    PackedStructVariableFixedPerValueDecompressor::try_new(fields)?,
                ))
            }
            Compression::FixedSizeList(list) => create_fixed_size_list_per_value_decompressor(list),
            Compression::General(_) => Err(Error::invalid_input(
                "Outer General compression requires variable zipped addressing",
            )),
            _ => self.base.create_fixed_per_value_decompressor(description),
        }
    }

    fn create_variable_per_value_for_type(
        &self,
        description: &CompressiveEncoding,
        data_type: Option<&DataType>,
    ) -> Result<Box<dyn VariablePerValueDecompressor>> {
        if let Some(Compression::General(general)) = description.compression.as_ref()
            && let Some(values) = general.values.as_deref()
            && let Some(Compression::FixedSizeList(list)) = values.compression.as_ref()
        {
            if FixedSizeListShape::has_shifted_bitpacking_leaf(list) {
                return Err(Error::invalid_input(
                    "A fixed-size list with a shifted bitpacking leaf cannot be wrapped in an outer General row frame",
                ));
            }
            let compression = general.compression.as_ref().ok_or_else(|| {
                Error::invalid_input(
                    "General FSL zipped values are missing their compression config",
                )
            })?;
            let config =
                CompressionConfig::new(compression.scheme().try_into()?, compression.level);
            return Ok(Box::new(FixedWidthGeneralPerValueDecompressor::new(
                self.create_fixed_per_value_for_type(values, data_type)?,
                config,
            )));
        }
        if let Some(Compression::VariablePackedStruct(packed)) = description.compression.as_ref() {
            if packed.fields.is_empty() {
                return Err(Error::invalid_input(
                    "VariablePackedStruct must contain at least one field",
                ));
            }
            let child_types = Self::struct_child_types(data_type, packed.fields.len())?;
            let mut fields = Vec::with_capacity(packed.fields.len());
            for (field, child_type) in packed.fields.iter().zip(child_types) {
                let value_encoding = field.value.as_ref().ok_or_else(|| {
                    Error::invalid_input("VariablePackedStruct field is missing value encoding")
                })?;
                let decoder = match field.layout.as_ref().ok_or_else(|| {
                    Error::invalid_input("VariablePackedStruct field is missing layout details")
                })? {
                    PackedFieldLayout::BitsPerValue(bits_per_value) => {
                        let decompressor = self.create_fixed_zip_decompressor(
                            value_encoding,
                            *bits_per_value,
                            child_type,
                        )?;
                        VariablePackedStructFieldDecoder {
                            kind: VariablePackedStructFieldKind::Fixed {
                                bits_per_value: *bits_per_value,
                                decompressor: Arc::from(decompressor),
                            },
                        }
                    }
                    PackedFieldLayout::BitsPerLength(bits_per_length) => {
                        if !matches!(*bits_per_length, 32 | 64) {
                            return Err(Error::invalid_input(format!(
                                "VariablePackedStruct variable child length width must be 32 or 64 bits, got {bits_per_length}"
                            )));
                        }
                        let decompressor =
                            self.create_variable_per_value_for_type(value_encoding, child_type)?;
                        VariablePackedStructFieldDecoder {
                            kind: VariablePackedStructFieldKind::Variable {
                                bits_per_length: *bits_per_length,
                                decompressor: Arc::from(decompressor),
                            },
                        }
                    }
                };
                fields.push(decoder);
            }
            return Ok(Box::new(PackedStructVariablePerValueDecompressor::new(
                fields,
            )));
        }
        self.base
            .create_variable_per_value_decompressor(description)
    }
}

impl DecompressionStrategy for PlanarDecompressionStrategy<'_> {
    fn create_miniblock_decompressor(
        &self,
        description: &CompressiveEncoding,
        strategy: &dyn DecompressionStrategy,
    ) -> Result<Box<dyn MiniBlockDecompressor>> {
        // General mini-block compression covers a leaf buffer, not a list's
        // validity buffers. Walk wrappers before delegating to the base factory.
        let mut inner = description.compression.as_ref();
        while let Some(Compression::General(general)) = inner {
            inner = general
                .values
                .as_deref()
                .and_then(|values| values.compression.as_ref());
            if matches!(inner, Some(Compression::FixedSizeList(_))) {
                return Err(Error::invalid_input(
                    "General mini-block compression must be inside the FSL layers",
                ));
            }
        }
        match description.compression.as_ref() {
            Some(Compression::FixedSizeList(list)) => Ok(Box::new(
                FixedSizeListMiniBlockDecompressor::try_new(list, self.base)?,
            )),
            _ => self
                .base
                .create_miniblock_decompressor(description, strategy),
        }
    }

    fn create_fixed_per_value_decompressor(
        &self,
        description: &CompressiveEncoding,
    ) -> Result<Box<dyn FixedPerValueDecompressor>> {
        self.create_fixed_per_value_for_type(description, self.data_type.as_ref())
    }

    fn create_variable_per_value_decompressor(
        &self,
        description: &CompressiveEncoding,
    ) -> Result<Box<dyn VariablePerValueDecompressor>> {
        self.create_variable_per_value_for_type(description, self.data_type.as_ref())
    }

    fn create_block_decompressor(
        &self,
        description: &CompressiveEncoding,
    ) -> Result<Box<dyn BlockDecompressor>> {
        #[cfg(feature = "bitpacking")]
        if let Some(Compression::OutOfLineBitpacking(bits)) = &description.compression {
            out_of_line_payload_byte_lengths(
                0,
                bits.uncompressed_bits_per_value,
                bits.packed_width()?,
            )?;
        }
        if let Some(Compression::Fsst(fsst)) = &description.compression {
            return Ok(Box::new(FsstBlockDecompressor::try_new(fsst)?));
        }
        self.base.create_block_decompressor(description)
    }
}
