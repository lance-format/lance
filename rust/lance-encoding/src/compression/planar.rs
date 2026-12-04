// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::{Error, Result};

use super::{
    BlockDecompressor, DecompressionStrategy, FixedPerValueDecompressor, MiniBlockDecompressor,
    VariablePerValueDecompressor,
};
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::bitpacking::out_of_line_payload_byte_lengths;
use crate::encodings::physical::{
    block::CompressionConfig,
    fixed_size_list::{
        FixedSizeListMiniBlockDecompressor, create_fixed_size_list_per_value_decompressor,
    },
    general::FixedWidthGeneralPerValueDecompressor,
};
use crate::format::metadata::{CompressiveEncoding, compressive_encoding::Compression};

/// Extends a value decompression strategy with the unstable Lance 2.3 planar grammar.
/// Construct this at the Planar page boundary so stable pages keep their own dispatch.
#[derive(Debug)]
pub struct PlanarDecompressionStrategy<'a> {
    base: &'a dyn DecompressionStrategy,
}

impl<'a> PlanarDecompressionStrategy<'a> {
    /// Reuse the base codecs for their existing positions in a planar page.
    pub fn new(base: &'a dyn DecompressionStrategy) -> Self {
        Self { base }
    }

    /// Verify that a fixed zipped page's addressing matches its on-disk row width.
    pub fn validate_fixed_zip_width(
        &self,
        description: &CompressiveEncoding,
        bits_per_value: u64,
    ) -> Result<()> {
        if bits_per_value == 0 || !bits_per_value.is_multiple_of(8) {
            return Err(Error::invalid_input(format!(
                "Planar fixed zipped width {bits_per_value} must be positive and byte-aligned"
            )));
        }
        let expected = self
            .create_fixed_per_value_decompressor(description)?
            .bits_per_value();
        if expected != bits_per_value {
            return Err(Error::invalid_input(format!(
                "Planar fixed zipped width is {bits_per_value} bits, but its codec requires {expected} bits"
            )));
        }
        Ok(())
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
        match description.compression.as_ref() {
            Some(Compression::FixedSizeList(list)) => {
                create_fixed_size_list_per_value_decompressor(list)
            }
            Some(Compression::General(_)) => Err(Error::invalid_input(
                "Outer General compression requires variable zipped addressing",
            )),
            _ => self.base.create_fixed_per_value_decompressor(description),
        }
    }

    fn create_variable_per_value_decompressor(
        &self,
        description: &CompressiveEncoding,
    ) -> Result<Box<dyn VariablePerValueDecompressor>> {
        if let Some(Compression::General(general)) = description.compression.as_ref()
            && let Some(values) = general.values.as_deref()
            && matches!(values.compression, Some(Compression::FixedSizeList(_)))
        {
            let compression = general.compression.as_ref().ok_or_else(|| {
                Error::invalid_input(
                    "General FSL zipped values are missing their compression config",
                )
            })?;
            let config =
                CompressionConfig::new(compression.scheme().try_into()?, compression.level);
            return Ok(Box::new(FixedWidthGeneralPerValueDecompressor::new(
                self.create_fixed_per_value_decompressor(values)?,
                config,
            )));
        }
        self.base
            .create_variable_per_value_decompressor(description)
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
        self.base.create_block_decompressor(description)
    }
}
