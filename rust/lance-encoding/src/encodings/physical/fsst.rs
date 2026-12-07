// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! FSST encoding
//!
//! FSST is a lightweight encoding for variable width data.  This module includes
//! adapters for both miniblock and per-value encoding.
//!
//! FSST encoding creates a small symbol table that is needed for decoding.  Currently
//! we create one symbol table per disk page and store it in the description.
//!
//! TODO: This seems to be potentially limiting.  Perhaps we should create one symbol
//! table per mini-block chunk?  In the per-value compression it may even make sense to
//! create multiple symbol tables for a single value!
//!
//! FSST encoding is transparent.

use fsst::fsst::FsstDecompressor;
use lance_core::{Error, Result};

use crate::{
    buffer::LanceBuffer,
    compression::{MiniBlockDecompressor, VariablePerValueDecompressor},
    data::{BlockInfo, DataBlock, VariableWidthBlock},
    encodings::logical::primitive::{
        fullzip::{PerValueCompressor, PerValueDataBlock},
        miniblock::{MiniBlockCompressed, MiniBlockCompressionContext, MiniBlockCompressor},
    },
    format::{
        EncodingUtils,
        metadata::{self, CompressiveEncoding},
    },
};

use super::binary::BinaryMiniBlockEncoder;

pub(crate) fn map_fsst_error(err: std::io::Error) -> Error {
    match err.kind() {
        std::io::ErrorKind::InvalidData => Error::corrupt_file_named("fsst", err.to_string()),
        _ => err.into(),
    }
}

pub(crate) type ParsedFsstDecompressor =
    std::result::Result<Box<FsstDecompressor>, (std::io::ErrorKind, String)>;

pub(crate) fn parse_fsst_symbol_table(symbol_table: &[u8]) -> ParsedFsstDecompressor {
    FsstDecompressor::try_new(symbol_table)
        .map(Box::new)
        .map_err(|err| (err.kind(), err.to_string()))
}

#[inline]
pub(crate) fn get_fsst_decompressor(parsed: &ParsedFsstDecompressor) -> Result<&FsstDecompressor> {
    match parsed {
        Ok(dec) => Ok(dec.as_ref()),
        Err((kind, msg)) => Err(map_fsst_error(std::io::Error::new(*kind, msg.clone()))),
    }
}

struct FsstCompressed {
    data: VariableWidthBlock,
    symbol_table: Vec<u8>,
}

impl FsstCompressed {
    fn fsst_compress(data: DataBlock) -> Result<Self> {
        match data {
            DataBlock::VariableWidth(variable_width) => {
                let bytes_data = variable_width.data.as_ref();
                let mut symbol_table = vec![0_u8; fsst::fsst::FSST_SYMBOL_TABLE_SIZE];

                match variable_width.bits_per_offset {
                    32 => {
                        let offsets = variable_width.offsets.borrow_to_typed_slice::<i32>();
                        let (dest_values, dest_offsets) = fsst::fsst::compress_into(
                            &mut symbol_table,
                            bytes_data,
                            offsets.as_ref(),
                        )?;

                        let compressed = VariableWidthBlock {
                            data: LanceBuffer::reinterpret_vec(dest_values),
                            bits_per_offset: 32,
                            offsets: LanceBuffer::reinterpret_vec(dest_offsets),
                            num_values: variable_width.num_values,
                            block_info: BlockInfo::new(),
                        };

                        Ok(Self {
                            data: compressed,
                            symbol_table,
                        })
                    }
                    64 => {
                        let offsets = variable_width.offsets.borrow_to_typed_slice::<i64>();
                        let (dest_values, dest_offsets) = fsst::fsst::compress_into(
                            &mut symbol_table,
                            bytes_data,
                            offsets.as_ref(),
                        )?;

                        let compressed = VariableWidthBlock {
                            data: LanceBuffer::reinterpret_vec(dest_values),
                            bits_per_offset: 64,
                            offsets: LanceBuffer::reinterpret_vec(dest_offsets),
                            num_values: variable_width.num_values,
                            block_info: BlockInfo::new(),
                        };

                        Ok(Self {
                            data: compressed,
                            symbol_table,
                        })
                    }
                    _ => panic!(
                        "Unsupported offsets type {}",
                        variable_width.bits_per_offset
                    ),
                }
            }
            _ => Err(Error::invalid_input_source(
                format!(
                    "Cannot compress a data block of type {} with FsstEncoder",
                    data.name()
                )
                .into(),
            )),
        }
    }
}

#[derive(Debug, Default)]
pub struct FsstMiniBlockEncoder {
    minichunk_size: Option<i64>,
}

impl FsstMiniBlockEncoder {
    pub fn new(minichunk_size: Option<i64>) -> Self {
        Self { minichunk_size }
    }
}

impl MiniBlockCompressor for FsstMiniBlockEncoder {
    fn compress(
        &self,
        context: MiniBlockCompressionContext,
        data: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        let compressed = FsstCompressed::fsst_compress(data)?;

        let data_block = DataBlock::VariableWidth(compressed.data);

        // compress the fsst compressed data using `BinaryMiniBlockEncoder`
        let binary_compressor = Box::new(BinaryMiniBlockEncoder::new(self.minichunk_size))
            as Box<dyn MiniBlockCompressor>;

        let (binary_miniblock_compressed, binary_array_encoding) =
            binary_compressor.compress(context, data_block)?;

        Ok((
            binary_miniblock_compressed,
            EncodingUtils::fsst(binary_array_encoding, compressed.symbol_table),
        ))
    }
}

#[derive(Debug)]
pub struct FsstPerValueEncoder {
    inner: Box<dyn PerValueCompressor>,
}

impl FsstPerValueEncoder {
    pub fn new(inner: Box<dyn PerValueCompressor>) -> Self {
        Self { inner }
    }
}

impl PerValueCompressor for FsstPerValueEncoder {
    fn compress(&self, data: DataBlock) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let compressed = FsstCompressed::fsst_compress(data)?;

        let data_block = DataBlock::VariableWidth(compressed.data);

        let (binary_compressed, binary_array_encoding) = self.inner.compress(data_block)?;

        Ok((
            binary_compressed,
            EncodingUtils::fsst(binary_array_encoding, compressed.symbol_table),
        ))
    }
}

#[derive(Debug)]
pub struct FsstPerValueDecompressor {
    decompressor: ParsedFsstDecompressor,
    inner_decompressor: Box<dyn VariablePerValueDecompressor>,
}

impl FsstPerValueDecompressor {
    pub fn new(
        symbol_table: LanceBuffer,
        inner_decompressor: Box<dyn VariablePerValueDecompressor>,
    ) -> Self {
        Self {
            decompressor: parse_fsst_symbol_table(symbol_table.as_ref()),
            inner_decompressor,
        }
    }
}

impl VariablePerValueDecompressor for FsstPerValueDecompressor {
    fn allocates_output(&self) -> bool {
        true
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self
                .decompressor
                .as_ref()
                .map_or(0, |_| std::mem::size_of::<FsstDecompressor>())
            + self.inner_decompressor.estimated_size_bytes()
    }

    fn decompress(&self, data: VariableWidthBlock) -> Result<DataBlock> {
        let decompressor = get_fsst_decompressor(&self.decompressor)?;

        // Step 1. Run inner decompressor
        let compressed_variable_data = self
            .inner_decompressor
            .decompress(data)?
            .as_variable_width()
            .unwrap();

        // Step 2. FSST decompress
        let bytes = compressed_variable_data.data.as_ref();
        let num_values = compressed_variable_data.num_values;
        let num_offsets = (num_values + 1) as usize;

        match compressed_variable_data.bits_per_offset {
            32 => {
                let offsets = compressed_variable_data
                    .offsets
                    .borrow_to_typed_slice::<i32>();
                let offsets = &offsets.as_ref()[..num_offsets.min(offsets.len())];
                let (mut decompress_bytes_buf, decompress_offset_buf) = decompressor
                    .decompress_into(bytes, offsets)
                    .map_err(map_fsst_error)?;
                // The values become the batch's buffer, so release the unused 8x headroom
                decompress_bytes_buf.shrink_to_fit();

                Ok(DataBlock::VariableWidth(VariableWidthBlock {
                    data: LanceBuffer::from(decompress_bytes_buf),
                    offsets: LanceBuffer::reinterpret_vec(decompress_offset_buf),
                    bits_per_offset: 32,
                    num_values,
                    block_info: BlockInfo::new(),
                }))
            }
            64 => {
                let offsets = compressed_variable_data
                    .offsets
                    .borrow_to_typed_slice::<i64>();
                let offsets = &offsets.as_ref()[..num_offsets.min(offsets.len())];
                let (mut decompress_bytes_buf, decompress_offset_buf) = decompressor
                    .decompress_into(bytes, offsets)
                    .map_err(map_fsst_error)?;
                // The values become the batch's buffer, so release the unused 8x headroom
                decompress_bytes_buf.shrink_to_fit();

                Ok(DataBlock::VariableWidth(VariableWidthBlock {
                    data: LanceBuffer::from(decompress_bytes_buf),
                    offsets: LanceBuffer::reinterpret_vec(decompress_offset_buf),
                    bits_per_offset: 64,
                    num_values,
                    block_info: BlockInfo::new(),
                }))
            }
            _ => panic!(
                "Unsupported offset type {}",
                compressed_variable_data.bits_per_offset,
            ),
        }
    }

    fn decoded_size_upper_bound(&self, encoded_bytes: u64) -> Option<u64> {
        self.inner_decompressor
            .decoded_size_upper_bound(encoded_bytes)?
            .checked_mul(8)
    }

    fn decompressed_size(
        &self,
        data: &[u8],
        offsets_bytes: &[u8],
        bits_per_offset: u8,
    ) -> Option<u64> {
        let fsst_compressed_size =
            self.inner_decompressor
                .decompressed_size(data, offsets_bytes, bits_per_offset)?;
        // The vendored FSST decoder expands each compressed value by at most 8x.
        fsst_compressed_size.checked_mul(8)
    }
}

#[derive(Debug)]
pub struct FsstMiniBlockDecompressor {
    decompressor: ParsedFsstDecompressor,
    inner_decompressor: Box<dyn MiniBlockDecompressor>,
}

impl FsstMiniBlockDecompressor {
    pub fn new(
        description: &metadata::Fsst,
        inner_decompressor: Box<dyn MiniBlockDecompressor>,
    ) -> Self {
        Self {
            decompressor: parse_fsst_symbol_table(description.symbol_table.as_ref()),
            inner_decompressor,
        }
    }
}

impl MiniBlockDecompressor for FsstMiniBlockDecompressor {
    fn num_buffers(&self) -> usize {
        self.inner_decompressor.num_buffers()
    }

    fn estimated_size_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self
                .decompressor
                .as_ref()
                .map_or(0, |_| std::mem::size_of::<FsstDecompressor>())
            + self.inner_decompressor.estimated_size_bytes()
    }

    fn decoded_bytes_from_chunk(
        &self,
        chunk_buffers: &[LanceBuffer],
        offset_in_chunk: u64,
        num_rows: u64,
    ) -> Option<u64> {
        self.inner_decompressor
            .decoded_bytes_from_chunk(chunk_buffers, offset_in_chunk, num_rows)?
            .checked_mul(8)
    }

    fn decoded_bytes_from_buffer_sizes(
        &self,
        buffer_sizes: &[u64],
        offset_in_chunk: u64,
        num_rows: u64,
    ) -> Option<u64> {
        // FSST expands values by at most 8x; scaling offset bytes too is conservative.
        self.inner_decompressor
            .decoded_bytes_from_buffer_sizes(buffer_sizes, offset_in_chunk, num_rows)?
            .checked_mul(8)
    }

    fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let decompressor = get_fsst_decompressor(&self.decompressor)?;

        // Step 1. decompress data using `BinaryMiniBlockDecompressor`
        let compressed_data_block = self.inner_decompressor.decompress(data, num_values)?;
        let DataBlock::VariableWidth(compressed_data_block) = compressed_data_block else {
            panic!("BinaryMiniBlockDecompressor should output VariableWidth DataBlock")
        };

        // Step 2. FSST decompress using the pre-parsed symbol table
        let bytes = compressed_data_block.data.as_ref();
        let num_offsets = (num_values + 1) as usize;
        let (decompress_bytes_buf, decompress_offset_buf) =
            if compressed_data_block.bits_per_offset == 64 {
                let offsets = compressed_data_block.offsets.borrow_to_typed_slice::<i64>();
                let offsets = &offsets.as_ref()[..num_offsets.min(offsets.len())];
                let (bytes_buf, offset_buf) = decompressor
                    .decompress_into(bytes, offsets)
                    .map_err(map_fsst_error)?;
                (bytes_buf, LanceBuffer::reinterpret_vec(offset_buf))
            } else {
                let offsets = compressed_data_block.offsets.borrow_to_typed_slice::<i32>();
                let offsets = &offsets.as_ref()[..num_offsets.min(offsets.len())];
                let (bytes_buf, offset_buf) = decompressor
                    .decompress_into(bytes, offsets)
                    .map_err(map_fsst_error)?;
                (bytes_buf, LanceBuffer::reinterpret_vec(offset_buf))
            };

        Ok(DataBlock::VariableWidth(VariableWidthBlock {
            data: LanceBuffer::from(decompress_bytes_buf),
            offsets: decompress_offset_buf,
            bits_per_offset: compressed_data_block.bits_per_offset,
            num_values,
            block_info: BlockInfo::new(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_array::StringArray;
    use fsst::fsst::{FSST_SYMBOL_TABLE_SIZE, compress, decompress};
    use lance_core::Error;
    use lance_datagen::{ByteCount, RowCount};

    use super::{FsstMiniBlockDecompressor, map_fsst_error};
    use crate::{
        compression::MiniBlockDecompressor,
        encodings::physical::{binary::BinaryMiniBlockDecompressor, value::ValueDecompressor},
        format::metadata,
        testing::{TestCases, TestEncoding, check_round_trip_encoding_of_data},
    };

    #[rstest::rstest]
    #[case::valid(&[64], 1, 2, Some(512))]
    #[case::empty_selection(&[16], 1, 0, Some(128))]
    #[case::largest_aligned_bound(&[u64::MAX / 8 - 7], 0, 1, Some(u64::MAX - 63))]
    #[case::expansion_overflow(&[u64::MAX / 8 + 1], 0, 1, None)]
    #[case::missing_buffer(&[], 0, 1, None)]
    #[case::extra_buffer(&[16, 16], 0, 1, None)]
    #[case::unaligned(&[15], 0, 1, None)]
    #[case::missing_offsets(&[0], 0, 1, None)]
    #[case::range_exceeds_buffer(&[16], 3, 1, None)]
    #[case::range_overflow(&[16], u64::MAX, 1, None)]
    fn test_fsst_miniblock_buffer_size_estimate(
        #[case] sizes: &[u64],
        #[case] offset: u64,
        #[case] num_rows: u64,
        #[case] expected: Option<u64>,
        #[values(32, 64)] bits_per_offset: u8,
    ) {
        let decoder = FsstMiniBlockDecompressor::new(
            &metadata::Fsst::default(),
            Box::new(BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap()),
        );
        assert_eq!(
            decoder.decoded_bytes_from_buffer_sizes(sizes, offset, num_rows),
            expected
        );
    }

    #[test]
    fn test_fsst_miniblock_buffer_size_estimate_requires_inner_bound() {
        let decoder = FsstMiniBlockDecompressor::new(
            &metadata::Fsst::default(),
            Box::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 32,
                data: None,
            })),
        );
        assert_eq!(decoder.decoded_bytes_from_buffer_sizes(&[64], 0, 1), None);
    }

    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_fsst(
        #[values(false, true)] explicit: bool,
        #[values(
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
    ) {
        let test_cases = TestCases::default()
            .with_expected_encoding("fsst")
            .with_encoding(encoding);

        // Generate data suitable for FSST (large strings, total size > 32KB)
        let arr = lance_datagen::gen_batch()
            .anon_col(lance_datagen::array::rand_utf8(ByteCount::from(100), false))
            .into_batch_rows(RowCount::from(5000))
            .unwrap()
            .column(0)
            .clone();

        let metadata = if explicit {
            HashMap::from([("lance-encoding:compression".to_string(), "fsst".to_string())])
        } else {
            // Automatic selection requires max_len >= 5 and total_size >= 32KB.
            HashMap::new()
        };
        check_round_trip_encoding_of_data(vec![arr], &test_cases, metadata).await;
    }

    #[test]
    fn test_corrupt_fsst_symbol_table_is_corrupt_file() {
        let input = "the rain in spain stays mainly in the plain ".repeat(2048);
        let array = StringArray::from(vec![input.as_str()]);
        let mut symbol_table = [0u8; FSST_SYMBOL_TABLE_SIZE];
        let mut compressed = vec![0u8; array.value_data().len().max(1)];
        let mut compressed_offsets = vec![0i32; array.value_offsets().len()];
        compress(
            symbol_table.as_mut(),
            array.value_data(),
            array.value_offsets(),
            &mut compressed,
            &mut compressed_offsets,
        )
        .unwrap();

        let st_info = u64::from_ne_bytes(symbol_table[..8].try_into().unwrap());
        assert!(st_info & (1 << 24) != 0, "expected decoder_switch_on input");
        let n_symbols = (st_info & 255) as usize;
        assert!(n_symbols > 0);
        symbol_table[8 + n_symbols * 8] = 9;

        let mut out = vec![0u8; compressed.len() * 8];
        let mut out_offsets = vec![0i32; compressed_offsets.len()];
        let err = decompress(
            &symbol_table,
            &compressed,
            &compressed_offsets,
            &mut out,
            &mut out_offsets,
        )
        .map_err(map_fsst_error)
        .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("symbol length"), "{err}");
    }
}
