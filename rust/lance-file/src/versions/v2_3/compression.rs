// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_schema::DataType;
use lance_core::{Error, Result, datatypes::Field};
use lance_encoding::compression::PerValueGeneralCompression;
use lance_encoding::compression::try_planar_packed_struct_per_value;
use lance_encoding::constants::{AXIS_DELTA_META_KEY, PCODEC_COMPRESSION};
use lance_encoding::{
    compression::{
        BlockCompressor, CompressionStrategy, IntegerFallback, field_metadata_params,
        finalize_integer_miniblock_compressor, finalize_miniblock_compressor, try_alp_miniblock,
        try_bitpacking_miniblock, try_byte_stream_split_miniblock_for_type,
        try_child_rle_miniblock, try_fixed_packed_struct_miniblock, try_fixed_size_list_block,
        try_fixed_u8_rle_miniblock, try_fsst_over_per_value_compression, try_general_block,
        try_half_float_byte_stream_split_miniblock, try_pcodec_miniblock,
        try_planar_list_miniblock_with_params, try_raw_block, try_raw_fixed_width_miniblock,
        try_raw_per_value, try_uncompressed_fixed_width_miniblock, try_variable_rle_block,
        try_variable_width_miniblock_with_generic_offsets, try_variable_width_per_value,
        try_wide_bitpacking_block, try_wide_bitpacking_miniblock_with_target,
    },
    compression_config::{AlpMode, CompressionFieldParams, CompressionParams},
    data::DataBlock,
    encodings::logical::primitive::{fullzip::PerValueCompressor, miniblock::MiniBlockCompressor},
};

#[derive(Debug, Clone)]
pub(super) struct Strategy {
    params: CompressionParams,
}

impl Strategy {
    pub(super) fn new(params: CompressionParams) -> Self {
        Self { params }
    }

    fn field_params(&self, field: &Field) -> CompressionFieldParams {
        let mut params = self
            .params
            .get_field_params(&field.name, &field.data_type());
        params.merge(&field_metadata_params(field));
        params
    }

    /// Parameters for buffers other than value mini-blocks: dictionary indices,
    /// dictionary values and block-compressed sequences. pcodec only compresses
    /// value mini-blocks, so these buffers keep their default compression.
    fn auxiliary_params(&self, field: &Field) -> CompressionFieldParams {
        let mut params = self.field_params(field);
        if params.compression.as_deref() == Some(PCODEC_COMPRESSION) {
            params.compression = None;
            params.compression_level = None;
        }
        params
    }
}

impl CompressionStrategy for Strategy {
    fn minichunk_size(&self, field: &Field) -> Result<Option<u64>> {
        self.params.minichunk_size(field, None)
    }

    fn default_integer_fsl_bitpacking(&self, field: &Field) -> bool {
        let data_type = field.data_type();
        let DataType::FixedSizeList(child, _) = &data_type else {
            return false;
        };
        let mut leaf = child.data_type();
        while let DataType::FixedSizeList(child, _) = leaf {
            leaf = child.data_type();
        }
        if !leaf.is_integer() {
            return false;
        }
        let params = self.field_params(field);
        params.compression.is_none()
            && params.axis_delta.is_none()
            && !field.metadata.contains_key(AXIS_DELTA_META_KEY)
    }

    /// Shifted bitpacking is a complete leaf codec that General cannot wrap, so
    /// it is only considered when the field requests no compression codec.
    fn allows_fsl_shifted_bitpacking(&self, field: &Field) -> bool {
        if !matches!(field.data_type(), DataType::FixedSizeList(_, _))
            || field.metadata.contains_key(AXIS_DELTA_META_KEY)
        {
            return false;
        }
        let params = self.field_params(field);
        params.compression.is_none()
            && params.axis_delta.is_none()
            && params.alp != Some(AlpMode::On)
    }

    fn fixed_size_list_miniblock_params(&self, field: &Field) -> Option<CompressionFieldParams> {
        if !matches!(field.data_type(), DataType::FixedSizeList(_, _))
            || field.metadata.contains_key(AXIS_DELTA_META_KEY)
        {
            return None;
        }
        let params = self.field_params(field);
        (params.axis_delta.is_none()
            && matches!(params.compression.as_deref(), None | Some("lz4" | "zstd")))
        .then_some(params)
    }

    fn allows_byte_wide_fsl_booleans(&self) -> bool {
        true
    }

    fn create_dictionary_index_compressor(
        &self,
        field: &Field,
        data: &DataBlock,
    ) -> Result<Box<dyn MiniBlockCompressor>> {
        let params = self.auxiliary_params(field);
        // Dictionary lookup already adds an indirection. Keep index decoding
        // simple instead of stacking child decompression and run expansion.
        let compressor = try_uncompressed_fixed_width_miniblock(data, &params)
            // Indices are unsigned integers whatever the value type, so only an
            // explicit `bss = on` splits them.
            .or_else(|| try_byte_stream_split_miniblock_for_type(&DataType::UInt32, data, &params))
            .or_else(|| try_fixed_u8_rle_miniblock(data, &params))
            .or_else(|| try_bitpacking_miniblock(data))
            .or_else(|| try_raw_fixed_width_miniblock(data))
            .ok_or_else(|| Error::internal("Dictionary indices must be fixed-width values"))?;
        finalize_miniblock_compressor(data, compressor, &params)
    }

    fn create_miniblock_compressor(
        &self,
        field: &Field,
        data: &DataBlock,
    ) -> Result<Box<dyn MiniBlockCompressor>> {
        let params = self.field_params(field);
        if let Some(compressor) = try_pcodec_miniblock(field, data, &params)? {
            return Ok(compressor);
        }
        if let Some(compressor) = try_planar_list_miniblock_with_params(field, data, &params) {
            return Ok(compressor);
        }
        let compressor =
            if let Some(compressor) = try_uncompressed_fixed_width_miniblock(data, &params) {
                compressor
            } else if let Some(compressor) = try_alp_miniblock(field, data, &params) {
                compressor
            } else if let Some(compressor) =
                try_byte_stream_split_miniblock_for_type(&field.data_type(), data, &params)
                    .or_else(|| try_half_float_byte_stream_split_miniblock(field, data, &params))
            {
                compressor
            } else if let Some(compressor) = try_child_rle_miniblock(data, &params) {
                return finalize_integer_miniblock_compressor(
                    field,
                    data,
                    &params,
                    compressor,
                    IntegerFallback::Rle,
                );
            } else if let Some(fallback) = try_wide_bitpacking_miniblock_with_target(data, &params)
                .or_else(|| try_raw_fixed_width_miniblock(data))
            {
                return finalize_integer_miniblock_compressor(
                    field,
                    data,
                    &params,
                    fallback,
                    IntegerFallback::FlatOrInline,
                );
            } else if let Some(compressor) =
                try_variable_width_miniblock_with_generic_offsets(field, data, &params)?
            {
                compressor
            } else if let Some(compressor) = try_fixed_packed_struct_miniblock(data)? {
                compressor
            } else {
                return Err(Error::not_supported_source(
                    format!(
                        "Mini-block compression not yet supported for block type {}",
                        data.name()
                    )
                    .into(),
                ));
            };
        finalize_miniblock_compressor(data, compressor, &params)
    }

    fn create_per_value(
        &self,
        field: &Field,
        data: &DataBlock,
    ) -> Result<Box<dyn PerValueCompressor>> {
        let params = self.field_params(field);
        if let Some(compressor) =
            lance_encoding::compression::try_tensor_per_value(field, data, &params)?
        {
            return Ok(compressor);
        }
        if let Some(compressor) = try_raw_per_value(data) {
            return Ok(compressor);
        }
        if let Some(compressor) =
            try_planar_packed_struct_per_value(Arc::new(self.clone()), field, data)?
        {
            return Ok(compressor);
        }
        if let Some(compressor) = try_fsst_over_per_value_compression(field, data, &params)? {
            return Ok(compressor);
        }
        if let Some(compressor) =
            try_variable_width_per_value(field, data, &params, PerValueGeneralCompression::Any)?
        {
            return Ok(compressor);
        }
        Err(Error::not_supported_source(
            format!(
                "Per-value compression not yet supported for block type {}",
                data.name()
            )
            .into(),
        ))
    }

    fn create_block_compressor(
        &self,
        field: &Field,
        data: &DataBlock,
    ) -> Result<Box<dyn BlockCompressor>> {
        let params = self.auxiliary_params(field);
        if let Some(compressor) = try_fixed_size_list_block(data, &params)? {
            return Ok(compressor);
        }
        if let Some(compressor) = try_variable_rle_block(data, &params)? {
            return Ok(compressor);
        }
        if let Some(compressor) = try_wide_bitpacking_block(data) {
            return Ok(compressor);
        }
        if let Some(compressor) = try_general_block(data, &params)? {
            return Ok(compressor);
        }
        if let Some(compressor) = try_raw_block(data) {
            return Ok(compressor);
        }
        Err(Error::not_supported_source(
            format!(
                "Block compression not yet supported for block type {}",
                data.name()
            )
            .into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_schema::Field as ArrowField;
    use lance_encoding::buffer::LanceBuffer;
    use lance_encoding::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
    use lance_encoding::encodings::logical::primitive::fullzip::PerValueDataBlock;
    use lance_encoding::encodings::logical::primitive::miniblock::{
        MiniBlockCompressed, MiniBlockCompressionContext,
    };
    use lance_encoding::format::metadata::{
        CompressiveEncoding, compressive_encoding::Compression,
    };
    use lance_encoding::statistics::ComputeStat;

    #[rstest::rstest]
    #[case::compressible("on", 1024, true)]
    #[case::no_savings("on", 2, false)]
    #[case::disabled("off", 1024, false)]
    fn planar_list_miniblock_respects_explicit_split(
        #[case] mode: &str,
        #[case] rows: usize,
        #[case] compressed: bool,
    ) {
        use arrow_array::{FixedSizeListArray, UInt32Array};
        let child = Arc::new(ArrowField::new("item", DataType::UInt32, false));
        let field = field_with(
            "values",
            DataType::FixedSizeList(child.clone(), 2),
            &[
                ("lance-encoding:compression", "zstd"),
                (lance_encoding::constants::BSS_META_KEY, mode),
            ],
        );
        let words = (0..2 * rows as u32).collect::<Vec<_>>();
        let items = Arc::new(UInt32Array::from(words.clone()));
        let data = DataBlock::from_array(FixedSizeListArray::new(child, 2, items, None));
        let compressor = Strategy::new(CompressionParams::default())
            .create_miniblock_compressor(&field, &data)
            .unwrap();
        let (page, encoding) = compress_miniblock(compressor.as_ref(), data);
        let Compression::FixedSizeList(list) = top_level_codec(&encoding) else {
            panic!("expected list, got {encoding:?}");
        };
        let leaf = list.values.as_deref().unwrap();
        assert_eq!(page.num_values, rows as u64);
        if compressed {
            assert!(matches!(top_level_codec(leaf), Compression::General(_)));
            assert!(
                matches!(inner_codec(leaf), Compression::ByteStreamSplit(split) if split.bits_per_value == 32)
            );
            assert!(compressed_bytes(&page) < words.len() * 4);
        } else {
            assert!(
                matches!(top_level_codec(leaf), Compression::Flat(flat) if flat.bits_per_value == 32)
            );
            assert_eq!(
                page.data[0].as_ref(),
                LanceBuffer::reinterpret_vec(words).as_ref()
            );
        }
    }

    /// A 128-bit block of low-magnitude values, the shape a `Decimal128` column produces.
    fn decimal128_block() -> DataBlock {
        let num_values = 2048u64;
        let data: Vec<u128> = (0..num_values).map(|i| (i % 1000) as u128).collect();
        let mut block = FixedWidthDataBlock {
            bits_per_value: 128,
            data: LanceBuffer::reinterpret_vec(data),
            num_values,
            block_info: BlockInfo::default(),
        };
        block.compute_stat();
        DataBlock::FixedWidth(block)
    }

    fn decimal_field() -> Field {
        let arrow_field = ArrowField::new("decimal", DataType::Decimal128(38, 0), true);
        let mut field = Field::try_from(&arrow_field).unwrap();
        field.id = -1;
        field
    }

    /// 128-bit bitpacking is an encoding 2.3 introduced, so this is the one strategy that
    /// composes the selector offering it.
    #[test]
    fn u128_values_are_bitpacked() {
        let strategy = Strategy::new(CompressionParams::default());

        let miniblock = strategy
            .create_miniblock_compressor(&decimal_field(), &decimal128_block())
            .unwrap();
        let debug_str = format!("{miniblock:?}");
        assert!(
            debug_str.contains("InlineBitpacking { uncompressed_bit_width: 128 }"),
            "2.3 must bitpack 128-bit mini-block values, got: {debug_str}"
        );

        let block = strategy
            .create_block_compressor(&decimal_field(), &decimal128_block())
            .unwrap();
        let debug_str = format!("{block:?}");
        assert!(
            debug_str.contains("OutOfLineBitpacking")
                && debug_str.contains("uncompressed_bit_width: 128"),
            "2.3 must bitpack 128-bit blocks, got: {debug_str}"
        );
    }

    /// A 128-bit inline chunk is 1024 values (16 KiB raw), so it yields to an explicit
    /// General chunk target of any other size, as narrower values do.
    #[rstest::rstest]
    #[case::conflicting_target(4096, false)]
    #[case::matching_target(16384, true)]
    fn u128_bitpacking_honors_explicit_chunk_target(
        #[case] minichunk_size: i64,
        #[case] is_bitpacked: bool,
    ) {
        let mut params = CompressionParams::default();
        params.columns.insert(
            "decimal".into(),
            CompressionFieldParams {
                compression: Some("lz4".into()),
                minichunk_size: Some(minichunk_size),
                ..Default::default()
            },
        );
        let miniblock = Strategy::new(params)
            .create_miniblock_compressor(&decimal_field(), &decimal128_block())
            .unwrap();
        let debug_str = format!("{miniblock:?}");
        assert_eq!(
            debug_str.contains("InlineBitpacking { uncompressed_bit_width: 128 }"),
            is_bitpacked,
            "{debug_str}"
        );
    }

    fn field_with(name: &str, data_type: DataType, metadata: &[(&str, &str)]) -> Field {
        let metadata = metadata
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect::<std::collections::HashMap<_, _>>();
        let arrow_field = ArrowField::new(name, data_type, false).with_metadata(metadata);
        let mut field = Field::try_from(&arrow_field).unwrap();
        field.id = -1;
        field
    }

    fn compressed_bytes(compressed: &MiniBlockCompressed) -> usize {
        compressed.data.iter().map(|buffer| buffer.len()).sum()
    }

    fn top_level_codec(encoding: &CompressiveEncoding) -> &Compression {
        encoding.compression.as_ref().unwrap()
    }

    fn inner_codec(encoding: &CompressiveEncoding) -> &Compression {
        match top_level_codec(encoding) {
            Compression::General(general) => general
                .values
                .as_ref()
                .unwrap()
                .compression
                .as_ref()
                .unwrap(),
            other => other,
        }
    }

    fn compress_miniblock(
        compressor: &dyn MiniBlockCompressor,
        data: DataBlock,
    ) -> (MiniBlockCompressed, CompressiveEncoding) {
        compressor
            .compress(MiniBlockCompressionContext::new(0, true, true), data)
            .unwrap()
    }

    /// Integer pages whose dedicated codecs beat explicit general compression,
    /// and BSS, which an automatic split used to choose for them.
    #[rstest::rstest]
    #[case::sequential_u64_zstd(DataType::UInt64, "zstd", 100_000)]
    #[case::sequential_u64_lz4(DataType::UInt64, "lz4", 100_000)]
    #[case::tabular_i64_lz4(DataType::Int64, "lz4", 100_000)]
    #[case::tabular_i32_lz4(DataType::Int32, "lz4", 100_000)]
    #[case::tabular_i32_zstd(DataType::Int32, "zstd", 100_000)]
    #[case::timestamps_lz4(
        DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, None),
        "lz4",
        100_000
    )]
    fn explicit_general_compression_keeps_integer_bitpacking(
        #[case] data_type: DataType,
        #[case] compression: &str,
        #[case] num_values: usize,
    ) {
        use arrow_array::{
            ArrayRef, Int32Array, Int64Array, TimestampMicrosecondArray, UInt64Array,
        };

        // Sequential ids and slowly increasing tabular values with small jitter.
        let jitter = |row: usize| ((row * 7919) % 13) as i64;
        let array: ArrayRef = match &data_type {
            DataType::UInt64 => Arc::new(UInt64Array::from_iter_values(0..num_values as u64)),
            DataType::Int64 => Arc::new(Int64Array::from_iter_values(
                (0..num_values).map(|row| 1_000_000_000 + row as i64 * 3 + jitter(row)),
            )),
            DataType::Int32 => Arc::new(Int32Array::from_iter_values(
                (0..num_values).map(|row| (row as i64 * 5 + jitter(row)) as i32),
            )),
            DataType::Timestamp(_, _) => Arc::new(TimestampMicrosecondArray::from_iter_values(
                (0..num_values)
                    .map(|row| 1_700_000_000_000_000 + row as i64 * 1_000_000 + jitter(row)),
            )),
            _ => unreachable!(),
        };
        let field = field_with(
            "values",
            data_type,
            &[("lance-encoding:compression", compression)],
        );
        let data = DataBlock::from_array(array);
        let raw_bytes = data.data_size() as usize;

        let strategy = Strategy::new(CompressionParams::default());
        let compressor = strategy.create_miniblock_compressor(&field, &data).unwrap();
        let (compressed, encoding) = compress_miniblock(compressor.as_ref(), data.clone());
        assert!(
            matches!(
                top_level_codec(&encoding),
                Compression::IntegerBitpacking(_)
            ),
            "{encoding:?}"
        );

        // The selection never loses to the General codec it replaced.
        let general_params = CompressionFieldParams {
            compression: Some(compression.into()),
            ..Default::default()
        };
        let general = finalize_miniblock_compressor(
            &data,
            try_wide_bitpacking_miniblock_with_target(&data, &general_params).unwrap(),
            &general_params,
        )
        .unwrap();
        let (general_compressed, _) = compress_miniblock(general.as_ref(), data);
        assert!(
            compressed_bytes(&compressed) <= compressed_bytes(&general_compressed),
            "integer bitpacking {} bytes, general {} bytes",
            compressed_bytes(&compressed),
            compressed_bytes(&general_compressed)
        );
        assert!(compressed_bytes(&compressed) * 4 < raw_bytes);
    }

    /// Large pages compress through `compress_async`, which must pick the
    /// same encoding as the synchronous path.
    #[rstest::rstest]
    #[case::integer_wins(false)]
    #[case::general_wins(true)]
    #[tokio::test]
    async fn measured_integer_bitpacking_async_matches_sync(#[case] repeating: bool) {
        use arrow_array::{ArrayRef, Int64Array};

        let pattern = [7_i64, 1 << 40, -3, 1 << 62, 12345, -(1 << 50), 0, 99];
        let array: ArrayRef = Arc::new(Int64Array::from_iter_values((0..65_536).map(|row| {
            if repeating {
                pattern[row % pattern.len()]
            } else {
                row as i64 * 3
            }
        })));
        let field = field_with(
            "values",
            DataType::Int64,
            &[("lance-encoding:compression", "zstd")],
        );
        let data = DataBlock::from_array(array);
        let compressor: Arc<dyn MiniBlockCompressor> = Arc::from(
            Strategy::new(CompressionParams::default())
                .create_miniblock_compressor(&field, &data)
                .unwrap(),
        );
        let (sync_compressed, sync_encoding) =
            compress_miniblock(compressor.as_ref(), data.clone());
        let (async_compressed, async_encoding) = compressor
            .compress_async(MiniBlockCompressionContext::new(0, true, true), data)
            .await
            .unwrap();
        assert_eq!(sync_encoding, async_encoding);
        assert_eq!(
            matches!(
                top_level_codec(&sync_encoding),
                Compression::IntegerBitpacking(_)
            ),
            !repeating,
            "{sync_encoding:?}"
        );
        assert_eq!(sync_compressed.data, async_compressed.data);
    }

    #[test]
    fn explicit_general_compression_wins_when_smaller() {
        use arrow_array::{ArrayRef, Int64Array};

        // A short pattern of wide values repeated across the page: zstd
        // removes the repetition, while integer bitpacking needs nearly the
        // full width for every value.
        let pattern = [7_i64, 1 << 40, -3, 1 << 62, 12345, -(1 << 50), 0, 99];
        let array: ArrayRef = Arc::new(Int64Array::from_iter_values(
            (0..65_536).map(|row| pattern[row % pattern.len()]),
        ));
        let field = field_with(
            "values",
            DataType::Int64,
            &[("lance-encoding:compression", "zstd")],
        );
        let data = DataBlock::from_array(array);
        let compressor = Strategy::new(CompressionParams::default())
            .create_miniblock_compressor(&field, &data)
            .unwrap();
        let (_, encoding) = compress_miniblock(compressor.as_ref(), data);
        // The measured fallback carries the requested codec somewhere in its chain.
        assert!(
            !matches!(
                top_level_codec(&encoding),
                Compression::IntegerBitpacking(_)
            ) && format!("{encoding:?}").contains("CompressionAlgorithmZstd"),
            "{encoding:?}"
        );
    }

    /// Automatic BSS only splits floating-point values, and an explicit
    /// request still applies to integers.
    #[rstest::rstest]
    #[case::int32_auto(DataType::Int32, "auto", false)]
    #[case::int64_auto(DataType::Int64, "auto", false)]
    #[case::int32_on(DataType::Int32, "on", true)]
    #[case::int64_on(DataType::Int64, "on", true)]
    #[case::float64_auto(DataType::Float64, "auto", true)]
    fn byte_stream_split_mode_by_type(
        #[case] data_type: DataType,
        #[case] bss: &str,
        #[case] splits: bool,
    ) {
        use arrow_array::{ArrayRef, Float64Array, Int32Array, Int64Array};

        // Values with a few varying low bytes, which pass the entropy check.
        let array: ArrayRef = match &data_type {
            DataType::Int32 => Arc::new(Int32Array::from_iter_values(
                (0..8192).map(|row| 0x1000_0000 + (row * 37 % 4096)),
            )),
            DataType::Int64 => Arc::new(Int64Array::from_iter_values(
                (0..8192).map(|row| 0x1000_0000_0000 + (row * 37 % 4096)),
            )),
            DataType::Float64 => Arc::new(Float64Array::from_iter_values(
                (0..8192).map(|row| 1000.0 + (row % 64) as f64 / 64.0),
            )),
            _ => unreachable!(),
        };
        let field = field_with(
            "values",
            data_type,
            &[
                ("lance-encoding:compression", "lz4"),
                ("lance-encoding:bss", bss),
                ("lance-encoding:alp", "off"),
            ],
        );
        let data = DataBlock::from_array(array);
        let compressor = Strategy::new(CompressionParams::default())
            .create_miniblock_compressor(&field, &data)
            .unwrap();
        let (_, encoding) = compress_miniblock(compressor.as_ref(), data);
        assert_eq!(
            matches!(inner_codec(&encoding), Compression::ByteStreamSplit(_)),
            splits,
            "{encoding:?}"
        );
    }

    #[rstest::rstest]
    #[case::float_values_zstd(DataType::Float32, "zstd")]
    #[case::float_values_lz4(DataType::Float32, "lz4")]
    #[case::int_values_zstd(DataType::Int64, "zstd")]
    fn dictionary_indices_skip_automatic_byte_stream_split(
        #[case] value_type: DataType,
        #[case] compression: &str,
    ) {
        use arrow_array::{ArrayRef, UInt32Array};

        // Dictionary indices with long runs and a small range.
        let indices: ArrayRef = Arc::new(UInt32Array::from_iter_values(
            (0..16_384).map(|row| (row / 64) % 200),
        ));
        let field = field_with(
            "values",
            value_type,
            &[("lance-encoding:compression", compression)],
        );
        let data = DataBlock::from_array(indices);
        let compressor = Strategy::new(CompressionParams::default())
            .create_dictionary_index_compressor(&field, &data)
            .unwrap();
        let (_, encoding) = compress_miniblock(compressor.as_ref(), data);
        assert!(
            matches!(
                inner_codec(&encoding),
                Compression::Rle(_) | Compression::InlineBitpacking(_)
            ),
            "{encoding:?}"
        );
    }

    #[test]
    fn dictionary_indices_honor_explicit_byte_stream_split() {
        use arrow_array::{ArrayRef, UInt32Array};

        let indices: ArrayRef = Arc::new(UInt32Array::from_iter_values(
            (0..16_384).map(|row| (row / 64) % 200),
        ));
        let field = field_with(
            "values",
            DataType::Float32,
            &[
                ("lance-encoding:compression", "zstd"),
                ("lance-encoding:bss", "on"),
            ],
        );
        let data = DataBlock::from_array(indices);
        let compressor = Strategy::new(CompressionParams::default())
            .create_dictionary_index_compressor(&field, &data)
            .unwrap();
        let (_, encoding) = compress_miniblock(compressor.as_ref(), data);
        assert!(
            matches!(inner_codec(&encoding), Compression::ByteStreamSplit(_)),
            "{encoding:?}"
        );
    }

    fn passage(row: usize) -> String {
        // Prose built from a small vocabulary, like encyclopedia passages: the
        // words repeat across rows far more than within one row.
        const WORDS: [&str; 24] = [
            "the",
            "history",
            "of",
            "a",
            "city",
            "river",
            "was",
            "founded",
            "in",
            "century",
            "and",
            "its",
            "population",
            "grew",
            "during",
            "industrial",
            "period",
            "when",
            "railway",
            "connected",
            "region",
            "to",
            "northern",
            "markets",
        ];
        let mut state = (row as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut text = String::new();
        while text.len() < 360 + row % 80 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            text.push_str(WORDS[(state % WORDS.len() as u64) as usize]);
            text.push(' ');
        }
        text
    }

    fn per_value_codec(field: &Field, values: Vec<String>) -> (String, usize) {
        use arrow_array::{ArrayRef, StringArray};

        let array: ArrayRef = Arc::new(StringArray::from(values));
        let data = DataBlock::from_array(array);
        let compressor = Strategy::new(CompressionParams::default())
            .create_per_value(field, &data)
            .unwrap();
        let (compressed, encoding) = compressor.compress(data).unwrap();
        let PerValueDataBlock::Variable(compressed) = compressed else {
            panic!("expected variable-width per-value output");
        };
        let name = match top_level_codec(&encoding) {
            Compression::Fsst(_) => "fsst",
            Compression::General(_) => "general",
            Compression::Variable(_) => "variable",
            other => panic!("unexpected codec {other:?}"),
        };
        (name.to_string(), compressed.data.len())
    }

    /// Per-value general compression cannot share context across short rows,
    /// so a page-wide FSST table wins for passages of a few hundred bytes.
    #[rstest::rstest]
    #[case::lz4("lz4")]
    #[case::zstd("zstd")]
    fn short_text_keeps_fsst_over_per_value_compression(#[case] compression: &str) {
        let values = (0..2048).map(passage).collect::<Vec<_>>();
        let raw_bytes = values.iter().map(String::len).sum::<usize>();
        let field = field_with(
            "text",
            DataType::Utf8,
            &[("lance-encoding:compression", compression)],
        );
        let (codec, fsst_bytes) = per_value_codec(&field, values.clone());
        assert_eq!(codec, "fsst");
        assert!(fsst_bytes < raw_bytes);

        let binary = field_with(
            "text",
            DataType::Binary,
            &[("lance-encoding:compression", compression)],
        );
        let (codec, general_bytes) = per_value_codec(&binary, values);
        assert_eq!(codec, "general");
        assert!(
            fsst_bytes < general_bytes,
            "fsst {fsst_bytes} bytes, per-value {compression} {general_bytes} bytes"
        );
    }

    #[test]
    fn long_text_keeps_requested_per_value_compression() {
        // Long, internally repetitive values give a general codec enough context.
        let values = (0..64)
            .map(|row| passage(row).repeat(16))
            .collect::<Vec<_>>();
        assert!(values.iter().all(|value| value.len() > 4 * 1024));
        let field = field_with(
            "text",
            DataType::Utf8,
            &[("lance-encoding:compression", "zstd")],
        );
        let (codec, _) = per_value_codec(&field, values);
        assert_eq!(codec, "general");
    }

    #[test]
    fn variable_packed_struct_enables_adaptive_encoding_in_v2_3() {
        use arrow_array::{ArrayRef, StringArray, UInt8Array};
        use arrow_schema::Fields;
        use lance_encoding::data::StructDataBlock;
        use lance_encoding::encodings::logical::primitive::fullzip::PerValueDataBlock;

        let fields: Fields = vec![
            ArrowField::new("kind", DataType::UInt8, false),
            ArrowField::new("uri", DataType::Utf8, false),
        ]
        .into();
        let arrow_struct = ArrowField::new("blob", DataType::Struct(fields), false);
        let field = Field::try_from(&arrow_struct).unwrap();
        let block = DataBlock::Struct(StructDataBlock {
            children: vec![
                DataBlock::from_arrays(&[Arc::new(UInt8Array::from(vec![4_u8; 4])) as ArrayRef], 4),
                DataBlock::from_arrays(
                    &[Arc::new(StringArray::from(vec!["pack.blob"; 4])) as ArrayRef],
                    4,
                ),
            ],
            block_info: Default::default(),
            validity: None,
        });

        let v23 = Strategy::new(CompressionParams::default());
        let compressor = v23.create_per_value(&field, &block).unwrap();
        assert!(compressor.needs_row_validity());
        let (compressed, _) = compressor.compress(block).unwrap();
        assert!(matches!(
            compressed,
            PerValueDataBlock::Fixed(ref fixed) if fixed.bits_per_value == 0
        ));
    }
}
