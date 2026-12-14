// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::BTreeMap, sync::Arc};

use lance_core::{Error, Result, datatypes::Schema};
use lance_encoding::{
    compression::{
        DecompressionStrategy, DefaultDecompressionStrategy, PlanarDecompressionStrategy,
        create_fixed_width_block_decompressor,
    },
    decoder::ColumnInfo,
    format::{
        metadata::{
            self, compressive_encoding::Compression,
            variable_packed_struct::field_encoding::Layout as PackedFieldLayout,
        },
        pb23,
    },
};

use crate::{
    format::pbfile,
    reader::{
        BufferDescriptor, CachedFileMetadata, FileMetadataIndex, RawFileMetadata, ReaderProjection,
        structural,
    },
    version::ConcreteFileVersion,
};

fn required<'a, T>(value: Option<&'a T>, label: &str) -> Result<&'a T> {
    value.ok_or_else(|| {
        Error::invalid_input_source(
            format!("Lance v2.3 {label} is missing its nested encoding").into(),
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EncodingPosition {
    OptionalPayloadBlock,
    BufferBackedBlock,
    MiniBlock,
    FixedPerValue,
    VariablePerValue,
}

impl EncodingPosition {
    fn name(self) -> &'static str {
        match self {
            Self::OptionalPayloadBlock => "optional-payload block",
            Self::BufferBackedBlock => "buffer-backed block",
            Self::MiniBlock => "mini-block",
            Self::FixedPerValue => "fixed per-value",
            Self::VariablePerValue => "variable per-value",
        }
    }

    fn invalid_encoding(self, error: Error) -> Error {
        Error::invalid_input(format!(
            "Lance v2.3 encoding is invalid in {} positions: {error}",
            self.name()
        ))
    }
}

fn validate_compressive_encoding(
    encoding: &metadata::CompressiveEncoding,
    position: EncodingPosition,
) -> Result<()> {
    let base = DefaultDecompressionStrategy::default();
    let strategy = PlanarDecompressionStrategy::new(&base);
    let validate = || -> Result<()> {
        match position {
            // Packed repetition indices and sparse dictionary indices use the
            // typed UInt32 block grammar with an optional payload.
            EncodingPosition::OptionalPayloadBlock => {
                create_fixed_width_block_decompressor(encoding, 32).map(|_| ())
            }
            EncodingPosition::BufferBackedBlock => {
                match encoding.compression.as_ref() {
                    Some(Compression::Flat(_)) => return Ok(()),
                    Some(Compression::OutOfLineBitpacking(desc))
                        if matches!(desc.uncompressed_bits_per_value, 8 | 16 | 32 | 64)
                            && desc
                                .compressed_bits_per_value
                                .is_some_and(|b| b <= desc.uncompressed_bits_per_value) =>
                    {
                        return Ok(());
                    }
                    Some(Compression::Range(_) | Compression::MonotonicDelta(_)) => {
                        return Err(Error::invalid_input(
                            "Range and MonotonicDelta compression require an optional-payload block",
                        ));
                    }
                    Some(Compression::General(general)) => validate_compressive_encoding(
                        required(general.values.as_deref(), "general-compression values")?,
                        position,
                    )?,
                    Some(Compression::Variable(variable)) => {
                        validate_variable_encoding(variable)?;
                    }
                    _ => {}
                }
                let decoder = strategy.create_block_decompressor(encoding)?;
                if !decoder.requires_payload() {
                    return Err(Error::invalid_input(
                        "Metadata-only compression requires an optional-payload block",
                    ));
                }
                Ok(())
            }
            EncodingPosition::MiniBlock => {
                match encoding.compression.as_ref() {
                    Some(Compression::Flat(flat))
                        if flat.bits_per_value > 0 && flat.data.is_none() =>
                    {
                        return Ok(());
                    }
                    Some(Compression::IntegerBitpacking(desc))
                        if matches!(desc.bits_per_value, 8 | 16 | 32 | 64) =>
                    {
                        return Ok(());
                    }
                    _ => {}
                }
                strategy
                    .create_miniblock_decompressor(encoding, &strategy)
                    .map(|_| ())
            }
            EncodingPosition::FixedPerValue => strategy
                .create_fixed_per_value_decompressor(encoding)
                .map(|_| ()),
            EncodingPosition::VariablePerValue => {
                // Variable factories can delegate directly to scalar decoders.
                // Validate any child descriptors they do not inspect themselves.
                match encoding.compression.as_ref() {
                    Some(Compression::Variable(variable)) => {
                        validate_variable_encoding(variable)?;
                    }
                    Some(Compression::Fsst(fsst)) => {
                        let values = required(fsst.values.as_deref(), "FSST values")?;
                        if fsst.symbol_table.is_empty()
                            || !matches!(values.compression, Some(Compression::Variable(_)))
                        {
                            return Err(Error::invalid_input(
                                "FSST requires a symbol table and Variable values",
                            ));
                        }
                        validate_compressive_encoding(values, position)?;
                    }
                    Some(Compression::General(general)) => {
                        let values =
                            required(general.values.as_deref(), "general-compression values")?;
                        let child_position = match values.compression.as_ref() {
                            Some(Compression::Variable(_)) => EncodingPosition::VariablePerValue,
                            Some(Compression::FixedSizeList(_) | Compression::AxisDelta(_)) => {
                                EncodingPosition::FixedPerValue
                            }
                            _ => {
                                return Err(Error::invalid_input(
                                    "Per-value General requires Variable, FixedSizeList, or AxisDelta values",
                                ));
                            }
                        };
                        validate_compressive_encoding(values, child_position)?;
                    }
                    Some(Compression::VariablePackedStruct(packed)) => {
                        for field in &packed.fields {
                            let field_value =
                                required(field.value.as_ref(), "variable packed-struct field")?;
                            match required(field.layout.as_ref(), "packed-struct field layout")? {
                                PackedFieldLayout::BitsPerValue(bits) => {
                                    strategy
                                        .validate_fixed_zip_width(field_value, *bits)
                                        .map_err(|error| {
                                            EncodingPosition::FixedPerValue.invalid_encoding(error)
                                        })?;
                                }
                                PackedFieldLayout::BitsPerLength(_) => {
                                    validate_compressive_encoding(
                                        field_value,
                                        EncodingPosition::VariablePerValue,
                                    )?;
                                }
                            }
                        }
                    }
                    _ => {}
                }
                strategy
                    .create_variable_per_value_decompressor(encoding)
                    .map(|_| ())
            }
        }
    };
    validate().map_err(|error| position.invalid_encoding(error))
}

fn validate_variable_encoding(variable: &metadata::Variable) -> Result<()> {
    let offsets = required(variable.offsets.as_deref(), "variable offsets")?;
    if variable.values.is_some()
        || !matches!(offsets.compression.as_ref(), Some(Compression::Flat(flat))
            if matches!(flat.bits_per_value, 32 | 64) && flat.data.is_none())
    {
        return Err(Error::invalid_input(
            "Variable block and per-value encodings require plain 32 or 64-bit Flat offsets and no values compression",
        ));
    }
    Ok(())
}

fn validate_sparse_sequence(
    positions: Option<&metadata::CompressiveEncoding>,
    count: u64,
) -> Result<()> {
    lance_encoding::compression::validate_fixed_width_block_sequence(
        required(positions, "sparse structural sequence")?,
        64,
        count,
    )
}

fn validate_sparse_validity(validity: Option<&pb23::SparseValiditySet>) -> Result<()> {
    let validity = required(validity, "sparse validity")?;
    match pb23::sparse_validity_set::Meaning::try_from(validity.meaning) {
        Ok(
            pb23::sparse_validity_set::Meaning::SparseValidityNullPositions
            | pb23::sparse_validity_set::Meaning::SparseValidityValidPositions,
        ) => {}
        _ => {
            return Err(Error::invalid_input(
                "Planar sparse validity has an invalid meaning",
            ));
        }
    }
    validate_sparse_sequence(validity.positions.as_ref(), validity.num_positions)
}

fn validate_sparse_structure(layout: &pb23::SparseStructure) -> Result<()> {
    use pb23::sparse_structural_layer::Layer;

    for layer in &layout.layers {
        match layer.layer.as_ref() {
            Some(Layer::Validity(validity)) => validate_sparse_validity(Some(validity))?,
            Some(Layer::List(list)) => {
                validate_sparse_sequence(
                    list.non_empty_positions.as_ref(),
                    list.num_non_empty_positions,
                )?;
                validate_sparse_sequence(list.counts.as_ref(), list.num_non_empty_positions)?;
                validate_sparse_validity(list.validity.as_ref())?;
            }
            Some(Layer::FixedSizeList(list)) => validate_sparse_validity(list.validity.as_ref())?,
            None => {
                return Err(Error::invalid_input_source(
                    "Lance v2.3 sparse structural layer is missing its layer variant".into(),
                ));
            }
        }
    }
    Ok(())
}

fn validate_chunked_compression(
    encoding: &metadata::CompressiveEncoding,
    num_buffers: u64,
    has_dictionary: bool,
) -> Result<()> {
    if matches!(
        encoding.compression,
        Some(Compression::IntegerBitpacking(_))
    ) && (num_buffers != 1 || has_dictionary)
    {
        return Err(Error::invalid_input(format!(
            "Integer bitpacking requires one value buffer and no dictionary, found {num_buffers} buffers (dictionary: {has_dictionary})",
        )));
    }
    validate_compressive_encoding(encoding, EncodingPosition::MiniBlock)
}

fn validate_dense_planar_layout(layout: &pb23::PlanarLayout) -> Result<()> {
    use pb23::{structural_plane::Codec as Structure, value_plane::Codec as Values};

    let structure = layout
        .structure
        .as_ref()
        .and_then(|s| s.codec.as_ref())
        .ok_or_else(|| Error::invalid_input("Planar page is missing structure"))?;
    let Structure::Dense(dense) = structure else {
        return Err(Error::invalid_input("Expected dense planar structure"));
    };
    if dense.layers.is_empty()
        || dense
            .layers
            .iter()
            .any(|&layer| metadata::RepDefLayer::try_from(layer).is_err() || layer == 0)
    {
        return Err(Error::invalid_input(
            "Planar dense layers are empty or invalid",
        ));
    }
    let values = layout
        .values
        .as_ref()
        .and_then(|v| v.codec.as_ref())
        .ok_or_else(|| Error::invalid_input("Planar page is missing values"))?;
    match values {
        Values::Chunked(values) => {
            let levels = values
                .levels
                .as_ref()
                .ok_or_else(|| Error::invalid_input("Planar page is missing dense chunk levels"))?;
            if levels.repetition_index.is_some() {
                let list_depth = dense
                    .layers
                    .iter()
                    .filter(|&&layer| {
                        lance_encoding::format::EncodingUtils::try_repdef_layer_to_def_interp(layer)
                            .is_ok_and(|layer| layer.is_list())
                    })
                    .count();
                let depth = levels.repetition_index_depth;
                if levels.repetition.is_none()
                    || depth == 0
                    || depth > u32::from(u16::MAX)
                    || depth as usize > list_depth
                {
                    return Err(Error::corrupt_file_named(
                        "miniblock repetition index",
                        format!(
                            "packed index requires a repetition stream and a valid index depth, got depth={depth} for {list_depth} list layers"
                        ),
                    ));
                }
            }
            for level in levels.repetition.iter().chain(&levels.definition) {
                if matches!(level.compression, Some(Compression::Fsst(_))) {
                    return Err(Error::invalid_input(
                        "FSST blocks cannot encode structural levels",
                    ));
                }
                validate_compressive_encoding(level, EncodingPosition::BufferBackedBlock)?;
            }
            let value_compression = values.compression.as_ref().ok_or_else(|| {
                Error::invalid_input("Planar page is missing chunked value compression")
            })?;
            let dictionary = values
                .dictionary
                .as_ref()
                .map(|d| d.encoding())
                .transpose()?;
            validate_chunked_compression(
                value_compression,
                values.num_buffers,
                dictionary.is_some(),
            )?;
            if let Some(dictionary) = dictionary {
                validate_compressive_encoding(dictionary, EncodingPosition::BufferBackedBlock)?;
            }
            if let Some(index) = levels.repetition_index.as_ref() {
                validate_compressive_encoding(index, EncodingPosition::OptionalPayloadBlock)?;
            }
            Ok(())
        }
        Values::Zipped(values) => {
            if values.levels.is_none() {
                return Err(Error::invalid_input(
                    "Planar page is missing dense zip levels",
                ));
            }
            if u32::try_from(values.num_items).is_err() {
                return Err(Error::invalid_input("Zipped item count exceeds u32"));
            }
            if u32::try_from(values.num_visible_items).is_err() {
                return Err(Error::invalid_input("Zipped leaf count exceeds u32"));
            }
            validate_zipped_values(values)
        }
        Values::Constant(value) => {
            if value.scalar.is_empty() || value.scalar.len() > 32 {
                return Err(Error::invalid_input(
                    "Planar constant scalar must contain 1..=32 bytes",
                ));
            }
            if dense
                .layers
                .iter()
                .any(|&layer| layer != metadata::RepDefLayer::RepdefAllValidItem as i32)
            {
                return Err(Error::invalid_input(
                    "Dense constant requires trivial all-valid structure",
                ));
            }
            Ok(())
        }
        Values::Indexed(_) => Err(Error::invalid_input(
            "Indexed values require sparse structure",
        )),
        Values::None(_) => {
            if dense.layers.as_slice() != [metadata::RepDefLayer::RepdefNullableItem as i32] {
                return Err(Error::invalid_input(
                    "Dense no-values requires a single null leaf layer",
                ));
            }
            Ok(())
        }
    }
}

fn validate_planar_layout(layout: &pb23::PlanarLayout) -> Result<()> {
    if let Some(structure) = layout.sparse() {
        validate_sparse_structure(structure)?;
        use pb23::value_plane::Codec;
        match layout.values.as_ref().and_then(|v| v.codec.as_ref()) {
            Some(Codec::Chunked(v)) => {
                validate_chunked_compression(
                    required(v.compression.as_ref(), "chunked values")?,
                    v.num_buffers,
                    v.dictionary.is_some(),
                )?;
                if let Some(dictionary) = &v.dictionary {
                    validate_compressive_encoding(
                        dictionary.encoding()?,
                        EncodingPosition::BufferBackedBlock,
                    )?;
                }
                Ok(())
            }
            Some(Codec::Zipped(v)) => validate_zipped_values(v),
            Some(Codec::Indexed(v)) => {
                validate_compressive_encoding(
                    required(v.indices.as_ref(), "dictionary indices")?,
                    EncodingPosition::OptionalPayloadBlock,
                )?;
                let items = required(v.items.as_ref(), "dictionary items")?;
                // Indexed dictionary items always use variable per-value decoding.
                if !matches!(
                    items.addressing,
                    Some(pb23::zipped_values::Addressing::BitsPerOffset(_))
                ) {
                    return Err(Error::invalid_input(
                        "Indexed dictionary items require variable-width addressing",
                    ));
                }
                validate_zipped_values(items)
            }
            Some(Codec::Constant(_)) | Some(Codec::None(_)) => Ok(()),
            None => Err(Error::invalid_input("Planar page is missing values")),
        }
    } else {
        validate_dense_planar_layout(layout)
    }
}

fn validate_zipped_values(values: &pb23::ZippedValues) -> Result<()> {
    let bits_per_row = match required(values.addressing.as_ref(), "zipped addressing")? {
        pb23::zipped_values::Addressing::BitsPerValue(bits) => Some(*bits),
        pb23::zipped_values::Addressing::BitsPerOffset(_) => None,
    };
    validate_zipped_encoding(
        required(values.compression.as_ref(), "zipped values")?,
        bits_per_row,
    )
}

fn validate_zipped_encoding(
    encoding: &metadata::CompressiveEncoding,
    bits_per_row: Option<u32>,
) -> Result<()> {
    if let Some(bits) = bits_per_row {
        if bits > 0
            && bits.is_multiple_of(8)
            && matches!(
                encoding.compression.as_ref(),
                Some(Compression::Flat(flat))
                    if flat.bits_per_value == u64::from(bits) && flat.data.is_none()
            )
        {
            return Ok(());
        }
        let base = DefaultDecompressionStrategy::default();
        PlanarDecompressionStrategy::new(&base)
            .validate_fixed_zip_width(encoding, bits.into())
            .map_err(|error| EncodingPosition::FixedPerValue.invalid_encoding(error))
    } else {
        validate_compressive_encoding(encoding, EncodingPosition::VariablePerValue)
    }
}

pub fn decode_column(
    column_index: u32,
    metadata: &pbfile::ColumnMetadata,
) -> Result<Arc<ColumnInfo>> {
    let page_infos = metadata
        .pages
        .iter()
        .enumerate()
        .map(|(page_index, page)| {
            let layout: pb23::PlanarLayout = structural::fetch_encoding(
                page.encoding
                    .as_ref()
                    .ok_or_else(|| Error::invalid_input("Planar page is missing its encoding"))?,
            )?;
            validate_planar_layout(&layout)?;
            structural::build_page_info(
                column_index,
                page_index,
                page,
                lance_encoding::decoder::PageEncoding::from(layout),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    structural::build_column_info(column_index, metadata, page_infos)
}

pub fn decode_column_metadata(
    column_metadatas: &[pbfile::ColumnMetadata],
) -> Result<Vec<Arc<ColumnInfo>>> {
    column_metadatas
        .iter()
        .enumerate()
        .map(|(column_index, metadata)| {
            let column_index = u32::try_from(column_index).map_err(|_| {
                Error::invalid_input_source("File has more than u32::MAX columns".into())
            })?;
            decode_column(column_index, metadata)
        })
        .collect()
}

pub fn projection_from_field_ids(
    schema: &Schema,
    field_id_to_column_index: &BTreeMap<u32, u32>,
) -> ReaderProjection {
    structural::projection_from_field_ids(schema, field_id_to_column_index)
}

pub fn projection_from_whole_schema(schema: &Schema) -> ReaderProjection {
    structural::projection_from_field_ids(schema, &super::field_id_to_column_index(schema))
}

pub fn projection_from_column_names(
    schema: &Schema,
    column_names: &[&str],
) -> Result<ReaderProjection> {
    structural::projection_from_column_names(
        schema,
        column_names,
        &super::field_id_to_column_index(schema),
    )
}

pub fn finish_metadata(raw: RawFileMetadata) -> Result<CachedFileMetadata> {
    if (raw.footer.major_version, raw.footer.minor_version) != (2, 3) {
        return Err(Error::version_conflict(
            "Attempt to use the Lance v2.3 reader for a different file version".to_string(),
            raw.footer.major_version,
            raw.footer.minor_version,
        ));
    }
    validate_global_buffers(&raw.file_buffers)?;
    let column_infos = decode_column_metadata(&raw.column_metadatas)?;
    Ok(CachedFileMetadata {
        file_schema: raw.file_schema,
        column_metadatas: raw.column_metadatas,
        column_infos,
        num_rows: raw.num_rows,
        file_buffers: raw.file_buffers,
        num_data_bytes: raw.num_data_bytes,
        num_column_metadata_bytes: raw.num_column_metadata_bytes,
        num_global_buffer_bytes: raw.num_global_buffer_bytes,
        num_footer_bytes: raw.num_footer_bytes,
        major_version: raw.footer.major_version,
        minor_version: raw.footer.minor_version,
        version: ConcreteFileVersion::V2_3,
        file_size_bytes: raw.file_size_bytes,
        retained_global_buffers: raw.retained_global_buffers,
    })
}

pub fn validate_global_buffers(buffers: &[BufferDescriptor]) -> Result<()> {
    structural::validate_global_buffers(buffers)
}

pub fn finish_metadata_index(index: FileMetadataIndex) -> Result<FileMetadataIndex> {
    if index.version != ConcreteFileVersion::V2_3 {
        let (major, minor) = index.version.to_standard_footer_numbers();
        return Err(Error::version_conflict(
            "Attempt to use the Lance v2.3 reader for a different metadata index".to_string(),
            major,
            minor,
        ));
    }
    validate_global_buffers(&index.file_buffers)?;
    Ok(index)
}

#[cfg(test)]
mod grammar_tests {
    use super::*;
    use lance_encoding::{
        encodings::physical::block::{CompressionConfig, CompressionScheme},
        format::EncodingUtils,
    };
    use metadata::{CompressiveEncoding, compressive_encoding::Compression};

    fn flat(bits_per_value: u64) -> CompressiveEncoding {
        EncodingUtils::flat(bits_per_value, None)
    }

    fn fsst_block(values: CompressiveEncoding) -> CompressiveEncoding {
        // A disabled table stores the item bytes verbatim.
        let mut table = vec![0; 2312];
        table[4..8].copy_from_slice(&0x46535354_u32.to_le_bytes());
        EncodingUtils::fsst(values, table)
    }

    fn general(values: CompressiveEncoding) -> CompressiveEncoding {
        EncodingUtils::wrapped(CompressionConfig::new(CompressionScheme::Lz4, None), values)
            .unwrap()
    }

    fn axis_delta() -> CompressiveEncoding {
        CompressiveEncoding {
            compression: Some(Compression::AxisDelta(Box::new(metadata::AxisDelta {
                values: Some(Box::new(EncodingUtils::fsl(64, false, flat(16)))),
                axis_length: 8,
                inner_stride: 1,
            }))),
        }
    }

    fn bitpacked_fsl() -> CompressiveEncoding {
        EncodingUtils::fsl(2, false, EncodingUtils::out_of_line_bitpacking(32, 4))
    }

    fn shifted() -> CompressiveEncoding {
        EncodingUtils::shifted_bitpacking(32, 16, 16)
    }

    #[test]
    fn integer_bitpacking_requires_direct_chunked_values() {
        let encoding = |bits_per_value| CompressiveEncoding {
            compression: Some(Compression::IntegerBitpacking(pb23::IntegerBitpacking {
                bits_per_value,
            })),
        };
        let values = encoding(64);
        validate_chunked_compression(&values, 1, false).unwrap();
        for (buffers, dictionary) in [(0, false), (2, false), (1, true)] {
            let error = validate_chunked_compression(&values, buffers, dictionary).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(
                error
                    .to_string()
                    .contains("one value buffer and no dictionary")
            );
        }
        for bits in [0, 1, 128] {
            let error = validate_chunked_compression(&encoding(bits), 1, false).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("invalid physical width"));
        }
        for position in [
            EncodingPosition::OptionalPayloadBlock,
            EncodingPosition::BufferBackedBlock,
            EncodingPosition::FixedPerValue,
            EncodingPosition::VariablePerValue,
        ] {
            let error = validate_compressive_encoding(&values, position).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains(position.name()));
        }
        for (nested, expected) in [
            (general(values.clone()), "requires direct chunked values"),
            (
                general(general(values.clone())),
                "requires direct chunked values",
            ),
            (
                EncodingUtils::fsl(2, false, values),
                "Unsupported FSL mini-block leaf encoding: integer bitpacking",
            ),
        ] {
            let error = validate_chunked_compression(&nested, 1, false).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    // Expected support: optional-payload block, buffer-backed block, mini-block,
    // fixed per-value, variable per-value.
    #[rstest::rstest]
    #[case::flat(flat(32), [true, true, true, true, false])]
    #[case::constant(EncodingUtils::constant(Some(0_u32.to_le_bytes().to_vec().into())), [true, false, false, true, false])]
    #[case::constant_none(EncodingUtils::constant(None), [true, false, false, false, false])]
    #[case::variable(EncodingUtils::variable(flat(32), None), [false, true, true, false, true])]
    #[case::variable_range(EncodingUtils::variable(EncodingUtils::range(32, 0, 48), None), [false, false, true, true, false])]
    #[case::inline(EncodingUtils::inline_bitpacking(32, None), [true, true, true, false, false])]
    #[case::out_of_line(EncodingUtils::out_of_line_bitpacking(32, 4), [true, true, false, false, false])]
    #[case::fsst(fsst_block(EncodingUtils::variable(flat(32), None)), [false, true, true, false, true])]
    #[case::truncated_fsst_table(EncodingUtils::fsst(EncodingUtils::variable(flat(32), None), vec![1]), [false, false, true, false, true])]
    #[case::dictionary(EncodingUtils::dictionary(flat(32), flat(32), 1), [true, false, false, false, false])]
    #[case::rle(EncodingUtils::rle(flat(32), flat(32)), [true, true, true, false, false])]
    #[case::byte_stream_split(EncodingUtils::byte_stream_split(32), [false, false, true, false, false])]
    #[case::byte_stream_split_16(EncodingUtils::byte_stream_split(16), [false, false, true, false, false])]
    #[case::alp(EncodingUtils::alp(32), [false, false, true, false, false])]
    #[case::pcodec(EncodingUtils::pcodec(flat(32)), [false, false, true, false, false])]
    #[case::general_flat(general(flat(32)), [true, true, true, false, false])]
    #[case::general_variable(general(EncodingUtils::variable(flat(32), None)), [false, true, true, false, true])]
    #[case::fixed_size_list(EncodingUtils::fsl(2, false, flat(32)), [false, true, true, true, false])]
    #[case::fsl_rle(EncodingUtils::fsl(2, false, EncodingUtils::rle(flat(32), flat(16))), [false, false, true, false, false])]
    #[case::fsl_bitpacking(bitpacked_fsl(), [false, false, true, true, false])]
    #[case::general_fsl_bitpacking(general(bitpacked_fsl()), [false, false, false, false, true])]
    #[case::shifted_bitpacking(shifted(), [false, false, false, false, false])]
    #[case::general_shifted_bitpacking(general(shifted()), [false, false, false, false, false])]
    #[case::fsl_shifted_bitpacking(EncodingUtils::fsl(2, false, shifted()), [false, false, true, true, false])]
    #[case::nested_fsl_shifted_bitpacking(EncodingUtils::fsl(3, true, EncodingUtils::fsl(2, true, shifted())), [false, false, true, true, false])]
    #[case::fsl_general_shifted_bitpacking(EncodingUtils::fsl(2, false, general(shifted())), [false, false, false, false, false])]
    #[case::general_fsl_shifted_bitpacking(general(EncodingUtils::fsl(2, false, shifted())), [false, false, false, false, false])]
    #[case::packed_struct(EncodingUtils::packed_struct(flat(32), vec![32]), [false, false, true, true, false])]
    #[case::variable_packed_struct(EncodingUtils::packed_struct_variable(vec![
        EncodingUtils::packed_struct_field_fixed(flat(32), 32),
        EncodingUtils::packed_struct_field_variable(EncodingUtils::variable(flat(32), None), 32),
    ]), [false, false, false, false, true])]
    #[case::variable_packed_struct_fixed(EncodingUtils::packed_struct_variable(vec![
        EncodingUtils::packed_struct_field_fixed(EncodingUtils::constant(Some(vec![4_u8].into())), 0),
        EncodingUtils::packed_struct_field_fixed(flat(64), 64),
        EncodingUtils::packed_struct_field_fixed(EncodingUtils::variable(EncodingUtils::range(32, 0, 48), None), 384),
    ]), [false, false, false, true, true])]
    #[case::range(EncodingUtils::range(32, 0, 1), [true, false, false, false, false])]
    #[case::monotonic_delta(EncodingUtils::delta(32, 0, flat(32)), [true, false, false, false, false])]
    #[case::monotonic_delta_range(EncodingUtils::delta(32, 0, EncodingUtils::range(32, 0, 1)), [true, false, false, false, false])]
    #[case::axis_delta(axis_delta(), [false, false, false, true, false])]
    #[case::missing(CompressiveEncoding::default(), [false; 5])]
    fn codec_roots_match_decoder_contracts(
        #[case] encoding: CompressiveEncoding,
        #[case] supported: [bool; 5],
        #[values(
            EncodingPosition::OptionalPayloadBlock,
            EncodingPosition::BufferBackedBlock,
            EncodingPosition::MiniBlock,
            EncodingPosition::FixedPerValue,
            EncodingPosition::VariablePerValue
        )]
        position: EncodingPosition,
    ) {
        let index = match position {
            EncodingPosition::OptionalPayloadBlock => 0,
            EncodingPosition::BufferBackedBlock => 1,
            EncodingPosition::MiniBlock => 2,
            EncodingPosition::FixedPerValue => 3,
            EncodingPosition::VariablePerValue => 4,
        };
        let result = validate_compressive_encoding(&encoding, position);
        if supported[index] {
            result.unwrap();
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains(position.name()));
        }
    }

    #[test]
    fn rejects_inline_bitpacking_with_invalid_width() {
        let encoding = EncodingUtils::inline_bitpacking(7, None);
        for position in [
            EncodingPosition::BufferBackedBlock,
            EncodingPosition::MiniBlock,
        ] {
            let error = validate_compressive_encoding(&encoding, position).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("got 7"), "{error}");
        }
        let encoding = EncodingUtils::inline_bitpacking(128, None);
        validate_compressive_encoding(&encoding, EncodingPosition::MiniBlock).unwrap();
    }

    #[rstest::rstest]
    fn rejects_128_bit_out_of_line_fsl_leaf(
        #[values(EncodingPosition::MiniBlock, EncodingPosition::FixedPerValue)]
        position: EncodingPosition,
    ) {
        let encoding = EncodingUtils::fsl(2, false, EncodingUtils::out_of_line_bitpacking(128, 4));
        let error = validate_compressive_encoding(&encoding, position).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("64-bit word, got 128"),
            "{error}"
        );
    }

    #[rstest::rstest]
    #[case::dictionary_offsets(
        EncodingUtils::variable(EncodingUtils::dictionary(flat(32), flat(32), 1), None),
        true
    )]
    #[case::rle_offsets(
        EncodingUtils::variable(EncodingUtils::rle(flat(32), flat(32)), None),
        true
    )]
    #[case::monotonic_delta_offsets(
        EncodingUtils::variable(EncodingUtils::delta(32, 0, flat(32)), None),
        true
    )]
    #[case::dictionary_rle_offsets(
        EncodingUtils::variable(
            EncodingUtils::dictionary(EncodingUtils::rle(flat(32), flat(32)), flat(32), 1),
            None
        ),
        false
    )]
    fn variable_miniblocks_use_typed_offset_grammar(
        #[case] encoding: CompressiveEncoding,
        #[case] supported: bool,
    ) {
        let layout = pb23::PlanarLayout {
            structure: Some(pb23::StructuralPlane {
                codec: Some(pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
                    layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
                })),
            }),
            values: Some(pb23::ValuePlane {
                codec: Some(pb23::value_plane::Codec::Chunked(pb23::ChunkedValues {
                    compression: Some(encoding),
                    levels: Some(pb23::DenseChunkLevels::default()),
                    num_buffers: 2,
                    num_items: 1,
                    ..Default::default()
                })),
            }),
        };
        if supported {
            validate_planar_layout(&layout).unwrap();
        } else {
            let error = validate_planar_layout(&layout).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("generic block encoding"));
        }
    }

    #[test]
    fn packed_repetition_index_rejects_non_u32_block() {
        let layout = pb23::PlanarLayout {
            structure: Some(pb23::StructuralPlane {
                codec: Some(pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
                    layers: vec![
                        metadata::RepDefLayer::RepdefAllValidItem as i32,
                        metadata::RepDefLayer::RepdefAllValidList as i32,
                    ],
                })),
            }),
            values: Some(pb23::ValuePlane {
                codec: Some(pb23::value_plane::Codec::Chunked(pb23::ChunkedValues {
                    compression: Some(flat(32)),
                    levels: Some(pb23::DenseChunkLevels {
                        repetition: Some(flat(16)),
                        repetition_index_depth: 1,
                        repetition_index: Some(flat(64)),
                        ..Default::default()
                    }),
                    num_buffers: 1,
                    num_items: 1,
                    ..Default::default()
                })),
            }),
        };
        let error = validate_planar_layout(&layout).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("64-bit values, expected 32"));
    }

    #[rstest::rstest]
    #[case::fixed(false)]
    #[case::variable(true)]
    fn rejects_fullzip_dictionary_rle(#[case] is_variable: bool) {
        let dictionary =
            EncodingUtils::dictionary(EncodingUtils::rle(flat(32), flat(16)), flat(32), 1);
        let layout = pb23::PlanarLayout {
            structure: Some(pb23::StructuralPlane {
                codec: Some(pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
                    layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
                })),
            }),
            values: Some(pb23::ValuePlane {
                codec: Some(pb23::value_plane::Codec::Zipped(pb23::ZippedValues {
                    compression: Some(dictionary),
                    levels: Some(pb23::DenseZipLevels::default()),
                    addressing: Some(if is_variable {
                        pb23::zipped_values::Addressing::BitsPerOffset(32)
                    } else {
                        pb23::zipped_values::Addressing::BitsPerValue(32)
                    }),
                    num_items: 1,
                    num_visible_items: 1,
                })),
            }),
        };
        let error = validate_planar_layout(&layout).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("dictionary is not supported"));
    }

    #[rstest::rstest]
    #[case::monotonic_delta_of_monotonic_delta(
        EncodingPosition::OptionalPayloadBlock,
        EncodingUtils::delta(32, 0, EncodingUtils::delta(32, 0, flat(32)))
    )]
    #[case::dictionary_of_rle(
        EncodingPosition::OptionalPayloadBlock,
        EncodingUtils::dictionary(EncodingUtils::rle(flat(32), flat(32)), flat(32), 1)
    )]
    #[case::invalid_packed_width(
        EncodingPosition::BufferBackedBlock,
        EncodingUtils::out_of_line_bitpacking(32, 33)
    )]
    #[case::buffer_range(
        EncodingPosition::BufferBackedBlock,
        general(EncodingUtils::range(32, 0, 1))
    )]
    #[case::buffer_monotonic_delta(
        EncodingPosition::BufferBackedBlock,
        general(EncodingUtils::delta(32, 0, flat(32)))
    )]
    #[case::buffer_fsl_range(
        EncodingPosition::BufferBackedBlock,
        EncodingUtils::fsl(1, false, EncodingUtils::range(32, 0, 1))
    )]
    #[case::block_fsst_flat(EncodingPosition::BufferBackedBlock, fsst_block(flat(32)))]
    #[case::block_fsst_offsets(
        EncodingPosition::BufferBackedBlock,
        fsst_block(EncodingUtils::variable(flat(16), None))
    )]
    #[case::block_fsst_nested(
        EncodingPosition::BufferBackedBlock,
        fsst_block(EncodingUtils::variable(
            flat(64),
            Some(metadata::BufferCompression::default())
        ))
    )]
    #[case::miniblock_fsst(EncodingPosition::MiniBlock, EncodingUtils::fsst(flat(32), vec![1]))]
    #[case::miniblock_split(EncodingPosition::MiniBlock, EncodingUtils::byte_stream_split(8))]
    #[case::miniblock_fsl_shifted_zero_shift(
        EncodingPosition::MiniBlock,
        EncodingUtils::fsl(2, false, EncodingUtils::shifted_bitpacking(32, 16, 0))
    )]
    #[case::miniblock_fsl_shifted_zero_width(
        EncodingPosition::MiniBlock,
        EncodingUtils::fsl(2, false, EncodingUtils::shifted_bitpacking(32, 0, 16))
    )]
    #[case::miniblock_fsl_shifted_past_word(
        EncodingPosition::MiniBlock,
        EncodingUtils::fsl(2, false, EncodingUtils::shifted_bitpacking(32, 17, 16))
    )]
    #[case::miniblock_fsl_shifted_overflow(
        EncodingPosition::MiniBlock,
        EncodingUtils::fsl(2, false, EncodingUtils::shifted_bitpacking(64, u64::MAX, u64::MAX))
    )]
    #[case::miniblock_fsl_shifted_width_8(
        EncodingPosition::MiniBlock,
        EncodingUtils::fsl(2, false, EncodingUtils::shifted_bitpacking(8, 4, 2))
    )]
    #[case::per_value_fsl_shifted_zero_shift(
        EncodingPosition::FixedPerValue,
        EncodingUtils::fsl(2, false, EncodingUtils::shifted_bitpacking(16, 8, 0))
    )]
    #[case::per_value_fsl_shifted_past_word(
        EncodingPosition::FixedPerValue,
        EncodingUtils::fsl(2, false, EncodingUtils::shifted_bitpacking(64, 60, 5))
    )]
    #[case::miniblock_rle(
        EncodingPosition::MiniBlock,
        EncodingUtils::rle(EncodingUtils::inline_bitpacking(32, None), flat(16))
    )]
    #[case::miniblock_fsl_invalid_rle_width(
        EncodingPosition::MiniBlock,
        EncodingUtils::fsl(2, false, EncodingUtils::rle(flat(32), flat(64)))
    )]
    #[case::miniblock_wrapped_fsl(
        EncodingPosition::MiniBlock,
        general(general(EncodingUtils::fsl(2, false, flat(32))))
    )]
    #[case::per_value_fsl(
        EncodingPosition::FixedPerValue,
        EncodingUtils::fsl(2, false, EncodingUtils::rle(flat(32), flat(16)))
    )]
    #[case::per_value_offsets(
        EncodingPosition::VariablePerValue,
        EncodingUtils::variable(EncodingUtils::rle(flat(32), flat(16)), None)
    )]
    #[case::per_value_fsst(EncodingPosition::VariablePerValue, EncodingUtils::fsst(flat(32), vec![1]))]
    #[case::per_value_general(
        EncodingPosition::VariablePerValue,
        general(EncodingUtils::rle(flat(32), flat(16)))
    )]
    #[case::packed_fixed_field(EncodingPosition::VariablePerValue, EncodingUtils::packed_struct_variable(vec![
        EncodingUtils::packed_struct_field_fixed(EncodingUtils::variable(flat(32), None), 32),
    ]))]
    #[case::packed_variable_field(EncodingPosition::VariablePerValue, EncodingUtils::packed_struct_variable(vec![
        EncodingUtils::packed_struct_field_variable(flat(32), 32),
    ]))]
    fn rejects_invalid_codec_nesting(
        #[case] position: EncodingPosition,
        #[case] encoding: CompressiveEncoding,
    ) {
        let error = validate_compressive_encoding(&encoding, position).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(position.name()));
    }

    #[rstest::rstest]
    #[case::flat_fixed(flat(32), false, true)]
    #[case::flat_variable(flat(32), true, false)]
    #[case::variable_fixed(EncodingUtils::variable(flat(32), None), false, false)]
    #[case::variable_variable(EncodingUtils::variable(flat(32), None), true, true)]
    #[case::general_tensor(general(EncodingUtils::fsl(2, false, flat(32))), true, true)]
    #[case::general_axis_delta(general(axis_delta()), true, true)]
    #[case::rle(EncodingUtils::rle(flat(32), flat(16)), false, false)]
    fn planar_zipped_values_match_addressing(
        #[case] encoding: CompressiveEncoding,
        #[case] is_variable: bool,
        #[case] supported: bool,
        #[values(false, true)] is_sparse: bool,
    ) {
        let structure = if is_sparse {
            pb23::structural_plane::Codec::Sparse(pb23::SparseStructure::default())
        } else {
            pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
                layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
            })
        };
        let layout = pb23::PlanarLayout {
            structure: Some(pb23::StructuralPlane {
                codec: Some(structure),
            }),
            values: Some(pb23::ValuePlane {
                codec: Some(pb23::value_plane::Codec::Zipped(pb23::ZippedValues {
                    compression: Some(encoding),
                    levels: (!is_sparse).then_some(pb23::DenseZipLevels::default()),
                    addressing: Some(if is_variable {
                        pb23::zipped_values::Addressing::BitsPerOffset(32)
                    } else {
                        pb23::zipped_values::Addressing::BitsPerValue(32)
                    }),
                    ..Default::default()
                })),
            }),
        };
        if supported {
            validate_planar_layout(&layout).unwrap();
        } else {
            let error = validate_planar_layout(&layout).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("per-value positions"));
        }
    }

    #[rstest::rstest]
    #[case::flat(flat(32), EncodingUtils::variable(flat(32), None), true)]
    #[case::range(
        EncodingUtils::range(32, 0, 1),
        EncodingUtils::variable(flat(32), None),
        true
    )]
    #[case::dictionary(
        EncodingUtils::dictionary(flat(32), flat(32), 1),
        EncodingUtils::variable(flat(32), None),
        true
    )]
    #[case::nested_dictionary(
        EncodingUtils::dictionary(EncodingUtils::rle(flat(32), flat(32)), flat(32), 1),
        EncodingUtils::variable(flat(32), None),
        false
    )]
    #[case::wrong_index_width(flat(64), EncodingUtils::variable(flat(32), None), false)]
    #[case::invalid_items(flat(32), EncodingUtils::dictionary(flat(32), flat(32), 1), false)]
    fn planar_indexed_values_use_typed_indices_and_variable_items(
        #[case] indices: CompressiveEncoding,
        #[case] items: CompressiveEncoding,
        #[case] supported: bool,
    ) {
        let layout = pb23::PlanarLayout {
            structure: Some(pb23::StructuralPlane {
                codec: Some(pb23::structural_plane::Codec::Sparse(
                    pb23::SparseStructure::default(),
                )),
            }),
            values: Some(pb23::ValuePlane {
                codec: Some(pb23::value_plane::Codec::Indexed(pb23::IndexedValues {
                    indices: Some(indices),
                    items: Some(pb23::ZippedValues {
                        compression: Some(items),
                        addressing: Some(pb23::zipped_values::Addressing::BitsPerOffset(32)),
                        num_items: 1,
                        num_visible_items: 1,
                        ..Default::default()
                    }),
                })),
            }),
        };
        if supported {
            validate_planar_layout(&layout).unwrap();
        } else {
            let error = validate_planar_layout(&layout).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("positions"));
        }
    }

    #[rstest::rstest]
    #[case::all_constant_packed_struct(
        0,
        EncodingUtils::packed_struct_variable(vec![
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::constant(Some(vec![1_u8].into())), 0),
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::constant(Some(b"".to_vec().into())), 0),
        ]),
        true
    )]
    #[case::top_level_constant(
        0,
        EncodingUtils::constant(Some(42_u32.to_le_bytes().to_vec().into())),
        true
    )]
    #[case::promoted_fixed_packed_struct(
        448,
        EncodingUtils::packed_struct_variable(vec![
            EncodingUtils::packed_struct_field_fixed(EncodingUtils::constant(Some(vec![4_u8].into())), 0),
            EncodingUtils::packed_struct_field_fixed(flat(64), 64),
            EncodingUtils::packed_struct_field_fixed(
                EncodingUtils::variable(EncodingUtils::range(32, 0, 48), None),
                384,
            ),
        ]),
        true
    )]
    #[case::flat_zero_rejected(0, flat(0), false)]
    #[case::constant_none_rejected(0, EncodingUtils::constant(None), false)]
    #[case::width_mismatch_rejected(
        64,
        EncodingUtils::packed_struct_variable(vec![
            EncodingUtils::packed_struct_field_fixed(flat(32), 32),
        ]),
        false
    )]
    #[case::range_nonzero_start_rejected(
        384,
        EncodingUtils::variable(EncodingUtils::range(32, 1, 48), None),
        false
    )]
    #[case::range_zero_step_rejected(
        0,
        EncodingUtils::variable(EncodingUtils::range(32, 0, 0), None),
        false
    )]
    #[case::range_wrapped_values_rejected(
        32,
        EncodingUtils::variable(
            EncodingUtils::range(32, 0, 4),
            Some(pb23::BufferCompression {
                scheme: pb23::CompressionScheme::CompressionAlgorithmZstd as i32,
                level: None,
            }),
        ),
        false
    )]
    #[case::variable_child_in_fixed_packed_rejected(
        64,
        EncodingUtils::packed_struct_variable(vec![
            EncodingUtils::packed_struct_field_fixed(flat(64), 64),
            EncodingUtils::packed_struct_field_variable(EncodingUtils::variable(flat(32), None), 32),
        ]),
        false
    )]
    #[case::empty_packed_struct_rejected(0, EncodingUtils::packed_struct_variable(vec![]), false)]
    fn zipped_fixed_width_per_value_grammar_validation(
        #[case] bits_per_value: u32,
        #[case] compression: CompressiveEncoding,
        #[case] supported: bool,
    ) {
        let layout = pb23::PlanarLayout {
            structure: Some(pb23::StructuralPlane {
                codec: Some(pb23::structural_plane::Codec::Dense(pb23::DenseStructure {
                    layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
                })),
            }),
            values: Some(pb23::ValuePlane {
                codec: Some(pb23::value_plane::Codec::Zipped(pb23::ZippedValues {
                    compression: Some(compression),
                    levels: Some(pb23::DenseZipLevels::default()),
                    addressing: Some(pb23::zipped_values::Addressing::BitsPerValue(
                        bits_per_value,
                    )),
                    num_items: 4,
                    num_visible_items: 4,
                })),
            }),
        };
        if supported {
            validate_planar_layout(&layout).unwrap();
        } else {
            let error = validate_planar_layout(&layout).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        }
    }
}
