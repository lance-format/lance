// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::BTreeMap, sync::Arc};

use lance_core::{Error, Result, datatypes::Schema};
use lance_encoding::{
    compression::{
        DecompressionStrategy, DefaultDecompressionStrategy, PlanarDecompressionStrategy,
    },
    decoder::ColumnInfo,
    encodings::physical::binary::BinaryMiniBlockDecompressor,
    format::{metadata, pb23},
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
}

fn validate_compressive_encoding(
    encoding: &metadata::CompressiveEncoding,
    position: EncodingPosition,
) -> Result<()> {
    use metadata::compressive_encoding::Compression;

    match encoding.compression.as_ref() {
        Some(Compression::Flat(_))
        | Some(Compression::InlineBitpacking(_))
        | Some(Compression::Constant(_)) => Ok(()),
        Some(Compression::Variable(variable)) if position == EncodingPosition::MiniBlock => {
            // Variable mini-blocks own the optional offset payload and typed codec grammar.
            BinaryMiniBlockDecompressor::from_variable(variable).map(|_| ())
        }
        Some(Compression::Variable(variable)) => validate_compressive_encoding(
            required(variable.offsets.as_deref(), "variable offsets")?,
            position,
        ),
        Some(Compression::OutOfLineBitpacking(bitpacking)) => validate_compressive_encoding(
            required(
                bitpacking.values.as_deref(),
                "out-of-line bitpacking values",
            )?,
            position,
        ),
        Some(Compression::Fsst(fsst)) => validate_compressive_encoding(
            required(fsst.values.as_deref(), "FSST values")?,
            position,
        ),
        Some(Compression::Dictionary(dictionary)) => {
            validate_compressive_encoding(
                required(dictionary.indices.as_deref(), "dictionary indices")?,
                position,
            )?;
            validate_compressive_encoding(
                required(dictionary.items.as_deref(), "dictionary items")?,
                position,
            )
        }
        Some(Compression::Rle(rle)) => {
            validate_compressive_encoding(
                required(rle.values.as_deref(), "RLE values")?,
                position,
            )?;
            validate_compressive_encoding(
                required(rle.run_lengths.as_deref(), "RLE run lengths")?,
                position,
            )
        }
        Some(Compression::ByteStreamSplit(split)) => validate_compressive_encoding(
            required(split.values.as_deref(), "byte-stream-split values")?,
            position,
        ),
        Some(Compression::Alp(alp)) => {
            if !matches!(alp.bits_per_value, 32 | 64) {
                return Err(Error::invalid_input_source(
                    "Lance v2.3 ALP requires 32 or 64-bit values".into(),
                ));
            }
            Ok(())
        }
        Some(Compression::Pcodec(_)) => {
            if position != EncodingPosition::MiniBlock {
                return Err(Error::invalid_input(format!(
                    "pcodec is not supported in {} positions",
                    position.name()
                )));
            }
            DefaultDecompressionStrategy::default()
                .create_miniblock_decompressor(encoding, &DefaultDecompressionStrategy::default())
                .map(|_| ())
        }
        Some(Compression::AxisDelta(_)) => {
            if position != EncodingPosition::FixedPerValue {
                return Err(Error::invalid_input(format!(
                    "Tensor transform is not supported in {} positions",
                    position.name()
                )));
            }
            DefaultDecompressionStrategy::default()
                .create_fixed_per_value_decompressor(encoding)
                .map(|_| ())
        }
        Some(Compression::General(general)) => {
            let values = required(general.values.as_deref(), "general-compression values")?;
            let def = DefaultDecompressionStrategy::default();
            let strategy = PlanarDecompressionStrategy::new(&def);
            match (&values.compression, position) {
                (_, EncodingPosition::FixedPerValue) => Err(Error::invalid_input(
                    "Outer General compression requires variable zipped addressing",
                )),
                (Some(Compression::FixedSizeList(_)), EncodingPosition::MiniBlock) => {
                    Err(Error::invalid_input(
                        "General mini-block compression must be inside the FSL layers",
                    ))
                }
                (
                    Some(Compression::FixedSizeList(_) | Compression::AxisDelta(_)),
                    EncodingPosition::VariablePerValue,
                ) => {
                    validate_compressive_encoding(values, EncodingPosition::FixedPerValue)?;
                    strategy
                        .create_variable_per_value_decompressor(encoding)
                        .map(|_| ())
                }
                _ => validate_compressive_encoding(values, position),
            }
        }
        Some(Compression::FixedSizeList(list)) => {
            let def = DefaultDecompressionStrategy::default();
            let strategy = PlanarDecompressionStrategy::new(&def);
            match position {
                EncodingPosition::MiniBlock => strategy
                    .create_miniblock_decompressor(encoding, &strategy)
                    .map(|_| ()),
                EncodingPosition::FixedPerValue => strategy
                    .create_fixed_per_value_decompressor(encoding)
                    .map(|_| ()),
                EncodingPosition::VariablePerValue => Err(Error::invalid_input(
                    "Variable zipped FSL rows require outer General compression",
                )),
                _ => validate_compressive_encoding(
                    required(list.values.as_deref(), "fixed-size-list values")?,
                    position,
                ),
            }
        }
        Some(Compression::PackedStruct(packed)) => validate_compressive_encoding(
            required(packed.values.as_deref(), "packed-struct values")?,
            position,
        ),
        Some(Compression::VariablePackedStruct(packed)) => {
            use metadata::variable_packed_struct::field_encoding::Layout;
            for field in &packed.fields {
                let child_position = match field.layout.as_ref() {
                    Some(Layout::BitsPerValue(_)) => EncodingPosition::FixedPerValue,
                    Some(Layout::BitsPerLength(_)) => EncodingPosition::VariablePerValue,
                    None => {
                        return Err(Error::invalid_input(
                            "Variable packed-struct field is missing its layout",
                        ));
                    }
                };
                validate_compressive_encoding(
                    required(field.value.as_ref(), "variable packed-struct field")?,
                    child_position,
                )?;
            }
            Ok(())
        }
        Some(Compression::Range(_)) if position == EncodingPosition::OptionalPayloadBlock => Ok(()),
        Some(Compression::MonotonicDelta(delta))
            if position == EncodingPosition::OptionalPayloadBlock =>
        {
            validate_compressive_encoding(
                required(delta.deltas.as_deref(), "monotonic delta values")?,
                EncodingPosition::OptionalPayloadBlock,
            )
        }
        Some(Compression::Range(_) | Compression::MonotonicDelta(_)) => {
            Err(Error::invalid_input_source(
                format!(
                    "Range and MonotonicDelta compression are not supported in {} positions",
                    position.name()
                )
                .into(),
            ))
        }
        None => Err(Error::invalid_input_source(
            "Lance v2.3 compressive encoding is missing its compression variant".into(),
        )),
    }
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

fn validate_zipped_encoding(
    encoding: &metadata::CompressiveEncoding,
    bits_per_row: Option<u32>,
) -> Result<()> {
    let position = if bits_per_row.is_some() {
        EncodingPosition::FixedPerValue
    } else {
        EncodingPosition::VariablePerValue
    };
    validate_compressive_encoding(encoding, position)?;
    if let Some(bits) = bits_per_row {
        PlanarDecompressionStrategy::new(&DefaultDecompressionStrategy::default())
            .validate_fixed_zip_width(encoding, bits.into())?;
    }
    Ok(())
}

fn validate_sparse_zipped_values(values: &pb23::ZippedValues) -> Result<()> {
    use pb23::zipped_values::Addressing;
    let bits_per_row = match values.addressing {
        Some(Addressing::BitsPerValue(bits)) => Some(bits),
        Some(Addressing::BitsPerOffset(_)) => None,
        None => {
            return Err(Error::invalid_input(
                "Planar page is missing zipped addressing",
            ));
        }
    };
    validate_zipped_encoding(
        required(values.compression.as_ref(), "zipped values")?,
        bits_per_row,
    )
}

fn validate_page_layout(layout: &metadata::PageLayout) -> Result<()> {
    use metadata::page_layout::Layout;

    match layout.layout.as_ref() {
        Some(Layout::MiniBlockLayout(miniblock)) => {
            if !miniblock.has_large_chunk {
                return Err(Error::invalid_input_source(
                    "Lance v2.3 miniblock pages require the u32 chunk grammar".into(),
                ));
            }
            if let Some(rep) = miniblock.rep_compression.as_ref() {
                validate_compressive_encoding(rep, EncodingPosition::BufferBackedBlock)?;
            }
            if let Some(def) = miniblock.def_compression.as_ref() {
                validate_compressive_encoding(def, EncodingPosition::BufferBackedBlock)?;
            }
            validate_compressive_encoding(
                required(miniblock.value_compression.as_ref(), "miniblock values")?,
                EncodingPosition::MiniBlock,
            )?;
            if let Some(dictionary) = miniblock.dictionary.as_ref() {
                validate_compressive_encoding(dictionary, EncodingPosition::BufferBackedBlock)?;
            }
            Ok(())
        }
        Some(Layout::FullZipLayout(fullzip)) => {
            use metadata::full_zip_layout::Details;
            let bits_per_row = match fullzip.details {
                Some(Details::BitsPerValue(bits)) => Some(bits),
                Some(Details::BitsPerOffset(_)) => None,
                None => {
                    return Err(Error::invalid_input(
                        "Planar page is missing zipped addressing",
                    ));
                }
            };
            validate_zipped_encoding(
                required(fullzip.value_compression.as_ref(), "full-zip values")?,
                bits_per_row,
            )
        }
        Some(Layout::ConstantLayout(constant)) => {
            if let Some(rep) = constant.rep_compression.as_ref() {
                validate_compressive_encoding(rep, EncodingPosition::BufferBackedBlock)?;
            }
            if let Some(def) = constant.def_compression.as_ref() {
                validate_compressive_encoding(def, EncodingPosition::BufferBackedBlock)?;
            }
            Ok(())
        }
        Some(Layout::BlobLayout(_)) => Err(Error::invalid_input(
            "Blob v1 pages are not part of the Lance 2.3 grammar",
        )),
        None => Err(Error::invalid_input_source(
            "Lance v2.3 page is missing its page layout".into(),
        )),
    }
}

fn validate_planar_layout(layout: &pb23::PlanarLayout) -> Result<()> {
    if let Some(structure) = layout.sparse() {
        validate_sparse_structure(structure)?;
        use pb23::value_plane::Codec;
        match layout.values.as_ref().and_then(|v| v.codec.as_ref()) {
            Some(Codec::Chunked(v)) => {
                validate_compressive_encoding(
                    required(v.compression.as_ref(), "chunked values")?,
                    EncodingPosition::MiniBlock,
                )?;
                if let Some(dictionary) = &v.dictionary {
                    validate_compressive_encoding(dictionary, EncodingPosition::BufferBackedBlock)?;
                }
                Ok(())
            }
            Some(Codec::Zipped(v)) => validate_sparse_zipped_values(v),
            Some(Codec::Indexed(v)) => {
                validate_compressive_encoding(
                    required(v.indices.as_ref(), "dictionary indices")?,
                    EncodingPosition::OptionalPayloadBlock,
                )?;
                let items = required(v.items.as_ref(), "dictionary items")?;
                validate_sparse_zipped_values(items)
            }
            Some(Codec::Constant(_)) | Some(Codec::None(_)) => Ok(()),
            None => Err(Error::invalid_input("Planar page is missing values")),
        }
    } else {
        validate_page_layout(&layout.dense_execution_layout()?)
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
                lance_encoding::decoder::PageEncoding::Planar(layout),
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
    use metadata::{
        CompressiveEncoding, Dictionary, FixedSizeList, Flat, FullZipLayout, MiniBlockLayout,
        PageLayout, Rle, compressive_encoding::Compression, page_layout::Layout,
    };

    fn flat(bits_per_value: u64) -> CompressiveEncoding {
        CompressiveEncoding {
            compression: Some(Compression::Flat(Flat {
                bits_per_value,
                data: None,
            })),
        }
    }

    #[rstest::rstest]
    fn axis_delta_requires_per_value_position(
        #[values(
            EncodingPosition::OptionalPayloadBlock,
            EncodingPosition::BufferBackedBlock,
            EncodingPosition::MiniBlock,
            EncodingPosition::FixedPerValue,
            EncodingPosition::VariablePerValue
        )]
        position: EncodingPosition,
    ) {
        let encoding = CompressiveEncoding {
            compression: Some(Compression::AxisDelta(Box::new(metadata::AxisDelta {
                values: Some(Box::new(lance_encoding::format::EncodingUtils::fsl(
                    64,
                    false,
                    flat(16),
                ))),
                axis_length: 8,
                inner_stride: 1,
            }))),
        };
        let result = validate_compressive_encoding(&encoding, position);
        if position == EncodingPosition::FixedPerValue {
            result.unwrap();
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(
                error
                    .to_string()
                    .contains("Tensor transform is not supported")
            );
        }
    }

    #[test]
    fn accepts_nested_variable_width_rle() {
        let rle = CompressiveEncoding {
            compression: Some(Compression::Rle(Box::new(Rle {
                values: Some(Box::new(flat(32))),
                run_lengths: Some(Box::new(flat(16))),
            }))),
        };
        let dictionary = CompressiveEncoding {
            compression: Some(Compression::Dictionary(Box::new(Dictionary {
                indices: Some(Box::new(rle)),
                items: Some(Box::new(flat(32))),
                num_dictionary_items: 1,
            }))),
        };
        let layout = PageLayout {
            layout: Some(Layout::FullZipLayout(FullZipLayout {
                value_compression: Some(dictionary),
                details: Some(metadata::full_zip_layout::Details::BitsPerOffset(32)),
                ..Default::default()
            })),
        };

        validate_page_layout(&layout).unwrap();
    }

    #[test]
    fn accepts_range_and_monotonic_delta() {
        let range = CompressiveEncoding {
            compression: Some(Compression::Range(metadata::Range {
                uncompressed_bits_per_value: 32,
                start: 0,
                step: 1,
            })),
        };
        let delta = CompressiveEncoding {
            compression: Some(Compression::MonotonicDelta(Box::new(
                metadata::MonotonicDelta {
                    uncompressed_bits_per_value: 32,
                    base: 0,
                    deltas: Some(Box::new(range.clone())),
                },
            ))),
        };

        validate_compressive_encoding(&range, EncodingPosition::OptionalPayloadBlock).unwrap();
        validate_compressive_encoding(&delta, EncodingPosition::OptionalPayloadBlock).unwrap();
    }

    #[test]
    fn rejects_metadata_only_codecs_in_buffer_backed_block_positions() {
        let range = CompressiveEncoding {
            compression: Some(Compression::Range(metadata::Range {
                uncompressed_bits_per_value: 32,
                start: 0,
                step: 1,
            })),
        };
        let delta = CompressiveEncoding {
            compression: Some(Compression::MonotonicDelta(Box::new(
                metadata::MonotonicDelta {
                    uncompressed_bits_per_value: 32,
                    base: 0,
                    deltas: Some(Box::new(range.clone())),
                },
            ))),
        };
        let wrapped_range = CompressiveEncoding {
            compression: Some(Compression::FixedSizeList(Box::new(FixedSizeList {
                items_per_value: 1,
                values: Some(Box::new(range.clone())),
                has_validity: false,
            }))),
        };

        for encoding in [range, delta, wrapped_range] {
            let layout = PageLayout {
                layout: Some(Layout::MiniBlockLayout(MiniBlockLayout {
                    rep_compression: Some(encoding),
                    value_compression: Some(flat(32)),
                    has_large_chunk: true,
                    ..Default::default()
                })),
            };

            let error = validate_page_layout(&layout).unwrap_err();
            assert!(matches!(&error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("buffer-backed block positions"));
        }
    }

    #[test]
    fn rejects_range_and_monotonic_delta_outside_block_positions() {
        let range = CompressiveEncoding {
            compression: Some(Compression::Range(metadata::Range {
                uncompressed_bits_per_value: 32,
                start: 0,
                step: 1,
            })),
        };
        let delta = CompressiveEncoding {
            compression: Some(Compression::MonotonicDelta(Box::new(
                metadata::MonotonicDelta {
                    uncompressed_bits_per_value: 32,
                    base: 0,
                    deltas: Some(Box::new(range.clone())),
                },
            ))),
        };

        for encoding in [range, delta] {
            let miniblock = PageLayout {
                layout: Some(Layout::MiniBlockLayout(MiniBlockLayout {
                    value_compression: Some(encoding.clone()),
                    has_large_chunk: true,
                    ..Default::default()
                })),
            };
            let miniblock_error = validate_page_layout(&miniblock).unwrap_err();
            assert!(matches!(&miniblock_error, Error::InvalidInput { .. }));
            assert!(miniblock_error.to_string().contains("mini-block positions"));

            let fullzip = PageLayout {
                layout: Some(Layout::FullZipLayout(FullZipLayout {
                    value_compression: Some(encoding),
                    details: Some(metadata::full_zip_layout::Details::BitsPerOffset(32)),
                    ..Default::default()
                })),
            };
            let fullzip_error = validate_page_layout(&fullzip).unwrap_err();
            assert!(matches!(&fullzip_error, Error::InvalidInput { .. }));
            assert!(fullzip_error.to_string().contains("per-value positions"));
        }
    }
}
