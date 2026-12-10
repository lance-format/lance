// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::BTreeMap, sync::Arc};

use lance_core::{Error, Result, datatypes::Schema};
use lance_encoding::{decoder::ColumnInfo, format::pb21};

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
            format!("Lance v2.1 {label} is missing its nested encoding").into(),
        )
    })
}

/// The shared decoders read 128-bit bitpacking, but only Lance v2.3 writes it.
fn reject_wide_bitpacking(uncompressed_bits_per_value: u64) -> Result<()> {
    if uncompressed_bits_per_value > 64 {
        return Err(Error::invalid_input_source(
            format!(
                "Lance v2.1 bitpacks at most 64-bit values, got {uncompressed_bits_per_value}-bit bitpacking"
            )
            .into(),
        ));
    }
    Ok(())
}

fn validate_compressive_encoding(
    encoding: &pb21::CompressiveEncoding,
    in_miniblock: bool,
) -> Result<()> {
    use pb21::compressive_encoding::Compression;

    match encoding.compression.as_ref() {
        Some(Compression::Flat(flat)) => {
            if in_miniblock && flat.data.is_some() {
                return Err(Error::invalid_input_source(
                    "Lance v2.1 Flat mini-block encoding cannot contain leaf buffer compression"
                        .into(),
                ));
            }
            Ok(())
        }
        Some(Compression::Constant(_)) => Ok(()),
        Some(Compression::InlineBitpacking(bitpacking)) => {
            if bitpacking.values.is_some() {
                return Err(Error::invalid_input_source(
                    "Lance v2.1 InlineBitpacking cannot contain leaf buffer compression".into(),
                ));
            }
            reject_wide_bitpacking(bitpacking.uncompressed_bits_per_value)
        }
        Some(Compression::Variable(variable)) => {
            if in_miniblock && variable.values.is_some() {
                return Err(Error::invalid_input_source(
                    "Lance v2.1 Variable mini-block encoding cannot contain leaf buffer compression"
                        .into(),
                ));
            }
            let offsets = required(variable.offsets.as_deref(), "variable offsets")?;
            validate_compressive_encoding(offsets, in_miniblock)?;
            if !matches!(offsets.compression.as_ref(), Some(Compression::Flat(_))) {
                return Err(Error::invalid_input_source(
                    "Generic variable offsets require Lance v2.3; stable formats require Flat offsets".into(),
                ));
            }
            Ok(())
        }
        Some(Compression::OutOfLineBitpacking(bitpacking)) => {
            reject_wide_bitpacking(bitpacking.uncompressed_bits_per_value)?;
            validate_compressive_encoding(
                required(
                    bitpacking.values.as_deref(),
                    "out-of-line bitpacking values",
                )?,
                in_miniblock,
            )
        }
        Some(Compression::Fsst(fsst)) => validate_compressive_encoding(
            required(fsst.values.as_deref(), "FSST values")?,
            in_miniblock,
        ),
        Some(Compression::Dictionary(dictionary)) => {
            validate_compressive_encoding(
                required(dictionary.indices.as_deref(), "dictionary indices")?,
                in_miniblock,
            )?;
            validate_compressive_encoding(
                required(dictionary.items.as_deref(), "dictionary items")?,
                in_miniblock,
            )
        }
        Some(Compression::Rle(rle)) => {
            let values = required(rle.values.as_deref(), "RLE values")?;
            let run_lengths = required(rle.run_lengths.as_deref(), "RLE run lengths")?;
            let fixed_values = matches!(
                values.compression.as_ref(),
                Some(Compression::Flat(flat))
                    if matches!(flat.bits_per_value, 8 | 16 | 32 | 64)
                        && flat.data.is_none()
            );
            let fixed_u8_lengths = matches!(
                run_lengths.compression.as_ref(),
                Some(Compression::Flat(flat))
                    if flat.bits_per_value == 8 && flat.data.is_none()
            );
            if !fixed_values || !fixed_u8_lengths {
                return Err(Error::invalid_input_source(
                    "Lance v2.1 RLE requires flat values and flat u8 run lengths".into(),
                ));
            }
            Ok(())
        }
        Some(Compression::ByteStreamSplit(split)) => validate_compressive_encoding(
            required(split.values.as_deref(), "byte-stream-split values")?,
            in_miniblock,
        ),
        Some(Compression::General(general)) => validate_compressive_encoding(
            required(general.values.as_deref(), "general-compression values")?,
            in_miniblock,
        ),
        Some(Compression::FixedSizeList(list)) => structural::validate_stable_fsl(list),
        Some(Compression::PackedStruct(packed)) => validate_compressive_encoding(
            required(packed.values.as_deref(), "packed-struct values")?,
            in_miniblock,
        ),
        Some(Compression::VariablePackedStruct(_)) => Err(Error::invalid_input_source(
            "Variable packed struct compression is not part of the Lance v2.1 grammar".into(),
        )),
        None => Err(Error::invalid_input_source(
            "Lance v2.1 compressive encoding is missing its compression variant".into(),
        )),
    }
}

fn validate_page_layout(layout: &pb21::PageLayout) -> Result<()> {
    use pb21::page_layout::Layout;

    match layout.layout.as_ref() {
        Some(Layout::MiniBlockLayout(miniblock)) => {
            if miniblock.has_large_chunk {
                return Err(Error::invalid_input_source(
                    "Large miniblock chunks are not part of the Lance v2.1 grammar".into(),
                ));
            }
            if let Some(rep) = miniblock.rep_compression.as_ref() {
                validate_compressive_encoding(rep, false)?;
            }
            if let Some(def) = miniblock.def_compression.as_ref() {
                validate_compressive_encoding(def, false)?;
            }
            validate_compressive_encoding(
                required(miniblock.value_compression.as_ref(), "miniblock values")?,
                true,
            )?;
            if let Some(dictionary) = miniblock.dictionary.as_ref() {
                validate_compressive_encoding(dictionary, false)?;
            }
            Ok(())
        }
        Some(Layout::FullZipLayout(fullzip)) => validate_compressive_encoding(
            required(fullzip.value_compression.as_ref(), "full-zip values")?,
            false,
        ),
        Some(Layout::ConstantLayout(constant)) => {
            if constant.inline_value.is_some() {
                Err(Error::invalid_input_source(
                    "Lance v2.1 only accepts the all-null form of constant page layout".into(),
                ))
            } else if constant.rep_compression.is_some() || constant.def_compression.is_some() {
                Err(Error::invalid_input_source(
                    "Compressed constant-page levels are not part of the Lance v2.1 grammar".into(),
                ))
            } else {
                Ok(())
            }
        }
        Some(Layout::BlobLayout(blob)) => {
            let inner = blob.inner_layout.as_deref().ok_or_else(|| {
                Error::invalid_input_source(
                    "Lance v2.1 blob page layout is missing its inner layout".into(),
                )
            })?;
            validate_page_layout(inner)
        }
        None => Err(Error::invalid_input_source(
            "Lance v2.1 page is missing its page layout".into(),
        )),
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
            let page_layout = structural::decode_page_layout(column_index, page_index, page)?;
            validate_page_layout(&page_layout)?;
            structural::build_page_info(column_index, page_index, page, page_layout)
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
    if (raw.footer.major_version, raw.footer.minor_version) != (2, 1) {
        return Err(Error::version_conflict(
            "Attempt to use the Lance v2.1 reader for a different file version".to_string(),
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
        version: ConcreteFileVersion::V2_1,
        file_size_bytes: raw.file_size_bytes,
        retained_global_buffers: raw.retained_global_buffers,
    })
}

pub fn validate_global_buffers(buffers: &[BufferDescriptor]) -> Result<()> {
    structural::validate_global_buffers(buffers)
}

pub fn finish_metadata_index(index: FileMetadataIndex) -> Result<FileMetadataIndex> {
    if index.version != ConcreteFileVersion::V2_1 {
        let (major, minor) = index.version.to_standard_footer_numbers();
        return Err(Error::version_conflict(
            "Attempt to use the Lance v2.1 reader for a different metadata index".to_string(),
            major,
            minor,
        ));
    }
    validate_global_buffers(&index.file_buffers)?;
    Ok(index)
}

#[cfg(test)]
pub fn test_projection_length(
    schema: &Schema,
    column_indices: &[u32],
    column_lengths: &[u64],
) -> Result<u64> {
    structural::test_projection_length(schema, column_indices, column_lengths)
}

#[cfg(test)]
mod grammar_tests {
    use super::*;
    use pb21::{
        CompressiveEncoding, FullZipLayout, General, PageLayout, VariablePackedStruct,
        compressive_encoding::Compression, page_layout::Layout,
    };

    #[test]
    fn rejects_nested_variable_packed_struct() {
        let variable_packed = CompressiveEncoding {
            compression: Some(Compression::VariablePackedStruct(VariablePackedStruct {
                fields: Vec::new(),
            })),
        };
        let wrapped = CompressiveEncoding {
            compression: Some(Compression::General(Box::new(General {
                compression: None,
                values: Some(Box::new(variable_packed)),
            }))),
        };
        let layout = PageLayout {
            layout: Some(Layout::FullZipLayout(FullZipLayout {
                value_compression: Some(wrapped),
                ..Default::default()
            })),
        };

        let error = validate_page_layout(&layout).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Variable packed struct compression is not part")
        );
    }

    #[rstest::rstest]
    #[case::inline(Compression::InlineBitpacking(pb21::InlineBitpacking {
        uncompressed_bits_per_value: 128,
        values: None,
    }))]
    #[case::out_of_line(Compression::OutOfLineBitpacking(Box::new(pb21::OutOfLineBitpacking {
        uncompressed_bits_per_value: 128,
        values: Some(Box::new(CompressiveEncoding {
            compression: Some(Compression::Flat(pb21::Flat {
                bits_per_value: 24,
                data: None,
            })),
        })),
    })))]
    fn rejects_128_bit_bitpacking(#[case] compression: Compression) {
        let encoding = CompressiveEncoding {
            compression: Some(compression),
        };
        let error = validate_compressive_encoding(&encoding, true).unwrap_err();
        assert!(matches!(&error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("Lance v2.1 bitpacks at most 64-bit values, got 128-bit"),
            "{error}"
        );
    }

    #[rstest::rstest]
    #[case::inline(Compression::InlineBitpacking(pb21::InlineBitpacking {
        uncompressed_bits_per_value: 64,
        values: None,
    }))]
    #[case::out_of_line(Compression::OutOfLineBitpacking(Box::new(pb21::OutOfLineBitpacking {
        uncompressed_bits_per_value: 64,
        values: Some(Box::new(CompressiveEncoding {
            compression: Some(Compression::Flat(pb21::Flat {
                bits_per_value: 24,
                data: None,
            })),
        })),
    })))]
    fn accepts_64_bit_bitpacking(#[case] compression: Compression) {
        let encoding = CompressiveEncoding {
            compression: Some(compression),
        };
        validate_compressive_encoding(&encoding, true).unwrap();
    }

    #[rstest::rstest]
    #[case::unknown_14(&[0x72, 0x00])]
    #[case::unknown_15(&[0x7a, 0x00])]
    fn rejects_unknown_compression(#[case] bytes: &[u8]) {
        use prost::Message;
        let encoding = CompressiveEncoding::decode(bytes).unwrap();
        let error = validate_compressive_encoding(&encoding, true).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("missing its compression variant")
        );
    }
    #[rstest::rstest]
    #[case::constant(Compression::Constant(pb21::Constant {
        value: Some(0_u32.to_le_bytes().to_vec().into()),
    }))]
    #[case::bitpacking(Compression::InlineBitpacking(pb21::InlineBitpacking {
        uncompressed_bits_per_value: 32,
        values: None,
    }))]
    fn rejects_generic_offsets_using_existing_codec_tags(#[case] compression: Compression) {
        let variable = CompressiveEncoding {
            compression: Some(Compression::Variable(Box::new(pb21::Variable {
                offsets: Some(Box::new(CompressiveEncoding {
                    compression: Some(compression),
                })),
                values: None,
            }))),
        };
        let error = validate_compressive_encoding(&variable, true).unwrap_err();
        assert!(matches!(&error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("Generic variable offsets require Lance v2.3")
        );
    }

    #[rstest::rstest]
    #[case::miniblock_flat_data(
        Compression::Flat(pb21::Flat {
            bits_per_value: 32,
            data: Some(pb21::BufferCompression::default()),
        }),
        true,
        false
    )]
    #[case::fullzip_flat_data(
        Compression::Flat(pb21::Flat {
            bits_per_value: 32,
            data: Some(pb21::BufferCompression::default()),
        }),
        false,
        true
    )]
    #[case::miniblock_variable_values(
        Compression::Variable(Box::new(pb21::Variable {
            offsets: Some(Box::new(CompressiveEncoding {
                compression: Some(Compression::Flat(pb21::Flat {
                    bits_per_value: 32,
                    data: None,
                })),
            })),
            values: Some(pb21::BufferCompression::default()),
        })),
        true,
        false
    )]
    #[case::fullzip_variable_values(
        Compression::Variable(Box::new(pb21::Variable {
            offsets: Some(Box::new(CompressiveEncoding {
                compression: Some(Compression::Flat(pb21::Flat {
                    bits_per_value: 32,
                    data: None,
                })),
            })),
            values: Some(pb21::BufferCompression::default()),
        })),
        false,
        true
    )]
    #[case::inline_bitpacking_values(
        Compression::InlineBitpacking(pb21::InlineBitpacking {
            uncompressed_bits_per_value: 32,
            values: Some(pb21::BufferCompression::default()),
        }),
        false,
        false
    )]
    #[case::fsl_flat_data(
        Compression::FixedSizeList(Box::new(pb21::FixedSizeList {
            items_per_value: 4,
            has_validity: false,
            values: Some(Box::new(CompressiveEncoding {
                compression: Some(Compression::Flat(pb21::Flat {
                    bits_per_value: 32,
                    data: Some(pb21::BufferCompression::default()),
                })),
            })),
        })),
        false,
        false
    )]
    fn preserves_stable_leaf_buffer_compression_contract(
        #[case] compression: Compression,
        #[case] in_miniblock: bool,
        #[case] accepted: bool,
    ) {
        let encoding = CompressiveEncoding {
            compression: Some(compression),
        };
        assert_eq!(
            validate_compressive_encoding(&encoding, in_miniblock).is_ok(),
            accepted
        );
    }
}
